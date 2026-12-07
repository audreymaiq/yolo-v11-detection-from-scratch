"""A failed checkpoint publication must preserve the last complete file."""

from contextlib import contextmanager
import errno
import io
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from yolo11.training.trainer import DetectionTrainer
from yolo11.utils import files
from yolo11.utils.torch_utils import EarlyStopping, ModelEMA, strip_optimizer


def _serialized(value):
    buffer = io.BytesIO()
    torch.save({"value": torch.tensor([value])}, buffer)
    return buffer.getvalue()


@pytest.mark.parametrize("existing", [False, True])
def test_destination_changes_only_after_complete_write(tmp_path, existing):
    destination = tmp_path / "checkpoint.pt"
    old, new = _serialized(1), _serialized(2)
    if existing:
        destination.write_bytes(old)
    with files.atomic_write(destination) as file:
        temporary = Path(file.name)
        assert temporary.parent == destination.parent
        file.write(new[:len(new) // 2])
        file.flush()
        assert destination.exists() == existing
        if existing:
            assert destination.read_bytes() == old
        file.write(new[len(new) // 2:])
    assert destination.read_bytes() == new
    assert torch.load(destination, weights_only=True)["value"].item() == 2
    assert not temporary.exists()


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("stage", ["create", "write", "serialize", "flush", "file_fsync", "replace"])
def test_failure_before_replace_preserves_previous_file(tmp_path, monkeypatch, existing, stage):
    destination = tmp_path / "checkpoint.pt"
    old, new = _serialized(1), _serialized(2)
    if existing:
        destination.write_bytes(old)

    def fail(*args, **kwargs):
        raise OSError(errno.ENOSPC, f"Injected {stage} failure")

    if stage == "create":
        monkeypatch.setattr(files, "_open_temporary", fail)
    elif stage in {"write", "flush"}:
        original = files._open_temporary

        @contextmanager
        def broken_stream(*args, **kwargs):
            with original(*args, **kwargs) as file:
                if stage == "write":
                    write = file.write

                    def partial_write(data):
                        write(data[:len(data) // 2])
                        fail()

                    file.write = partial_write
                else:
                    file.flush = fail
                yield file

        monkeypatch.setattr(files, "_open_temporary", broken_stream)
    elif stage == "file_fsync":
        monkeypatch.setattr(files.os, "fsync", fail)
    elif stage == "replace":
        monkeypatch.setattr(files.os, "replace", fail)

    with pytest.raises(OSError, match=f"Injected {stage} failure"):
        if stage == "serialize":
            with files.atomic_write(destination) as file:
                file.write(b"incomplete serialization")
                fail()
        else:
            files.atomic_write_bytes(destination, new)
    assert destination.exists() == existing
    if existing:
        assert destination.read_bytes() == old
        assert torch.load(destination, weights_only=True)["value"].item() == 1
    assert not list(tmp_path.glob(".*.tmp"))


@pytest.mark.skipif(files.os.name != "posix", reason="POSIX directory fsync")
def test_directory_sync_failure_reports_unconfirmed_durability_after_publication(tmp_path, monkeypatch):
    destination = tmp_path / "checkpoint.pt"
    destination.write_bytes(_serialized(1))
    new = _serialized(2)
    original_fsync = files.os.fsync
    calls = []

    def fsync(descriptor):
        calls.append(descriptor)
        if len(calls) == 2:
            raise OSError(errno.EIO, "Injected directory fsync failure")
        original_fsync(descriptor)

    monkeypatch.setattr(files.os, "fsync", fsync)
    with pytest.raises(OSError, match="directory fsync"):
        files.atomic_write_bytes(destination, new)
    assert len(calls) == 2
    assert destination.read_bytes() == new  # replace already succeeded: never claim it was rolled back
    assert not list(tmp_path.glob(".*.tmp"))


@pytest.fixture
def disposable_trainer(tmp_path):
    trainer = DetectionTrainer.__new__(DetectionTrainer)
    trainer.model = torch.nn.Linear(4, 2)
    trainer.ema = ModelEMA(trainer.model)
    trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0.01, momentum=0.9)
    trainer.scaler = torch.amp.GradScaler("cuda", enabled=False)
    trainer.stopper = EarlyStopping(10)
    trainer.epoch = trainer.last_opt_step = 0
    trainer.best_fitness = trainer.fitness = 0.5
    trainer.args = SimpleNamespace(epochs=10)
    trainer.metrics = trainer.provenance = {}
    trainer.wdir = tmp_path / "weights"
    trainer.last, trainer.best = trainer.wdir / "last.pt", trainer.wdir / "best.pt"
    trainer.save_period = 1
    trainer.read_results_csv = lambda: {}
    trainer.save_model()
    return trainer


@pytest.mark.parametrize("target", ["last.pt", "best.pt", "epoch1.pt"])
def test_all_trainer_checkpoint_destinations_preserve_previous_on_failed_publish(
    disposable_trainer, monkeypatch, target,
):
    trainer = disposable_trainer
    destination = trainer.wdir / target
    previous = destination.read_bytes() if destination.exists() else None
    replace = files.os.replace

    def fail_target(source, dest):
        if Path(dest) == destination:
            raise OSError(errno.EIO, "Injected checkpoint publish failure")
        return replace(source, dest)

    monkeypatch.setattr(files.os, "replace", fail_target)
    trainer.epoch = 1
    with pytest.raises(OSError, match="checkpoint publish"):
        trainer.save_model()
    if previous is None:
        assert not destination.exists()
    else:
        assert destination.read_bytes() == previous
        assert torch.load(destination, map_location="cpu", weights_only=False)["epoch"] == 0
    assert not list(trainer.wdir.glob(".*.tmp"))


def test_failed_finalization_preserves_resumable_checkpoint(disposable_trainer, monkeypatch):
    destination = disposable_trainer.last
    previous = destination.read_bytes()

    def incomplete_save(checkpoint, file, *args, **kwargs):
        file.write(b"partial serialized checkpoint")
        raise OSError(errno.ENOSPC, "Injected finalization failure")

    monkeypatch.setattr(torch, "save", incomplete_save)
    with pytest.raises(OSError, match="finalization failure"):
        strip_optimizer(destination)
    assert destination.read_bytes() == previous
    checkpoint = torch.load(destination, map_location="cpu", weights_only=False)
    assert checkpoint["epoch"] == 0 and checkpoint["train_state"] and checkpoint["optimizer"] is not None
    assert not list(destination.parent.glob(".*.tmp"))


def test_successful_finalization_still_strips_training_state(disposable_trainer):
    destination = disposable_trainer.last
    strip_optimizer(destination)
    checkpoint = torch.load(destination, map_location="cpu", weights_only=False)
    assert checkpoint["epoch"] == -1 and checkpoint["optimizer"] is None and checkpoint["train_state"] is None
    assert next(checkpoint["model"].parameters()).dtype == torch.float16


class RetryClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.mark.parametrize("winerror", [5, 32, 33])
@pytest.mark.parametrize("recover", [False, True])
def test_windows_replace_retries_only_within_budget(tmp_path, monkeypatch, winerror, recover):
    destination = tmp_path / "checkpoint.pt"
    destination.write_bytes(b"previous checkpoint")
    error = PermissionError(errno.EACCES, "reader still open")
    error.winerror = winerror
    clock = RetryClock()
    replace = files.os.replace
    attempts = []

    def locked_replace(source, target):
        assert destination.read_bytes() == b"previous checkpoint"
        assert Path(source).read_bytes() == b"new checkpoint"
        attempts.append(1)
        if not recover or len(attempts) < 3:
            raise error
        return replace(source, target)

    monkeypatch.setattr(files, "_WINDOWS", True)
    monkeypatch.setattr(files, "_REPLACE_TIMEOUT", 0.05)
    monkeypatch.setattr(files, "time", clock)
    monkeypatch.setattr(files.os, "replace", locked_replace)
    if recover:
        files.atomic_write_bytes(destination, b"new checkpoint")
        assert destination.read_bytes() == b"new checkpoint"
    else:
        with pytest.raises(PermissionError) as caught:
            files.atomic_write_bytes(destination, b"new checkpoint")
        assert caught.value is error  # retain the real failure, not a generic timeout
        assert destination.read_bytes() == b"previous checkpoint"
    assert len(attempts) > 1
    assert clock.sleeps and 0 < sum(clock.sleeps) <= 0.05
    assert not list(tmp_path.glob(".*.tmp"))


@pytest.mark.parametrize("windows, error_code, permission_error", [
    (False, 5, True), (True, None, True), (True, 87, True), (True, 5, False),
])
def test_unrelated_replace_errors_fail_without_retry(tmp_path, monkeypatch, windows, error_code, permission_error):
    destination = tmp_path / "checkpoint.pt"
    destination.write_bytes(b"previous checkpoint")
    error = PermissionError(errno.EACCES, "access denied") if permission_error else OSError(errno.EIO, "I/O failure")
    error.winerror = error_code
    clock = RetryClock()
    attempts = []

    def fail(*args):
        attempts.append(1)
        raise error

    monkeypatch.setattr(files, "_WINDOWS", windows)
    monkeypatch.setattr(files, "time", clock)
    monkeypatch.setattr(files.os, "replace", fail)
    with pytest.raises(OSError) as caught:
        files.atomic_write_bytes(destination, b"new checkpoint")
    assert caught.value is error
    assert len(attempts) == 1 and not clock.sleeps
    assert destination.read_bytes() == b"previous checkpoint"
    assert not list(tmp_path.glob(".*.tmp"))


@pytest.mark.skipif(not files._WINDOWS, reason="Actual Windows file sharing")
@pytest.mark.parametrize("release_reader", [False, True])
def test_native_windows_reader_lock(tmp_path, monkeypatch, release_reader):
    destination = tmp_path / "checkpoint.pt"
    destination.write_bytes(b"previous checkpoint")
    replace = files.os.replace
    sharing_errors = []
    if not release_reader:
        monkeypatch.setattr(files, "_REPLACE_TIMEOUT", 0.02)

    with destination.open("rb") as reader:
        def observe_replace(source, target):
            try:
                return replace(source, target)
            except PermissionError as exc:
                sharing_errors.append(exc.winerror)
                assert destination.read_bytes() == b"previous checkpoint"
                if release_reader:
                    reader.close()  # release the real OS handle, then let the production retry run
                raise

        monkeypatch.setattr(files.os, "replace", observe_replace)
        if release_reader:
            files.atomic_write_bytes(destination, b"new checkpoint")
        else:
            with pytest.raises(PermissionError):
                files.atomic_write_bytes(destination, b"new checkpoint")
    assert sharing_errors and all(code in {5, 32, 33} for code in sharing_errors)
    assert destination.read_bytes() == (b"new checkpoint" if release_reader else b"previous checkpoint")
    assert not list(tmp_path.glob(".*.tmp"))


def test_temporary_name_collisions_never_overwrite_another_file(tmp_path, monkeypatch):
    destination = tmp_path / "checkpoint.pt"
    destination.write_bytes(b"previous checkpoint")
    collision = tmp_path / ".checkpoint.pt.fixed.tmp"
    collision.write_bytes(b"another writer's temporary data")
    monkeypatch.setattr(files.secrets, "token_hex", lambda count: "fixed")
    with pytest.raises(FileExistsError):
        files.atomic_write_bytes(destination, b"new checkpoint")
    assert collision.read_bytes() == b"another writer's temporary data"
    assert destination.read_bytes() == b"previous checkpoint"


def test_keyboard_interrupt_preserves_previous_checkpoint(tmp_path):
    destination = tmp_path / "checkpoint.pt"
    destination.write_bytes(b"previous checkpoint")
    with pytest.raises(KeyboardInterrupt):
        with files.atomic_write(destination) as file:
            file.write(b"partial checkpoint")
            raise KeyboardInterrupt
    assert destination.read_bytes() == b"previous checkpoint"
    assert not list(tmp_path.glob(".*.tmp"))


def test_directory_destination_is_rejected_before_creating_temporary_file(tmp_path):
    destination = tmp_path / "checkpoint.pt"
    destination.mkdir()
    with pytest.raises(ValueError, match="regular file"):
        files.atomic_write_bytes(destination, b"new checkpoint")
    assert destination.is_dir() and not list(tmp_path.glob(".*.tmp"))


def _publish_only_last(trainer, monkeypatch, fitness):
    """Epoch 1 publishes last.pt; the next file (best.pt or epoch1.pt) fails as a full disk or a kill would stop it."""
    trainer.epoch, trainer.fitness = 1, fitness
    trainer.best_fitness = max(trainer.best_fitness, fitness)
    replace = files.os.replace

    def fail_after_last(source, dest):
        if Path(dest).name != "last.pt":
            raise OSError(errno.ENOSPC, "Injected publication failure")
        return replace(source, dest)

    with monkeypatch.context() as mp:
        mp.setattr(files.os, "replace", fail_after_last)
        with pytest.raises(OSError, match="publication failure"):
            trainer.save_model()
    return torch.load(trainer.last, map_location="cpu", weights_only=False)


@pytest.mark.parametrize("fitness, republished", [(0.9, True), (0.3, False)])
def test_resume_republishes_the_checkpoint_as_save_model_decided(disposable_trainer, monkeypatch, fitness, republished):
    """A new best whose best.pt never landed would otherwise stay lost: resumed best_fitness already counts it."""
    trainer = disposable_trainer
    previous_best = trainer.best.read_bytes()
    ckpt = _publish_only_last(trainer, monkeypatch, fitness)
    assert not (trainer.wdir / "epoch1.pt").exists()
    trainer.args.resume, trainer.save_dir, trainer.csv = str(trainer.last), trainer.wdir.parent, trainer.wdir.parent / "r"

    trainer._restore_run_artifacts(ckpt)
    last = trainer.last.read_bytes()
    assert trainer.best.read_bytes() == (last if republished else previous_best)
    assert (trainer.wdir / "epoch1.pt").read_bytes() == last  # save_period=1


def _resume_with_results(trainer, contents, epoch):
    trainer.save_dir = trainer.wdir.parent
    trainer.csv = trainer.save_dir / "results.csv"
    trainer.csv.write_bytes(contents)
    ckpt = torch.load(trainer.last, map_location="cpu", weights_only=False)
    ckpt["epoch"] = epoch
    trainer.args.resume = str(trainer.last)
    trainer._restore_run_artifacts(ckpt)


@pytest.mark.parametrize("valid, tail", [
    (11, b"12,24,0.5\r\n"),  # complete row of an epoch whose checkpoint was never published
    (11, b"1"),  # epoch 12's row torn after "1", which alone would parse as a committed epoch
    (10, b"\x00\x00\x00\r\n11,22,0.5\r\n"),  # zeros a crash can leave in the unsynced log: nothing after is trusted
])
def test_resume_keeps_only_committed_results_rows_byte_for_byte(disposable_trainer, valid, tail):
    committed = b"epoch,time,fitness\r\n" + b"".join(b"%d,%d,0.5\r\n" % (e, 2 * e) for e in range(1, valid + 1))
    _resume_with_results(disposable_trainer, committed + tail, epoch=10)  # 0-based: epochs 1..11 are committed
    assert disposable_trainer.csv.read_bytes() == committed


@pytest.mark.parametrize("contents", [b"", b"epoch,ti"])
def test_resume_replaces_results_without_a_complete_header(disposable_trainer, contents):
    """Appending to a torn header would merge the next row into it; resuming must start a fresh, valid csv."""
    trainer = disposable_trainer
    _resume_with_results(trainer, contents, epoch=0)
    assert not trainer.csv.exists()
    trainer.epoch, trainer.train_time_start = 1, 0.0
    trainer.save_metrics({"fitness": 0.5})
    header, row = trainer.csv.read_text().splitlines()
    assert header == "epoch,time,fitness" and row.startswith("2,")


def test_remove_temporaries_deletes_only_abandoned_atomic_writes(tmp_path):
    abandoned = [tmp_path / ".last.pt.0123456789abcdef.tmp", tmp_path / ".results.csv.fedcba9876543210.tmp"]
    kept = [tmp_path / "last.pt", tmp_path / ".notes.tmp", tmp_path / ".last.pt.user.tmp", tmp_path / "x.0123456789abcdef.tmp"]
    for path in abandoned + kept:
        path.write_bytes(b"data")
    (tmp_path / ".dir.0123456789abcdef.tmp").mkdir()

    files.remove_temporaries(tmp_path)
    assert not any(path.exists() for path in abandoned)
    assert all(path.exists() for path in kept) and (tmp_path / ".dir.0123456789abcdef.tmp").is_dir()
