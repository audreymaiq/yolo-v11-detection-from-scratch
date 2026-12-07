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
        monkeypatch.setattr(files.tempfile, "NamedTemporaryFile", fail)
    elif stage in {"write", "flush"}:
        original = files.tempfile.NamedTemporaryFile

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

        monkeypatch.setattr(files.tempfile, "NamedTemporaryFile", broken_stream)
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
