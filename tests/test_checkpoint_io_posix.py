"""Native POSIX metadata tests. Umask changes stay inside isolated child processes."""

import errno
import json
import os
from pathlib import Path
import stat
import subprocess
import sys

import pytest

from yolo11.utils import files

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Native POSIX file permissions and symlinks")


@pytest.mark.parametrize("mode", [0o600, 0o640, 0o644])
@pytest.mark.parametrize("mask", [0o022, 0o077])
def test_existing_mode_survives_more_restrictive_umask(tmp_path, mode, mask):
    script = """
import json, os, stat, sys
from pathlib import Path
from yolo11.utils.files import atomic_write
path = Path(sys.argv[1])
mode, mask = int(sys.argv[2]), int(sys.argv[3])
path.write_bytes(b'previous checkpoint')
path.chmod(mode)
os.umask(mask)
with atomic_write(path) as file:
    temporary_mode = stat.S_IMODE(os.fstat(file.fileno()).st_mode)
    assert temporary_mode & ~mode == 0, 'temporary file widened access'
    file.write(b'new checkpoint')
assert path.read_bytes() == b'new checkpoint'
print(json.dumps({'mode': stat.S_IMODE(path.stat().st_mode)}))
"""
    result = subprocess.run([sys.executable, "-c", script, str(tmp_path / "checkpoint.pt"), str(mode), str(mask)],
                            check=True, capture_output=True, text=True)
    assert json.loads(result.stdout)["mode"] == mode


@pytest.mark.parametrize("mask", [0o002, 0o022, 0o077])
def test_new_checkpoint_uses_same_permissions_as_ordinary_write(tmp_path, mask):
    script = """
import os, stat, sys
from pathlib import Path
from yolo11.utils.files import atomic_write_bytes
root = Path(sys.argv[1])
os.umask(int(sys.argv[2]))
ordinary, checkpoint = root / 'ordinary.pt', root / 'checkpoint.pt'
ordinary.write_bytes(b'baseline')
atomic_write_bytes(checkpoint, b'new checkpoint')
assert stat.S_IMODE(checkpoint.stat().st_mode) == stat.S_IMODE(ordinary.stat().st_mode)
assert checkpoint.read_bytes() == b'new checkpoint'
"""
    subprocess.run([sys.executable, "-c", script, str(tmp_path), str(mask)], check=True)


def test_failed_mode_preservation_keeps_previous_checkpoint(tmp_path, monkeypatch):
    destination = tmp_path / "checkpoint.pt"
    destination.write_bytes(b"previous checkpoint")
    destination.chmod(0o640)

    def fail(*args):
        raise OSError(errno.EPERM, "Injected fchmod failure")

    monkeypatch.setattr(files.os, "fchmod", fail)
    with pytest.raises(OSError, match="fchmod failure"):
        files.atomic_write_bytes(destination, b"new checkpoint")
    assert destination.read_bytes() == b"previous checkpoint"
    assert stat.S_IMODE(destination.stat().st_mode) == 0o640
    assert not list(tmp_path.glob(".*.tmp"))


@pytest.mark.parametrize("dangling", [False, True])
def test_symlinks_are_rejected_without_modifying_link_or_target(tmp_path, dangling):
    target, link = tmp_path / "target.pt", tmp_path / "link.pt"
    if not dangling:
        target.write_bytes(b"previous checkpoint")
    link.symlink_to(target)
    with pytest.raises(ValueError, match="regular file"):
        files.atomic_write_bytes(link, b"new checkpoint")
    assert link.is_symlink() and Path(os.readlink(link)) == target
    if not dangling:
        assert target.read_bytes() == b"previous checkpoint"
    else:
        assert not target.exists()
    assert not list(tmp_path.glob(".*.tmp"))
