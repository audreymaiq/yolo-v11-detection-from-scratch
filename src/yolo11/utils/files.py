"""Local filesystem writes that publish complete files without truncating the previous version."""

from contextlib import contextmanager
import logging
import os
from pathlib import Path
import re
import secrets
import stat
import time
from typing import BinaryIO, Iterator

LOGGER = logging.getLogger(__name__)
_WINDOWS = os.name == "nt"
_REPLACE_TIMEOUT = 1.0
_TEMPORARY_NAME = re.compile(r"\..+\.[0-9a-f]{16}\.tmp")  # what _open_temporary creates


def _open_temporary(path: Path, mode: int) -> BinaryIO:
    """Create exclusively, letting the OS apply umask/default ACLs instead of changing process umask."""
    for _ in range(10):
        temporary = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
        try:
            return open(temporary, "xb", opener=lambda name, flags: os.open(name, flags, mode))
        except FileExistsError:
            continue
    raise FileExistsError(f"Could not create a unique temporary file beside {path}")


def _replace_file(source: Path, destination: Path) -> None:
    """Tolerate short Windows reader locks; preserve the final error if the retry budget expires."""
    deadline = time.monotonic() + _REPLACE_TIMEOUT
    delay = 0.001
    while True:
        try:
            os.replace(source, destination)
            return
        except PermissionError as exc:
            if not _WINDOWS or getattr(exc, "winerror", None) not in {5, 32, 33}:
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, 0.1)


@contextmanager
def atomic_write(path: str | Path) -> Iterator[BinaryIO]:
    """Write a local file, then atomically replace its destination on the same filesystem.

    The parent directory must exist. A failed write/flush/file-fsync/replace leaves an existing destination
    untouched. POSIX also fsyncs the directory after replacement; if that fails, the new file is already
    published but its crash durability is unconfirmed, and the error propagates. Windows syncs the file
    but does not attempt POSIX directory fsync. This is not a multi-file transaction or remote backup.

    Destinations must be regular files, not symlinks. One writer owns each destination. Windows replacement
    retries short reader locks for up to one second, then raises; long-lived readers must coordinate with
    the writer. SIGKILL can leave unpublished temporary files, which readers must ignore.

    Existing POSIX permission bits are preserved. New files use 0666 subject to OS umask/default ACLs,
    like ordinary binary writes. Ownership and custom ACLs/xattrs are not copied to the new inode.
    """
    path = Path(path)
    try:
        previous = path.lstat()
    except FileNotFoundError:
        previous = None
    if previous is not None and not stat.S_ISREG(previous.st_mode):
        raise ValueError(f"Atomic write requires a regular file destination: {path}")
    mode = stat.S_IMODE(previous.st_mode) if previous is not None and os.name == "posix" else 0o666
    temporary = None
    try:
        with _open_temporary(path, mode) as file:
            temporary = Path(file.name)
            yield file
            file.flush()
            if previous is not None and os.name == "posix":
                # Creation respected umask; restore the existing mode only after the complete write.
                os.fchmod(file.fileno(), mode)
            os.fsync(file.fileno())
        # Close before replacing so the same implementation works on Windows as well as POSIX.
        _replace_file(temporary, path)
        if os.name == "posix":
            descriptor = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                # Cleanup failure must not hide the original write/sync error.
                LOGGER.warning("Could not remove temporary file %s", temporary, exc_info=True)


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    """Publish serialized bytes through the same atomic write protocol."""
    with atomic_write(path) as file:
        file.write(data)


def remove_temporaries(directory: str | Path) -> None:
    """Delete temporary files that killed atomic writes left in ``directory``.

    Only the directory's single writer may call this, while it is not writing: a temporary file of a write in
    progress is indistinguishable from an abandoned one.
    """
    for path in Path(directory).iterdir():
        if _TEMPORARY_NAME.fullmatch(path.name) and path.is_file():
            path.unlink(missing_ok=True)
