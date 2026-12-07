"""Local filesystem writes that publish complete files without truncating the previous version."""

from contextlib import contextmanager
import logging
import os
from pathlib import Path
import tempfile
from typing import BinaryIO, Iterator

LOGGER = logging.getLogger(__name__)


@contextmanager
def atomic_write(path: str | Path) -> Iterator[BinaryIO]:
    """Write a local file, then atomically replace its destination on the same filesystem.

    The parent directory must exist. A failed write/flush/file-fsync/replace leaves an existing destination
    untouched. POSIX also fsyncs the directory after replacement; if that fails, the new file is already
    published but its crash durability is unconfirmed, and the error propagates. Windows syncs the file
    but does not attempt POSIX directory fsync. This is not a multi-file transaction or remote backup.

    Only one writer should own a destination. SIGKILL can leave an unpublished temporary file behind;
    readers must use the destination, never temporary files. New files use tempfile's private permissions.
    """
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, prefix=f".{path.name}.",
                                         suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            yield file
            file.flush()
            os.fsync(file.fileno())
        # Close before replacing so the same implementation works on Windows as well as POSIX.
        os.replace(temporary, path)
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
