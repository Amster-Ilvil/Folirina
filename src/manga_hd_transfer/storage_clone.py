from __future__ import annotations

"""Independent copy-on-write publication for page artifacts.

Filesystem clones share physical blocks while keeping each file independent.
This applies to review snapshots, publication mirrors and copies of original
PNG inputs, including files older renderers may update in place.
"""

import ctypes
import os
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

from .io_utils import write_image

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _is_png(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            return fh.read(8) == PNG_SIGNATURE
    except OSError:
        return False


def _clone_macos(source: Path, destination: Path) -> bool:
    if sys.platform != "darwin":
        return False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        clonefile = libc.clonefile
        clonefile.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        clonefile.restype = ctypes.c_int
        rc = clonefile(os.fsencode(source), os.fsencode(destination), 0)
        return rc == 0
    except Exception:
        return False


def _clone_linux(source: Path, destination: Path) -> bool:
    if not sys.platform.startswith("linux"):
        return False
    try:
        import fcntl
        # linux/fs.h: #define FICLONE _IOW(0x94, 9, int)
        FICLONE = 0x40049409
        with source.open("rb") as src, destination.open("wb") as dst:
            fcntl.ioctl(dst.fileno(), FICLONE, src.fileno())
        return True
    except Exception:
        try:
            destination.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def publish_independent_file(
    source: str | Path, destination: str | Path, *,
    clone_only: bool = False, preserve_destination_stat: bool = False,
) -> str | None:
    """Publish an independent inode, sharing disk blocks when supported."""
    src = Path(source)
    dst = Path(destination)
    if not src.is_file():
        raise FileNotFoundError(src)
    try:
        if src.resolve() == dst.resolve():
            return "existing"
    except OSError:
        pass
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        tmp.unlink(missing_ok=True)
        cloned = _clone_macos(src, tmp) or _clone_linux(src, tmp)
        method = "reflink" if cloned else "copy"
        if not cloned:
            if clone_only:
                return None
            shutil.copyfile(src, tmp)
        # A reflink/copy must be a distinct directory entry/inode, never a hardlink.
        try:
            if os.path.samefile(src, tmp):
                if clone_only:
                    return None
                tmp.unlink(missing_ok=True)
                shutil.copyfile(src, tmp)
                method = "copy"
        except OSError:
            pass
        if preserve_destination_stat:
            shutil.copystat(dst, tmp)
        else:
            os.utime(tmp, None)
        try:
            with tmp.open("rb") as fh:
                os.fsync(fh.fileno())
        except OSError:
            pass
        os.replace(tmp, dst)
        return method
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def publish_independent_png(source: str | Path, destination: str | Path) -> str | None:
    """Reuse an existing PNG without decoding or encoding it again."""
    if not _is_png(Path(source)):
        return None
    return publish_independent_file(source, destination)


def workspace_png_params(level: int) -> list[int]:
    return [cv2.IMWRITE_PNG_COMPRESSION, max(0, min(9, int(level)))]


def write_workspace_png(path: str | Path, image: np.ndarray, *, level: int = 4) -> None:
    """Store an opaque monochrome page as one channel without changing RGB pixels."""
    if Path(path).suffix.lower() not in ("", ".png"):
        write_image(path, image)
        return
    if (image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3
            and np.array_equal(image[..., 0], image[..., 1])
            and np.array_equal(image[..., 1], image[..., 2])):
        image = image[..., 0]
    write_image(path, image, params=workspace_png_params(level))
