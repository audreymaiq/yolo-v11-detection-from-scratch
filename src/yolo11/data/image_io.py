"""Reading images the same way for training (every cache mode), validation and inference.

Every path decodes a file with ``read_raw`` (EXIF orientation applied, bit depth kept) and maps its intensities to
``uint8`` with ``normalize_intensity``, so a model sees the same pixels in training and in deployment, whatever the
file's bit depth. ``intensity_range`` (``data.yaml``, then stored in checkpoints and exports) says which raw values
span black to white:

- unset: an integer image spans its dtype (``uint8`` 0..255 unchanged, ``uint16`` 0..65535), a float image 0..1;
- ``[0, 4095]``: a 12-bit sensor stored in 16-bit files (common for X-ray/CT exports), so its full range is used
  instead of the 16 grey levels the top byte of 0..4095 would leave;
- any ``[lo, hi]``: a display window (e.g. CT values in a soft-tissue window), values outside are clipped.
"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

# Color output (gray files replicated), EXIF orientation applied, 16-bit/float depth kept for normalize_intensity.
READ_FLAGS = cv2.IMREAD_COLOR | cv2.IMREAD_ANYDEPTH

_PIL_GRAY_DEPTH_MODES = {"I;16", "I;16B", "I;16L", "I;16N", "I", "F"}


def read_raw(path: str | Path) -> np.ndarray:
    """Decode an image to ``(H, W, 3)`` BGR in its stored depth (``uint8``, ``uint16`` or ``float32``).

    OpenCV is used first; files it cannot decode (OpenCV 5 fails on TIFFs with EXIF orientation 5-8) are read with
    Pillow, also with the EXIF orientation applied and the bit depth kept.
    """
    im = cv2.imread(str(path), READ_FLAGS)
    if im is None:
        im = _read_pil(path)
    if im is None:
        raise FileNotFoundError(f"Image not found or unreadable: {path}")
    return im


def _read_pil(path: str | Path) -> np.ndarray | None:
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode in _PIL_GRAY_DEPTH_MODES:  # single-channel high depth: keep the values
                a = np.asarray(im)
                a = a.astype(a.dtype.newbyteorder("="), copy=False)
                if a.dtype.kind in "iu" and a.dtype != np.uint16:
                    if a.min() < 0 or a.max() > 65535:
                        a = a.astype(np.float32)  # needs an explicit intensity_range
                    else:
                        a = a.astype(np.uint16)
                return np.repeat(a[..., None], 3, axis=2)
            return np.ascontiguousarray(np.asarray(im.convert("RGB"))[..., ::-1])
    except OSError:
        return None


def normalize_intensity(im: np.ndarray, intensity_range: tuple[float, float] | list[float] | None = None) -> np.ndarray:
    """Map raw values to ``uint8``: ``intensity_range[0]`` -> 0 and ``intensity_range[1]`` -> 255, linearly, clipped.

    Without a range, ``uint8`` passes through unchanged, other integer types span their dtype and floats span 0..1.
    """
    if intensity_range is None:
        if im.dtype == np.uint8:
            return im
        if np.issubdtype(im.dtype, np.integer):
            lo, hi = 0.0, float(np.iinfo(im.dtype).max)
        else:
            lo, hi = 0.0, 1.0
    else:
        lo, hi = (float(v) for v in intensity_range)
    if not hi > lo:
        raise ValueError(f"intensity_range must be [low, high] with high > low, got {intensity_range}")
    x = (im.astype(np.float32) - lo) * np.float32(255.0 / (hi - lo))
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def to_model_channels(bgr: np.ndarray, channels: int) -> np.ndarray:
    """``uint8`` BGR to what the model is fed: ``(H, W, 3)`` RGB, or ``(H, W, 1)`` gray for ``channels=1``.

    Gray uses OpenCV's BGR2GRAY in both training and inference, so both compute identical values.
    """
    if channels == 1:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)[..., None]
    if channels == 3:
        return np.ascontiguousarray(bgr[..., ::-1])
    raise ValueError(f"channels must be 1 or 3, got {channels}")


def read_image(path: str | Path, intensity_range=None) -> np.ndarray:
    """``uint8`` BGR image of ``path`` with its intensities normalized (see module docstring)."""
    return normalize_intensity(read_raw(path), intensity_range)


def check_intensity_range(value) -> list[float] | None:
    """Validate a ``data.yaml`` ``intensity_range`` entry; returns it as ``[low, high]`` floats or ``None``."""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"intensity_range must be a [low, high] pair, got {value!r}")
    lo, hi = (float(v) for v in value)
    if not hi > lo:
        raise ValueError(f"intensity_range must have high > low, got {value!r}")
    return [lo, hi]
