"""Training (every cache mode) and inference read the same pixels from a file, whatever its bit depth."""

import cv2
import numpy as np
import pytest
from PIL import Image

from yolo11.data.image_io import check_intensity_range, normalize_intensity, read_image, read_raw, to_model_channels
from yolo11.data.preprocessor import Preprocessor

GRAD = np.tile(np.linspace(0, 1, 320), (240, 1))


def _train_pixels(path, channels, cache, intensity_range=None):
    p = Preprocessor([str(path)], [{"shape": (240, 320)}], imgsz=320, batch_size=1, stride=32, pad=0.0, rect=False,
                     cache=cache, augment=False, channels=channels, prefix="", intensity_range=intensity_range)
    return p.load_image(0)[0]


def _infer_pixels(path, channels, intensity_range=None):
    return to_model_channels(read_image(path, intensity_range), channels)


@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("cache", [None, "ram", "disk"])
def test_16_bit_images_keep_their_gray_levels_in_every_cache_mode(tmp_path, channels, cache):
    f = tmp_path / "g16.png"
    cv2.imwrite(str(f), (GRAD * 65535).astype(np.uint16))
    train = _train_pixels(f, channels, cache)
    assert len(np.unique(train)) == 256  # not clipped to a few levels
    np.testing.assert_array_equal(train, _infer_pixels(f, channels))


@pytest.mark.parametrize("cache", [None, "disk"])
def test_12_bit_images_use_their_declared_range(tmp_path, cache):
    f = tmp_path / "g12.png"
    cv2.imwrite(str(f), (GRAD * 4095).astype(np.uint16))
    assert _train_pixels(f, 1, cache).max() == 16  # dtype range: only the top byte's 16 levels (0..15, rounded)
    train = _train_pixels(f, 1, cache, intensity_range=[0, 4095])
    assert (train.min(), train.max(), len(np.unique(train))) == (0, 255, 256)
    np.testing.assert_array_equal(train, _infer_pixels(f, 1, [0, 4095]))


def test_intensity_window_clips_outside_values():
    raw = np.array([[[-1000, 0, 40]], [[80, 400, 3000]]], np.float32)  # e.g. CT values
    out = normalize_intensity(raw, [-160, 240])
    np.testing.assert_array_equal(out.ravel(), [0, 102, 128, 153, 255, 255])
    assert normalize_intensity(np.full((2, 2, 3), 7, np.uint8)).tolist() == np.full((2, 2, 3), 7).tolist()


@pytest.mark.parametrize("bad", [[1], [5, 5], [3, 1], "0,255"])
def test_intensity_range_is_validated(bad):
    with pytest.raises(ValueError):
        check_intensity_range(bad)


@pytest.mark.parametrize("channels", [1, 3])
def test_8_bit_training_pixels_equal_inference_pixels(tmp_path, channels):
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.integers(0, 256, (240, 320, 3), dtype=np.uint8), (5, 5), 0)
    f = tmp_path / "a.jpg"
    cv2.imwrite(str(f), img)
    np.testing.assert_array_equal(_train_pixels(f, channels, None), _infer_pixels(f, channels))


@pytest.mark.parametrize("orientation", range(1, 9))
def test_rotated_tiff_is_read_with_its_orientation(tmp_path, orientation):
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (20, 30, 3), dtype=np.uint8)
    f = tmp_path / "a.tiff"
    im = Image.fromarray(rgb)
    exif = im.getexif()
    exif[274] = orientation
    im.save(f, "TIFF", exif=exif.tobytes())
    out = read_raw(f)  # OpenCV cannot decode orientations 5-8: read with Pillow instead
    expected_hw = (30, 20) if orientation >= 5 else (20, 30)
    assert out.shape[:2] == expected_hw
