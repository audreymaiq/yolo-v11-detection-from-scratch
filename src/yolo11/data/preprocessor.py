import cv2
import numpy as np
import math
from numbers import Number
from pathlib import Path
import tqdm as TQDM
from itertools import repeat
import torch.nn.functional as F

from yolo11.data.image_io import normalize_intensity, read_raw, to_model_channels
from yolo11.utils.bbox_utils import (
    ltwh2xywh, ltwh2xyxy, resample_segments, xywh2ltwh, xywh2xyxy, xyxy2ltwh, xyxy2xywh,
)

_formats = ["xyxy", "xywh", "ltwh"]

class Preprocessor:
    def __init__(
        self,
        im_files: list[str],
        labels: list[dict],
        imgsz: int,
        batch_size: int,
        stride: int,
        pad: float,
        rect: bool,
        cache: bool | str | None,
        augment: bool,
        channels: int,
        prefix: str,
        intensity_range: list[float] | None = None,
    ):
        self.im_files = im_files
        self.labels = labels
        self.imgsz = imgsz
        self.batch_size = batch_size
        self.stride = stride
        self.pad = pad
        self.rect = rect
        self.cache = cache.lower() if isinstance(cache, str) else "ram" if cache is True else None
        self.augment = augment
        self.channels = channels
        self.intensity_range = intensity_range  # raw values mapped to 0..255, see data/image_io.py
        self.prefix = prefix
        self.ni = len(self.labels)
        self.ims, self.im_hw0, self.im_hw = [None] * self.ni, [None] * self.ni, [None] * self.ni
        # Disk cache holds the decoded raw image (bit depth kept), so it serves any intensity_range and channel count.
        # The ".raw.npy" name keeps caches written by older versions (8-bit, possibly differently decoded) unused.
        self.npy_files = [Path(f).with_suffix(".raw.npy") for f in self.im_files]
        self.buffer = []
        self.max_buffer_length = min((self.ni, self.batch_size * 8, 1000)) if self.augment else 0
        if self.rect:
            self.set_rectangle()
        if self.cache:
            self.cache_images()

    def set_rectangle(self) -> None:
        """Set rectangle shapes."""
        bi = np.floor(np.arange(self.ni) / self.batch_size).astype(int)
        nb = bi[-1] + 1
        s = np.array([x["shape"] for x in self.labels])
        ar = s[:, 0] / s[:, 1]
        irect = ar.argsort()
        self.im_files = [self.im_files[i] for i in irect]
        self.labels = [self.labels[i] for i in irect]
        self.npy_files = [self.npy_files[i] for i in irect]
        ar = ar[irect]
        shapes = [[1, 1]] * nb
        for i in range(nb):
            ari = ar[bi == i]
            mini, maxi = ari.min(), ari.max()
            if maxi < 1:
                shapes[i] = [maxi, 1]
            elif mini > 1:
                shapes[i] = [1, 1 / mini]
        self.batch_shapes = np.ceil(np.array(shapes) * self.imgsz / self.stride + self.pad).astype(int) * self.stride
        self.batch = bi

    def cache_images(self) -> None:
        """Cache images."""
        b = 0
        gb = 1 << 30
        fcn = self.cache_images_to_disk if self.cache == "disk" else self.load_image
        storage = "Disk" if self.cache == "disk" else "RAM"
        results = []
        for i in range(self.ni):
            x = fcn(i)
            if self.cache == "disk":
                b += self.npy_files[i].stat().st_size if self.npy_files[i].exists() else 0
            else:
                self.ims[i], self.im_hw0[i], self.im_hw[i] = x
                b += self.ims[i].nbytes
            results.append(x)
        pbar = TQDM.tqdm(enumerate(results), total=self.ni)
        for _ in pbar:
            pbar.desc = f"Caching images ({b / gb:.1f}GB {storage})"
        pbar.close()

    def cache_images_to_disk(self, i: int) -> None:
        """Save the decoded raw image to its ``.raw.npy`` file."""
        f = self.npy_files[i]
        if not f.exists():
            np.save(f.as_posix(), read_raw(self.im_files[i]))

    def load_image(self, i: int) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
        """Load image ``i`` with its long side resized to ``imgsz``, aspect ratio kept.

        This is the scale of every image in training and validation alike, and the one ``LetterBox`` gives an image at
        inference: same ratio, same rounding, same interpolation, so validation sees the pixels deployment sees.
        Rectangular batches (``rect``) only decide how much padding ``LetterBox`` adds around it; resizing to fill
        the batch shape instead would score the model on objects larger than it was trained and deployed on.

        Returns:
            (np.ndarray): The image, (H, W, C).
            (tuple[int, int]): Original (h, w).
            (tuple[int, int]): Resized (h, w).
        """
        im, f, fn = self.ims[i], self.im_files[i], self.npy_files[i]
        if im is None:
            raw = None
            if fn.exists():
                try:
                    raw = np.load(fn)
                except Exception as e:
                    print(f"WARNING: corrupt cache {fn}, decoding the image instead: {e}")
            # The same decoding, intensity mapping and channel conversion as inference (data/image_io.py)
            im = to_model_channels(normalize_intensity(read_raw(f) if raw is None else raw, self.intensity_range),
                                   self.channels)
            h0, w0 = im.shape[:2]
            r = min(self.imgsz / h0, self.imgsz / w0)  # as LetterBox computes it
            size = (max(int(round(w0 * r)), 1), max(int(round(h0 * r)), 1))  # (w, h), rounded as LetterBox does
            if size != (w0, h0):
                im = cv2.resize(im, size, interpolation=cv2.INTER_LINEAR)
            if im.ndim == 2:  # cv2.resize drops a single channel axis
                im = im[..., None]
            if self.augment:
                self.ims[i], self.im_hw0[i], self.im_hw[i] = im, (h0, w0), im.shape[:2]
                self.buffer.append(i)
                # FIFO: keep at most max_buffer_length decoded images (all of them with the RAM cache)
                if len(self.buffer) >= self.max_buffer_length:
                    j = self.buffer.pop(0)
                    if self.cache != "ram":
                        self.ims[j], self.im_hw0[j], self.im_hw[j] = None, None, None
            return im, (h0, w0), im.shape[:2]

        return self.ims[i], self.im_hw0[i], self.im_hw[i]

SEGMENT_POINTS = 1000  # points every polygon is resampled to, as in the reference implementation


class Instances:
    """Boxes of one image, with their polygons when the labels have them.

    ``segments`` is ``(N, SEGMENT_POINTS, 2)`` for polygon labels and ``(0, SEGMENT_POINTS, 2)`` for box labels. Every
    geometric operation applies to both, and every selection keeps them in step, so polygon ``i`` always outlines box
    ``i``. Transforms use the polygons to recompute boxes after warping (the box of the visible outline is tighter
    than a warped box) and CopyPaste uses them as masks; detection itself only uses the boxes.
    """

    def __init__(
        self,
        bboxes: np.ndarray,
        segments: np.ndarray | None = None,
        bbox_format: str = "xywh",
        normalized: bool = True,
    ) -> None:
        bboxes = np.array(bboxes) if not isinstance(bboxes, np.ndarray) else bboxes
        self._bboxes = Bboxes(bboxes=bboxes, format=bbox_format)
        if segments is None or len(segments) == 0:
            segments = np.zeros((0, SEGMENT_POINTS, 2), dtype=np.float32)
        assert segments.ndim == 3 and segments.shape[-1] == 2, f"segments must be (N, points, 2), got {segments.shape}"
        assert len(segments) in (0, len(self._bboxes)), f"{len(segments)} segments for {len(self._bboxes)} boxes"
        self.segments = segments
        self.normalized = normalized

    def convert_bbox(self, format: str) -> None:
        """Convert bounding box format."""
        self._bboxes.convert(format=format)

    @property
    def bbox_areas(self) -> np.ndarray:
        """Calculate the area of bounding boxes."""
        return self._bboxes.areas()

    def scale(self, scale_w: float, scale_h: float, bbox_only: bool = False):
        """Scale absolute coordinates (normalized ones are unchanged by a resize)."""
        if self.normalized:
            return
        self._bboxes.mul((scale_w, scale_h, scale_w, scale_h))
        if not bbox_only:
            self.segments[..., 0] *= scale_w
            self.segments[..., 1] *= scale_h

    def denormalize(self, w: int, h: int) -> None:
        """Convert normalized to absolute."""
        if not self.normalized:
            return
        self._bboxes.mul((w, h, w, h))
        self.segments[..., 0] *= w
        self.segments[..., 1] *= h
        self.normalized = False

    def normalize(self, width: int, height: int) -> None:
        """Convert absolute to normalized."""
        if self.normalized:
            return
        self._bboxes.mul((1 / width, 1 / height, 1 / width, 1 / height))
        self.segments[..., 0] /= width
        self.segments[..., 1] /= height
        self.normalized = True

    def add_padding(self, padw: int, padh: int) -> None:
        """Shift absolute coordinates."""
        if self.normalized:
            raise ValueError("add_padding on normalized requires img_w, img_h; denormalize first or pass sizes")
        self._bboxes.add((padw, padh, padw, padh))
        self.segments[..., 0] += padw
        self.segments[..., 1] += padh

    def flipud(self, h: int) -> None:
        """Flip vertically."""
        if self.normalized:
            h = 1
        self._bboxes.flipud(h)
        self.segments[..., 1] = h - self.segments[..., 1]

    def fliplr(self, w: int) -> None:
        """Flip horizontally."""
        if self.normalized:
            w = 1
        self._bboxes.fliplr(w)
        self.segments[..., 0] = w - self.segments[..., 0]

    def clip(self, w: int, h: int) -> None:
        """Clip boxes and polygons to the image. Never removes instances (their count must match the labels' ``cls``)."""
        if self.normalized:
            w, h = 1, 1
        self._bboxes.clip(w, h)
        self.segments[..., 0] = self.segments[..., 0].clip(0, w)
        self.segments[..., 1] = self.segments[..., 1].clip(0, h)

    def remove_zero_area_boxes(self) -> np.ndarray:
        """Remove zero-area boxes (and their polygons) and return the boolean mask of kept instances.

        The caller must apply the mask to every per-box array it holds (``cls``), or boxes and classes fall out of step.
        """
        good = self.bbox_areas > 0
        if not all(good):
            self._bboxes.bboxes = self._bboxes.bboxes[good]
            if len(self.segments):
                self.segments = self.segments[good]
        return good

    def update(self, bboxes: np.ndarray, segments: np.ndarray | None = None):
        """Replace the boxes (and the polygons, when given; they must stay one per box)."""
        self._bboxes = Bboxes(bboxes=bboxes, format=self._bboxes.format)
        if segments is not None:
            self.segments = segments
        assert len(self.segments) in (0, len(self._bboxes)), "boxes and segments out of step"

    def __getitem__(self, index) -> "Instances":
        """Retrieve instance(s); an integer index keeps the leading axis."""
        if isinstance(index, (int, np.integer)):
            index = [int(index)]
        segments = self.segments[index] if len(self.segments) else self.segments
        return Instances(
            bboxes=self.bboxes[index],
            segments=segments,
            bbox_format=self._bboxes.format,
            normalized=self.normalized,
        )

    def __len__(self) -> int:
        return len(self.bboxes)

    @classmethod
    def concatenate(cls, instances_list: list["Instances"], axis=0) -> "Instances":
        """Concatenate Instances (all with polygons, or all without: a mix cannot stay one polygon per box)."""
        assert isinstance(instances_list, (list, tuple))
        if not instances_list:
            return cls(np.empty((0, 4)))
        assert all(isinstance(instance, Instances) for instance in instances_list)
        if len(instances_list) == 1:
            return instances_list[0]
        bbox_format = instances_list[0]._bboxes.format
        normalized = instances_list[0].normalized
        cat_boxes = np.concatenate([ins.bboxes for ins in instances_list], axis=axis)
        non_empty = [ins for ins in instances_list if len(ins)]
        if any(len(ins.segments) for ins in non_empty) and not all(len(ins.segments) for ins in non_empty):
            raise ValueError("Cannot concatenate instances with and without segments")
        cat_segments = np.concatenate([ins.segments for ins in instances_list], axis=axis)
        return cls(cat_boxes, cat_segments, bbox_format=bbox_format, normalized=normalized)

    @property
    def bboxes(self) -> np.ndarray:
        return self._bboxes.bboxes

class Bboxes:
    
    def __init__(self, bboxes: np.ndarray, format: str = "xywh") -> None:
        assert format in _formats
        bboxes = bboxes[None, :] if bboxes.ndim == 1 else bboxes
        assert bboxes.ndim == 2 and bboxes.shape[1] == 4
        self.bboxes = bboxes
        self.format = format

    def convert(self, format: str) -> None:
        assert format in _formats
        if self.format == format:
            return
        if self.format == "xyxy":
            func = xyxy2xywh if format == "xywh" else xyxy2ltwh
        elif self.format == "xywh":
            func = xywh2xyxy if format == "xyxy" else xywh2ltwh
        else:
            func = ltwh2xyxy if format == "xyxy" else ltwh2xywh
        self.bboxes = func(self.bboxes)
        self.format = format

    def areas(self) -> np.ndarray:
        return (
            (self.bboxes[:, 2] - self.bboxes[:, 0]) * (self.bboxes[:, 3] - self.bboxes[:, 1])
            if self.format == "xyxy"
            else self.bboxes[:, 3] * self.bboxes[:, 2]
        )

    def mul(self, scale: int | tuple | list) -> None:
        """Mul with format handling."""
        if isinstance(scale, Number):
            scale = tuple(repeat(scale, 4))
        assert len(scale) == 4
        if self.format == "xywh" or self.format == "ltwh":
            self.bboxes[:, 0] *= scale[0]
            self.bboxes[:, 1] *= scale[1]
            self.bboxes[:, 2] *= scale[0]  # w *= scale_w
            self.bboxes[:, 3] *= scale[1]  # h *= scale_h
        else:  # xyxy
            self.bboxes *= np.array(scale)

    def add(self, offset: int | tuple | list) -> None:
        """Add with format handling (sửa: chỉ add vào coords, không vào w/h)."""
        if isinstance(offset, Number):
            offset = tuple(repeat(offset, 4))
        assert len(offset) == 4
        if self.format == "xywh":
            self.bboxes[:, 0] += offset[0]
            self.bboxes[:, 1] += offset[1]
            # Không add vào w/h
        elif self.format == "ltwh":
            self.bboxes[:, 0] += offset[0]
            self.bboxes[:, 1] += offset[1]
            # Không add vào w/h
        else:  # xyxy
            self.bboxes[:, 0] += offset[0]
            self.bboxes[:, 1] += offset[1]
            self.bboxes[:, 2] += offset[2]
            self.bboxes[:, 3] += offset[3]

    def flipud(self, h: int) -> None:
        """Flip vertically with format handling."""
        if self.format == "xyxy":
            y1 = self.bboxes[:, 1].copy()
            y2 = self.bboxes[:, 3].copy()
            self.bboxes[:, 1] = h - y2
            self.bboxes[:, 3] = h - y1
        elif self.format == "ltwh":
            self.bboxes[:, 1] = h - self.bboxes[:, 1] - self.bboxes[:, 3]
        else:  # xywh
            self.bboxes[:, 1] = h - self.bboxes[:, 1]

    def fliplr(self, w: int) -> None:
        """Flip horizontally with format handling."""
        if self.format == "xyxy":
            x1 = self.bboxes[:, 0].copy()
            x2 = self.bboxes[:, 2].copy()
            self.bboxes[:, 0] = w - x2
            self.bboxes[:, 2] = w - x1
        elif self.format == "ltwh":
            self.bboxes[:, 0] = w - self.bboxes[:, 0] - self.bboxes[:, 2]
        else:  # xywh
            self.bboxes[:, 0] = w - self.bboxes[:, 0]

    def clip(self, w: int, h: int) -> None:
        """Clip with format handling."""
        ori_format = self.format
        self.convert("xyxy")
        self.bboxes[:, [0, 2]] = self.bboxes[:, [0, 2]].clip(0, w)
        self.bboxes[:, [1, 3]] = self.bboxes[:, [1, 3]].clip(0, h)
        if ori_format != "xyxy":
            self.convert(ori_format)

    def __len__(self) -> int:
        return len(self.bboxes)

    @classmethod
    def concatenate(cls, boxes_list: list['Bboxes'], axis: int = 0) -> 'Bboxes':
        if not boxes_list:
            return cls(np.empty(0))
        if len(boxes_list) == 1:
            return boxes_list[0]
        return cls(np.concatenate([b.bboxes for b in boxes_list], axis=axis))

    def __getitem__(self, index: int | np.ndarray | slice) -> 'Bboxes':
        if isinstance(index, int):
            return Bboxes(self.bboxes[index].reshape(1, -1), format=self.format)
        b = self.bboxes[index]
        assert b.ndim == 2
        return Bboxes(b, format=self.format)

def update_labels_info(label: dict) -> dict:
    """Turn a cached label (boxes, raw polygons) into ``Instances``, polygons resampled to SEGMENT_POINTS points."""
    bboxes = label.pop("bboxes")
    segments = label.pop("segments", [])
    bbox_format = label.pop("bbox_format")
    normalized = label.pop("normalized")
    segments = np.stack(resample_segments(segments, n=SEGMENT_POINTS), axis=0) if len(segments) else None
    label["instances"] = Instances(bboxes, segments, bbox_format=bbox_format, normalized=normalized)
    return label

def scale_img(img, ratio=1.0, same_shape=False, gs=32, value=0.447):
    """
    Scale and pad an image tensor, optionally maintaining aspect ratio and padding to gs multiple.

    Args:
        img (torch.Tensor): Input image tensor.
        ratio (float, optional): Scaling ratio.
        same_shape (bool, optional): Whether to maintain the same shape.
        gs (int, optional): Grid size for padding.

    Returns:
        (torch.Tensor): Scaled and padded image tensor.
    """
    if ratio == 1.0:
        return img
    h, w = img.shape[2:]
    s = (int(h * ratio), int(w * ratio))  # new size
    img = F.interpolate(img, size=s, mode="bilinear", align_corners=False)  # resize
    if not same_shape:  # pad/crop img
        h, w = (math.ceil(x * ratio / gs) * gs for x in (h, w))
    return F.pad(img, [0, w - s[1], 0, h - s[0]], value=value)  # value = imagenet mean