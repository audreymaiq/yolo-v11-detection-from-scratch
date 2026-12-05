"""Polygon labels: reading, Instances operations, outline-based boxes after warping, CopyPaste, conversion."""

import random

import cv2
import numpy as np
import pytest
import yaml

from yolo11.data.augment import CopyPaste, RandomPerspective
from yolo11.data.config import load_data_config
from yolo11.data.preprocessor import SEGMENT_POINTS, Instances
from yolo11.data.yolo_dataset import YOLODataset, verify_image_label
from yolo11.utils.bbox_utils import resample_segments, segment2box


def _square(x1, y1, x2, y2):
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)


# ---------------------------------------------------------------- geometry helpers
def test_resample_closes_the_polygon_and_keeps_its_vertices():
    tri = np.array([[0, 0], [4, 0], [0, 3]], np.float32)
    (out,) = resample_segments([tri], n=7)  # 4 closed vertices over 7 samples: every other sample is a vertex
    np.testing.assert_allclose(out[[0, 2, 4, 6]], [[0, 0], [4, 0], [0, 3], [0, 0]])
    np.testing.assert_allclose(out[1], [2, 0])  # midpoint of the first edge


def test_segment2box_uses_only_points_inside_the_image():
    seg = np.array([[-5, 2], [3, 2], [3, 8], [12, 8]], np.float32)
    np.testing.assert_allclose(segment2box(seg, width=10, height=10), [3, 2, 3, 8])
    assert not segment2box(np.array([[-1, -1], [-2, -3]], np.float32), 10, 10).any()


# ---------------------------------------------------------------- Instances
def _instances():
    segs = np.stack(resample_segments([_square(0.1, 0.1, 0.3, 0.3), _square(0.5, 0.5, 0.9, 0.7)], SEGMENT_POINTS))
    return Instances(np.array([[0.2, 0.2, 0.2, 0.2], [0.7, 0.6, 0.4, 0.2]], np.float32), segs, normalized=True)


def test_instances_transform_boxes_and_polygons_together():
    inst = _instances()
    inst.convert_bbox("xyxy")
    inst.denormalize(100, 50)
    inst.add_padding(10, 5)
    inst.fliplr(200)
    for box, seg in zip(inst.bboxes, inst.segments):  # every box still bounds its polygon
        np.testing.assert_allclose(box, [*seg.min(0), *seg.max(0)], atol=1e-4)
    np.testing.assert_allclose(inst.bboxes[0], [200 - 40, 10, 200 - 20, 20], atol=1e-4)


def test_instances_selection_keeps_polygons_in_step():
    inst = _instances()
    one = inst[1]
    assert len(one) == len(one.segments) == 1
    np.testing.assert_allclose(one.segments[0], inst.segments[1])
    inst.convert_bbox("xyxy")
    inst.update(np.array([[0.1, 0.1, 0.3, 0.3], [0.5, 0.5, 0.5, 0.7]], np.float32))  # second box: zero width
    good = inst.remove_zero_area_boxes()
    assert good.tolist() == [True, False] and len(inst.segments) == 1
    with pytest.raises(ValueError):
        Instances.concatenate([_instances(), Instances(np.array([[0.5, 0.5, 0.1, 0.1]], np.float32))])


# ---------------------------------------------------------------- reading labels
def test_polygon_labels_keep_one_outline_per_box(tmp_path):
    img, lbl = tmp_path / "a.jpg", tmp_path / "a.txt"
    cv2.imwrite(str(img), np.zeros((32, 32, 3), np.uint8))
    lbl.write_text(
        "1 0.1 0.2 0.5 0.2 0.5 0.6\n"  # triangle
        "0 0.5 0.5 0.2 0.2\n"  # a box line among polygons: its 4 corners
        "0 0.4 0.4 0.6 0.4 0.6 0.6 0.4 0.6\n"  # the same box as a polygon: a duplicate of the line above
        "1 -0.005 0.1 0.2 0.1 0.2 0.3\n"  # slightly left of the image: clipped, box and outline alike
    )
    _, lb, _, segments, *_, msg = verify_image_label((str(img), str(lbl), "", 2, False))
    assert len(lb) == len(segments) == 3, msg
    for row, seg in zip(lb, segments):
        cx, cy, w, h = row[1:]
        np.testing.assert_allclose([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], [*seg.min(0), *seg.max(0)], atol=1e-6)
    assert "duplicate" in msg and "clipped" in msg
    assert min(seg.min() for seg in segments) >= 0


def test_dataset_mixing_polygon_and_box_files_uses_boxes_only(tmp_path, caplog):
    for split in ("val",):
        (tmp_path / "images" / split).mkdir(parents=True)
        (tmp_path / "labels" / split).mkdir(parents=True)
    for i, line in enumerate(["0 0.1 0.1 0.4 0.1 0.4 0.4 0.1 0.4", "0 0.5 0.5 0.2 0.2"]):
        cv2.imwrite(str(tmp_path / f"images/val/{i}.jpg"), np.zeros((64, 64, 3), np.uint8))
        (tmp_path / f"labels/val/{i}.txt").write_text(line + "\n")
    (tmp_path / "data.yaml").write_text(yaml.safe_dump({"path": str(tmp_path), "val": "images/val", "names": ["a"]}))
    data = load_data_config(tmp_path / "data.yaml")
    with caplog.at_level("WARNING"):
        ds = YOLODataset(data["val"], imgsz=64, augment=False, data=data, batch_size=2)
    assert "mixes polygon and box" in caplog.text
    assert all(len(lb["segments"]) == 0 for lb in ds.labels)


# ---------------------------------------------------------------- RandomPerspective with outlines
def _warp_labels(size, poly, box_only=False):
    segs = None if box_only else np.stack(resample_segments([poly], SEGMENT_POINTS))
    box = np.array([[*poly.min(0), *poly.max(0)]], np.float32)
    return {"img": np.zeros((size, size, 3), np.uint8), "cls": np.zeros((1, 1), np.float32),
            "instances": Instances(box, segs, bbox_format="xyxy", normalized=False)}


def test_rotated_object_gets_the_box_of_its_outline(monkeypatch):
    # rotation by 45 degrees about the image centre, nothing else
    monkeypatch.setattr(random, "uniform", lambda a, b: b)
    rp = RandomPerspective(degrees=45, translate=0.0, scale=0.0, shear=0.0, perspective=0.0)
    tri = np.array([[40, 40], [88, 40], [40, 88]], np.float32)
    out = rp(_warp_labels(128, tri))
    out["instances"].convert_bbox("xyxy")
    box = out["instances"].bboxes[0]
    a = np.deg2rad(45)
    rot = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])  # cv2.getRotationMatrix2D convention
    corners = (tri - 64) @ rot.T + 64
    np.testing.assert_allclose(box, [*corners.min(0), *corners.max(0)], atol=0.05)
    box_only = rp(_warp_labels(128, tri, box_only=True))["instances"]
    box_only.convert_bbox("xyxy")
    w = lambda b: (b[2] - b[0]) * (b[3] - b[1])  # noqa: E731
    assert w(box) < 0.6 * w(box_only.bboxes[0])  # the warped box of the triangle's box is much larger


def test_outline_boxes_keep_small_visible_parts(monkeypatch):
    # translate so only a sliver (5% of the area) of a square stays in the image
    monkeypatch.setattr(random, "uniform", lambda a, b: a)
    rp = RandomPerspective(degrees=0, translate=0.0, scale=0.0, shear=0.0, perspective=0.0, border=(0, 0))
    square = _square(-38, 10, 2, 50)  # 40 px wide, 2 px (5%) inside
    square = _square(-37, 10, 3, 50)  # 3 px inside: above the 2 px minimum, 7.5% of the area
    kept = rp(_warp_labels(64, square))
    dropped = rp(_warp_labels(64, square, box_only=True))
    assert len(kept["cls"]) == 1  # outline boxes: area threshold 0.01
    assert len(dropped["cls"]) == 0  # box labels: area threshold 0.10, as in the reference


# ---------------------------------------------------------------- CopyPaste
def _copy_paste_labels():
    img = np.zeros((64, 64, 3), np.uint8)
    img[:, :32] = (10, 20, 30)
    img[8:24, 4:20] = (200, 0, 0)  # object 0 (left)
    img[40:56, 30:40] = (0, 200, 0)  # object 1: its mirror (24..34) overlaps it
    polys = [_square(4, 8, 20, 24), _square(30, 40, 40, 56)]
    segs = np.stack(resample_segments([p / 64 for p in polys], SEGMENT_POINTS))
    boxes = np.array([[12, 16, 16, 16], [35, 48, 10, 16]], np.float32) / 64
    return {"img": img, "cls": np.array([[0], [1]], np.float32), "instances": Instances(boxes, segs, normalized=True)}


def test_copy_paste_mirrors_only_objects_that_hide_nothing():
    labels = _copy_paste_labels()
    original = labels["img"].copy()
    out = CopyPaste(p=1.0)(labels)
    inst = out["instances"]
    # object 1's mirror covers 6/10 of object 1's box (>= 30%): not eligible. Object 0's mirror covers nothing.
    assert out["cls"].ravel().tolist() == [0, 1, 0]
    np.testing.assert_allclose(inst.bboxes[2], [64 - 20, 8, 64 - 4, 24], atol=1e-4)  # mirrored box, xyxy pixels
    mirrored = cv2.flip(original, 1)
    assert (out["img"][9:23, 45:59] == mirrored[9:23, 45:59]).all()  # inside the pasted outline
    assert (out["img"][:, :32] == original[:, :32]).all()  # elsewhere untouched
    assert len(inst.segments) == 3


def test_copy_paste_pastes_the_least_overlapping_share():
    labels = _copy_paste_labels()
    labels["instances"].segments = labels["instances"].segments.copy()
    out = CopyPaste(p=0.4)(labels)  # 1 eligible object: round(0.4) = 0 pasted
    assert len(out["cls"]) == 2
    out = CopyPaste(p=0.5)(_copy_paste_labels())  # round(0.5) = 0 as well (banker's rounding, as the reference)
    assert len(out["cls"]) == 2


def test_copy_paste_without_outlines_changes_nothing():
    labels = {"img": np.full((32, 32, 3), 7, np.uint8), "cls": np.zeros((1, 1), np.float32),
              "instances": Instances(np.array([[0.2, 0.2, 0.2, 0.2]], np.float32))}
    out = CopyPaste(p=1.0)(labels)
    assert len(out["cls"]) == 1 and (out["img"] == 7).all()


# ---------------------------------------------------------------- full pipeline
def test_polygon_dataset_through_every_augmentation(tmp_path):
    from types import SimpleNamespace

    rng = np.random.default_rng(0)
    (tmp_path / "images/train").mkdir(parents=True)
    (tmp_path / "labels/train").mkdir(parents=True)
    for i in range(8):
        cv2.imwrite(str(tmp_path / f"images/train/{i}.jpg"), rng.integers(0, 255, (96, 128, 3), dtype=np.uint8))
        lines = []
        for _ in range(int(rng.integers(1, 4))):
            cx, cy, r = rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8), rng.uniform(0.05, 0.15)
            t = np.linspace(0, 2 * np.pi, 8, endpoint=False)
            pts = np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1).clip(0, 1)
            lines.append(f"{int(rng.integers(0, 2))} " + " ".join(f"{v:.6f}" for v in pts.ravel()))
        (tmp_path / f"labels/train/{i}.txt").write_text("\n".join(lines) + "\n")
    (tmp_path / "data.yaml").write_text(yaml.safe_dump({"path": str(tmp_path), "train": "images/train",
                                                        "names": ["a", "b"]}))
    data = load_data_config(tmp_path / "data.yaml")
    hyp = SimpleNamespace(mosaic=1.0, mixup=0.5, cutmix=0.5, copy_paste=0.5, copy_paste_mode="flip", scale=0.5,
                          degrees=10.0, translate=0.1, shear=2.0, perspective=0.0, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
                          grayscale=0.0, flipud=0.5, fliplr=0.5)
    ds = YOLODataset(data["train"], imgsz=64, augment=True, hyp=hyp, data=data, batch_size=4)
    assert all(len(lb["segments"]) == len(lb["bboxes"]) > 0 for lb in ds.labels)
    random.seed(0)
    np.random.seed(0)
    samples = [ds[i % len(ds)] for i in range(24)]
    for s in samples:
        assert len(s["cls"]) == len(s["bboxes"]) == len(s["batch_idx"])
        assert s["img"].shape == (3, 64, 64)
    batch = YOLODataset.collate_fn(samples[:4])
    assert len(batch["cls"]) == len(batch["bboxes"]) == len(batch["batch_idx"])


# ---------------------------------------------------------------- conversion
def test_merge_multi_segment_joins_every_part():
    from yolo11.data.convert_coco import merge_multi_segment

    parts = [_square(0, 0, 2, 2), _square(5, 0, 7, 2), _square(10, 0, 12, 2)]
    merged = np.concatenate(merge_multi_segment([p.copy() for p in parts]), 0)
    for p in parts:  # every vertex of every part is on the joined outline
        assert all((np.abs(merged - v).sum(1) < 1e-9).any() for v in p)
    # end parts: their closed outline (4 + 1 points); the middle part is walked out and back (4 + 2 points)
    assert len(merged) == (4 + 1) + (4 + 2) + (4 + 1)


def test_converter_writes_polygons(tmp_path):
    import json

    from yolo11.data.convert_coco import convert_coco_json

    coco = {
        "images": [{"id": 7, "file_name": "a.jpg", "width": 100, "height": 50}],
        "categories": [{"id": 1, "name": "x"}, {"id": 3, "name": "y"}],
        "annotations": [
            {"id": 1, "image_id": 7, "category_id": 3, "bbox": [10, 10, 20, 20], "iscrowd": 0,
             "segmentation": [[10, 10, 30, 10, 30, 30], [40, 10, 50, 10, 50, 20]]},  # two parts
            {"id": 2, "image_id": 7, "category_id": 1, "bbox": [60, 5, 20, 10], "iscrowd": 0, "segmentation": []},
            {"id": 3, "image_id": 7, "category_id": 1, "bbox": [0, 0, 50, 50], "iscrowd": 1,
             "segmentation": {"counts": [0], "size": [50, 100]}},
        ],
    }
    (tmp_path / "a.json").write_text(json.dumps(coco))
    stats = convert_coco_json(tmp_path / "a.json", tmp_path / "out", segments=True)
    assert stats["written"] == 2 and stats["crowd"] == 1 and stats["box_polygons"] == 1
    lines = (tmp_path / "out" / "a.txt").read_text().splitlines()
    first = np.array(lines[0].split()[1:], float).reshape(-1, 2) * [100, 50]
    assert lines[0].split()[0] == "1" and len(first) == 3 + 1 + 3 + 1  # both triangles, joined
    second = np.array(lines[1].split()[1:], float).reshape(-1, 2) * [100, 50]
    np.testing.assert_allclose(second, [[60, 5], [80, 5], [80, 15], [60, 15]])  # no polygon: the box corners
