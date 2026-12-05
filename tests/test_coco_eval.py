"""pycocotools evaluation: ids taken from the annotation file, crowd regions ignored, plumbing through `yolo11 val`."""

import json

import pytest

pytest.importorskip("pycocotools")

from yolo11.evaluation.coco import COCO_KEYS, CocoEvaluation  # noqa: E402


def _coco(tmp_path, crowd=False):
    data = {
        "images": [{"id": 42, "file_name": "val/a.jpg", "width": 100, "height": 100},
                   {"id": 7, "file_name": "val/b.jpg", "width": 100, "height": 100}],
        "categories": [{"id": 1, "name": "cat"}, {"id": 3, "name": "dog"}],  # non-contiguous ids, as in COCO
        "annotations": [
            {"id": 1, "image_id": 42, "category_id": 3, "bbox": [10, 10, 30, 30], "area": 900, "iscrowd": 0},
            {"id": 2, "image_id": 7, "category_id": 1, "bbox": [50, 50, 20, 40], "area": 800, "iscrowd": 0},
        ],
    }
    if crowd:
        data["annotations"].append({"id": 3, "image_id": 7, "category_id": 1, "bbox": [0, 0, 40, 40], "area": 1600,
                                    "iscrowd": 1, "segmentation": {"counts": [0, 1600], "size": [100, 100]}})
    path = tmp_path / "instances.json"
    path.write_text(json.dumps(data))
    return path


def _predict(tmp_path, dets):
    path = tmp_path / "predictions.json"
    path.write_text(json.dumps([{"image_id": i, "category_id": c, "bbox": b, "score": s} for i, c, b, s in dets]))
    return path


def test_ids_come_from_the_annotation_file(tmp_path):
    coco = CocoEvaluation(_coco(tmp_path), {0: "cat", 1: "dog"})
    assert coco.category_ids == [1, 3]  # class i -> i-th category by id
    assert coco.image_id("D:/data/images/val/a.jpg") == 42
    with pytest.raises(ValueError, match="do not match"):
        CocoEvaluation(_coco(tmp_path), ["dog", "cat"])  # classes in another order: refused, not mis-scored


def test_cocoeval_scores_correct_ids_and_ignores_crowds(tmp_path):
    images = ["x/val/a.jpg", "x/val/b.jpg"]
    perfect = [(42, 3, [10, 10, 30, 30], 0.9), (7, 1, [50, 50, 20, 40], 0.8)]
    coco = CocoEvaluation(_coco(tmp_path, crowd=True), ["cat", "dog"])
    assert coco.evaluate(_predict(tmp_path, perfect), images)[COCO_KEYS[0]] == pytest.approx(1.0)
    swapped = [(42, 1, [10, 10, 30, 30], 0.9), (7, 3, [50, 50, 20, 40], 0.8)]
    assert coco.evaluate(_predict(tmp_path, swapped), images)[COCO_KEYS[0]] == pytest.approx(0.0)
    on_crowd = perfect + [(7, 1, [2, 2, 30, 30], 0.95)]  # most confident detection lies in the crowd region
    assert coco.evaluate(_predict(tmp_path, on_crowd), images)[COCO_KEYS[0]] == pytest.approx(1.0)
    assert coco.evaluate(None, images) == dict.fromkeys(COCO_KEYS, 0.0)
