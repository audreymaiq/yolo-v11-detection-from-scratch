import random

import numpy as np

from yolo11.data.augment import RandomPerspective
from yolo11.data.preprocessor import Instances


def _labels(size: int, box_xywh, mosaic_border=None) -> dict:
    labels = {
        "img": np.full((size, size, 3), 114, np.uint8),
        "cls": np.zeros((1, 1), np.float32),
        "instances": Instances(np.array([box_xywh], np.float32), bbox_format="xywh", normalized=True),
    }
    if mosaic_border is not None:
        labels["mosaic_border"] = mosaic_border
    return labels


def test_zoom_out_keeps_fully_visible_boxes(monkeypatch):
    # Force the smallest scale (s = 0.3) and no translation: the box shrinks but stays fully inside the image,
    # so it must survive box_candidates (area ratio is measured against the scaled source box).
    monkeypatch.setattr(random, "uniform", lambda a, b: a)
    rp = RandomPerspective(degrees=0.0, translate=0.0, scale=0.7, shear=0.0, perspective=0.0)
    out = rp(_labels(64, [0.5, 0.5, 0.5, 0.5]))
    assert len(out["instances"].bboxes) == 1
    assert len(out["cls"]) == 1


def test_translation_is_relative_to_output_size():
    # 2x mosaic canvas (128) cropped back to imgsz=64; translate=0.1 may shift by at most 0.1 * 64 px
    rp = RandomPerspective(degrees=0.0, translate=0.1, scale=0.0, shear=0.0, perspective=0.0)
    random.seed(0)
    for _ in range(200):
        out = rp(_labels(128, [0.5, 0.5, 0.25, 0.25], mosaic_border=(-32, -32)))
        assert out["img"].shape[:2] == (64, 64)
        cx, cy = out["instances"].bboxes[0, :2] * 64  # normalized xywh -> output pixels
        assert abs(cx - 32) <= 6.4 + 1e-3 and abs(cy - 32) <= 6.4 + 1e-3


def test_clip_never_drops_boxes():
    inst = Instances(np.array([[0.5, 0.5, 0.2, 0.2], [1.2, 0.5, 0.1, 0.1]], np.float32), normalized=True)
    inst.clip(1, 1)
    assert len(inst) == 2  # the caller decides what to drop, together with the classes


def _cutmix_sample(fill, boxes_xyxy, cls):
    inst = Instances(np.array(boxes_xyxy, np.float32).reshape(-1, 4), bbox_format="xyxy", normalized=False)
    inst.convert_bbox("xywh")
    inst.normalize(64, 64)
    return {"img": np.full((64, 64, 3), fill, np.uint8), "instances": inst,
            "cls": np.array(cls, np.float32).reshape(-1, 1)}


def _cutmix(areas, img1_boxes, img2_boxes):
    from yolo11.data.augment import CutMix

    cm = CutMix(dataset=None, p=1.0, num_areas=len(areas))
    draws = iter(areas)
    cm._rand_bbox = lambda w, h: next(draws)
    labels = _cutmix_sample(10, img1_boxes, [0] * len(img1_boxes))
    labels["mix_labels"] = [_cutmix_sample(200, img2_boxes, [1] * len(img2_boxes))]
    return cm._mix_transform(labels)


def test_cutmix_never_pastes_over_labelled_objects():
    out = _cutmix([(8, 8, 40, 40)], [[10, 10, 30, 30]], [[12, 12, 36, 36]])
    assert (out["img"] == 10).all()  # rejected cut: image untouched
    assert out["cls"].ravel().tolist() == [0]


def test_cutmix_without_objects_in_the_cut_leaves_the_image():
    out = _cutmix([(40, 40, 60, 60)], [[0, 0, 20, 20]], [[0, 0, 10, 10]])
    assert (out["img"] == 10).all()
    assert out["cls"].ravel().tolist() == [0]


def test_cutmix_pastes_and_labels_an_accepted_cut():
    # first candidate overlaps the img1 object, the second is on background and holds the img2 object
    out = _cutmix([(0, 0, 30, 30), (36, 36, 64, 64)], [[0, 0, 20, 20]], [[30, 30, 60, 60]])
    assert (out["img"][36:64, 36:64] == 200).all() and (out["img"][:36] == 10).all()
    assert out["cls"].ravel().tolist() == [0, 1]
    out["instances"].denormalize(64, 64)
    out["instances"].convert_bbox("xyxy")
    np.testing.assert_allclose(out["instances"].bboxes, [[0, 0, 20, 20], [36, 36, 60, 60]], atol=1e-4)  # clipped


def test_letterbox_without_centering_pads_bottom_right_to_the_exact_shape():
    from yolo11.data.augment import LetterBox

    labels = {"img": np.zeros((48, 64, 3), np.uint8),
              "instances": Instances(np.array([[0.5, 0.5, 0.5, 0.5]], np.float32), normalized=True),
              "cls": np.zeros((1, 1), np.float32)}
    out = LetterBox(new_shape=(64, 64), center=False)(labels)
    assert out["img"].shape[:2] == (64, 64)
    assert (out["img"][48:] == 114).all() and (out["img"][:48] == 0).all()  # image top-left, padding below
    out["instances"].denormalize(64, 64)
    np.testing.assert_allclose(out["instances"].bboxes, [[32, 24, 32, 24]])  # unshifted: no top/left padding
