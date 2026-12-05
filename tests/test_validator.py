"""How detections are scored: original-image space with clipping, COCO matching, no NMS truncation."""

import warnings

import numpy as np
import torch

from yolo11.evaluation.validator import DetectionValidator
from yolo11.postprocessing.nms import non_max_suppression
from yolo11.utils.bbox_utils import scale_boxes


def _validator(tmp_path):
    return DetectionValidator(save_dir=tmp_path, args={"device": "cpu"})


def test_scale_boxes_uses_each_axis_gain(tmp_path):
    # 333x500 resized to 427x640 (each axis rounded up): gains differ per axis
    gain_h, gain_w = 427 / 333, 640 / 500
    box = torch.tensor([[64.0, 42.7, 640.0, 427.0]])
    out = scale_boxes((427, 640), box, (333, 500), ratio_pad=((gain_h, gain_w), (0, 0)))
    torch.testing.assert_close(out, torch.tensor([[50.0, 33.3, 500.0, 333.0]]), atol=1e-3, rtol=0)


def test_coco_matching_gives_ground_truth_to_the_most_confident_detection(tmp_path):
    v = _validator(tmp_path)
    # one GT; det 0 (conf 0.9) overlaps it with IoU 0.6, det 1 (conf 0.5) with IoU 0.9
    iou = torch.tensor([[0.6, 0.9]])
    tp = v.match_predictions(torch.tensor([0.0, 0.0]), torch.tensor([0.0]), iou, conf=torch.tensor([0.9, 0.5])).numpy()
    thr = v.iouv.numpy()
    np.testing.assert_array_equal(tp[0], thr <= 0.6 + 1e-9)  # the confident one takes the GT where it can
    np.testing.assert_array_equal(tp[1], (thr > 0.6 + 1e-9) & (thr <= 0.9 + 1e-9))  # duplicate elsewhere


def test_coco_matching_respects_classes_and_one_match_per_ground_truth(tmp_path):
    v = _validator(tmp_path)
    iou = torch.tensor([[0.8, 0.8, 0.8]])
    tp = v.match_predictions(torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0]), iou, conf=torch.tensor([0.9, 0.7, 0.8]))
    assert not tp[0].any()  # wrong class
    assert tp[2, 0] and not tp[1, 0]  # the more confident of the two same-class duplicates


def test_detection_reaching_into_letterbox_padding_is_clipped_like_predictor(tmp_path):
    """A 640x480 image letterboxed to 640x640 (80 px pad on top): GT touches the image top, the box overshoots 8 px."""
    v = _validator(tmp_path)
    v.device = torch.device("cpu")
    ratio_pad = ((1.0, 1.0), (0.0, 80.0))
    gt_xyxy = torch.tensor([[100.0, 80.0, 300.0, 180.0]])  # letterboxed pixels, top at the image edge (y=80)
    gt_xywh_norm = torch.cat(((gt_xyxy[:, :2] + gt_xyxy[:, 2:]) / 2, gt_xyxy[:, 2:] - gt_xyxy[:, :2]), 1) / 640
    batch = {
        "batch_idx": torch.zeros(1), "cls": torch.zeros(1, 1), "bboxes": gt_xywh_norm,
        "ori_shape": [(480, 640)], "img": torch.zeros(1, 3, 640, 640), "ratio_pad": [ratio_pad], "im_file": ["a.jpg"],
    }
    pred = {"bboxes": torch.tensor([[100.0, 72.0, 300.0, 180.0]]), "conf": torch.tensor([0.9]),
            "cls": torch.tensor([0.0]), "extra": torch.zeros(1, 0)}
    pbatch = v._prepare_batch(0, batch)
    predn = v._prepare_pred(pred, pbatch)
    torch.testing.assert_close(predn["bboxes"], torch.tensor([[100.0, 0.0, 300.0, 100.0]]))  # clipped, original px
    assert v._process_batch(predn, pbatch)["tp"].all()  # IoU 1.0: correct at every threshold up to 0.95


def test_slow_nms_still_returns_every_image(monkeypatch):
    clock = iter(range(0, 10_000, 100))  # every call to time.time() advances 100 s
    monkeypatch.setattr("yolo11.postprocessing.nms.time.time", lambda: next(clock))
    pred = torch.zeros(3, 4 + 2, 5)
    pred[:, :4] = torch.tensor([10.0, 10.0, 4.0, 4.0])[None, :, None] + torch.arange(5.0) * 10  # xywh, apart
    pred[:, 4] = 0.9
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.7)
    assert [len(o) for o in out] == [5, 5, 5]  # no image left without its detections
    assert sum("NMS is slow" in str(x.message) for x in w) == 1


def test_training_validation_leaves_the_ema_weights_untouched(tiny_dataset, tmp_path, monkeypatch):
    """With mixed precision on, validating must not round the EMA (the final model) to half precision."""
    from types import SimpleNamespace

    from yolo11.cfg import DEFAULT_CFG_DICT
    from yolo11.data.config import load_data_config
    from yolo11.data.dataloader import build_dataloader
    from yolo11.data.yolo_dataset import build_yolo_dataset
    from yolo11.registry.model_registry import ModelRegistry
    from yolo11.utils.torch_utils import ModelEMA

    data = load_data_config(tiny_dataset)
    args = {**DEFAULT_CFG_DICT, "imgsz": 64, "device": "cpu", "plots": False, "verbose": False}
    loader = build_dataloader(build_yolo_dataset(SimpleNamespace(**args), data["val"], 2, data, mode="val"), 2, 0, False)
    model = ModelRegistry.get_model("yolov11n", nc=2, verbose=False)
    model.args, model.names = SimpleNamespace(**args), dict(enumerate(data["names"]))
    trainer = SimpleNamespace(device=torch.device("cpu"), data=data, amp=True, ema=ModelEMA(model), model=model,
                              loss_items=torch.zeros(3), label_loss_items=lambda x, prefix: {})
    trainer.ema.ema.names = model.names
    before = {k: v.clone() for k, v in trainer.ema.ema.state_dict().items()}

    v = DetectionValidator(loader, save_dir=tmp_path, args=args)
    monkeypatch.setattr(DetectionValidator, "_use_autocast", lambda self: True)  # mixed precision (bf16 on CPU)
    v(trainer=trainer)
    after = trainer.ema.ema.state_dict()
    assert all(after[k].dtype == t.dtype and torch.equal(after[k], t) for k, t in before.items())
