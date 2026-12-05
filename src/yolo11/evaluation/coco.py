"""Official COCO evaluation (pycocotools) of the predictions a validation run writes to ``predictions.json``.

The published COCO numbers are COCOeval's: crowd regions are ignored, at most 100 detections per image count, and
the 101-point AP is averaged over the categories. ``data.yaml`` points to the ground truth with
``coco_annotations: annotations/instances_val2017.json``; then a validation run writes its detections with the
annotation file's own category and image ids and reports COCOeval's AP next to its own metrics.
"""

import json
import logging
from pathlib import Path

LOGGER = logging.getLogger(__name__)

COCO_KEYS = ("metrics/mAP50-95(COCO)", "metrics/mAP50(COCO)")


class CocoEvaluation:
    """Ids of a COCO annotation file and COCOeval on it.

    Class ``i`` is the ``i``-th category in increasing id order, the mapping ``yolo11 convert-coco`` (and the
    reference converter) uses; the category names must equal the dataset's ``names`` in that order, so a dataset
    converted differently is reported instead of being scored against the wrong categories.

    Args:
        annotation_file (str | Path): COCO ``instances_*.json``.
        names (dict[int, str] | list[str]): The dataset's class names.
    """

    def __init__(self, annotation_file: str | Path, names):
        self.annotation_file = Path(annotation_file)
        if not self.annotation_file.is_file():
            raise FileNotFoundError(f"coco_annotations not found: {self.annotation_file}")
        with open(self.annotation_file, encoding="utf-8") as f:
            data = json.load(f)
        categories = sorted(data["categories"], key=lambda c: c["id"])
        names = list(names.values()) if isinstance(names, dict) else list(names)
        coco_names = [c["name"] for c in categories]
        if coco_names != names:
            mismatch = next((i for i, (a, b) in enumerate(zip(coco_names, names)) if a != b), min(len(names), len(coco_names)))
            raise ValueError(
                f"Class names do not match the categories of {self.annotation_file} in id order "
                f"({len(names)} names, {len(coco_names)} categories; first difference at class {mismatch}). "
                "Labels must map class i to the i-th category by id, as `yolo11 convert-coco` writes them."
            )
        self.category_ids = [c["id"] for c in categories]  # class index -> COCO category id
        self._image_ids = {}
        for image in data["images"]:
            name = Path(image["file_name"]).name
            if name in self._image_ids:
                raise ValueError(f"{self.annotation_file}: several images named {name}")
            self._image_ids[name] = image["id"]

    def image_id(self, image_file: str | Path) -> int:
        """COCO id of an image, looked up by file name."""
        name = Path(image_file).name
        if name not in self._image_ids:
            raise KeyError(f"{name} is not an image of {self.annotation_file}")
        return self._image_ids[name]

    def evaluate(self, predictions_file: str | Path | None, image_files: list[str], classes=None) -> dict[str, float]:
        """COCOeval bbox AP (IoU 0.50:0.95 and 0.50) over ``image_files`` (and only ``classes``, if given)."""
        try:
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval
        except ImportError as e:
            raise ImportError('COCO evaluation needs pycocotools: pip install -e ".[coco]"') from e

        image_ids = sorted({self.image_id(f) for f in image_files})
        if predictions_file is None or not json.loads(Path(predictions_file).read_text(encoding="utf-8")):
            # loadRes cannot take an empty list: no detections score 0
            LOGGER.warning("No detections to evaluate with pycocotools; COCO AP is 0.")
            return dict.fromkeys(COCO_KEYS, 0.0)
        gt = COCO(str(self.annotation_file))
        dt = gt.loadRes(str(predictions_file))
        coco_eval = COCOeval(gt, dt, "bbox")
        coco_eval.params.imgIds = image_ids
        if classes is not None:
            coco_eval.params.catIds = [self.category_ids[int(c)] for c in classes]
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        return {COCO_KEYS[0]: float(coco_eval.stats[0]), COCO_KEYS[1]: float(coco_eval.stats[1])}
