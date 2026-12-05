import numpy as np
import pytest

from yolo11.evaluation.metrics import ap_per_class, compute_ap


def test_partial_recall_does_not_invent_precision_between_last_recall_and_one():
    # One true positive among two targets gives a maximum recall of 0.5: COCO's recall levels 0..0.50 (51 of 101)
    # have precision 1, the levels above are never reached. A curve closed at [0, 0.5, 1] would give about 0.75.
    ap, _, _ = compute_ap(np.array([0.5]), np.array([1.0]))
    assert ap == pytest.approx(51 / 101, abs=1e-12)


def test_ap_follows_cocoeval_on_a_stepped_curve():
    # tp, fp, tp, fp with 4 targets: recall 0.25, 0.25, 0.5, 0.5 and precision 1, 0.5, 0.667, 0.5.
    # COCOeval: envelope 1 up to recall 0.25 (26 levels), 2/3 from 0.26 to 0.50 (25 levels), 0 above.
    recall = np.array([0.25, 0.25, 0.5, 0.5])
    precision = np.array([1.0, 0.5, 2 / 3, 0.5])
    ap, _, _ = compute_ap(recall, precision)
    assert ap == pytest.approx((26 * 1.0 + 25 * 2 / 3) / 101, abs=1e-12)


def test_ap_per_class_with_one_missed_target():
    tp = np.ones((1, 10), dtype=bool)
    result = ap_per_class(tp, np.array([0.9]), np.array([0]), np.array([0, 0]))
    assert result[5].shape == (1, 10)
    np.testing.assert_allclose(result[5], 51 / 101, atol=1e-12)