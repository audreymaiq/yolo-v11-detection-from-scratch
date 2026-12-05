import pytest

from yolo11.data.config import load_data_config


def test_load_data_config_resolves_paths(tiny_dataset):
    data = load_data_config(tiny_dataset)
    assert data["nc"] == 2
    assert data["train"].endswith("train") and data["val"].endswith("val")
    assert data["channels"] == 3


def test_label_cache_is_written_and_reused(tiny_dataset, monkeypatch):
    import gc

    from yolo11.data.yolo_dataset import YOLODataset

    data = load_data_config(tiny_dataset)
    labels_dir = tiny_dataset.parent / "labels"
    for f in labels_dir.glob("*.cache*"):
        f.unlink()

    YOLODataset(data["val"], imgsz=64, augment=False, data=data, batch_size=2)
    assert (labels_dir / "val.cache").is_file()
    assert not list(labels_dir.glob("*.npy"))
    assert gc.isenabled()

    def rescan(*args, **kwargs):
        raise AssertionError("labels were rescanned although a valid cache exists")

    monkeypatch.setattr(YOLODataset, "cache_labels", rescan)
    YOLODataset(data["val"], imgsz=64, augment=False, data=data, batch_size=2)


def test_partial_mosaic_samples_share_keys_and_collate(tiny_dataset):
    import random
    from types import SimpleNamespace

    from yolo11.data.yolo_dataset import YOLODataset

    data = load_data_config(tiny_dataset)
    hyp = SimpleNamespace(
        mosaic=0.5, mixup=0.0, cutmix=0.0, scale=0.5, degrees=0.0, translate=0.1, shear=0.0, perspective=0.0,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, grayscale=0.0, flipud=0.0, fliplr=0.5,
    )
    ds = YOLODataset(data["train"], imgsz=64, augment=True, hyp=hyp, data=data, batch_size=4)
    random.seed(0)
    samples = [ds[i % len(ds)] for i in range(32)]  # p=0.5 over 32 draws mixes both paths
    assert len({tuple(sorted(s)) for s in samples}) == 1
    assert all(s["img"].shape[1:] == (64, 64) for s in samples)
    for b in range(0, len(samples), 4):
        batch = YOLODataset.collate_fn(samples[b : b + 4])
        assert batch["img"].shape == (4, 3, 64, 64)


def test_training_augmentation_follows_mode_not_tta_flag(tiny_dataset):
    from types import SimpleNamespace

    from yolo11.data.yolo_dataset import build_yolo_dataset

    data = load_data_config(tiny_dataset)
    cfg = SimpleNamespace(imgsz=64, augment=False, mosaic=0.0, mixup=0.0, cutmix=0.0)  # augment = TTA flag
    assert build_yolo_dataset(cfg, data["train"], 2, data, mode="train").augment
    assert not build_yolo_dataset(cfg, data["val"], 2, data, mode="val").augment


def test_polygon_labels_become_boxes(tmp_path):
    import cv2
    import numpy as np

    from yolo11.data.yolo_dataset import verify_image_label

    img, lbl = tmp_path / "a.jpg", tmp_path / "a.txt"
    cv2.imwrite(str(img), np.zeros((32, 32, 3), np.uint8))
    lbl.write_text("1 0.1 0.2 0.5 0.2 0.5 0.6 0.1 0.6\n0 0.4 0.4 0.6 0.4 0.6 0.6 0.4 0.6\n")  # two polygons
    im_file, lb, *_, msg = verify_image_label((str(img), str(lbl), "", 2, False))
    assert im_file == str(img), msg  # image kept, not reported as corrupt
    np.testing.assert_allclose(lb, [[1, 0.3, 0.4, 0.4, 0.4], [0, 0.5, 0.5, 0.2, 0.2]], atol=1e-6)  # file order


def test_dataset_item(tiny_dataset):
    from yolo11.data.yolo_dataset import YOLODataset

    data = load_data_config(tiny_dataset)
    ds = YOLODataset(data["val"], imgsz=64, augment=False, data=data, batch_size=2)
    item = ds[0]
    assert item["img"].shape == (3, 64, 64)
    assert item["cls"].shape[1] == 1 and item["bboxes"].shape[1] == 4
    assert len(ds) == 4


def test_truncated_jpeg_is_restored_without_touching_hard_links(tmp_path):
    import os
    from PIL import Image
    from yolo11.data.yolo_dataset import verify_image_label

    image = tmp_path / "bad.jpg"
    label = tmp_path / "bad.txt"
    Image.new("RGB", (32, 32)).save(image)
    contents = image.read_bytes() + b"\x00\x00"  # trailing bytes after the end marker, image data intact
    image.write_bytes(contents)
    linked = tmp_path / "linked.jpg"
    os.link(image, linked)
    label.write_text("", encoding="utf-8")

    result = verify_image_label((str(image), str(label), "", 1, False))
    assert result[0] == str(image)
    assert result[7] == 0  # corrupt count: the image is kept
    assert "corrupt JPEG restored and saved" in result[8]
    assert image.read_bytes().endswith(b"\xff\xd9")
    assert linked.read_bytes() == contents  # the hard-linked original is left alone
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bad.jpg", "bad.txt", "linked.jpg"]  # no temp file left


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
@pytest.mark.parametrize("orientation", range(1, 9))
def test_exif_size_matches_decoded_image(tmp_path, fmt, orientation):
    import cv2
    from PIL import Image
    from yolo11.data.yolo_dataset import exif_size

    path = tmp_path / f"image.{fmt.lower()}"
    image = Image.new("RGB", (40, 20))
    exif = image.getexif()
    exif[274] = orientation
    image.save(path, fmt, exif=exif.tobytes())
    with Image.open(path) as im:
        im.verify()
        assert exif_size(im) == cv2.imread(str(path)).shape[1::-1]

def test_labels_are_clipped_to_the_image_and_boxes_without_area_dropped(tmp_path):
    import cv2
    import numpy as np

    from yolo11.data.yolo_dataset import verify_image_label

    img, lbl = tmp_path / "a.jpg", tmp_path / "a.txt"
    cv2.imwrite(str(img), np.zeros((32, 32, 3), np.uint8))
    lbl.write_text(
        "0 0.5 0.5 0.3 0.3\n"  # inside: kept bit for bit
        "1 0.4 0.4 0.0 0.2\n"  # zero width: no visible area
        "1 1.005 0.5 0.01 0.2\n"  # entirely in the tolerance band past the right edge: no visible area
        "0 0.99 0.5 0.04 0.2\n"  # overshoots the right edge: clipped to x in [0.97, 1]
        "1 0.859375 0.5 0.28125 0.2\n"  # touches the right edge exactly: kept bit for bit
        "1 0.999219 0.25 0.001563 0.2\n"  # 1 px at the edge of a 640 px image in 6 decimals: x2 = 1 + 5e-7, kept
    )
    im_file, lb, *_, msg = verify_image_label((str(img), str(lbl), "", 2, False))
    assert im_file == str(img), msg
    assert "2 boxes clipped" in msg and "2 boxes without visible area removed" in msg
    lb = lb[np.argsort(lb[:, 1])]
    untouched = np.array([[0, 0.5, 0.5, 0.3, 0.3], [1, 0.859375, 0.5, 0.28125, 0.2], [1, 0.999219, 0.25, 0.001563, 0.2]],
                         np.float32)
    assert lb[[0, 1, 3]].tolist() == untouched.tolist()  # bit for bit: clean datasets keep their fingerprint
    np.testing.assert_allclose(lb[2], [0, 0.985, 0.5, 0.03, 0.2], atol=1e-6)


def test_degenerate_labels_keep_boxes_and_classes_aligned(tmp_path):
    """Boxes and classes stay one-to-one through the val and the non-mosaic train pipelines and through collate."""
    import random
    from types import SimpleNamespace

    import cv2
    import numpy as np
    import yaml

    from yolo11.data.yolo_dataset import YOLODataset

    for split in ("train", "val"):
        (tmp_path / "images" / split).mkdir(parents=True)
        (tmp_path / "labels" / split).mkdir(parents=True)
        for i, extra in enumerate(["1 0.4 0.4 0.0 0.2", "1 1.005 0.5 0.01 0.2", "", ""]):
            cv2.imwrite(str(tmp_path / "images" / split / f"{i}.jpg"), np.full((96, 128, 3), 40, np.uint8))
            (tmp_path / "labels" / split / f"{i}.txt").write_text(f"0 0.5 0.5 0.3 0.3\n{extra}\n")
    (tmp_path / "data.yaml").write_text(yaml.safe_dump({"path": str(tmp_path), "train": "images/train",
                                                        "val": "images/val", "names": ["a", "b"]}))
    data = load_data_config(tmp_path / "data.yaml")
    hyp = SimpleNamespace(mosaic=0.0, mixup=0.0, cutmix=0.0, scale=0.5, degrees=0.0, translate=0.1, shear=0.0,
                          perspective=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, grayscale=0.0, flipud=0.0, fliplr=0.5)
    val = YOLODataset(data["val"], imgsz=64, augment=False, data=data, batch_size=4, rect=True, pad=0.5)
    train = YOLODataset(data["train"], imgsz=64, augment=True, hyp=hyp, data=data, batch_size=4)
    assert all(len(lb["cls"]) == len(lb["bboxes"]) == 1 for lb in val.labels)

    random.seed(0)
    for ds in (val, train):
        samples = [ds[i] for i in range(len(ds))]
        for s in samples:
            assert len(s["cls"]) == len(s["bboxes"]) == len(s["batch_idx"])
        batch = YOLODataset.collate_fn(samples)
        assert len(batch["cls"]) == len(batch["bboxes"]) == len(batch["batch_idx"])


def test_label_cache_from_older_rules_is_rebuilt(tiny_dataset):
    import numpy as np

    from yolo11.data.yolo_dataset import YOLODataset, load_cache_file, save_cache_file

    data = load_data_config(tiny_dataset)
    YOLODataset(data["val"], imgsz=64, augment=False, data=data, batch_size=2)
    cache_path = tiny_dataset.parent / "labels" / "val.cache"
    cache = load_cache_file(cache_path)
    cache.pop("version")
    cache["labels"][0]["cls"] = np.zeros((0, 1), np.float32)  # what an outdated scan might have produced
    cache["labels"][0]["bboxes"] = np.zeros((0, 4), np.float32)
    save_cache_file(cache_path, cache)

    ds = YOLODataset(data["val"], imgsz=64, augment=False, data=data, batch_size=2)
    assert all(len(lb["cls"]) for lb in ds.labels)  # rescanned: every tiny image has objects


def test_validation_images_have_the_scale_and_pixels_prediction_uses(tmp_path):
    """Rectangular val batches only add padding: the content is the image resized as LetterBox resizes it."""
    import cv2
    import numpy as np
    import yaml

    from yolo11.data.augment import LetterBox
    from yolo11.data.image_io import read_image, to_model_channels
    from yolo11.data.yolo_dataset import YOLODataset

    rng = np.random.default_rng(0)
    (tmp_path / "images/val").mkdir(parents=True)
    (tmp_path / "labels/val").mkdir(parents=True)
    for i, (h, w) in enumerate([(333, 500), (480, 640), (640, 640), (37, 913), (640, 481)]):
        cv2.imwrite(str(tmp_path / f"images/val/{i}.png"), rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
        (tmp_path / f"labels/val/{i}.txt").write_text("0 0.5 0.5 0.5 0.5\n")
    (tmp_path / "data.yaml").write_text(yaml.safe_dump({"path": str(tmp_path), "val": "images/val", "names": ["a"]}))
    data = load_data_config(tmp_path / "data.yaml")
    for batch in (1, 4):
        ds = YOLODataset(data["val"], imgsz=320, augment=False, data=data, batch_size=batch, rect=True, pad=0.5)
        for i in range(len(ds)):
            s = ds[i]
            (gain_h, gain_w), (px, py) = s["ratio_pad"]
            h0, w0 = s["ori_shape"]
            r = min(320 / h0, 320 / w0)
            uw, uh = round(w0 * r), round(h0 * r)
            assert (gain_h, gain_w) == (uh / h0, uw / w0)  # long side 320, whatever the batch shape
            val = s["img"].permute(1, 2, 0).numpy()[int(py):int(py) + uh, int(px):int(px) + uw]
            lb = LetterBox(new_shape=(320, 320))(image=to_model_channels(read_image(s["im_file"]), 3))
            top, left = int(round((320 - uh) / 2 - 0.1)), int(round((320 - uw) / 2 - 0.1))
            np.testing.assert_array_equal(val, lb[top:top + uh, left:left + uw])
