import torch

from yolo11.registry import ModelRegistry
from yolo11.utils.legacy import install_legacy_aliases


def test_forward_shapes():
    model = ModelRegistry.get_model("yolov11n", ch=3, nc=2, verbose=False).eval()
    with torch.no_grad():
        y, feats = model(torch.zeros(1, 3, 64, 64))
    assert y.shape == (1, 4 + 2, (8 * 8) + (4 * 4) + (2 * 2))
    assert len(feats) == 3
    assert model.stride.tolist() == [8.0, 16.0, 32.0]


def test_scales_build():
    for name in ("yolov11n", "yolov11s"):
        model = ModelRegistry.get_model(name, ch=3, nc=3, verbose=False)
        assert sum(p.numel() for p in model.parameters()) > 1e6


def test_legacy_aliases_resolve_to_current_classes():
    install_legacy_aliases()
    from sgod_model_builder.models.conv import Conv as LegacyConv

    from yolo11.models.conv import Conv

    assert LegacyConv is Conv


def _models(ch_src, ch_dst, src_scale="n"):
    from yolo11.registry import ModelRegistry

    torch.manual_seed(0)
    src = ModelRegistry.get_model(f"yolov11{src_scale}", nc=2, ch=ch_src, verbose=False).eval()
    dst = ModelRegistry.get_model("yolov11n", nc=2, ch=ch_dst, verbose=False).eval()
    dst.load(src, verbose=False)
    return src, dst


def test_rgb_weights_on_a_gray_model_give_the_rgb_model_on_gray_images():
    rgb, gray = _models(3, 1)
    g = torch.rand(2, 1, 64, 64)
    with torch.no_grad():
        torch.testing.assert_close(gray(g)[0], rgb(g.repeat(1, 3, 1, 1))[0], atol=1e-4, rtol=1e-4)


def test_gray_weights_on_an_rgb_model_give_the_gray_model_on_the_gray_conversion():
    gray, rgb = _models(1, 3)
    x = torch.rand(2, 3, 64, 64)  # RGB
    g = (x * torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(1, keepdim=True)  # cv2 BGR2GRAY weights
    with torch.no_grad():
        torch.testing.assert_close(rgb(x)[0], gray(g)[0], atol=1e-4, rtol=1e-4)


def test_first_layer_transfer_handles_other_widths_and_missing_layers():
    _models(3, 1, src_scale="s")  # 32 first-layer filters into 16: no crash, the 16 shared are adapted

    from yolo11.registry import ModelRegistry

    src = ModelRegistry.get_model("yolov11n", nc=2, ch=3, verbose=False)
    sd = {k: v for k, v in src.state_dict().items() if k != "model.0.conv.weight"}
    ModelRegistry.get_model("yolov11n", nc=2, ch=1, verbose=False).load({"model": type("M", (), {
        "float": lambda self: self, "state_dict": lambda self: sd})()}, verbose=False)
