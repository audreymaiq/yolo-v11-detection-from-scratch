"""Package the reviewed checkpoint fix and verifier for a fresh Kaggle test checkout."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import textwrap

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-commit", default="HEAD", help="Base available to the Kaggle clone; defaults to HEAD")
    args = parser.parse_args()
    base = subprocess.check_output(["git", "rev-parse", args.base_commit], cwd=ROOT, text=True).strip()
    names = ("src/yolo11/utils/files.py", "src/yolo11/training/trainer.py", "src/yolo11/utils/torch_utils.py",
             "tests/test_checkpoint_io.py", "tests/test_checkpoint_io_posix.py", "tests/test_resume.py",
             "tools/verify_resume.py")
    payload = {}
    for name in names:
        previous = subprocess.run(["git", "show", f"{base}:{name}"], cwd=ROOT, capture_output=True)
        before = previous.stdout.decode("utf-8").replace("\r\n", "\n") if previous.returncode == 0 else None
        after = (ROOT / name).read_text(encoding="utf-8")
        payload[name] = {
            "before_sha256": hashlib.sha256(before.encode()).hexdigest() if before is not None else None,
            "after_sha256": hashlib.sha256(after.encode()).hexdigest(), "source": after,
        }

    cells = []

    def markdown(source):
        cells.append({"cell_type": "markdown", "id": f"cell-{len(cells)}", "metadata": {},
                      "source": textwrap.dedent(source).strip().splitlines(keepends=True)})

    def code(source):
        source = textwrap.dedent(source).strip() + "\n"
        compile(source, "notebook-cell", "exec")
        cells.append({"cell_type": "code", "id": f"cell-{len(cells)}", "metadata": {},
                      "execution_count": None, "outputs": [], "source": source.splitlines(keepends=True)})

    markdown("""
    # Kiểm chứng bản sửa lưu checkpoint và resume T4 + AMP

    Bật GPU T4 và Internet. Notebook tạo checkout riêng `/kaggle/working/yolo11-atomic-check`,
    áp dụng đúng bản sửa I/O được đóng gói bên dưới sau khi kiểm tra hash từng file.
    Không ghi vào repo COCO hoặc checkpoint training của bạn. Không thay PyTorch của Kaggle.

    Bài thử dùng YOLO11n, head 80 lớp, dữ liệu giả, 10 epoch, ảnh 128, batch 2, nbs 6,
    workers 0; ngắt sau epoch 3, 8, 9 rồi resume bằng tiến trình mới.
    Đây không phải phép đo mAP COCO, tốc độ ảnh 640 hoặc khả năng giữ Output qua session Kaggle.

    Chạy từng cell từ trên xuống. Cell kiểm tra checkpoint sau sửa phải trả về 0 và mọi stage phải pass.
    Chỉ công nhận resume T4 + AMP khi `real_t4_amp_verified` là true.
    """)
    code(f'''
    from pathlib import Path
    from datetime import datetime, timezone
    import hashlib
    import importlib.util
    import json
    import os
    import subprocess
    import sys
    import torch

    assert torch.cuda.is_available(), "Bật GPU trong Settings trước khi chạy."
    assert "T4" in torch.cuda.get_device_name(0), "Bài này yêu cầu NVIDIA T4 thật."
    print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))
    BASE = {base!r}
    REPO = Path("/kaggle/working/yolo11-atomic-check")
    if not REPO.exists():
        subprocess.run(["git", "clone", "https://github.com/audreymaiq/yolo-v11-detection-from-scratch.git", str(REPO)], check=True)
        subprocess.run(["git", "checkout", "--detach", BASE], cwd=REPO, check=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    assert head == BASE, f"Checkout riêng có commit khác dự kiến: {{head}}"
    print("Base commit:", head)
    dependencies = {{"numpy": "numpy", "cv2": "opencv-python", "PIL": "pillow", "yaml": "pyyaml",
                    "tqdm": "tqdm", "matplotlib": "matplotlib", "scipy": "scipy", "polars": "polars", "pytest": "pytest"}}
    missing = [package for module, package in dependencies.items() if importlib.util.find_spec(module) is None]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
    AUDIT = Path("/kaggle/working") / ("yolo11-atomic-audit-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f"))
    AUDIT.mkdir(exist_ok=False)
    ENV = {{**os.environ, "PYTHONPATH": str(REPO / "src"), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}}
    print("Output:", AUDIT)
    ''')
    markdown("""
    Cell sau chứa bản sửa đã đóng gói. Nó chỉ chấp nhận file gốc có hash đúng, hoặc bản sửa giống hệt.
    Nếu repo khác dự kiến, cell dừng thay vì ghi đè. Mọi file đều được kiểm tra trước khi bắt đầu ghi.
    """)
    code('PAYLOAD = json.loads(' + repr(json.dumps(payload, ensure_ascii=True)) + ')\n' + textwrap.dedent('''
    def source_hash(path):
        return hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest() if path.exists() else None

    for name, item in PAYLOAD.items():
        assert source_hash(REPO / name) in (item["before_sha256"], item["after_sha256"]), f"File khác dự kiến: {name}"
        assert hashlib.sha256(item["source"].encode()).hexdigest() == item["after_sha256"]
    for name, item in PAYLOAD.items():
        path = REPO / name
        if source_hash(path) != item["after_sha256"]:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(item["source"], encoding="utf-8")
        assert source_hash(path) == item["after_sha256"]
        print(name, item["after_sha256"])
    manifest = {name: {k: v for k, v in item.items() if k != "source"} for name, item in PAYLOAD.items()}
    (AUDIT / "source-manifest.json").write_text(json.dumps({"base_commit": BASE, "files": manifest}, indent=2))
    VERIFIER = REPO / "tools/verify_resume.py"
    '''))
    markdown("""
    Kiểm tra lỗi ghi, serialize, flush, fsync và replace; kiểm tra cả last, best, checkpoint theo epoch
    và strip_optimizer. Trên Kaggle Linux, kiểm tra mode/umask, symlink và fsync thư mục phải chạy;
    các test chỉ dành cho reader lock thật trên Windows được skip là bình thường.
    test_resume.py chạy thêm vài lượt train nhỏ trên CPU (vài phút): resume sau khi ghi checkpoint thất bại
    phải cho results.csv và weights giống hệt lượt chạy liên tục.
    """)
    code('''
    unit = subprocess.run([sys.executable, "-m", "pytest", "tests/test_checkpoint_io.py", "tests/test_checkpoint_io_posix.py",
                           "tests/test_resume.py",
                           "-q", "--tb=short",
                           "--basetemp", str(AUDIT / "pytest-tmp"), "--junitxml", str(AUDIT / "unit-results.xml")],
                          cwd=REPO, env=ENV, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(unit.stdout)
    (AUDIT / "unit-tests.log").write_text(unit.stdout)
    assert unit.returncode == 0, "Kiểm tra I/O chưa đạt. Giữ log để phân tích."
    ''')
    markdown("""
    Tiêm lỗi bằng cách kill đúng tiến trình con tại 4 giai đoạn, cho cả save_model và strip_optimizer.
    Trước replace phải giữ nguyên hash checkpoint cũ; sau replace phải có bản mới hoàn chỉnh.
    Phép thử này kiểm tra kill tiến trình, không mô phỏng máy chủ mất điện hoặc storage Kaggle bị thu hồi.
    """)
    code('''
    checkpoint = subprocess.run([sys.executable, str(VERIFIER), "checkpoint", "--out", str(AUDIT / "checkpoint")],
                                cwd=REPO, env=ENV)
    print("Checkpoint audit return code:", checkpoint.returncode)
    checkpoint_report = json.loads((AUDIT / "checkpoint/report.json").read_text())
    for stage, result in checkpoint_report.get("stages", {}).items():
        print(stage, "pass =", result["pass"], "epoch =", result["last"].get("epoch"),
              "previous unchanged =", result["previous_unchanged"])
    assert checkpoint.returncode == 0 and checkpoint_report["all_last_checkpoints_survived"], "Checkpoint audit chưa đạt."
    ''')
    markdown("""
    Đối chiếu resume với lượt chạy liên tục bằng T4 và AMP thật. So sánh weights FP32, EMA,
    optimizer, scaler, gradient tích lũy, RNG, batch sau augmentation, loss, metric và LR.
    """)
    code('''
    resume = subprocess.run([sys.executable, str(VERIFIER), "resume", "--out", str(AUDIT / "t4-amp")], cwd=REPO, env=ENV)
    print("T4 audit return code:", resume.returncode)
    resume_report = json.loads((AUDIT / "t4-amp/report.json").read_text())
    keys = ("status", "exact_match", "real_t4_amp_verified", "same_batch_trace", "same_losses_metrics_lr",
            "all_validation_ema_unchanged")
    print(json.dumps({key: resume_report.get(key) for key in keys}, indent=2))
    for session in resume_report.get("runtime_sessions", []):
        print("Resume epoch:", session["start_epoch"], "AMP:", session["effective_amp"], "scaler:", session["scaler_enabled"])
    assert resume.returncode == 0 and resume_report["real_t4_amp_verified"], "Resume T4 + AMP chưa đạt."
    ''')
    markdown("""
    Tải ZIP bên dưới rồi gửi lại để phân tích. ZIP chỉ chứa báo cáo và log, không chứa weights .pt.
    Nếu cell kiểm tra phía trên lỗi, vẫn có thể chạy riêng cell này để lấy các log đã có.
    """)
    code('''
    from zipfile import ZipFile, ZIP_DEFLATED
    from IPython.display import FileLink, display

    archive = AUDIT.with_suffix(".zip")
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as output:
        for path in AUDIT.rglob("*"):
            if path.is_file() and path.suffix in {".json", ".jsonl", ".log", ".csv", ".yaml", ".xml"}:
                output.write(path, path.relative_to(AUDIT))
    print(archive)
    display(FileLink(str(archive)))
    ''')
    notebook = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}, "base_commit": base,
        "verifier_sha256": payload["tools/verify_resume.py"]["after_sha256"],
    }, "nbformat": 4, "nbformat_minor": 5}
    destination = ROOT / "tools/kaggle_resume_check.ipynb"
    destination.write_text(json.dumps(notebook, ensure_ascii=True, indent=1) + "\n", encoding="utf-8")
    print(destination, destination.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
