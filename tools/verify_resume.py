"""Verify the existing trainer without modifying its implementation.

Examples (from the repository root):
  python tools/verify_resume.py checkpoint --out /kaggle/working/checkpoint-audit
  python tools/verify_resume.py resume --out /kaggle/working/t4-amp-audit

The resume audit requires a T4 and effective AMP by default. It trains only on a
small generated dataset, kills its own subprocesses at completed checkpoints,
and compares with an uninterrupted run. No production checkpoint is opened.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def environment(device="cpu"):
    return {
        "python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "device": device,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "source_sha256": {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in ("src/yolo11/utils/files.py", "src/yolo11/training/trainer.py",
                         "src/yolo11/utils/torch_utils.py", "tools/verify_resume.py")
        },
    }


def differences(a, b, path="state", limit=12):
    """Exact recursive comparison, including optimizer tensors, RNGs and dtypes."""
    found = []

    def walk(x, y, name):
        if len(found) >= limit:
            return
        if isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor):
            x, y = x.detach().cpu(), y.detach().cpu()
            if x.dtype != y.dtype or x.shape != y.shape or not torch.equal(x, y):
                detail = {"path": name, "shape_a": list(x.shape), "shape_b": list(y.shape)}
                if x.shape == y.shape and x.numel():
                    delta = (x.double() - y.double()).abs()
                    detail["max_abs_diff"] = float(delta.max()) if torch.isfinite(delta).all() else "nonfinite"
                found.append(detail)
        elif isinstance(x, np.ndarray) and isinstance(y, np.ndarray):
            if x.dtype != y.dtype or not np.array_equal(x, y):
                found.append({"path": name, "reason": "NumPy array differs"})
        elif isinstance(x, dict) and isinstance(y, dict):
            if x.keys() != y.keys():
                found.append({"path": name, "reason": "keys differ"})
            for key in x.keys() & y.keys():
                walk(x[key], y[key], f"{name}.{key}")
        elif isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
            if type(x) is not type(y) or len(x) != len(y):
                found.append({"path": name, "reason": "sequence differs"})
            for i, (u, v) in enumerate(zip(x, y)):
                walk(u, v, f"{name}[{i}]")
        elif type(x) is not type(y) or x != y:
            found.append({"path": name, "reason": "value/type differs", "a": repr(x), "b": repr(y)})

    walk(a, b, path)
    return found


def wait_for_kill(ready, value):
    write_json(ready, value)
    while True:
        time.sleep(0.1)


def run_child(job_path, timeout=600):
    """Kill only the subprocess launched here, after its explicit ready barrier."""
    job = json.loads(job_path.read_text(encoding="utf-8"))
    ready = Path(job["ready"])
    if ready.exists():
        raise RuntimeError(f"Unexpected old barrier: {ready}")
    log_path = job_path.with_suffix(".log")
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    print(f"Starting {job_path.name}; log: {log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_child", str(job_path)],
                                stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
        deadline = time.monotonic() + timeout
        try:
            while True:
                if ready.exists():
                    barrier = json.loads(ready.read_text(encoding="utf-8"))
                    proc.kill()
                    proc.wait(timeout=30)
                    print(f"Stopped child at checkpoint barrier: {barrier}", flush=True)
                    return {"killed": True, "returncode": proc.returncode, "barrier": barrier,
                            "log": str(log_path)}
                code = proc.poll()
                if code is not None:
                    if code:
                        raise RuntimeError(f"Child exited {code}; inspect {log_path}")
                    print(f"Completed {job_path.name}", flush=True)
                    return {"killed": False, "returncode": code, "log": str(log_path)}
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Child timed out; inspect {log_path}")
                time.sleep(0.1)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=30)


def checkpoint_writer(job):
    """Interrupt the production atomic writer while saving or finalizing a disposable checkpoint."""
    from yolo11.training.trainer import DetectionTrainer
    from yolo11.utils import files
    from yolo11.utils.torch_utils import strip_optimizer
    from yolo11.utils.torch_utils import EarlyStopping, ModelEMA

    torch.set_num_threads(1)
    torch.manual_seed(7)
    out = Path(job["dir"])
    trainer = DetectionTrainer.__new__(DetectionTrainer)
    trainer.model = torch.nn.Linear(4, 2)
    trainer.ema = ModelEMA(trainer.model)
    trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0.01, momentum=0.9)
    trainer.scaler = torch.amp.GradScaler("cuda", enabled=False)
    trainer.model(torch.ones(2, 4)).sum().backward()
    trainer.optimizer.step()
    trainer.optimizer.zero_grad()
    trainer.model(torch.ones(2, 4)).sum().backward()  # real pending gradients
    trainer.ema.update(trainer.model)
    trainer.stopper = EarlyStopping(10)
    trainer.stopper(1, 0.5)
    trainer.epoch, trainer.last_opt_step = 0, 0
    trainer.best_fitness, trainer.fitness = 0.5, 0.5
    trainer.args = SimpleNamespace(epochs=10)
    trainer.metrics, trainer.provenance = {}, {}
    trainer.wdir = out / "weights"
    trainer.last, trainer.best = trainer.wdir / "last.pt", trainer.wdir / "best.pt"
    trainer.save_period = 1
    trainer.read_results_csv = lambda: {}
    trainer.save_model()
    write_json(out / "baseline.json", {"sha256": hashlib.sha256(trainer.last.read_bytes()).hexdigest(),
                                        "bytes": trainer.last.stat().st_size})
    trainer.epoch = 1
    trainer.fitness = 0.4
    with torch.no_grad():
        for p in trainer.model.parameters():
            p.add_(1)
    original_temporary = files.tempfile.NamedTemporaryFile
    original_replace = files.os.replace
    stage = job["stage"]

    def temporary_file(*args, **kwargs):
        file = original_temporary(*args, **kwargs)
        if Path(kwargs["dir"]) == trainer.wdir and kwargs["prefix"] == f".{trainer.last.name}.":
            if stage == "before_write":
                wait_for_kill(job["ready"], {"stage": stage, "temporary": file.name})
            if stage == "during_write":
                original_write = file.write

                def partial_write(data):
                    count = max(1, len(data) // 2)
                    original_write(data[:count])
                    file.flush()
                    os.fsync(file.fileno())
                    wait_for_kill(job["ready"], {"stage": stage, "temporary": file.name,
                                                "partial_bytes": count})

                file.write = partial_write
        return file

    def replace(source, destination):
        if Path(destination) == trainer.last and stage == "before_replace":
            wait_for_kill(job["ready"], {"stage": stage, "temporary": str(source)})
        result = original_replace(source, destination)
        if Path(destination) == trainer.last and stage == "after_replace":
            wait_for_kill(job["ready"], {"stage": stage})
        return result

    files.tempfile.NamedTemporaryFile = temporary_file
    files.os.replace = replace
    if job["operation"] == "save_model":
        trainer.save_model()
    else:
        strip_optimizer(trainer.last)


def read_checkpoint(path):
    result = {"path": str(path), "bytes": path.stat().st_size,
              "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        result.update(loadable=True, epoch=ckpt["epoch"],
                      has_training_state=bool(ckpt.get("train_state")) and ckpt.get("optimizer") is not None)
    except Exception as exc:
        result.update(loadable=False, error=f"{type(exc).__name__}: {exc}")
    return result


def checkpoint_audit(out):
    result = {"environment": environment(), "scope": "process termination, not host power loss", "stages": {}}
    for operation in ("save_model", "strip_optimizer"):
        for stage in ("before_write", "during_write", "before_replace", "after_replace"):
            directory = out / operation / stage
            directory.mkdir(parents=True)
            job_path = directory / "job.json"
            write_json(job_path, {"mode": "checkpoint", "operation": operation, "stage": stage,
                                  "dir": str(directory), "ready": str(directory / "ready.json")})
            process = run_child(job_path)
            if not process["killed"]:
                raise RuntimeError(f"Fault injection did not reach its barrier: {operation}/{stage}")
            baseline = json.loads((directory / "baseline.json").read_text())
            last = read_checkpoint(directory / "weights/last.pt")
            backup = read_checkpoint(directory / "weights/epoch0.pt")
            expected_epoch = (1 if operation == "save_model" else -1) if stage == "after_replace" else 0
            previous_unchanged = last["sha256"] == baseline["sha256"]
            passed = (last["loadable"] and last["epoch"] == expected_epoch and backup["loadable"]
                      and backup["sha256"] == baseline["sha256"]
                      and (previous_unchanged if stage != "after_replace" else not previous_unchanged)
                      and last["has_training_state"] == (expected_epoch >= 0))
            result["stages"][f"{operation}/{stage}"] = {
                "process": process, "last": last, "periodic_backup": backup,
                "previous_unchanged": previous_unchanged, "expected_epoch": expected_epoch, "pass": passed,
            }
            write_json(out / "report.json", result)
    result["all_last_checkpoints_survived"] = all(v["pass"] for v in result["stages"].values())
    write_json(out / "report.json", result)
    return result


def make_dataset(out, images, classes=80):
    import cv2
    import yaml

    rng = np.random.default_rng(0)
    root = out / "data"
    for split, count in (("train", images), ("val", 8)):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        for i in range(count):
            img = np.full((96, 96, 3), 40, dtype=np.uint8)
            x, y = rng.integers(0, 50, 2)
            cls = i % 2
            img[y:y + 32, x:x + 32] = (200, 60, 60) if cls == 0 else (60, 200, 60)
            cv2.imwrite(str(root / "images" / split / f"{i}.jpg"), img)
            (root / "labels" / split / f"{i}.txt").write_text(
                f"{cls} {(x+16)/96:.8f} {(y+16)/96:.8f} {32/96:.8f} {32/96:.8f}\n")
    path = root / "data.yaml"
    names = ["square", "bar", *[f"class_{i}" for i in range(2, classes)]]
    path.write_text(yaml.safe_dump({"path": str(root), "train": "images/train", "val": "images/val",
                                    "names": names}))
    return path


def training_child(job):
    from yolo11.training.trainer import DetectionTrainer
    from yolo11.utils.torch_utils import unwrap_model

    torch.set_num_threads(1)
    out = Path(job["run_dir"])
    snapshots = out / "audit_snapshots"
    original_setup = DetectionTrainer._setup_train
    original_save = DetectionTrainer.save_model
    original_preprocess = DetectionTrainer.preprocess_batch
    original_validate = DetectionTrainer.validate
    batch_count = {}

    def setup(self):
        original_setup(self)
        if self.save_dir.resolve() != out.resolve():
            raise RuntimeError(f"Unexpected run directory: {self.save_dir}; expected {out}")
        snapshots.mkdir(parents=True, exist_ok=True)
        runtime = {"environment": environment(str(self.device)), "amp_requested": job["config"]["amp"],
                   "effective_amp": self.amp, "scaler_enabled": self.scaler.is_enabled(),
                   "scaler": self.scaler.state_dict(), "start_epoch": self.start_epoch,
                   "workers": self.train_loader.num_workers}
        if job["config"]["amp"] and (not self.amp or not self.scaler.is_enabled()):
            write_json(out / f"runtime-{self.start_epoch}.json", runtime)
            raise RuntimeError("Requested AMP is not effective; this cannot count as an AMP verification")
        if job.get("resume"):
            ckpt = torch.load(job["resume"], map_location="cpu", weights_only=False)
            checks = {
                "model": (unwrap_model(self.model).state_dict(), ckpt["train_state"]["model"]),
                "optimizer": (self.optimizer.state_dict(), ckpt["optimizer"]),
                "scaler": (self.scaler.state_dict(), ckpt["scaler"]),
                "ema": (self.ema.ema.state_dict(), ckpt["ema"].state_dict()),
                "ema_updates": (self.ema.updates, ckpt["updates"]),
                "pending_gradients": (self.resume_grads, ckpt["train_state"]["grads"]),
                "last_opt_step": (self.last_opt_step, ckpt["train_state"]["last_opt_step"]),
            }
            runtime["restore_differences"] = {k: differences(a, b, k) for k, (a, b) in checks.items()}
            if any(runtime["restore_differences"].values()):
                write_json(out / f"runtime-{self.start_epoch}.json", runtime)
                raise RuntimeError("Restored training state differs from checkpoint")
        write_json(out / f"runtime-{self.start_epoch}.json", runtime)

    def preprocess(self, batch):
        batch = original_preprocess(self, batch)
        digest = hashlib.sha256()
        for key in ("img", "cls", "bboxes", "batch_idx"):
            t = batch[key].detach().cpu().contiguous()
            digest.update(key.encode() + str(t.dtype).encode() + repr(list(t.shape)).encode() + t.numpy().tobytes())
        index = batch_count.get(self.epoch, 0)
        batch_count[self.epoch] = index + 1
        item = {"epoch": self.epoch, "batch": index, "input_sha256": digest.hexdigest(),
                "lr": [g["lr"] for g in self.optimizer.param_groups], "scale": self.scaler.get_scale(),
                "accumulate": self.accumulate, "amp": self.amp}
        with (out / "batch_trace.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(item) + "\n")
        return batch

    def validate(self):
        before = {k: v.detach().cpu().clone() for k, v in self.ema.ema.state_dict().items()}
        result = original_validate(self)
        diff = differences(before, self.ema.ema.state_dict(), "ema_after_validation")
        with (out / "validation_audit.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"epoch": self.epoch, "differences": diff}) + "\n")
        if diff:
            raise RuntimeError("Validation modified EMA weights/buffers")
        return result

    def save(self):
        original_save(self)
        if self.epoch in job["snapshot_epochs"]:
            shutil.copyfile(self.last, snapshots / f"epoch{self.epoch}.pt")
        if job["interrupt"] and self.epoch in job["stops"]:
            wait_for_kill(job["ready"], {"epoch": self.epoch, "effective_amp": self.amp,
                                        "scale": self.scaler.get_scale()})

    DetectionTrainer._setup_train = setup
    DetectionTrainer.preprocess_batch = preprocess
    DetectionTrainer.validate = validate
    DetectionTrainer.save_model = save
    overrides = {"resume": job["resume"]} if job.get("resume") else {}
    DetectionTrainer(job["config"], overrides=overrides).train()


def csv_metrics(path):
    with path.open(encoding="utf-8") as f:
        return [{k: v for k, v in row.items() if k != "time"} for row in csv.DictReader(f)]


def resume_audit(out, args):
    from yolo11.cfg import DEFAULT_CFG_DICT

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; T4 + AMP cannot be verified on this host")
    device = torch.device(args.device)
    if not args.allow_non_t4 and (device.type != "cuda" or "T4" not in torch.cuda.get_device_name(device)):
        raise RuntimeError("A real NVIDIA T4 is required; use --allow-non-t4 only for a labeled smoke test")
    stops = [int(e) for e in args.stops.split(",")]
    if not stops or len(stops) != len(set(stops)) or stops != sorted(stops) or not all(0 <= e < args.epochs - 1 for e in stops):
        raise ValueError("--stops must be increasing, unique, zero-based epochs before the final epoch")
    if args.classes < 2 or args.images < 2 or args.epochs < 2:
        raise ValueError("At least two classes, images and epochs are required")
    data = make_dataset(out, args.images, args.classes)
    config = {**DEFAULT_CFG_DICT, "data": str(data), "save_dir": str(out), "model": "yolov11n",
              "epochs": args.epochs, "batch": 2, "nbs": 6, "imgsz": args.imgsz, "workers": args.workers,
              "device": args.device, "amp": args.amp, "cache": False, "plots": False, "save": True,
              "close_mosaic": 2, "save_period": 0, "warmup_epochs": 3, "compile": False,
              "seed": 7, "deterministic": True, "optimizer": "SGD", "cos_lr": True,
              "val": True, "save_json": False, "resume": False}
    result = {"status": "running", "environment": environment(args.device), "config": config,
              "stops_zero_based": stops, "processes": [], "snapshots": {}}
    write_json(out / "report.json", result)
    for name in ("full", "resumed"):
        run_dir = out / name
        resume = None
        for session in range(len(stops) + 1):
            job_path = out / f"{name}-session{session}.json"
            write_json(job_path, {"mode": "train", "config": {**config, "name": name},
                                  "run_dir": str(run_dir), "resume": resume, "interrupt": name == "resumed",
                                  "stops": stops, "snapshot_epochs": [*stops, args.epochs - 1],
                                  "ready": str(out / f"{name}-session{session}-ready.json")})
            process = run_child(job_path, timeout=args.timeout)
            result["processes"].append(process)
            write_json(out / "report.json", result)
            if not process["killed"]:
                break
            resume = str(run_dir / "weights/last.pt")
        else:
            raise RuntimeError("Too many interruptions")
    for epoch in [*stops, args.epochs - 1]:
        a, b = [torch.load(out / name / "audit_snapshots" / f"epoch{epoch}.pt", map_location="cpu",
                           weights_only=False) for name in ("full", "resumed")]
        pairs = {"model_fp32": (a["train_state"]["model"], b["train_state"]["model"]),
                 "ema_fp32": (a["ema"].state_dict(), b["ema"].state_dict()),
                 "optimizer": (a["optimizer"], b["optimizer"]), "scaler": (a["scaler"], b["scaler"]),
                 "ema_updates": (a["updates"], b["updates"]),
                 "pending_gradients": (a["train_state"]["grads"], b["train_state"]["grads"]),
                 "rng": (a["train_state"]["rng"], b["train_state"]["rng"]),
                 "last_opt_step": (a["train_state"]["last_opt_step"], b["train_state"]["last_opt_step"]),
                 "early_stopper": (a["train_state"]["stopper"], b["train_state"]["stopper"]),
                 "train_metrics": (a["train_metrics"], b["train_metrics"])}
        result["snapshots"][str(epoch)] = {k: differences(x, y, k) for k, (x, y) in pairs.items()}
    result["same_batch_trace"] = ((out / "full/batch_trace.jsonl").read_text() ==
                                  (out / "resumed/batch_trace.jsonl").read_text())
    result["same_losses_metrics_lr"] = csv_metrics(out / "full/results.csv") == csv_metrics(out / "resumed/results.csv")
    result["all_validation_ema_unchanged"] = all(
        not json.loads(line)["differences"] for name in ("full", "resumed")
        for line in (out / name / "validation_audit.jsonl").read_text().splitlines())
    result["runtime_sessions"] = [json.loads(p.read_text()) for name in ("full", "resumed")
                                  for p in sorted((out / name).glob("runtime-*.json"))]
    result["exact_match"] = (all(not diff for checks in result["snapshots"].values() for diff in checks.values())
                             and result["same_batch_trace"] and result["same_losses_metrics_lr"]
                             and result["all_validation_ema_unchanged"])
    result["real_t4_amp_verified"] = (not args.allow_non_t4 and args.amp and result["exact_match"]
                                      and all(s["effective_amp"] for s in result["runtime_sessions"]))
    result["status"] = "pass" if result["exact_match"] else "diverged"
    write_json(out / "report.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    ckpt = sub.add_parser("checkpoint")
    ckpt.add_argument("--out", type=Path, required=True)
    resume = sub.add_parser("resume")
    resume.add_argument("--out", type=Path, required=True)
    resume.add_argument("--device", default="cuda:0")
    resume.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    resume.add_argument("--allow-non-t4", action="store_true")
    resume.add_argument("--epochs", type=int, default=10)
    resume.add_argument("--images", type=int, default=24)
    resume.add_argument("--classes", type=int, default=80)
    resume.add_argument("--imgsz", type=int, default=128)
    resume.add_argument("--workers", type=int, default=0)
    resume.add_argument("--stops", default="2,7,8")
    resume.add_argument("--timeout", type=int, default=600, help="Timeout per child session, in seconds")
    child = sub.add_parser("_child")
    child.add_argument("job", type=Path)
    args = parser.parse_args()
    if args.command == "_child":
        job = json.loads(args.job.read_text(encoding="utf-8"))
        (checkpoint_writer if job["mode"] == "checkpoint" else training_child)(job)
        return 0
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)  # refuse to touch an existing run
    try:
        result = checkpoint_audit(out) if args.command == "checkpoint" else resume_audit(out, args)
    except Exception as exc:
        report = out / "report.json"
        result = json.loads(report.read_text()) if report.exists() else {}
        result.update(status="error", error=f"{type(exc).__name__}: {exc}")
        write_json(report, result)
        traceback.print_exc()
        return 1
    print(json.dumps({"report": str(out / "report.json"),
                      **{k: result[k] for k in ("all_last_checkpoints_survived", "status", "exact_match",
                                                "real_t4_amp_verified") if k in result}}, indent=2))
    if args.command == "checkpoint":
        return 0 if result["all_last_checkpoints_survived"] else 2
    return 0 if result["exact_match"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
