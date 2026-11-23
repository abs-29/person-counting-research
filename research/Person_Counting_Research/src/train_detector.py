"""Fine-tune on ALL verified training images; never silently train on <8,000.

GPU: python src/train_detector.py --experiment yolo11n_640
CPU execution pilot: python src/train_detector.py --experiment cpu_pilot_320 --epochs 1 --imgsz 320 --batch 8 --allow-cpu
Resume an interrupted run: python src/train_detector.py --resume results/experiments/NAME/weights/last.pt
"""

import argparse
import hashlib
import json
import shutil
import time
import os
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from runtime_support import configure_runtime, environment_info

PROJECT = configure_runtime()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", default="yolo11n_640")
    p.add_argument("--epochs", type=int)
    p.add_argument("--imgsz", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument('--weights', type=Path, help='Initial pretrained checkpoint, for example model/yolo11s.pt')
    p.add_argument('--lr0', type=float, help='Recorded initial learning rate')
    p.add_argument('--require-eval-images', type=int, default=0, help='Stop unless validation and test each contain at least this many verified images')
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--resume", type=Path)
    p.add_argument(
        "--warm-start",
        type=Path,
        help="Restart a full epoch from intermediate weights; resets optimizer, not exact resume.",
    )
    p.add_argument("--freeze", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(args.threads)
    # Step 1: refuse to train unless the verified split has at least 8,000
    # unique training images and contains no person crowd-region labels.
    manifest = PROJECT / "results/dataset/train.json"
    rows = json.loads(manifest.read_text())
    assert len(rows) >= 8000 and len({r["coco_id"] for r in rows}) == len(rows)
    assert len({r["sha256"] for r in rows}) == len(rows)
    assert all(not b["iscrowd"] for r in rows for b in r["boxes"])
    for split in ['validation','test']:
        eval_rows = json.loads((PROJECT/'results/dataset'/f'{split}.json').read_text())
        if len(eval_rows) < args.require_eval_images:
            raise RuntimeError(f'{split} has {len(eval_rows)} verified images; requested minimum is {args.require_eval_images}. Prepare additional verified labels first.')
    verification = json.loads(
        (PROJECT / "results/dataset/working_copy_verification.json").read_text()
    )
    assert verification["status"] == "PASS" and verification["splits"]["train"] == len(
        rows
    )
    info = environment_info()
    # Step 2: use a genuine CUDA GPU when present. A CPU run must be requested
    # explicitly because it is much slower than the full GPU experiments.
    if not info["cuda_available"] and not args.allow_cpu:
        raise RuntimeError(
            "No CUDA GPU. Use the supplied Colab notebook, or explicitly --allow-cpu for a bounded CPU execution pilot."
        )
    configs = json.loads((PROJECT / "configs/experiments.json").read_text())
    # Step 3: start with the saved experiment settings and apply CLI overrides.
    selected = next(
        (r for r in configs["experiments"] if r["name"] == args.experiment),
        configs["experiments"][0],
    ).copy()
    for key in ["epochs", "imgsz", "batch", "lr0"]:
        if getattr(args, key) is not None:
            selected[key] = getattr(args, key)
    selected["name"] = args.experiment
    selected["frozen_prefix_layers"] = args.freeze
    selected["cpu_threads"] = args.threads
    destination = PROJECT / "results/experiments" / args.experiment
    destination.mkdir(parents=True, exist_ok=True)
    status_path = destination / "training_execution.json"
    if status_path.exists() and not args.resume:
        previous = json.loads(status_path.read_text())
        if previous["status"] in ["RUNNING", "COMPLETED"]:
            raise RuntimeError(
                "This training run already exists. Resume deliberately or choose a new experiment."
            )
    with manifest.open("rb") as f:
        manifest_hash = hashlib.file_digest(f, "sha256").hexdigest()
    status = {
        "status": "RUNNING",
        "training_images": len(rows),
        "person_positive_training_images": sum(r["count"] > 0 for r in rows),
        "manifest_sha256": manifest_hash,
        "configuration": selected,
        "environment": info,
        "device": "cuda:0" if info["cuda_available"] else "cpu",
        "epoch_events": [],
        "scope": "CPU execution pilot; not a converged model"
        if not info["cuda_available"]
        else "GPU fine-tuning experiment",
        "pid": os.getpid(),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "warm_start": str(args.warm_start) if args.warm_start else None,
        "optimizer_restored": bool(args.resume),
        "batch_progress": {},
    }
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    start = time.perf_counter()
    try:
        weights = (
            args.resume or args.warm_start or args.weights or PROJECT / configs["pretrained_weights"]
        )
        if not weights.is_absolute():
            weights = PROJECT / weights
        assert weights.is_file(), 'Supply an existing verified checkpoint.'
        status['initial_weights'] = str(weights)
        with weights.open('rb') as stream:
            status['initial_weights_sha256'] = hashlib.file_digest(stream,'sha256').hexdigest()
        status_path.write_text(json.dumps(status,indent=2),encoding='utf-8')
        model = YOLO(str(weights))

        # Callbacks are small functions Ultralytics calls during training.
        # They save observable progress; they do not create invented results.
        def epoch_end(trainer):
            repeated_epoch = any(
                event["epoch"] == trainer.epoch + 1 for event in status["epoch_events"]
            )
            status["epoch_events"].append(
                {
                    "event_type": "final_checkpoint_validation"
                    if repeated_epoch
                    else "epoch_validation",
                    "epoch": trainer.epoch + 1,
                    "metrics": {k: float(v) for k, v in trainer.metrics.items()},
                    "loss_items": [float(v) for v in trainer.tloss],
                    "learning_rates": [
                        float(g["lr"]) for g in trainer.optimizer.param_groups
                    ],
                    "wall_seconds": time.perf_counter() - start,
                }
            )
            status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")

        model.add_callback("on_fit_epoch_end", epoch_end)
        batches = [0]

        def train_start(trainer):
            if trainer.device.type == "cpu":
                torch.set_num_threads(args.threads)

        def batch_end(trainer):
            batches[0] += 1
            if batches[0] % 20 == 0:
                progress = {
                    "epoch": trainer.epoch + 1,
                    "batches_completed_in_run": batches[0],
                    "batches_per_epoch": len(trainer.train_loader),
                    "mean_loss_items": [float(v) for v in trainer.tloss],
                    "learning_rates": [
                        float(g["lr"]) for g in trainer.optimizer.param_groups
                    ],
                    "wall_seconds": time.perf_counter() - start,
                }
                status["batch_progress"] = progress
                (destination / "training_live_progress.json").write_text(
                    json.dumps(progress, indent=2), encoding="utf-8"
                )
                with (destination / "batch_progress.jsonl").open(
                    "a", encoding="utf-8"
                ) as f:
                    f.write(json.dumps(progress) + "\n")
                status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
            if batches[0] % 100 == 0:
                folder = destination / "weights"
                folder.mkdir(exist_ok=True)
                snapshot = {
                    "epoch": -1,
                    "model": deepcopy(trainer.ema.ema).half(),
                    "ema": None,
                    "optimizer": None,
                    "train_args": vars(trainer.args),
                    "snapshot_batch": batches[0],
                    "snapshot_kind": "MID_EPOCH_WARM_START_ONLY",
                    "manifest_sha256": manifest_hash,
                }
                temporary = folder / "intermediate.writing.pt"
                torch.save(snapshot, temporary)
                temporary.replace(folder / "intermediate.pt")

        model.add_callback("on_train_start", train_start)
        model.add_callback("on_train_batch_end", batch_end)
        backup = os.environ.get("PERSON_COUNTING_CHECKPOINT_BACKUP")
        if backup:

            def checkpoint_backup(trainer):
                folder = Path(backup) / args.experiment
                folder.mkdir(parents=True, exist_ok=True)
                for name in ["last.pt", "best.pt"]:
                    source = Path(trainer.save_dir) / "weights" / name
                    if source.is_file():
                        shutil.copy2(source, folder / name)
                for name in ["results.csv", "training_execution.json", "args.yaml"]:
                    source = Path(trainer.save_dir) / name
                    if source.is_file():
                        shutil.copy2(source, folder / name)

            model.add_callback("on_model_save", checkpoint_backup)
        # Step 4: this call actually performs forward/backward passes and
        # optimizer updates on every image in the complete training split.
        model.train(
            data=str(PROJECT / "configs/person_dataset.yaml"),
            epochs=selected["epochs"],
            imgsz=selected["imgsz"],
            batch=selected["batch"],
            lr0=selected["lr0"],
            optimizer=selected["optimizer"],
            patience=selected["patience"],
            device=0 if info["cuda_available"] else "cpu",
            workers=0,
            seed=42,
            deterministic=True,
            amp=bool(info["cuda_available"]),
            cache=False,
            save=True,
            save_period=1,
            project=str(PROJECT / "results/experiments"),
            name=args.experiment,
            exist_ok=True,
            resume=bool(args.resume),
            freeze=args.freeze,
            plots=True,
            close_mosaic=0 if selected["epochs"] == 1 else 10,
        )
        best = destination / "weights/best.pt"
        last = destination / "weights/last.pt"
        assert best.is_file() and last.is_file()
        # Prove the saved checkpoint reloads and produces genuine predictions.
        reloaded = YOLO(str(best))
        sample = (
            PROJECT / "data_yolo/images/train" / f"coco_{rows[0]['coco_id']:012d}.jpg"
        )
        prediction = reloaded.predict(
            str(sample),
            device=0 if info["cuda_available"] else "cpu",
            imgsz=selected["imgsz"],
            conf=0.25,
            verbose=False,
        )[0]
        check = {
            "checkpoint": str(best),
            "sample": rows[0]["path"],
            "predicted_count": len(prediction.boxes),
            "reload_and_inference": "PASS",
            "ground_truth_count": rows[0]["count"],
        }
        status.update(
            status="COMPLETED",
            wall_seconds=time.perf_counter() - start,
            best_checkpoint=str(best),
            last_checkpoint=str(last),
            reload_check=check,
        )
        (PROJECT / "model").mkdir(exist_ok=True)
        target = (
            PROJECT
            / "model"
            / (
                "cpu_pilot_best.pt"
                if not info["cuda_available"]
                else args.experiment + "_best.pt"
            )
        )
        shutil.copy2(best, target)
        status["exported_checkpoint"] = str(target)
        with best.open("rb") as f:
            status["best_checkpoint_sha256"] = hashlib.file_digest(
                f, "sha256"
            ).hexdigest()
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        print(json.dumps(status, indent=2), flush=True)
    except Exception as exc:
        status.update(
            status="FAILED",
            error=f"{type(exc).__name__}: {exc}",
            wall_seconds=time.perf_counter() - start,
        )
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
