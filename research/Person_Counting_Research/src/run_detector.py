"""Actually validate a detector, then compute count errors from saved predictions.

Example: python src/run_detector.py --weights model/yolo11n.pt --name pretrained_validation
Precision/recall at confidence 0.25 and IoU .5 are separate from Ultralytics'
best-F1 detection precision/recall. No training or final test is implied.
"""

import argparse
import csv
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from runtime_support import configure_runtime, environment_info

PROJECT = configure_runtime()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def group_person_predictions(predictions, confidence):
    """Custom-dataset Ultralytics JSON uses 1-based category IDs; person is 1."""
    by_image = defaultdict(list)
    for prediction in predictions:
        if prediction["category_id"] == 1 and prediction["score"] >= confidence:
            cid = int(str(prediction["image_id"]).removeprefix("coco_"))
            by_image[cid].append(prediction)
    return by_image


def match_detections(predictions, truth, threshold=0.5):
    matched = set()
    tp = 0
    for p in sorted(predictions, key=lambda r: r["score"], reverse=True):
        x, y, w, h = p["bbox"]
        best = -1
        best_iou = 0
        for j, t in enumerate(truth):
            if j in matched:
                continue
            tx, ty, tw, th = t["xywh"]
            intersection = max(0, min(x + w, tx + tw) - max(x, tx)) * max(
                0, min(y + h, ty + th) - max(y, ty)
            )
            union = w * h + tw * th - intersection
            iou = intersection / union if union else 0
            if iou > best_iou:
                best_iou = iou
                best = j
        if best >= 0 and best_iou >= threshold:
            matched.add(best)
            tp += 1
    return tp, len(predictions) - tp, len(truth) - tp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=PROJECT / "model/yolo11n.pt")
    parser.add_argument("--name", default="pretrained_validation")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()
    if not args.weights.is_absolute():
        args.weights = PROJECT / args.weights
    assert args.weights.is_file(), "Actual checkpoint is missing"
    if args.split == "test":
        frozen = PROJECT / "configs/frozen_selection.json"
        if not frozen.exists():
            raise RuntimeError("Freeze model selection before any test inference.")
        selection = json.loads(frozen.read_text())
        assert selection["frozen"] is True
        actual_sha = sha(args.weights)
        matching = [r for r in selection["models"] if r["weights_sha256"] == actual_sha]
        assert len(matching) == 1, "Checkpoint was not frozen for final evaluation."
        assert (
            args.conf == matching[0]["confidence"]
            and args.imgsz == matching[0]["imgsz"]
        )
        registry = PROJECT / "results/final_test_registry.json"
        if registry.exists() and actual_sha in json.loads(registry.read_text()).get(
            "completed", []
        ):
            raise RuntimeError(
                "This frozen checkpoint has already completed final testing."
            )
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(min(4, torch.get_num_threads()))
    info = environment_info()
    device = (
        ("0" if info["cuda_available"] else "cpu")
        if args.device == "auto"
        else args.device
    )
    rows = json.loads((PROJECT / "results/dataset" / f"{args.split}.json").read_text())
    destination = PROJECT / "results/experiments" / args.name
    destination.mkdir(parents=True, exist_ok=True)
    status_path = destination / "execution.json"
    if (destination / "metrics.json").exists():
        raise RuntimeError(
            "Completed run already exists; choose a new name only for a justified rerun."
        )
    if args.split == "test":
        lock = destination / "test_started.lock"
        if lock.exists():
            raise RuntimeError(
                "Test already started for this run. Inspect status before deliberately resuming."
            )
        lock.write_text(
            "Final evaluation started; do not tune from these labels.", encoding="utf-8"
        )
    status = {
        "status": "RUNNING",
        "operation": "pretrained_or_checkpoint_validation",
        "split": args.split,
        "images": len(rows),
        "weights": str(args.weights),
        "weights_sha256": sha(args.weights),
        "manifest_sha256": sha(PROJECT / "results/dataset" / f"{args.split}.json"),
        "count_confidence": args.conf,
        "nms_iou": 0.7,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "environment": info,
        "device": device,
        "training_performed_in_this_command": False,
    }
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    start = time.perf_counter()
    model = YOLO(str(args.weights))
    batches = [0]

    def progress(validator):
        batches[0] += 1
        if batches[0] % 20 == 0:
            print(
                json.dumps(
                    {
                        "phase": "actual_detector_validation",
                        "batches_completed": batches[0],
                        "seconds": round(time.perf_counter() - start, 1),
                    }
                ),
                flush=True,
            )

    model.add_callback("on_val_batch_end", progress)
    try:
        # Run real detector inference. A very low detection confidence keeps
        # the precision/recall curve available for mAP. The count threshold
        # is applied separately to the saved PERSON predictions below.
        metrics = model.val(
            data=str(PROJECT / "configs/person_dataset.yaml"),
            split="val" if args.split == "validation" else "test",
            device=device,
            batch=args.batch,
            imgsz=args.imgsz,
            conf=0.001,
            iou=0.7,
            classes=[0],
            single_cls=False,
            workers=0,
            save_json=True,
            plots=False,
            project=str(PROJECT / "results/experiments"),
            name=args.name,
            exist_ok=True,
            verbose=False,
        )
        predictions = json.loads((destination / "predictions.json").read_text())
        by_image = group_person_predictions(predictions, args.conf)
        # Compare each predicted count with that image's official person boxes.
        # One-to-one IoU matching also gives threshold-specific TP/FP/FN.
        count_rows = []
        tp = fp = fn = 0
        for row in rows:
            pred = by_image[row["coco_id"]]
            a, b, c = match_detections(pred, row["boxes"])
            tp += a
            fp += b
            fn += c
            error = len(pred) - row["count"]
            count_rows.append(
                {
                    "path": row["path"],
                    "coco_id": row["coco_id"],
                    "ground_truth_count": row["count"],
                    "predicted_count": len(pred),
                    "error": error,
                    "absolute_error": abs(error),
                    "count_bin": "0"
                    if row["count"] == 0
                    else "1"
                    if row["count"] == 1
                    else "2-5"
                    if row["count"] <= 5
                    else "6+",
                }
            )
        with (destination / "count_predictions.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as f:
            w = csv.DictWriter(f, fieldnames=list(count_rows[0]))
            w.writeheader()
            w.writerows(count_rows)
        n = len(count_rows)
        result = {
            "status": "COMPLETED",
            "split": args.split,
            "images": n,
            "exact_match_accuracy": sum(r["error"] == 0 for r in count_rows) / n,
            "mae": sum(r["absolute_error"] for r in count_rows) / n,
            "rmse": math.sqrt(sum(r["error"] ** 2 for r in count_rows) / n),
            "signed_bias": sum(r["error"] for r in count_rows) / n,
            "precision_at_count_conf_and_iou_0_5": tp / (tp + fp) if tp + fp else 0.0,
            "recall_at_count_conf_and_iou_0_5": tp / (tp + fn) if tp + fn else 0.0,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "ultralytics_precision_best_f1": float(metrics.box.mp),
            "ultralytics_recall_best_f1": float(metrics.box.mr),
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
            "speed_ms_per_image": metrics.speed,
            "total_wall_seconds": time.perf_counter() - start,
            "count_confidence": args.conf,
            "person_json_category_id": 1,
            "nms_iou": 0.7,
            "weights_sha256": status["weights_sha256"],
            "manifest_sha256": status["manifest_sha256"],
            "generalization_limit": "Held out from OUR fine-tuning. Original COCO val2017 may have influenced published weights/model development; generic VLM pretraining overlap is unknown.",
        }
        for name in ["0", "1", "2-5", "6+"]:
            subset = [r for r in count_rows if r["count_bin"] == name]
            result.setdefault("by_count_bin", {})[name] = {
                "images": len(subset),
                "mae": sum(r["absolute_error"] for r in subset) / len(subset)
                if subset
                else None,
                "exact_match_accuracy": sum(r["error"] == 0 for r in subset)
                / len(subset)
                if subset
                else None,
            }
        (destination / "metrics.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        status.update(status="COMPLETED", wall_seconds=result["total_wall_seconds"])
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2), flush=True)
    except Exception as exc:
        status.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
