"""Recompute every count/threshold metric from saved real detector predictions."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from run_detector import PROJECT, match_detections, group_person_predictions


def recompute(run_name, confidence=None):
    folder = PROJECT / "results/experiments" / run_name
    metrics = json.loads((folder / "metrics.json").read_text())
    if metrics["status"] != "COMPLETED":
        raise RuntimeError(
            "Invalid/incomplete run cannot be recomputed as valid evidence."
        )
    conf = metrics["count_confidence"] if confidence is None else confidence
    rows = json.loads(
        (PROJECT / "results/dataset" / f"{metrics['split']}.json").read_text()
    )
    predictions = json.loads((folder / "predictions.json").read_text())
    by_id = group_person_predictions(predictions, conf)
    results = []
    tp = fp = fn = 0
    for row in rows:
        pred = by_id[row["coco_id"]]
        a, b, c = match_detections(pred, row["boxes"])
        tp += a
        fp += b
        fn += c
        error = len(pred) - row["count"]
        results.append(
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
    n = len(results)
    changes = {
        "exact_match_accuracy": sum(r["error"] == 0 for r in results) / n,
        "mae": sum(r["absolute_error"] for r in results) / n,
        "rmse": math.sqrt(sum(r["error"] ** 2 for r in results) / n),
        "signed_bias": sum(r["error"] for r in results) / n,
        "precision_at_count_conf_and_iou_0_5": tp / (tp + fp) if tp + fp else 0,
        "recall_at_count_conf_and_iou_0_5": tp / (tp + fn) if tp + fn else 0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "count_confidence": conf,
        "person_json_category_id": 1,
        "predictions_recomputed_from_saved_json": True,
        "by_count_bin": {},
    }
    for key in ["0", "1", "2-5", "6+"]:
        subset = [r for r in results if r["count_bin"] == key]
        changes["by_count_bin"][key] = {
            "images": len(subset),
            "mae": sum(r["absolute_error"] for r in subset) / len(subset)
            if subset
            else None,
            "exact_match_accuracy": sum(r["error"] == 0 for r in subset) / len(subset)
            if subset
            else None,
        }
    return changes, results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    args = p.parse_args()
    changes, results = recompute(args.run)
    folder = PROJECT / "results/experiments" / args.run
    metrics = json.loads((folder / "metrics.json").read_text())
    metrics.update(changes)
    (folder / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    with (folder / "count_predictions.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    print(json.dumps(changes, indent=2))


if __name__ == "__main__":
    main()
