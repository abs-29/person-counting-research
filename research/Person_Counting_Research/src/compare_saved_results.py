"""Paired uncertainty estimates from SAVED final predictions; no new inference.

Resample duplicate/source groups as units. These intervals quantify sampling
variation within this benchmark and do not remove COCO model-development overlap.
"""

import argparse
import csv
import json
from pathlib import Path
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]


def counts(run):
    folder = PROJECT / "results/experiments" / run
    metrics = json.loads((folder / "metrics.json").read_text())
    assert metrics["status"] == "COMPLETED" and metrics["split"] == "test"
    with (folder / "count_predictions.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = {int(r["coco_id"]): r for r in csv.DictReader(f)}
    return metrics, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="final_test_pretrained_person_validation")
    parser.add_argument("--fine-tuned", default="final_test_cpu_pilot_validation")
    parser.add_argument("--resamples", type=int, default=10000)
    args = parser.parse_args()
    baseline, base_rows = counts(args.baseline)
    fine, fine_rows = counts(args.fine_tuned)
    assert baseline["manifest_sha256"] == fine["manifest_sha256"]
    manifest = json.loads((PROJECT / "results/dataset/test.json").read_text())
    assert set(base_rows) == set(fine_rows) == {r["coco_id"] for r in manifest}
    groups = {}
    for row in manifest:
        groups.setdefault(str(row["group"]), []).append(row["coco_id"])
    totals = []
    all_abs = []
    all_correct = []
    for ids in groups.values():
        differences = []
        correct = []
        for cid in ids:
            b = base_rows[cid]
            f = fine_rows[cid]
            assert b["ground_truth_count"] == f["ground_truth_count"]
            differences.append(abs(int(f["error"])) - abs(int(b["error"])))
            correct.append(int(int(f["error"]) == 0) - int(int(b["error"]) == 0))
        totals.append([len(ids), sum(differences), sum(correct)])
        all_abs.extend(differences)
        all_correct.extend(correct)
    totals = np.array(totals, dtype=float)
    rng = np.random.default_rng(42)
    differences = []
    # A small loop keeps RAM usage bounded on the local 16 GB PC.
    for _ in range(args.resamples):
        draw = totals[rng.integers(0, len(totals), size=len(totals))].sum(axis=0)
        differences.append([draw[1] / draw[0], draw[2] / draw[0]])
    interval = np.quantile(np.asarray(differences), [0.025, 0.975], axis=0)
    positive = [r["coco_id"] for r in manifest if r["count"] > 0]

    def positive_metrics(rows):
        errors = np.array([int(rows[cid]["error"]) for cid in positive])
        return {
            "images": len(errors),
            "exact_match_accuracy": float(np.mean(errors == 0)),
            "mae": float(np.mean(np.abs(errors))),
            "rmse": float(np.sqrt(np.mean(errors**2))),
        }

    result = {
        "status": "COMPLETED_FROM_SAVED_PREDICTIONS",
        "split": "test",
        "baseline_run": args.baseline,
        "fine_tuned_run": args.fine_tuned,
        "images": len(manifest),
        "resampling_units": len(groups),
        "seed": 42,
        "resamples": args.resamples,
        "method": "paired cluster bootstrap over pre-existing source/duplicate groups; percentile 95% interval",
        "mae_difference_fine_minus_baseline": {
            "estimate": float(np.mean(all_abs)),
            "ci95": [float(v) for v in interval[:, 0]],
            "negative_favors": "fine_tuned",
        },
        "exact_match_difference_fine_minus_baseline": {
            "estimate": float(np.mean(all_correct)),
            "ci95": [float(v) for v in interval[:, 1]],
            "positive_favors": "fine_tuned",
        },
        "person_positive": {
            "baseline": positive_metrics(base_rows),
            "fine_tuned": positive_metrics(fine_rows),
        },
        "limitation": "Sampling uncertainty within this held-out COCO subset; not evidence of independent external-domain generalization.",
    }
    (PROJECT / "results/paired_comparison.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
