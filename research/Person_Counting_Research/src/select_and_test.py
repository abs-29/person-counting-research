"""Tune count confidence on validation, freeze, then evaluate each model once."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from recompute_count_metrics import recompute
from runtime_support import configure_runtime

PROJECT = configure_runtime()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--execute-test", action="store_true")
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    destination = PROJECT / "configs/frozen_selection.json"
    registry = PROJECT / "results/final_test_registry.json"
    if registry.exists():
        raise RuntimeError(
            "Final test was already started. Do not tune/reselect using its results."
        )
    candidates = []
    manifest_hashes = set()
    configuration = json.loads((PROJECT / "configs/experiments.json").read_text())
    for run in args.runs:
        folder = PROJECT / "results/experiments" / run
        metrics = json.loads((folder / "metrics.json").read_text())
        status = json.loads((folder / "execution.json").read_text())
        assert metrics["status"] == "COMPLETED" and metrics["split"] == "validation"
        manifest_hashes.add(metrics["manifest_sha256"])
        values = []
        for confidence in configuration["count_confidence_candidates"]:
            changes, _ = recompute(run, confidence)
            values.append(
                {
                    "confidence": confidence,
                    "mae": changes["mae"],
                    "exact_match_accuracy": changes["exact_match_accuracy"],
                }
            )
        best = min(
            values,
            key=lambda r: (r["mae"], -r["exact_match_accuracy"], r["confidence"]),
        )
        weight_path = Path(status["weights"])
        if not weight_path.is_file():
            # Relocate an archived run from another OS/project directory.
            possible = PROJECT / "model" / weight_path.name
            assert possible.is_file(), "Checkpoint referenced by run is missing"
            weight_path = possible
        try:
            relative = weight_path.relative_to(PROJECT).as_posix()
        except ValueError:
            relative = str(weight_path)
        candidates.append(
            {
                "validation_run": run,
                "weights": relative,
                "weights_sha256": metrics["weights_sha256"],
                "confidence": best["confidence"],
                "validation_mae": best["mae"],
                "validation_exact_match_accuracy": best["exact_match_accuracy"],
                "confidence_search": values,
                "imgsz": status["imgsz"],
            }
        )
    assert len(manifest_hashes) == 1, (
        "Compared systems must use exactly the same validation image manifest."
    )
    assert len({r["weights_sha256"] for r in candidates}) == len(candidates), (
        "Compare each checkpoint once."
    )
    assert len({r["imgsz"] for r in candidates}) == 1, (
        "Evaluate all compared systems at the same resolution."
    )
    winner = min(
        candidates,
        key=lambda r: (r["validation_mae"], -r["validation_exact_match_accuracy"]),
    )
    frozen = {
        "frozen": True,
        "selection_used_test_predictions": False,
        "models": candidates,
        "selected": winner,
        "imgsz": winner["imgsz"],
        "count_confidence": winner["confidence"],
        "selection_rule": "minimum validation count MAE, then maximum exact-match accuracy; same validation images",
        "test_scope": "held out from our fine-tuning, not guaranteed unseen in foundation-model development",
    }
    destination.write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    print(json.dumps(frozen, indent=2), flush=True)
    if args.execute_test:
        registry.write_text(
            json.dumps(
                {"status": "RUNNING", "models": candidates, "completed": []}, indent=2
            ),
            encoding="utf-8",
        )
        for i, row in enumerate(candidates):
            command = [
                sys.executable,
                str(PROJECT / "src/run_detector.py"),
                "--weights",
                row["weights"],
                "--name",
                f"final_test_{row['validation_run']}",
                "--split",
                "test",
                "--conf",
                str(row["confidence"]),
                "--imgsz",
                str(row["imgsz"]),
                "--device",
                args.device,
            ]
            subprocess.run(command, check=True, cwd=PROJECT)
            saved = json.loads(registry.read_text())
            saved["completed"].append(row["weights_sha256"])
            registry.write_text(json.dumps(saved, indent=2), encoding="utf-8")
        saved = json.loads(registry.read_text())
        saved["status"] = "COMPLETED"
        registry.write_text(json.dumps(saved, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
