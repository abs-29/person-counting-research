"""Exercise the RUNNING local web app through its actual HTTP API.

This is an integration check of uploads, model inference and exported files.
It does not measure accuracy on these two examples or replace held-out testing.
"""

import argparse
import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from gradio_client import Client, handle_file
from inference_policy import policy_for

PROJECT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument(
        "--checkpoint", type=Path, default=PROJECT / "model/yolo11s.pt"
    )
    args = parser.parse_args()
    if not args.checkpoint.is_absolute():
        args.checkpoint = PROJECT / args.checkpoint
    assert args.checkpoint.is_file(), (
        "The real trained checkpoint must exist before app verification."
    )
    rows = json.loads((PROJECT / "results/dataset/validation.json").read_text())
    positive = min((r for r in rows if r["count"] == 1), key=lambda r: r["coco_id"])
    negative = min((r for r in rows if r["count"] == 0), key=lambda r: r["coco_id"])
    client = Client(f"http://127.0.0.1:{args.port}", verbose=False)
    examples = []
    policy=policy_for(args.checkpoint)
    confidence=policy['confidence']
    for row in [positive, negative]:
        image = (
            PROJECT / "data_yolo/images/validation" / f"coco_{row['coco_id']:012d}.jpg"
        )
        outputs = client.predict(
            handle_file(str(image)), api_name="/count_people"
        )
        assert len(outputs) == 6
        processed, count, duration, png, csv_path, json_path = outputs
        payload = json.loads(Path(json_path).read_text())
        assert payload["checkpoint"] == args.checkpoint.name, (
            "Server is using a different checkpoint."
        )
        assert payload["checkpoint_sha256"] == sha(args.checkpoint), (
            "Loaded model hash does not match the requested real checkpoint."
        )
        assert count == payload["total_people_count"] == len(payload["boxes"])
        assert payload['confidence_threshold'] == confidence
        assert payload['input_size']==policy['input_size']
        assert Path(png).is_file() and Path(png).stat().st_size > 0
        with Path(csv_path).open(encoding="utf-8-sig", newline="") as f:
            detections = list(csv.DictReader(f))
        assert len(detections) == count
        evidence = (
            PROJECT / "results/inference" / f"http_check_{policy['source'].removesuffix('.json')}_coco_{row['coco_id']:012d}"
        )
        evidence.mkdir(parents=True, exist_ok=True)
        for original, name in [
            (png, "processed.png"),
            (csv_path, "detections.csv"),
            (json_path, "inference.json"),
        ]:
            shutil.copy2(original, evidence / name)
        examples.append(
            {
                "coco_id": row["coco_id"],
                "input_image": str(image),
                "ground_truth_count": row["count"],
                "app_count": count,
                "elapsed_display": duration,
                "saved_processed_image": str(
                    (evidence / "processed.png").relative_to(PROJECT)
                ),
                "saved_csv": str((evidence / "detections.csv").relative_to(PROJECT)),
                "saved_json": str((evidence / "inference.json").relative_to(PROJECT)),
                "count_box_csv_json_consistency": "PASS",
            }
        )
    proof = {
        "status": "PASS_FIXED_POLICY_APP_HTTP_INTEGRATION",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "url": f"http://127.0.0.1:{args.port}",
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha(args.checkpoint),
        "confidence": confidence,
        "inference_mode":policy['inference_mode'],
        "example_selection": "lowest COCO ID validation example with one person, and with zero people",
        "checks": "real HTTP upload, genuine checkpoint inference, nonempty PNG, count equals boxes and CSV rows and JSON total",
        "examples": examples,
        "public_sharing_enabled": False,
        "source_images_uploaded_to_cloud": False,
        "limitation": "Two functional examples; not an accuracy estimate or replacement for test metrics.",
    }
    (PROJECT / "results/app_verification_v3.json").write_text(
        json.dumps(proof, indent=2), encoding="utf-8"
    )
    print(json.dumps(proof, indent=2))


if __name__ == "__main__":
    main()
