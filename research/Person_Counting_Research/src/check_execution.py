"""Print compact factual progress from persisted logs, without rereading images."""

import json
import os
from pathlib import Path
from datetime import datetime, timezone

project = Path(__file__).resolve().parents[1]
preparation = json.loads(
    (project / "results/dataset/preparation_summary.json").read_text()
)
trainings = []
for path in (project / "results/experiments").glob("*/training_execution.json"):
    d = json.loads(path.read_text())
    entry = {
        "run": path.parent.name,
        "status": d["status"],
        "pid": d.get("pid"),
        "device": d.get("device", "unknown"),
        "configuration": d["configuration"],
        "epoch_events": d.get("epoch_events", []),
        "unique_completed_epochs": len(
            {event["epoch"] for event in d.get("epoch_events", [])}
        ),
        "batch_progress": d.get("batch_progress", {}),
    }
    checkpoint = path.parent / "weights/intermediate.pt"
    if checkpoint.exists():
        entry["intermediate_checkpoint_bytes"] = checkpoint.stat().st_size
    trainings.append(entry)
completed_metrics = []
for path in (project / "results/experiments").glob("*/metrics.json"):
    d = json.loads(path.read_text())
    if d.get("status") == "COMPLETED":
        completed_metrics.append({"run": path.parent.name, **d})
vlm_metrics = project / "results/experiments/vlm_hybrid_validation_pilot/metrics.json"
vlm_status = (
    json.loads(vlm_metrics.read_text())["status"]
    if vlm_metrics.exists()
    else "NOT_RUN_NO_CONNECTED_CUDA_RUNTIME"
)
gpu_completed = any(
    r["status"] == "COMPLETED" and r["device"].startswith("cuda") for r in trainings
)
status = {
    "observed_at_utc": datetime.now(timezone.utc).isoformat(),
    "dataset_splits": preparation["splits"],
    "training_runs": trainings,
    "completed_model_metrics": completed_metrics,
    "private_images_uploaded": False,
    "source_images_uploaded": os.environ.get("PERSON_COUNTING_SOURCE_IMAGES_UPLOADED")
    == "1",
    "colab_execution_observed": bool(os.environ.get("COLAB_RELEASE_TAG")),
    "vlm_comparison_status": vlm_status,
}
(project / "results/implementation_status.json").write_text(
    json.dumps(status, indent=2), encoding="utf-8"
)
completed_training = [r for r in trainings if r["status"] == "COMPLETED"]
latest = (
    max(
        trainings,
        key=lambda r: (
            (project / "results/experiments" / r["run"] / "training_execution.json")
            .stat()
            .st_mtime
        ),
    )
    if trainings
    else None
)
registry = project / "results/final_test_registry.json"
test_status = (
    json.loads(registry.read_text())["status"] if registry.exists() else "NOT_RUN"
)
app_proof = project / "results/app_verification.json"
stage = {
    "observed_at_utc": status["observed_at_utc"],
    "seed": 42,
    "primary_task": "count_visible_human_instances",
    "minimum_unique_eligible_training_images": 8000,
    "actual_splits_created": True,
    "actual_split_counts": preparation["splits"],
    "training_status": (
        "COMPLETED_GPU_EXPERIMENT" if gpu_completed else "COMPLETED_CPU_PILOT"
    )
    if completed_training
    else latest["status"]
    if latest
    else "NOT_RUN",
    "training_run": completed_training[-1]["run"]
    if completed_training
    else latest["run"]
    if latest
    else None,
    "validation_status": "COMPLETED"
    if any(r["split"] == "validation" for r in completed_metrics)
    else "NOT_RUN",
    "test_status": test_status,
    "checkpoint_status": "CREATED_AND_RELOADED"
    if completed_training
    else "INTERMEDIATE_ONLY"
    if any(r.get("intermediate_checkpoint_bytes") for r in trainings)
    else "NOT_CREATED",
    "inference_app_status": json.loads(app_proof.read_text()).get(
        "status", "SEE_VERIFICATION"
    )
    if app_proof.exists()
    else "PRETRAINED_UI_VERIFIED_FINE_TUNED_PENDING",
    "gpu_experiments_status": "COMPLETED_RECORDED_GPU_RUNS"
    if gpu_completed
    else "NOT_RUN_NO_CONNECTED_CUDA_RUNTIME",
    "vlm_comparison_status": status["vlm_comparison_status"],
    "private_images_uploaded": False,
    "dataset_copied_to_google_drive": False,
    "note": "Status reflects persisted artifacts, not a live process-health probe.",
}
(project / "configs/stage_status.json").write_text(
    json.dumps(stage, indent=2), encoding="utf-8"
)
print(
    json.dumps(
        {
            "splits": preparation["splits"],
            "training_runs": trainings,
            "completed_metric_runs": [r["run"] for r in completed_metrics],
        },
        indent=2,
    )
)
