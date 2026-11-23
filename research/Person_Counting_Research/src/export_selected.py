"""Export the frozen selected checkpoint with its actual provenance."""

import hashlib
import json
import shutil
from pathlib import Path

project = Path(__file__).resolve().parents[1]
frozen = json.loads((project / "configs/frozen_selection.json").read_text())
assert frozen["frozen"] is True
selected = frozen["selected"]
source = Path(selected["weights"])
if not source.is_absolute():
    source = project / source
with source.open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == selected["weights_sha256"]
destination = project / "model/best.pt"
shutil.copy2(source, destination)
fine_candidates = [
    row for row in frozen["models"] if "pretrained" not in row["validation_run"]
]
fine_selected = None
if fine_candidates:
    fine_selected = min(
        fine_candidates,
        key=lambda row: (
            row["validation_mae"],
            -row["validation_exact_match_accuracy"],
        ),
    )
    fine_source = Path(fine_selected["weights"])
    if not fine_source.is_absolute():
        fine_source = project / fine_source
    with fine_source.open("rb") as f:
        assert (
            hashlib.file_digest(f, "sha256").hexdigest()
            == fine_selected["weights_sha256"]
        )
    shutil.copy2(fine_source, project / "model/fine_tuned_best.pt")
(project / "model/model_provenance.json").write_text(
    json.dumps(
        {
            "selected": selected,
            "fine_tuned_selected": fine_selected,
            "selected_is_pretrained_baseline": Path(selected["weights"]).name
            == "yolo11n.pt",
            "note": "best means best among actually evaluated candidates under the frozen validation rule, not guaranteed fine-tuned.",
        },
        indent=2,
    ),
    encoding="utf-8",
)
print("Exported frozen selected checkpoint and provenance.")
