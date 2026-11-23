"""Package genuine execution outputs and checkpoints; no environment/dataset copy."""

import zipfile
import os
from pathlib import Path

project = Path(__file__).resolve().parents[1]
target = project.parent / "Person_Counting_Executed_Results.zip"
folders = [
    "src",
    "configs",
    "notebooks",
    "app",
    "model",
    "report",
    "results/experiments",
    "results/dataset",
    "results/inference",
    "results/plots",
]
paths = []
for name in folders:
    folder = project / name
    if folder.exists():
        paths.extend(
            p
            for p in folder.rglob("*")
            if p.is_file()
            and "__pycache__" not in p.parts
            and not p.name.endswith(".lock")
        )
paths += list(project.glob("README*.md")) + list(project.glob("requirements*.txt"))
for name in [
    "execution_environment.json",
    "implementation_status.json",
    "final_test_registry.json",
    "app_verification.json",
    "paired_comparison.json",
    "metrics_summary.csv",
    "windows_hardware.json",
    "vlm_resource_check.log",
    "deliverable_verification.json",
    "selection_and_test_console.log",
    "app_integration_console.log",
    "app_server.log",
]:
    path = project / "results" / name
    if path.exists():
        paths.append(path)
with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
    for path in sorted(set(paths)):
        archive.write(path, project.name + "/" + path.relative_to(project).as_posix())
with zipfile.ZipFile(target) as archive:
    assert archive.testzip() is None
print(
    {
        "archive": str(target),
        "bytes": target.stat().st_size,
        "source_images_uploaded": os.environ.get(
            "PERSON_COUNTING_SOURCE_IMAGES_UPLOADED"
        )
        == "1",
        "crc_verification": "PASS",
    }
)
