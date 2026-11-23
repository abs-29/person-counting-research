"""Make a portable local package. This does NOT upload anything anywhere."""

import argparse
import zipfile
from pathlib import Path

project = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--include-images", action="store_true")
args = parser.parse_args()
destination = project.parent / (
    "Person_Counting_Colab_Data.zip"
    if args.include_images
    else "Person_Counting_Colab_Code.zip"
)
sources = []
for name in ["src", "configs", "notebooks", "app", "model"]:
    folder = project / name
    if folder.exists():
        sources.extend(
            p
            for p in folder.rglob("*")
            if p.is_file()
            and "__pycache__" not in p.parts
            and p.name != "frozen_selection.json"
        )
sources += [p for p in project.glob("*.txt") if p.name != "requirements-lock-local.txt"]
sources += list(project.glob("README*.md"))
sources += [p for p in (project / "results/dataset").glob("*") if p.is_file()]
if args.include_images:
    sources += [
        p
        for p in (project / "data_yolo").rglob("*")
        if p.is_file() and p.suffix in [".jpg", ".txt"]
    ]
with zipfile.ZipFile(
    destination, "w", zipfile.ZIP_DEFLATED, compresslevel=4
) as archive:
    for path in sorted(set(sources)):
        archive.write(
            path,
            project.name + "/" + path.relative_to(project).as_posix(),
            compress_type=zipfile.ZIP_STORED
            if path.suffix in [".jpg", ".pt"]
            else zipfile.ZIP_DEFLATED,
        )
with zipfile.ZipFile(destination) as archive:
    assert archive.testzip() is None
print(
    {
        "archive": str(destination),
        "bytes": destination.stat().st_size,
        "images_included": args.include_images,
        "data_uploaded": False,
        "crc_verification": "PASS",
    }
)
