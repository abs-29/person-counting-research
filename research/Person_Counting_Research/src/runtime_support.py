"""Small cross-platform helpers. No system settings or DLL files are modified."""

import json
import os
import platform
import sys
from pathlib import Path

DLL_HANDLES = []


def configure_runtime():
    # Codex's Windows Python is portable. Its bundled Poppler directory already
    # contains Microsoft's C++ runtime, which PyTorch also needs. Keep the DLL
    # search handle alive for this process. Normal Python installs need VC++ 2015+.
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        candidates = [Path(sys.base_prefix).parent / "native/poppler/Library/bin"]
        if os.environ.get("RESEARCH_DLL_DIR"):
            candidates.insert(0, Path(os.environ["RESEARCH_DLL_DIR"]))
        for candidate in candidates:
            if (candidate / "msvcp140.dll").is_file():
                DLL_HANDLES.append(os.add_dll_directory(str(candidate)))
    project = Path(__file__).resolve().parents[1]
    (project / "results/yolo_settings").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(project / "results/yolo_settings"))
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    return project


def environment_info():
    project = configure_runtime()
    import torch
    import psutil
    import ultralytics

    info = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "ram_total_bytes": psutil.virtual_memory().total,
        "ram_available_bytes": psutil.virtual_memory().available,
        "gpus": [],
        "source_images_uploaded": os.environ.get(
            "PERSON_COUNTING_SOURCE_IMAGES_UPLOADED"
        )
        == "1",
    }
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        info["gpus"].append(
            {"index": i, "name": props.name, "vram_bytes": props.total_memory}
        )
    return info


if __name__ == "__main__":
    project = configure_runtime()
    info = environment_info()
    path = project / "results/execution_environment.json"
    path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))
