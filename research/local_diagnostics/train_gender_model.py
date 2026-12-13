"""Fine-tune YOLOv8n-cls gender classifier on balanced, diverse gender dataset."""

import os
import sys
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import shutil

ROOT = Path(__file__).resolve().parents[3]
DATASET_DIR = ROOT / "tmp/gender_dataset"

def fetch_file_list(subfolder, limit=1000):
    url = f"https://huggingface.co/api/datasets/cledoux42/GenderClassify/tree/main/Gender3/{subfolder}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode())
    return [item["path"] for item in data[:limit]]

def download_image(hf_path, target_path):
    if target_path.exists() and target_path.stat().st_size > 1000:
        return
    url = f"https://huggingface.co/datasets/cledoux42/GenderClassify/resolve/main/{hf_path}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            content = resp.read()
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with open(target_path, "wb") as f:
            f.write(content)
    except Exception as e:
        print(f"Failed {hf_path}: {e}")

def prepare_dataset():
    print("Fetching expanded file lists from Hugging Face dataset...")
    splits = [
        ("train/woman", DATASET_DIR / "train/female", 1000),
        ("train/man", DATASET_DIR / "train/male", 1000),
        ("valid/woman", DATASET_DIR / "val/female", 300),
        ("valid/man", DATASET_DIR / "val/male", 300),
    ]
    
    tasks = []
    for hf_sub, local_dir, limit in splits:
        files = fetch_file_list(hf_sub, limit=limit)
        print(f"Found {len(files)} files for {hf_sub}")
        for path in files:
            fname = Path(path).name
            target = local_dir / fname
            tasks.append((path, target))
            
    print(f"Downloading {len(tasks)} balanced images in parallel...")
    with ThreadPoolExecutor(max_workers=20) as pool:
        list(pool.map(lambda t: download_image(t[0], t[1]), tasks))
            
    train_f = len(list((DATASET_DIR / "train/female").glob("*.jpg")))
    train_m = len(list((DATASET_DIR / "train/male").glob("*.jpg")))
    val_f = len(list((DATASET_DIR / "val/female").glob("*.jpg")))
    val_m = len(list((DATASET_DIR / "val/male").glob("*.jpg")))
    print(f"Dataset ready: Train={train_f} female + {train_m} male, Val={val_f} female + {val_m} male")

def train_and_export():
    from ultralytics import YOLO
    
    base_model_path = ROOT / "Person_Counting_Research/model/gender.pt"
    print(f"Loading base checkpoint: {base_model_path}")
    model = YOLO(str(base_model_path))
    
    print("Starting deep fine-tuning on CPU (8 epochs)...")
    results = model.train(
        data=str(DATASET_DIR),
        epochs=8,
        imgsz=224,
        batch=32,
        device="cpu",
        workers=4,
        project=str(ROOT / "tmp/gender_training"),
        name="finetune_v2",
        exist_ok=True,
        flipud=0.0,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.1,
        save=True,
        verbose=True
    )
    
    best_pt = ROOT / "tmp/gender_training/finetune_v2/weights/best.pt"
    if not best_pt.exists():
        best_pt = ROOT / "tmp/gender_training/finetune_v2/weights/last.pt"
        
    print(f"Trained model saved at: {best_pt}")
    
    # Evaluate on val set
    val_metrics = model.val()
    print(f"Top-1 Accuracy on Validation Set: {val_metrics.top1:.4f}")
    print(f"Top-5 Accuracy on Validation Set: {val_metrics.top5:.4f}")
    
    # Save to model directories
    dest_pt = ROOT / "Person_Counting_Research/model/gender.pt"
    dest_vercel_pt = ROOT / "Person_Counting_Vercel/tools/gender.pt"
    
    shutil.copy(best_pt, dest_pt)
    shutil.copy(best_pt, dest_vercel_pt)
    
    # Export to ONNX opset 17
    print("Exporting trained model to ONNX opset 17...")
    trained_model = YOLO(str(dest_pt))
    onnx_path = trained_model.export(format="onnx", opset=17, imgsz=224, simplify=False)
    
    # Move exported ONNX to destinations
    dest_onnx_research = ROOT / "Person_Counting_Research/model/gender.onnx"
    dest_onnx_vercel = ROOT / "Person_Counting_Vercel/public/models/gender.onnx"
    
    if Path(onnx_path).resolve() != dest_onnx_research.resolve():
        shutil.copy(onnx_path, dest_onnx_research)
    shutil.copy(onnx_path, dest_onnx_vercel)
    
    # Compute sha256 and bytes
    with open(dest_onnx_vercel, "rb") as f:
        onnx_bytes = f.read()
    onnx_sha = hashlib.sha256(onnx_bytes).hexdigest()
    print(f"Exported gender.onnx sha256: {onnx_sha}, length: {len(onnx_bytes)} bytes")
    
    # Update model.json
    model_json_path = ROOT / "Person_Counting_Vercel/public/model.json"
    with open(model_json_path, "r", encoding="utf-8") as f:
        mj = json.load(f)
    mj["gender_onnx_sha256"] = onnx_sha
    mj["gender_onnx_bytes"] = len(onnx_bytes)
    mj["gender_validation_top1"] = float(val_metrics.top1)
    mj["new_training_performed"] = True
    with open(model_json_path, "w", encoding="utf-8") as f:
        json.dump(mj, f, indent=2)
    print("model.json updated with new gender checksum and metrics!")

if __name__ == "__main__":
    prepare_dataset()
    train_and_export()
