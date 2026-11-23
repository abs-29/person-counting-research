"""Write a real, portable Colab notebook using the same executed Python scripts."""

import json
from pathlib import Path

project = Path(__file__).resolve().parents[1]
cells = []


def markdown(text):
    cells.append(
        {
            "id": f"cell_{len(cells):03d}",
            "cell_type": "markdown",
            "metadata": {},
            "source": text.splitlines(True),
        }
    )


def code(text):
    cells.append(
        {
            "cell_type": "code",
            "id": f"cell_{len(cells):03d}",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": text.splitlines(True),
        }
    )


markdown("""# Person Counting: actual training and evaluation

এই notebook রান না হওয়া পর্যন্ত training completed নয়। প্রথমে Runtime → Change runtime type → GPU নিন।
Images আপনার local prepared dataset থেকেই নেওয়া হবে। Google Drive থেকে images download/mount করার কোনো cell নেই।
Cloud GPU ব্যবহার করতে নির্বাচিত local archive সরাসরি Colab runtime-এ upload করতে হবে; নিচের upload cell **আপনি চালালে** সেটি data স্থানান্তর করবে। কোনো automatic upload করা হয়নি।

Local PC-তে `python src/package_for_colab.py --include-images` চালিয়ে archive বানান। Colab runtime ephemeral; checkpoints ও logs download করে local PC-তে রাখুন। Authorized persistent backup directory থাকলে পরে সেটি নির্দিষ্ট করতে পারবেন।
""")
markdown("## 1. GPU runtime পরীক্ষা এবং local archive নির্বাচন")
code("""from pathlib import Path
import zipfile, subprocess, shutil, os
from google.colab import files

assert shutil.which('nvidia-smi'), 'প্রথমে Colab-এ GPU runtime নির্বাচন করুন; এখনো dataset upload শুরু হয়নি।'
subprocess.run(['nvidia-smi'], check=True)
# Choose Person_Counting_Colab_Data.zip from YOUR Windows PC.
uploaded = files.upload()
archives = [name for name in uploaded if name.endswith('.zip')]
assert len(archives) == 1, 'Select exactly one prepared project archive.'
destination = Path('/content').resolve()
with zipfile.ZipFile(archives[0]) as archive:
    for member in archive.infolist():
        target = (destination / member.filename).resolve()
        assert target == destination or destination in target.parents, 'Unsafe ZIP path'
    archive.extractall(destination)
del uploaded  # Free the in-memory ZIP bytes after extraction.
os.environ['PERSON_COUNTING_SOURCE_IMAGES_UPLOADED'] = '1'
PROJECT = Path('/content/Person_Counting_Research')
assert (PROJECT/'data_yolo/images/train').is_dir()
%cd /content/Person_Counting_Research
""")
markdown("## 2. Dependencies ও actual GPU/VRAM যাচাই")
markdown(
    "Pinned CUDA stack: [official PyTorch 2.9.0 install instructions](https://pytorch.org/get-started/previous-versions/#v290). Setup cell-টি torch import করার আগে চালান।"
)
code("""%pip install -q torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 --index-url https://download.pytorch.org/whl/cu126
%pip install -q ultralytics==8.3.228 numpy==2.2.6 opencv-python==4.11.0.86 ijson==3.4.0.post0 gradio==5.49.1
import sys, torch, subprocess
sys.path.insert(0, str(PROJECT/'src'))
from runtime_support import environment_info
def run_script(script, *arguments):
    # check=True stops the notebook if a real training/evaluation command fails.
    subprocess.run([sys.executable, str(PROJECT/'src'/script), *map(str, arguments)], check=True, cwd=PROJECT)
environment = environment_info()
print(environment)
assert torch.cuda.is_available(), 'GPU is not connected. Enable a GPU runtime first.'
assert torch.cuda.get_device_properties(0).total_memory >= 6*1024**3, 'Insufficient VRAM for these default experiments.'
run_script('runtime_support.py')
""")
markdown("## 3. Minimum 8,000 labels, split leakage ও local image checksums যাচাই")
code("""import json, hashlib, csv, yaml
splits = {s: json.loads((PROJECT/'results/dataset'/f'{s}.json').read_text()) for s in ['train','validation','test']}
assert len(splits['train']) >= 8000
for field in ['coco_id','sha256','pixel_sha256','dhash','group']:
    ids = {s:{r[field] for r in rows} for s,rows in splits.items()}
    assert not (ids['train'] & ids['validation'] or ids['train'] & ids['test'] or ids['validation'] & ids['test']), field
for split, rows in splits.items():
    for row in rows:
        image = PROJECT/'data_yolo/images'/split/f"coco_{row['coco_id']:012d}.jpg"
        label = PROJECT/'data_yolo/labels'/split/f"coco_{row['coco_id']:012d}.txt"
        with image.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest() == row['sha256']
        assert label.is_file()
        assert len(label.read_text().splitlines()) == row['count']
config = {'path':str(PROJECT/'data_yolo'),'train':'images/train','val':'images/validation','test':'images/test','names':{0:'person'}}
(PROJECT/'configs/person_dataset.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
print({s:len(rows) for s,rows in splits.items()})
""")
markdown("## 4. Pretrained baseline: validation only, actual inference")
code("""run_script('run_detector.py', '--weights', 'model/yolo11n.pt', '--name', 'pretrained_validation_gpu', '--device', 0, '--imgsz', 640, '--batch', 8)
assert (PROJECT/'results/experiments/pretrained_validation_gpu/metrics.json').is_file()
""")
markdown("""## 5. দুইটি GPU fine-tuning experiment

প্রতি epoch-এ `results.csv`, best/last/periodic checkpoints এবং `training_execution.json` থাকবে।
Runtime disconnect হলে unsaved Colab files হারাতে পারে। `CHECKPOINT_BACKUP_DIR` কেবল নিজের ইতোমধ্যে-authorized persistent mount থাকলে দিন; Google Drive auto-mount হয় না।
""")
code("""import os
# Optional: an already authorized persistent directory. No cloud is mounted automatically.
CHECKPOINT_BACKUP_DIR = None
if CHECKPOINT_BACKUP_DIR:
    os.environ['PERSON_COUNTING_CHECKPOINT_BACKUP'] = str(CHECKPOINT_BACKUP_DIR)

run_script('train_detector.py', '--experiment', 'yolo11n_640')
assert (PROJECT/'results/experiments/yolo11n_640/weights/best.pt').is_file()
run_script('run_detector.py', '--weights', 'results/experiments/yolo11n_640/weights/best.pt', '--name', 'yolo11n_640_validation', '--device', 0, '--imgsz', 640, '--batch', 8)

run_script('train_detector.py', '--experiment', 'yolo11n_800')
assert (PROJECT/'results/experiments/yolo11n_800/weights/best.pt').is_file()
run_script('run_detector.py', '--weights', 'results/experiments/yolo11n_800/weights/best.pt', '--name', 'yolo11n_800_validation', '--device', 0, '--imgsz', 640, '--batch', 8)
""")
markdown("""### Interrupted training resume

শেষ complete epoch-এর `last.pt` ফেরত এনে সঠিক experiment name দিয়ে চালান:
`python src/train_detector.py --experiment yolo11n_640 --resume results/experiments/yolo11n_640/weights/last.pt`
Completed 1-epoch CPU pilot-কে 50-epoch experiment resumed বলা যাবে না; সেটি আলাদা run।
""")
markdown("## 6. Validation দিয়ে confidence tuning ও model freeze; তারপর test একবার")
code("""run_script('select_and_test.py', '--runs', 'pretrained_validation_gpu', 'yolo11n_640_validation', 'yolo11n_800_validation', '--execute-test', '--device', 0)
assert (PROJECT/'configs/frozen_selection.json').is_file()
""")
markdown("""## 7. Direct VLM এবং detector-assisted hybrid (আলাদা optional GPU experiment)

LLaVA literature baseline ব্যবহার করা হয়েছে। এটি frozen VLM inference; আমাদের dataset-এ VLM training নয়। এই stage বাড়তি model download ও VRAM নেয়। Full evaluation দীর্ঘ হতে পারে। Default command একটি 64-image validation pilot; এটি full-test comparison নয়।
""")
code("""# Run this cell only when you want the additional VLM experiment.
RUN_VLM_COMPARISON = False
if RUN_VLM_COMPARISON:
    get_ipython().run_line_magic('pip', 'install -q transformers==4.51.3 accelerate==1.6.0 bitsandbytes==0.45.5 sentencepiece==0.2.0')
    run_script('compare_vlm.py', '--split', 'validation', '--limit', 64, '--detector', 'results/experiments/yolo11n_640/weights/best.pt', '--device', 0)
""")
markdown("## 8. প্রকৃত checkpoint দিয়ে app ও results export")
code("""run_script('export_selected.py')
run_script('package_results.py')
from google.colab import files
files.download(str(PROJECT.parent/'Person_Counting_Executed_Results.zip'))
# Local Windows PC: extract the results over your project, then run app/app.py.
# Colab app preview can be launched manually; no public share link is enabled by default.
""")
notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
folder = project / "notebooks"
folder.mkdir(exist_ok=True)
(folder / "train_and_evaluate.ipynb").write_text(
    json.dumps(notebook, indent=2, ensure_ascii=False), encoding="utf-8"
)
print("Wrote runnable notebook; execution_count remains null until actually run.")
