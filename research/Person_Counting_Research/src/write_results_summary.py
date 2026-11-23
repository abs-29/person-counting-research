"""Write a simple Bangla explanation from completed ACTUAL experiment files."""

import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def read(relative):
    return json.loads((PROJECT / relative).read_text(encoding="utf-8-sig"))


def main():
    registry = read("results/final_test_registry.json")
    assert registry["status"] == "COMPLETED", "Wait for real final-test execution."
    training = read("results/experiments/cpu_pilot_320_restart/training_execution.json")
    assert training["status"] == "COMPLETED"
    baseline = read(
        "results/experiments/final_test_pretrained_person_validation/metrics.json"
    )
    fine = read("results/experiments/final_test_cpu_pilot_validation/metrics.json")
    assert baseline["status"] == fine["status"] == "COMPLETED"
    assert baseline["manifest_sha256"] == fine["manifest_sha256"]
    preparation = read("results/dataset/preparation_summary.json")
    frozen = read("configs/frozen_selection.json")
    app = read("results/app_verification.json")
    selected = frozen["selected"]["validation_run"]
    difference = fine["mae"] - baseline["mae"]
    direction = "বেশি" if difference > 0 else "কম"
    rows = []
    metrics = [
        ("Exact-count accuracy", "exact_match_accuracy", True),
        ("MAE", "mae", False),
        ("RMSE", "rmse", False),
        ("Precision", "precision_at_count_conf_and_iou_0_5", False),
        ("Recall", "recall_at_count_conf_and_iou_0_5", False),
        ("mAP50", "map50", False),
        ("mAP50:95", "map50_95", False),
    ]
    for label, key, percentage in metrics:
        values = [
            f"{d[key] * 100:.2f}%" if percentage else f"{d[key]:.4f}"
            for d in [baseline, fine]
        ]
        rows.append(f"| {label} | {values[0]} | {values[1]} |")
    config = training["configuration"]
    text = f"""# Actual training ও research results

Local PC-তে {training["training_images"]:,}টি verified training image দিয়ে {config["epochs"]} epoch-এর supervised YOLO11n fine-tuning সম্পন্ন হয়েছে। Training, checkpoint save, checkpoint reload, validation, final test এবং app inference বাস্তবে execute করা হয়েছে। Run-এর সময় {training["wall_seconds"] / 60:.2f} মিনিট; এটি CPU execution pilot। Full GPU tuning এবং Direct VLM/Hybrid experiment এখনো NOT RUN।

## Dataset ও training

Official COCO labels ও source mapping ব্যবহার করা হয়েছে। Training {preparation["splits"]["train"]:,}, validation {preparation["splits"]["validation"]:,}, test {preparation["splits"]["test"]:,}টি unique labeled image। Training-এ {preparation["person_positive_images"]["train"]:,}টি person-positive image আছে; official zero-person examples-ও ব্যবহার করা হয়েছে। Automated prediction ground truth করা হয়নি।

বাস্তব setting: image size {config["imgsz"]}, batch {config["batch"]}, frozen prefix layers {config["frozen_prefix_layers"]}, AdamW base lr0 {config["lr0"]}, seed 42। Warmup-এর সময় actual optimizer-group learning rates বদলেছে; সেগুলো batch progress log-এ আছে। এক epoch-এর pilot-কে converged বা full hyperparameter tuning বলা হয়নি।

## Held-out test results

প্রতিটি model একই {baseline["images"]:,}টি test image-এ 640-pixel inference ব্যবহার করেছে। Validation-এ MAE দিয়ে confidence বাছাই করে test-এর আগে freeze করা হয়েছে: pretrained {baseline["count_confidence"]:.2f}, fine-tuned {fine["count_confidence"]:.2f}।

| Metric | Pretrained YOLO11n | Fine-tuned CPU pilot |
|---|---:|---:|
{chr(10).join(rows)}

Exact-count accuracy হলো কত শতাংশ ছবিতে মানুষের মোট সংখ্যা একদম ঠিক এসেছে। MAE হলো প্রতি ছবিতে গড়ে কতজনের count error। RMSE বড় error-কে বেশি গুরুত্ব দেয়। Precision/recall-এর box matching IoU 0.5-এ; mAP হলো আলাদা detection metric।

Fine-tuned model-এর test MAE pretrained model-এর চেয়ে {abs(difference):.4f} {direction}। Validation rule অনুযায়ী নির্বাচিত run `{selected}`। এই pilot-এ improvement হয়েছে বলে দাবি করা হয়নি। Test দেখার পরে training বা confidence পুনরায় tune করা হয়নি।

## App ও checkpoint

Actual fine-tuned checkpoint `model/cpu_pilot_best.pt`; SHA-256 `{training["best_checkpoint_sha256"]}`। Validation-selected actual fine-tuned candidate-এর copy `model/fine_tuned_best.pt`। সব candidate-এর validation winner `model/best.pt`; pretrained winner হলে তার পরিচয় `model/model_provenance.json`-এ স্পষ্ট থাকে।

App verification: `{app["status"]}`। Upload থেকে genuine checkpoint inference হয়েছে; total count, box সংখ্যা, CSV rows ও JSON total মিলে গেছে। ১-person ও zero-person functional examples পরীক্ষা করা হয়েছে; এই দুই example কোনো accuracy estimate নয়। Screenshot `results/plots/app_verified.jpg`।

PowerShell-এ `CC Dataset` folder থেকে চালান:

```powershell
& .\\Person_Counting_Research\\.venv\\Scripts\\python.exe Person_Counting_Research/app/app.py --checkpoint model/cpu_pilot_best.pt
```

তারপর `http://127.0.0.1:7860` খুলুন। ইতোমধ্যে server চললে নতুন করে start করার প্রয়োজন নেই। Public sharing বন্ধ আছে।

## ফলের সীমা ও পরবর্তী বাস্তব কাজ

Test এই project-এর fine-tuning থেকে আলাদা এবং known original COCO train2017 source IDs বাদ। তবে published COCO model development বা বড় VLM pretraining-এ COCO validation exposure পুরোপুরি বাদ দেওয়ার প্রমাণ নেই। Official benchmark labels স্বাধীন human recount নয়।

এই PC-তে NVIDIA/CUDA GPU পাওয়া যায়নি। তাই 50-epoch GPU experiments, LLaVA এবং detector-assisted hybrid inference NOT RUN। `notebooks/train_and_evaluate.ipynb` ও local `Person_Counting_Colab_Data.zip` প্রস্তুত। Notebook user-selected local archive সরাসরি Colab GPU runtime-এ নিতে পারে; Google Drive-এ dataset আবার রাখা লাগে না। এখন পর্যন্ত কোনো dataset cloud upload করা হয়নি।

পরবর্তী GPU study-তে এই test-এর outcome আগেই দেখা হয়েছে তা প্রকাশ করতে হবে। নতুন external holdout সংগ্রহ করলে শক্তিশালী generalization claim পরীক্ষা করা যাবে।

## Actual evidence

- Training: `results/experiments/cpu_pilot_320_restart/results.csv`, `training_execution.json`, `console.log` ও `weights/`।
- Validation choice: `configs/frozen_selection.json`।
- Test: `results/experiments/final_test_*/metrics.json`, `count_predictions.csv`, `predictions.json`।
- Paired comparison: `results/paired_comparison.json`; sampling uncertainty model-development overlap দূর করে না।
- App: `results/app_verification.json` ও `results/inference/`।
- পূর্ণ editable report: `report/research_report.docx`; visually checked PDF: `report/research_report.pdf`।
"""
    destination = PROJECT / "report/ACTUAL_RESULTS_BN.md"
    destination.write_text(text, encoding="utf-8")
    print({"report": str(destination), "actual_test_images": baseline["images"]})


if __name__ == "__main__":
    main()
