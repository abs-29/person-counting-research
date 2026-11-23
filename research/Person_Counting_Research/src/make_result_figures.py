"""Rebuild result tables, figures and prediction examples from real saved logs."""

import csv
import json
from pathlib import Path
from collections import defaultdict
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(__file__).resolve().parents[1]
PLOTS = PROJECT / "results/plots"


def main():
    PLOTS.mkdir(parents=True, exist_ok=True)
    runs = []
    for file in sorted((PROJECT / "results/experiments").glob("*/metrics.json")):
        data = json.loads(file.read_text())
        if data.get("status") == "COMPLETED" and "mae" in data:
            runs.append((file.parent.name, data))
    if not runs:
        raise RuntimeError("No completed actual detector runs.")
    table = []
    for name, data in runs:
        table.append(
            {
                "run": name,
                "split": data["split"],
                "images": data["images"],
                "exact_match_accuracy": data["exact_match_accuracy"],
                "mae": data["mae"],
                "rmse": data["rmse"],
                "signed_bias": data["signed_bias"],
                "precision": data["precision_at_count_conf_and_iou_0_5"],
                "recall": data["recall_at_count_conf_and_iou_0_5"],
                "map50": data["map50"],
                "map50_95": data["map50_95"],
                "confidence": data["count_confidence"],
                "weights_sha256": data["weights_sha256"],
            }
        )
    with (PROJECT / "results/metrics_summary.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    selected = [r for r in runs if r[1]["split"] == "test"] or [
        r for r in runs if r[1]["split"] == "validation"
    ]
    selected.sort(key=lambda r: ("pretrained" not in r[0], r[0]))
    labels = [
        name.replace("final_test_", "")
        .replace("_validation", "")
        .replace("pretrained_person", "Pretrained")
        .replace("cpu_pilot", "CPU fine tuned")
        for name, _ in selected
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, key, title in zip(
        axes,
        ["exact_match_accuracy", "mae", "rmse"],
        ["Exact count accuracy", "Mean absolute error", "Root mean squared error"],
    ):
        values = [data[key] for _, data in selected]
        ax.bar(
            range(len(values)),
            values,
            color=["#285a86", "#d8863b", "#497f73"][: len(values)],
        )
        ax.set_xticks(range(len(values)), labels, rotation=18, ha="right", fontsize=8)
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        for i, value in enumerate(values):
            ax.text(i, value, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
        ax.set_ylim(0, max(values) * 1.22 if max(values) > 0 else 1)
    fig.suptitle("Actual " + selected[0][1]["split"] + " predictions", fontsize=13)
    fig.tight_layout()
    fig.savefig(PLOTS / "model_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    bins = ["0", "1", "2-5", "6+"]
    x = np.arange(len(bins))
    width = 0.75 / len(selected)
    for i, (name, data) in enumerate(selected):
        for ax, key in zip(axes, ["exact_match_accuracy", "mae"]):
            values = [data["by_count_bin"][b][key] for b in bins]
            ax.bar(
                x + (i - (len(selected) - 1) / 2) * width,
                values,
                width,
                label=labels[i],
            )
            ax.set_xticks(x, bins)
            ax.set_xlabel("Ground truth person count")
            ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Exact count accuracy")
    axes[1].set_ylabel("Mean absolute error")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "count_group_errors.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    (PLOTS / "figure_sources.json").write_text(
        json.dumps(
            {
                "model_comparison": [
                    {"run": n, "metrics_file": f"results/experiments/{n}/metrics.json"}
                    for n, _ in selected
                ],
                "count_group_errors": "by_count_bin fields in the same metrics JSON files",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    # Draw saved predictions; do not run test inference a second time.
    name, data = selected[-1]
    folder = PROJECT / "results/experiments" / name
    with (folder / "count_predictions.csv").open(encoding="utf-8-sig", newline="") as f:
        counts = list(csv.DictReader(f))
    for r in counts:
        for key in [
            "coco_id",
            "ground_truth_count",
            "predicted_count",
            "error",
            "absolute_error",
        ]:
            r[key] = int(r[key])
    manifest = {
        r["coco_id"]: r
        for r in json.loads(
            (PROJECT / "results/dataset" / f"{data['split']}.json").read_text()
        )
    }
    raw = json.loads((folder / "predictions.json").read_text())
    predictions = defaultdict(list)
    for p in raw:
        if p["category_id"] == 1 and p["score"] >= data["count_confidence"]:
            predictions[int(str(p["image_id"]).removeprefix("coco_"))].append(p)
    rules = [
        ("Correct count", lambda r: r["error"] == 0 and r["ground_truth_count"] > 0),
        ("Undercount", lambda r: r["error"] < 0),
        ("Overcount", lambda r: r["error"] > 0),
        (
            "Empty scene error",
            lambda r: r["ground_truth_count"] == 0 and r["predicted_count"] > 0,
        ),
        ("Higher count scene", lambda r: r["ground_truth_count"] >= 6),
        (
            "Correct empty scene",
            lambda r: r["ground_truth_count"] == 0 and r["error"] == 0,
        ),
    ]
    examples = []
    seen = set()
    for label, rule in rules:
        options = sorted(
            (r for r in counts if rule(r) and r["coco_id"] not in seen),
            key=lambda r: (-r["absolute_error"], r["coco_id"]),
        )
        if options:
            examples.append((label, options[0]))
            seen.add(options[0]["coco_id"])
    font = (
        ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 22)
        if Path("C:/Windows/Fonts/arial.ttf").exists()
        else ImageFont.load_default()
    )
    sheet = Image.new("RGB", (1200, 800), "#eef2f6")
    draw = ImageDraw.Draw(sheet)
    for i, (label, row) in enumerate(examples):
        r = manifest[row["coco_id"]]
        with Image.open(
            PROJECT
            / "data_yolo/images"
            / data["split"]
            / f"coco_{row['coco_id']:012d}.jpg"
        ) as source:
            im = source.convert("RGB")
        im.thumbnail((390, 315))
        sx, sy = im.width / r["width"], im.height / r["height"]
        d = ImageDraw.Draw(im)
        for b in r["boxes"]:
            x, y, w, h = b["xywh"]
            d.rectangle(
                [x * sx, y * sy, (x + w) * sx, (y + h) * sy], outline="#00dd88", width=2
            )
        for b in predictions[row["coco_id"]]:
            x, y, w, h = b["bbox"]
            d.rectangle(
                [x * sx, y * sy, (x + w) * sx, (y + h) * sy], outline="#ee8822", width=2
            )
        x, y = (i % 3) * 400, (i // 3) * 400
        sheet.paste(im, (x + (400 - im.width) // 2, y + 5))
        draw.text((x + 6, y + 326), label, font=font, fill="#102238")
        draw.text(
            (x + 6, y + 350),
            f"GT {row['ground_truth_count']}   Predicted {row['predicted_count']}",
            font=font,
            fill="#102238",
        )
        draw.text((x + 6, y + 374), f"COCO {row['coco_id']}", font=font, fill="#40546b")
    sheet.save(PLOTS / "success_and_failure_cases.jpg", quality=94)
    (PLOTS / "case_sources.json").write_text(
        json.dumps(
            {
                "run": name,
                "split": data["split"],
                "examples": [{"label": label, **row} for label, row in examples],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "actual_runs_summarized": len(runs),
                "figures_created": 3,
                "results_table": "results/metrics_summary.csv",
            }
        )
    )


if __name__ == "__main__":
    main()
