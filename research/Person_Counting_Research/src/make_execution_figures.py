"""Draw the implemented workflow and actual cumulative training-loss trace."""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

PROJECT = Path(__file__).resolve().parents[1]
PLOTS = PROJECT / "results/plots"


def main():
    PLOTS.mkdir(parents=True, exist_ok=True)
    preparation = json.loads(
        (PROJECT / "results/dataset/preparation_summary.json").read_text()
    )
    fig, ax = plt.subplots(figsize=(10, 3.1))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def box(x, y, w, h, text, pending=False):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=.08",
                facecolor="#f4f5f6" if pending else "#e6eef5",
                edgecolor="#6b7785" if pending else "#285a86",
                linestyle="--" if pending else "-",
                linewidth=1.4,
            )
        )
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=11.8,
            linespacing=1.0,
        )

    def arrow(a, b, pending=False):
        ax.add_patch(
            FancyArrowPatch(
                a,
                b,
                arrowstyle="-|>",
                mutation_scale=12,
                color="#7b8791" if pending else "#285a86",
                linestyle="--" if pending else "-",
            )
        )

    box(
        0.3,
        4.9,
        9.4,
        0.7,
        "Local photographs + verified official COCO person annotations",
    )
    counts = preparation["splits"]
    box(
        0.3,
        3.7,
        9.4,
        0.7,
        f"Grouped splits: train {counts['train']:,} | validation {counts['validation']:,} | test {counts['test']:,}",
    )
    arrow((5, 4.85), (5, 4.48))
    box(0.3, 1.9, 2.7, 1.1, "A Direct VLM\nFrozen LLaVA 7B\nNOT RUN", True)
    box(
        3.65,
        1.9,
        2.7,
        1.1,
        "B Person detector\nPretrained + fine-tuned\nActual local execution",
    )
    box(7, 1.9, 2.7, 1.1, "C Detector + VLM\nGrounded prompting\nNOT RUN", True)
    for x, pending in [(1.65, True), (5, False), (8.35, True)]:
        arrow((x, 3.65), (x, 3.08), pending)
    arrow((6.45, 2.45), (6.9, 2.45), True)
    box(
        0.3,
        0.35,
        9.4,
        0.85,
        "Saved predictions -> count metrics and boxes -> reproducible report and local app",
    )
    arrow((5, 1.82), (5, 1.28))
    fig.tight_layout()
    fig.savefig(PLOTS / "implemented_workflow.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    logs = list((PROJECT / "results/experiments").glob("*/batch_progress.jsonl"))
    if not logs:
        return
    log = max(logs, key=lambda p: p.stat().st_mtime)
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    if not rows:
        return
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for i, (ax, label) in enumerate(
        zip(axes, ["Box loss", "Classification loss", "Distribution focal loss"])
    ):
        ax.plot(
            [r["batches_completed_in_run"] for r in rows],
            [r["mean_loss_items"][i] for r in rows],
            color="#285a86",
            linewidth=1.8,
        )
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("Training batches completed", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    fig.suptitle("Actual cumulative epoch-mean losses", fontsize=12)
    fig.tight_layout()
    fig.savefig(PLOTS / "training_loss_trace.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    (PLOTS / "execution_figure_sources.json").write_text(
        json.dumps(
            {
                "workflow": "results/dataset/preparation_summary.json and implemented experiment scripts",
                "training_loss_trace": str(log.relative_to(PROJECT)),
                "loss_definition": "Ultralytics trainer.tloss cumulative mean within each epoch, recorded every 20 batches",
                "last_recorded_batch": rows[-1]["batches_completed_in_run"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        {
            "workflow_created": True,
            "training_log": str(log),
            "last_recorded_batch": rows[-1]["batches_completed_in_run"],
        }
    )


if __name__ == "__main__":
    main()
