"""Create an editable scientific report from ACTUAL experiment artifacts.

Run with the bundled document Python after make_result_figures.py. Render with
the packaged render_docx.py before distributing the DOCX/PDF.
"""

import csv
import json
import re
import argparse
from datetime import datetime, timezone, timedelta
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from pypdf import PdfReader

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent
REPORT = PROJECT / "report"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def clean(text):
    return (
        text.replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2011", "-")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2019", "'")
    )


def hyperlink(paragraph, label, url):
    part = paragraph.part
    rid = part.relate_to(url, RT.HYPERLINK, is_external=True)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), rid)
    run = OxmlElement("w:r")
    properties = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "245477")
    properties.append(color)
    run.append(properties)
    text = OxmlElement("w:t")
    text.text = label
    run.append(text)
    link.append(run)
    paragraph._p.append(link)


def table(doc, headers, rows, widths):
    result = doc.add_table(rows=1, cols=len(headers))
    result.alignment = WD_TABLE_ALIGNMENT.CENTER
    result.autofit = False
    for column, width in zip(result.columns, widths):
        column.width = Inches(width)
    for i, text in enumerate(headers):
        result.rows[0].cells[i].text = str(text)
    header = OxmlElement("w:tblHeader")
    result.rows[0]._tr.get_or_add_trPr().append(header)
    for row in rows:
        cells = result.add_row().cells
        for i, text in enumerate(row):
            cells[i].text = str(text)
    for i, row in enumerate(result.rows):
        cant = OxmlElement("w:cantSplit")
        row._tr.get_or_add_trPr().append(cant)
        for j, cell in enumerate(row.cells):
            cell.width = Inches(widths[j])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            properties = cell._tc.get_or_add_tcPr()
            shade = OxmlElement("w:shd")
            shade.set(
                qn("w:fill"),
                "234B68" if i == 0 else "F1F4F6" if i % 2 == 0 else "FFFFFF",
            )
            properties.append(shade)
            margins = OxmlElement("w:tcMar")
            for side in ["top", "left", "bottom", "right"]:
                margin = OxmlElement("w:" + side)
                margin.set(qn("w:w"), "90")
                margin.set(qn("w:type"), "dxa")
                margins.append(margin)
            properties.append(margins)
            borders = OxmlElement("w:tcBorders")
            for side in ["top", "left", "bottom", "right"]:
                border = OxmlElement("w:" + side)
                border.set(qn("w:val"), "single")
                border.set(qn("w:sz"), "4")
                border.set(qn("w:color"), "D9D9D9")
                borders.append(border)
            properties.append(borders)
            for paragraph in cell.paragraphs:
                paragraph.alignment = (
                    WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
                )
                paragraph.paragraph_format.space_after = Pt(2)
                paragraph.paragraph_format.space_before = Pt(2)
                for run in paragraph.runs:
                    run.font.size = Pt(10)
                    run.font.bold = i == 0
                    run.font.color.rgb = RGBColor.from_string(
                        "FFFFFF" if i == 0 else "000000"
                    )
    doc.add_paragraph().paragraph_format.space_after = Pt(1)
    return result


def paragraph(doc, text):
    return doc.add_paragraph(clean(text))


def chapter(doc, title):
    heading = doc.add_heading(title, level=1)
    heading.paragraph_format.page_break_before = True
    return heading


def picture(doc, path, width, caption):
    if not path.exists():
        return
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Inches(width))
    p = doc.add_paragraph(caption, style="Caption")
    p.paragraph_format.space_after = Pt(8)


def references():
    pdf = PdfReader(ROOT / "Literature_Review_VLM_Person_Counting.pdf")
    all_text = "\n".join(page.extract_text() for page in pdf.pages)
    raw = all_text.rsplit("REFERENCES", 1)[1]
    urls = []
    for page in pdf.pages:
        for a in page.get("/Annots", []):
            url = a.get_object().get("/A", {}).get("/URI")
            if url and str(url) not in urls:
                urls.append(str(url))
    entries = []
    for match in re.finditer(r"\[(\d+)\]\s*(.*?)(?=\[\d+\]|$)", raw, re.S):
        number = int(match.group(1))
        body = match.group(2).split("http")[0]
        body = " ".join(
            line.strip()
            for line in body.splitlines()
            if line.strip() and not re.fullmatch(r"\d+", line.strip())
        )
        entries.append((number, clean(body), urls[number - 1]))
    assert len(entries) == 25
    return entries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=REPORT)
    args = parser.parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    preparation = read(PROJECT / "results/dataset/preparation_summary.json")
    cross = read(PROJECT / "results/dataset/coco2014_2017_crosscheck.json")
    aliases = read(PROJECT / "results/dataset/local_alias_visual_summary.json")
    training_files = list(
        (PROJECT / "results/experiments").glob("*/training_execution.json")
    )
    completed = [p for p in training_files if read(p).get("status") == "COMPLETED"]
    train_path = (
        max(completed or training_files, key=lambda p: p.stat().st_mtime)
        if training_files
        else None
    )
    training = read(train_path) if train_path else {"status": "NOT RUN"}
    runs = []
    for file in sorted((PROJECT / "results/experiments").glob("*/metrics.json")):
        data = read(file)
        if data.get("status") == "COMPLETED" and "map50" in data:
            runs.append((file.parent.name, data))
    final = [r for r in runs if r[1]["split"] == "test"]
    shown = final or [r for r in runs if r[1]["split"] == "validation"]
    shown.sort(key=lambda r: ("pretrained" not in r[0], r[0]))
    assert shown, "No actual model metrics available."
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = section.bottom_margin = Inches(0.8)
    section.left_margin = section.right_margin = Inches(0.9)
    for name in ["Normal", "Title", "Subtitle", "Heading 1", "Heading 2", "Caption"]:
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.space_after = Pt(6)
        properties = style.element.find(qn("w:pPr"))
        if properties is not None:
            for border in list(properties.findall(qn("w:pBdr"))):
                properties.remove(border)
    doc.styles["Normal"].font.size = Pt(11)
    doc.styles["Normal"].paragraph_format.line_spacing = 1.08
    doc.styles["Title"].font.size = Pt(22)
    doc.styles["Heading 1"].font.size = Pt(15)
    doc.styles["Heading 1"].paragraph_format.space_before = Pt(10)
    doc.styles["Heading 2"].font.size = Pt(12)
    doc.styles["Caption"].font.size = Pt(10)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.styles["Footer"].font.name = "Times New Roman"
    doc.styles["Footer"].font.size = Pt(9)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    doc.core_properties.title = (
        "Person Counting with Verified Local Images and Transfer Learning"
    )
    doc.core_properties.subject = (
        "Actual label recovery detector experiments and reproducibility"
    )
    doc.core_properties.author = "Person Counting Research Project"
    doc.add_paragraph(
        "Person Counting with Verified Local Images and Transfer Learning",
        style="Title",
    )
    paragraph(
        doc,
        "Research implementation and experimental results\n"
        + datetime.now(timezone(timedelta(hours=6))).strftime("%d %B %Y"),
    )
    doc.add_heading("Abstract", level=1)
    stage = "final held-out test" if final else "validation"
    base = next((d for n, d in shown if "pretrained" in n), shown[0][1])
    paragraph(
        doc,
        f"This study implements photograph-based person counting using genuine local images and recovered official instance annotations. A checksum-verified Visual Genome mapping links local Visual7W files to canonical COCO image IDs. After annotation checks, crowd exclusions and duplicate handling, {preparation['unique_labeled_images']:,} unique labeled images are available, including {preparation['splits']['train']:,} for training. A COCO-pretrained YOLO11n detector is evaluated against saved person boxes. On {base['images']:,} {stage} images, its exact count accuracy is {base['exact_match_accuracy'] * 100:.2f}% and MAE is {base['mae']:.4f}. Actual fine-tuning status is {training['status']}. Results distinguish completed experiments from GPU and VLM experiments that have not run; no generated prediction is used as ground truth.",
    )
    fine_result = next((d for n, d in shown if "pretrained" not in n), None)
    if fine_result:
        paragraph(
            doc,
            f"The one-epoch CPU fine-tuned detector obtains {fine_result['exact_match_accuracy'] * 100:.2f}% exact count accuracy and MAE {fine_result['mae']:.4f} on the same {stage} images. This limited run provides an actual checkpoint and measured comparison; it does not establish convergence or the results of the unexecuted VLM experiments.",
        )
    doc.add_heading("1 Introduction", level=1)
    paragraph(
        doc,
        "Person counting requires separating visible instances, including small and partly occluded people. A fluent language response alone does not establish correct enumeration. The practical objective is a reproducible system that returns a total count and auditable person boxes, supported by traceable training and evaluation artifacts.",
    )
    paragraph(
        doc,
        "The primary research question is whether person-specific transfer learning improves count error relative to a frozen pretrained detector on a common held-out protocol. A broader comparison with direct-prompt and detector-assisted vision-language systems is implemented as a separate experimental route. The task does not infer gender identity or other demographic identities from images.",
    )
    paragraph(
        doc,
        "The hypotheses are that explicit instance grounding can improve the auditability of a count, person-specific fine-tuning may change MAE relative to the pretrained detector, and detector evidence may help or anchor a VLM. These are testable propositions rather than guaranteed outcomes. Accuracy targets such as 80-90% are aspirations and are not substituted for measurements.",
    )

    chapter(doc, "2 Related Work")
    paragraph(
        doc,
        "VQA, VQA v2 and GQA establish image-conditioned questions and expose language shortcuts [1-3]. CLIP, BLIP-2 and LLaVA provide transferable visual-language representations and instruction interfaces [4-6], but general image understanding does not establish exact cardinality. TallyQA separates simple enumeration from relational counting [7]. Density-based counting and count-aware contrastive learning address different supervision and localization needs [8-9]. CountGD connects language or visual exemplars to grounded counting [10].",
    )
    paragraph(
        doc,
        "CountQA and controlled diagnostic studies motivate measuring count errors directly rather than treating descriptive fluency as counting competence [11-13]. Their benchmark values are not comparable to this study without matching datasets, count definitions and protocols. Grounding DINO and YOLO-World provide language-guided localization alternatives [24-25]. The implemented lightweight closed-set YOLO detector is a practical resource-constrained baseline, not a claim that it duplicates those open-vocabulary systems.",
    )
    paragraph(
        doc,
        "The reviewed fairness and annotation studies emphasize coverage, construct validity and contextual shortcuts [14-23]. They support reporting incomplete annotations and avoiding unsupported identity claims. Appearance annotations and a person count cannot establish self-identified gender. No demographic classifier is included in the application.",
    )
    table(
        doc,
        ["System", "Implementation", "Execution scope"],
        [
            [
                "Direct VLM",
                "Frozen LLaVA 1.5 7B",
                "GPU comparison script; NOT RUN locally",
            ],
            [
                "Detector",
                "Pretrained YOLO11n and person-specific fine-tuning",
                "Actual detector runs in saved logs",
            ],
            [
                "Hybrid",
                "Same VLM with detector box proposals",
                "GPU comparison script; NOT RUN locally",
            ],
        ],
        [1.15, 2.7, 2.75],
    )
    paragraph(
        doc,
        "The supplied 19-study comparison table is a subset of the 25-reference literature chapter. This implementation uses its distinction between ungrounded answers, localized evidence and ethical annotation boundaries. The final claims remain bounded by the experiments actually executed.",
    )
    picture(
        doc,
        PROJECT / "results/plots/implemented_workflow.png",
        6.55,
        "Figure 1 Implemented workflow Dashed VLM branches remain unexecuted",
    )

    chapter(doc, "3 Dataset and Annotation Recovery")
    paragraph(
        doc,
        "The accessible collection contains 126,102 images_512 files, 5,000 val2017 files and 47,300 Visual7W files. The earlier full decode audit found one unreadable image after recovering three malformed-EXIF cases. The imSitu/SWiG role annotations match images_512 filenames but are not exhaustive person-instance labels and are excluded from person-count supervision.",
    )
    paragraph(
        doc,
        "The original Visual Genome metadata archive is recovered from a version-pinned mirror and matches published SHA-256 b87a94918cb2ff4d952cf1dfeca0b9cf6cd6fd204c2f8704645653be1163681a. All 47,300 local Visual7W IDs and dimensions match metadata records; 23,669 have an explicit COCO ID. Missing IDs are not guessed. Official COCO 2014 and 2017 person annotations agree for all 123,287 image IDs checked, including every selected local image.",
    )
    paragraph(
        doc,
        f"Only source-ID verified proportional resizes within a one-output-pixel tolerance are accepted; box coordinates are scaled by the recorded x/y factors. Possible crops or aspect-ratio changes are rejected. Person crowd regions have no verified individual count and are excluded. Local alias comparisons corroborate {aliases['local_same_source_alias_pairs_checked']:,} COCO/Visual7W photo pairs, with {aliases['flagged_for_review']} flagged pairs. No official remote image SHA checksums are available, so local file hashes establish stability and working-copy integrity rather than independent remote-byte identity.",
    )
    table(
        doc,
        ["Split", "Unique labeled images", "Person positive images"],
        [
            [
                s.title(),
                f"{preparation['splits'][s]:,}",
                f"{preparation['person_positive_images'][s]:,}",
            ]
            for s in ["train", "validation", "test"]
        ],
        [2.1, 2.2, 2.3],
    )
    paragraph(
        doc,
        f"Eligible source candidates comprise 4,773 original val2017 files and 22,141 Visual7W files before removing {preparation['duplicate_aliases_removed']:,} duplicate aliases. Exact bytes, decoded pixels, identical dHash values, near-duplicate candidates and canonical source IDs form groups. A group is never split. Groups touching original train2017 remain in training; validation and test contain only original val2017 source images. This source-preserving policy yields a ratio close to 80/10/10 while reducing known pretraining train-image contamination in test.",
    )
    paragraph(
        doc,
        "Ground truth is the COCO annotation-defined person-instance count after the stated exclusions. It is not an independent human recount of every photograph. Zero-person images have explicit official negative supervision. Original images are preserved; the working copies are checksum checked. Image-level license IDs are retained, and redistribution must respect the underlying source terms.",
    )

    chapter(doc, "4 Models and Experimental Procedure")
    paragraph(
        doc,
        "The pretrained baseline uses official YOLO11n weights, SHA-256 0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1. Pretrained outputs retain their class identities; only person class index 0 is counted. In the saved Ultralytics custom-dataset JSON, that class has category ID 1. An earlier invalid class-collapse run is explicitly marked invalid and excluded from every result table.",
    )
    paragraph(
        doc,
        "Fine-tuning adapts the pretrained network to a one-class person head. The local execution uses an AMD Ryzen 5 4500U CPU and approximately 15.40 GiB system RAM. The graphics enumeration reports integrated AMD Radeon graphics with 512 MiB adapter memory; no NVIDIA CUDA GPU is available. The local PyTorch build is 2.9.0+cpu and Ultralytics is pinned to 8.3.228. Package versions and runtime fixes are recorded in the project.",
    )
    config = training.get("configuration", {})
    table(
        doc,
        ["Parameter", "Actual local setting"],
        [
            [
                "Training images and epochs",
                f"{training.get('training_images', 0):,} images; {config.get('epochs', 'NOT RUN')} epoch",
            ],
            [
                "Training size and batch",
                f"{config.get('imgsz', 'NOT RUN')} pixels; batch {config.get('batch', 'NOT RUN')}",
            ],
            [
                "Frozen layers and CPU threads",
                f"{config.get('frozen_prefix_layers', 0)} prefix layers; {config.get('cpu_threads', 4)} CPU threads",
            ],
            [
                "Optimizer and initial learning rate",
                f"{config.get('optimizer', 'NOT RUN')} {config.get('lr0', '')}",
            ],
            ["Seed", "42"],
            [
                "Augmentation",
                "Training split only; configured YOLO mosaic and geometric/color augmentation",
            ],
            [
                "Checkpointing",
                "Best last and periodic checkpoints plus per-epoch CSV and JSON logs",
            ],
        ],
        [2.3, 4.3],
    )
    paragraph(
        doc,
        "The one-epoch CPU run provides an actual checkpoint, not a converged model. Separate Colab configurations specify 50 epochs at sizes 640 and 800, batches 8 and 4, and AdamW rates 0.001 and 0.0005. These GPU experiments remain NOT RUN; notebook code alone is not execution evidence.",
    )
    paragraph(
        doc,
        "For comparison, detector checkpoints are evaluated at the same 640-pixel inference resolution. Confidence candidates 0.15, 0.25, 0.35 and 0.50 are selected using validation MAE only. A frozen selection file precedes final test inference. Exact-match accuracy, MAE, RMSE and signed count bias are computed image by image. Precision and recall use confidence-selected boxes with IoU 0.5 matching; mAP metrics use the saved Ultralytics validation protocol. Invalid VLM responses are reported separately rather than silently removed.",
    )
    paragraph(
        doc,
        "lr0 is a base rate; recorded optimizer-group rates vary during warmup. Frozen layers and all executed parameters are in args.yaml.",
    )
    paragraph(
        doc,
        "For N images, let error = predicted count minus official count. MAE is the mean absolute error, RMSE is the square root of the mean squared error, and exact accuracy is the fraction with error equal to zero. Detection precision = TP/(TP+FP) and recall = TP/(TP+FN), using one-to-one box matches at IoU 0.5. mAP averages interpolated precision over the detection recall curve; the 0.5 to 0.95 value additionally averages ten IoU thresholds.",
    )

    chapter(doc, "5 Actual Experimental Results")
    paragraph(
        doc,
        "The following table uses "
        + stage
        + " predictions from completed saved runs. Values are computed from genuine image-level outputs, and each model uses the same split manifest. Training accuracy is not reported as test accuracy.",
    )

    def label(name):
        return "Pretrained YOLO11n" if "pretrained" in name else "Fine tuned YOLO11n"

    table(
        doc,
        ["Model", "Exact count accuracy", "MAE", "RMSE", "Signed bias"],
        [
            [
                label(n),
                f"{d['exact_match_accuracy'] * 100:.2f}%",
                f"{d['mae']:.4f}",
                f"{d['rmse']:.4f}",
                f"{d['signed_bias']:.4f}",
            ]
            for n, d in shown
        ],
        [2.0, 1.45, 1.05, 1.05, 1.05],
    )
    table(
        doc,
        ["Model", "Conf", "Precision", "Recall", "mAP 0.5", "mAP 0.5 to 0.95"],
        [
            [
                label(n),
                f"{d['count_confidence']:.2f}",
                f"{d['precision_at_count_conf_and_iou_0_5']:.4f}",
                f"{d['recall_at_count_conf_and_iou_0_5']:.4f}",
                f"{d['map50']:.4f}",
                f"{d['map50_95']:.4f}",
            ]
            for n, d in shown
        ],
        [1.7, 0.6, 1.0, 0.9, 1.1, 1.3],
    )
    picture(
        doc,
        PROJECT / "results/plots/model_comparison.png",
        6.55,
        "Figure 2 Actual model comparison recomputed from saved metrics JSON files",
    )
    if final:
        paragraph(
            doc,
            "Final testing was performed after the validation configuration was frozen. Per-model confidence values and model hashes are recorded in frozen_selection.json. The test is held out from this project fine-tuning, while public benchmark model-development overlap remains a limitation.",
        )
    else:
        paragraph(
            doc,
            "Final test evaluation is NOT RUN at the time represented by these artifacts. These validation values are not final test claims.",
        )
    paragraph(
        doc,
        "Direct LLaVA and detector-assisted hybrid measurements are NOT RUN locally because the selected 7B comparison requires a CUDA GPU. Their code and notebook cells are provided, but no fabricated model comparison values are inserted.",
    )

    chapter(doc, "5 1 Actual Error Analysis")
    picture(
        doc,
        PROJECT / "results/plots/count_group_errors.png",
        6.55,
        "Figure 3 Count error by annotation-defined person-count group",
    )
    picture(
        doc,
        PROJECT / "results/plots/success_and_failure_cases.jpg",
        6.55,
        "Figure 4 Actual saved predictions Green boxes are ground truth and orange boxes are predictions",
    )
    paragraph(
        doc,
        "Examples are selected from saved predictions using fixed rules for success, undercount, overcount, empty-scene false positives and higher-count scenes. They are not rerun or edited to improve appearance. The source image IDs, counts and run names are recorded in case_sources.json.",
    )

    chapter(doc, "6 Discussion")
    picture(
        doc,
        PROJECT / "results/plots/training_loss_trace.png",
        6.55,
        "Figure 5 Actual cumulative training losses Recorded every 20 batches within the epoch",
    )
    if len(shown) > 1:
        baseline = next((d for n, d in shown if "pretrained" in n), shown[0][1])
        fine = next((d for n, d in shown if "pretrained" not in n), shown[-1][1])
        change = fine["mae"] - baseline["mae"]
        paragraph(
            doc,
            f"The measured fine-tuned-minus-pretrained MAE difference is {change:+.4f} people per image on the common {stage} set. A negative value favors fine-tuning; a positive value favors the pretrained detector. This observed direction, rather than the intention to improve accuracy, determines the conclusion. One epoch at a smaller training resolution is a limited experiment, and any performance reduction must be reported rather than attributed to a fully optimized architecture.",
        )
    paired_path = PROJECT / "results/paired_comparison.json"
    if final and paired_path.exists():
        paired = read(paired_path)
        effect = paired["mae_difference_fine_minus_baseline"]
        paragraph(
            doc,
            f"A paired cluster bootstrap over {paired['resampling_units']:,} pre-existing source/duplicate groups uses seed {paired['seed']} and {paired['resamples']:,} resamples. The fine-tuned-minus-pretrained MAE difference has a percentile 95% interval of [{effect['ci95'][0]:+.4f}, {effect['ci95'][1]:+.4f}]. This describes benchmark sampling variability and does not establish external generalization.",
        )
        table(
            doc,
            ["Person-positive test subset", "Images", "Exact accuracy", "MAE"],
            [
                [
                    name,
                    values["images"],
                    f"{values['exact_match_accuracy'] * 100:.2f}%",
                    f"{values['mae']:.4f}",
                ]
                for name, values in paired["person_positive"].items()
            ],
            [2.7, 0.8, 1.55, 1.55],
        )
    paragraph(
        doc,
        "Overall accuracy includes explicit zero-person images and therefore should be read together with person-positive and count-group errors. More crowded count groups can expose missed instances even when empty-image predictions are usually correct. The figures and downloadable boxes permit checking duplicate detections, missed small people and background confusion, but density, lighting and occlusion subgroup claims require dedicated annotations that are not available here.",
    )
    paragraph(
        doc,
        "COCO pretraining overlap is central to interpretation. Training images are not newly unseen examples for the pretrained model. Test examples are held out from the current fine-tuning and exclude known original train2017 source IDs, but public COCO validation may have influenced upstream model design and checkpoint selection. Large VLM training corpora can also contain benchmark photos. This experiment therefore supports an in-distribution controlled comparison rather than a claim of previously unseen real-world generalization.",
    )
    chapter(doc, "7 Limitations and Reproducibility")
    paragraph(
        doc,
        "The current local experiment is resource constrained. Full GPU hyperparameter experiments and direct/hybrid VLM evaluation remain pending unless separately executed. Official annotations may omit small or ambiguous people, crowd images are excluded, and ID-less or aspect-mismatched Visual7W images are not silently labeled. Independent scene labels, annotation disagreement analysis and a genuinely external test collection would strengthen subsequent research.",
    )
    paragraph(
        doc,
        "All images originate from the connected local folders. The project contains reproducible source scripts, explicit split manifests, per-image hashes, official annotation provenance, configuration files, checkpoints, saved predictions, metric recomputation, figure sources and a local Gradio application. The app derives its total from genuine inference, exports boxes and count information, and makes no demographic identity or unverified accuracy claims. Cloud uploads and public app sharing are not performed automatically.",
    )
    paragraph(
        doc,
        "The next substantive experiment is the two-configuration GPU run in train_and_evaluate.ipynb, followed by the same validation selection and one final evaluation per frozen model. Checkpoints must be saved to an explicitly authorized persistent destination or downloaded before an ephemeral runtime is discarded. The report can be regenerated from replacement execution logs; unexecuted notebook cells do not constitute results.",
    )
    paragraph(
        doc,
        "Once the present test outcomes have been inspected, this test subset is no longer pristine for later research decisions. A subsequent GPU study should preregister its validation-only choices and preferably collect a new external holdout. Reusing these same test images cannot support a claim that no earlier project iteration saw the benchmark outcomes.",
    )

    app_path = PROJECT / "results/app_verification.json"
    if app_path.exists():
        app_check = read(app_path)
        chapter(doc, "8 Local Application and Conclusion")
        paragraph(
            doc,
            "The Gradio application accepts a user-uploaded photograph, applies EXIF-aware RGB conversion and runs the chosen actual checkpoint. Its displayed total equals the number of returned person boxes at the selected confidence threshold. Users can download the processed image, a detection CSV and a JSON containing count, confidence, coordinates and processing time. Public sharing is disabled by default.",
        )
        paragraph(
            doc,
            "Recorded application verification status is "
            + str(app_check.get("status"))
            + ". The machine-readable verification log identifies the actual checkpoint hash, input images and outputs. The research checkpoint is selected explicitly when demonstrating the fine-tuned CPU pilot; a validation-selected pretrained winner is never renamed and described as newly trained.",
        )
        picture(
            doc,
            PROJECT / "results/plots/app_verified.jpg",
            6.55,
            "Figure 6 Local web application after actual fine-tuned checkpoint inference",
        )
        paragraph(
            doc,
            "The completed local study establishes official-label recovery, genuine supervised detector execution, reproducible saved predictions and a functional inference application. The direction of the measured baseline comparison is reported without substituting an accuracy target for evidence. Full GPU tuning, direct VLM inference and the hybrid experiment remain separate unexecuted work; the present findings support a bounded detector study.",
        )

    chapter(doc, "References")
    for number, body, url in references():
        p = doc.add_paragraph(f"[{number}] {body} ")
        p.paragraph_format.space_after = Pt(7)
        for run in p.runs:
            run.font.size = Pt(10)
        hyperlink(p, "Online source", url)
    extras = [
        (
            "COCO Consortium. Dataset downloads and annotation format.",
            "https://cocodataset.org/",
        ),
        (
            "Allen Institute for AI. SWiG official dataset and semantic role grounding repository.",
            "https://github.com/allenai/swig",
        ),
        (
            "Krishna et al. Visual Genome Connecting Language and Vision Using Crowdsourced Dense Image Annotations.",
            "https://arxiv.org/abs/1602.07332",
        ),
        (
            "Ultralytics. YOLO11 models and training documentation.",
            "https://docs.ultralytics.com/models/yolo11/",
        ),
    ]
    for number, (body, url) in enumerate(extras, 26):
        p = doc.add_paragraph(f"[{number}] {body} ")
        for run in p.runs:
            run.font.size = Pt(10)
        hyperlink(p, "Online source", url)
    destination = output_dir / "research_report.docx"
    doc.save(destination)
    (output_dir / "report_data_sources.json").write_text(
        json.dumps(
            {
                "dataset": "results/dataset/preparation_summary.json",
                "crosscheck": "results/dataset/coco2014_2017_crosscheck.json",
                "training": str(train_path.relative_to(PROJECT))
                if train_path
                else None,
                "metrics": [f"results/experiments/{n}/metrics.json" for n, _ in shown],
                "training_status": training["status"],
                "reported_split": stage,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "docx": str(destination),
                "reported_split": stage,
                "actual_model_runs": len(shown),
                "training_status": training["status"],
            }
        )
    )


if __name__ == "__main__":
    main()
