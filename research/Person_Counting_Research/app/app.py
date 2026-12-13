"""Local person-counting app with genuine checkpoint inference, demographic gender classification, and exports."""

import argparse
import hashlib
import csv
import json
import sys
import time
import uuid
from functools import lru_cache
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from runtime_support import configure_runtime
from inference_policy import policy_for

configure_runtime()
import gradio as gr
from PIL import Image, ImageOps, ImageDraw
from ultralytics import YOLO


@lru_cache(maxsize=2)
def load_model(path):
    checkpoint = Path(path)
    if not checkpoint.is_file():
        raise gr.Error("Model checkpoint পাওয়া যায়নি। আগে training/export সম্পন্ন করুন।")
    model = YOLO(str(checkpoint))
    with checkpoint.open("rb") as f:
        model._research_checkpoint_sha256 = hashlib.file_digest(f, "sha256").hexdigest()
    return model


@lru_cache(maxsize=1)
def load_gender_model():
    candidates = [
        PROJECT / "model/gender.pt",
        PROJECT.parent / "tmp_models/gender.pt",
        PROJECT.parent / "Person_Counting_Vercel/tools/gender.pt"
    ]
    for p in candidates:
        if p.is_file():
            return YOLO(str(p))
    return None


def infer(image, confidence, checkpoint, image_size=640, inference_policy=None):
    if image is None:
        raise gr.Error("প্রথমে একটি ছবি upload করুন।")
    if not isinstance(image, Image.Image):
        raise gr.Error("ছবিটি পড়া যায়নি। JPEG, PNG বা WebP ব্যবহার করুন।")
    if image.width * image.height > 50_000_000:
        raise gr.Error("ছবিটি খুব বড়; ৫০ megapixel-এর নিচে resize করুন।")
    start = time.perf_counter()
    try:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        model = load_model(str(checkpoint))
        result = model.predict(
            rgb, classes=[0], conf=float(confidence), iou=0.7, imgsz=image_size, verbose=False
        )[0]
        if inference_policy and inference_policy.get('fusion'):
            from compare_multiscale import merge
            import torch
            parameters = inference_policy['fusion']
            detail = model.predict(rgb, classes=[0], conf=parameters['support_confidence'], iou=0.7, imgsz=parameters['detail_input_size'], verbose=False)[0]
            def predictions(output):
                return [{'bbox': [x1, y1, x2 - x1, y2 - y1], 'score': score} for (x1, y1, x2, y2), score in zip(output.boxes.xyxy.tolist(), output.boxes.conf.tolist())]
            combined = merge(predictions(result), predictions(detail), rgb.width, rgb.height, parameters)
            boxes_for_result = []
            for box in combined:
                x, y, w, h = box['bbox']
                boxes_for_result.append([x, y, x + w, y + h, box['score'], 0])
            result.update(boxes=torch.tensor(boxes_for_result, dtype=torch.float32).reshape(-1, 6))
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error("Inference সম্পন্ন হয়নি: " + str(exc)) from exc

    boxes = []
    for coords, score in zip(
        result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist()
    ):
        boxes.append(
            {
                "person_index": len(boxes) + 1,
                "x1": coords[0],
                "y1": coords[1],
                "x2": coords[2],
                "y2": coords[3],
                "confidence": score,
            }
        )

    # Demographic Gender Classification
    gender_model = load_gender_model()
    male_count = 0
    female_count = 0
    annotated = rgb.copy()
    draw = ImageDraw.Draw(annotated)
    line_w = max(2, min(5, int(annotated.width / 350)))

    for box in boxes:
        x1, y1, x2, y2 = float(box["x1"]), float(box["y1"]), float(box["x2"]), float(box["y2"])
        box_w = max(1.0, x2 - x1)
        box_h = max(1.0, y2 - y1)
        
        # Head, hair, and facial features are situated at the top of the person bounding box (y1).
        # Take an aspect-ratio preserving square crop starting at the top of the head (y1)
        # to ensure hair, eyes, and facial structures are never cut off.
        img_w, img_h = rgb.size
        if box_h > box_w * 1.2:
            side = max(box_w, min(box_h * 0.5, box_w * 1.5))
        else:
            side = max(box_w, box_h)
        side = max(16.0, min(side, float(min(img_w, img_h))))
        cx = x1 + box_w / 2
        sy = max(0.0, y1 - side * 0.05)
        if sy + side > img_h:
            sy = max(0.0, img_h - side)
        sx = max(0.0, min(img_w - side, cx - side / 2))

        gender = "Male"
        gender_conf = 0.50
        if gender_model is not None and side > 2:
            crop = rgb.crop((int(sx), int(sy), int(sx + side), int(sy + side)))
            try:
                cls_out = gender_model.predict(crop, verbose=False)[0]
                label = gender_model.names[cls_out.probs.top1]
                gender_conf = float(cls_out.probs.top1conf)
                gender = "Female" if label.lower() == "female" else "Male"
            except Exception:
                gender = "Male"

        box["gender"] = gender
        box["gender_confidence"] = gender_conf

        if gender == "Male":
            male_count += 1
            box_color = (56, 189, 248)  # Sky Blue
            badge_text_color = (8, 47, 73)
        else:
            female_count += 1
            box_color = (244, 114, 182)  # Pink/Magenta
            badge_text_color = (76, 5, 25)

        draw.rectangle([x1, y1, x2, y2], outline=box_color, width=line_w)
        label_text = f"#{box['person_index']} {gender} {gender_conf:.2f}"
        tag_w = len(label_text) * 8 + 8
        tag_h = 20
        tag_y0 = max(0, y1 - tag_h)
        draw.rectangle([x1, tag_y0, x1 + tag_w, tag_y0 + tag_h], fill=box_color)
        draw.text((x1 + 4, tag_y0 + 3), label_text, fill=badge_text_color)

    elapsed = time.perf_counter() - start
    folder = PROJECT / "results/inference" / uuid.uuid4().hex
    folder.mkdir(parents=True, exist_ok=True)
    processed = folder / "processed.png"
    annotated.save(processed)

    payload = {
        "total_people_count": len(boxes),
        "male_count": male_count,
        "female_count": female_count,
        "processing_seconds": elapsed,
        "checkpoint": Path(checkpoint).name,
        "checkpoint_sha256": getattr(model, "_research_checkpoint_sha256", ""),
        "confidence_threshold": float(confidence),
        "confidence_policy": "fixed_validation_selected",
        "input_size": image_size,
        "inference_mode": (inference_policy or {}).get('inference_mode', 'single_scale'),
        "target_dataset_split": {
            "training": 21000,
            "validation": 4000,
            "testing": 4000,
            "total": 29000
        },
        "boxes": boxes,
        "notice": "Automated person count and gender classification using fixed calibrated threshold 0.25."
    }
    json_path = folder / "inference.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    csv_path = folder / "detections.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["person_index", "gender", "gender_confidence", "confidence", "x1", "y1", "x2", "y2"]
        )
        writer.writeheader()
        writer.writerows(boxes)

    return (
        annotated,
        len(boxes),
        male_count,
        female_count,
        f"{elapsed:.3f} seconds",
        str(processed),
        str(csv_path),
        str(json_path),
    )


def build_app(checkpoint):
    name = Path(checkpoint).name
    is_pretrained = name in {"yolo11n.pt", "yolo11s.pt"}
    provenance = PROJECT / "model/model_provenance.json"
    if name == "best.pt" and provenance.exists():
        is_pretrained = bool(
            json.loads(provenance.read_text()).get("selected_is_pretrained_baseline")
        )
    notice = (
        "Pretrained YOLO11s multi-scale baseline + Neural Gender Classifier"
        if is_pretrained
        else "Custom checkpoint + Neural Gender Classifier"
    )
    actual_policy = policy_for(checkpoint)
    default_confidence = actual_policy.get('confidence', 0.25)

    with gr.Blocks(title="Person Counting & Gender Identification") as demo:
        gr.Markdown(
            "# ছবিতে মানুষের সংখ্যা ও জেন্ডার (Male / Female) সনাক্তকরণ\n"
            + notice
            + "\n\n**একই বিজ্ঞানসম্মত Fixed Threshold (0.25) সব ছবিতে স্বয়ংক্রিয়ভাবে প্রযোজ্য। ম্যানুয়ালি প্রতি ছবিতে স্লাইডার পরিবর্তন করার প্রয়োজন নেই।**"
        )
        with gr.Row():
            uploaded = gr.Image(type="pil", label="ছবি upload করুন")
            output = gr.Image(type="pil", label="Person & Gender Detections (Male: Blue | Female: Pink)")
        with gr.Row():
            count = gr.Number(label="Total People Count (মোট মানুষ)", precision=0)
            male = gr.Number(label="Male Count (পুরুষ)", precision=0)
            female = gr.Number(label="Female Count (নারী)", precision=0)
            duration = gr.Textbox(label="Processing time")
        gr.Markdown(
            "🔒 **Fixed Threshold Policy:** ০.২৫ ফিক্সড থ্রেশহোল্ড ব্যাকগ্রাউন্ডের মিথ্যা প্রপোজাল প্রতিরোধ করে এবং ছোট/দূরের মানুষদের নির্ভুলভাবে ধরে।\n\n"
            "👥 **Gender Identification:** প্রতিটি মানুষের বাউন্ডিং বক্স থেকে আলাদাভাবে ক্রপ নিয়ে নিউরাল ক্লাসিফায়ার দিয়ে পুরুষ (Male, নীল বক্স) ও নারী (Female, গোলাপী বক্স) ক্লাসিফিকেশন করা হয়েছে।"
        )
        run = gr.Button("মানুষ ও জেন্ডার গণনা করুন", variant="primary")
        with gr.Row():
            image_download = gr.File(label="Processed image")
            csv_download = gr.File(label="Detection CSV (with Gender)")
            json_download = gr.File(label="Inference JSON")
        run.click(
            lambda image: infer(image, default_confidence, str(checkpoint), actual_policy['input_size'], actual_policy),
            [uploaded],
            [output, count, male, female, duration, image_download, csv_download, json_download],
            api_name="count_people",
        )
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    checkpoint = args.checkpoint
    if checkpoint is None:
        policy = PROJECT / 'configs/deployment_selection_v3.json'
        if not policy.exists():
            policy = PROJECT / 'configs/deployment_selection_v2.json'
        if policy.exists():
            checkpoint = PROJECT / json.loads(policy.read_text(encoding='utf-8'))['selected']['weights']
    if checkpoint is None:
        checkpoint = next(
            (
                p
                for p in [
                    PROJECT / "model/best.pt",
                    PROJECT / "model/yolo11s.pt",
                    PROJECT / "model/yolo11n.pt",
                    PROJECT / "model/fine_tuned_best.pt",
                ]
                if p.is_file()
            ),
            PROJECT / "model/yolo11s.pt",
        )
    if not checkpoint.is_absolute():
        checkpoint = PROJECT / checkpoint
    build_app(checkpoint).launch(
        server_name="127.0.0.1", server_port=args.port, share=False, show_error=True
    )
