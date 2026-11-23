"""Frozen LLaVA direct vs detector-assisted counting on exactly the same images.

Requires extra GPU dependencies and model download. Not executed by writing code.
Default is a clearly labelled VALIDATION PILOT, never full-test performance.
"""

import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path
from runtime_support import configure_runtime

PROJECT = configure_runtime()


def parse_count(text):
    match = re.fullmatch(r"\s*(?:COUNT\s*[:=]\s*)?(\d+)\s*[.!]?\s*", text, re.I)
    return int(match.group(1)) if match else None


def summarize(rows, key):
    valid = [r for r in rows if r[key] is not None]
    return {
        "images": len(rows),
        "valid_responses": len(valid),
        "invalid_response_rate": 1 - len(valid) / len(rows),
        "exact_match_accuracy_all_images": sum(
            r[key] == r["ground_truth_count"] for r in valid
        )
        / len(rows),
        "mae_valid_responses_only": sum(
            abs(r[key] - r["ground_truth_count"]) for r in valid
        )
        / len(valid)
        if valid
        else None,
        "rmse_valid_responses_only": math.sqrt(
            sum((r[key] - r["ground_truth_count"]) ** 2 for r in valid) / len(valid)
        )
        if valid
        else None,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["validation"], default="validation")
    p.add_argument("--limit", type=int, default=64)
    p.add_argument("--detector", type=Path, required=True)
    p.add_argument("--device", default="0")
    p.add_argument("--model", default="llava-hf/llava-1.5-7b-hf")
    p.add_argument(
        "--revision",
        default="main",
        help="Resolved once to a commit SHA and saved with results.",
    )
    args = p.parse_args()
    import torch
    from PIL import Image

    assert torch.cuda.is_available(), (
        "This 7B LLaVA comparison requires a CUDA GPU; no VLM inference or model download was started."
    )
    from transformers import (
        AutoProcessor,
        LlavaForConditionalGeneration,
        BitsAndBytesConfig,
    )
    from huggingface_hub import HfApi
    from ultralytics import YOLO

    assert args.limit > 0
    destination = PROJECT / "results/experiments/vlm_hybrid_validation_pilot"
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "metrics.json").exists():
        raise RuntimeError(
            "Completed VLM pilot already exists. Preserve results before a justified new experiment."
        )
    execution = {
        "status": "RUNNING",
        "split": "validation",
        "requested_images": args.limit,
        "vlm": args.model,
        "seed": 42,
        "detector": str(args.detector),
        "inference_started": False,
    }
    (destination / "execution.json").write_text(
        json.dumps(execution, indent=2), encoding="utf-8"
    )
    rows = json.loads((PROJECT / "results/dataset/validation.json").read_text())[
        : args.limit
    ]
    revision = HfApi().model_info(args.model, revision=args.revision).sha
    processor = AutoProcessor.from_pretrained(args.model, revision=revision)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16
    )
    vlm = LlavaForConditionalGeneration.from_pretrained(
        args.model,
        revision=revision,
        quantization_config=quantization,
        torch_dtype=torch.float16,
        device_map={"": int(args.device)},
    )
    vlm.eval()
    torch.manual_seed(42)
    processor.tokenizer.padding_side = "left"
    processor.patch_size = vlm.config.vision_config.patch_size
    processor.vision_feature_select_strategy = vlm.config.vision_feature_select_strategy
    processor.num_additional_image_tokens = 1  # LLaVA 1.5 CLIP adds a CLS token.
    # Preserve the whole scene: a center crop could remove counted people.
    processor.image_processor.do_pad = True
    detector = args.detector if args.detector.is_absolute() else PROJECT / args.detector
    model = YOLO(str(detector))
    answers = []

    def ask(image, question):
        conversation = [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": question}],
            }
        ]
        prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
        inputs = processor(images=image, text=prompt, return_tensors="pt").to(
            vlm.device, torch.float16
        )
        with torch.inference_mode():
            output = vlm.generate(**inputs, max_new_tokens=16, do_sample=False)
        text = processor.decode(
            output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()
        return text, parse_count(text)

    with detector.open("rb") as f:
        detector_sha256 = hashlib.file_digest(f, "sha256").hexdigest()
    execution.update(
        inference_started=True,
        model_revision=revision,
        detector_sha256=detector_sha256,
        image_preprocessing="whole-scene square padding using LLaVA processor mean",
    )
    (destination / "execution.json").write_text(
        json.dumps(execution, indent=2), encoding="utf-8"
    )
    for i, row in enumerate(rows):
        # Working copies are present in both Windows and the portable archive.
        image_path = (
            PROJECT / "data_yolo/images/validation" / f"coco_{row['coco_id']:012d}.jpg"
        )
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        start = time.perf_counter()
        direct_question = "How many distinct people are visible? Count partially visible people. Return only one non-negative integer."
        direct_text, direct = ask(image, direct_question)
        direct_seconds = time.perf_counter() - start
        start = time.perf_counter()
        detection = model.predict(
            image,
            classes=[0],
            conf=0.25,
            iou=0.7,
            imgsz=640,
            device=args.device,
            verbose=False,
        )[0]
        detector_seconds = time.perf_counter() - start
        boxes = detection.boxes.xyxy.cpu().tolist()
        evidence = (
            "; ".join(
                f"{j + 1}: {[round(v, 1) for v in b]}" for j, b in enumerate(boxes)
            )
            or "No proposals."
        )
        question = (
            "A person detector proposes these xyxy regions in this image: "
            + evidence
            + ". Independently inspect the image, remove duplicate or false proposals and include missed people. Return only the total as one non-negative integer."
        )
        start = time.perf_counter()
        hybrid_text, hybrid = ask(image, question)
        hybrid_seconds = time.perf_counter() - start
        answers.append(
            {
                "coco_id": row["coco_id"],
                "ground_truth_count": row["count"],
                "direct_vlm_count": direct,
                "detector_count": len(boxes),
                "hybrid_count": hybrid,
                "direct_response": direct_text,
                "hybrid_response": hybrid_text,
                "direct_prompt": direct_question,
                "hybrid_prompt": question,
                "detector_boxes_xyxy": boxes,
                "direct_seconds": direct_seconds,
                "detector_seconds": detector_seconds,
                "hybrid_vlm_seconds": hybrid_seconds,
            }
        )
        (destination / "predictions.json").write_text(
            json.dumps(answers, indent=2), encoding="utf-8"
        )
        print(json.dumps({"completed": i + 1, "total": len(rows)}), flush=True)
    result = {
        "status": "COMPLETED_VALIDATION_PILOT",
        "model": args.model,
        "model_revision": revision,
        "detector_sha256": detector_sha256,
        "vlm_fine_tuned_on_our_images": False,
        "image_subset_policy": "first N of frozen validation manifest, identical images for all systems",
        "direct": summarize(answers, "direct_vlm_count"),
        "detector": summarize(answers, "detector_count"),
        "hybrid": summarize(answers, "hybrid_count"),
        "limitations": "Detector-informed prompting can anchor the VLM. Invalid responses count as incorrect for exact accuracy and are reported separately for MAE. Not full-test metrics.",
    }
    (destination / "metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    execution.update(status="COMPLETED_VALIDATION_PILOT", completed_images=len(answers))
    (destination / "execution.json").write_text(
        json.dumps(execution, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
