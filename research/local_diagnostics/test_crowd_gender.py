import math
from PIL import Image
from ultralytics import YOLO
import onnxruntime as ort
import numpy as np

def iou(a, b):
    inter = max(0, min(a['x2'], b['x2']) - max(a['x1'], b['x1'])) * max(0, min(a['y2'], b['y2']) - max(a['y1'], b['y1']))
    union = (a['x2'] - a['x1']) * (a['y2'] - a['y1']) + (b['x2'] - b['x1']) * (b['y2'] - b['y1']) - inter
    return inter / union if union > 0 else 0

def improved_merge(base, detail, width, height, policy):
    floor = min(policy.get('consensus_floor', 0.25), 0.25)
    kept = [
        box for box in base
        if box['confidence'] >= floor
        or any(d['confidence'] >= policy.get('support_confidence', 0.15) and iou(box, d) > 0.3 for d in detail)
    ]
    for box in sorted(detail, key=lambda b: b['confidence'], reverse=True):
        if box['confidence'] < policy['detail_confidence']:
            continue
        if all(iou(box, k) <= policy['match_iou'] for k in kept):
            kept.append(box)
        if len(kept) >= 300:
            break
    return sorted(kept, key=lambda b: b['confidence'], reverse=True)

yolo = YOLO("Person_Counting_Research/model/yolo11s.pt")
gender_sess = ort.InferenceSession("Person_Counting_Vercel/public/models/gender.onnx", providers=['CPUExecutionProvider'])

policy = {
    'consensus_floor': 0.5,
    'detail_confidence': 0.35,
    'max_normalized_side': 32,
    'match_iou': 0.5,
    'support_confidence': 0.15
}

test_files = [
    'images_512/images_512/adjusting_125.jpg',
    'images_512/images_512/adjusting_142.jpg',
    'images_512/images_512/adjusting_181.jpg'
]

for p in test_files:
    img = Image.open(p).convert("RGB")
    res_640 = yolo.predict(img, classes=[0], conf=0.25, imgsz=640, verbose=False)[0]
    base_boxes = [{'x1': b[0], 'y1': b[1], 'x2': b[2], 'y2': b[3], 'confidence': c} 
                  for b, c in zip(res_640.boxes.xyxy.cpu().numpy(), res_640.boxes.conf.cpu().numpy())]
    res_1024 = yolo.predict(img, classes=[0], conf=0.15, imgsz=1024, verbose=False)[0]
    detail_boxes = [{'x1': b[0], 'y1': b[1], 'x2': b[2], 'y2': b[3], 'confidence': c} 
                    for b, c in zip(res_1024.boxes.xyxy.cpu().numpy(), res_1024.boxes.conf.cpu().numpy())]
    merged = improved_merge(base_boxes, detail_boxes, img.width, img.height, policy)
    
    males = 0
    females = 0
    img_w, img_h = img.size
    for b in merged:
        bw = max(1.0, b['x2'] - b['x1'])
        bh = max(1.0, b['y2'] - b['y1'])
        if bh > bw * 1.2:
            side = max(bw, min(bh * 0.5, bw * 1.5))
        else:
            side = max(bw, bh)
        side = max(16.0, min(side, float(min(img_w, img_h))))
        cx = b['x1'] + bw / 2
        sy = max(0.0, b['y1'] - side * 0.05)
        if sy + side > img_h:
            sy = max(0.0, img_h - side)
        sx = max(0.0, min(img_w - side, cx - side / 2))
        
        crop = img.crop((int(sx), int(sy), int(sx + side), int(sy + side))).resize((224, 224))
        inp = np.array(crop).astype(np.float32) / 255.0
        inp = np.transpose(inp, (2, 0, 1))[np.newaxis, ...]
        out = gender_sess.run(None, {gender_sess.get_inputs()[0].name: inp})[0][0]
        exp_out = np.exp(out - np.max(out))
        probs = exp_out / np.sum(exp_out)
        if probs[1] > probs[0]:
            males += 1
        else:
            females += 1
            
    print(f"File: {p}")
    print(f"  Total People: {len(merged)} (Males: {males}, Females: {females})")
