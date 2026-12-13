import math
import glob
from PIL import Image
from ultralytics import YOLO

def iou(a, b):
    inter = max(0, min(a['x2'], b['x2']) - max(a['x1'], b['x1'])) * max(0, min(a['y2'], b['y2']) - max(a['y1'], b['y1']))
    union = (a['x2'] - a['x1']) * (a['y2'] - a['y1']) + (b['x2'] - b['x1']) * (b['y2'] - b['y1']) - inter
    return inter / union if union > 0 else 0

def old_merge(base, detail, width, height, policy):
    kept = [
        box for box in base
        if policy.get('consensus_floor') is None 
        or box['confidence'] >= policy['consensus_floor']
        or any(d['confidence'] >= policy['support_confidence'] and iou(box, d) > policy['match_iou'] for d in detail)
    ]
    for box in sorted(detail, key=lambda b: b['confidence'], reverse=True):
        if box['confidence'] < policy['detail_confidence']:
            continue
        side = math.sqrt((box['x2'] - box['x1']) * (box['y2'] - box['y1'])) * 640 / max(width, height)
        if side > policy['max_normalized_side']:
            continue
        if all(iou(box, k) <= policy['match_iou'] for k in kept):
            kept.append(box)
        if len(kept) >= 300:
            break
    return sorted(kept, key=lambda b: b['confidence'], reverse=True)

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
    'images_512/images_512/adjusting_164.jpg',
    'images_512/images_512/adjusting_181.jpg',
    'images_512/images_512/adjusting_183.jpg'
]

for p in test_files:
    img = Image.open(p).convert("RGB")
    res_640 = yolo.predict(img, classes=[0], conf=0.25, imgsz=640, verbose=False)[0]
    base_boxes = [{'x1': b[0], 'y1': b[1], 'x2': b[2], 'y2': b[3], 'confidence': c} 
                  for b, c in zip(res_640.boxes.xyxy.cpu().numpy(), res_640.boxes.conf.cpu().numpy())]
    res_1024 = yolo.predict(img, classes=[0], conf=0.15, imgsz=1024, verbose=False)[0]
    detail_boxes = [{'x1': b[0], 'y1': b[1], 'x2': b[2], 'y2': b[3], 'confidence': c} 
                    for b, c in zip(res_1024.boxes.xyxy.cpu().numpy(), res_1024.boxes.conf.cpu().numpy())]
    old_res = old_merge(base_boxes, detail_boxes, img.width, img.height, policy)
    new_res = improved_merge(base_boxes, detail_boxes, img.width, img.height, policy)
    print(f"{p}: Base640={len(base_boxes)}, Detail1024={len(detail_boxes)} -> OldMerge={len(old_res)}, ImprovedMerge={len(new_res)}")
