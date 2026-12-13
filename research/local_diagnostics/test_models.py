import os
import glob
import json
import numpy as np
from PIL import Image
import onnxruntime as ort
from ultralytics import YOLO

print("Testing ONNX and PyTorch models...")

# Check paths
person_onnx_path = "Person_Counting_Vercel/public/models/person.onnx"
gender_onnx_path = "Person_Counting_Vercel/public/models/gender.onnx"
gender_pt_path = "Person_Counting_Research/model/gender.pt"

print(f"Person ONNX exists: {os.path.exists(person_onnx_path)}")
print(f"Gender ONNX exists: {os.path.exists(gender_onnx_path)}")
print(f"Gender PT exists: {os.path.exists(gender_pt_path)}")

# Load gender model
gender_pt = YOLO(gender_pt_path)
gender_session = ort.InferenceSession(gender_onnx_path, providers=['CPUExecutionProvider'])

# Find some images
sample_images = glob.glob("val2017/*.jpg")[:5]
if not sample_images:
    sample_images = glob.glob("images_512/images_512/*.jpg")[:5]

print(f"Found {len(sample_images)} test images: {sample_images}")

for img_path in sample_images:
    img = Image.open(img_path).convert("RGB")
    print(f"\n--- Testing on {img_path} ({img.width}x{img.height}) ---")
    
    # Run YOLO11s detection
    yolo_model = YOLO("Person_Counting_Research/model/yolo11s.pt")
    res = yolo_model.predict(img, classes=[0], conf=0.25, imgsz=640, verbose=False)[0]
    boxes = res.boxes.xyxy.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()
    print(f"YOLO11s (640, conf=0.25) detected {len(boxes)} people")
    
    # Multiscale at 1024
    res_1024 = yolo_model.predict(img, classes=[0], conf=0.15, imgsz=1024, verbose=False)[0]
    boxes_1024 = res_1024.boxes.xyxy.cpu().numpy()
    print(f"YOLO11s (1024, conf=0.15) detected {len(boxes_1024)} people")
    
    # Test gender on detected people
    males = 0
    females = 0
    for i, (b, conf) in enumerate(zip(boxes, confs)):
        x1, y1, x2, y2 = b
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        
        # Test upper body crop
        if bh > bw * 1.2:
            crop_h = bh * 0.45
            side = min(bw, crop_h)
            cx = x1 + bw / 2
            cy = y1 + crop_h / 2
        else:
            side = min(bw, bh)
            cx = x1 + bw / 2
            cy = y1 + side / 2
            
        sx = max(0, min(img.width - side, cx - side / 2))
        sy = max(0, min(img.height - side, cy - side / 2))
        
        crop = img.crop((int(sx), int(sy), int(sx + side), int(sy + side))).resize((224, 224))
        
        # PyTorch prediction
        pt_res = gender_pt.predict(crop, verbose=False)[0]
        pt_gender = gender_pt.names[pt_res.probs.top1]
        pt_conf = float(pt_res.probs.top1conf)
        
        # ONNX prediction
        inp = np.array(crop).astype(np.float32) / 255.0
        inp = np.transpose(inp, (2, 0, 1))[np.newaxis, ...] # [1, 3, 224, 224]
        onnx_out = gender_session.run(None, {gender_session.get_inputs()[0].name: inp})[0][0]
        # Softmax if raw logits
        exp_out = np.exp(onnx_out - np.max(onnx_out))
        probs = exp_out / np.sum(exp_out)
        onnx_gender = "Female" if probs[0] > probs[1] else "Male"
        onnx_conf = float(max(probs))
        
        if onnx_gender == "Male":
            males += 1
        else:
            females += 1
            
        if i < 5:
            print(f"  Person {i+1}: pt={pt_gender} ({pt_conf:.2f}), onnx={onnx_gender} ({onnx_conf:.2f}), box conf={conf:.2f}")
            
    print(f"Summary: Total={len(boxes)}, Males={males}, Females={females}")
