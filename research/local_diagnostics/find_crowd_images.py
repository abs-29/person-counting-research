import glob
import os
from PIL import Image
from ultralytics import YOLO

yolo = YOLO("Person_Counting_Research/model/yolo11s.pt")

print("Searching for images with crowds (>= 5 people)...")
found = []
for p in glob.glob("images_512/images_512/*.jpg")[:100]:
    res = yolo.predict(p, classes=[0], conf=0.25, imgsz=640, verbose=False)[0]
    count = len(res.boxes)
    if count >= 4:
        found.append((p, count))
        print(f"Found crowd image: {p} with {count} people at 640")
        if len(found) >= 5:
            break

print("Top crowd images found:", found)
