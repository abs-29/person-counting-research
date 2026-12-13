from PIL import Image
from ultralytics import YOLO

def get_crop_box_old(x1, y1, x2, y2, img_w, img_h):
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    if bh > bw * 1.2:
        crop_h = bh * 0.45
        side = min(bw, crop_h)
        cx = x1 + bw / 2
        cy = y1 + crop_h / 2
    else:
        side = min(bw, bh)
        cx = x1 + bw / 2
        cy = y1 + side / 2
    sx = max(0, min(img_w - side, cx - side / 2))
    sy = max(0, min(img_h - side, cy - side / 2))
    return int(sx), int(sy), int(sx + side), int(sy + side)

def get_crop_box_improved(x1, y1, x2, y2, img_w, img_h):
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    
    # Head and face are at the top (y1).
    # In full body (bh > bw * 1.2), head + upper torso is top 40-50% of the person.
    # Take a square crop starting right at the top of head (y1 - margin) to capture full hair and face.
    if bh > bw * 1.2:
        side = max(bw, min(bh * 0.5, bw * 1.5))
        # Ensure side fits in image
        side = min(side, float(min(img_w, img_h)))
        cx = x1 + bw / 2
        # Start top slightly above y1 to capture hair, but clamp to 0
        sy = max(0.0, y1 - side * 0.05)
        # If sy + side exceeds image, pull it up
        if sy + side > img_h:
            sy = max(0.0, img_h - side)
        sx = max(0.0, min(img_w - side, cx - side / 2))
    else:
        # Seated / bust / square box
        side = min(max(bw, bh), float(min(img_w, img_h)))
        cx = x1 + bw / 2
        sy = max(0.0, y1 - side * 0.05)
        if sy + side > img_h:
            sy = max(0.0, img_h - side)
        sx = max(0.0, min(img_w - side, cx - side / 2))
        
    return int(sx), int(sy), int(sx + side), int(sy + side)

# Test on a sample coordinate: x1=100, y1=50, x2=200, y2=450 (100x400 person)
print("100x400 person at (100, 50, 200, 450) on 800x800 image:")
print("Old crop box:", get_crop_box_old(100, 50, 200, 450, 800, 800))
print("Improved crop box:", get_crop_box_improved(100, 50, 200, 450, 800, 800))
