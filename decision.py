from ultralytics import YOLO

MODEL_PATH = "runs/detect/train/weights/best.pt"
model = YOLO(MODEL_PATH)

# detection threshold (what boxes we even consider)
CONF_DET = 0.20

# decision thresholds (tune these)
CONF_RETURN = 0.50          # require strong confidence to auto-return
RATIO_RETURN = 0.03         # 3% of image area (start here)
HUGE_RATIO = 0.30           # if box covers >30% it's suspicious

def box_area_xyxy(xyxy):
    x1, y1, x2, y2 = xyxy
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)

image_path = input("Enter image path: ").strip()

r = model.predict(source=image_path, conf=CONF_DET, verbose=False)[0]
img_h, img_w = r.orig_shape
img_area = float(img_w * img_h)

if r.boxes is None or len(r.boxes) == 0:
    print("DO_NOT_RETURN (no stain detected)")
    raise SystemExit

# find the "most severe" box by area ratio
best = None
for b in r.boxes:
    conf = float(b.conf[0])
    xyxy = b.xyxy[0].tolist()
    ratio = box_area_xyxy(xyxy) / img_area
    if best is None or ratio > best["ratio"]:
        best = {"conf": conf, "ratio": ratio}

print(f"best_stain_conf={best['conf']:.3f}, best_stain_ratio={best['ratio']:.4f}")

# decision logic
if best["ratio"] >= HUGE_RATIO and best["conf"] < CONF_RETURN:
    print("MANUAL_REVIEW (huge box but low confidence)")
elif best["conf"] >= CONF_RETURN and best["ratio"] >= RATIO_RETURN:
    print("RETURN (confident + large enough stain)")
else:
    print("DO_NOT_RETURN (not confident or too small)")   