from ultralytics import YOLO

# load trained model
model = YOLO("runs/classify/train/weights/best.pt")

# ask user for image
image_path = input("Enter image path: ")

# run prediction
result = model.predict(source=image_path, verbose=False)[0]

# get predicted class
class_id = result.probs.top1
class_name = model.names[class_id]
confidence = float(result.probs.top1conf)

print(f"\nPredicted: {class_name} ({confidence:.2f})")

# return logic
if class_name in ["stain", "hole"]:
    print("Decision: RETURN")
elif class_name == "defect free":
    print("Decision: DO_NOT_RETURN")
else:
    print("Decision: MANUAL_REVIEW")