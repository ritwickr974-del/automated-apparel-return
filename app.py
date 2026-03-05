# app.py
import os
import tempfile
from io import BytesIO

import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Automated Apparel Return", page_icon="🧥")
st.title("🧥 Automated Apparel Return (Stain / Hole)")
st.write("Take a photo (webcam) or upload an image. The model predicts the class and gives a return decision.")

# Load model once
@st.cache_resource
def load_model():
    return YOLO("runs/classify/train/weights/best.pt")

model = load_model()

# UI controls
CONF_MANUAL_REVIEW = st.slider("Manual review if confidence below", 0.0, 1.0, 0.60, 0.01)

st.subheader("📷 Take a photo")
cam = st.camera_input("Capture fabric image")

st.subheader("📤 Or upload an image")
uploaded = st.file_uploader("Upload an image (jpg/png)", type=["jpg", "jpeg", "png"])

# Decide which input to use
image_bytes = None
if cam is not None:
    image_bytes = cam.getvalue()
elif uploaded is not None:
    image_bytes = uploaded.getvalue()

if image_bytes is not None:
    # Read image bytes safely for both camera + upload
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    st.image(img, caption="Input image", use_container_width=True)

    # Ultralytics predict expects a file path, so write temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        img.save(tmp.name)
        tmp_path = tmp.name

    try:
        r = model.predict(source=tmp_path, verbose=False)[0]
        class_id = r.probs.top1
        class_name = model.names[class_id]
        conf = float(r.probs.top1conf)

        st.subheader("Result")
        st.write(f"**Predicted:** `{class_name}`")
        st.write(f"**Confidence:** `{conf:.2f}`")

        # Decision rules
        if conf < CONF_MANUAL_REVIEW:
            decision = "MANUAL_REVIEW"
            reason = "Low confidence"
        else:
            if class_name in ["stain", "hole"]:
                decision = "RETURN"
                reason = f"Detected {class_name}"
            elif class_name == "defect free":
                decision = "DO_NOT_RETURN"
                reason = "No defect detected"
            else:
                decision = "MANUAL_REVIEW"
                reason = "Unknown class"

        # Display decision
        if decision == "RETURN":
            st.success(f"✅ Decision: {decision} — {reason}")
        elif decision == "DO_NOT_RETURN":
            st.info(f"ℹ️ Decision: {decision} — {reason}")
        else:
            st.warning(f"⚠️ Decision: {decision} — {reason}")

    finally:
        # Always clean up temp file
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
else:
    st.info("Use the camera above or upload an image to get a decision.")