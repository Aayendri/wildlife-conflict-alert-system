
import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from pathlib import Path
import pandas as pd

# -------------------------------
# PROJECT PATHS
# -------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

CUSTOM_MODEL = MODEL_DIR / "wildlife_best.pt"

# -------------------------------
# PAGE SETTINGS
# -------------------------------

st.set_page_config(
    page_title="Wildlife Conflict Alert System",
    page_icon="🐘",
    layout="wide"
)

# -------------------------------
# LOAD MODEL
# -------------------------------

@st.cache_resource
def load_model():

    if CUSTOM_MODEL.exists():
        return YOLO(str(CUSTOM_MODEL)), "Custom Wildlife Model"

    return YOLO("yolov8n.pt"), "YOLOv8 Pretrained Model"


# -------------------------------
# TARGET CLASSES
# -------------------------------

TARGET_CLASSES = {
    "elephant",
    "leopard",
    "wild_boar",
    "wild boar",
    "cattle",
    "cow"
}

DANGEROUS_CLASSES = {
    "elephant",
    "leopard",
    "wild_boar",
    "wild boar"
}


# -------------------------------
# MAIN DASHBOARD
# -------------------------------

st.title("🐘 Wildlife Conflict Alert System")

st.write(
    "AI-powered wildlife intrusion detection "
    "and alert monitoring prototype."
)

try:
    model, model_type = load_model()
    st.success(f"Model loaded: {model_type}")

except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


# -------------------------------
# SIDEBAR
# -------------------------------

st.sidebar.header("Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=0.95,
    value=0.50,
    step=0.05
)

st.sidebar.info(
    "Upload an image to detect wildlife."
)


# -------------------------------
# IMAGE UPLOAD
# -------------------------------

st.subheader("Upload Wildlife Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    if st.button("Start Wildlife Detection"):

        image_array = np.array(image)

        names = model.names

        if isinstance(names, list):
            names = dict(enumerate(names))

        target_ids = [
            class_id
            for class_id, class_name in names.items()
            if str(class_name).lower().replace("-", "_").replace(" ", "_")
            in TARGET_CLASSES
        ]

        if not target_ids:

            st.warning(
                "This model does not contain the required "
                "wildlife classes. Custom training is required."
            )

        else:

            with st.spinner("Analyzing image..."):

                results = model.predict(
                    source=image_array,
                    conf=confidence,
                    classes=target_ids,
                    verbose=False
                )

                result = results[0]

                annotated = result.plot()

                annotated = cv2.cvtColor(
                    annotated,
                    cv2.COLOR_BGR2RGB
                )

                st.subheader("Detection Result")

                st.image(
                    annotated,
                    caption="AI Detection Output",
                    use_container_width=True
                )

                # -----------------------
                # COLLECT DETECTIONS
                # -----------------------

                detections = []

                if result.boxes is not None:

                    for box in result.boxes:

                        class_id = int(box.cls[0])

                        label = str(
                            names[class_id]
                        ).lower().replace("-", "_").replace(" ", "_")

                        score = float(box.conf[0])

                        detections.append({
                            "Animal": label,
                            "Confidence": round(score * 100, 2)
                        })

                # -----------------------
                # ALERT SYSTEM
                # -----------------------

                st.subheader("Wildlife Alert Status")

                if detections:

                    df = pd.DataFrame(detections)

                    st.dataframe(
                        df,
                        use_container_width=True
                    )

                    risky = any(
                        item["Animal"] in DANGEROUS_CLASSES
                        for item in detections
                    )

                    if risky:

                        st.error(
                            "⚠️ WILDLIFE INTRUSION ALERT! "
                            "Potentially dangerous wildlife detected."
                        )

                    else:

                        st.warning(
                            "Animal detected. "
                            "Please verify the situation."
                        )

                    st.metric(
                        "Total Animals Detected",
                        len(detections)
                    )

                else:

                    st.success(
                        "No target wildlife detected in this image."
                    )

                # -----------------------
                # SAVE OUTPUT
                # -----------------------

                output_path = OUTPUT_DIR / "last_detection.jpg"

                Image.fromarray(annotated).save(output_path)

                st.success(
                    f"Detection result saved: {output_path}"
                )

                st.download_button(
                    "Download Detection Image",
                    data=output_path.read_bytes(),
                    file_name="wildlife_detection.jpg",
                    mime="image/jpeg"
                )

# -------------------------------
# FOOTER
# -------------------------------

st.divider()

st.caption(
    "Wildlife Conflict Alert System | "
    "AI-based academic prototype"
)
