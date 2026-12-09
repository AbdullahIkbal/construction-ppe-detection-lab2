
import streamlit as st
from ultralytics import YOLO
from PIL import Image, ImageOps
from pathlib import Path
from io import BytesIO
import pandas as pd
import threading

st.set_page_config(
    page_title="Construction PPE Detection",
    page_icon="👷",
    layout="wide"
)

@st.cache_resource
def load_model():
    path = Path(__file__).parent / "best.pt"
    return YOLO(str(path)), threading.Lock()

model, lock = load_model()

st.title("Construction PPE Detection")

st.write(
    "Upload a construction site image to detect "
    "personal protective equipment using YOLO11."
)

st.sidebar.header("Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold", 0.10, 0.90, 0.25, 0.05
)

uploaded = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded is not None:

    image = ImageOps.exif_transpose(
        Image.open(uploaded)
    ).convert("RGB")

    with st.spinner("Detecting objects..."):
        with lock:
            result = model.predict(
                image,
                conf=confidence,
                imgsz=640,
                device="cpu",
                verbose=False
            )[0]

        output = Image.fromarray(
            result.plot()[:, :, ::-1]
        )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("Detection Result")
        st.image(output, use_container_width=True)

    st.metric("Total Detected Objects", len(result.boxes))

    detections = []

    for box in result.boxes:
        detections.append({
            "Object": model.names[int(box.cls.item())],
            "Confidence": f"{box.conf.item():.2%}"
        })

    if detections:
        st.subheader("Detection Details")
        st.dataframe(
            pd.DataFrame(detections),
            use_container_width=True
        )
    else:
        st.info("No objects detected.")

    buffer = BytesIO()
    output.save(buffer, format="PNG")

    st.download_button(
        "Download Detection Result",
        data=buffer.getvalue(),
        file_name="detection_result.png",
        mime="image/png"
    )

st.sidebar.markdown("---")
st.sidebar.write("Model: Fine-tuned YOLO11 Nano")
st.sidebar.write("Dataset: Construction-PPE")
st.sidebar.write("Training: 20 epochs")
st.caption("Educational prototype - not a certified safety system.")
