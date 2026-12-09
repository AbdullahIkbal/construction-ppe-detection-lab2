import streamlit as st
from ultralytics import YOLO
from PIL import Image, ImageOps
from pathlib import Path
from io import BytesIO
from collections import Counter
import pandas as pd
import threading
import zipfile
import hashlib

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

st.title("👷 Construction PPE Detection")

st.write(
    "AI-based personal protective equipment detection "
    "for construction site images."
)

st.sidebar.header("Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    0.10, 0.90, 0.25, 0.05
)

st.sidebar.markdown("---")
st.sidebar.write("Model: Fine-tuned YOLO11 Nano")
st.sidebar.write("Dataset: Construction-PPE")
st.sidebar.write("Training: 20 epochs")
st.sidebar.write("Object classes: 12")
st.sidebar.write("Maximum images: 20")

uploaded_files = st.file_uploader(
    "Upload one or more images",
    type=["jpg", "jpeg", "png", "webp"],
    accept_multiple_files=True
)

st.caption("Upload up to 20 images, maximum 10 MB per image.")

def image_bytes(image, fmt="PNG"):
    buffer = BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()

def analyze_image(file, index):

    image = ImageOps.exif_transpose(
        Image.open(file)
    ).convert("RGB")

    image.thumbnail((1600, 1600))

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

    detections = []

    for box in result.boxes:

        label = model.names[int(box.cls.item())]
        score = float(box.conf.item())

        detections.append({
            "Image": file.name,
            "Object": label,
            "Confidence": round(score * 100, 2)
        })

    return {
        "name": file.name,
        "index": index,
        "original": image_bytes(image, "JPEG"),
        "output": image_bytes(output),
        "detections": detections
    }


if uploaded_files:

    if len(uploaded_files) > 20:
        st.error("Please upload a maximum of 20 images.")
        st.stop()

    if any(f.size > 10 * 1024 * 1024 for f in uploaded_files):
        st.error("Each image must be smaller than 10 MB.")
        st.stop()

    signature = (
        confidence,
        tuple(
            (f.name, hashlib.sha256(f.getbuffer()).hexdigest())
            for f in uploaded_files
        )
    )

    st.info(f"{len(uploaded_files)} image(s) selected.")

    if st.button(
        "Start Detection",
        type="primary",
        use_container_width=True
    ):

        progress = st.progress(0)
        status = st.empty()

        results = []
        errors = []

        for i, file in enumerate(uploaded_files):

            status.write(
                f"Processing {i + 1}/{len(uploaded_files)}: "
                f"{file.name}"
            )

            try:
                file.seek(0)
                results.append(analyze_image(file, i + 1))
            except Exception:
                errors.append(file.name)

            progress.progress(
                (i + 1) / len(uploaded_files)
            )

        status.empty()
        progress.empty()

        st.session_state["ppe_results"] = results
        st.session_state["ppe_errors"] = errors
        st.session_state["ppe_signature"] = signature

    if st.session_state.get("ppe_signature") == signature:

        results = st.session_state.get("ppe_results", [])
        errors = st.session_state.get("ppe_errors", [])

        for name in errors:
            st.warning(f"Could not process: {name}")

        if not results:
            st.error("No images were processed successfully.")
            st.stop()

        st.success(
            f"{len(results)} image(s) processed successfully!"
        )

        all_detections = [
            detection
            for item in results
            for detection in item["detections"]
        ]

        total_objects = len(all_detections)

        average_confidence = (
            sum(d["Confidence"] for d in all_detections)
            / total_objects
            if total_objects else 0
        )

        missing_ppe = sum(
            1 for d in all_detections
            if d["Object"].lower().startswith("no_")
        )

        st.header("Analysis Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Images Processed", len(results))
        col2.metric("Total Detections", total_objects)

        col3.metric(
            "Average Confidence",
            f"{average_confidence:.1f}%" if total_objects else "N/A"
        )

        col4.metric("Missing PPE Detections", missing_ppe)

        if missing_ppe > 0:
            st.warning(
                f"{missing_ppe} potential missing PPE "
                "detections were identified."
            )

        counts = Counter(
            d["Object"] for d in all_detections
        )

        if counts:

            st.subheader("Object Distribution")

            chart_df = pd.DataFrame({
                "Object": list(counts.keys()),
                "Count": list(counts.values())
            }).set_index("Object")

            st.bar_chart(chart_df)

        st.header("Individual Image Results")

        selected = st.selectbox(
            "Select an image to view",
            range(len(results)),
            format_func=lambda i: (
                f"{i + 1}. {results[i]['name']}"
            )
        )

        item = results[selected]

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Image")
            st.image(
                item["original"],
                use_container_width=True
            )

        with col2:
            st.subheader("Detection Result")
            st.image(
                item["output"],
                use_container_width=True
            )

        st.metric(
            "Objects in Selected Image",
            len(item["detections"])
        )

        if item["detections"]:

            st.subheader("Detection Details")

            st.dataframe(
                pd.DataFrame(item["detections"]),
                use_container_width=True,
                hide_index=True
            )

        else:
            st.info("No objects detected in this image.")

        st.download_button(
            "Download Selected Image",
            data=item["output"],
            file_name=f"result_{item['index']}.png",
            mime="image/png"
        )

        st.header("Download Reports")

        df = pd.DataFrame(
            all_detections,
            columns=["Image", "Object", "Confidence"]
        )

        summary = pd.DataFrame([
            {
                "Image": item["name"],
                "Total Detections": len(item["detections"]),
                "Missing PPE Detections": sum(
                    1 for d in item["detections"]
                    if d["Object"].lower().startswith("no_")
                )
            }
            for item in results
        ])

        csv_data = df.to_csv(index=False).encode("utf-8")

        zip_buffer = BytesIO()

        with zipfile.ZipFile(
            zip_buffer, "w", zipfile.ZIP_DEFLATED
        ) as archive:

            for item in results:

                archive.writestr(
                    f"result_{item['index']}.png",
                    item["output"]
                )

            archive.writestr(
                "detection_report.csv",
                csv_data
            )

            archive.writestr(
                "image_summary.csv",
                summary.to_csv(index=False)
            )

        col1, col2 = st.columns(2)

        with col1:

            st.download_button(
                "Download CSV Report",
                data=csv_data,
                file_name="detection_report.csv",
                mime="text/csv",
                use_container_width=True
            )

        with col2:

            st.download_button(
                "Download All Results (ZIP)",
                data=zip_buffer.getvalue(),
                file_name="ppe_detection_results.zip",
                mime="application/zip",
                use_container_width=True
            )

    else:
        st.info("Click Start Detection to analyze the selected images.")

else:
    st.info("Please upload images to start detection.")

st.markdown("---")

st.caption(
    "Lab Assignment 2 | YOLO11 Object Detection | "
    "Educational prototype - not a certified safety system."
)
