import io
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from fpdf import FPDF
from PIL import Image, ImageOps
from ultralytics import YOLO

MODEL_PATH = "best_pcb_yolo.pt"     # trained YOLOv8s (selected model)
SAMPLE_DIR = "samples"              # optional folder of test images
DEFAULT_CONF = 0.55                 # best-F1 threshold from test-set evaluation
COLUMNS = ["Defect", "Confidence", "x1", "y1", "x2", "y2"]

st.set_page_config(page_title="PCB Defect Detector", page_icon="🔍", layout="wide")


@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)


def run_detection(model, image, conf, iou):
    """Run YOLO on a PIL image. Returns annotated PIL image, detections table, time in ms."""
    rgb = np.array(image.convert("RGB"))
    t0 = time.time()
    result = model.predict(rgb[:, :, ::-1], conf=conf, iou=iou, imgsz=640,
                           device="cpu", verbose=False)[0]
    elapsed_ms = (time.time() - t0) * 1000
    annotated = Image.fromarray(result.plot()[:, :, ::-1])
    rows = []
    for b in result.boxes:
        x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
        rows.append([model.names[int(b.cls)], round(float(b.conf), 3), x1, y1, x2, y2])
    return annotated, pd.DataFrame(rows, columns=COLUMNS), elapsed_ms


def to_png_bytes(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def latin(text):
    return str(text).encode("latin-1", "replace").decode("latin-1")


def make_pdf(name, conf, iou, df, annotated, elapsed_ms):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "PCB Defect Detection Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=10)
    pdf.cell(0, 6, f"Date: {datetime.now():%Y-%m-%d %H:%M}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, f"Image: {latin(name)}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, "Model: YOLOv8s (trained on PKU-Market-PCB)", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, f"Confidence threshold: {conf:.2f} | IoU threshold: {iou:.2f} | "
                   f"Inference: {elapsed_ms:.0f} ms", new_x="LMARGIN", new_y="NEXT")
    verdict = f"FAIL - {len(df)} defect(s) found" if len(df) else "PASS - no defects detected"
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, f"Result: {verdict}", new_x="LMARGIN", new_y="NEXT")

    buf = io.BytesIO()
    annotated.convert("RGB").save(buf, format="JPEG", quality=85)
    buf.seek(0)
    pdf.image(buf, w=180)

    if len(df):
        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 10)
        widths = [45, 25, 30, 30, 30, 30]
        for w, h in zip(widths, ["Defect", "Conf.", "x1", "y1", "x2", "y2"]):
            pdf.cell(w, 7, h, border=1)
        pdf.ln()
        pdf.set_font("Helvetica", size=10)
        for _, r in df.head(80).iterrows():
            for w, v in zip(widths, r.tolist()):
                pdf.cell(w, 6, latin(v), border=1)
            pdf.ln()
    return bytes(pdf.output())


def load_image(src):
    return ImageOps.exif_transpose(Image.open(src))


# ----------------------------- UI -----------------------------
st.title("🔍 PCB Defect Detector")
st.caption("Real-time detection of 6 PCB defect types (missing hole, mouse bite, open circuit, "
           "short, spur, spurious copper) using a trained YOLOv8s model.")

model = load_model()

with st.sidebar:
    st.header("Settings")
    conf = st.slider("Confidence threshold", 0.05, 0.95, DEFAULT_CONF, 0.05,
                     help="Higher = fewer false alarms but more missed defects. "
                          "0.55 is the best-F1 value found on the test set.")
    iou = st.slider("IoU threshold", 0.10, 0.90, 0.45, 0.05,
                    help="Boxes overlapping more than this are merged (non-maximum suppression).")
    samples = sorted(f for f in os.listdir(SAMPLE_DIR)
                     if f.lower().endswith((".jpg", ".jpeg", ".png"))) if os.path.isdir(SAMPLE_DIR) else []
    sample_choice = st.selectbox("Or try a sample image", ["None"] + samples) if samples else "None"
    st.markdown("---")
    st.caption("Model: YOLOv8s | Test mAP@0.5 = 0.848 | Dataset: PKU-Market-PCB")

uploaded = st.file_uploader("Upload one or more PCB images", type=["jpg", "jpeg", "png"],
                            accept_multiple_files=True)

inputs = [(f.name, load_image(f)) for f in uploaded]
if sample_choice != "None":
    inputs.append((sample_choice, load_image(os.path.join(SAMPLE_DIR, sample_choice))))

if not inputs:
    st.info("Upload a PCB image (or pick a sample in the sidebar) to start.")
    st.stop()

for i, (name, image) in enumerate(inputs):
    st.divider()
    st.subheader(name)
    with st.spinner("Detecting defects..."):
        annotated, df, ms = run_detection(model, image, conf, iou)

    left, right = st.columns(2)
    left.image(image, caption="Original", width="stretch")
    right.image(annotated, caption="Detected defects", width="stretch")

    c1, c2, c3 = st.columns(3)
    c1.metric("Defects found", len(df))
    c2.metric("Inference time", f"{ms:.0f} ms")
    c3.metric("Result", "FAIL" if len(df) else "PASS")

    if df.empty:
        st.success("No defects detected at the current thresholds.")
    else:
        st.markdown("**Defects per category**")
        counts = df["Defect"].value_counts().reindex(list(model.names.values()), fill_value=0)
        st.bar_chart(counts)
        st.markdown("**Detections (confidence and bounding box in pixels)**")
        st.dataframe(df, width="stretch")

    d1, d2, d3 = st.columns(3)
    d1.download_button("⬇ Annotated image (PNG)", to_png_bytes(annotated),
                       file_name=f"annotated_{os.path.splitext(name)[0]}.png",
                       mime="image/png", key=f"png{i}")
    d2.download_button("⬇ Results (CSV)", df.to_csv(index=False).encode("utf-8"),
                       file_name=f"detections_{os.path.splitext(name)[0]}.csv",
                       mime="text/csv", key=f"csv{i}")
    d3.download_button("⬇ Report (PDF)", make_pdf(name, conf, iou, df, annotated, ms),
                       file_name=f"report_{os.path.splitext(name)[0]}.pdf",
                       mime="application/pdf", key=f"pdf{i}")
