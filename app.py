import os
import sys
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image

# Setup paths
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import importlib
opencv_mod = importlib.import_module("scripts.01_opencv_preprocessing")
cls_mod = importlib.import_module("scripts.02_defect_classification")
yolo_mod = importlib.import_module("scripts.03_defect_localization_yolo")

# Page config
st.set_page_config(
    page_title="Industrial Defect Detection AI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stSidebar"],
    [data-testid="stHeader"] {
        background-color: #000000;
        color: #FFFFFF;
    }
    [data-testid="stMarkdownContainer"],
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] label {
        color: #FFFFFF;
    }
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #1E3A8A, #3B82F6, #06B6D4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        color: #64748B;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #1E293B, #0F172A);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 18px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #38BDF8;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .badge-defect {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.85rem;
        background-color: #EF4444;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# Helper to find sample images
def get_sample_images():
    img_dir = PROJECT_ROOT / "dataset" / "NEU-DET" / "IMAGES"
    if not img_dir.exists():
        img_dir = PROJECT_ROOT / "industrial-defect-detection-main" / "dataset" / "NEU-DET" / "IMAGES"
    
    classes = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
    samples = {}
    if img_dir.exists():
        for c in classes:
            found = list(img_dir.glob(f"{c}_*.jpg"))
            if found:
                samples[c] = found[0]
    return samples

sample_dict = get_sample_images()

# Sidebar
st.sidebar.title("Inspection Controls")

input_mode = st.sidebar.radio("Select Image Source:", ["Sample Dataset Image", "Upload Custom Image"])

selected_img_path = None
uploaded_file = None

if input_mode == "Sample Dataset Image":
    if sample_dict:
        class_choice = st.sidebar.selectbox("Choose Defect Class:", list(sample_dict.keys()), format_func=lambda x: x.replace("_", " ").title())
        selected_img_path = str(sample_dict[class_choice])
    else:
        st.sidebar.warning("Dataset not found in default path.")
else:
    uploaded_file = st.sidebar.file_uploader("Upload Steel Surface Image", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        temp_dir = PROJECT_ROOT / "temp_uploads"
        temp_dir.mkdir(exist_ok=True)
        temp_path = temp_dir / uploaded_file.name
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        selected_img_path = str(temp_path)

conf_thresh = st.sidebar.slider("YOLO Detection Confidence:", min_value=0.10, max_value=0.90, value=0.25, step=0.05)

st.sidebar.markdown("---")
st.sidebar.markdown("""
**System Architecture:**
- **Preprocessing:** CLAHE + Gaussian Blur
- **Segmentation:** Otsu Binary + Morphology
- **Classifier:** EfficientNet-B0 (98.15% Test Acc)
- **Localizer:** Ultralytics YOLOv8n
""")

# Main Content
st.markdown("<div class='main-title'>🏭 Industrial Steel Surface Defect Detection</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>Real-time automated surface quality inspection combining classical computer vision and deep learning models.</div>", unsafe_allow_html=True)

if selected_img_path and os.path.exists(selected_img_path):
    # Load and process
    img_gray = cv2.imread(selected_img_path, cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        st.error("Failed to read image file.")
        st.stop()
        
    enhanced, blurred, thresh, mask = opencv_mod.segment_defect(img_gray)
    features, contours = opencv_mod.extract_contour_features(mask)
    
    # Classification
    model_cls_path = PROJECT_ROOT / "models" / "efficientnet_b0_neu_classification.pt"
    if model_cls_path.exists():
        pred_class, conf, all_probs = cls_mod.predict_single_image(selected_img_path, model_path=str(model_cls_path))
    else:
        pred_class, conf, all_probs = "Unclassified", 0.0, {}

    # YOLO Detection
    yolo_model_path = PROJECT_ROOT / "models" / "yolov8n_neu_defect_best.pt"
    dets, yolo_vis = yolo_mod.predict_single_image(selected_img_path, model_path=str(yolo_model_path), conf=conf_thresh)

    # Top metrics cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Predicted Defect</div>
            <div class="metric-value">{pred_class.replace('_', ' ').title()}</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Classifier Confidence</div>
            <div class="metric-value">{conf*100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Defect Regions Found</div>
            <div class="metric-value">{len(dets)}</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Classical Contours</div>
            <div class="metric-value">{len(contours)}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Tabs
    tab1, tab2, tab3 = st.tabs(["🚀 Complete Inspection Report", "🔬 Classical OpenCV Analysis", "📊 Model Metrics & Confusion Matrix"])

    with tab1:
        col_img1, col_img2 = st.columns(2)
        with col_img1:
            st.subheader("Raw Surface Image")
            st.image(img_gray, caption=f"File: {Path(selected_img_path).name}", use_column_width=True, clamp=True)

        with col_img2:
            st.subheader("YOLOv8 Defect Localization")
            st.image(cv2.cvtColor(yolo_vis, cv2.COLOR_BGR2RGB), caption=f"Detected {len(dets)} defects with threshold {conf_thresh:.2f}", use_column_width=True)

        st.markdown("### Defect Classification Probabilities")
        if all_probs:
            df_probs = pd.DataFrame({
                "Defect Class": [k.replace('_', ' ').title() for k in all_probs.keys()],
                "Probability (%)": [v * 100 for v in all_probs.values()]
            }).sort_values("Probability (%)", ascending=True)
            
            st.bar_chart(df_probs.set_index("Defect Class"), color="#38BDF8")

        if dets:
            st.markdown("### Localized Defect Regions")
            det_df = pd.DataFrame([
                {
                    "Index": i + 1,
                    "Class": d["class"].replace('_', ' ').title(),
                    "Confidence": f"{d['confidence']*100:.1f}%",
                    "X1": d["bbox"][0],
                    "Y1": d["bbox"][1],
                    "X2": d["bbox"][2],
                    "Y2": d["bbox"][3],
                    "Width (px)": d["bbox"][2] - d["bbox"][0],
                    "Height (px)": d["bbox"][3] - d["bbox"][1]
                }
                for i, d in enumerate(dets)
            ])
            st.dataframe(det_df, use_container_width=True)

    with tab2:
        st.subheader("Classical Computer Vision Processing Stages")
        st.write("Visual breakdown of the OpenCV image processing pipeline used to isolate and characterize defect contours.")
        
        cv_col1, cv_col2, cv_col3 = st.columns(3)
        with cv_col1:
            st.image(img_gray, caption="1. Grayscale Raw Image", use_column_width=True)
            st.image(thresh, caption="4. Otsu Binary Threshold", use_column_width=True)
        with cv_col2:
            st.image(enhanced, caption="2. CLAHE Contrast Equalization", use_column_width=True)
            st.image(mask, caption="5. Morphological Cleaning", use_column_width=True)
        with cv_col3:
            st.image(blurred, caption="3. Gaussian Blur Denoising", use_column_width=True)
            
            # Draw contours
            contour_vis = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
            cv2.drawContours(contour_vis, contours, -1, (255, 30, 30), 2)
            st.image(contour_vis, caption=f"6. Extracted Contours ({len(contours)})", use_column_width=True)

        st.markdown("### Extracted Geometric Features Table")
        if features:
            feat_df = pd.DataFrame(features)
            st.dataframe(feat_df, use_container_width=True)
        else:
            st.info("No significant contours detected with current filter threshold.")

    with tab3:
        st.subheader("Model Validation & Performance Metrics")
        m_col1, m_col2 = st.columns([1, 1])
        
        with m_col1:
            st.markdown("""
            **EfficientNet-B0 Classifier Performance:**
            - **Overall Test Accuracy:** `98.15%`
            - **Macro F1-Score:** `98.14%`
            - **Macro Precision:** `98.16%`
            - **Macro Recall:** `98.15%`
            - **Classes (6):** Crazing, Inclusion, Patches, Pitted Surface, Rolled-in Scale, Scratches
            """)
            
            cm_img_path = PROJECT_ROOT / "results" / "confusion_matrix.png"
            if cm_img_path.exists():
                st.image(str(cm_img_path), caption="EfficientNet-B0 Confusion Matrix on Test Set", use_column_width=True)
                
        with m_col2:
            st.markdown("""
            **YOLOv8 Defect Localizer Performance:**
            - **Backbone Architecture:** YOLOv8 Nano (`yolov8n.pt`)
            - **Input Resolution:** `224 × 224`
            - **Tasks:** Bounding box defect coordinates & multi-defect localization
            - **Inference Speed:** `~35ms` on CPU (Intel Core i5)
            """)
            
            # Sample detection images
            pred1 = PROJECT_ROOT / "results" / "yolo_pred_1.jpg"
            if pred1.exists():
                st.image(str(pred1), caption="Sample YOLO Defect Localization Result", use_column_width=True)

else:
    st.info("Please select an image from the sidebar to inspect defects.")
