import os
import random
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xml.etree.ElementTree as ET
from pathlib import Path

def find_dataset_root():
    candidates = [
        Path(__file__).resolve().parent.parent / "dataset" / "NEU-DET",
        Path(__file__).resolve().parent / "dataset" / "NEU-DET",
        Path(r"d:\industrial-defect-detection-main\dataset\NEU-DET"),
        Path(r"d:\industrial-defect-detection-main\industrial-defect-detection-main\dataset\NEU-DET"),
    ]
    for c in candidates:
        if c.exists() and (c / "IMAGES").exists():
            return c
    raise FileNotFoundError("NEU-DET dataset directory not found. Please run download script first.")

def parse_voc_xml(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    filename = root.find("filename").text.strip()
    if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
        filename += ".jpg"

    objects = []
    for obj in root.findall("object"):
        label = obj.find("name").text.strip()
        bbox = obj.find("bndbox")
        xmin = int(float(bbox.find("xmin").text))
        ymin = int(float(bbox.find("ymin").text))
        xmax = int(float(bbox.find("xmax").text))
        ymax = int(float(bbox.find("ymax").text))

        objects.append({
            "label": label,
            "bbox": [xmin, ymin, xmax, ymax]
        })

    return filename, objects

def preprocess_image(img):
    """
    Classical CV Preprocessing:
    - CLAHE (Contrast Limited Adaptive Histogram Equalization)
    - Gaussian Blur for noise smoothing
    """
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
    return enhanced, blurred

def segment_defect(img):
    """
    Defect segmentation:
    - Otsu thresholding (inverted binary)
    - Morphological opening & closing
    """
    enhanced, blurred = preprocess_image(img)

    _, thresh = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    kernel = np.ones((3, 3), np.uint8)
    opened = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)

    return enhanced, blurred, thresh, closed

def extract_contour_features(mask):
    """
    Contour geometric feature extraction:
    - Area, perimeter, bounding box, aspect ratio, circularity
    """
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    features = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 10:
            continue

        perimeter = cv2.arcLength(contour, True)
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = round(w / h if h != 0 else 0, 4)

        circularity = 0.0
        if perimeter > 0:
            circularity = round(4 * np.pi * area / (perimeter ** 2), 4)

        features.append({
            "area": area,
            "perimeter": round(perimeter, 2),
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "aspect_ratio": aspect_ratio,
            "circularity": circularity
        })

    return features, contours

def run_opencv_pipeline(output_dir="results", max_samples=None):
    root = find_dataset_root()
    img_dir = root / "IMAGES"
    ann_dir = root / "ANNOTATIONS"

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    xml_files = list(ann_dir.glob("*.xml"))
    print(f"[OpenCV Pipeline] Found {len(xml_files)} annotation files in {ann_dir}")

    # Generate visual figure from a sample
    sample_xml = random.choice(xml_files)
    filename, objects = parse_voc_xml(sample_xml)
    img_path = img_dir / filename
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)

    enhanced, blurred, thresh, mask = segment_defect(img)
    sample_features, contours = extract_contour_features(mask)

    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    cv2.drawContours(vis, contours, -1, (255, 50, 50), 1)

    for obj in objects:
        xmin, ymin, xmax, ymax = obj["bbox"]
        label = obj["label"]
        cv2.rectangle(vis, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
        cv2.putText(vis, label, (xmin, max(ymin - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

    plt.figure(figsize=(12, 8))
    titles = [
        "1. Original Image", "2. CLAHE Enhanced", "3. Gaussian Blur",
        "4. Otsu Threshold", "5. Morphology Cleaned", "6. Contours + Ground Truth"
    ]
    imgs = [img, enhanced, blurred, thresh, mask, vis]

    for i in range(6):
        plt.subplot(2, 3, i + 1)
        if i == 5:
            plt.imshow(imgs[i])
        else:
            plt.imshow(imgs[i], cmap="gray")
        plt.title(titles[i], fontsize=11, fontweight="bold")
        plt.axis("off")

    fig_out = out_path / "opencv_preprocessing_segmentation.png"
    plt.tight_layout()
    plt.savefig(str(fig_out), dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[OpenCV Pipeline] Saved visualization to: {fig_out}")

    # Extract features for dataset
    all_features = []
    process_list = xml_files if max_samples is None else xml_files[:max_samples]
    print(f"[OpenCV Pipeline] Extracting geometric features for {len(process_list)} images...")

    for i, xml_path in enumerate(process_list):
        filename, objects = parse_voc_xml(xml_path)
        img_path = img_dir / filename
        if not img_path.exists():
            continue

        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        enhanced, blurred, thresh, mask = segment_defect(img)
        features, _ = extract_contour_features(mask)
        true_label = objects[0]["label"] if len(objects) > 0 else "unknown"

        for feat in features:
            feat["filename"] = filename
            feat["true_label"] = true_label
            all_features.append(feat)

        if (i + 1) % 300 == 0 or (i + 1) == len(process_list):
            print(f"  Processed {i + 1}/{len(process_list)} images ({len(all_features)} contours extracted)")

    features_df = pd.DataFrame(all_features)
    csv_out = out_path / "opencv_extracted_features.csv"
    features_df.to_csv(csv_out, index=False)
    print(f"[OpenCV Pipeline] Extracted {len(features_df)} defect regions.")
    print(f"[OpenCV Pipeline] Saved features CSV to: {csv_out}")
    return features_df

if __name__ == "__main__":
    run_opencv_pipeline()
