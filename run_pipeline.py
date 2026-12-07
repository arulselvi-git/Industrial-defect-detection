"""
Industrial Defect Detection - End-to-End Pipeline Runner
Combines Classical Computer Vision (OpenCV), Deep Learning Classification (EfficientNet-B0),
and Object Detection / Localization (YOLOv8).
"""

import os
import sys
import argparse
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import importlib
opencv_mod = importlib.import_module("scripts.01_opencv_preprocessing")
cls_mod = importlib.import_module("scripts.02_defect_classification")
yolo_mod = importlib.import_module("scripts.03_defect_localization_yolo")

def run_end_to_end_prediction(image_path, output_dir="results"):
    img_path = Path(image_path)
    if not img_path.exists():
        raise FileNotFoundError(f"Image not found at {image_path}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print(f"INDUSTRIAL SURFACE DEFECT INSPECTION: {img_path.name}")
    print("=" * 65)

    # 1. OpenCV Classical Pipeline
    print("\n[Step 1/3] Running Classical OpenCV Preprocessing & Segmentation...")
    img_gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        raise ValueError(f"Could not read image at {img_path}")

    enhanced, blurred, thresh, mask = opencv_mod.segment_defect(img_gray)
    features, contours = opencv_mod.extract_contour_features(mask)

    print(f"  -> Extracted {len(contours)} potential defect contours")
    if features:
        sample_feat = features[0]
        print(f"  -> Dominant contour - Area: {sample_feat['area']} px, Perimeter: {sample_feat['perimeter']}, Circularity: {sample_feat['circularity']}")

    # 2. Deep Learning Classification
    print("\n[Step 2/3] Running EfficientNet-B0 Defect Classification...")
    model_cls_path = PROJECT_ROOT / "models" / "efficientnet_b0_neu_classification.pt"
    if model_cls_path.exists():
        pred_class, conf, all_probs = cls_mod.predict_single_image(str(img_path), model_path=str(model_cls_path))
        print(f"  -> Predicted Defect Class: {pred_class.upper()} ({conf * 100:.2f}% confidence)")
        for cls_name, prob in all_probs.items():
            bar = "#" * int(prob * 20)
            print(f"     {cls_name:16s}: {prob * 100:5.1f}% | {bar}")
    else:
        pred_class = "Model Not Trained"
        conf = 0.0
        all_probs = {}
        print("  -> EfficientNet model not found at models/efficientnet_b0_neu_classification.pt")

    # 3. YOLOv8 Defect Localization
    print("\n[Step 3/3] Running YOLOv8 Defect Localization...")
    yolo_model_path = PROJECT_ROOT / "models" / "yolov8n_neu_defect_best.pt"
    dets, yolo_vis = yolo_mod.predict_single_image(str(img_path), model_path=str(yolo_model_path))
    print(f"  -> Detected {len(dets)} localized defect regions:")
    for d in dets:
        print(f"     Class: {d['class']} | Conf: {d['confidence']*100:.1f}% | Box: {d['bbox']}")

    # 4. Generate Combined Visual Report
    print("\n[Output] Generating combined inspection report...")
    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.25)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(img_gray, cmap="gray")
    ax1.set_title("1. Original Surface Image", fontweight="bold")
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(enhanced, cmap="gray")
    ax2.set_title("2. CLAHE Contrast Enhanced", fontweight="bold")
    ax2.axis("off")

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.imshow(mask, cmap="gray")
    ax3.set_title(f"3. Otsu Segmentation ({len(contours)} Contours)", fontweight="bold")
    ax3.axis("off")

    ax4 = fig.add_subplot(gs[1, 0])
    vis_contours = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
    cv2.drawContours(vis_contours, contours, -1, (255, 30, 30), 2)
    ax4.imshow(vis_contours)
    ax4.set_title("4. Classical Defect Contours", fontweight="bold")
    ax4.axis("off")

    ax5 = fig.add_subplot(gs[1, 1])
    if all_probs:
        sorted_items = sorted(all_probs.items(), key=lambda x: x[1])
        c_names = [k for k, _ in sorted_items]
        c_probs = [v * 100 for _, v in sorted_items]
        colors = ["#2b6cb0" if k != pred_class else "#e53e3e" for k in c_names]
        ax5.barh(c_names, c_probs, color=colors)
        ax5.set_xlim(0, 100)
        ax5.set_xlabel("Probability (%)")
        ax5.set_title(f"5. Classification: {pred_class.upper()} ({conf*100:.1f}%)", fontweight="bold")
    else:
        ax5.text(0.5, 0.5, "Classifier model not found", ha="center")

    ax6 = fig.add_subplot(gs[1, 2])
    ax6.imshow(cv2.cvtColor(yolo_vis, cv2.COLOR_BGR2RGB))
    ax6.set_title(f"6. YOLOv8 Localization ({len(dets)} Detected)", fontweight="bold")
    ax6.axis("off")

    report_path = out_dir / f"inspection_report_{img_path.stem}.png"
    plt.savefig(str(report_path), dpi=200, bbox_inches="tight")
    plt.close()

    print(f"\nSUCCESS! Inspection report saved to: {report_path}")
    print("=" * 65)
    return report_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Industrial Defect Detection Pipeline")
    parser.add_argument("--mode", type=str, default="predict", choices=["predict", "opencv", "classify", "detect", "all"],
                        help="Pipeline mode to run")
    parser.add_argument("--image", type=str, default=None,
                        help="Path to an image for defect inspection (required for mode=predict)")
    parser.add_argument("--epochs", type=int, default=3,
                        help="Training epochs if running train modes")
    args = parser.parse_args()

    if args.mode == "opencv":
        print("Running OpenCV Preprocessing & Feature Extraction...")
        opencv_mod.run_opencv_pipeline()
    elif args.mode == "classify":
        print("Running EfficientNet-B0 Classification Training/Evaluation...")
        cls_mod.train_and_eval(epochs=args.epochs)
    elif args.mode == "detect":
        print("Running YOLOv8 Localization Training/Evaluation...")
        yolo_mod.train_yolo(epochs=args.epochs)
    elif args.mode == "all":
        print("Running full pipeline (OpenCV -> Classification -> Detection)...")
        opencv_mod.run_opencv_pipeline(max_samples=200)
        cls_mod.train_and_eval(epochs=args.epochs)
        yolo_mod.train_yolo(epochs=1)
        print("All pipeline steps completed successfully!")
    elif args.mode == "predict":
        target_img = args.image
        if not target_img:
            # Pick a default test image from dataset
            test_candidates = [
                Path("dataset/NEU-DET/IMAGES/scratches_1.jpg"),
                Path("dataset/NEU-DET/IMAGES/crazing_1.jpg"),
                Path("dataset/NEU-DET/IMAGES/patches_1.jpg"),
            ]
            for tc in test_candidates:
                if tc.exists():
                    target_img = str(tc)
                    break
        if not target_img:
            print("Please specify an image with --image <path>")
            sys.exit(1)
        run_end_to_end_prediction(target_img)
