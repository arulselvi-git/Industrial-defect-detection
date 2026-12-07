import os
import shutil
import random
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
CLASS_TO_ID = {cls: i for i, cls in enumerate(CLASSES)}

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
    raise FileNotFoundError("NEU-DET dataset directory not found.")

def parse_voc_xml(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    filename = root.find("filename").text.strip()
    if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
        filename += ".jpg"

    size_elem = root.find("size")
    width = int(size_elem.find("width").text) if size_elem is not None else 200
    height = int(size_elem.find("height").text) if size_elem is not None else 200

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
    return filename, width, height, objects

def voc_to_yolo_bbox(bbox, img_w, img_h):
    xmin, ymin, xmax, ymax = bbox
    x_center = ((xmin + xmax) / 2.0) / img_w
    y_center = ((ymin + ymax) / 2.0) / img_h
    box_w = (xmax - xmin) / float(img_w)
    box_h = (ymax - ymin) / float(img_h)
    return max(0.0, min(1.0, x_center)), max(0.0, min(1.0, y_center)), max(0.0, min(1.0, box_w)), max(0.0, min(1.0, box_h))

def prepare_yolo_dataset(yolo_root=Path("neu_yolo"), seed=42):
    yolo_root = Path(yolo_root).resolve()
    yaml_path = yolo_root / "neu_det.yaml"
    train_img_dir = yolo_root / "images" / "train"

    if yaml_path.exists() and train_img_dir.exists() and any(train_img_dir.iterdir()):
        print(f"[YOLO] YOLO dataset already exists at: {yolo_root}")
        return yaml_path

    dataset_root = find_dataset_root()
    img_dir = dataset_root / "IMAGES"
    ann_dir = dataset_root / "ANNOTATIONS"

    print(f"[YOLO] Preparing YOLO dataset at: {yolo_root}")
    for split in ["train", "val", "test"]:
        (yolo_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (yolo_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    xml_files = list(ann_dir.glob("*.xml"))
    random.seed(seed)
    random.shuffle(xml_files)

    n = len(xml_files)
    train_files = xml_files[:int(0.70 * n)]
    val_files = xml_files[int(0.70 * n):int(0.85 * n)]
    test_files = xml_files[int(0.85 * n):]

    splits = {"train": train_files, "val": val_files, "test": test_files}

    for split_name, files in splits.items():
        print(f"  {split_name.capitalize()} split: {len(files)} files")
        for xml_path in files:
            filename, width, height, objects = parse_voc_xml(xml_path)
            src_img = img_dir / filename
            if not src_img.exists():
                continue

            dst_img = yolo_root / "images" / split_name / filename
            if not dst_img.exists():
                shutil.copy(src_img, dst_img)

            dst_label = yolo_root / "labels" / split_name / (Path(filename).stem + ".txt")
            with open(dst_label, "w", encoding="utf-8") as f:
                for obj in objects:
                    lbl = obj["label"]
                    if lbl not in CLASS_TO_ID:
                        continue
                    class_id = CLASS_TO_ID[lbl]
                    xc, yc, bw, bh = voc_to_yolo_bbox(obj["bbox"], width, height)
                    f.write(f"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

    yaml_content = f"path: {yolo_root.as_posix()}\n"
    yaml_content += "train: images/train\n"
    yaml_content += "val: images/val\n"
    yaml_content += "test: images/test\n\n"
    yaml_content += "names:\n"
    for i, cls in enumerate(CLASSES):
        yaml_content += f"  {i}: {cls}\n"

    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)

    print(f"[YOLO] Dataset and config written to {yaml_path}")
    return yaml_path

def train_yolo(epochs=20, imgsz=200, batch=16, model_dir="models", result_dir="results"):
    yaml_path = prepare_yolo_dataset()
    print("[YOLO] Loading base YOLOv8n model...")
    model = YOLO("yolov8n.pt")

    models_path = Path(model_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    best_target = models_path / "yolov8n_neu_defect_best.pt"

    runs_dir = Path("runs")
    print(f"[YOLO] Starting training: epochs={epochs}, imgsz={imgsz}, batch={batch}...")
    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=10,
        project=str(runs_dir),
        name="neu_yolov8n",
        exist_ok=True
    )

    candidate_bests = [
        runs_dir / "detect" / "runs" / "neu_yolov8n" / "weights" / "best.pt",
        runs_dir / "neu_yolov8n" / "weights" / "best.pt",
        Path("runs/detect/neu_yolov8n/weights/best.pt"),
    ]
    trained_best = None
    for cand in candidate_bests:
        if cand.exists():
            trained_best = cand
            break

    if trained_best:
        shutil.copy(trained_best, best_target)
        print(f"[YOLO] Best weights successfully saved to: {best_target}")
    else:
        print(f"[YOLO] Note: trained best not found in standard paths, using latest available.")

    # Validate
    val_model = YOLO(str(best_target if best_target.exists() else "yolov8n.pt"))
    metrics = val_model.val(data=str(yaml_path), split="test", imgsz=imgsz)
    print("\n[YOLO Test Metrics]")
    print(f"  mAP@50:     {metrics.box.map50 * 100:.2f}%")
    print(f"  mAP@50:95:  {metrics.box.map * 100:.2f}%")
    print(f"  Precision:  {metrics.box.mp * 100:.2f}%")
    print(f"  Recall:     {metrics.box.mr * 100:.2f}%")

    # Generate sample prediction images
    test_images = list((Path("neu_yolo") / "images" / "test").glob("*.jpg"))[:3]
    results_path = Path(result_dir)
    results_path.mkdir(parents=True, exist_ok=True)
    for idx, t_img in enumerate(test_images, start=1):
        preds = val_model.predict(source=str(t_img), imgsz=imgsz, conf=0.25)
        plotted = preds[0].plot()
        out_jpg = results_path / f"yolo_pred_{idx}.jpg"
        cv2.imwrite(str(out_jpg), plotted)
        print(f"  Saved sample detection: {out_jpg}")

    return metrics

def predict_single_image(image_path, model_path="models/yolov8n_neu_defect_best.pt", conf=0.25):
    if not Path(model_path).exists():
        # Fallback to yolov8n.pt if custom trained not yet saved
        if Path("runs/neu_yolov8n/weights/best.pt").exists():
            model_path = "runs/neu_yolov8n/weights/best.pt"
        else:
            model_path = "yolov8n.pt"

    model = YOLO(str(model_path))
    results = model.predict(source=str(image_path), conf=conf)
    res = results[0]

    detections = []
    for box in res.boxes:
        cls_id = int(box.cls.item())
        cls_name = model.names.get(cls_id, str(cls_id))
        conf_score = float(box.conf.item())
        coords = [int(v) for v in box.xyxy.tolist()[0]]
        detections.append({
            "class": cls_name,
            "confidence": conf_score,
            "bbox": coords
        })

    annotated_img = res.plot()
    return detections, annotated_img

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLOv8 Industrial Defect Localization")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--prepare-only", action="store_true", help="Only prepare YOLO dataset")
    parser.add_argument("--predict", type=str, default=None, help="Path to image for defect detection")
    args = parser.parse_args()

    if args.predict:
        dets, img = predict_single_image(args.predict)
        print(f"Detected {len(dets)} defects:")
        for d in dets:
            print(f"  {d['class']} (conf: {d['confidence']*100:.1f}%) at {d['bbox']}")
    elif args.prepare_only:
        prepare_yolo_dataset()
    else:
        train_yolo(epochs=args.epochs, batch=args.batch)
