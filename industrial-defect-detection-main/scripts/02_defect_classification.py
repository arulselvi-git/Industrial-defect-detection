import os
import random
import shutil
import argparse
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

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

def parse_voc_xml_for_classification(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    filename = root.find("filename").text.strip()
    if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
        filename += ".jpg"

    labels = []
    for obj in root.findall("object"):
        label = obj.find("name").text.strip()
        labels.append(label)
    return filename, labels

def prepare_classification_dataset(cls_root=Path("neu_classification"), split_ratio=(0.70, 0.15, 0.15), seed=42):
    cls_root = Path(cls_root)
    train_dir = cls_root / "train"
    if train_dir.exists() and any(train_dir.iterdir()):
        print(f"[Classification] Dataset already prepared at: {cls_root}", flush=True)
        return cls_root

    dataset_root = find_dataset_root()
    img_dir = dataset_root / "IMAGES"
    ann_dir = dataset_root / "ANNOTATIONS"

    print(f"[Classification] Preparing dataset splits from: {dataset_root}", flush=True)
    cls_root.mkdir(parents=True, exist_ok=True)
    for s in ["train", "val", "test"]:
        (cls_root / s).mkdir(parents=True, exist_ok=True)

    samples = []
    for xml_path in ann_dir.glob("*.xml"):
        filename, labels = parse_voc_xml_for_classification(xml_path)
        if not labels:
            continue
        img_path = img_dir / filename
        if not img_path.exists():
            continue
        samples.append((img_path, labels[0]))

    by_class = defaultdict(list)
    for img_path, label in samples:
        by_class[label].append((img_path, label))

    train_samples, val_samples, test_samples = [], [], []
    random.seed(seed)
    for label, items in by_class.items():
        random.shuffle(items)
        n = len(items)
        train_samples.extend(items[:int(split_ratio[0] * n)])
        val_samples.extend(items[int(split_ratio[0] * n):int((split_ratio[0] + split_ratio[1]) * n)])
        test_samples.extend(items[int((split_ratio[0] + split_ratio[1]) * n):])

    splits = {"train": train_samples, "val": val_samples, "test": test_samples}
    for split_name, split_list in splits.items():
        print(f"  {split_name.capitalize()} split: {len(split_list)} samples", flush=True)
        for img_path, label in split_list:
            class_dir = cls_root / split_name / label
            class_dir.mkdir(parents=True, exist_ok=True)
            dst = class_dir / img_path.name
            if not dst.exists():
                shutil.copy(img_path, dst)

    print(f"[Classification] Dataset prepared successfully at {cls_root}", flush=True)
    return cls_root

def get_transforms():
    train_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    eval_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return train_transform, eval_transform

def build_model(num_classes=6, pretrained=True):
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = efficientnet_b0(weights=weights)
    for param in model.features.parameters():
        param.requires_grad = False
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    total_batches = len(loader)
    for batch_idx, (images, labels) in enumerate(loader):
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == total_batches:
            print(f"  Batch {batch_idx+1:02d}/{total_batches:02d} | Loss: {loss.item():.4f}", flush=True)

    return total_loss / total, correct / total

def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
    return total_loss / total, correct / total, y_true, y_pred

def train_and_eval(epochs=3, batch_size=8, lr=1e-3, model_dir="models", result_dir="results"):
    import gc
    cls_root = prepare_classification_dataset()
    train_transform, eval_transform = get_transforms()

    train_dataset = datasets.ImageFolder(cls_root / "train", transform=train_transform)
    val_dataset = datasets.ImageFolder(cls_root / "val", transform=eval_transform)
    test_dataset = datasets.ImageFolder(cls_root / "test", transform=eval_transform)

    class_names = train_dataset.classes
    num_classes = len(class_names)
    print(f"[Classification] Defect classes ({num_classes}): {class_names}", flush=True)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Classification] Using device: {device}", flush=True)

    model = build_model(num_classes=num_classes, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=lr)

    models_path = Path(model_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    best_model_path = models_path / "efficientnet_b0_neu_classification.pt"

    results_path = Path(result_dir)
    results_path.mkdir(parents=True, exist_ok=True)

    best_val_acc = 0.0
    print(f"[Classification] Starting training for {epochs} epochs...", flush=True)
    for epoch in range(epochs):
        print(f"\n--- Epoch {epoch+1:02d}/{epochs:02d} ---", flush=True)
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        print(f"Summary Epoch {epoch+1:02d}: Train Loss={train_loss:.4f} Acc={train_acc*100:.2f}% | Val Loss={val_loss:.4f} Acc={val_acc*100:.2f}%", flush=True)

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), str(best_model_path))
            print(f"  * Saved new best model (Val Acc: {best_val_acc*100:.2f}%) to {best_model_path}", flush=True)

    print(f"\n[Classification] Best Val Accuracy: {best_val_acc*100:.2f}% | Saved: {best_model_path}", flush=True)

    # Evaluate on Test Set
    if best_model_path.exists():
        model.load_state_dict(torch.load(str(best_model_path), map_location=device))
    test_loss, test_acc, y_true, y_pred = evaluate(model, test_loader, criterion, device)
    print(f"\n[Classification Test Results] Accuracy: {test_acc*100:.2f}%", flush=True)
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0)
    print(report, flush=True)

    # Save Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(7, 7))
    disp.plot(ax=ax, xticks_rotation=45, cmap="Blues")
    plt.title(f"EfficientNet-B0 Confusion Matrix (Accuracy: {test_acc*100:.1f}%)", fontsize=12, fontweight="bold")
    cm_path = results_path / "confusion_matrix.png"
    plt.tight_layout()
    plt.savefig(str(cm_path), dpi=200)
    plt.close()
    print(f"[Classification] Saved confusion matrix to: {cm_path}", flush=True)
    return test_acc

def predict_single_image(image_path, model_path="models/efficientnet_b0_neu_classification.pt"):
    from PIL import Image
    class_names = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(num_classes=len(class_names), pretrained=False)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}. Train the model first.")

    model.load_state_dict(torch.load(str(model_path), map_location=device))
    model = model.to(device)
    model.eval()

    _, eval_transform = get_transforms()
    img = Image.open(image_path).convert("L")
    tensor = eval_transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]

    pred_idx = int(np.argmax(probs))
    pred_class = class_names[pred_idx]
    confidence = float(probs[pred_idx])

    results = {class_names[i]: float(probs[i]) for i in range(len(class_names))}
    return pred_class, confidence, results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EfficientNet-B0 Defect Classification")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size (default: 8 to fit CPU RAM)")
    parser.add_argument("--predict", type=str, default=None, help="Path to image for prediction")
    args = parser.parse_args()

    try:
        if args.predict:
            pred_class, conf, all_probs = predict_single_image(args.predict)
            print(f"Predicted Class: {pred_class} ({conf*100:.2f}%)", flush=True)
            for k, v in all_probs.items():
                print(f"  {k:16s}: {v*100:.2f}%", flush=True)
        else:
            train_and_eval(epochs=args.epochs, batch_size=args.batch_size)
    except Exception:
        traceback.print_exc()
