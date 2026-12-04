"""Pipeline pelatihan & evaluasi model YOLOv8n-cls untuk klasifikasi kerapian ruangan."""

import io
import json
import os
import shutil
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from ultralytics import YOLO

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass

SEED = 42
VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".heic"}

CURRENT_DIR = Path(__file__).resolve().parent
ROOT_DIR = CURRENT_DIR.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = DATA_DIR / "models"
DATASET_DIR = DATA_DIR / "yolo_dataset"
RUNS_DIR = DATA_DIR / "yolo_runs"


def _find_zip(filename: str) -> Path:
    """Mencari berkas ZIP mentah di data/raw/ atau di folder induk (d:/PSD/)."""
    candidates = [
        DATA_DIR / "raw" / filename,
        DATA_DIR / filename,
        ROOT_DIR / filename,
        ROOT_DIR.parent / filename,
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Berkas {filename} tidak ditemukan. Letakkan di data/raw/{filename} atau {ROOT_DIR.parent / filename}"
    )


def prepare_yolo_dataset() -> Path:
    """Mengekstrak arsip ZIP ke struktur dataset klasifikasi YOLOv8 (train/val)."""
    zip_berantakan = _find_zip("berantakan.zip")
    zip_rapi = _find_zip("rapi.zip")

    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)

    for split in ("train", "val"):
        for cls_name in ("rapi", "berantakan"):
            (DATASET_DIR / split / cls_name).mkdir(parents=True, exist_ok=True)

    all_items: list[tuple[Path, str, str]] = []
    for zip_path, cls_name in ((zip_rapi, "rapi"), (zip_berantakan, "berantakan")):
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = [
                f
                for f in zf.namelist()
                if not f.endswith("/")
                and not f.startswith("__MACOSX")
                and os.path.splitext(f)[1].lower() in VALID_EXT
            ]
            for fn in sorted(names):
                all_items.append((zip_path, fn, cls_name))

    labels = [item[2] for item in all_items]
    train_items, val_items = train_test_split(
        all_items, test_size=0.20, random_state=SEED, stratify=labels
    )

    def _export_split(items: list[tuple[Path, str, str]], split_name: str) -> int:
        saved = 0
        opened_zips: dict[Path, zipfile.ZipFile] = {}
        try:
            for idx, (zpath, internal_name, cls_name) in enumerate(items, start=1):
                if zpath not in opened_zips:
                    opened_zips[zpath] = zipfile.ZipFile(zpath, "r")
                raw = opened_zips[zpath].read(internal_name)
                try:
                    img = Image.open(io.BytesIO(raw))
                    img = ImageOps.exif_transpose(img).convert("RGB")
                    out_file = DATASET_DIR / split_name / cls_name / f"{cls_name}_{idx:03d}.jpg"
                    img.save(out_file, format="JPEG", quality=92)
                    saved += 1
                except Exception as exc:
                    print(f"[WARN] Lewati {internal_name}: {exc}")
        finally:
            for zf in opened_zips.values():
                zf.close()
        return saved

    n_train = _export_split(train_items, "train")
    n_val = _export_split(val_items, "val")
    print(f"Dataset YOLO siap: {n_train} citra train, {n_val} citra val di {DATASET_DIR}")
    return DATASET_DIR


def evaluate_yolo(model_path: Path, val_dir: Path) -> dict:
    """Mengevaluasi model YOLOv8n-cls terbaik pada data validasi (20% split)."""
    model = YOLO(str(model_path))
    class_names = model.names  # dict {idx: 'berantakan' / 'rapi'}
    # Cari indeks kelas 'berantakan' sebagai kelas positif (1)
    berantakan_idx = next(k for k, v in class_names.items() if v.lower() == "berantakan")
    rapi_idx = next(k for k, v in class_names.items() if v.lower() == "rapi")

    y_true, y_pred, y_prob_pos = [], [], []
    for cls_folder, true_label in (("rapi", 0), ("berantakan", 1)):
        folder = val_dir / cls_folder
        for img_path in sorted(folder.glob("*.jpg")):
            res = model.predict(str(img_path), imgsz=224, verbose=False)[0]
            probs = res.probs.data.cpu().numpy()
            prob_berantakan = float(probs[berantakan_idx])
            prob_rapi = float(probs[rapi_idx])
            pred_label = 1 if prob_berantakan >= prob_rapi else 0

            y_true.append(true_label)
            y_pred.append(pred_label)
            y_prob_pos.append(prob_berantakan)

    acc = float(accuracy_score(y_true, y_pred) * 100.0)
    prec = float(precision_score(y_true, y_pred, pos_label=1) * 100.0)
    rec = float(recall_score(y_true, y_pred, pos_label=1) * 100.0)
    f1 = float(f1_score(y_true, y_pred, pos_label=1) * 100.0)
    roc_auc = float(roc_auc_score(y_true, y_prob_pos))
    cm = confusion_matrix(y_true, y_pred).tolist()

    return {
        "val_samples": len(y_true),
        "test_accuracy": round(acc, 2),
        "precision": round(prec, 2),
        "recall": round(rec, 2),
        "f1_score": round(f1, 2),
        "roc_auc": round(roc_auc, 4),
        "confusion_matrix": cm,
    }


def train_and_save() -> dict:
    """Menyiapkan dataset, melatih YOLOv8n-cls, mengevaluasi, dan menyimpan bobot terbaik."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dataset_dir = prepare_yolo_dataset()

    os.environ.setdefault("YOLO_CONFIG_DIR", str(DATA_DIR / "yolo_config"))

    pretrained_weights = ROOT_DIR / "yolov8n-cls.pt"
    model = YOLO(str(pretrained_weights) if pretrained_weights.exists() else "yolov8n-cls.pt")

    print("\n=== Memulai Pelatihan YOLOv8n-cls (20 Epochs, 224x224) ===")
    model.train(
        data=str(dataset_dir),
        epochs=20,
        imgsz=224,
        batch=16,
        seed=SEED,
        device="cpu",
        project=str(RUNS_DIR),
        name="tidyscan_cls",
        exist_ok=True,
        workers=0,
        verbose=True,
    )

    best_weights_src = RUNS_DIR / "tidyscan_cls" / "weights" / "best.pt"
    if not best_weights_src.exists():
        best_weights_src = RUNS_DIR / "tidyscan_cls" / "weights" / "last.pt"

    target_weights = MODELS_DIR / "best_yolov8_cls.pt"
    shutil.copy2(best_weights_src, target_weights)

    metrics = evaluate_yolo(target_weights, dataset_dir / "val")
    metadata = {
        "model_name": "YOLOv8n-cls",
        "architecture": "YOLOv8 Nano Classification (Transfer Learning)",
        "input_size": "224x224",
        "epochs": 20,
        "test_accuracy": metrics["test_accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1_score": metrics["f1_score"],
        "roc_auc": metrics["roc_auc"],
        "confusion_matrix": metrics["confusion_matrix"],
        "classes": ["Rapi", "Berantakan"],
        "weights_file": target_weights.name,
    }

    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    print("\n" + "=" * 60)
    print(f"Model Terbaik    : YOLOv8n-cls -> {target_weights}")
    print(f"Test Accuracy    : {metrics['test_accuracy']:.2f}% ({metrics['val_samples']} citra uji)")
    print(f"Precision        : {metrics['precision']:.2f}%")
    print(f"Recall           : {metrics['recall']:.2f}%")
    print(f"F1-Score         : {metrics['f1_score']:.2f}%")
    print(f"ROC-AUC          : {metrics['roc_auc']:.4f}")
    print(f"Confusion Matrix : {metrics['confusion_matrix']}")
    print("=" * 60)
    return metadata


if __name__ == "__main__":
    train_and_save()
