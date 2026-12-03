"""Pipeline pelatihan dan benchmarking 6 model klasifikasi citra kerapian ruangan."""

import json
import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Pastikan import bekerja baik dari root maupun dari src/
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CURRENT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.feature_extractor import FEATURE_COLUMNS

SEED = 42
DATA_CSV = os.path.join(ROOT_DIR, "data", "hasil_ekstraksi_fitur_citra.csv")
MODELS_DIR = os.path.join(ROOT_DIR, "data", "models")


def build_models() -> dict:
    """Inisialisasi 6 model klasifikasi sesuai protokol eksperimen notebook."""
    return {
        "SVM (RBF Kernel)": SVC(kernel="rbf", C=5.0, probability=True, random_state=SEED),
        "Random Forest (100 Trees)": RandomForestClassifier(
            n_estimators=100, criterion="entropy", random_state=SEED
        ),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "K-Nearest Neighbors (KNN)": KNeighborsClassifier(n_neighbors=5),
        "Gaussian Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(criterion="entropy", random_state=SEED),
    }


def train_and_save(csv_path: str = DATA_CSV, models_dir: str = MODELS_DIR) -> dict:
    """Melatih seluruh model, memilih model terbaik, dan menyimpan artifak."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset CSV tidak ditemukan di: {csv_path}")

    os.makedirs(models_dir, exist_ok=True)
    df = pd.read_csv(csv_path)

    X = df[FEATURE_COLUMNS].values
    y = df["label"].values  # 1 = Berantakan, 0 = Rapi

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = build_models()

    trained_models = {}
    benchmark_list = []

    print("=" * 80)
    print(f"{'MODEL':<28} | {'TRAIN':<8} | {'TEST':<8} | {'5-FOLD CV':<16} | {'AUC':<6}")
    print("=" * 80)

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred_train = model.predict(X_train_scaled)
        y_pred_test = model.predict(X_test_scaled)

        acc_train = float(accuracy_score(y_train, y_pred_train) * 100)
        acc_test = float(accuracy_score(y_test, y_pred_test) * 100)

        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv_strategy, scoring="accuracy")
        cv_mean = float(np.mean(cv_scores) * 100)
        cv_std = float(np.std(cv_scores) * 100)

        prec = float(precision_score(y_test, y_pred_test, pos_label=1) * 100)
        rec = float(recall_score(y_test, y_pred_test, pos_label=1) * 100)
        f1 = float(f1_score(y_test, y_pred_test, pos_label=1) * 100)

        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test_scaled)[:, 1]
        else:
            y_prob = model.decision_function(X_test_scaled)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = float(auc(fpr, tpr))
        cm = confusion_matrix(y_test, y_pred_test).tolist()

        trained_models[name] = model
        benchmark_list.append(
            {
                "model_name": name,
                "train_accuracy": round(acc_train, 2),
                "test_accuracy": round(acc_test, 2),
                "cv_5fold_mean": round(cv_mean, 2),
                "cv_5fold_std": round(cv_std, 2),
                "precision": round(prec, 2),
                "recall": round(rec, 2),
                "f1_score": round(f1, 2),
                "roc_auc": round(roc_auc, 4),
                "confusion_matrix": cm,
            }
        )
        print(f"{name:<28} | {acc_train:6.2f}% | {acc_test:6.2f}% | {cv_mean:5.2f}% (±{cv_std:4.2f}%) | {roc_auc:.3f}")

    print("=" * 80)

    benchmark_sorted = sorted(
        benchmark_list,
        key=lambda r: (r["test_accuracy"], r["roc_auc"]),
        reverse=True,
    )
    best_entry = benchmark_sorted[0]
    best_name = best_entry["model_name"]
    best_model = trained_models[best_name]

    # Feature importance dari Random Forest
    rf_model = trained_models["Random Forest (100 Trees)"]
    feat_importance = [
        {"feature": col, "importance": round(float(imp), 4)}
        for col, imp in zip(FEATURE_COLUMNS, rf_model.feature_importances_)
    ]
    feat_importance.sort(key=lambda x: x["importance"], reverse=True)

    # Simpan artifak serialisasi
    joblib.dump(best_model, os.path.join(models_dir, "best_image_classifier.pkl"))
    joblib.dump(trained_models, os.path.join(models_dir, "all_models.pkl"))
    joblib.dump(scaler, os.path.join(models_dir, "scaler_image.pkl"))

    metadata = {
        "model_name": best_name,
        "test_accuracy": best_entry["test_accuracy"],
        "cv_5fold_mean": best_entry["cv_5fold_mean"],
        "precision": best_entry["precision"],
        "recall": best_entry["recall"],
        "f1_score": best_entry["f1_score"],
        "roc_auc": best_entry["roc_auc"],
        "feature_names": FEATURE_COLUMNS,
        "classes": ["Rapi (0)", "Berantakan (1)"],
        "dataset_summary": {
            "total_samples": int(len(df)),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "class_counts": {str(k): int(v) for k, v in df["category"].value_counts().items()},
        },
        "benchmark": benchmark_sorted,
        "feature_importance": feat_importance,
    }

    with open(os.path.join(models_dir, "model_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    print(f"\nModel terbaik: {best_name} (Test Acc: {best_entry['test_accuracy']:.2f}%, AUC: {best_entry['roc_auc']:.3f})")
    print(f"Artifak tersimpan di: {models_dir}")
    return metadata


if __name__ == "__main__":
    train_and_save()
