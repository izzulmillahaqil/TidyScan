"""FastAPI backend & static web UI untuk TidyScan (Klasifikasi Kerapian Ruangan)."""

import base64
import importlib.util
import json
import os
import sys
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CURRENT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.feature_extractor import (
    FEATURE_COLUMNS,
    extract_14_features,
    load_and_preprocess_image,
)
from src.train import train_and_save

DATA_CSV = os.path.join(ROOT_DIR, "data", "hasil_ekstraksi_fitur_citra.csv")
MODELS_DIR = os.path.join(ROOT_DIR, "data", "models")
IMAGES_DIR = os.path.join(ROOT_DIR, "data", "images")
STATIC_DIR = os.path.join(CURRENT_DIR, "static")

app = FastAPI(
    title="TidyScan - Klasifikasi Citra Kerapian Ruangan",
    description="Klasifikasi citra Rapi vs Berantakan menggunakan 9 Momen Warna RGB + 5 Tekstur GLCM Haralick",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _ensure_artifacts():
    """Memastikan artifak model dan scaler tersedia sebelum server melayani request."""
    required = [
        os.path.join(MODELS_DIR, "best_image_classifier.pkl"),
        os.path.join(MODELS_DIR, "all_models.pkl"),
        os.path.join(MODELS_DIR, "scaler_image.pkl"),
        os.path.join(MODELS_DIR, "model_metadata.json"),
    ]
    if not all(os.path.exists(p) for p in required):
        train_and_save(DATA_CSV, MODELS_DIR)


_ensure_artifacts()

best_model = joblib.load(os.path.join(MODELS_DIR, "best_image_classifier.pkl"))
all_models = joblib.load(os.path.join(MODELS_DIR, "all_models.pkl"))
scaler = joblib.load(os.path.join(MODELS_DIR, "scaler_image.pkl"))
with open(os.path.join(MODELS_DIR, "model_metadata.json"), "r", encoding="utf-8") as f:
    model_metadata = json.load(f)

df_dataset = pd.read_csv(DATA_CSV) if os.path.exists(DATA_CSV) else pd.DataFrame()

if os.path.exists(IMAGES_DIR):
    app.mount("/images", StaticFiles(directory=IMAGES_DIR), name="images")
if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _predict_single(model, scaled_vec: np.ndarray) -> tuple[int, str, float]:
    """Menjalankan prediksi satu model dan mengembalikan (kode, label, confidence%)."""
    pred_code = int(model.predict(scaled_vec)[0])
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(scaled_vec)[0]
        confidence = float(probs[pred_code] * 100.0)
    elif hasattr(model, "decision_function"):
        score = float(model.decision_function(scaled_vec)[0])
        prob_pos = 1.0 / (1.0 + np.exp(-score))
        confidence = float((prob_pos if pred_code == 1 else (1.0 - prob_pos)) * 100.0)
    else:
        confidence = 100.0
    label = "Berantakan" if pred_code == 1 else "Rapi"
    return pred_code, label, round(confidence, 2)


@app.get("/")
async def serve_index():
    """Menyajikan halaman utama aplikasi web TidyScan."""
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="Halaman frontend tidak ditemukan.")
    return FileResponse(index_path)


@app.get("/api/health")
async def health_check():
    """Endpoint healthcheck untuk Docker/monitoring."""
    return {
        "status": "healthy",
        "service": "TidyScan",
        "best_model": model_metadata.get("model_name"),
        "available_models": list(all_models.keys()),
    }


@app.get("/api/metadata")
async def get_metadata():
    """Mengembalikan metadata model, hasil benchmark 6 algoritma, dan feature importance."""
    return JSONResponse(content=model_metadata)


@app.get("/api/dataset")
async def get_dataset_summary():
    """Mengembalikan statistik deskriptif per kelas dan sampel data 14 fitur."""
    if df_dataset.empty:
        raise HTTPException(status_code=404, detail="Dataset CSV tidak tersedia.")

    grouped = df_dataset.groupby("category")[FEATURE_COLUMNS].mean().round(4)
    comparison = []
    for feat in FEATURE_COLUMNS:
        val_rapi = float(grouped.loc["Rapi", feat])
        val_berantakan = float(grouped.loc["Berantakan", feat])
        comparison.append(
            {
                "feature": feat,
                "rapi_mean": val_rapi,
                "berantakan_mean": val_berantakan,
                "diff": round(val_berantakan - val_rapi, 4),
            }
        )

    samples = df_dataset.head(20).round(4).to_dict(orient="records")
    return {
        "total_rows": int(len(df_dataset)),
        "class_counts": {str(k): int(v) for k, v in df_dataset["category"].value_counts().items()},
        "feature_comparison": comparison,
        "samples": samples,
    }


class PredictPayload(BaseModel):
    """Payload JSON base64 untuk klasifikasi citra."""

    filename: Optional[str] = "uploaded_image.png"
    image_base64: str
    model_name: Optional[str] = None


def _run_inference(raw_bytes: bytes, filename: Optional[str], model_name: Optional[str]) -> dict:
    """Pipeline ekstraksi 14 fitur + inferensi seluruh 6 model."""
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="File citra kosong.")

    try:
        img_pil = load_and_preprocess_image(raw_bytes)
        feats = extract_14_features(img_pil)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Gagal memproses gambar. Pastikan format JPG/PNG/BMP/TIFF/HEIC valid. ({exc})",
        ) from exc

    feature_vector = np.array([feats[col] for col in FEATURE_COLUMNS], dtype=np.float64).reshape(1, -1)
    scaled_vector = scaler.transform(feature_vector)

    selected_name = model_name if model_name in all_models else model_metadata["model_name"]
    selected_model = all_models.get(selected_name, best_model)

    pred_code, pred_label, confidence = _predict_single(selected_model, scaled_vector)

    all_votes = []
    berantakan_votes = 0
    for m_name, m_obj in all_models.items():
        m_code, m_label, m_conf = _predict_single(m_obj, scaled_vector)
        if m_code == 1:
            berantakan_votes += 1
        all_votes.append(
            {
                "model_name": m_name,
                "label": m_label,
                "label_code": m_code,
                "confidence": m_conf,
                "is_best": m_name == model_metadata["model_name"],
            }
        )

    return {
        "filename": filename,
        "model_used": selected_name,
        "label": pred_label,
        "label_code": pred_code,
        "confidence": confidence,
        "consensus": {
            "berantakan_votes": berantakan_votes,
            "rapi_votes": len(all_models) - berantakan_votes,
            "total_models": len(all_models),
        },
        "features": {k: round(v, 4) for k, v in feats.items()},
        "all_models": all_votes,
    }


@app.post("/api/predict")
async def predict_image_json(payload: PredictPayload):
    """Menerima citra base64 JSON dan mengembalikan hasil klasifikasi."""
    try:
        b64_str = payload.image_base64.split(",", 1)[-1]
        raw_bytes = base64.b64decode(b64_str)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Data base64 citra tidak valid.") from exc
    return _run_inference(raw_bytes, payload.filename, payload.model_name)


if importlib.util.find_spec("multipart") is not None:

    @app.post("/api/predict_file")
    async def predict_image_file(
        file: UploadFile = File(...),
        model_name: Optional[str] = Form(None),
    ):
        """Endpoint multipart upload (aktif jika python-multipart terpasang)."""
        raw_bytes = await file.read()
        return _run_inference(raw_bytes, file.filename, model_name)


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("src.app:app", host="0.0.0.0", port=port, reload=False)
