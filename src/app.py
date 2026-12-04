"""FastAPI backend & static web UI untuk TidyScan (Klasifikasi Kerapian Ruangan)."""

import base64
import importlib.util
import io
import json
import os
import socket
import sys
import time
from typing import Optional

import joblib
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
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
STATIC_DIR = os.path.join(CURRENT_DIR, "static")
SAMPLES_DIR = os.path.join(STATIC_DIR, "samples")

QUICK_SAMPLES = [
    {"id": "rapi_1", "label": "Rapi #1", "expected": "Rapi", "filename": "rapi_1.jpg", "url": "/static/samples/rapi_1.jpg"},
    {"id": "rapi_2", "label": "Rapi #2", "expected": "Rapi", "filename": "rapi_2.jpg", "url": "/static/samples/rapi_2.jpg"},
    {"id": "berantakan_1", "label": "Berantakan #1", "expected": "Berantakan", "filename": "berantakan_1.jpg", "url": "/static/samples/berantakan_1.jpg"},
    {"id": "berantakan_2", "label": "Berantakan #2", "expected": "Berantakan", "filename": "berantakan_2.jpg", "url": "/static/samples/berantakan_2.jpg"},
]

app = FastAPI(
    title="TidyScan - Klasifikasi Citra Kerapian Ruangan",
    description="Klasifikasi citra Rapi vs Berantakan menggunakan model terbaik SVM (RBF Kernel)",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _ensure_artifacts():
    """Memastikan artifak model terbaik dan scaler tersedia sebelum server berjalan."""
    required = [
        os.path.join(MODELS_DIR, "best_image_classifier.pkl"),
        os.path.join(MODELS_DIR, "scaler_image.pkl"),
        os.path.join(MODELS_DIR, "model_metadata.json"),
    ]
    if not all(os.path.exists(p) for p in required):
        train_and_save(DATA_CSV, MODELS_DIR)


_ensure_artifacts()

best_model = joblib.load(os.path.join(MODELS_DIR, "best_image_classifier.pkl"))
scaler = joblib.load(os.path.join(MODELS_DIR, "scaler_image.pkl"))
with open(os.path.join(MODELS_DIR, "model_metadata.json"), "r", encoding="utf-8") as f:
    model_metadata = json.load(f)

if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _detect_lan_ip() -> str:
    """Mendeteksi IP LAN lokal laptop agar mudah diakses dari kamera HP pada Wi-Fi yang sama."""
    env_ip = os.environ.get("HOST_IP", "").strip()
    if env_ip:
        return env_ip
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.settimeout(0.5)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except Exception:
        pass
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip:
            return ip
    except Exception:
        pass
    return "127.0.0.1"


class RoomManager:
    """Mengelola koneksi WebSocket & state terbaru antara perangkat Laptop dan Kamera HP."""

    def __init__(self):
        self.rooms: dict[str, dict[str, set[WebSocket]]] = {}
        self.latest_results: dict[str, dict] = {}

    def _get_room(self, room_id: str) -> dict[str, set[WebSocket]]:
        if room_id not in self.rooms:
            self.rooms[room_id] = {"laptop": set(), "mobile": set()}
        return self.rooms[room_id]

    async def connect(self, room_id: str, role: str, ws: WebSocket):
        await ws.accept()
        role_key = "mobile" if role == "mobile" else "laptop"
        self._get_room(room_id)[role_key].add(ws)
        await self.broadcast_presence(room_id)

    async def disconnect(self, room_id: str, role: str, ws: WebSocket):
        role_key = "mobile" if role == "mobile" else "laptop"
        room = self._get_room(room_id)
        room[role_key].discard(ws)
        await self.broadcast_presence(room_id)

    def get_counts(self, room_id: str) -> dict[str, int]:
        room = self._get_room(room_id)
        return {"laptops": len(room["laptop"]), "mobiles": len(room["mobile"])}

    async def broadcast_presence(self, room_id: str):
        counts = self.get_counts(room_id)
        payload = {"type": "presence", **counts}
        await self._broadcast(room_id, payload)

    async def broadcast_result(self, room_id: str, result_payload: dict):
        self.latest_results[room_id] = result_payload
        await self._broadcast(room_id, {"type": "prediction", "data": result_payload})

    async def _broadcast(self, room_id: str, message: dict):
        room = self._get_room(room_id)
        dead: list[tuple[str, WebSocket]] = []
        for role_key in ("laptop", "mobile"):
            for ws in list(room[role_key]):
                try:
                    await ws.send_json(message)
                except Exception:
                    dead.append((role_key, ws))
        for role_key, ws in dead:
            room[role_key].discard(ws)


room_manager = RoomManager()


def _predict_best(scaled_vec: np.ndarray) -> tuple[int, str, float]:
    """Menjalankan prediksi hanya dengan model terbaik."""
    pred_code = int(best_model.predict(scaled_vec)[0])
    if hasattr(best_model, "predict_proba"):
        probs = best_model.predict_proba(scaled_vec)[0]
        confidence = float(probs[pred_code] * 100.0)
    elif hasattr(best_model, "decision_function"):
        score = float(best_model.decision_function(scaled_vec)[0])
        prob_pos = 1.0 / (1.0 + np.exp(-score))
        confidence = float((prob_pos if pred_code == 1 else (1.0 - prob_pos)) * 100.0)
    else:
        confidence = 100.0
    label = "Berantakan" if pred_code == 1 else "Rapi"
    return pred_code, label, round(confidence, 2)


def _encode_preview_jpeg(img_pil) -> str:
    """Membuat preview JPEG ringan agar bisa dikirim cepat ke tampilan laptop."""
    buf = io.BytesIO()
    img_pil.save(buf, format="JPEG", quality=82)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _run_inference(
    raw_bytes: bytes,
    filename: Optional[str],
    source: str = "laptop",
    include_preview: bool = False,
) -> dict:
    """Pipeline ekstraksi 14 fitur + prediksi menggunakan model terbaik (SVM RBF Kernel)."""
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="File citra kosong.")

    t0 = time.perf_counter()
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

    pred_code, pred_label, confidence = _predict_best(scaled_vector)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    result = {
        "filename": filename or "capture.jpg",
        "source": source,
        "timestamp": time.time(),
        "latency_ms": latency_ms,
        "model_used": model_metadata["model_name"],
        "label": pred_label,
        "label_code": pred_code,
        "confidence": confidence,
        "features": {k: round(v, 4) for k, v in feats.items()},
    }
    if include_preview:
        result["preview_data_url"] = _encode_preview_jpeg(img_pil)
    return result


class PredictPayload(BaseModel):
    """Payload JSON base64 untuk klasifikasi citra."""

    filename: Optional[str] = "capture.jpg"
    image_base64: str
    room_id: Optional[str] = None
    source: str = "laptop"


@app.get("/")
async def serve_index():
    """Menyajikan halaman utama TidyScan untuk Laptop/Desktop."""
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="Halaman frontend tidak ditemukan.")
    return FileResponse(index_path)


@app.get("/mobile")
async def serve_mobile():
    """Menyajikan halaman kamera khusus perangkat HP."""
    mobile_path = os.path.join(STATIC_DIR, "mobile.html")
    if not os.path.exists(mobile_path):
        raise HTTPException(status_code=404, detail="Halaman kamera HP tidak ditemukan.")
    return FileResponse(mobile_path)


@app.get("/api/health")
async def health_check():
    """Endpoint healthcheck untuk Docker/monitoring."""
    return {
        "status": "healthy",
        "service": "TidyScan",
        "model": model_metadata.get("model_name"),
    }


@app.get("/api/metadata")
async def get_metadata():
    """Mengembalikan informasi model terbaik yang aktif."""
    return JSONResponse(
        content={
            "model_name": model_metadata["model_name"],
            "test_accuracy": model_metadata["test_accuracy"],
            "roc_auc": model_metadata["roc_auc"],
            "feature_names": model_metadata["feature_names"],
            "classes": model_metadata["classes"],
        }
    )


@app.get("/api/samples")
async def list_quick_samples():
    """Mengembalikan daftar sampel uji cepat dari dataset asli."""
    available = [s for s in QUICK_SAMPLES if os.path.exists(os.path.join(SAMPLES_DIR, s["filename"]))]
    return {"samples": available}


@app.post("/api/predict-sample/{sample_id}")
async def predict_quick_sample(sample_id: str):
    """Menjalankan klasifikasi instan pada salah satu sampel dataset."""
    sample = next((s for s in QUICK_SAMPLES if s["id"] == sample_id), None)
    if sample is None:
        raise HTTPException(status_code=404, detail="Sampel uji tidak ditemukan.")
    sample_path = os.path.join(SAMPLES_DIR, sample["filename"])
    if not os.path.exists(sample_path):
        raise HTTPException(status_code=404, detail="Berkas sampel belum tersedia.")
    with open(sample_path, "rb") as f:
        raw_bytes = f.read()
    result = _run_inference(raw_bytes, sample["filename"], source="sample", include_preview=False)
    result["preview_url"] = sample["url"]
    return result


@app.get("/api/network-info")
async def get_network_info():
    """Mengembalikan IP LAN lokal dan port untuk koneksi kamera HP."""
    return {
        "lan_ip": _detect_lan_ip(),
        "port": int(os.environ.get("PORT", 8000)),
    }


@app.get("/api/room/{room_id}/latest")
async def get_latest_room_result(room_id: str):
    """Mengambil hasil deteksi terbaru untuk sinkronisasi Laptop <-> HP."""
    counts = room_manager.get_counts(room_id)
    return {
        "room_id": room_id,
        **counts,
        "latest": room_manager.latest_results.get(room_id),
    }


@app.websocket("/ws/room/{room_id}")
async def room_websocket(websocket: WebSocket, room_id: str, role: str = "laptop"):
    """WebSocket real-time untuk mengirim hasil foto kamera HP langsung ke layar Laptop."""
    await room_manager.connect(room_id, role, websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        await room_manager.disconnect(room_id, role, websocket)
    except Exception:
        await room_manager.disconnect(room_id, role, websocket)


@app.post("/api/predict")
async def predict_image_json(payload: PredictPayload):
    """Menerima citra base64 JSON, klasifikasi dengan model terbaik, dan broadcast ke room jika ada."""
    try:
        b64_str = payload.image_base64.split(",", 1)[-1]
        raw_bytes = base64.b64decode(b64_str)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Data base64 citra tidak valid.") from exc

    is_mobile = payload.source == "mobile" or bool(payload.room_id)
    result = _run_inference(
        raw_bytes,
        payload.filename,
        source=payload.source,
        include_preview=is_mobile,
    )
    if payload.room_id:
        await room_manager.broadcast_result(payload.room_id, result)
    return result


if importlib.util.find_spec("multipart") is not None:

    @app.post("/api/predict_file")
    async def predict_image_file(
        file: UploadFile = File(...),
        room_id: Optional[str] = Form(None),
        source: str = Form("laptop"),
    ):
        """Endpoint multipart upload (aktif jika python-multipart terpasang)."""
        raw_bytes = await file.read()
        is_mobile = source == "mobile" or bool(room_id)
        result = _run_inference(
            raw_bytes,
            file.filename,
            source=source,
            include_preview=is_mobile,
        )
        if room_id:
            await room_manager.broadcast_result(room_id, result)
        return result


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("src.app:app", host="0.0.0.0", port=port, reload=False)
