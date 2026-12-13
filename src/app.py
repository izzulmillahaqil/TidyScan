"""FastAPI backend & static web UI untuk TidyScan menggunakan YOLOv8n-cls."""

import base64
import importlib.util
import io
import json
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CURRENT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(ROOT_DIR, "data", "yolo_config"))

from ultralytics import YOLO
from src.train import train_and_save

MODELS_DIR = os.path.join(ROOT_DIR, "data", "models")
STATIC_DIR = os.path.join(CURRENT_DIR, "static")
SAMPLES_DIR = os.path.join(STATIC_DIR, "samples")
WEIGHTS_PATH = os.path.join(MODELS_DIR, "best_yolov8_cls.pt")
METADATA_PATH = os.path.join(MODELS_DIR, "model_metadata.json")

QUICK_SAMPLES = [
    {"id": "rapi_1", "label": "Rapi #1", "expected": "Rapi", "filename": "rapi_1.jpg", "url": "/static/samples/rapi_1.jpg"},
    {"id": "rapi_2", "label": "Rapi #2", "expected": "Rapi", "filename": "rapi_2.jpg", "url": "/static/samples/rapi_2.jpg"},
    {"id": "berantakan_1", "label": "Berantakan #1", "expected": "Berantakan", "filename": "berantakan_1.jpg", "url": "/static/samples/berantakan_1.jpg"},
    {"id": "berantakan_2", "label": "Berantakan #2", "expected": "Berantakan", "filename": "berantakan_2.jpg", "url": "/static/samples/berantakan_2.jpg"},
]

app = FastAPI(
    title="TidyScan - Klasifikasi Citra Kerapian Ruangan (YOLOv8n-cls)",
    description="Klasifikasi citra Rapi vs Berantakan menggunakan model deep learning YOLOv8n-cls",
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _ensure_artifacts():
    """Memastikan bobot YOLOv8n-cls tersedia sebelum server melayani request."""
    if not (os.path.exists(WEIGHTS_PATH) and os.path.exists(METADATA_PATH)):
        train_and_save()


_ensure_artifacts()

yolo_model = YOLO(WEIGHTS_PATH)
with open(METADATA_PATH, "r", encoding="utf-8") as f:
    model_metadata = json.load(f)

CLASS_NAMES = yolo_model.names
BERANTAKAN_IDX = next(k for k, v in CLASS_NAMES.items() if v.lower() == "berantakan")
RAPI_IDX = next(k for k, v in CLASS_NAMES.items() if v.lower() == "rapi")
_infer_lock = threading.Lock()

# Warmup ringan agar frame kamera real-time pertama tidak terkena cold-start latency
try:
    yolo_model.predict(Image.new("RGB", (224, 224)), imgsz=224, verbose=False)
except Exception:
    pass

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
        await self._broadcast(room_id, {"type": "presence", **counts})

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


def _encode_preview_jpeg(img_pil: Image.Image) -> str:
    """Membuat thumbnail preview JPEG ringan untuk dikirim ke layar laptop."""
    preview = img_pil.copy()
    preview.thumbnail((640, 640))
    buf = io.BytesIO()
    preview.save(buf, format="JPEG", quality=82)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _open_rgb_image(raw_bytes: bytes) -> Image.Image:
    """Membuka bytes gambar, perbaiki orientasi EXIF, dan konversi ke RGB."""
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="File citra kosong.")
    try:
        img_pil = Image.open(io.BytesIO(raw_bytes))
        return ImageOps.exif_transpose(img_pil).convert("RGB")
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Gagal memproses gambar. Pastikan format JPG/PNG/BMP/TIFF/HEIC valid. ({exc})",
        ) from exc


def _run_inference(
    raw_bytes: bytes,
    filename: Optional[str],
    source: str = "laptop",
    include_preview: bool = False,
) -> dict:
    """Pipeline inferensi YOLOv8n-cls pada citra masukan."""
    t0 = time.perf_counter()
    img_pil = _open_rgb_image(raw_bytes)

    with _infer_lock:
        pred = yolo_model.predict(img_pil, imgsz=224, verbose=False)[0]
    probs = pred.probs.data.cpu().numpy()
    prob_berantakan = float(probs[BERANTAKAN_IDX] * 100.0)
    prob_rapi = float(probs[RAPI_IDX] * 100.0)

    is_messy = prob_berantakan >= prob_rapi
    pred_code = 1 if is_messy else 0
    pred_label = "Berantakan" if is_messy else "Rapi"
    confidence = prob_berantakan if is_messy else prob_rapi
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    result = {
        "filename": filename or "capture.jpg",
        "source": source,
        "timestamp": time.time(),
        "latency_ms": latency_ms,
        "model_used": model_metadata.get("model_name", "YOLOv8n-cls"),
        "label": pred_label,
        "label_code": pred_code,
        "confidence": round(confidence, 2),
        "probabilities": {
            "rapi": round(prob_rapi, 2),
            "berantakan": round(prob_berantakan, 2),
        },
    }
    if include_preview:
        result["preview_data_url"] = _encode_preview_jpeg(img_pil)
    return result


async def _infer_async(
    raw_bytes: bytes,
    filename: Optional[str],
    source: str = "laptop",
    include_preview: bool = False,
) -> dict:
    """Menjalankan inferensi CPU di threadpool agar event loop & WebSocket tetap responsif."""
    return await run_in_threadpool(
        _run_inference,
        raw_bytes,
        filename,
        source,
        include_preview,
    )


def _parse_bool_flag(value: Optional[str], default: bool) -> bool:
    """Mengonversi string form flag ('true'/'false') menjadi boolean."""
    if value is None:
        return default
    norm = str(value).strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    return default


class PredictPayload(BaseModel):
    """Payload JSON base64 untuk klasifikasi citra."""

    filename: Optional[str] = "capture.jpg"
    image_base64: str
    room_id: Optional[str] = None
    source: str = "laptop"
    include_preview: Optional[bool] = None


class Esp32Request(BaseModel):
    """Payload untuk komunikasi backend ke perangkat ESP32-CAM."""

    esp32_url: str = "http://192.168.4.1"
    auto_led: bool = True
    state: Optional[str] = None


def _normalize_esp32_url(raw_url: str) -> str:
    """Memastikan URL ESP32 memiliki skema http:// dan tanpa slash di akhir."""
    cleaned = (raw_url or "http://192.168.4.1").strip().rstrip("/")
    if not cleaned:
        return "http://192.168.4.1"
    if not cleaned.startswith(("http://", "https://")):
        cleaned = f"http://{cleaned}"
    return cleaned


def _http_get_bytes(url: str, timeout: float = 5.0) -> bytes:
    """Mengambil bytes dari endpoint HTTP ESP32-CAM lewat backend Python."""
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _probe_esp32_status(base_url: str, timeout: float = 1.5) -> Optional[dict]:
    """Memeriksa endpoint /status pada ESP32-CAM dan mengembalikan info perangkat."""
    try:
        raw = _http_get_bytes(f"{base_url}/status", timeout=timeout)
        info = json.loads(raw.decode("utf-8"))
        ip_val = info.get("ip")
        resolved_url = f"http://{ip_val}" if ip_val else base_url
        return {"url": resolved_url, "probe_url": base_url, **info}
    except Exception:
        return None


def _discover_esp32_devices() -> list[dict]:
    """Mencari ESP32-CAM via UDP Broadcast port 4210 serta cek default IP & mDNS."""
    discovered: dict[str, dict] = {}

    # 1. UDP Broadcast discovery (port 4210, pesan SHOESENSE_DISCOVER)
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            sock.settimeout(1.0)
            sock.sendto(b"SHOESENSE_DISCOVER", ("255.255.255.255", 4210))
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                try:
                    data, addr = sock.recvfrom(2048)
                    text = data.decode("utf-8", errors="ignore").strip()
                    info = json.loads(text) if text.startswith("{") else {}
                    ip_val = info.get("ip") or addr[0]
                    url = f"http://{ip_val}"
                    discovered[url] = {"url": url, "via": "udp_broadcast", **info}
                except socket.timeout:
                    break
                except Exception:
                    continue
    except Exception:
        pass

    # 2. Fallback cek langsung default AP & mDNS hostname
    for candidate in ("http://192.168.4.1", "http://shoesense-cam.local"):
        if candidate in discovered:
            continue
        status = _probe_esp32_status(candidate, timeout=1.2)
        if status:
            url = status["url"]
            discovered[url] = {"via": "http_probe", **status}

    return list(discovered.values())


def _set_esp32_led(base_url: str, state: str) -> str:
    """Mengirim perintah /led?state=on|off ke ESP32-CAM tanpa menggagalkan inferensi."""
    norm_state = "on" if str(state).lower() == "on" else "off"
    try:
        _http_get_bytes(f"{base_url}/led?state={norm_state}", timeout=2.0)
        return norm_state
    except Exception:
        return "error"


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
        "model": model_metadata.get("model_name", "YOLOv8n-cls"),
    }


@app.get("/api/metadata")
async def get_metadata():
    """Mengembalikan informasi model YOLOv8n-cls yang aktif."""
    return JSONResponse(content=model_metadata)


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
    result = await _infer_async(raw_bytes, sample["filename"], source="sample", include_preview=False)
    result["preview_url"] = sample["url"]
    return result


@app.get("/api/network-info")
async def get_network_info():
    """Mengembalikan IP LAN lokal dan port untuk koneksi kamera HP."""
    return {
        "lan_ip": _detect_lan_ip(),
        "port": int(os.environ.get("PORT", 8000)),
    }


@app.get("/api/esp32/discover")
async def esp32_discover():
    """Mencari perangkat ESP32-CAM secara otomatis (UDP port 4210 + probe 192.168.4.1 & mDNS)."""
    devices = await run_in_threadpool(_discover_esp32_devices)
    return {
        "found": len(devices) > 0,
        "devices": devices,
        "recommended_url": devices[0]["url"] if devices else "http://192.168.4.1",
    }


@app.post("/api/esp32/status")
async def esp32_status(payload: Esp32Request):
    """Mengecek status kamera ESP32-CAM pada URL yang diberikan."""
    base_url = _normalize_esp32_url(payload.esp32_url)
    info = await run_in_threadpool(_probe_esp32_status, base_url, 2.5)
    if not info:
        raise HTTPException(
            status_code=502,
            detail=f"ESP32-CAM tidak merespons di {base_url}. Pastikan laptop terhubung ke Wi-Fi ShoeSense-CAM atau jaringan kelas yang sama.",
        )
    return info


@app.post("/api/esp32/capture")
async def esp32_capture_and_predict(payload: Esp32Request):
    """Mengambil foto JPEG dari ESP32-CAM via backend (bebas CORS), prediksi YOLOv8n-cls, lalu kontrol LED."""
    base_url = _normalize_esp32_url(payload.esp32_url)
    try:
        raw_bytes = await run_in_threadpool(_http_get_bytes, f"{base_url}/capture", 6.0)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Gagal mengambil foto dari {base_url}/capture ({exc})",
        ) from exc

    result = await _infer_async(
        raw_bytes,
        "esp32_cam.jpg",
        source="esp32",
        include_preview=True,
    )

    if payload.auto_led:
        target_state = "on" if result["label_code"] == 1 else "off"
        led_result = await run_in_threadpool(_set_esp32_led, base_url, target_state)
        result["led_state"] = led_result
    else:
        result["led_state"] = "skipped"

    return result


@app.post("/api/esp32/led")
async def esp32_control_led(payload: Esp32Request):
    """Mengontrol LED indikator merah pada ESP32-CAM secara manual."""
    base_url = _normalize_esp32_url(payload.esp32_url)
    target_state = "on" if str(payload.state).lower() == "on" else "off"
    led_result = await run_in_threadpool(_set_esp32_led, base_url, target_state)
    if led_result == "error":
        raise HTTPException(status_code=502, detail=f"Gagal mengirim sinyal LED ke {base_url}")
    return {"esp32_url": base_url, "led_state": led_result}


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
async def predict_image(request: Request):
    """Menerima citra baik sebagai multipart/form-data (binary JPEG live cam) maupun JSON base64."""
    content_type = request.headers.get("content-type", "").lower()

    if "multipart/form-data" in content_type:
        if importlib.util.find_spec("multipart") is None:
            raise HTTPException(status_code=500, detail="python-multipart belum terpasang di server.")
        form = await request.form()
        uploaded = form.get("file")
        if uploaded is None or not hasattr(uploaded, "read"):
            raise HTTPException(status_code=400, detail="Field 'file' multipart wajib diisi.")

        raw_bytes = await uploaded.read()
        filename = getattr(uploaded, "filename", None) or "frame.jpg"
        room_id_raw = form.get("room_id")
        room_id = str(room_id_raw).strip() if room_id_raw else None
        source = str(form.get("source") or "laptop")
        default_preview = source == "mobile" or bool(room_id)
        include_preview = _parse_bool_flag(form.get("include_preview"), default_preview)
    else:
        try:
            body = await request.json()
            payload = PredictPayload(**body)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Payload JSON tidak valid: {exc}") from exc

        try:
            b64_str = payload.image_base64.split(",", 1)[-1]
            raw_bytes = base64.b64decode(b64_str)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Data base64 citra tidak valid.") from exc

        filename = payload.filename
        room_id = payload.room_id
        source = payload.source
        default_preview = source == "mobile" or bool(room_id)
        include_preview = payload.include_preview if payload.include_preview is not None else default_preview

    result = await _infer_async(
        raw_bytes,
        filename,
        source=source,
        include_preview=include_preview,
    )
    if room_id:
        await room_manager.broadcast_result(room_id, result)
    return result


if importlib.util.find_spec("multipart") is not None:

    @app.post("/api/predict_file")
    async def predict_image_file(
        file: UploadFile = File(...),
        room_id: Optional[str] = Form(None),
        source: str = Form("laptop"),
        include_preview: Optional[bool] = Form(None),
    ):
        """Endpoint multipart upload (aktif jika python-multipart terpasang)."""
        raw_bytes = await file.read()
        default_preview = source == "mobile" or bool(room_id)
        use_preview = include_preview if include_preview is not None else default_preview
        result = await _infer_async(
            raw_bytes,
            file.filename,
            source=source,
            include_preview=use_preview,
        )
        if room_id:
            await room_manager.broadcast_result(room_id, result)
        return result


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("src.app:app", host="0.0.0.0", port=port, reload=False)
