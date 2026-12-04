# 🧹 TidyScan — Klasifikasi Citra Kerapian Ruangan (YOLOv8n-cls)

Proyek **Proyek Sains Data (PSD)** untuk mengklasifikasikan kondisi kerapian ruangan (**Rapi** vs **Berantakan**) berbasis **YOLOv8n-cls** dengan antarmuka **FastAPI** dan **Docker** (1 port terbuka: `8000`).

---

## 📁 Struktur Project

```text
classification citra/
├── Dockerfile                                # Build image Python + PyTorch CPU + YOLOv8 + Uvicorn
├── docker-compose.yml                        # Orkestrasi container pada port 8000:8000
├── requirements.txt                          # Dependensi Python
├── README.md
├── klasifikasi_gambar_berantakan_rapi.ipynb  # Notebook eksperimen awal
├── data/
│   └── models/
│       ├── best_yolov8_cls.pt                # Bobot model YOLOv8n-cls terlatih
│       └── model_metadata.json               # Metrik evaluasi model
└── src/
    ├── __init__.py
    ├── train.py                              # Pelatihan & evaluasi YOLOv8n-cls dari arsip ZIP
    ├── app.py                                # Server FastAPI (UI + REST API + WebSocket di port 8000)
    └── static/
        ├── index.html                        # Antarmuka web TidyScan (Laptop/Desktop)
        ├── mobile.html                       # Antarmuka kamera HP (/mobile)
        └── samples/                          # 4 sampel uji cepat (Rapi & Berantakan)
```

---

## 🔬 Fitur Utama

- **Model Deep Learning YOLOv8n-cls**: Dilatih pada 200 citra ruangan nyata (100 Rapi, 100 Berantakan, split 80:20, ukuran input `224×224`) dengan koreksi orientasi EXIF otomatis (`ImageOps.exif_transpose`) dan dukungan format `JPG`, `PNG`, `BMP`, `TIFF`, `WEBP`, serta `HEIC`.
- **Kamera Real-Time (Auto-Scan)**: Mode kamera langsung di browser dengan interval `500 ms` / `1000 ms` / `2000 ms` dan HUD status real-time.
- **Sinkronisasi Kamera HP → Laptop**: Buka `/mobile` dari browser HP (scan QR atau salin link LAN) — foto dari kamera HP otomatis terklasifikasi dan tampil real-time di layar laptop lewat WebSocket.
- **Sampel Uji Cepat**: 4 foto sampel bawaan untuk pengujian instan 1 klik.

---

## 🐳 Cara Menjalankan dengan Docker

### 1. Menggunakan Docker Compose (Direkomendasikan)
```bash
docker compose up --build
```
Buka browser: **http://localhost:8000**

Untuk menghentikan:
```bash
docker compose down
```

### 2. Menggunakan Docker CLI Langsung
```bash
docker build -t tidyscan-classifier .
docker run -p 8000:8000 tidyscan-classifier
```

---

## 💻 Menjalankan Secara Lokal (Tanpa Docker)

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -r requirements.txt
python src/train.py
uvicorn src.app:app --host 0.0.0.0 --port 8000
```
Lalu buka **http://localhost:8000**.
