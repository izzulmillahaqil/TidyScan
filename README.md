# 🧹 TidyScan — Klasifikasi Citra Kerapian Ruangan (Rapi vs Berantakan)

Proyek **Proyek Sains Data (PSD)** untuk mengklasifikasikan kondisi kerapian ruangan (**Rapi** vs **Berantakan**) berbasis **14 Fitur Citra Digital** menggunakan **FastAPI** dan **Docker** (1 port terbuka: `8000`).

---

## 📁 Struktur Project

```text
classification citra/
├── Dockerfile                                # Build image Python + train model + jalankan Uvicorn
├── docker-compose.yml                        # Orkestrasi container pada port 8000:8000
├── requirements.txt                          # Dependensi Python
├── README.md
├── klasifikasi_gambar_berantakan_rapi.ipynb  # Notebook eksperimen & EDA lengkap
├── data/
│   ├── hasil_ekstraksi_fitur_citra.csv       # Dataset 200 citra × 14 fitur + label
│   ├── fitur_gambar.csv
│   ├── images/                               # Grafik EDA & evaluasi model
│   └── models/                               # Artifak model (.pkl) & metadata JSON
└── src/
    ├── __init__.py
    ├── feature_extractor.py                  # Ekstraksi 14 fitur (9 RGB + 5 GLCM Haralick)
    ├── train.py                              # Pelatihan & benchmark 6 model ML
    ├── app.py                                # Server FastAPI (UI + REST API pada port 8000)
    └── static/
        └── index.html                        # Antarmuka web TidyScan
```

---

## 🔬 Fitur & Model yang Digunakan

1. **9 Momen Warna Kanal RGB** (`mean_r/g/b`, `std_r/g/b`, `skew_r/g/b`)
2. **5 Fitur Tekstur Spasial GLCM Haralick** pada grayscale 8-bit (`glcm_energy`, `glcm_entropy`, `glcm_contrast`, `glcm_correlation`, `glcm_homogeneity`)
3. **Model Terbaik pada Web**: **SVM (RBF Kernel)** (`Test Accuracy: 82.50%`, `ROC-AUC: 0.905`).
4. **Dukungan Kamera Laptop & Kamera HP**:
   - **Kamera HP Wireless**: Klik tombol **📱 Kamera HP** di web laptop untuk mendapatkan QR Code & link `/mobile`. Foto yang diambil di browser HP otomatis terkirim real-time ke layar laptop melalui WebSocket pada port yang sama (`8000`).
   - **Kamera Virtual / USB (DroidCam / Iriun)**: Pilih langsung device kamera HP dari dropdown **Device Kamera** pada tombol **🎥 Kamera**.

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
pip install -r requirements.txt
python src/train.py
uvicorn src.app:app --host 0.0.0.0 --port 8000
```
Lalu buka **http://localhost:8000**.
