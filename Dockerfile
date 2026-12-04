# syntax=docker/dockerfile:1
FROM python:3.10-slim

# Non-interactive Python & YOLO config path
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics

WORKDIR /app

# System libraries required by OpenCV / Ultralytics / Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to keep image lightweight, then project dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install --no-cache-dir -r requirements.txt

# Copy source code, pre-trained YOLOv8n-cls weights, and static UI
COPY src/ ./src/
COPY data/models/ ./data/models/

# Expose single port for combined Web UI + API + WebSocket
EXPOSE 8000

# Run FastAPI application via uvicorn (proxy-ready for HTTPS deployment)
CMD ["sh", "-c", "uvicorn src.app:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
