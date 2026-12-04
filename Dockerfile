# syntax=docker/dockerfile:1
FROM python:3.10-slim

# Non-interactive Python settings & default single port
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

# Install minimal system dependencies for image decoding & scientific packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies from root requirements.txt
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code and dataset/assets
COPY src/ ./src/
COPY data/ ./data/

# Train/verify models inside container so pickle version matches runtime environment
RUN python src/train.py

# Expose single port for combined Web UI + API
EXPOSE 8000

# Run FastAPI application via uvicorn (siap di belakang HTTPS reverse proxy)
CMD ["sh", "-c", "uvicorn src.app:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
