# Sage edge plugin — linux/amd64 + linux/arm64 friendly (CPU PyTorch from PyPI).
# For NVIDIA Thor/GPU nodes, prefer Dockerfile.gpu (NGC PyTorch base).
FROM python:3.12-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    ffmpeg \
    git \
    libglib2.0-0 \
    libgomp1 \
    libjpeg62-turbo \
    libopenblas0 \
    libpng16-16 \
    libsm6 \
    libxext6 \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip3 install --upgrade pip setuptools wheel \
 && pip3 install --no-cache-dir -r requirements.txt

# Warm YOLO weights so first run on-node does not require HuggingFace/Ultralytics download
RUN python3 - << 'PY'
from ultralytics import YOLO
for size in ("n", "s", "m"):
    YOLO(f"yolov8{size}.pt")
PY

COPY . .

ENTRYPOINT ["python3", "main.py"]
