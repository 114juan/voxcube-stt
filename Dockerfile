# syntax=docker/dockerfile:1.7
# =====================================================================
# VoxCube STT — PyTorch-free ONNX Speech-to-Text Microservice
#
# Model weights are cached in a persistent volume mounted at /models
# so container rebuilds never re-download weights.
#
#   docker build -t voxcube-stt:latest .
#   docker build --build-arg VOXCUBE_EXTRA_ENGINES=1 -t voxcube-stt:whisper .
# =====================================================================
ARG PYTHON_VERSION=3.11
FROM python:${PYTHON_VERSION}-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# curl for container health checks; ffmpeg (+ ffprobe) for in-memory container decoding.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 voxcube

WORKDIR /app
COPY requirements.txt requirements-optional.txt pyproject.toml ./
RUN pip install -r requirements.txt

ARG VOXCUBE_EXTRA_ENGINES=0
RUN if [ "$VOXCUBE_EXTRA_ENGINES" = "1" ]; then pip install -r requirements-optional.txt; fi

COPY main.py ./
COPY src/ src/
RUN pip install --no-deps --no-build-isolation -e .

ENV VOXCUBE_MODEL_DIR=/models \
    HF_HOME=/models \
    XDG_CACHE_HOME=/models \
    OMP_NUM_THREADS=4

RUN mkdir -p /models && chown -R voxcube:voxcube /models

USER voxcube
EXPOSE 8900

# Extended start-period accommodates first-boot model weight download (~670 MB).
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=5 \
    CMD curl -sf http://localhost:8900/health || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8900"]
