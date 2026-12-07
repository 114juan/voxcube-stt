"""Global configuration for VoxCube STT driven by ``VOXCUBE_*`` environment variables.

Architectural invariant: ``config`` sits at the bottom of the import graph and never
imports any other ``voxcube_stt`` subpackage.
"""

from __future__ import annotations

import os

# --- HTTP & Network ---
CORS_ORIGINS: list[str] = [
    origin.strip()
    for origin in os.getenv("VOXCUBE_CORS_ORIGINS", "http://localhost:5173").split(",")
    if origin.strip()
]
BIND_HOST: str = os.getenv("VOXCUBE_HOST", "0.0.0.0")
PORT: int = int(os.getenv("VOXCUBE_PORT", "8900"))

# --- Pluggable STT Engine ---
#   parakeet_onnx  -> NVIDIA Parakeet TDT 0.6B v3 ONNX int8 + Silero VAD (default, lightweight)
#   faster_whisper -> CTranslate2 large-v3-turbo int8 (optional extra)
ENGINE: str = os.getenv("VOXCUBE_ENGINE", "parakeet_onnx")
MODEL: str = os.getenv("VOXCUBE_MODEL", "nemo-parakeet-tdt-0.6b-v3")
QUANTIZATION: str = os.getenv("VOXCUBE_QUANTIZATION", "int8")
PROVIDERS: list[str] = [
    p.strip() for p in os.getenv("VOXCUBE_PROVIDERS", "").split(",") if p.strip()
]
MODEL_DIR: str = os.getenv("VOXCUBE_MODEL_DIR", "/models")

# --- CPU Execution Budget ---
# THREADS * CONCURRENCY defines the strict physical CPU core ceiling.
THREADS: int = int(os.getenv("VOXCUBE_THREADS", "4"))
CONCURRENCY: int = int(os.getenv("VOXCUBE_CONCURRENCY", "1"))
QUEUE_TIMEOUT_S: float = float(os.getenv("VOXCUBE_QUEUE_TIMEOUT_S", "20"))
TIMEOUT_S: float = float(os.getenv("VOXCUBE_TIMEOUT_S", "60"))

# --- Hard Input Ceilings ---
MAX_SIZE_MB: float = float(os.getenv("VOXCUBE_MAX_SIZE_MB", "25"))
MAX_DURATION_S: float = float(os.getenv("VOXCUBE_MAX_DURATION_S", "120"))
LANGUAGE: str = os.getenv("VOXCUBE_LANGUAGE", "")

# --- Remote URL Ingestion (Disabled by default; SSRF-safe allowlist) ---
URL_ALLOWLIST: list[str] = [
    host.strip().lower()
    for host in os.getenv("VOXCUBE_URL_ALLOWLIST", "").split(",")
    if host.strip()
]
URL_TIMEOUT_S: float = float(os.getenv("VOXCUBE_URL_TIMEOUT_S", "20"))

# --- Audio Decoding ---
FFMPEG_BIN: str = os.getenv("VOXCUBE_FFMPEG_BIN", "ffmpeg")
FFPROBE_BIN: str = os.getenv("VOXCUBE_FFPROBE_BIN", "ffprobe")
SAMPLE_RATE: int = 16000

# --- Lifecycle & Optional MCP ---
WARMUP_ENABLED: bool = os.getenv("VOXCUBE_WARMUP_ENABLED", "1") == "1"
MCP_ENABLED: bool = os.getenv("VOXCUBE_MCP_ENABLED", "1") == "1"
