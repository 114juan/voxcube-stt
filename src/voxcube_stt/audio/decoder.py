"""In-memory audio normalization to 16 kHz mono float32 PCM via ffmpeg pipes.

Why a dedicated normalization layer:
- ``onnx-asr`` natively accepts raw float32 arrays or WAV, while messaging and web
  clients frequently upload OGG/Opus, MP3, M4A, or WebM containers.
- Isolating container transcoding from STT inference lets engines swap freely without
  re-implementing codec handling.

Security & memory invariants:
- Zero disk persistence: audio streams strictly through stdin/stdout pipes.
- No shell execution: invokes binaries directly via ``asyncio.create_subprocess_exec``.
- Hard RAM cap: ``ffmpeg -t <ceiling + MARGIN_S>`` bounds decoded samples before
  allocation while still decoding slightly past ``max_duration_s`` so authoritative
  PCM length can reject oversized files even when container headers omit duration.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Optional

import numpy as np

from voxcube_stt.config import settings
from voxcube_stt.models import AudioError

logger = logging.getLogger(__name__)

# Scales signed int16 PCM samples into float32 range [-1.0, 1.0) expected by ASR models.
_INT16_FULL_SCALE = 32768.0

# Extra margin decoded past max_duration_s to detect oversized audio without decoding whole files.
MARGIN_S = 1.0


async def _run_subprocess(
    cmd: list[str],
    payload: Optional[bytes] = None,
    timeout_s: float = 60.0,
) -> tuple[int, bytes, bytes]:
    """Execute a system binary with optional stdin bytes (never uses a shell)."""
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE if payload is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError as exc:
        raise AudioError("engine_not_ready", f"binary unavailable: {cmd[0]}") from exc

    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(input=payload), timeout=timeout_s)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise AudioError("invalid_audio", "audio decoding exceeded timeout") from None
    return proc.returncode or 0, stdout, stderr


async def probe_duration_s(data: bytes) -> Optional[float]:
    """Best-effort container-declared duration via ``ffprobe``, or ``None`` for unseekable streams.

    Returning ``None`` is expected for piped containers like OGG/Opus or WebM;
    authoritative duration is computed downstream from decoded PCM sample counts.
    """
    cmd = [
        settings.FFPROBE_BIN,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        "-select_streams",
        "a:0",
        "-",
    ]
    code, stdout, _ = await _run_subprocess(cmd, payload=data, timeout_s=20.0)
    if code != 0:
        raise AudioError("unsupported_format", "content is not recognized as valid audio")
    try:
        meta = json.loads(stdout or b"{}")
    except ValueError:
        return None
    if not (meta.get("streams") or []):
        raise AudioError("unsupported_format", "file does not contain an audio stream")
    for source in (meta.get("format") or {}, (meta.get("streams") or [{}])[0]):
        try:
            value = float(source.get("duration"))
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return None


async def decode_pcm(
    data: bytes,
    *,
    max_duration_s: float,
    margin_s: float = MARGIN_S,
) -> np.ndarray:
    """Decode arbitrary audio bytes into a 16 kHz mono float32 ndarray bounded in duration."""
    clip_s = max(0.1, float(max_duration_s) + max(0.0, float(margin_s)))
    cmd = [
        settings.FFMPEG_BIN,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        "pipe:0",
        "-t",
        f"{clip_s:.3f}",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(settings.SAMPLE_RATE),
        "-f",
        "s16le",
        "pipe:1",
    ]
    code, stdout, stderr = await _run_subprocess(cmd, payload=data, timeout_s=settings.TIMEOUT_S)
    if code != 0:
        lines = (stderr or b"").decode("utf-8", "replace").strip().splitlines()
        logger.info("ffmpeg rejected audio payload: %s", lines[-1] if lines else "no detail")
        raise AudioError("invalid_audio", "audio payload could not be decoded")
    if not stdout:
        raise AudioError("invalid_audio", "decoded audio produced zero samples")
    return np.frombuffer(stdout, dtype=np.int16).astype(np.float32) / _INT16_FULL_SCALE
