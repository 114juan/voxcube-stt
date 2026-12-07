"""Transcription pipeline: input guardrails -> semaphore -> decode -> inference -> output.

CPU execution budget:
- An ``asyncio.Semaphore`` sized to ``VOXCUBE_CONCURRENCY`` bounds simultaneous
  inference jobs so ``VOXCUBE_THREADS * VOXCUBE_CONCURRENCY`` never oversubscribes
  physical CPU cores.
- Requests unable to acquire a slot within ``VOXCUBE_QUEUE_TIMEOUT_S`` fail fast
  with HTTP 503 (``engine_busy``).
- Blocking C++/ONNX inference is offloaded via ``asyncio.to_thread`` so health
  probes and metrics endpoints stay responsive under load.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Optional

import numpy as np

from voxcube_stt.audio import decoder
from voxcube_stt.config import settings
from voxcube_stt.engines import STTEngine, build_engine
from voxcube_stt.models import AudioError, EngineError, TranscriptionResult

logger = logging.getLogger(__name__)

_engine: Optional[STTEngine] = None
_semaphore: Optional[asyncio.Semaphore] = None


def _get_semaphore() -> asyncio.Semaphore:
    """Lazy semaphore bound to the running event loop."""
    global _semaphore
    if _semaphore is None:
        _semaphore = asyncio.Semaphore(max(1, settings.CONCURRENCY))
    return _semaphore


def reset_semaphore(concurrency: Optional[int] = None) -> None:
    """Reset the concurrency semaphore (useful in tests or dynamic reloads)."""
    global _semaphore
    limit = settings.CONCURRENCY if concurrency is None else max(1, int(concurrency))
    _semaphore = asyncio.Semaphore(limit)


def get_engine() -> STTEngine:
    global _engine
    if _engine is None:
        _engine = build_engine()
    return _engine


def set_engine(driver: Optional[STTEngine]) -> None:
    """Injection seam for testing pipeline guardrails, concurrency, and timeouts."""
    global _engine
    _engine = driver


def is_ready() -> bool:
    try:
        return get_engine().is_ready()
    except EngineError:
        return False


def status_snapshot() -> dict:
    """Return engine readiness metadata published by health checks."""
    try:
        drv = get_engine()
        return {
            "engine": drv.name,
            "model": drv.model,
            "ready": drv.is_ready(),
            "providers": settings.PROVIDERS or ["cpu"],
        }
    except EngineError as exc:
        return {
            "engine": settings.ENGINE,
            "model": settings.MODEL,
            "ready": False,
            "error": exc.code,
            "providers": settings.PROVIDERS or ["cpu"],
        }


async def warmup() -> bool:
    """Load model weights and run 0.5 s of synthetic silence to prime ONNX kernels.

    Returns ``False`` on failure without crashing the server, leaving health checks
    up with ``ready: false``.
    """
    try:
        drv = get_engine()
        await asyncio.to_thread(drv.load)
        silence = np.zeros(int(settings.SAMPLE_RATE * 0.5), dtype=np.float32)
        await asyncio.to_thread(drv.transcribe, silence, language=settings.LANGUAGE or None)
        logger.info("warmup completed (engine=%s model=%s)", drv.name, drv.model)
        return True
    except Exception as exc:
        logger.warning("warmup failed (%s): service remains online with ready=false", exc)
        return False


async def transcribe_bytes(
    data: bytes,
    *,
    language: Optional[str] = None,
    max_duration_s: Optional[float] = None,
) -> TranscriptionResult:
    """Validate, decode, and transcribe raw audio bytes into a ``TranscriptionResult``."""
    started = time.perf_counter()

    if not data:
        raise AudioError("invalid_audio", "empty audio payload")

    size_mb = len(data) / (1024 * 1024)
    if size_mb > settings.MAX_SIZE_MB:
        raise AudioError(
            "payload_too_large",
            f"audio payload is {size_mb:.1f} MB (limit {settings.MAX_SIZE_MB:.0f} MB)",
        )

    ceiling_s = settings.MAX_DURATION_S
    if max_duration_s is not None:
        ceiling_s = min(ceiling_s, max(1.0, float(max_duration_s)))

    declared_s = await decoder.probe_duration_s(data)
    if declared_s is not None and declared_s > ceiling_s + 0.5:
        raise AudioError(
            "duration_exceeded",
            f"audio duration is {declared_s:.0f} s (limit {ceiling_s:.0f} s)",
        )

    sem = _get_semaphore()
    try:
        await asyncio.wait_for(sem.acquire(), timeout=settings.QUEUE_TIMEOUT_S)
    except asyncio.TimeoutError:
        raise AudioError("engine_busy", "all transcription slots are occupied; retry shortly") from None

    try:
        pcm = await decoder.decode_pcm(data, max_duration_s=ceiling_s)
        actual_duration_s = len(pcm) / float(settings.SAMPLE_RATE)
        if actual_duration_s > ceiling_s + 0.5:
            raise AudioError(
                "duration_exceeded",
                f"decoded audio exceeds limit of {ceiling_s:.0f} s",
            )

        drv = get_engine()
        if not drv.is_ready():
            await asyncio.to_thread(drv.load)

        effective_lang = language or settings.LANGUAGE or None
        try:
            raw = await asyncio.wait_for(
                asyncio.to_thread(drv.transcribe, pcm, language=effective_lang),
                timeout=settings.TIMEOUT_S,
            )
        except asyncio.TimeoutError:
            raise EngineError("invalid_audio", "transcription inference exceeded timeout") from None
    finally:
        sem.release()

    text = (raw.text or "").strip()
    result = TranscriptionResult(
        text=text,
        empty=not text,
        language=raw.language or effective_lang,
        duration_s=round(actual_duration_s, 2),
        engine=drv.name,
        model=drv.model,
        latency_ms=int((time.perf_counter() - started) * 1000),
    )

    # Privacy invariant: log only timing and structural metadata, never spoken text.
    logger.info(
        "transcription.ok engine=%s duration_s=%.1f empty=%s chars=%d latency_ms=%d",
        result.engine,
        result.duration_s or 0.0,
        result.empty,
        len(text),
        result.latency_ms,
    )
    return result
