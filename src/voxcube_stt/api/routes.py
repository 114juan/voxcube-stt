"""REST transcription endpoints: multipart upload and allowlist-gated URL ingestion."""

from __future__ import annotations

import logging
from typing import Any, Optional
from urllib.parse import urlparse

import httpx
from fastapi import APIRouter, File, Form, UploadFile
from pydantic import BaseModel, Field

from voxcube_stt.config import settings
from voxcube_stt.core import pipeline
from voxcube_stt.models import AudioError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["transcription"])

_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming read chunk


async def _read_bounded_upload(upload: UploadFile) -> bytes:
    """Stream upload in chunks and abort immediately if ``MAX_SIZE_MB`` is exceeded."""
    limit_bytes = int(settings.MAX_SIZE_MB * 1024 * 1024)
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > limit_bytes:
            raise AudioError(
                "payload_too_large",
                f"audio payload exceeds {settings.MAX_SIZE_MB:.0f} MB",
            )
        chunks.append(chunk)
    return b"".join(chunks)


class TranscribeUrlRequest(BaseModel):
    """Request body for allowlist-gated remote URL transcription."""

    audio_url: str = Field(min_length=8, max_length=2048)
    language: Optional[str] = None
    max_duration_s: Optional[float] = None


@router.post("/transcribe")
async def transcribe_upload(
    file: UploadFile = File(...),
    language: Optional[str] = Form(None),
    max_duration_s: Optional[float] = Form(None),
) -> dict[str, Any]:
    """Transcribe an uploaded audio file (OGG/Opus, MP3, M4A, WAV, WebM)."""
    payload = await _read_bounded_upload(file)
    logger.info(
        "transcription.received filename=%r content_type=%s bytes=%d",
        (file.filename or "")[:60],
        file.content_type,
        len(payload),
    )
    result = await pipeline.transcribe_bytes(
        payload,
        language=language,
        max_duration_s=max_duration_s,
    )
    return result.model_dump()


@router.post("/transcribe/url")
async def transcribe_url(request: TranscribeUrlRequest) -> dict[str, Any]:
    """Fetch audio from an allowlisted hostname and transcribe it in memory.

    Disabled by default unless ``VOXCUBE_URL_ALLOWLIST`` lists permitted hostnames,
    preventing server-side request forgery (SSRF).
    """
    if not settings.URL_ALLOWLIST:
        raise AudioError("url_not_allowed", "URL ingestion is disabled on this deployment")

    parsed = urlparse(request.audio_url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https") or host not in settings.URL_ALLOWLIST:
        raise AudioError("url_not_allowed", "host is not present in VOXCUBE_URL_ALLOWLIST")

    limit_bytes = int(settings.MAX_SIZE_MB * 1024 * 1024)
    chunks: list[bytes] = []
    total = 0
    async with httpx.AsyncClient(timeout=settings.URL_TIMEOUT_S, follow_redirects=False) as client:
        try:
            async with client.stream("GET", request.audio_url) as response:
                if response.status_code >= 400:
                    raise AudioError(
                        "invalid_audio",
                        f"remote audio fetch returned HTTP {response.status_code}",
                    )
                async for chunk in response.aiter_bytes():
                    total += len(chunk)
                    if total > limit_bytes:
                        raise AudioError(
                            "payload_too_large",
                            f"audio payload exceeds {settings.MAX_SIZE_MB:.0f} MB",
                        )
                    chunks.append(chunk)
        except httpx.HTTPError as exc:
            raise AudioError("invalid_audio", f"failed to download audio: {type(exc).__name__}") from None

    result = await pipeline.transcribe_bytes(
        b"".join(chunks),
        language=request.language,
        max_duration_s=request.max_duration_s,
    )
    return result.model_dump()
