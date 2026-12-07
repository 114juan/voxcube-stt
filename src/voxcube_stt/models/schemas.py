"""Transport contracts (Pydantic) and strongly typed domain exceptions.

Every failure carries a machine-readable ``ErrorCode`` so callers can cleanly
distinguish client input problems (``duration_exceeded``, ``payload_too_large``)
from retryable capacity issues (``engine_busy``, ``engine_not_ready``).

``empty=True`` denotes a valid inference pass where no intelligible speech was
detected (e.g., silence or background noise gated out by Silero VAD).
"""

from __future__ import annotations

from typing import Literal, Optional, get_args

from pydantic import BaseModel, Field

ErrorCode = Literal[
    "unsupported_format",
    "duration_exceeded",
    "payload_too_large",
    "invalid_audio",
    "engine_busy",
    "engine_not_ready",
    "url_not_allowed",
]

ERROR_CODES = get_args(ErrorCode)


class AudioMetadata(BaseModel):
    """Privacy-safe input audio metadata suitable for structured observability logs."""

    kind: Optional[str] = None
    content_type: Optional[str] = None
    file_name: Optional[str] = None
    size_bytes: Optional[int] = None
    duration_s: Optional[float] = None


class TranscriptionResult(BaseModel):
    """Structured transcription response payload."""

    text: str = ""
    empty: bool = False
    language: Optional[str] = None
    duration_s: Optional[float] = None
    engine: str = ""
    model: str = ""
    latency_ms: int = 0


class TranscriptionErrorResponse(BaseModel):
    """Structured HTTP error payload returned inside FastAPI ``detail``."""

    code: ErrorCode = Field(...)
    detail: str = ""


class AudioError(Exception):
    """Audio container validation or decoding failure with a typed error code."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(detail or code)
        self.code = code
        self.detail = detail or code


class EngineError(Exception):
    """STT recognition engine failure during startup or model inference."""

    def __init__(self, code: str = "engine_not_ready", detail: str = "") -> None:
        super().__init__(detail or code)
        self.code = code
        self.detail = detail or code
