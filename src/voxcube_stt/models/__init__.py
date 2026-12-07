"""Pydantic transport schemas and typed domain exceptions for VoxCube STT."""

from voxcube_stt.models.schemas import (
    ERROR_CODES,
    AudioError,
    AudioMetadata,
    EngineError,
    ErrorCode,
    TranscriptionErrorResponse,
    TranscriptionResult,
)

__all__ = [
    "ERROR_CODES",
    "AudioError",
    "AudioMetadata",
    "EngineError",
    "ErrorCode",
    "TranscriptionErrorResponse",
    "TranscriptionResult",
]
