"""Sanitized HTTP exception handlers mapping domain exceptions to status codes."""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from voxcube_stt.models import AudioError, EngineError

logger = logging.getLogger(__name__)

GENERIC_ERROR_DETAIL = "Internal server error."

_STATUS_MAP = {
    "unsupported_format": 422,
    "duration_exceeded": 422,
    "invalid_audio": 422,
    "payload_too_large": 413,
    "url_not_allowed": 403,
    "engine_busy": 503,
    "engine_not_ready": 503,
}


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AudioError)
    async def _handle_audio_error(request: Request, exc: AudioError) -> JSONResponse:
        logger.info("transcription.rejected code=%s path=%s", exc.code, request.url.path)
        return JSONResponse(
            status_code=_STATUS_MAP.get(exc.code, 422),
            content={"detail": {"code": exc.code, "detail": exc.detail}},
        )

    @app.exception_handler(EngineError)
    async def _handle_engine_error(request: Request, exc: EngineError) -> JSONResponse:
        logger.warning("transcription.engine_error code=%s path=%s", exc.code, request.url.path)
        return JSONResponse(
            status_code=_STATUS_MAP.get(exc.code, 503),
            content={"detail": {"code": exc.code, "detail": exc.detail}},
        )

    @app.exception_handler(Exception)
    async def _handle_unhandled(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content={"detail": GENERIC_ERROR_DETAIL})
