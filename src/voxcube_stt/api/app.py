"""FastAPI application factory for VoxCube STT."""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from voxcube_stt import __version__
from voxcube_stt.api.errors import install_error_handlers
from voxcube_stt.api.routes import router as transcription_router
from voxcube_stt.config import settings
from voxcube_stt.core import metrics, pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def _route_label(request: Request) -> str:
    if request.url.path == "/mcp" or request.url.path.startswith("/mcp/"):
        return "/mcp"
    route = request.scope.get("route")
    return getattr(route, "path", request.url.path)


def _mount_optional_mcp(app: FastAPI) -> None:
    if not settings.MCP_ENABLED:
        app.state.mcp_server = None
        return
    try:
        from voxcube_stt.api.mcp_server import create_mcp_server

        server = create_mcp_server()
        app.mount("/mcp", server.streamable_http_app())
        app.state.mcp_server = server
        logger.info("MCP diagnostics server mounted at /mcp")
    except ImportError:
        app.state.mcp_server = None
        logger.info("Optional `mcp` SDK not installed; /mcp endpoint skipped")
    except Exception as exc:
        app.state.mcp_server = None
        logger.warning("Failed to mount /mcp (%s); HTTP endpoints unaffected", exc)


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        warmup_task = None
        if settings.WARMUP_ENABLED:
            warmup_task = asyncio.create_task(pipeline.warmup())
        logger.info(
            "VoxCube STT started (v%s, engine=%s, model=%s, threads=%d, concurrency=%d)",
            __version__,
            settings.ENGINE,
            settings.MODEL,
            settings.THREADS,
            settings.CONCURRENCY,
        )
        mcp_server = getattr(application.state, "mcp_server", None)
        try:
            if mcp_server is not None and hasattr(mcp_server, "session_manager"):
                async with mcp_server.session_manager.run():
                    yield
            else:
                yield
        finally:
            if warmup_task is not None and not warmup_task.done():
                warmup_task.cancel()

    application = FastAPI(
        title="VoxCube STT",
        description=(
            "PyTorch-free, pluggable Speech-to-Text microservice powered by ONNX Parakeet "
            "+ Silero VAD anti-hallucination gating and in-memory ffmpeg PCM normalization."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    @application.middleware("http")
    async def _enforce_content_length_cap(request: Request, call_next):
        declared = request.headers.get("content-length")
        if declared is not None:
            body_cap = int(settings.MAX_SIZE_MB * 1024 * 1024) + 64 * 1024
            try:
                oversized = int(declared) > body_cap
            except ValueError:
                oversized = False
            if oversized:
                return JSONResponse(
                    status_code=413,
                    content={
                        "detail": {
                            "code": "payload_too_large",
                            "detail": f"audio payload exceeds {settings.MAX_SIZE_MB:.0f} MB",
                        }
                    },
                )
        return await call_next(request)

    @application.middleware("http")
    async def _observe_requests(request: Request, call_next):
        started = time.perf_counter()
        response = await call_next(request)
        elapsed = time.perf_counter() - started
        metrics.observe_http(request.method, _route_label(request), response.status_code, elapsed)
        if request.url.path not in {"/", "/health", "/metrics"}:
            logger.info(
                "http %s %s -> %s (%.0f ms)",
                request.method,
                request.url.path,
                response.status_code,
                elapsed * 1000,
            )
        return response

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    install_error_handlers(application)

    def _health_payload() -> dict:
        return {
            "status": "online",
            "service": "voxcube-stt",
            "version": application.version,
            "threads": settings.THREADS,
            "concurrency": settings.CONCURRENCY,
            **pipeline.status_snapshot(),
        }

    @application.get("/", tags=["health"])
    def root_health():
        """Liveness and engine readiness probe (`ready: false` while warming up)."""
        return _health_payload()

    @application.get("/health", tags=["health"])
    def health():
        """Standard health probe alias."""
        return _health_payload()

    @application.get("/metrics", tags=["observability"])
    def prometheus_metrics():
        """Prometheus text-format RED metrics."""
        body, media_type = metrics.render_prometheus()
        return Response(content=body, media_type=media_type)

    application.include_router(transcription_router)
    _mount_optional_mcp(application)
    return application


app = create_app()
