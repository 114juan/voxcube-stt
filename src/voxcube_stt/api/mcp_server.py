"""Optional standalone MCP server exposing read-only service diagnostics at ``/mcp``.

Lazily imports the ``mcp`` Python SDK so HTTP routes continue operating cleanly even
when the optional ``mcp`` extra is not installed.
"""

from __future__ import annotations

import logging
from typing import Any

from voxcube_stt import __version__
from voxcube_stt.config import settings
from voxcube_stt.core import pipeline

logger = logging.getLogger(__name__)

SERVER_NAME = "voxcube-stt"

INSTRUCTIONS = (
    "VoxCube STT is a stateless, PyTorch-free speech-to-text microservice.\n"
    "Use `describe_service` to inspect runtime limits and active engine configuration.\n"
    "Use `check_readiness` to verify engine health without triggering model downloads.\n"
    "Send audio bytes directly to the HTTP API at POST /v1/transcribe."
)


def describe_service() -> dict[str, Any]:
    """Return non-sensitive service metadata, limits, and active engine settings."""
    return {
        "service": SERVER_NAME,
        "version": __version__,
        "engine": settings.ENGINE,
        "model": settings.MODEL,
        "quantization": settings.QUANTIZATION,
        "sample_rate_hz": settings.SAMPLE_RATE,
        "limits": {
            "max_size_mb": settings.MAX_SIZE_MB,
            "max_duration_s": settings.MAX_DURATION_S,
            "concurrency": settings.CONCURRENCY,
            "threads": settings.THREADS,
        },
        "endpoints": {
            "transcribe_upload": "POST /v1/transcribe",
            "transcribe_url": "POST /v1/transcribe/url",
            "health": "GET /health",
            "metrics": "GET /metrics",
        },
    }


def check_readiness() -> dict[str, Any]:
    """Run a side-effect-free readiness check against the active STT engine."""
    steps = [{"name": "service", "ok": True, "detail": "VoxCube STT HTTP service is reachable."}]
    try:
        state = pipeline.status_snapshot()
        available = "error" not in state
        ready = bool(state.get("ready"))
    except Exception:
        logger.exception("check_readiness failed to inspect engine state")
        available, ready = False, False

    if not available:
        steps.append(
            {
                "name": "stt_engine",
                "ok": False,
                "detail": "Speech engine is unavailable with current configuration.",
            }
        )
    elif ready:
        steps.append(
            {
                "name": "stt_engine",
                "ok": True,
                "detail": "Speech model weights are loaded and ready for inference.",
            }
        )
    else:
        steps.append(
            {
                "name": "stt_engine",
                "ok": True,
                "detail": "Speech model is warming up or will lazy-load on first request.",
            }
        )
    return {"ok": all(step["ok"] for step in steps), "steps": steps}


def create_mcp_server():
    """Instantiate a FastMCP server exposing read-only diagnostic tools."""
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations

    read_only = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
    server = FastMCP(
        SERVER_NAME,
        instructions=INSTRUCTIONS,
        streamable_http_path="/",
    )

    @server.tool(annotations=read_only)
    def voxcube_describe() -> dict[str, Any]:
        """Describe VoxCube STT capabilities, audio limits, and HTTP endpoints."""
        return describe_service()

    @server.tool(annotations=read_only)
    def voxcube_readiness() -> dict[str, Any]:
        """Check whether the VoxCube STT engine is initialized and ready."""
        return check_readiness()

    return server
