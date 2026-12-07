"""FastAPI integration tests covering health, metrics, upload, URL allowlist, and MCP helpers."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from voxcube_stt.api.app import create_app
from voxcube_stt.api.mcp_server import check_readiness, describe_service
from voxcube_stt.audio import decoder
from voxcube_stt.config import settings
from voxcube_stt.core import pipeline
from voxcube_stt.engines.base import EngineOutput


class ReadyStubEngine:
    name = "parakeet_onnx"
    model = "nemo-parakeet-tdt-0.6b-v3"

    def is_ready(self) -> bool:
        return True

    def load(self) -> None:
        return None

    def transcribe(self, pcm: np.ndarray, *, language=None) -> EngineOutput:
        return EngineOutput(text="VoxCube online.", language=language or "en")


def _make_client(monkeypatch) -> TestClient:
    monkeypatch.setattr(settings, "WARMUP_ENABLED", False)
    monkeypatch.setattr(settings, "MCP_ENABLED", False)
    pipeline.set_engine(ReadyStubEngine())
    return TestClient(create_app())


def test_health_and_metrics_endpoints(monkeypatch):
    with _make_client(monkeypatch) as client:
        res = client.get("/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "online"
        assert body["service"] == "voxcube-stt"
        assert body["ready"] is True

        metrics_res = client.get("/metrics")
        assert metrics_res.status_code == 200
        assert "voxcube_http_requests_total" in metrics_res.text


def test_transcribe_multipart_upload(monkeypatch):
    async def fake_probe(data: bytes):
        return 2.0

    async def fake_decode(data: bytes, *, max_duration_s: float, margin_s: float = 1.0):
        return np.zeros(settings.SAMPLE_RATE * 2, dtype=np.float32)

    monkeypatch.setattr(decoder, "probe_duration_s", fake_probe)
    monkeypatch.setattr(decoder, "decode_pcm", fake_decode)

    with _make_client(monkeypatch) as client:
        res = client.post(
            "/v1/transcribe",
            files={"file": ("voice.ogg", b"OggS-fake-audio", "audio/ogg")},
            data={"language": "en"},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["text"] == "VoxCube online."
        assert data["empty"] is False
        assert data["duration_s"] == 2.0


def test_transcribe_rejects_empty_file(monkeypatch):
    with _make_client(monkeypatch) as client:
        res = client.post(
            "/v1/transcribe",
            files={"file": ("empty.ogg", b"", "audio/ogg")},
        )
        assert res.status_code == 422
        assert res.json()["detail"]["code"] == "invalid_audio"


def test_transcribe_url_disabled_by_default(monkeypatch):
    monkeypatch.setattr(settings, "URL_ALLOWLIST", [])
    with _make_client(monkeypatch) as client:
        res = client.post(
            "/v1/transcribe/url",
            json={"audio_url": "https://example.com/clip.ogg"},
        )
        assert res.status_code == 403
        assert res.json()["detail"]["code"] == "url_not_allowed"


def test_mcp_diagnostic_helpers(monkeypatch):
    pipeline.set_engine(ReadyStubEngine())
    info = describe_service()
    assert info["service"] == "voxcube-stt"
    assert info["endpoints"]["transcribe_upload"] == "POST /v1/transcribe"

    readiness = check_readiness()
    assert readiness["ok"] is True
    assert len(readiness["steps"]) == 2
