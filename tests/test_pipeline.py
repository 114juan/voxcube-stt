"""Unit tests for the async transcription pipeline, semaphore backpressure, and guardrails."""

from __future__ import annotations

import asyncio
import time

import numpy as np
import pytest

from voxcube_stt.audio import decoder
from voxcube_stt.config import settings
from voxcube_stt.core import pipeline
from voxcube_stt.engines.base import EngineOutput
from voxcube_stt.models import AudioError


class StubEngine:
    name = "stub_onnx"
    model = "stub-parakeet-int8"

    def __init__(self, text: str = "transcribed audio", *, delay_s: float = 0.0, ready: bool = True):
        self._text = text
        self._delay_s = delay_s
        self._ready = ready
        self.load_calls = 0

    def is_ready(self) -> bool:
        return self._ready

    def load(self) -> None:
        self.load_calls += 1
        self._ready = True

    def transcribe(self, pcm: np.ndarray, *, language=None) -> EngineOutput:
        if self._delay_s:
            time.sleep(self._delay_s)
        return EngineOutput(text=self._text, language=language or "en")


def test_pipeline_happy_path_and_lazy_load(monkeypatch):
    stub = StubEngine("hello from voxcube", ready=False)
    pipeline.set_engine(stub)

    async def fake_probe(data: bytes):
        return 1.5

    async def fake_decode(data: bytes, *, max_duration_s: float, margin_s: float = 1.0):
        return np.zeros(int(settings.SAMPLE_RATE * 1.5), dtype=np.float32)

    monkeypatch.setattr(decoder, "probe_duration_s", fake_probe)
    monkeypatch.setattr(decoder, "decode_pcm", fake_decode)

    out = asyncio.run(pipeline.transcribe_bytes(b"RIFF....", language="en"))
    assert out.text == "hello from voxcube"
    assert out.empty is False
    assert out.duration_s == 1.5
    assert out.engine == "stub_onnx"
    assert stub.load_calls == 1


def test_pipeline_silence_marks_empty_true(monkeypatch):
    pipeline.set_engine(StubEngine("   "))

    async def fake_probe(data: bytes):
        return None

    async def fake_decode(data: bytes, *, max_duration_s: float, margin_s: float = 1.0):
        return np.zeros(settings.SAMPLE_RATE, dtype=np.float32)

    monkeypatch.setattr(decoder, "probe_duration_s", fake_probe)
    monkeypatch.setattr(decoder, "decode_pcm", fake_decode)

    out = asyncio.run(pipeline.transcribe_bytes(b"silent-audio"))
    assert out.text == ""
    assert out.empty is True


def test_pipeline_enforces_authoritative_pcm_duration(monkeypatch):
    pipeline.set_engine(StubEngine("too long"))

    async def fake_probe(data: bytes):
        return None  # Streamable container without duration header

    async def fake_decode(data: bytes, *, max_duration_s: float, margin_s: float = 1.0):
        return np.zeros(int(settings.SAMPLE_RATE * (max_duration_s + 0.9)), dtype=np.float32)

    monkeypatch.setattr(decoder, "probe_duration_s", fake_probe)
    monkeypatch.setattr(decoder, "decode_pcm", fake_decode)

    with pytest.raises(AudioError) as exc_info:
        asyncio.run(pipeline.transcribe_bytes(b"long-stream", max_duration_s=5.0))
    assert exc_info.value.code == "duration_exceeded"


def test_pipeline_semaphore_returns_engine_busy(monkeypatch):
    pipeline.set_engine(StubEngine("slow", delay_s=0.25))
    pipeline.reset_semaphore(1)
    monkeypatch.setattr(settings, "QUEUE_TIMEOUT_S", 0.05)

    async def fake_probe(data: bytes):
        return 1.0

    async def fake_decode(data: bytes, *, max_duration_s: float, margin_s: float = 1.0):
        return np.zeros(settings.SAMPLE_RATE, dtype=np.float32)

    monkeypatch.setattr(decoder, "probe_duration_s", fake_probe)
    monkeypatch.setattr(decoder, "decode_pcm", fake_decode)

    async def run_concurrent():
        first = asyncio.create_task(pipeline.transcribe_bytes(b"audio-1"))
        await asyncio.sleep(0.02)
        with pytest.raises(AudioError) as exc_info:
            await pipeline.transcribe_bytes(b"audio-2")
        assert exc_info.value.code == "engine_busy"
        result = await first
        assert result.text == "slow"

    asyncio.run(run_concurrent())


def test_pipeline_warmup_primes_engine():
    stub = StubEngine("", ready=False)
    pipeline.set_engine(stub)
    assert asyncio.run(pipeline.warmup()) is True
    assert stub.is_ready() is True
