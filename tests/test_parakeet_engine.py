"""Unit tests for the ONNX Parakeet + Silero VAD engine driver (weights mocked)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from voxcube_stt.engines.base import build_engine
from voxcube_stt.engines.parakeet_onnx import ParakeetOnnxEngine, extract_text
from voxcube_stt.models import EngineError


def test_extract_text_handles_all_onnx_asr_shapes():
    assert extract_text(None) == ""
    assert extract_text("  Hello world  ") == "Hello world"
    assert extract_text(SimpleNamespace(text=" Single segment ")) == "Single segment"

    def segment_gen():
        yield SimpleNamespace(text="First part.")
        yield SimpleNamespace(text="  ")
        yield SimpleNamespace(text="Second part.")

    assert extract_text(segment_gen()) == "First part. Second part."

    with pytest.raises(EngineError) as exc_info:
        extract_text(12345)
    assert exc_info.value.code == "invalid_audio"


def test_parakeet_engine_prefers_vad_and_degrades_kwargs():
    class FakeVadAsr:
        def __init__(self):
            self.calls = []

        def recognize(self, pcm, sample_rate, **kwargs):
            self.calls.append(kwargs)
            if "pnc" in kwargs:
                raise TypeError("unexpected keyword argument 'pnc'")
            return iter([SimpleNamespace(text="Silero gated speech.")])

    engine = ParakeetOnnxEngine()
    engine._asr = object()
    fake_vad = FakeVadAsr()
    engine._asr_vad = fake_vad

    pcm = np.zeros(1600, dtype=np.float32)
    out = engine.transcribe(pcm, language="en")

    assert out.text == "Silero gated speech."
    assert out.language == "en"
    assert fake_vad.calls == [{"language": "en", "pnc": "pnc"}, {"language": "en"}]


def test_parakeet_engine_silence_yields_empty_text():
    class SilentVadAsr:
        def recognize(self, pcm, sample_rate, **kwargs):
            return iter([])

    engine = ParakeetOnnxEngine()
    engine._asr = object()
    engine._asr_vad = SilentVadAsr()

    out = engine.transcribe(np.zeros(800, dtype=np.float32))
    assert out.text == ""


def test_parakeet_engine_rejects_unloaded_inference():
    engine = ParakeetOnnxEngine()
    with pytest.raises(EngineError) as exc_info:
        engine.transcribe(np.zeros(800, dtype=np.float32))
    assert exc_info.value.code == "engine_not_ready"


def test_build_engine_unknown_raises():
    with pytest.raises(EngineError) as exc_info:
        build_engine("nonexistent_engine")
    assert exc_info.value.code == "engine_not_ready"
