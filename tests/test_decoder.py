"""Unit tests for in-memory ffmpeg/ffprobe PCM normalization."""

from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest

from voxcube_stt.audio import decoder
from voxcube_stt.models import AudioError


def test_probe_duration_parses_stream_json(monkeypatch):
    async def fake_run(cmd, payload=None, timeout_s=60.0):
        body = json.dumps({"streams": [{"duration": "4.25"}], "format": {}}).encode("utf-8")
        return 0, body, b""

    monkeypatch.setattr(decoder, "_run_subprocess", fake_run)
    assert asyncio.run(decoder.probe_duration_s(b"fake-ogg")) == 4.25


def test_probe_duration_rejects_missing_audio_stream(monkeypatch):
    async def fake_run(cmd, payload=None, timeout_s=60.0):
        body = json.dumps({"streams": [], "format": {}}).encode("utf-8")
        return 0, body, b""

    monkeypatch.setattr(decoder, "_run_subprocess", fake_run)
    with pytest.raises(AudioError) as exc_info:
        asyncio.run(decoder.probe_duration_s(b"video-only"))
    assert exc_info.value.code == "unsupported_format"


def test_decode_pcm_scales_int16_and_passes_clip_margin(monkeypatch):
    captured = {}

    async def fake_run(cmd, payload=None, timeout_s=60.0):
        captured["cmd"] = cmd
        samples = np.array([0, 16384, -32768], dtype=np.int16).tobytes()
        return 0, samples, b""

    monkeypatch.setattr(decoder, "_run_subprocess", fake_run)
    pcm = asyncio.run(decoder.decode_pcm(b"fake-bytes", max_duration_s=10.0, margin_s=1.0))

    assert pcm.dtype == np.float32
    assert np.allclose(pcm, np.array([0.0, 0.5, -1.0], dtype=np.float32))
    t_idx = captured["cmd"].index("-t")
    assert captured["cmd"][t_idx + 1] == "11.000"


def test_decode_pcm_raises_on_ffmpeg_error_or_empty_output(monkeypatch):
    async def fail_run(cmd, payload=None, timeout_s=60.0):
        return 1, b"", b"Invalid data found when processing input"

    monkeypatch.setattr(decoder, "_run_subprocess", fail_run)
    with pytest.raises(AudioError) as exc_info:
        asyncio.run(decoder.decode_pcm(b"bad", max_duration_s=5.0))
    assert exc_info.value.code == "invalid_audio"

    async def empty_run(cmd, payload=None, timeout_s=60.0):
        return 0, b"", b""

    monkeypatch.setattr(decoder, "_run_subprocess", empty_run)
    with pytest.raises(AudioError) as exc_info:
        asyncio.run(decoder.decode_pcm(b"empty", max_duration_s=5.0))
    assert exc_info.value.code == "invalid_audio"
