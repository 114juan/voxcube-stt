"""Common STT engine protocol and lazy factory constructor.

Engine contract invariants:
- ``load()`` is synchronous and blocking (offloaded to a worker thread by the pipeline).
- ``transcribe()`` is synchronous and blocking (offloaded to a worker thread by the pipeline).
- Audio without speech returns ``EngineOutput(text="")``; silence is a valid outcome.
- Systemic runtime failures raise typed ``EngineError``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np

from voxcube_stt.config import settings
from voxcube_stt.models import EngineError


@dataclass(frozen=True)
class EngineOutput:
    """Raw recognition result returned by an STT engine driver."""

    text: str
    language: Optional[str] = None


class STTEngine(Protocol):
    """Minimal pluggable driver interface consumed by ``voxcube_stt.core.pipeline``."""

    name: str
    model: str

    def load(self) -> None: ...

    def is_ready(self) -> bool: ...

    def transcribe(self, pcm: np.ndarray, *, language: Optional[str] = None) -> EngineOutput: ...


def build_engine(engine_name: Optional[str] = None) -> STTEngine:
    """Instantiate the requested engine lazily so optional dependencies stay isolated."""
    selected = (engine_name or settings.ENGINE).strip().lower()
    if selected == "parakeet_onnx":
        from voxcube_stt.engines.parakeet_onnx import ParakeetOnnxEngine

        return ParakeetOnnxEngine()
    if selected == "faster_whisper":
        from voxcube_stt.engines.faster_whisper import FasterWhisperEngine

        return FasterWhisperEngine()
    raise EngineError("engine_not_ready", f"unknown VOXCUBE_ENGINE: {selected!r}")
