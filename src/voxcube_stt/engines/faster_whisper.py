"""Optional STT driver: faster-whisper (CTranslate2) with anti-hallucination invariants.

Activated via ``VOXCUBE_ENGINE=faster_whisper``. Not installed by default in the base
Docker image; opt-in via ``--build-arg VOXCUBE_EXTRA_ENGINES=1``.

Anti-hallucination defaults:
- ``vad_filter=True`` suppresses silence hallucinations.
- ``condition_on_previous_text=False`` prevents repetition loops.
- ``beam_size=1`` and ``temperature=0.0`` keep CPU latency predictable.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Optional

import numpy as np

from voxcube_stt.config import settings
from voxcube_stt.engines.base import EngineOutput
from voxcube_stt.models import EngineError

logger = logging.getLogger(__name__)


class FasterWhisperEngine:
    """Thread-safe CTranslate2 Faster-Whisper fallback driver."""

    name = "faster_whisper"

    def __init__(self) -> None:
        self.model = settings.MODEL if "whisper" in settings.MODEL.lower() else "large-v3-turbo"
        self._model: Any = None
        self._lock = threading.Lock()

    def is_ready(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise EngineError(
                    "engine_not_ready",
                    "faster-whisper is not installed (rebuild with VOXCUBE_EXTRA_ENGINES=1)",
                ) from exc
            try:
                self._model = WhisperModel(
                    self.model,
                    device="cpu",
                    compute_type=settings.QUANTIZATION or "int8",
                    cpu_threads=settings.THREADS,
                    download_root=settings.MODEL_DIR,
                )
            except Exception as exc:
                raise EngineError("engine_not_ready", f"failed to load model {self.model!r}") from exc
            logger.info("loaded engine=%s model=%s threads=%d", self.name, self.model, settings.THREADS)

    def transcribe(self, pcm: np.ndarray, *, language: Optional[str] = None) -> EngineOutput:
        if self._model is None:
            raise EngineError("engine_not_ready", "model weights are not loaded")
        try:
            segments, info = self._model.transcribe(
                pcm,
                language=language or None,
                beam_size=1,
                vad_filter=True,
                condition_on_previous_text=False,
                temperature=0.0,
            )
            text = " ".join(seg.text.strip() for seg in segments).strip()
        except Exception as exc:
            raise EngineError("invalid_audio", "engine failed to process audio") from exc
        detected = language or getattr(info, "language", None)
        return EngineOutput(text=text, language=detected)
