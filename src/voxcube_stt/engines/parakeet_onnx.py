"""Default PyTorch-free STT driver: NVIDIA Parakeet TDT 0.6B v3 (ONNX int8) + Silero VAD.

Why ONNX Parakeet + Silero VAD:
- Multilingual (25 European languages) with built-in punctuation and capitalization (``pnc``).
- Lightweight footprint (~670 MB disk / ~2 GB RAM in int8) running on NumPy + ONNX Runtime
  without PyTorch or CTranslate2.
- Non-autoregressive TDT transducer architecture delivers low CPU latency.
- Silero VAD anti-hallucination gating (``with_vad``) ensures silent or noise-only audio
  yields zero segments -> empty string -> ``empty=True`` instead of hallucinated text.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Iterator, Optional

import numpy as np

from voxcube_stt.config import settings
from voxcube_stt.engines.base import EngineOutput
from voxcube_stt.models import EngineError

logger = logging.getLogger(__name__)


def extract_text(result: Any) -> str:
    """Normalize polymorphic output shapes returned by ``onnx-asr``.

    Handles:
    - ``None`` -> ``""``
    - Direct recognition -> ``str``
    - Segment objects exposing ``.text``
    - Lazy VAD pipelines returning generators, lists, or tuples of segments

    Raises ``EngineError`` on unrecognized shapes so unconsumed generator reprs never
    leak into client responses.
    """
    if result is None:
        return ""
    if isinstance(result, str):
        return result.strip()
    segment_text = getattr(result, "text", None)
    if isinstance(segment_text, str):
        return segment_text.strip()
    if isinstance(result, (list, tuple, Iterator)) or hasattr(result, "__iter__"):
        try:
            parts = [chunk for chunk in (extract_text(item) for item in result) if chunk]
        except EngineError:
            raise
        except TypeError as exc:
            raise EngineError("invalid_audio", f"non-iterable result: {type(result).__name__}") from exc
        return " ".join(parts).strip()
    raise EngineError("invalid_audio", f"unrecognized engine output type: {type(result).__name__}")


class ParakeetOnnxEngine:
    """Thread-safe ONNX Parakeet driver with Silero VAD anti-hallucination gating."""

    name = "parakeet_onnx"

    def __init__(self) -> None:
        self.model = settings.MODEL
        self._asr: Any = None
        self._asr_vad: Any = None
        self._lock = threading.Lock()

    def is_ready(self) -> bool:
        return self._asr is not None

    def load(self) -> None:
        """Load ONNX ASR weights and attach Silero VAD gate synchronously (thread-safe)."""
        if self._asr is not None:
            return
        with self._lock:
            if self._asr is not None:
                return
            try:
                import onnx_asr
                import onnxruntime
            except ImportError as exc:
                raise EngineError(
                    "engine_not_ready",
                    "onnx-asr is not installed (install with `pip install 'voxcube-stt[onnx]'`)",
                ) from exc

            sess_options = onnxruntime.SessionOptions()
            sess_options.intra_op_num_threads = settings.THREADS
            sess_options.inter_op_num_threads = 1
            # Disable CPU memory arena to prevent long-running RSS drift across variable-length audio.
            sess_options.enable_cpu_mem_arena = False

            quantization = settings.QUANTIZATION or None
            try:
                self._asr = onnx_asr.load_model(
                    self.model,
                    quantization=quantization,
                    sess_options=sess_options,
                    providers=settings.PROVIDERS or None,
                )
            except TypeError:
                self._asr = onnx_asr.load_model(
                    self.model,
                    quantization=quantization,
                    sess_options=sess_options,
                )
            except Exception as exc:
                raise EngineError("engine_not_ready", f"failed to load model {self.model!r}") from exc

            try:
                self._asr_vad = self._asr.with_vad(
                    onnx_asr.load_vad("silero", sess_options=sess_options)
                )
            except Exception as exc:
                self._asr_vad = None
                logger.warning(
                    "Silero VAD unavailable (%s); falling back to direct ASR pathway",
                    exc,
                )

            logger.info(
                "loaded engine=%s model=%s quantization=%s threads=%d vad=%s",
                self.name,
                self.model,
                quantization or "none",
                settings.THREADS,
                self._asr_vad is not None,
            )

    def transcribe(self, pcm: np.ndarray, *, language: Optional[str] = None) -> EngineOutput:
        if self._asr is None:
            raise EngineError("engine_not_ready", "model weights are not loaded")

        asr = self._asr_vad if self._asr_vad is not None else self._asr

        # Degrade kwargs progressively to stay compatible across onnx-asr model families.
        attempts: list[dict[str, Any]] = []
        if language:
            attempts.append({"language": language, "pnc": "pnc"})
            attempts.append({"language": language})
        attempts.append({"pnc": "pnc"})
        attempts.append({})

        last_type_error: Optional[Exception] = None
        for kwargs in attempts:
            try:
                raw_output = asr.recognize(pcm, sample_rate=settings.SAMPLE_RATE, **kwargs)
                return EngineOutput(text=extract_text(raw_output), language=language)
            except TypeError as exc:
                last_type_error = exc
                continue
            except EngineError:
                raise
            except Exception as exc:
                raise EngineError("invalid_audio", "engine failed to process audio") from exc
        raise EngineError("invalid_audio", f"engine rejected call signature: {last_type_error}")
