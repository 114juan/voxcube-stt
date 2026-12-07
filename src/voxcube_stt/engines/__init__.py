"""Pluggable Speech-to-Text engine protocol and lazy factory."""

from voxcube_stt.engines.base import EngineOutput, STTEngine, build_engine

__all__ = ["EngineOutput", "STTEngine", "build_engine"]
