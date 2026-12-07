"""Shared test fixtures isolating VoxCube STT tests from external binaries and model weights."""

from __future__ import annotations

import pytest

from voxcube_stt.core import metrics, pipeline


@pytest.fixture(autouse=True)
def reset_runtime_state():
    """Restore default engine, concurrency semaphore, and RED metrics after every test."""
    yield
    pipeline.set_engine(None)
    pipeline.reset_semaphore()
    metrics.reset_metrics()
