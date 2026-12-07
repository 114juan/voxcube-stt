"""Zero-dependency Prometheus text-format RED metrics (Rate, Errors, Duration)."""

from __future__ import annotations

import threading
from collections import defaultdict

_LOCK = threading.Lock()
_REQUEST_COUNTS: dict[tuple[str, str, int], int] = defaultdict(int)
_DURATION_SUM: dict[tuple[str, str], float] = defaultdict(float)
_DURATION_COUNT: dict[tuple[str, str], int] = defaultdict(int)


def observe_http(method: str, route: str, status_code: int, duration_s: float) -> None:
    with _LOCK:
        _REQUEST_COUNTS[(method, route, status_code)] += 1
        _DURATION_SUM[(method, route)] += max(0.0, float(duration_s))
        _DURATION_COUNT[(method, route)] += 1


def reset_metrics() -> None:
    with _LOCK:
        _REQUEST_COUNTS.clear()
        _DURATION_SUM.clear()
        _DURATION_COUNT.clear()


def render_prometheus() -> tuple[str, str]:
    lines = [
        "# HELP voxcube_http_requests_total Total HTTP requests handled by VoxCube STT.",
        "# TYPE voxcube_http_requests_total counter",
    ]
    with _LOCK:
        for (method, route, status), count in sorted(_REQUEST_COUNTS.items()):
            lines.append(
                f'voxcube_http_requests_total{{method="{method}",route="{route}",status="{status}"}} {count}'
            )
        lines.append("# HELP voxcube_http_request_duration_seconds_sum Total request duration in seconds.")
        lines.append("# TYPE voxcube_http_request_duration_seconds_sum counter")
        for (method, route), total_s in sorted(_DURATION_SUM.items()):
            lines.append(
                f'voxcube_http_request_duration_seconds_sum{{method="{method}",route="{route}"}} {total_s:.6f}'
            )
        lines.append("# HELP voxcube_http_request_duration_seconds_count Count of observed requests.")
        lines.append("# TYPE voxcube_http_request_duration_seconds_count counter")
        for (method, route), count in sorted(_DURATION_COUNT.items()):
            lines.append(
                f'voxcube_http_request_duration_seconds_count{{method="{method}",route="{route}"}} {count}'
            )
    return "\n".join(lines) + "\n", "text/plain; version=0.0.4; charset=utf-8"
