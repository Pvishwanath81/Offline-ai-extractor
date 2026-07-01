"""Resource and timing instrumentation: CPU%, RAM usage, and stage timers."""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, Iterator

import psutil


@dataclass
class StageTiming:
    name: str
    seconds: float


@dataclass
class ResourceSnapshot:
    cpu_percent: float
    ram_used_mb: float
    ram_total_mb: float


@dataclass
class RunMetrics:
    """Accumulates timing and resource data for a single document run."""

    stage_timings: list[StageTiming] = field(default_factory=list)
    start_snapshot: ResourceSnapshot | None = None
    end_snapshot: ResourceSnapshot | None = None
    total_seconds: float = 0.0
    inference_seconds: float = 0.0

    def to_dict(self) -> Dict[str, object]:
        return {
            "stage_timings": {s.name: round(s.seconds, 4) for s in self.stage_timings},
            "total_seconds": round(self.total_seconds, 4),
            "inference_seconds": round(self.inference_seconds, 4),
            "cpu_percent_at_end": (
                round(self.end_snapshot.cpu_percent, 2) if self.end_snapshot else None
            ),
            "ram_used_mb_at_end": (
                round(self.end_snapshot.ram_used_mb, 2) if self.end_snapshot else None
            ),
        }


def snapshot_resources() -> ResourceSnapshot:
    """Capture a point-in-time CPU and RAM usage snapshot for this process+system."""
    vm = psutil.virtual_memory()
    cpu = psutil.cpu_percent(interval=0.05)
    return ResourceSnapshot(
        cpu_percent=cpu,
        ram_used_mb=vm.used / (1024 * 1024),
        ram_total_mb=vm.total / (1024 * 1024),
    )


class StopwatchTimer:
    """Simple context manager that records elapsed wall-clock time."""

    def __init__(self) -> None:
        self.elapsed_seconds: float = 0.0
        self._start: float = 0.0

    def __enter__(self) -> "StopwatchTimer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.elapsed_seconds = time.perf_counter() - self._start


@contextmanager
def timed_stage(metrics: RunMetrics, stage_name: str) -> Iterator[None]:
    """Context manager that times a pipeline stage and records it on `metrics`."""
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        metrics.stage_timings.append(StageTiming(name=stage_name, seconds=elapsed))
