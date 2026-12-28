"""Idle-aware PyTorch worker runtime wired to the Rust daemon over gRPC UDS + SHM."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from .device import ComputeDevice, select_device
from .shm_bridge import SharedTensorBuffer, default_uds_path


@dataclass
class StepMetrics:
    loss: float
    samples_processed: int
    step_duration_ms: float
    gpu_busy_ratio: float
    handoff_latency_us: int


class NeuroNodeWorker:
    """Data-plane worker executing DiLoCo local steps over zero-copy SHM buffers."""

    def __init__(self, uds_path: Path | None = None, prefer_device: str | None = None) -> None:
        self.uds_path = uds_path or default_uds_path()
        self.device: ComputeDevice = select_device(prefer=prefer_device)
        self.paused = False

    def set_paused(self, paused: bool) -> None:
        self.paused = paused

    def attach_and_read(
        self,
        shm_name: str,
        byte_len: int,
        *,
        shm_dir: Path | None = None,
    ) -> tuple[bytes, int]:
        """Measures UDS/SHM attachment latency while reading a tensor segment zero-copy."""
        t0 = time.perf_counter_ns()
        with SharedTensorBuffer.open_existing(
            shm_name, byte_len, readonly=True, shm_dir=shm_dir
        ) as buf:
            with buf.as_memoryview() as mv:
                data = mv.tobytes()
        latency_us = (time.perf_counter_ns() - t0) // 1000
        return data, int(latency_us)
