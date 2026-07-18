from __future__ import annotations

import os
import random
import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch


DETERMINISM_WARN_ONLY_POLICY = (
    "policy: torch.use_deterministic_algorithms(enabled=True, warn_only=True) "
    "permits known unsupported deterministic operations"
)


def determinism_evidence(enabled: bool) -> tuple[str, list[str]]:
    """Describe the approved warn-only policy without overstating strictness."""

    if not enabled:
        return "disabled", []
    return "best_effort", [DETERMINISM_WARN_ONLY_POLICY]


@contextmanager
def capture_nondeterminism_warnings() -> Iterator[list[str]]:
    """Capture observed PyTorch nondeterminism warnings while still displaying them."""

    observed: list[str] = []
    original = warnings.showwarning

    def capture(message, category, filename, lineno, file=None, line=None):
        text = str(message)
        lowered = text.lower()
        if "determin" in lowered and text not in observed:
            observed.append(text)
        original(message, category, filename, lineno, file=file, line=line)

    warnings.showwarning = capture
    try:
        yield observed
    finally:
        warnings.showwarning = original


def seed_everything(seed: int, deterministic: bool = True) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_torch_generator(seed: int) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


@dataclass(frozen=True)
class RunStats:
    runtime_seconds: float
    peak_cuda_allocated_mb: float
    peak_cuda_reserved_mb: float
    gpu_name: str


class RunMonitor:
    def __init__(self, device: str):
        self.device = device
        self.started_at = 0.0
        self.stats = RunStats(0.0, 0.0, 0.0, "cpu")

    def __enter__(self) -> "RunMonitor":
        if self.device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.started_at = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self.device == "cuda":
            torch.cuda.synchronize()
        runtime = time.perf_counter() - self.started_at
        if self.device == "cuda":
            allocated = torch.cuda.max_memory_allocated() / (1024**2)
            reserved = torch.cuda.max_memory_reserved() / (1024**2)
            gpu_name = torch.cuda.get_device_name(torch.cuda.current_device())
        else:
            allocated = 0.0
            reserved = 0.0
            gpu_name = "cpu"
        self.stats = RunStats(runtime, allocated, reserved, gpu_name)
