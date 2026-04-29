from __future__ import annotations

import torch
from dataclasses import dataclass
from typing import Optional


@dataclass
class MemorySnapshot:
    free: int
    total: int
    raw_pressure: float
    smoothed_pressure: float
    token_index: int


def default_monitor_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda", 0)
    return torch.device("cpu")


def _normalize_monitor_device(
    device: int | str | torch.device | None,
) -> torch.device:
    if device is None:
        return default_monitor_device()
    return torch.device(device)


def _free_total_bytes(device: torch.device) -> tuple[int, int]:
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA device requested but torch.cuda.is_available() is False."
            )
        idx = device.index if device.index is not None else 0
        total = torch.cuda.get_device_properties(idx).total_memory
        allocated = torch.cuda.memory_allocated(idx)
        free = total - allocated
        return free, total

    if device.type == "cpu":
        try:
            import psutil
        except ImportError as e:
            raise RuntimeError(
                "MemoryMonitor on CPU requires the optional 'psutil' package "
                "(pip install psutil), or mock MemoryMonitor._poll, or use "
                "device='cuda' for accelerator memory."
            ) from e
        vm = psutil.virtual_memory()
        return vm.available, vm.total

    raise RuntimeError(f"Unsupported device type for memory polling: {device.type!r}")


class MemoryMonitor:

    def __init__(
        self,
        poll_every_n_tokens: int = 8,
        alpha: float = 0.15,
        device: int | str | torch.device | None = None,
        total_bytes_override: int | None = None,
    ):
        if not (0 < alpha < 1):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if poll_every_n_tokens < 1:
            raise ValueError("poll_every_n_tokens must be >= 1")

        self.poll_every_n_tokens = poll_every_n_tokens
        self.alpha = alpha
        self.device = _normalize_monitor_device(device)
        self.total_bytes_override = total_bytes_override

        self._smoothed: Optional[float] = None  # None before first sample
        self._token_counter: int = 0
        self._history: list[MemorySnapshot] = []

    def step(self, n_tokens_since_last_call: int = 1) -> Optional[MemorySnapshot]:
        """
        Call once per decoded token (or batch of tokens).
        Returns a MemorySnapshot when a poll was performed, else None.
        """
        self._token_counter += n_tokens_since_last_call

        if self._token_counter < self.poll_every_n_tokens:
            return None

        self._token_counter = 0
        return self._poll()

    def force_poll(self) -> MemorySnapshot:
        """Force a memory poll regardless of the token counter."""
        self._token_counter = 0
        return self._poll()

    def reset(self) -> None:
        """Reset state (call at the start of each new generation)."""
        self._smoothed = None
        self._token_counter = 0
        self._history.clear()

    @property
    def smoothed_pressure(self) -> Optional[float]:
        """Most recent EMA-smoothed pressure, or None if not yet polled."""
        return self._smoothed

    @property
    def history(self) -> list[MemorySnapshot]:
        return self._history

    def _poll(self) -> MemorySnapshot:
        free, total = _free_total_bytes(self.device)
        if self.total_bytes_override is not None:
            used = max(0, total - free)
            total = self.total_bytes_override
            free = max(0, total - used)

        # p_t = 1 - (free / total)
        raw = 1.0 - free / total

        if self._smoothed is None:
            smoothed = raw  # initialise with first sample
        else:
            smoothed = self.alpha * raw + (1.0 - self.alpha) * self._smoothed

        self._smoothed = smoothed

        snap = MemorySnapshot(
            free=free,
            total=total,
            raw_pressure=raw,
            smoothed_pressure=smoothed,
            token_index=sum(s.token_index for s in self._history[-1:]) + self.poll_every_n_tokens
            if self._history
            else self.poll_every_n_tokens,
        )
        self._history.append(snap)
        return snap
