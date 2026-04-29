from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import torch

try:
    from .memory_monitor import MemoryMonitor, MemorySnapshot, default_monitor_device
    from .pressure_policy import InterventionTier, PressurePolicy
    from .eviction_policy import EvictionPolicy
except ImportError:
    from memory_monitor import MemoryMonitor, MemorySnapshot, default_monitor_device
    from pressure_policy import InterventionTier, PressurePolicy
    from eviction_policy import EvictionPolicy

logger = logging.getLogger(__name__)


@dataclass
class ControllerConfig:
    poll_every_n_tokens: int = 8
    ema_alpha: float = 0.15
    device: int | str | torch.device = field(default_factory=default_monitor_device)
    memory_budget_bytes: Optional[int] = None

    attention_window_k: int = 32
    protect_recent_n: int = 16
    protect_prompt_n: int = 4

    evict_fraction: float = 0.20

    quantize_4bit_fn: Optional[Callable[[Any], Any]] = None
    quantize_2bit_fn: Optional[Callable[[Any], Any]] = None
    dequantize_fn: Optional[Callable[[Any], Any]] = None


class AdaKVController:

    def __init__(self, config: ControllerConfig | None = None):
        self.config = config or ControllerConfig()
        cfg = self.config

        self.monitor = MemoryMonitor(
            poll_every_n_tokens=cfg.poll_every_n_tokens,
            alpha=cfg.ema_alpha,
            device=cfg.device,
            total_bytes_override=cfg.memory_budget_bytes,
        )
        self.policy = PressurePolicy()
        self.eviction = EvictionPolicy(
            window_k=cfg.attention_window_k,
            protect_recent_n=cfg.protect_recent_n,
            protect_prompt_n=cfg.protect_prompt_n,
        )

        self._current_tier: InterventionTier = InterventionTier.BASELINE
        self._step_count: int = 0
        self._events: list[dict] = []  # audit log
        
    def step(
        self,
        past_key_values: Any,
        attention_weights: torch.Tensor,
    ) -> Any:
        self._step_count += 1

        self.eviction.record_step(attention_weights)

        snapshot: Optional[MemorySnapshot] = self.monitor.step()
        if snapshot is None:
            return past_key_values

        new_tier = self.policy.resolve(snapshot.smoothed_pressure)

        if new_tier != self._current_tier:
            logger.info(
                "AdaKV tier change: %s → %s  (p̂=%.3f)",
                self._current_tier.name,
                new_tier.name,
                snapshot.smoothed_pressure,
            )
            self._events.append(
                {
                    "step": self._step_count,
                    "from": self._current_tier.name,
                    "to": new_tier.name,
                    "pressure": snapshot.smoothed_pressure,
                }
            )
        self._current_tier = new_tier

        past_key_values = self._apply_intervention(past_key_values, new_tier)
        return past_key_values

    def reset(self) -> None:
        self.monitor.reset()
        self.eviction.reset()
        self._current_tier = InterventionTier.BASELINE
        self._step_count = 0
        self._events.clear()

    def _apply_intervention(self, past_kv: Any, tier: InterventionTier) -> Any:
        if tier.value == InterventionTier.BASELINE.value:
            return past_kv

        if tier.value == InterventionTier.QUANTIZE_4BIT.value:
            return self._maybe_quantize(past_kv, bits=4)

        if tier.value == InterventionTier.QUANTIZE_2BIT_EVICT.value:
            past_kv = self._maybe_quantize(past_kv, bits=2)
            past_kv = self._run_eviction(past_kv, budget_multiplier=1.0)
            return past_kv

        if tier.value == InterventionTier.AGGRESSIVE_EVICT.value:
            past_kv = self._maybe_quantize(past_kv, bits=2)
            past_kv = self._run_eviction(past_kv, budget_multiplier=2.0)
            return past_kv

        return past_kv

    def _maybe_quantize(self, past_kv: Any, bits: int) -> Any:
        cfg = self.config
        fn = cfg.quantize_4bit_fn if bits == 4 else cfg.quantize_2bit_fn
        if fn is not None:
            return fn(past_kv)
        logger.debug("AdaKV: no %d-bit quantization callback registered; skipping.", bits)
        return past_kv

    def _run_eviction(self, past_kv: Any, budget_multiplier: float = 1.0) -> Any:
        seq_len = self._infer_seq_len(past_kv)
        if seq_len is None:
            logger.warning("AdaKV: could not infer seq_len from past_kv; skipping eviction.")
            return past_kv

        n_to_evict = max(
            1,
            int(seq_len * self.config.evict_fraction * budget_multiplier),
        )
        indices = self.eviction.select_tokens_to_evict(n_to_evict, seq_len)

        if not indices:
            return past_kv

        logger.debug("AdaKV: evicting %d / %d cached tokens.", len(indices), seq_len)
        new_kv = self._drop_indices_from_cache(past_kv, indices)
        self.eviction.reset()
        return new_kv

    @staticmethod
    def _infer_seq_len(past_kv: Any) -> Optional[int]:
        try:
            first_layer = past_kv[0]
            k = first_layer[0]  # key tensor
            return k.shape[-2]
        except (TypeError, IndexError, AttributeError):
            pass

        try:
            return past_kv.get_seq_length()
        except AttributeError:
            pass

        return None

    
    @staticmethod
    def _drop_indices_from_cache(past_kv: Any, indices: list[int]) -> Any:
        if not indices:
            return past_kv

        if not hasattr(past_kv, "layers"):
            keep_mask = None

            def build_mask(seq_len: int, drop: list[int], device) -> torch.Tensor:
                mask = torch.ones(seq_len, dtype=torch.bool, device=device)
                mask[drop] = False
                return mask

            new_cache = []
            for layer_kv in past_kv:
                k, v = layer_kv[0], layer_kv[1]
                seq_len = k.shape[-2]
                if keep_mask is None:
                    keep_mask = build_mask(seq_len, indices, k.device)
                new_cache.append((k[:, :, keep_mask, :], v[:, :, keep_mask, :]))
            return tuple(new_cache)

        # Infer seq_len and device from the first initialized layer
        seq_len = None
        device  = None
        for layer in past_kv.layers:
            if getattr(layer, "is_initialized", False) and layer.keys is not None:
                seq_len = layer.keys.shape[-2]
                device  = layer.keys.device
                break
        if seq_len is None:
            return past_kv  # nothing initialized yet

        keep = torch.ones(seq_len, dtype=torch.bool, device=device)
        keep[indices] = False

        for layer in past_kv.layers:
            if not getattr(layer, "is_initialized", False) or layer.keys is None:
                continue
            layer.keys   = layer.keys[:,   :, keep, :]
            layer.values = layer.values[:, :, keep, :]

        return past_kv

    @property
    def tier(self) -> InterventionTier:
        return self._current_tier

    @property
    def events(self) -> list[dict]:
        return list(self._events)

    @property
    def pressure_history(self):
        return self.monitor.history
