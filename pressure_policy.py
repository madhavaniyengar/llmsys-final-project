from __future__ import annotations

from enum import Enum, auto


class InterventionTier(Enum):
    """
    BASELINE          – full-precision KV cache, no action taken
    QUANTIZE_4BIT     – quantise KV entries to 4-bit
    QUANTIZE_2BIT_EVICT – quantise to 2-bit AND run selective eviction
    AGGRESSIVE_EVICT  – aggressive eviction, discard lowest-scoring tokens
    """

    BASELINE = auto()
    QUANTIZE_4BIT = auto()
    QUANTIZE_2BIT_EVICT = auto()
    AGGRESSIVE_EVICT = auto()


_DEFAULT_THRESHOLDS = {
    InterventionTier.BASELINE: (0.00, 0.70),
    InterventionTier.QUANTIZE_4BIT: (0.70, 0.85),
    InterventionTier.QUANTIZE_2BIT_EVICT: (0.85, 0.95),
    InterventionTier.AGGRESSIVE_EVICT: (0.95, 1.01),
}


# _DEFAULT_THRESHOLDS = {
#     InterventionTier.BASELINE: (0.00, 0.30),
#     InterventionTier.QUANTIZE_4BIT: (0.35, 0.40),
#     InterventionTier.QUANTIZE_2BIT_EVICT: (0.40, 0.95),
#     InterventionTier.AGGRESSIVE_EVICT: (0.95, 1.01),
# }




class PressurePolicy:
    def __init__(self, thresholds: dict[InterventionTier, tuple[float, float]] | None = None):
        self.thresholds = thresholds or dict(_DEFAULT_THRESHOLDS)
        self._validate()

    def __call__(self, smoothed_pressure: float) -> InterventionTier:
        return self.resolve(smoothed_pressure)

    def resolve(self, smoothed_pressure: float) -> InterventionTier:
        """Return the appropriate InterventionTier for a given pressure value."""
        p = smoothed_pressure
        for tier, (lo, hi) in self.thresholds.items():
            if lo <= p < hi:
                return tier
        return InterventionTier.AGGRESSIVE_EVICT

    def _validate(self) -> None:
        for tier, (lo, hi) in self.thresholds.items():
            if not (0.0 <= lo < hi <= 1.01):
                raise ValueError(
                    f"Invalid threshold for {tier}: ({lo}, {hi}). "
                    "Must satisfy 0 <= lo < hi <= 1."
                )
