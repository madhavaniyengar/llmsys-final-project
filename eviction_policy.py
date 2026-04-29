from __future__ import annotations

import torch
from dataclasses import dataclass, field


@dataclass
class AttentionRecord:
    weights: torch.Tensor


class EvictionPolicy:

    def __init__(
        self,
        window_k: int = 32,
        protect_recent_n: int = 16,
        protect_prompt_n: int = 4,
    ):
        self.window_k = window_k
        self.protect_recent_n = protect_recent_n
        self.protect_prompt_n = protect_prompt_n

        self._records: list[AttentionRecord] = []

    def record_step(self, attention_weights: torch.Tensor) -> None:
        if attention_weights.dim() == 3:
            attention_weights = attention_weights.mean(dim=0)

        self._records.append(AttentionRecord(weights=attention_weights.detach().float()))

        if len(self._records) > self.window_k:
            self._records.pop(0)

    def compute_scores(self) -> torch.Tensor:
        if not self._records:
            raise RuntimeError("No attention records have been added yet.")

        seq_len = self._records[-1].weights.shape[-1]
        scores = torch.zeros(seq_len, dtype=torch.float32, device=self._records[-1].weights.device)

        for record in self._records:
            w = record.weights
            s = w.shape[-1]
            scores[-s:] += w.sum(dim=0)

        return scores

    def select_tokens_to_evict(
        self, n_to_evict: int, current_seq_len: int
    ) -> list[int]:
        if n_to_evict <= 0:
            return []

        scores = self.compute_scores()

        protected = set(range(self.protect_prompt_n))
        protected |= set(range(current_seq_len - self.protect_recent_n, current_seq_len))
        evictable = [i for i in range(current_seq_len) if i not in protected]

        if not evictable:
            return []

        evict_scores = scores[evictable]
        k = min(n_to_evict, len(evictable))

        _, relative_indices = torch.topk(evict_scores, k, largest=False)
        to_evict = sorted([evictable[ri.item()] for ri in relative_indices])
        return to_evict

    def reset(self) -> None:
        self._records.clear()
