# AdaKV

**Adaptive KV-Cache Management for LLM Inference**

AdaKV is a runtime control layer that sits on top of any LLM's KV-cache manager.
It continuously monitors GPU memory pressure, applies the least-destructive
optimisation required to stay within budget, and uses a quality-aware eviction
policy to preserve the most contextually relevant tokens.