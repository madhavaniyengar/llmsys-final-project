from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Optional

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from controller import AdaKVController, ControllerConfig
from pressure_policy import InterventionTier, PressurePolicy

METHODS = (
    "b1_vanilla",
    "b2_kivi2",
    "b3_h2o",
    "a1_quant_only",
    "a2_evict_only",
    "a3_full_adakv",
    "a4_threshold_aggressive",
    "a4_threshold_default",
    "a4_threshold_conservative",
    "a4_threshold_full_regime",
    "s0_stage_baseline",
    "s1_stage_4bit",
    "s2_stage_2bit",
    "s3_stage_aggressive",
)

THRESHOLD_CONFIGS = {
    "aggressive": {
        InterventionTier.BASELINE: (0.00, 0.60),
        InterventionTier.QUANTIZE_4BIT: (0.60, 0.80),
        InterventionTier.QUANTIZE_2BIT_EVICT: (0.80, 0.90),
        InterventionTier.AGGRESSIVE_EVICT: (0.90, 1.01),
    },
    "default": {
        InterventionTier.BASELINE: (0.00, 0.70),
        InterventionTier.QUANTIZE_4BIT: (0.70, 0.85),
        InterventionTier.QUANTIZE_2BIT_EVICT: (0.85, 0.95),
        InterventionTier.AGGRESSIVE_EVICT: (0.95, 1.01),
    },
    "conservative": {
        InterventionTier.BASELINE: (0.00, 0.80),
        InterventionTier.QUANTIZE_4BIT: (0.80, 0.90),
        InterventionTier.QUANTIZE_2BIT_EVICT: (0.90, 0.95),
        InterventionTier.AGGRESSIVE_EVICT: (0.95, 1.01),
    },
    "full_regime": {
        InterventionTier.BASELINE: (0.00, 0.65),
        InterventionTier.QUANTIZE_4BIT: (0.65, 0.72),
        InterventionTier.QUANTIZE_2BIT_EVICT: (0.72, 0.732),
        InterventionTier.AGGRESSIVE_EVICT: (0.732, 1.01),
    },
}

def parse_seq_lens(value: str) -> list[int]:
    return [int(x.strip()) for x in value.split(",") if x.strip()]

def flush() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()

def cuda_peak_bytes() -> int:
    return torch.cuda.max_memory_allocated()

def cuda_allocated_bytes() -> int:
    return torch.cuda.memory_allocated()

def cache_seq_len(past_kv: Any) -> int:
    if hasattr(past_kv, "get_seq_length"):
        return int(past_kv.get_seq_length())
    return int(past_kv[0][0].shape[-2])

def shrink_to_budget(controller: AdaKVController, past_kv: Any, budget: int) -> Any:
    cur_len = cache_seq_len(past_kv)
    if cur_len <= budget:
        return past_kv
    indices = list(range(4, cur_len - budget + 4))
    return controller._drop_indices_from_cache(past_kv, indices)

class H2OEvictionState:

    _BIG = 1e30

    def __init__(self, budget: int, protect_recent: int = 4, protect_prompt: int = 4):
        self.budget = budget
        self.protect_recent = protect_recent
        self.protect_prompt = protect_prompt
        self._scores: Optional[torch.Tensor] = None

    def reset(self) -> None:
        self._scores = None

    def _ensure_scores(self, kv_len: int, device: torch.device) -> None:
        if self._scores is None:
            self._scores = torch.zeros(kv_len, device=device, dtype=torch.float32)
        elif self._scores.shape[0] < kv_len:
            pad = torch.zeros(kv_len - self._scores.shape[0], device=device, dtype=torch.float32)
            self._scores = torch.cat([self._scores, pad])

    def accumulate(self, attn_tuple: tuple, kv_len: int) -> None:
        device = attn_tuple[0].device
        self._ensure_scores(kv_len, device)
        for layer_attn in attn_tuple:

            self._scores[:kv_len].add_(layer_attn[0].sum(dim=(0, 1)).to(torch.float32))

    def accumulate_proxy(self, past_kv: Any) -> None:
        kv_len = cache_seq_len(past_kv)

        device = None
        if hasattr(past_kv, "layers"):
            for layer in past_kv.layers:
                if getattr(layer, "is_initialized", False) and layer.keys is not None:
                    device = layer.keys.device
                    break
        elif len(past_kv) > 0:
            device = past_kv[0][0].device
        if device is None:
            return
        self._ensure_scores(kv_len, device)
        proxy = torch.linspace(0.25, 1.0, kv_len, device=device, dtype=torch.float32)
        proxy.div_(proxy.sum().clamp(min=1e-8))
        self._scores[:kv_len].add_(proxy)

    def evict_to_budget(self, past_kv: Any) -> Any:
        cur_len = cache_seq_len(past_kv)
        if cur_len <= self.budget or self._scores is None:
            return past_kv

        n_to_evict = cur_len - self.budget
        scores = self._scores[:cur_len]

        evict_scores = scores.clone()
        evict_scores[: self.protect_prompt] = self._BIG
        evict_scores[max(0, cur_len - self.protect_recent) :] = self._BIG

        n_eligible = int((evict_scores < self._BIG).sum())
        k = min(n_to_evict, n_eligible)
        if k <= 0:
            return past_kv

        _, evict_idx = torch.topk(evict_scores, k=k, largest=False)
        evict_list = sorted(evict_idx.tolist())

        keep_mask = torch.ones(cur_len, dtype=torch.bool, device=scores.device)
        keep_mask[evict_list] = False
        self._scores = scores[keep_mask]

        return AdaKVController._drop_indices_from_cache(past_kv, evict_list)

def prefill_attention_proxy(past_kv: Any) -> torch.Tensor:
    seq_len = cache_seq_len(past_kv)
    device = None
    if hasattr(past_kv, "layers"):
        for layer in past_kv.layers:
            if getattr(layer, "is_initialized", False) and layer.keys is not None:
                device = layer.keys.device
                break
    else:
        device = past_kv[0][0].device
    weights = torch.linspace(0.25, 1.0, seq_len, device=device, dtype=torch.float32)
    weights = weights / weights.sum().clamp(min=1e-8)
    return weights.view(1, 1, seq_len)

def make_kv_quantizer(bits: int):
    qmax = (1 << (bits - 1)) - 1
    qmin = -(1 << (bits - 1))

    def quantize_kv(past_kv: Any) -> Any:
        layers = getattr(past_kv, "layers", None)
        if layers is None:
            return past_kv
        for layer in layers:
            if not getattr(layer, "is_initialized", False) or layer.keys is None:
                continue
            k = layer.keys
            v = layer.values

            k_scale = k.abs().amax(dim=(-1, -2), keepdim=True).clamp(min=1e-8) / qmax
            v_scale = v.abs().amax(dim=(-1, -2), keepdim=True).clamp(min=1e-8) / qmax
            layer.keys = (k / k_scale).round().clamp(qmin, qmax) * k_scale
            layer.values = (v / v_scale).round().clamp(qmin, qmax) * v_scale
        return past_kv

    return quantize_kv

QUANTIZE_4BIT = make_kv_quantizer(bits=4)
QUANTIZE_2BIT = make_kv_quantizer(bits=2)
QUANTIZE_8BIT = make_kv_quantizer(bits=8)

def make_kivi_quantizer(bits: int = 2, fp_recent: int = 32):
    qmax = (1 << (bits - 1)) - 1
    qmin = -(1 << (bits - 1))

    def kivi_quantize(past_kv: Any) -> Any:
        layers = getattr(past_kv, "layers", None)
        if layers is None:
            return past_kv
        for layer in layers:
            if not getattr(layer, "is_initialized", False) or layer.keys is None:
                continue
            k = layer.keys
            v = layer.values
            seq = k.shape[-2]

            n_hist = max(0, seq - fp_recent)
            if n_hist == 0:
                continue

            k_hist = k[:, :, :n_hist, :]
            v_hist = v[:, :, :n_hist, :]

            k_scale = k_hist.abs().amax(dim=-2, keepdim=True).clamp(min=1e-8) / qmax
            k_q = (k_hist / k_scale).round().clamp(qmin, qmax) * k_scale

            v_scale = v_hist.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / qmax
            v_q = (v_hist / v_scale).round().clamp(qmin, qmax) * v_scale

            layer.keys = torch.cat([k_q, k[:, :, n_hist:, :]], dim=-2)
            layer.values = torch.cat([v_q, v[:, :, n_hist:, :]], dim=-2)
        return past_kv

    return kivi_quantize

KIVI_2BIT = make_kivi_quantizer(bits=2, fp_recent=32)

def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))
    print(f"saved {path}")

def build_controller(method: str, args: argparse.Namespace) -> tuple[AdaKVController | None, PressurePolicy | None]:
    base = dict(
        poll_every_n_tokens=args.poll_every,
        ema_alpha=args.ema_alpha,
        attention_window_k=args.attention_window,
        protect_recent_n=args.protect_recent,
        protect_prompt_n=args.protect_prompt,
        memory_budget_bytes=args.mem_cap_bytes,
        device="cuda",
    )
    if method == "b1_vanilla":
        return None, None
    if method == "b2_kivi2":

        return AdaKVController(ControllerConfig(evict_fraction=0.0, quantize_4bit_fn=KIVI_2BIT, **base)), None
    if method == "b3_h2o":

        return AdaKVController(ControllerConfig(evict_fraction=0.0, **base)), None
    if method == "a1_quant_only":
        return AdaKVController(ControllerConfig(evict_fraction=0.0, quantize_4bit_fn=QUANTIZE_4BIT, quantize_2bit_fn=QUANTIZE_2BIT, **base)), None
    if method == "a2_evict_only":
        return AdaKVController(ControllerConfig(evict_fraction=args.evict_fraction, **base)), None
    if method == "a3_full_adakv":
        return AdaKVController(ControllerConfig(evict_fraction=args.evict_fraction, quantize_4bit_fn=QUANTIZE_4BIT, quantize_2bit_fn=QUANTIZE_2BIT, **base)), None
    forced_stage_configs = {
        "s0_stage_baseline": (InterventionTier.BASELINE, {}),
        "s1_stage_4bit": (InterventionTier.QUANTIZE_4BIT, {"quantize_4bit_fn": QUANTIZE_4BIT}),
        "s2_stage_2bit": (
            InterventionTier.QUANTIZE_2BIT_EVICT,
            {"quantize_2bit_fn": QUANTIZE_2BIT, "evict_fraction": args.evict_fraction},
        ),
        "s3_stage_aggressive": (
            InterventionTier.AGGRESSIVE_EVICT,
            {"quantize_2bit_fn": QUANTIZE_2BIT, "evict_fraction": args.evict_fraction},
        ),
    }
    if method in forced_stage_configs:
        tier, overrides = forced_stage_configs[method]
        cfg = {"evict_fraction": 0.0, **base, **overrides}
        controller = AdaKVController(ControllerConfig(**cfg))
        policy = PressurePolicy(thresholds={tier: (0.0, 1.01)})
        controller.policy = policy
        return controller, policy
    for label, thresholds in THRESHOLD_CONFIGS.items():
        if method == f"a4_threshold_{label}":
            controller = AdaKVController(
                ControllerConfig(
                    evict_fraction=args.evict_fraction,
                    quantize_4bit_fn=QUANTIZE_4BIT,
                    quantize_2bit_fn=QUANTIZE_2BIT,
                    **base,
                )
            )
            policy = PressurePolicy(thresholds=thresholds)
            controller.policy = policy
            return controller, policy
    raise ValueError(f"unknown method: {method}")

def uses_adakv_eviction(method: str) -> bool:
    return method in {
        "a2_evict_only",
        "a3_full_adakv",
        "a4_threshold_aggressive",
        "a4_threshold_default",
        "a4_threshold_conservative",
        "a4_threshold_full_regime",
        "s1_stage_4bit",
        "s2_stage_2bit",
        "s3_stage_aggressive",
    }

def run_method(
    method: str,
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    args: argparse.Namespace,
) -> dict[str, Any]:
    controller, policy = build_controller(method, args)
    is_h2o = method == "b3_h2o"
    h2o_state = H2OEvictionState(args.h2o_budget, args.protect_recent, args.protect_prompt) if is_h2o else None
    out = {
        "method": method,
        "model": args.model,
        "device": "cuda",
        "gpu": torch.cuda.get_device_name(0),
        "mem_cap_gb": round(args.mem_cap_bytes / 1024**3, 3),
        "seq_lens": args.seq_lens,
        "max_new_tokens": args.max_new_tokens,
        "stability": [],
        "throughput": [],
        "perplexity": {},
        "events": [],
        "pressure_history": [],
        "controller_diagnostics": [],
    }
    if policy is not None:
        out["thresholds"] = {tier.name: list(bounds) for tier, bounds in policy.thresholds.items()}

    for seq_len in args.seq_lens:
        flush()
        if controller is not None:
            controller.reset()
        if h2o_state is not None:
            h2o_state.reset()
        inputs = tokenizer(
            "word " * seq_len,
            return_tensors="pt",
            truncation=True,
            max_length=seq_len,
        ).to("cuda")
        prompt_ids = inputs["input_ids"]
        past_kv = None
        n_toks = 0
        try:
            sync()
            t0 = time.perf_counter()
            for i in range(0, prompt_ids.shape[-1], args.prefill_chunk):
                with torch.no_grad():
                    outputs = model(
                        input_ids=prompt_ids[:, i : i + args.prefill_chunk],
                        past_key_values=past_kv,
                        use_cache=True,
                        output_attentions=False,
                    )
                past_kv = outputs.past_key_values
                if is_h2o:

                    h2o_state.accumulate_proxy(past_kv)
                    past_kv = h2o_state.evict_to_budget(past_kv)
                elif args.adakv_prefill_control and controller is not None and uses_adakv_eviction(method):
                    past_kv = controller.step(
                        past_key_values=past_kv,
                        attention_weights=prefill_attention_proxy(past_kv),
                    )

            input_ids = prompt_ids[:, -1:]
            controller_step_time_s = 0.0
            for _ in range(args.max_new_tokens):
                with torch.no_grad():
                    outputs = model(
                        input_ids=input_ids,
                        past_key_values=past_kv,
                        use_cache=True,
                        output_attentions=is_h2o or (controller is not None),
                    )
                past_kv = outputs.past_key_values
                if is_h2o:
                    h2o_state.accumulate(outputs.attentions, cache_seq_len(past_kv))
                    _ct0 = time.perf_counter()
                    past_kv = h2o_state.evict_to_budget(past_kv)
                    controller_step_time_s += time.perf_counter() - _ct0
                elif controller is not None:
                    attn = outputs.attentions[-1]
                    if attn.dim() == 4:
                        attn = attn.sum(dim=2)
                    _ct0 = time.perf_counter()
                    past_kv = controller.step(past_key_values=past_kv, attention_weights=attn)
                    controller_step_time_s += time.perf_counter() - _ct0

                input_ids = outputs.logits[:, -1, :].argmax(-1, keepdim=True)
                n_toks += 1
                if input_ids.item() == tokenizer.eos_token_id:
                    break

            sync()
            elapsed = time.perf_counter() - t0
            peak_gb = cuda_peak_bytes() / 1024**3
            allocated_gb = cuda_allocated_bytes() / 1024**3
            over_cap = cuda_peak_bytes() > args.mem_cap_bytes
            status = "OOM_equivalent" if over_cap else "OK"
            ctrl_overhead_ms_per_tok = round(controller_step_time_s / max(n_toks, 1) * 1000, 3)
            out["stability"].append({"seq_len": seq_len, "status": status, "peak_mem_gb": round(peak_gb, 3)})
            out["throughput"].append(
                {
                    "seq_len": seq_len,
                    "status": status,
                    "ttft_s": round(elapsed, 4),
                    "tok_per_s": round(n_toks / elapsed, 3) if elapsed else None,
                    "peak_mem_gb": round(peak_gb, 3),
                    "allocated_mem_gb": round(allocated_gb, 3),
                    "controller_overhead_ms_per_tok": ctrl_overhead_ms_per_tok,
                }
            )
            if controller is not None:
                out["controller_diagnostics"].append(
                    {
                        "seq_len": seq_len,
                        "events": controller.events,
                        "pressure_history": [
                            {
                                "token_index": snap.token_index,
                                "raw_pressure": snap.raw_pressure,
                                "smoothed_pressure": snap.smoothed_pressure,
                                "free_gb": snap.free / 1024**3,
                                "total_gb": snap.total / 1024**3,
                            }
                            for snap in controller.pressure_history
                        ],
                    }
                )
            print(f"{method} seq_len={seq_len}: {status}, peak={peak_gb:.2f} GiB, {n_toks / elapsed:.2f} tok/s")
            del outputs, inputs, prompt_ids, past_kv
            if over_cap:
                break
        except torch.cuda.OutOfMemoryError as exc:
            out["stability"].append({"seq_len": seq_len, "status": "OOM", "peak_mem_gb": round(cuda_peak_bytes() / 1024**3, 3)})
            out["throughput"].append({"seq_len": seq_len, "status": "OOM", "error": str(exc)})
            if controller is not None:
                out["controller_diagnostics"].append(
                    {
                        "seq_len": seq_len,
                        "status": "OOM",
                        "events": controller.events,
                        "pressure_history": [
                            {
                                "token_index": snap.token_index,
                                "raw_pressure": snap.raw_pressure,
                                "smoothed_pressure": snap.smoothed_pressure,
                                "free_gb": snap.free / 1024**3,
                                "total_gb": snap.total / 1024**3,
                            }
                            for snap in controller.pressure_history
                        ],
                    }
                )
            print(f"{method} seq_len={seq_len}: CUDA OOM")
            break
        finally:
            flush()

    if controller is not None:
        out["events"] = controller.events
        out["pressure_history"] = [
            {
                "token_index": snap.token_index,
                "raw_pressure": snap.raw_pressure,
                "smoothed_pressure": snap.smoothed_pressure,
                "free_gb": snap.free / 1024**3,
                "total_gb": snap.total / 1024**3,
            }
            for snap in controller.pressure_history
        ]

    run_perplexity(method, model, tokenizer, args, out)
    return out

def run_perplexity(
    method: str,
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    args: argparse.Namespace,
    out: dict[str, Any],
) -> None:
    if args.ppl_samples <= 0:
        out["perplexity"] = {"mean_perplexity": None, "windows": []}
        return
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    tokens = tokenizer("\n\n".join(dataset["text"]), return_tensors="pt").input_ids[0]
    windows = []
    n = 0
    for start in range(args.ppl_stride, tokens.shape[0] - args.ppl_stride, args.ppl_stride):
        if n >= args.ppl_samples:
            break
        ctx_ids = tokens[max(0, start - args.ppl_ctx) : start].unsqueeze(0).to("cuda")
        tgt_ids = tokens[start : start + args.ppl_stride].unsqueeze(0).to("cuda")
        input_ids = torch.cat([ctx_ids, tgt_ids], dim=-1)
        labels = torch.full_like(input_ids, -100)
        labels[:, -tgt_ids.shape[-1] :] = tgt_ids
        try:
            with torch.no_grad():
                loss = model(input_ids=input_ids, labels=labels, use_cache=False).loss.item()
            sync()
            windows.append({"position": start, "ctx_len": ctx_ids.shape[-1], "nll": round(loss, 6), "perplexity": round(math.exp(loss), 4)})
            n += 1
        except torch.cuda.OutOfMemoryError:
            windows.append({"position": start, "status": "OOM"})
            break
        finally:
            del ctx_ids, tgt_ids, input_ids, labels
            flush()
    valid = [w["perplexity"] for w in windows if "perplexity" in w]
    out["perplexity"] = {
        "mean_perplexity": round(sum(valid) / len(valid), 4) if valid else None,
        "windows": windows,
    }

def main() -> None:
    parser = argparse.ArgumentParser(description="Run CUDA AdaKV benchmark pipeline.")
    parser.add_argument("--model", default="mistralai/Mistral-7B-Instruct-v0.3")
    parser.add_argument("--results-dir", default="results_cuda")
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--seq-lens", type=parse_seq_lens, default=parse_seq_lens("1024,2048,3072,4096"))
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--prefill-chunk", type=int, default=512)
    parser.add_argument("--adakv-prefill-control", action="store_true")
    parser.add_argument("--mem-cap-gb", type=float, default=18.0)
    parser.add_argument("--poll-every", type=int, default=4)
    parser.add_argument("--ema-alpha", type=float, default=0.35)
    parser.add_argument("--evict-fraction", type=float, default=0.20)
    parser.add_argument("--attention-window", type=int, default=16)
    parser.add_argument("--protect-recent", type=int, default=16)
    parser.add_argument("--protect-prompt", type=int, default=4)
    parser.add_argument("--h2o-budget", type=int, default=4096)
    parser.add_argument("--ppl-ctx", type=int, default=1024)
    parser.add_argument("--ppl-stride", type=int, default=256)
    parser.add_argument("--ppl-samples", type=int, default=3)
    args = parser.parse_args()
    args.mem_cap_bytes = int(args.mem_cap_gb * 1024**3)
    args.methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark pipeline.")
    torch.cuda.set_device(0)
    total = torch.cuda.get_device_properties(0).total_memory
    if args.mem_cap_bytes < total:
        torch.cuda.set_per_process_memory_fraction(args.mem_cap_bytes / total, 0)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
    ).to("cuda")
    model.eval()

    results_dir = Path(args.results_dir)
    for method in args.methods:
        result = run_method(method, model, tokenizer, args)
        save_json(results_dir / f"{method}.json", result)

    sweep = []
    for path in sorted(results_dir.glob("a4_threshold_*.json")):
        data = json.loads(path.read_text())
        if not isinstance(data, dict) or "stability" not in data:
            continue
        ok = [row["seq_len"] for row in data["stability"] if row.get("status") == "OK"]
        sweep.append(
            {
                "threshold_config": data["method"].replace("a4_threshold_", ""),
                "max_ok_len": max(ok) if ok else None,
                "mean_perplexity": data["perplexity"].get("mean_perplexity"),
                "thresholds": data.get("thresholds", {}),
            }
        )
    if sweep:
        save_json(results_dir / "a4_threshold_sweep.json", sweep)

if __name__ == "__main__":
    main()
