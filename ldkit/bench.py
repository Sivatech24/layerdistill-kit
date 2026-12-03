"""`ldkit bench`: measured prefill and decode speed and peak accelerator memory of the teacher and the hybrid, next to the analytic
KV-cache / recurrent-state sizes.

What it can and cannot show, so the numbers are read correctly:
  * decode memory: each converted layer swaps a KV cache that grows with the context for a fixed-size state, so converting k of L layers
    can remove at most k/L of the cache. Two converted layers of a 28-layer model is under 8%.
  * speed: the converted layers run in pure PyTorch here. Decoding one token is cheap, but prefill uses a chunked scan that is often
    SLOWER than fused attention on short and medium contexts. The command reports what it measures; it does not assume a gain.
"""
import contextlib
import json
import os
import statistics
import time

import torch

from . import backends
from .errors import LDKitError
from .evaluate import cache_bytes
from . import compare
from .adapters import text_cfg


def _peak(device):
    m = getattr(torch, backends.torch_type(device), None)
    if m is not None and hasattr(m, "max_memory_allocated") and backends.torch_type(device) in ("cuda", "xpu"):
        return m, True
    return None, False


def _reset_peak(device):
    m, ok = _peak(device)
    if ok:
        backends.empty_cache(device)
        m.reset_peak_memory_stats(device)
        return m.memory_allocated(device)
    return None


def _peak_delta(device, base):
    m, ok = _peak(device)
    return None if not ok or base is None else (m.max_memory_allocated(device) - base) / 2 ** 20


@torch.no_grad()
def measure(model, ctrl, studs, device, ids, decode_tokens, reps):
    """One variant (studs=None: teacher) at one prompt length. Returns prefill ms (mean, std), decode ms/token, peak MiB."""
    ctx = compare.hybrid(ctrl, studs) if studs else contextlib.nullcontext()
    with ctx:
        pre = []
        base = None
        for r in range(reps):
            if r == reps - 1:
                base = _reset_peak(device)           # peak memory of the last rep: prefill + decode, above what was resident before
            if ctrl is not None:
                ctrl.reset_states()
            backends.synchronize(device)
            t = time.perf_counter()
            out = compare._fwd(model, input_ids=ids, use_cache=True, logits_to_keep=1)
            backends.synchronize(device)
            pre.append((time.perf_counter() - t) * 1000)
            if r < reps - 1:
                del out
        pkv = out.past_key_values
        nxt = out.logits[0, -1].argmax().view(1, 1)
        peak_prefill = _peak_delta(device, base)
        backends.synchronize(device)
        t = time.perf_counter()
        for _ in range(decode_tokens):
            out = compare._fwd(model, input_ids=nxt, past_key_values=pkv, use_cache=True, logits_to_keep=1)
            pkv = out.past_key_values
            nxt = out.logits[0, -1].argmax().view(1, 1)
        backends.synchronize(device)
        dec = (time.perf_counter() - t) / max(1, decode_tokens) * 1000
        peak = _peak_delta(device, base)
    del out, pkv
    return {"prefill_ms": statistics.mean(pre), "prefill_std": statistics.pstdev(pre) if len(pre) > 1 else 0.0, "decode_ms_per_token": dec,
            "peak_prefill_mib": peak_prefill, "peak_total_mib": peak}


def run_bench_core(model, ctrl, studs, device, lengths, decode_tokens=32, reps=3, out=print):
    if 0 in studs:
        raise LDKitError("bench needs layer 0 to stay attention (cached decoding)", hint="Use --layers with the other converted layers.")
    vocab = text_cfg(model).vocab_size
    maxlen = getattr(text_cfg(model), "max_position_embeddings", None)
    state_bytes = int(sum(s.state_bytes() for s in studs.values()) / max(1, len(studs))) if hasattr(next(iter(studs.values())), "state_bytes") else 0
    g = torch.Generator().manual_seed(0)
    # warm-up so first-call kernel and allocator start-up do not land in the first measurement
    wid = torch.randint(0, vocab, (1, 32), generator=g).to(device)
    for label, sub in (("teacher", None), ("hybrid", studs)):
        measure(model, ctrl, sub, device, wid, 2, 1)
    rows = []
    for n in lengths:
        if maxlen and n > maxlen:
            out("skip length %d: above the model's max_position_embeddings (%d)" % (n, maxlen))
            continue
        ids = torch.randint(0, vocab, (1, n), generator=g).to(device)
        row = {"length": n,
               "kv_teacher_mib": cache_bytes(model, ctrl, [], n, 0) / 2 ** 20,
               "kv_hybrid_mib": cache_bytes(model, ctrl, sorted(studs), n, state_bytes) / 2 ** 20}
        row["analytic_saving_pct"] = 100 * (1 - row["kv_hybrid_mib"] / row["kv_teacher_mib"])
        for label, sub in (("teacher", None), ("hybrid", studs)):
            try:
                row[label] = measure(model, ctrl, sub, device, ids, decode_tokens, reps)
            except backends.oom_types():
                backends.empty_cache(device)
                row[label] = {"error": "out of memory"}
        rows.append(row)
        t, h = row["teacher"], row["hybrid"]
        if "error" in t or "error" in h:
            out("length %5d  %s" % (n, "teacher OOM" if "error" in t else "hybrid OOM"))
            continue
        mem = lambda d: "n/a" if d["peak_total_mib"] is None else "%.0f MiB" % d["peak_total_mib"]
        out("length %5d | prefill ms  teacher %.0f  hybrid %.0f | decode ms/token  teacher %.1f  hybrid %.1f | peak mem  teacher %s  hybrid %s | analytic cache  teacher %.1f MiB  hybrid %.1f MiB (-%.1f%%)"
            % (n, t["prefill_ms"], h["prefill_ms"], t["decode_ms_per_token"], h["decode_ms_per_token"], mem(t), mem(h),
               row["kv_teacher_mib"], row["kv_hybrid_mib"], row["analytic_saving_pct"]))
    n_layers, k = ctrl.n_layers, len(studs)
    out("\nconverted %d of %d layers: the most the KV cache can shrink is %.1f%%. Peak memory also includes weights' activations, so measured savings are smaller."
        % (k, n_layers, 100.0 * k / n_layers))
    return {"converted": sorted(studs), "n_layers": n_layers, "decode_tokens": decode_tokens, "reps": reps, "rows": rows,
            "device": str(device), "state_bytes_per_layer": state_bytes}


def run_bench(sess, lengths, decode_tokens=32, reps=3, which="best", layers=None, out=print):
    cfg, model, ctrl, studs, dev = compare.load_pair(sess, which, layers)
    res = run_bench_core(model, ctrl, studs, dev, lengths, decode_tokens, reps, out)
    res.update(session=sess.path, weights=which, model=str(cfg["model"]["name"]), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    d = os.path.join(sess.path, "bench")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "bench-%s.json" % time.strftime("%Y%m%d-%H%M%S"))
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    out("saved %s" % path)
    return res
