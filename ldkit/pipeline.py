"""End-to-end run: load -> baseline -> distil each layer -> evaluate every sweep entry -> results.json + report."""
import json
import os
import platform
import time

import torch

from . import data as datamod
from .adapters import HybridController, sanity_forward, text_cfg
from .distill import distill_layer
from .evaluate import cache_bytes, compare_stream, latency_ms
from .modelio import load_model


def run(cfg, log=print):
    out = cfg["output"]["dir"]
    os.makedirs(out, exist_ok=True)
    model, device = load_model(cfg["model"])
    ctrl = HybridController(model, cfg["model"]["layers_path"], cfg["model"]["attn_attr"])
    vocab, d = text_cfg(model).vocab_size, cfg["distill"]
    train, ev = datamod.build(cfg, vocab, max(d["seq_len"], cfg["eval"]["seq_len"]))
    train = train[:, :d["seq_len"]]
    ev = ev[:, :cfg["eval"]["seq_len"]]
    bs = cfg["eval"]["batch_size"]
    log("model=%s layers=%d device=%s params=%.1fM" % (cfg["model"]["name"], ctrl.n_layers, device,
                                                          sum(p.numel() for p in model.parameters()) / 1e6))
    base = compare_stream(model, ctrl, {}, ev, bs, device)
    base_lat = {str(L): latency_ms(model, device, vocab, L) for L in cfg["eval"]["latency_lens"]}
    entries = [[l] for l in cfg["sweep"]["layers"]] + [list(c) for c in cfg["sweep"]["combos"]]
    need = sorted({l for e in entries for l in e})
    for l in need:
        ctrl.check_index(l)
    students, dstats = {}, {}
    for l in need:
        log("distilling layer %d" % l)
        students[l], dstats[l] = distill_layer(model, ctrl, l, train, cfg["student"], d, device, log)
    results = []
    for e in entries:
        sub = {l: students[l] for l in e}
        m = compare_stream(model, ctrl, sub, ev, bs, device)  # swaps students in itself; teacher pass is un-swapped
        with ctrl.use(sub):
            ok, shape = sanity_forward(model, ev[:1].to(device))
            lat = {str(L): latency_ms(model, device, vocab, L) for L in cfg["eval"]["latency_lens"]}
            sb = sum(students[l].state_bytes() for l in e) // len(e)
            mem = {str(L): cache_bytes(model, ctrl, e, L, sb) for L in cfg["eval"]["latency_lens"]}
        results.append({"layers": e, "finite": ok, **m, "latency_ms": lat, "cache_bytes": mem,
                        "distill": {str(l): {k: v for k, v in dstats[l].items() if k != "history"} for l in e}})
        log("  convert %s: ppl %.3f (teacher %.3f) top1-agree %.3f" % (e, m["ppl"], base["ppl"], m["top1_agree"]))
    # converted-model sanity: restore must give back the teacher exactly
    back = compare_stream(model, ctrl, {}, ev, bs, device)
    restored = abs(back["ppl"] - base["ppl"]) < 1e-6
    base_mem = {str(L): cache_bytes(model, ctrl, [], L, 0) for L in cfg["eval"]["latency_lens"]}
    res = {"config": cfg, "env": {"torch": torch.__version__, "python": platform.python_version(), "device": device,
                                  "time": time.strftime("%Y-%m-%d %H:%M:%S")},
           "model": {"name": cfg["model"]["name"], "layers": ctrl.n_layers, "hidden": text_cfg(model).hidden_size},
           "baseline": {**base, "latency_ms": base_lat, "cache_bytes": base_mem}, "results": results,
           "curves": {str(l): dstats[l]["history"] for l in need}, "restore_exact": restored}
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    from .report import write_report
    write_report(res, os.path.join(out, "report.html"))
    log("wrote %s/results.json and report.html" % out)
    return res
