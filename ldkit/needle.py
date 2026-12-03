"""`ldkit needle`: needle-in-a-haystack recall for the teacher and the hybrid on identical prompts.

A short fact ("The secret code for <name> is <5 digits>.") is hidden at a chosen depth inside filler text of a chosen token length, and the
model must complete "...the secret code for <name> is". Exact-match on the digits. Dependency-free and deterministic for a seed.
This follows the retrieval task of NVIDIA's RULER (Apache-2.0, https://github.com/NVIDIA/RULER) in a form small enough to run on one
8 GB GPU; for the full multi-task suite use RULER itself.
Read it carefully: if the TEACHER scores below about 80% at a length, that length says nothing about the hybrid.
"""
import json
import os
import random
import time

import torch

from . import compare
from .adapters import text_cfg
from .errors import LDKitError

FILLER = [
    "The weather report said it would be sunny with light winds across the region.",
    "The library opens at nine in the morning and closes at six in the evening.",
    "A small boat drifted slowly along the river while the sun went down.",
    "The committee reviewed the budget and agreed to meet again next week.",
    "Fresh bread was cooling on the kitchen table when the guests arrived.",
    "The train from the city arrives at the station every thirty minutes.",
    "Children played in the garden while their parents talked on the porch.",
    "The museum added a new gallery with paintings from the nineteenth century.",
    "Heavy rain fell overnight and the streets were quiet in the morning.",
    "The old clock in the tower has kept good time for more than a hundred years.",
    "Farmers in the valley expect a good harvest if the autumn stays dry.",
    "The engineer checked the bridge and wrote a short report about the cables.",
    "Visitors can walk along the coast path and see the lighthouse at the end.",
    "A quiet market opens every Saturday near the fountain in the main square.",
    "The teacher handed back the essays and asked everyone to read the comments.",
    "Snow covered the hills, and the road to the village was closed for a day.",
]
NAMES = ["amber", "falcon", "harbor", "violet", "granite", "meadow", "copper", "willow", "ember", "lantern", "cobalt", "juniper"]


def build_prompt(tok, n_tokens, depth, rng, chat=False):
    """-> (ids, key, value). Total length is n_tokens up to a few tokens (the question and the needle are never cut)."""
    key, value = rng.choice(NAMES), str(rng.randint(10000, 99999))
    needle = compare.encode(tok, " The secret code for %s is %s. " % (key, value), False)
    question = compare.encode(tok, "\n\nQuestion: What is the secret code for %s?\nAnswer: The secret code for %s is" % (key, key), False)
    budget = n_tokens - len(needle) - len(question)
    if budget < 8:
        raise LDKitError("length %d is too short for the needle and the question" % n_tokens, hint="Use --lengths of at least 128.")
    pieces = [compare.encode(tok, s + " ", False) for s in FILLER]
    fill = []
    while len(fill) < budget:
        fill += rng.choice(pieces)
    fill = fill[:budget]
    pos = int(depth * budget)
    return fill[:pos] + needle + fill[pos:] + question, key, value


def run_needle_core(model, ctrl, studs, tok, device, lengths, depths, samples, seed=0, max_new=8, out=print):
    eos = compare.eos_ids(model, tok)
    maxlen = getattr(text_cfg(model), "max_position_embeddings", None)
    cells = []
    for n in lengths:
        if maxlen and n > maxlen:
            out("skip length %d: above the model's max_position_embeddings (%d)" % (n, maxlen))
            continue
        for d in depths:
            ok_t = ok_h = 0
            for s in range(samples):
                rng = random.Random((seed, n, d, s).__hash__() & 0xFFFFFFFF)
                ids, key, value = build_prompt(tok, n, d, rng)
                x = torch.tensor([ids], device=device)
                a = tok.decode(compare.generate(model, x, max_new, eos))
                with compare.hybrid(ctrl, studs):
                    b = tok.decode(compare.generate(model, x, max_new, eos, ctrl))
                ok_t += value in a.replace(" ", "")
                ok_h += value in b.replace(" ", "")
            cells.append({"length": n, "depth": d, "samples": samples, "teacher": ok_t / samples, "hybrid": ok_h / samples})
            out("length %5d depth %.2f | teacher %3.0f%%  hybrid %3.0f%%" % (n, d, 100 * ok_t / samples, 100 * ok_h / samples))
    summary = []
    for n in sorted({c["length"] for c in cells}):
        cs = [c for c in cells if c["length"] == n]
        t, h = sum(c["teacher"] for c in cs) / len(cs), sum(c["hybrid"] for c in cs) / len(cs)
        summary.append({"length": n, "teacher": t, "hybrid": h, "preservation": (h / t) if t > 0 else None,
                        "teacher_reliable": t >= 0.8, "samples": sum(c["samples"] for c in cs)})
    out("\n== recall by length (mean over depths) ==")
    for s in summary:
        pres = "n/a" if s["preservation"] is None else "%.0f%%" % (100 * s["preservation"])
        out("  length %5d  teacher %3.0f%%  hybrid %3.0f%%  preservation %s  (%d prompts)%s" % (
            s["length"], 100 * s["teacher"], 100 * s["hybrid"], pres, s["samples"],
            "" if s["teacher_reliable"] else "   <- teacher below 80%: not informative"))
    return {"cells": cells, "summary": summary, "converted": sorted(studs), "seed": seed}


def run_needle(sess, lengths, depths, samples, which="best", layers=None, seed=0, out=print):
    cfg, model, ctrl, studs, dev = compare.load_pair(sess, which, layers)
    tok = compare.load_tokenizer(cfg)
    res = run_needle_core(model, ctrl, studs, tok, dev, lengths, depths, samples, seed, out=out)
    res.update(session=sess.path, weights=which, model=str(cfg["model"]["name"]), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    d = os.path.join(sess.path, "needle")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "needle-%s.json" % time.strftime("%Y%m%d-%H%M%S"))
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    out("saved %s" % path)
    return res
