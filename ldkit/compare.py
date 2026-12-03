"""`ldkit compare`: run the teacher and the converted (hybrid) model on the SAME prompts, under the SAME greedy decoding, and measure
how closely the hybrid follows the teacher.

Two kinds of evidence, because free-running text alone misleads (after the first different token the two continuations diverge
and every later token differs):
  * free-run: both models generate greedily; we report the first position where they differ and the text side by side;
  * teacher-forced: the hybrid is fed the *teacher's* continuation and we measure, at every position, whether its top-1 token
    agrees, the KL divergence from the teacher's distribution, and how much probability it gives the teacher's tokens.
Generation re-feeds the whole sequence each step (use_cache=False): a swapped-in Mamba layer has no KV cache, so the cached
decoding path would silently feed it one token at a time and produce garbage.
"""
import html
import json
import os
import time

import torch
import torch.nn.functional as F

from .adapters import HybridController, text_cfg
from .errors import LDKitError
from .student import build_student

DEFAULT_PROMPTS = [
    "The capital of France is",
    "Water boils at a temperature of",
    "If a train travels 60 km in 1.5 hours, its average speed is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Photosynthesis is the process by which",
    "The three primary colors of light are",
    "Dear Sir or Madam,\n\nI am writing to complain about",
    # recall probe (the point of attention vs SSM): the answer appears only in the first sentence
    "The secret access code is 4182. " + "The weather report said it would be sunny with light winds across the region. " * 6
    + "To open the vault you must enter the secret access code, which is",
]


class ByteTokenizer:
    """Stand-in for the built-in 'tiny' demo model (vocab 256): one token per byte."""
    eos_token_id = None

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        return bytes(int(i) % 256 for i in ids).decode("utf-8", errors="replace")


def load_tokenizer(cfg):
    m = cfg["model"]
    if str(m["name"]) == "tiny":
        return ByteTokenizer()
    spec = m.get("tokenizer") or m["name"]
    if str(spec).startswith("py:"):
        raise LDKitError("a custom (py:) model needs model.tokenizer set to a tokenizer id or folder",
                         hint="ldkit set <session> model.tokenizer=Qwen/Qwen3-1.7B   (any tokenizer that matches the model)")
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(spec)
    except Exception as e:
        raise LDKitError("cannot load the tokenizer from '%s': %s" % (spec, e), hint="Point model.tokenizer at the model folder or id.")


def encode(tok, text, chat):
    if chat:
        msgs = [{"role": "user", "content": text}]
        try:
            text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        except TypeError:
            text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    return tok.encode(text) if isinstance(tok, ByteTokenizer) else tok(text, add_special_tokens=False)["input_ids"]


def eos_ids(model, tok):
    e = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    ids = set(e if isinstance(e, (list, tuple)) else [e]) if e is not None else set()
    if getattr(tok, "eos_token_id", None) is not None:
        ids.add(tok.eos_token_id)
    return ids


def _logits(model, ids, keep):
    """Logits of the last `keep` positions as (keep, vocab) float32."""
    try:
        return model(input_ids=ids, use_cache=False, logits_to_keep=keep).logits[0, -keep:].float()
    except TypeError:
        return model(input_ids=ids, use_cache=False).logits[0, -keep:].float()


@torch.no_grad()
def greedy(model, ids, n_new, eos):
    out, cur = [], ids
    for _ in range(n_new):
        nxt = int(_logits(model, cur, 1)[-1].argmax())
        out.append(nxt)
        if nxt in eos:
            break
        cur = torch.cat([cur, torch.tensor([[nxt]], device=cur.device)], 1)
    return out


def _fwd(model, **kw):
    try:
        return model(**kw)
    except TypeError:
        kw.pop("logits_to_keep", None)
        return model(**kw)


def hybrid(ctrl, students):
    """Context manager: swap the students in. Uses recurrent-state decoding unless layer 0 is converted (the KV cache
    bookkeeping of the Hugging Face models reads layer 0's cache, so a converted layer 0 needs the slow full-recompute path)."""
    return ctrl.use(students, stateful=(0 not in students))


@torch.no_grad()
def greedy_cached(model, ids, n_new, eos, ctrl=None, keep_logits=False):
    """Greedy decoding with a KV cache for the attention layers and a recurrent state for converted layers:
    one token per step, cost independent of how long the context already is."""
    if ctrl is not None:
        if 0 in ctrl.converted() and ctrl.stateful:
            raise LDKitError("cached decoding is not possible when layer 0 is converted", hint="Use the uncached path, or convert other layers.")
        ctrl.reset_states()
    out = _fwd(model, input_ids=ids, use_cache=True, logits_to_keep=1)
    pkv = out.past_key_values
    logits = [out.logits[0, -1].float()]
    gen = [int(logits[-1].argmax())]
    while len(gen) < n_new and gen[-1] not in eos:
        out = _fwd(model, input_ids=torch.tensor([[gen[-1]]], device=ids.device), past_key_values=pkv, use_cache=True, logits_to_keep=1)
        pkv = out.past_key_values
        logits.append(out.logits[0, -1].float())
        gen.append(int(logits[-1].argmax()))
    return (gen, torch.stack(logits)) if keep_logits else gen


def generate(model, ids, n_new, eos, ctrl=None):
    """Greedy generation by the fastest valid path for what is currently installed."""
    if ctrl is not None and ctrl.originals and not ctrl.stateful:
        return greedy(model, ids, n_new, eos)
    return greedy_cached(model, ids, n_new, eos, ctrl)


@torch.no_grad()
def teacher_forced(model, prompt_ids, cont, device):
    """Distributions the model assigns at each position of `cont` when fed the prompt + teacher continuation."""
    full = torch.cat([prompt_ids, torch.tensor([cont], device=device)], 1)
    return F.log_softmax(_logits(model, full[:, :-1], len(cont)), -1)


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def load_pair(sess, which, layers=None):
    from .modelio import load_model
    from .tools import _students
    cfg, sds = _students(sess, which)
    model, dev = load_model(cfg["model"])
    ctrl = HybridController(model, cfg["model"]["layers_path"], cfg["model"]["attn_attr"])
    studs = {}
    for l, sd in sds.items():
        m = build_student(text_cfg(model).hidden_size, cfg["student"]).to(dev)
        m.load_state_dict(sd)
        studs[l] = m.eval()
    if layers:
        missing = [l for l in layers if l not in studs]
        if missing:
            raise LDKitError("layers %s have no trained student in this session (trained: %s)" % (missing, sorted(studs)),
                             hint="Use --layers with the trained layers.")
        studs = {l: studs[l] for l in layers}
    return cfg, model, ctrl, studs, dev


def run_compare(sess, prompts=None, which="best", layers=None, each=False, max_new_tokens=48, chat=False, out=print, cache=False):
    cfg, model, ctrl, studs, dev = load_pair(sess, which, layers)
    tok = load_tokenizer(cfg)
    eos = eos_ids(model, tok)
    prompts = prompts or DEFAULT_PROMPTS
    variants = [("all %s" % sorted(studs), studs)]
    if each and len(studs) > 1:
        variants += [("layer %d only" % l, {l: s}) for l, s in sorted(studs.items())]
    res = {"session": sess.path, "weights": which, "step": sess.read_state().get("step"), "device": dev,
           "model": str(cfg["model"]["name"]), "max_new_tokens": max_new_tokens, "chat_template": chat, "cached_decoding": cache,
           "variants": [v for v, _ in variants], "time": time.strftime("%Y-%m-%d %H:%M:%S"), "prompts": []}
    for pi, text in enumerate(prompts):
        ids = torch.tensor([encode(tok, text, chat)], device=dev)
        t_out = generate(model, ids, max_new_tokens, eos) if cache else greedy(model, ids, max_new_tokens, eos)
        rec = {"prompt": text, "teacher": {"tokens": t_out, "text": tok.decode(t_out)}, "variants": []}
        out("\n[%d/%d] %s" % (pi + 1, len(prompts), text.replace("\n", " ")[:110] + ("..." if len(text) > 110 else "")))
        out("  teacher : %r" % tok.decode(t_out))
        t_lp = teacher_forced(model, ids, t_out, dev) if t_out else None
        for label, sub in variants:
            with (hybrid(ctrl, sub) if cache else ctrl.use(sub)):
                h_out = generate(model, ids, max_new_tokens, eos, ctrl) if cache else greedy(model, ids, max_new_tokens, eos)
                h_lp = teacher_forced(model, ids, t_out, dev) if t_out else None
            d = first_diff(t_out, h_out)
            v = {"label": label, "tokens": h_out, "text": tok.decode(h_out), "first_diff": d,
                 "identical": d is None, "free_agree": sum(x == y for x, y in zip(t_out, h_out)) / max(1, len(t_out))}
            if t_lp is not None:
                tgt = torch.tensor(t_out, device=dev)
                p_t = t_lp.exp()
                v["tf_top1"] = float((h_lp.argmax(-1) == tgt).float().mean())
                v["tf_kl"] = float((p_t * (t_lp - h_lp)).sum(-1).mean())
                v["nll_teacher"] = float(-t_lp.gather(1, tgt[:, None]).mean())
                v["nll_hybrid"] = float(-h_lp.gather(1, tgt[:, None]).mean())
            rec["variants"].append(v)
            tag = "IDENTICAL (%d tokens)" % len(t_out) if v["identical"] else "differs from token %d of %d" % (d, len(t_out))
            out("  %-14s: %r\n  %-14s  %s%s" % (label[:14], v["text"], "", tag, "  | teacher-forced top-1 %.0f%%, KL %.3f" % (
                100 * v["tf_top1"], v["tf_kl"]) if "tf_top1" in v else ""))
        res["prompts"].append(rec)
    res["summary"] = summarize(res)
    out("\n== summary over %d prompts ==" % len(prompts))
    for s in res["summary"]:
        out("  %-16s identical %d/%d | first difference at median token %s | teacher-forced top-1 %.1f%% | KL %.4f | NLL on teacher text: teacher %.3f vs hybrid %.3f"
            % (s["label"][:16], s["identical"], s["n"], s["median_first_diff"], 100 * s["tf_top1"], s["tf_kl"], s["nll_teacher"], s["nll_hybrid"]))
    return res


def summarize(res):
    out = []
    for vi, label in enumerate(res["variants"]):
        vs = [p["variants"][vi] for p in res["prompts"]]
        tf = [v for v in vs if "tf_top1" in v]
        diffs = sorted(v["first_diff"] for v in vs if v["first_diff"] is not None)
        mean = lambda k: sum(v[k] for v in tf) / len(tf) if tf else float("nan")
        out.append({"label": label, "n": len(vs), "identical": sum(v["identical"] for v in vs),
                    "median_first_diff": diffs[len(diffs) // 2] if diffs else None, "tf_top1": mean("tf_top1"), "tf_kl": mean("tf_kl"),
                    "nll_teacher": mean("nll_teacher"), "nll_hybrid": mean("nll_hybrid")})
    return out


# ---- reports -------------------------------------------------------------------------------------------------------------
def _tok_html(tok_ids, ref_ids, tok, first):
    parts = []
    for i, t in enumerate(tok_ids):
        cls = "d0" if (first is not None and i == first) else ("d1" if first is not None and i > first and (i >= len(ref_ids) or ref_ids[i] != t) else "")
        parts.append('<span class="%s">%s</span>' % (cls, html.escape(tok.decode([t]))))
    return "".join(parts)


def write_html(res, path, tok):
    summ = "".join("<tr><td>%s</td><td>%d / %d</td><td>%s</td><td>%.1f%%</td><td>%.4f</td><td>%.3f</td><td>%.3f</td></tr>" % (
        html.escape(s["label"]), s["identical"], s["n"], s["median_first_diff"], 100 * s["tf_top1"], s["tf_kl"], s["nll_teacher"], s["nll_hybrid"])
        for s in res["summary"])
    cards = []
    for p in res["prompts"]:
        t_ids = p["teacher"]["tokens"]
        rows = ['<div class="row"><b>teacher</b><pre>%s</pre></div>' % "".join(html.escape(tok.decode([t])) for t in t_ids)]
        for v in p["variants"]:
            chips = ("identical" if v["identical"] else "first difference at token %s" % v["first_diff"]) + (
                " &middot; teacher-forced top-1 %.0f%% &middot; KL %.3f" % (100 * v["tf_top1"], v["tf_kl"]) if "tf_top1" in v else "")
            rows.append('<div class="row"><b>%s</b><pre>%s</pre><small>%s</small></div>' % (
                html.escape(v["label"]), _tok_html(v["tokens"], t_ids, tok, v["first_diff"]), chips))
        cards.append('<section><h3>Prompt</h3><pre class="p">%s</pre>%s</section>' % (html.escape(p["prompt"]), "".join(rows)))
    doc = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>ldkit compare</title>
<style>:root{color-scheme:light dark}body{font:15px system-ui;max-width:960px;margin:2em auto;padding:0 16px}pre{white-space:pre-wrap;margin:.2em 0;font:13px ui-monospace,monospace}
table{border-collapse:collapse;width:100%%}td,th{border-bottom:1px solid #8884;padding:5px 8px;text-align:right;font-size:13px}td:first-child,th:first-child{text-align:left}
section{border:1px solid #8884;border-radius:8px;padding:6px 14px;margin:14px 0}.p{opacity:.75}.row{margin:8px 0}small{opacity:.7}.d0{background:#f59e0b66;border-radius:3px}.d1{background:#ef444433}</style>
<h1>Teacher vs converted model</h1><p>model <code>%s</code> &middot; session weights <b>%s</b> (step %s) &middot; greedy decoding, %d new tokens max &middot; %s</p>
<table><tr><th>variant</th><th>identical outputs</th><th>median 1st diff (token)</th><th>teacher-forced top-1</th><th>KL</th><th>NLL teacher</th><th>NLL hybrid</th></tr>%s</table>
<p><small>Orange = first token where the converted model differs from the teacher; red = later tokens that differ (they follow a different path, so they are
expected to differ). Teacher-forced numbers feed the hybrid the teacher's own text and are the fairer fidelity measure. A handful of prompts is anecdotal, not a benchmark.</small></p>%s""" % (
        html.escape(res["model"]), res["weights"], res["step"], res["max_new_tokens"], res["time"], summ, "".join(cards))
    with open(path, "w") as f:
        f.write(doc)
    return path


def save(sess, res, tok, html_path=None):
    d = os.path.join(sess.path, "compare")
    os.makedirs(d, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    jp = os.path.join(d, "compare-%s.json" % stamp)
    with open(jp, "w") as f:
        json.dump(res, f, indent=1)
    hp = write_html(res, html_path or os.path.join(d, "compare-%s.html" % stamp), tok)
    return jp, hp
