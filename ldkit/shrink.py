"""Shrink a pretrained causal LM into a smaller student and distil the teacher's behaviour into it.

    teacher (e.g. Qwen3-0.6B, 28 layers, 152k vocabulary, fp16)
        -> student (e.g. 14 layers, 32k vocabulary, fp16): a PLAIN Hugging Face model, loads anywhere, no custom code.

What it does (the ideas come from DistilBERT, TinyBERT, MiniLM and LLM-Pruner, applied to a decoder-only LLM):

1. Layer pruning.  The student keeps n of the teacher's layers (always the first and the last).  `pick="loss"` removes layers one
   at a time, each time the one whose removal raises the held-out loss least (a depth version of LLM-Pruner's importance
   estimate); `pick="uniform"` keeps evenly spaced layers (DistilBERT keeps every other layer; TinyBERT maps layers uniformly).
   The student is INITIALISED from the kept teacher layers, not from random weights (DistilBERT).
2. Vocabulary pruning (optional).  The embedding table of a 0.6B model is about a quarter of its parameters and the logits tensor
   is (tokens x vocab).  Keeping the first N byte-level BPE tokens (the ids are in merge order, so a prefix is a consistent BPE)
   plus the special tokens gives a smaller embedding, a smaller output layer, and a tokenizer that still round-trips any text
   (rare words become more, shorter tokens).
3. Distillation.  Loss = T^2 * KL(teacher || student) on the soft targets + CE on the real next token + (1 - cosine) between the
   student's hidden state after each kept layer and the teacher's hidden state after the layer it was copied from
   (DistilBERT's triple loss; TinyBERT's layer-to-layer hidden-state matching).  The teacher is frozen, fp16, and runs on the fly.
4. Export.  fp16 `save_pretrained` folder + the pruned tokenizer; reloaded with transformers alone and checked against the in-memory
   student.

Training uses fp16 autocast with loss scaling; fp32 numbers exist only as the optimizer's master copy inside the process (a model
trained in pure fp16 diverges).  Everything written for deployment is fp16.  The work folder is crash safe: `last.pt` is replaced
atomically, Ctrl-C / SIGTERM / a time budget save and stop cleanly, and running the same command again resumes.
"""
import copy
import gc
import json
import logging
import math
import os
import re
import shutil
import signal
import time

import torch
import torch.nn.functional as F

from . import backends
from .errors import DataError, LDKitError

log = logging.getLogger("ldkit.shrink")

DATA_PRESETS = {
    "wikitext103": dict(dataset="Salesforce/wikitext", config="wikitext-103-raw-v1", split="train", field="text"),
    "wikitext2": dict(dataset="Salesforce/wikitext", config="wikitext-2-raw-v1", split="train", field="text"),
    "fineweb-edu": dict(dataset="HuggingFaceFW/fineweb-edu", config="sample-10BT", split="train", field="text"),
}


def _dtype_kw(dtype):
    import transformers
    key = "dtype" if tuple(int(x) for x in transformers.__version__.split(".")[:2]) >= (4, 56) else "torch_dtype"
    return {key: dtype}


def _load_lm(name, dtype, device):
    from transformers import AutoModelForCausalLM
    try:
        m = AutoModelForCausalLM.from_pretrained(name, attn_implementation="sdpa", **_dtype_kw(dtype))
    except Exception:
        m = AutoModelForCausalLM.from_pretrained(name, **_dtype_kw(dtype))
    return m.to(device).eval()


def n_params(model):
    seen, n = set(), 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            n += p.numel()
    return n


# ---------------------------------------------------------------------------------------------------------------- tokenizer
def prune_tokenizer(src, out_dir, n_base):
    """Write a tokenizer folder whose BPE vocabulary is the first `n_base` ids of `src` plus every added/special token (re-numbered
    n_base, n_base+1, ...).  Returns old_of: list, new id -> id in the teacher's vocabulary."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(src)
    os.makedirs(out_dir, exist_ok=True)
    tok.save_pretrained(out_dir)
    p = os.path.join(out_dir, "tokenizer.json")
    with open(p, encoding="utf-8") as f:
        tj = json.load(f)
    model = tj["model"]
    if model.get("type") != "BPE":
        raise LDKitError("vocabulary pruning needs a byte-level BPE tokenizer, got %s" % model.get("type"),
                         hint="Run without --vocab to keep the teacher's vocabulary.")
    vocab = model["vocab"]
    if n_base >= len(vocab):
        raise LDKitError("--vocab %d is not smaller than the tokenizer's %d tokens" % (n_base, len(vocab)))
    keep = {t: i for t, i in vocab.items() if i < n_base}
    if len(keep) != n_base:
        raise LDKitError("the BPE ids are not contiguous (%d tokens below id %d); cannot prune by prefix" % (len(keep), n_base))
    merges, dropped = [], 0
    for m in model["merges"]:
        a, b = (m.split(" ", 1) if isinstance(m, str) else m)
        if a in keep and b in keep and (a + b) in keep:
            merges.append(m)
        else:
            dropped += 1
    model["vocab"], model["merges"] = keep, merges
    added = sorted(tj.get("added_tokens", []), key=lambda t: t["id"])
    id_map, nxt = {}, n_base
    for t in added:
        if t["id"] < n_base:
            id_map[t["id"]] = t["id"]
        else:
            id_map[t["id"]] = nxt
            nxt += 1
    for t in added:
        t["id"] = id_map[t["id"]]
    tj["added_tokens"] = added
    with open(p, "w", encoding="utf-8") as f:
        json.dump(tj, f, ensure_ascii=False)
    # tokenizer_config.json repeats the added tokens by id
    cp = os.path.join(out_dir, "tokenizer_config.json")
    if os.path.exists(cp):
        with open(cp, encoding="utf-8") as f:
            tc = json.load(f)
        if "added_tokens_decoder" in tc:
            tc["added_tokens_decoder"] = {str(id_map.get(int(k), int(k))): v for k, v in tc["added_tokens_decoder"].items()}
        with open(cp, "w", encoding="utf-8") as f:
            json.dump(tc, f, ensure_ascii=False, indent=1)
    for stale in ("vocab.json", "merges.txt"):          # the slow tokenizer files describe the OLD vocabulary
        if os.path.exists(os.path.join(out_dir, stale)):
            os.remove(os.path.join(out_dir, stale))
    old_of = list(range(n_base)) + [old for old, new in sorted(id_map.items(), key=lambda kv: kv[1]) if new >= n_base]
    with open(os.path.join(out_dir, "ldkit_vocab_map.json"), "w") as f:
        json.dump({"n_base": n_base, "old_of": old_of, "merges_dropped": dropped}, f)
    new_tok = AutoTokenizer.from_pretrained(out_dir)
    probe = "The quick brown fox jumps over 13 lazy dogs. Привет, 世界! def f(x):\n    return x**2"
    ids = new_tok(probe)["input_ids"]
    if new_tok.decode(ids) != probe or max(ids) >= len(old_of):
        raise LDKitError("the pruned tokenizer does not round-trip a test sentence", hint="Report this with the model name.")
    return old_of, dropped


def remap_special_ids(cfg, old_of):
    """Config fields holding token ids (bos/eos/pad) point into the new numbering."""
    new_of = {old: new for new, old in enumerate(old_of)}
    for k in ("bos_token_id", "eos_token_id", "pad_token_id", "sep_token_id"):
        v = getattr(cfg, k, None)
        if isinstance(v, int):
            setattr(cfg, k, new_of.get(v, v))
        elif isinstance(v, (list, tuple)):
            setattr(cfg, k, [new_of.get(x, x) for x in v])
    return new_of


# ------------------------------------------------------------------------------------------------------------ layer choice
def _layers_of(model):
    inner = model.model if hasattr(model, "model") else model.transformer
    return inner, (inner.layers if hasattr(inner, "layers") else inner.h)


@torch.no_grad()
def _nll_keep(model, keep, ids, bs, device):
    """Mean next-token NLL of the teacher with only the layers `keep` (indices into the original stack) in place."""
    inner, layers = _layers_of(model)
    orig_layers, cfg = layers, model.config
    orig_n, orig_types = cfg.num_hidden_layers, getattr(cfg, "layer_types", None)
    try:
        inner.layers = torch.nn.ModuleList([orig_layers[i] for i in keep])
        cfg.num_hidden_layers = len(keep)
        if orig_types:
            cfg.layer_types = [orig_types[i] for i in keep]
        tot, n = 0.0, 0
        for i in range(0, len(ids), bs):
            x = ids[i:i + bs].to(device)
            lg = model(input_ids=x, use_cache=False).logits.float()
            if not torch.isfinite(lg).all():
                return float("inf")
            tot += float(F.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)), x[:, 1:].reshape(-1), reduction="sum"))
            n += x[:, 1:].numel()
        return tot / n
    finally:
        inner.layers = orig_layers
        cfg.num_hidden_layers = orig_n
        if orig_types:
            cfg.layer_types = orig_types


def pick_layers(teacher, n_keep, method, ids, bs, device, out=print):
    L = teacher.config.num_hidden_layers
    if not 2 <= n_keep < L:
        raise LDKitError("--layers must be between 2 and %d (the teacher has %d layers)" % (L - 1, L))
    if method == "uniform":
        keep = sorted({round(i * (L - 1) / (n_keep - 1)) for i in range(n_keep)})
        while len(keep) < n_keep:                      # rounding collisions: fill the gaps
            for c in range(L):
                if c not in keep:
                    keep.append(c)
                    break
            keep = sorted(keep)
        return keep, None
    keep = list(range(L))
    base = _nll_keep(teacher, keep, ids, bs, device)
    out("layer choice: teacher nll %.4f on %d windows; removing layers one at a time (first and last are kept)" % (base, len(ids)))
    path = []
    while len(keep) > n_keep:
        cands = [l for l in keep if l not in (0, L - 1)]
        scores = {l: _nll_keep(teacher, [k for k in keep if k != l], ids, bs, device) for l in cands}
        drop = min(scores, key=scores.get)
        keep.remove(drop)
        path.append((drop, scores[drop]))
        out("  drop layer %2d -> %2d layers, nll %.4f (%+.4f vs teacher)" % (drop, len(keep), scores[drop], scores[drop] - base))
    return keep, {"teacher_nll": base, "removed": path}


# ---------------------------------------------------------------------------------------------------------------- student
def build_student(teacher, keep, old_of=None):
    """A smaller model of the same architecture, initialised from the kept layers (fp32 master weights, on the teacher's device)."""
    from transformers import AutoModelForCausalLM
    cfg = copy.deepcopy(teacher.config)
    cfg.num_hidden_layers = len(keep)
    if getattr(cfg, "layer_types", None):
        cfg.layer_types = [cfg.layer_types[i] for i in keep]
    if getattr(cfg, "max_window_layers", None) is not None:
        cfg.max_window_layers = len(keep)
    if old_of is not None:
        cfg.vocab_size = len(old_of)
        remap_special_ids(cfg, old_of)
    try:
        stu = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa", **_dtype_kw(torch.float32))
    except Exception:
        stu = AutoModelForCausalLM.from_config(cfg, **_dtype_kw(torch.float32))
    new_pos = {old: new for new, old in enumerate(keep)}
    sd, idx = {}, (torch.tensor(old_of) if old_of is not None else None)
    for k, v in teacher.state_dict().items():
        m = re.match(r"^(.*?\.(?:layers|h)\.)(\d+)(\..*)$", k)
        if m:
            i = int(m.group(2))
            if i not in new_pos:
                continue
            k = "%s%d%s" % (m.group(1), new_pos[i], m.group(3))
        elif idx is not None and (k.endswith("embed_tokens.weight") or k.endswith("wte.weight") or k == "lm_head.weight"):
            v = v.index_select(0, idx.to(v.device))
        sd[k] = v.detach().float().cpu()
    missing, unexpected = stu.load_state_dict(sd, strict=False)
    missing = [k for k in missing if k != "lm_head.weight" or not stu.config.tie_word_embeddings]
    if missing or unexpected:
        raise LDKitError("could not copy teacher weights into the student: missing %s, unexpected %s" % (missing[:4], unexpected[:4]))
    stu.tie_weights()
    return stu


# ------------------------------------------------------------------------------------------------------------------- data
def _stream_text(spec, chars):
    try:
        from datasets import load_dataset
        ds = load_dataset(spec["dataset"], spec.get("config"), split=spec["split"], streaming=True)
        parts, size = [], 0
        for r in ds:
            t = r[spec["field"]]
            parts.append(t)
            size += len(t)
            if size >= chars:
                break
        return "\n\n".join(parts)
    except Exception as e:
        raise DataError("cannot load dataset %s: %s" % (spec["dataset"], e), hint="Check the network and `pip install datasets`, or use --data file:PATH.")


def build_pool(tok, sources, n_seq, seq_len, out=print):
    """n_seq windows of seq_len tokens, mixed round-robin over the sources (each contributes the same number of tokens)."""
    per = max(1, n_seq // len(sources))
    chunks = []
    for s in sources:
        chars = int(per * seq_len * 5.5) + 4000
        try:
            if s.startswith("file:"):
                with open(s[5:], encoding="utf-8", errors="replace") as f:
                    text = f.read(chars)
            else:
                if s not in DATA_PRESETS:
                    raise DataError("unknown data source '%s'" % s, hint="Use one of %s or file:PATH" % sorted(DATA_PRESETS))
                text = _stream_text(DATA_PRESETS[s], chars)
        except (DataError, OSError) as e:
            if len(sources) > 1:                      # one broken source must not end a long run while another works
                out("WARNING: data source %s skipped: %s" % (s, e))
                continue
            raise
        ids = []
        step = 2_000_000
        for i in range(0, len(text), step):
            ids += tok(text[i:i + step], add_special_tokens=False)["input_ids"]
        k = len(ids) // seq_len
        if k < 4:
            raise DataError("source %s gave only %d windows of %d tokens" % (s, k, seq_len), hint="Use a bigger source or a smaller --seq.")
        out("data %-12s %d windows of %d tokens" % (s, min(k, per), seq_len))
        chunks.append(torch.tensor(ids[:min(k, per) * seq_len], dtype=torch.int32).view(-1, seq_len))
    if not chunks:
        raise DataError("none of the data sources could be read", hint="Check the network or use --data file:PATH.")
    n = min(len(c) for c in chunks)
    pool = torch.stack([c[:n] for c in chunks], 1).reshape(-1, seq_len)         # interleave sources
    return pool


# --------------------------------------------------------------------------------------------------------------------- run
class _Stop:
    flag = False


def _save_atomic(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _cpu_sd(m):
    return {k: v.detach().cpu() for k, v in m.state_dict().items()}


@torch.no_grad()
def evaluate(teacher, student, ids, old_idx, bs, device, autocast=True):
    """(KL(teacher||student) per token on the kept vocabulary, student nll, teacher nll on the same tokens)."""
    kl = ns = nt = 0.0
    n = ntok = 0
    for i in range(0, len(ids), bs):
        x = ids[i:i + bs].long().to(device)
        tx = old_idx[x] if old_idx is not None else x
        tl = teacher_out(teacher, tx, old_idx)[0].float()
        with torch.autocast(backends.torch_type(device), dtype=torch.float16, enabled=autocast):
            sl = student(input_ids=x, use_cache=False).logits.float()
        if not torch.isfinite(sl).all():
            return float("inf"), float("inf"), float("inf")
        tlp, slp = F.log_softmax(tl, -1), F.log_softmax(sl, -1)
        kl += float(F.kl_div(slp, tlp, reduction="sum", log_target=True))
        tgt = x[:, 1:].reshape(-1)
        nt += float(F.nll_loss(tlp[:, :-1].reshape(-1, tl.size(-1)), tgt, reduction="sum"))
        ns += float(F.nll_loss(slp[:, :-1].reshape(-1, sl.size(-1)), tgt, reduction="sum"))
        n += x.numel()
        ntok += tgt.numel()
    return kl / n, ns / ntok, nt / ntok


_KEEP = {}
_HEAD = {}


def teacher_out(teacher, tx, old_idx, hidden=False):
    """Teacher logits restricted to the kept vocabulary (+ hidden states if asked).  With a pruned vocabulary only the kept rows of the
    output layer are multiplied, which skips about a fifth of the teacher's compute and the 150k-wide logits tensor."""
    head = teacher.get_output_embeddings()
    base = getattr(teacher, "model", None)
    fast = (old_idx is not None and base is not None and head is not None and getattr(head, "bias", None) is None
            and not getattr(teacher.config, "final_logit_softcapping", None))
    if fast:
        o = base(input_ids=tx, use_cache=False, output_hidden_states=hidden)
        k = (id(head.weight), id(old_idx))
        if k not in _HEAD:
            _HEAD[k] = head.weight.index_select(0, old_idx).detach()
        return F.linear(o.last_hidden_state, _HEAD[k]), (o.hidden_states if hidden else None)
    o = teacher(input_ids=tx, use_cache=False, output_hidden_states=hidden)
    lg = o.logits
    if old_idx is not None:
        lg = lg.index_select(-1, old_idx)
    return lg, (o.hidden_states if hidden else None)


def _keep_idx(old_idx, device):
    k = (id(old_idx), str(device))
    if k not in _KEEP:
        _KEEP[k] = old_idx.to(device)
    return _KEEP[k]


def shrink(work, model=None, layers=14, pick="loss", vocab=None, data=("wikitext103",), n_seq=40000, seq_len=512, bs=4, accum=2,
           lr=None, steps=None, minutes=None, warmup=200, eval_every=500, ckpt_every=500, device="auto", w_kl=1.0, w_ce=0.1, w_hid=1.0,
           temperature=2.0, export_dir=None, eval_windows=48, pick_windows=24, grad_clip=1.0, out=print):
    """The whole pipeline in one resumable call.  Returns the result dict (also written to `work`/result.json)."""
    t0 = time.time()
    os.makedirs(work, exist_ok=True)
    fh = logging.FileHandler(os.path.join(work, "shrink.log"))
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
    log.addHandler(fh)
    log.setLevel(logging.INFO)
    _out = out if out is not print else (lambda m: print(m, flush=True))

    def out(msg):
        _out(msg)
        log.info(msg)
    cfg_path = os.path.join(work, "shrink.json")
    if os.path.exists(cfg_path):                                  # resume: the saved plan wins, so the numbers stay comparable
        with open(cfg_path) as f:
            plan = json.load(f)
        out("resuming the plan in %s" % cfg_path)
        for k_, v_ in (("lr", lr), ("steps", steps)):                # values given on the command line win over the saved plan
            if v_ is not None and plan.get(k_) != v_:
                out("  %s: %s -> %s" % (k_, plan.get(k_), v_))
                plan[k_] = v_
        with open(cfg_path, "w") as f:
            json.dump(plan, f, indent=1)
    else:
        if not model:
            raise LDKitError("--model is required for a new work folder")
        plan = dict(model=model, layers=layers, pick=pick, vocab=vocab, data=list(data), n_seq=n_seq, seq_len=seq_len, lr=lr or 1e-4, steps=steps or 20000,
                    w_kl=w_kl, w_ce=w_ce, w_hid=w_hid, temperature=temperature, bs=bs, accum=accum, eval_windows=eval_windows,
                    pick_windows=pick_windows)
        with open(cfg_path, "w") as f:
            json.dump(plan, f, indent=1)
    eval_windows, pick_windows = plan["eval_windows"], plan["pick_windows"]
    dev = backends.resolve(device)
    ttype = backends.torch_type(dev)
    out("shrink: teacher %s -> %d layers%s on %s" % (plan["model"], plan["layers"], (", %d-token vocabulary" % plan["vocab"]) if plan["vocab"] else "", dev))
    teacher = _load_lm(plan["model"], torch.float16, dev)
    for p in teacher.parameters():
        p.requires_grad_(False)
    n_teacher = n_params(teacher)

    # ---- tokenizer (pruned or the teacher's)
    tok_dir = os.path.join(work, "tokenizer")
    old_of = None
    if plan["vocab"]:
        if not os.path.exists(os.path.join(tok_dir, "ldkit_vocab_map.json")):
            old_of, dropped = prune_tokenizer(plan["model"], tok_dir, plan["vocab"])
            out("pruned tokenizer: %d BPE tokens + %d special = %d ids (%d merges dropped)" % (plan["vocab"], len(old_of) - plan["vocab"], len(old_of), dropped))
        else:
            with open(os.path.join(tok_dir, "ldkit_vocab_map.json")) as f:
                old_of = json.load(f)["old_of"]
    else:
        from transformers import AutoTokenizer
        AutoTokenizer.from_pretrained(plan["model"]).save_pretrained(tok_dir)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tok_dir)
    old_idx = torch.tensor(old_of, dtype=torch.long, device=dev) if old_of else None

    # ---- data (cached, so a resume sees exactly the same windows)
    pool_path = os.path.join(work, "data.pt")
    if os.path.exists(pool_path):
        pool = torch.load(pool_path)
    else:
        pool = build_pool(tok, plan["data"], plan["n_seq"] + eval_windows + pick_windows, plan["seq_len"], out)
        _save_atomic(pool, pool_path)
    if old_of is None and int(pool.max()) >= teacher.config.vocab_size:
        raise DataError("token id beyond the model vocabulary")
    ev, pk, tr = pool[-eval_windows:], pool[-eval_windows - pick_windows:-eval_windows], pool[:-eval_windows - pick_windows]
    out("data: %d training windows, %d held out, %d windows for layer choice (%.1fM training tokens)" % (len(tr), len(ev), len(pk), tr.numel() / 1e6))

    # ---- layers
    keep_path = os.path.join(work, "layers.json")
    if os.path.exists(keep_path):
        with open(keep_path) as f:
            keep = json.load(f)["keep"]
    else:
        pk_t = old_idx[pk.long().to(dev)].cpu() if old_idx is not None else pk.long()
        keep, info = pick_layers(teacher, plan["layers"], plan["pick"], pk_t[:, :256], 4, dev, out)
        with open(keep_path, "w") as f:
            json.dump({"keep": keep, "info": info}, f, indent=1)
    out("kept teacher layers %s" % keep)

    # ---- student
    student = build_student(teacher, keep, old_of).to(dev)
    n_student = n_params(student)
    out("student: %.1fM parameters (teacher %.1fM, -%.0f%%), %d layers" % (n_student / 1e6, n_teacher / 1e6, 100 * (1 - n_student / n_teacher), len(keep)))
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=plan["lr"], weight_decay=0.0)
    scaler = torch.amp.GradScaler(ttype)
    step, best = 0, float("inf")
    last_p, opt_p, best_p = (os.path.join(work, n) for n in ("last.pt", "opt.pt", "best.pt"))
    if os.path.exists(last_p):
        ck = torch.load(last_p, map_location="cpu")
        student.load_state_dict(ck["student"])
        step, best = ck["step"], ck.get("best", float("inf"))
        if os.path.exists(opt_p):
            try:
                opt.load_state_dict(torch.load(opt_p, map_location="cpu"))
            except Exception as e:
                out("optimizer state not restored (%s): Adam restarts from its warm-up" % e)
        out("resumed at step %d" % step)
    student.to(dev)
    teacher_n_mapped = [k + 1 for k in keep]

    def checkpoint(kind="last"):
        _save_atomic({"student": _cpu_sd(student), "step": step, "best": best}, last_p)
        _save_atomic(opt.state_dict(), opt_p)

    # ---- baseline
    student.eval()
    kl0, ns0, nt0 = evaluate(teacher, student, ev, old_idx, 4, dev)
    out("start (layers copied, nothing trained): KL %.4f nats/token, student ppl x%.3f of the teacher on the same tokens" % (kl0, math.exp(ns0 - nt0)))

    if not os.path.exists(best_p):
        best = kl0
        _save_atomic({"student": {k: v.half() if v.is_floating_point() else v for k, v in _cpu_sd(student).items()}, "step": step, "kl": kl0}, best_p)

    signal.signal(signal.SIGTERM, lambda *a: setattr(_Stop, "flag", True))
    g = torch.Generator().manual_seed(1234 + step)
    n_tr = len(tr)
    reason, skipped, run_skip, smooth = "finished %d steps" % plan["steps"], 0, 0, None
    log_ev = [{"step": step, "kl": kl0, "ratio": math.exp(ns0 - nt0)}]
    T = plan["temperature"]
    try:
        while step < plan["steps"]:
            if minutes and (time.time() - t0) / 60 > minutes:
                reason = "time budget of %.0f min reached" % minutes
                break
            if _Stop.flag:
                reason = "stopped by signal"
                break
            prog = step / plan["steps"]
            if minutes:                                           # with a time budget the learning rate decays by the clock, not by the step count
                prog = max(prog, (time.time() - t0) / 60 / minutes)
            cur = plan["lr"] * min(1.0, (step + 1) / max(1, warmup)) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))
            for gp in opt.param_groups:
                gp["lr"] = cur
            student.train()
            opt.zero_grad(set_to_none=True)
            tot = 0.0
            bad = False
            for _ in range(plan["accum"]):
                x = tr[torch.randint(0, n_tr, (plan["bs"],), generator=g)].long().to(dev)
                tx = old_idx[x] if old_idx is not None else x
                with torch.no_grad():
                    tl, ths = teacher_out(teacher, tx, old_idx, hidden=True)
                    tlp = F.log_softmax(tl.float() / T, -1)
                    del tl
                with torch.autocast(ttype, dtype=torch.float16):
                    so = student(input_ids=x, use_cache=False, output_hidden_states=True)
                slog = so.logits.float()
                kl = F.kl_div(F.log_softmax(slog / T, -1), tlp, reduction="sum", log_target=True) / x.numel() * (T * T)
                ce = F.cross_entropy(slog[:, :-1].reshape(-1, slog.size(-1)), x[:, 1:].reshape(-1))
                hid = 0.0
                for j, tj in enumerate(teacher_n_mapped):
                    hid = hid + (1 - F.cosine_similarity(so.hidden_states[j + 1].float(), ths[tj].float(), dim=-1).mean())
                hid = hid / len(teacher_n_mapped)
                loss = (plan["w_kl"] * kl + plan["w_ce"] * ce + plan["w_hid"] * hid) / plan["accum"]
                del so, ths, slog, tlp
                if not torch.isfinite(loss):
                    bad = True
                    break
                scaler.scale(loss).backward()
                tot += float(loss.detach())
            if bad:
                skipped += 1
                run_skip += 1
                if run_skip > 50:
                    raise LDKitError("shrink: loss is NaN/Inf for 50 steps in a row at step %d" % step,
                                     hint="Lower --lr (e.g. 5e-5). `last.pt` and `best.pt` hold the last good weights; run again to resume.")
                step += 1
                continue
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(params, grad_clip)
            if not torch.isfinite(gn):
                skipped += 1
                run_skip += 1
                if run_skip > 200:
                    raise LDKitError("shrink: gradients are NaN/Inf for 200 steps in a row at step %d" % step, hint="Lower --lr.")
            else:
                run_skip = 0
            scaler.step(opt)
            scaler.update()
            step += 1
            smooth = tot if smooth is None else 0.98 * smooth + 0.02 * tot
            if step % 25 == 0:
                out("step %d/%d  loss %.4f (avg %.4f)  kl %.3f ce %.3f hid %.3f  lr %.2e  scale %.0f  skipped %d  %.1f min"
                    % (step, plan["steps"], tot, smooth, float(kl.detach()), float(ce.detach()), float(hid.detach()), cur, scaler.get_scale(), skipped, (time.time() - t0) / 60))
            if step % eval_every == 0 or step == plan["steps"]:
                student.eval()
                k_, ns_, nt_ = evaluate(teacher, student, ev, old_idx, 4, dev)
                better = k_ < best * (1 - 1e-4)
                out("eval step %d: KL %.4f (start %.4f, best %.4f), student ppl x%.4f of the teacher%s" % (step, k_, kl0, best if best < 1e9 else kl0, math.exp(ns_ - nt_), "  *best*" if better else ""))
                log_ev.append({"step": step, "kl": k_, "ratio": math.exp(ns_ - nt_)})
                if better:
                    best = k_
                    _save_atomic({"student": {k: v.half() if v.is_floating_point() else v for k, v in _cpu_sd(student).items()}, "step": step, "kl": k_}, best_p)
            if step % ckpt_every == 0:
                checkpoint()
    except KeyboardInterrupt:                             # Ctrl-C and the notebook's stall guard end here: checkpoint, export the best weights
        reason = "interrupted"
        out("WARNING interrupted: saving and exporting the best weights")
    except LDKitError as e:                               # a diverged run still exports the best weights it had
        reason = "stopped early: %s" % e
        out("WARNING " + reason)
    finally:
        if all(bool(torch.isfinite(p_).all()) for p_ in student.parameters()):      # never overwrite good weights with NaN
            checkpoint()
    if not all(bool(torch.isfinite(p_).all()) for p_ in student.parameters()):
        out("WARNING: the weights became non-finite; falling back to the best saved weights")
        student.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(best_p, map_location="cpu")["student"].items()})
    student.eval()
    kl1, ns1, nt1 = evaluate(teacher, student, ev, old_idx, 4, dev)
    if kl1 < best * (1 - 1e-4) or not os.path.exists(best_p):
        best = kl1
        _save_atomic({"student": {k: v.half() if v.is_floating_point() else v for k, v in _cpu_sd(student).items()}, "step": step, "kl": kl1}, best_p)
    out("training done (%s): KL %.4f -> %.4f (best %.4f), student ppl x%.4f of the teacher" % (reason, kl0, kl1, best, math.exp(ns1 - nt1)))

    # ---- export the best weights as a plain fp16 Hugging Face folder
    export_dir = export_dir or os.path.join(work, "model")
    del opt, scaler
    gc.collect()
    ck = torch.load(best_p, map_location="cpu")
    student.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["student"].items()})
    res = export(student, tok_dir, export_dir, teacher, old_idx, ev, dev, out)
    res.update(dict(teacher_params=n_teacher, student_params=n_student, param_reduction=1 - n_student / n_teacher, kept_layers=keep,
                    teacher_layers=teacher.config.num_hidden_layers, vocab=len(old_of) if old_of else teacher.config.vocab_size,
                    teacher_vocab=teacher.config.vocab_size, steps=step, stopped=reason, skipped_steps=skipped, kl_start=kl0, kl_best=best,
                    ratio_start=math.exp(ns0 - nt0), ratio_final=math.exp(ns1 - nt1), minutes=round((time.time() - t0) / 60, 1), evals=log_ev,
                    plan=plan))
    with open(os.path.join(work, "result.json"), "w") as f:
        json.dump(res, f, indent=1)
    out("exported %s: %.1fM parameters, %.0f MB" % (export_dir, n_student / 1e6, res["folder_mb"]))
    log.removeHandler(fh)
    fh.close()
    return res


def export(student, tok_dir, out_dir, teacher, old_idx, ev, dev, out=print):
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir)
    stu16 = copy.deepcopy(student).to(torch.float16).eval()
    stu16.save_pretrained(out_dir, safe_serialization=True)
    for f in os.listdir(tok_dir):
        shutil.copy(os.path.join(tok_dir, f), os.path.join(out_dir, f))
    gen = os.path.join(out_dir, "generation_config.json")
    if os.path.exists(gen) and old_idx is not None:
        from transformers import GenerationConfig
        gc_ = GenerationConfig.from_pretrained(out_dir)
        old_of = old_idx.tolist()
        remap_special_ids(gc_, old_of)
        gc_.save_pretrained(out_dir)
    with open(os.path.join(out_dir, "README.md"), "w") as f:
        f.write("# %s student\n\nDistilled with `ldkit shrink` (layers pruned from the teacher, vocabulary pruned, KL + hidden-state distillation, "
                "fp16). A plain Hugging Face model: `AutoModelForCausalLM.from_pretrained(path)`; no custom code.\n" % teacher.config._name_or_path)
    del stu16
    gc.collect()
    # reload with transformers alone and compare with the in-memory student
    from transformers import AutoModelForCausalLM
    re_m = AutoModelForCausalLM.from_pretrained(out_dir, **_dtype_kw(torch.float16)).to(dev).eval()
    x = ev[:2].long().to(dev)
    with torch.no_grad():
        a = re_m(input_ids=x, use_cache=False).logits.float()
        with torch.autocast(backends.torch_type(dev), dtype=torch.float16):
            b = student(input_ids=x, use_cache=False).logits.float()
    agree = float((a.argmax(-1) == b.argmax(-1)).float().mean())
    ok = bool(torch.isfinite(a).all()) and agree > 0.95
    out("check: reloaded folder vs trained student: top-1 agreement %.1f%%, max |logit diff| %.3f -> %s" % (100 * agree, float((a - b).abs().max()), "OK" if ok else "MISMATCH"))
    if not ok:
        raise LDKitError("the exported folder does not reproduce the trained student", hint="Report this with the model name.")
    mb = sum(os.path.getsize(os.path.join(out_dir, f)) for f in os.listdir(out_dir)) / 1e6
    del re_m
    gc.collect()
    return {"folder_mb": round(mb, 1), "export_check_top1": agree, "export_dir": out_dir}
