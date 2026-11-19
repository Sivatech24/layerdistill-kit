"""Evaluate the teacher against a converted (hybrid) model on held-out tokens."""
import time

import torch
import torch.nn.functional as F

from .errors import EvalError


@torch.no_grad()
def _logits(model, ids, bs, device):
    out = [model(input_ids=ids[i:i + bs].to(device), use_cache=False).logits.float().cpu() for i in range(0, len(ids), bs)]
    return torch.cat(out)


def teacher_logits(model, eval_ids, bs, device):
    return _logits(model, eval_ids, bs, device)


@torch.no_grad()
def compare(model, eval_ids, ref_logits, bs, device):
    lg = _logits(model, eval_ids, bs, device)
    if not torch.isfinite(lg).all():
        raise EvalError("converted model produced NaN/Inf logits", hint="Lower distill.lr or convert fewer layers.")
    tgt = eval_ids[:, 1:]
    nll = F.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)), tgt.reshape(-1))
    kl = F.kl_div(F.log_softmax(lg, -1), F.softmax(ref_logits, -1), reduction="batchmean") / lg.size(1)
    agree = (lg.argmax(-1) == ref_logits.argmax(-1)).float().mean()
    return {"ppl": float(nll.exp()), "kl_to_teacher": float(kl), "top1_agree": float(agree)}


@torch.no_grad()
def latency_ms(model, device, vocab, length, reps=3):
    ids = torch.randint(0, vocab, (1, length), device=device)
    model(input_ids=ids, use_cache=False)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        model(input_ids=ids, use_cache=False)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1000


def cache_bytes(model, ctrl, converted, length, student_bytes):
    """Per-sequence decode memory: KV cache of remaining attention layers + fixed SSM state of converted ones (fp16 KV)."""
    c = model.config
    kv_heads = getattr(c, "num_key_value_heads", c.num_attention_heads)
    hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    attn_layers = ctrl.n_layers - len(converted)
    return attn_layers * 2 * kv_heads * hd * length * 2 + len(converted) * student_bytes


@torch.no_grad()
def compare_stream(model, ctrl, students, eval_ids, bs, device):
    """Teacher vs hybrid metrics one batch at a time: only a (batch, length, vocab) logits tensor is ever alive.
    (The old compare() kept every batch's logits for the teacher AND the hybrid on the CPU: gigabytes for a 150k vocab.)"""
    nll_t = nll_h = kl = agree = 0.0
    tok = pos = 0
    for i in range(0, len(eval_ids), bs):
        ids = eval_ids[i:i + bs].to(device)
        tl = model(input_ids=ids, use_cache=False).logits.float()
        if students:
            with ctrl.use(students):
                hl = model(input_ids=ids, use_cache=False).logits.float()
        else:
            hl = tl
        if not torch.isfinite(hl).all():
            raise EvalError("converted model produced NaN/Inf logits", hint="Lower train.lr or convert fewer layers.")
        tgt = ids[:, 1:].reshape(-1)
        V = tl.size(-1)
        nll_t += float(F.cross_entropy(tl[:, :-1].reshape(-1, V), tgt, reduction="sum"))
        nll_h += float(F.cross_entropy(hl[:, :-1].reshape(-1, V), tgt, reduction="sum"))
        kl += float(F.kl_div(F.log_softmax(hl, -1), F.softmax(tl, -1), reduction="sum"))
        agree += float((hl.argmax(-1) == tl.argmax(-1)).sum())
        tok += tgt.numel()
        pos += ids.numel()
        del tl, hl
    import math
    return {"teacher_ppl": math.exp(nll_t / tok), "ppl": math.exp(nll_h / tok), "kl_to_teacher": kl / pos,
            "top1_agree": agree / pos}
