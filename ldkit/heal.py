"""Choose which layers to convert, and heal the hybrid as a whole.

`select_layers`  trains nothing: it takes the students of ALL layers (one session trained them independently, each on the teacher's own
                 layer inputs) and finds the k layers whose conversion hurts the language-model loss least, by greedy forward
                 selection on held-out text (adding one layer at a time, so interactions between layers are measured, not assumed).
`heal`           then trains the chosen students TOGETHER inside the hybrid: frozen fp16 base, loss = KL(teacher || hybrid) on the
                 final logits. Independently trained students each see perfect inputs; in the hybrid they see each other's errors,
                 and this stage removes exactly that mismatch. Training is fp16 autocast + loss scaling; the fp32 weights exist only
                 as the optimizer's master copy and `healed.ldck` stores them for resuming. Export to fp16 happens in `pack`.
"""
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from . import backends, ckpt
from . import data as datamod
from .adapters import HybridController, text_cfg
from .errors import LDKitError
from .modelio import load_model
from .student import build_student


def _load(sess, which, out):
    from .tools import _students
    cfg, sds = _students(sess, which)
    model, dev = load_model(cfg["model"], out=out)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    ctrl = HybridController(model, cfg["model"]["layers_path"], cfg["model"]["attn_attr"])
    return cfg, sds, model, dev, ctrl


def _tokens(cfg, model):
    vocab, sl = text_cfg(model).vocab_size, cfg["train"]["seq_len"]
    if cfg["data"]["source"] == "random":
        g = torch.Generator().manual_seed(7)
        n = cfg["data"]["n_train"] + cfg["data"]["n_eval"]
        allt = torch.randint(0, vocab, (n, sl), generator=g)
        return allt[:cfg["data"]["n_train"]], allt[cfg["data"]["n_train"]:]
    return datamod.build(cfg, vocab, sl)


def _students_on(cfg, sds, model, dev, dtype=None, train=False):
    d = text_cfg(model).hidden_size
    studs = {}
    for l, sd in sds.items():
        m = build_student(d, cfg["student"]).to(dev)
        m.load_state_dict(sd)
        if dtype is not None:
            m = m.to(dtype)
        studs[l] = m.train() if train else m.eval()
    return studs


@torch.no_grad()
def _nll(model, ctrl, studs, ids, bs):
    tot, n = 0.0, 0
    for i in range(0, len(ids), bs):
        x = ids[i:i + bs]
        if studs:
            with ctrl.use(studs):
                lg = model(input_ids=x, use_cache=False).logits.float()
        else:
            lg = model(input_ids=x, use_cache=False).logits.float()
        if not torch.isfinite(lg).all():
            return float("inf")
        tot += float(F.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)), x[:, 1:].reshape(-1), reduction="sum"))
        n += x[:, 1:].numel()
        del lg
    return tot / n


def select_layers(sess, k, windows=32, which="best", method="greedy", bs=4, out=print):
    """Pick the k layers to convert. Returns and writes (selection.json) {"layers": [...], "ranking": [...], ...}."""
    t0 = time.time()
    cfg, sds, model, dev, ctrl = _load(sess, which, out)
    if k < 1 or k > len(sds):
        raise LDKitError("cannot select %d layers: the session has students for %d layers" % (k, len(sds)),
                         hint="Train students for more layers (train.layers) or lower -k.")
    first = next(p for p in model.parameters() if p.is_floating_point())
    studs = _students_on(cfg, sds, model, dev, dtype=first.dtype)
    _, ev = _tokens(cfg, model)
    ids = ev[:windows].to(dev)
    base = _nll(model, ctrl, {}, ids, bs)
    out("selection: %d candidate layers, %d windows x %d tokens, teacher nll %.4f" % (len(studs), len(ids), ids.shape[1], base))
    single = {}
    for l in sorted(studs):
        single[l] = _nll(model, ctrl, {l: studs[l]}, ids, bs)
        out("  layer %2d alone: nll %.4f (%+.4f)" % (l, single[l], single[l] - base))
    ranking = sorted(single, key=lambda l: single[l])
    if method == "rank":
        chosen = sorted(ranking[:k])
        path_nll = None
    else:
        chosen, path_nll, left = [], [], set(studs)
        for step in range(k):
            best = min(left, key=lambda l: _nll(model, ctrl, {c: studs[c] for c in chosen + [l]}, ids, bs))
            chosen.append(best)
            left.discard(best)
            cur = _nll(model, ctrl, {c: studs[c] for c in chosen}, ids, bs)
            path_nll.append(cur)
            out("  greedy %2d/%d: + layer %2d -> %d layers, nll %.4f (%+.4f vs teacher)" % (step + 1, k, best, len(chosen), cur, cur - base))
        chosen = sorted(chosen)
    final = _nll(model, ctrl, {c: studs[c] for c in chosen}, ids, bs)
    res = {"k": k, "layers": chosen, "method": method, "windows": int(len(ids)), "seq_len": int(ids.shape[1]), "teacher_nll": base,
           "selected_nll": final, "selected_ratio": math.exp(final - base),
           "single": {str(l): single[l] for l in sorted(single)}, "greedy_path_nll": path_nll, "seconds": round(time.time() - t0, 1)}
    from .ckpt import atomic_write
    atomic_write(sess.f_selection, json.dumps(res, indent=1).encode())
    out("selected layers %s: independent students give perplexity x%.4f of the teacher (before healing)" % (chosen, res["selected_ratio"]))
    sess.journal("select", layers=chosen, ratio=res["selected_ratio"], method=method)
    if backends.is_gpu(dev) and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def _deploy_copy(studs, model):
    """The students exactly as they will be exported: a copy in the base model's dtype (fp16), no fp32 master weights."""
    import copy
    dt = next(p.dtype for p in model.parameters() if p.is_floating_point())
    return {l: copy.deepcopy(m).to(dt).eval() for l, m in studs.items()}


def _kl_eval(model, ctrl, studs, ids, bs):
    """(KL(teacher||hybrid) per token, hybrid nll, teacher nll), no gradients. `studs` are converted to the deployed dtype first, so
    these numbers describe the exported model, not the fp32 master weights."""
    studs = _deploy_copy(studs, model)
    kl = nh = nt = 0.0
    n = ntok = 0
    with torch.no_grad():
        for i in range(0, len(ids), bs):
            x = ids[i:i + bs]
            tl = model(input_ids=x, use_cache=False).logits.float()
            with ctrl.use(studs):
                hl = model(input_ids=x, use_cache=False).logits.float()
            if not torch.isfinite(hl).all():
                return float("inf"), float("inf"), float("inf")
            kl += float(F.kl_div(F.log_softmax(hl, -1), F.log_softmax(tl, -1), reduction="sum", log_target=True))
            tgt = x[:, 1:].reshape(-1)
            V = tl.size(-1)
            nt += float(F.cross_entropy(tl[:, :-1].reshape(-1, V), tgt, reduction="sum"))
            nh += float(F.cross_entropy(hl[:, :-1].reshape(-1, V), tgt, reduction="sum"))
            n += x.numel()
            ntok += tgt.numel()
            del tl, hl
    return kl / n, nh / ntok, nt / ntok


def heal(sess, layers=None, steps=3000, minutes=None, lr=2e-4, bs=2, which="best", warmup=30, eval_every=250, eval_windows=48,
         grad_clip=1.0, resume=True, out=print):
    """Joint KL fine-tuning of the chosen students inside the frozen fp16 hybrid. Writes healed.ldck (best validation KL only)."""
    t0 = time.time()
    if layers is None:
        if not os.path.exists(sess.f_selection):
            raise LDKitError("no layers given and no selection.json", hint="Run `ldkit select SESSION -k N` first, or pass --layers.")
        with open(sess.f_selection) as f:
            layers = json.load(f)["layers"]
    layers = sorted(int(x) for x in layers)
    src = "healed" if (resume and os.path.exists(sess.f_healed)) else which
    cfg, sds, model, dev, ctrl = _load(sess, src, out)
    missing = [l for l in layers if l not in sds]
    if missing:
        raise LDKitError("no student for layers %s in the %s checkpoint" % (missing, src))
    sds = {l: sds[l] for l in layers}
    studs = _students_on(cfg, sds, model, dev, dtype=None, train=True)      # fp32 master weights
    params = [p for m in studs.values() for p in m.parameters()]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    ttype = backends.torch_type(dev)
    scaler = torch.amp.GradScaler(ttype)
    train_ids, ev = _tokens(cfg, model)
    ev = ev[:eval_windows].to(dev)
    ebs = max(1, min(4, bs * 2))

    def snapshot():
        return {l: ckpt.to_cpu(m.state_dict()) for l, m in studs.items()}

    for m in studs.values():
        m.eval()
    kl0, nh0, nt0 = _kl_eval(model, ctrl, studs, ev, ebs)
    out("heal: layers %s, start: KL %.4f nats/token, hybrid ppl x%.4f of teacher (source: %s weights)" % (layers, kl0, math.exp(nh0 - nt0), src))
    best, best_sd, best_ratio = kl0, snapshot(), math.exp(nh0 - nt0)
    log = [{"step": 0, "kl": kl0, "ratio": best_ratio}]
    g = torch.Generator().manual_seed(4242)
    n_train = len(train_ids)
    skipped = run_skip = 0
    smooth = None
    step = 0
    reason = "finished %d steps" % steps
    while step < steps:
        if minutes and (time.time() - t0) / 60.0 > minutes:
            reason = "time budget of %.0f min reached" % minutes
            break
        idx = torch.randint(0, n_train, (bs,), generator=g)
        x = train_ids[idx].to(dev)
        with torch.no_grad():
            tl = model(input_ids=x, use_cache=False).logits.float()
            tlp = F.log_softmax(tl, -1)
            del tl
        cur = lr * min(1.0, (step + 1) / max(1, warmup)) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / max(1, steps))))
        for gp in opt.param_groups:
            gp["lr"] = cur
        for m in studs.values():
            m.train()
        opt.zero_grad(set_to_none=True)
        with ctrl.use(studs):
            with torch.autocast(ttype, dtype=torch.float16):
                hl = model(input_ids=x, use_cache=False).logits
        loss = F.kl_div(F.log_softmax(hl.float(), -1), tlp, reduction="sum", log_target=True) / x.numel()
        del hl, tlp
        if not torch.isfinite(loss):
            skipped += 1
            run_skip += 1
            if run_skip > 50:
                raise LDKitError("heal: loss is NaN/Inf for 50 batches in a row at step %d" % step,
                                 hint="Lower --lr (e.g. 1e-4). The best healed weights so far are kept.")
            step += 1
            continue
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(params, grad_clip)
        if not torch.isfinite(gn):
            skipped += 1
            run_skip += 1
            if run_skip > 200:
                raise LDKitError("heal: gradients are NaN/Inf for 200 steps in a row at step %d" % step, hint="Lower --lr.")
        else:
            run_skip = 0
        scaler.step(opt)
        scaler.update()
        step += 1
        smooth = float(loss.detach()) if smooth is None else 0.98 * smooth + 0.02 * float(loss.detach())
        if step % 25 == 0:
            out("heal step %d/%d  loss %.4f (avg %.4f)  lr %.2e  scale %.0f  skipped %d  %.1f min"
                % (step, steps, float(loss.detach()), smooth, cur, scaler.get_scale(), skipped, (time.time() - t0) / 60))
        if step % eval_every == 0 or step == steps:
            for m in studs.values():
                m.eval()
            kl, nh, nt = _kl_eval(model, ctrl, studs, ev, ebs)
            ratio = math.exp(nh - nt)
            better = kl < best * (1 - 1e-4)
            out("heal eval step %d: KL %.4f (start %.4f, best %.4f), ppl x%.4f%s" % (step, kl, kl0, best, ratio, "  *best*" if better else ""))
            log.append({"step": step, "kl": kl, "ratio": ratio})
            if better:
                best, best_sd, best_ratio = kl, snapshot(), ratio
                ckpt.save(sess.f_healed, {"students": best_sd, "meta": {"layers": layers}, "val": {"kl": best, "ratio": best_ratio},
                                          "step": step})
    for m in studs.values():
        m.eval()
    kl, nh, nt = _kl_eval(model, ctrl, studs, ev, ebs)
    if kl < best * (1 - 1e-4):
        best, best_sd, best_ratio = kl, snapshot(), math.exp(nh - nt)
        log.append({"step": step, "kl": kl, "ratio": best_ratio})
    ckpt.save(sess.f_healed, {"students": best_sd, "meta": {"layers": layers}, "val": {"kl": best, "ratio": best_ratio}, "step": step})
    res = {"layers": layers, "steps": step, "stopped": reason, "skipped_steps": skipped, "kl_before": kl0, "kl_after": best,
           "ratio_before": math.exp(nh0 - nt0), "ratio_after": best_ratio, "minutes": round((time.time() - t0) / 60, 1), "evals": log}
    ckpt.atomic_write(os.path.join(sess.path, "heal.json"), json.dumps(res, indent=1).encode())
    out("heal done (%s): KL %.4f -> %.4f, perplexity x%.4f -> x%.4f of the teacher; saved healed.ldck" %
        (reason, kl0, best, res["ratio_before"], best_ratio))
    sess.journal("heal", **{k: v for k, v in res.items() if k != "evals"})
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res
