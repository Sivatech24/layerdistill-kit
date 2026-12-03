"""Per-layer distillation: train a Mamba student to reproduce the teacher attention module's output."""
import time

import torch
import torch.nn.functional as F

from .adapters import capture, text_cfg
from .errors import DistillError
from .mamba import MambaBlock


def layer_loss(pred, tgt, kind):
    pred, tgt = pred.float(), tgt.float()
    mse = F.mse_loss(pred, tgt) / (tgt.pow(2).mean() + 1e-8)  # scale-free: 1.0 == predicting zero
    if kind == "mse":
        return mse
    cos = 1 - F.cosine_similarity(pred, tgt, dim=-1).mean()
    return cos if kind == "cos" else mse + cos


def distill_layer(model, ctrl, layer, train_ids, scfg, dcfg, device, log=print):
    d_model = text_cfg(model).hidden_size
    student = MambaBlock(d_model, scfg["d_state"], scfg["d_conv"], scfg["expand"], checkpoint=scfg["checkpoint"]).to(device)
    torch.manual_seed(dcfg["seed"] + layer)
    opt = torch.optim.AdamW(student.parameters(), lr=dcfg["lr"], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=dcfg["steps"], eta_min=dcfg["lr"] * 0.05)
    bs, hist, t0 = dcfg["batch_size"], [], time.time()
    # Teacher activations are cached once: the teacher is frozen, so recomputing it every step is waste.
    X, Y = [], []
    for i in range(0, len(train_ids), bs):
        x, y = capture(model, ctrl, layer, train_ids[i:i + bs].to(device))
        X.append(x.float().cpu()), Y.append(y.float().cpu())
    X, Y = torch.cat(X), torch.cat(Y)
    if not (torch.isfinite(X).all() and torch.isfinite(Y).all()):
        raise DistillError("teacher activations at layer %d contain NaN/Inf" % layer,
                           hint="Load the model in float32/bfloat16 (float16 can overflow) and check the weights.")
    g = torch.Generator().manual_seed(dcfg["seed"])
    student.train()
    for step in range(dcfg["steps"]):
        idx = torch.randint(0, len(X), (min(bs, len(X)),), generator=g)
        loss = layer_loss(student(X[idx].to(device)), Y[idx].to(device), dcfg["loss"])
        if not torch.isfinite(loss):
            raise DistillError("loss became NaN/Inf at step %d (layer %d)" % (step, layer),
                               hint="Lower distill.lr (try 5e-4) or use distill.loss: mse.")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step(), sched.step()
        hist.append(float(loss.detach()))
        if step % max(1, dcfg["steps"] // 5) == 0 or step == dcfg["steps"] - 1:
            log("  layer %d step %4d/%d loss %.4f" % (layer, step + 1, dcfg["steps"], hist[-1]))
    student.eval()
    return student, {"layer": layer, "loss_first": hist[0], "loss_last": hist[-1],
                     "loss_min": min(hist), "seconds": time.time() - t0, "history": hist[::max(1, len(hist) // 100)]}
