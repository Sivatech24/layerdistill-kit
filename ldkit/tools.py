"""Session inspection helpers: inspect model, doctor, verify, evaluate, export."""
import os
import platform
import shutil
import sys
import tempfile

import torch

from . import backends, ckpt
from .adapters import HybridController, text_cfg
from .errors import LDKitError
from .student import build_student


def inspect_model(mcfg, out=print):
    """Describe the model WITHOUT loading weights (meta device: a few MB of RAM even for a 30B model)."""
    from . import memory
    name = str(mcfg["name"])
    if name == "tiny" or name.startswith("py:"):
        from .modelio import load_model
        model, _ = load_model(dict(mcfg, device="cpu"))
    else:
        model = memory.meta_model(mcfg)
    ctrl = HybridController(model, mcfg.get("layers_path"), mcfg.get("attn_attr"))
    c = text_cfg(model)
    n = memory.n_params(model)
    out("model          : %s (%s)  %.2fB parameters" % (name, type(model).__name__, n / 1e9))
    out("layers path    : %s  (%d decoder layers)" % (ctrl.layers_path, ctrl.n_layers))
    out("hidden / vocab : %d / %d" % (c.hidden_size, c.vocab_size))
    out("attention attr : %s" % ctrl.attn_attr)
    a = ctrl.attn(0)
    out("attention/layer: %.2fM params, %s" % (sum(p.numel() for p in a.parameters()) / 1e6, type(a).__name__))
    kvh = getattr(c, "num_key_value_heads", c.num_attention_heads)
    hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    out("KV cache       : %d bytes per token per layer (fp16)" % (2 * kvh * hd * 2))
    bad = [i for i in range(ctrl.n_layers) if not hasattr(ctrl.layers[i], ctrl.attn_attr)]
    out("non-attention layers (cannot be targets): %s" % (bad or "none"))
    ram = memory.ram_available()
    out("this machine   : RAM available %s" % ("%.1f GiB" % (ram / memory.GIB) if ram else "unknown"))
    gpu = None
    dev = backends.resolve("auto")
    if backends.is_gpu(dev):
        mi = backends.mem_info(dev)
        out("                  %s (%s)%s" % (backends.device_name(dev), backends.kind_of(dev),
                                           ", memory free %.1f / %.1f GiB" % (mi[0] / memory.GIB, mi[1] / memory.GIB) if mi else ""))
        gpu = mi[0] if mi else None
    else:
        out("                  no GPU detected (CPU only)")
    for dt in ("bfloat16", "float32"):
        w = n * memory.ITEMSIZE[dt]
        verdict = []
        if gpu is not None:
            verdict.append("GPU %s" % ("fits" if w * 1.05 + memory.GIB <= gpu else "does NOT fit"))
        if ram:
            verdict.append("CPU-RAM %s" % ("fits" if w * 1.3 <= ram else "does NOT fit (would freeze the machine)"))
        out("weights as %-8s %.1f GiB -> %s" % (dt, w / memory.GIB, ", ".join(verdict) or "n/a"))
    return ctrl.n_layers, c.hidden_size


def devices(out=print):
    """List every usable accelerator and what `auto` would pick."""
    bi = backends.build_info()
    out("PyTorch %s  (CUDA build: %s, ROCm/HIP build: %s)" % (bi["torch"], bi["cuda"] or "no", bi["hip"] or "no"))
    rows = backends.describe_all()
    pick = backends.resolve("auto")
    for r in rows:
        mem = "%.1f GiB (%.1f free)" % (r["total_gib"], r["free_gib"]) if r["total_gib"] else "-"
        out("  %-8s %-6s %-34s mem %-20s bf16 %-3s%s" % (r["device"], r["kind"], r["name"][:34], mem, "yes" if r["bf16"] else "no",
                                                    "   <- auto" if r["device"] == pick or (pick in ("cuda", "xpu") and r["device"] == pick + ":0") else ""))
    if rows[0]["kind"] == "cpu":
        out("  no GPU found. NVIDIA/AMD need a matching PyTorch build (CUDA/ROCm); Intel needs the XPU build + oneAPI runtime.")
    return rows


def doctor(out=print):
    out("python %s on %s" % (platform.python_version(), platform.platform()))
    out("torch %s" % torch.__version__)
    try:
        import transformers
        out("transformers %s" % transformers.__version__)
    except ImportError:
        out("transformers: MISSING (pip install transformers)")
    devices(out)
    try:
        __import__("mamba_ssm")   # presence check (also catches a broken install)
        out("mamba_ssm: present (fused scan used automatically after a numerical self-check)")
    except Exception:
        out("mamba_ssm: absent (portable PyTorch scan is used)")
    for mod, why in (("accelerate", "loads weights straight onto the GPU"), ("datasets", "needed for data.source: hf"),
                     ("safetensors", "export")):
        try:
            __import__(mod)
            out("%s: present" % mod)
        except ImportError:
            out("%s: MISSING (%s)  pip install %s" % (mod, why, mod))
    out("toolchains (informational; training itself needs none): %s" % (", ".join(
        "%s=%s" % (t, "yes" if shutil.which(t) else "no") for t in ("nvcc", "hipcc", "icpx", "sycl-ls")) ))
    d = tempfile.mkdtemp()
    try:
        ckpt.save(os.path.join(d, "t.ldck"), {"x": torch.ones(3)})
        ckpt.load(os.path.join(d, "t.ldck"))
        out("atomic checkpoint write/verify: ok (%s)" % ("fsync dir ok" if sys.platform != "win32" else "dir fsync n/a"))
    finally:
        shutil.rmtree(d, ignore_errors=True)
    free = shutil.disk_usage(".").free / 2**30
    out("free disk here: %.1f GiB%s" % (free, "  (LOW)" if free < 2 else ""))


def verify(sess, out=print):
    bad = 0
    for step, p in sess.list_ckpts():
        try:
            ckpt.load(p)
            out("step %-8d ok" % step)
        except LDKitError as e:
            bad += 1
            out("step %-8d CORRUPT: %s" % (step, e))
    if os.path.exists(sess.f_best):
        try:
            b = ckpt.load(sess.f_best)
            out("best.ldck   ok   val=%s" % {k: round(v, 5) for k, v in b["val"].items()})
        except LDKitError as e:
            bad += 1
            out("best.ldck   CORRUPT: %s" % e)
    return bad


def _students(sess, which):
    cfg = sess.read_config()
    if which == "healed":
        if not os.path.exists(sess.f_healed):
            raise LDKitError("this session has no healed checkpoint", hint="Run `ldkit heal %s` first." % sess.path)
        sd = ckpt.load(sess.f_healed)["students"]
    elif which == "best":
        if not os.path.exists(sess.f_best):
            raise LDKitError("this session has no best checkpoint yet (no evaluation has completed)",
                             hint="Run `ldkit status %s` to see why training stopped, fix it, and `ldkit train` again." % sess.path)
        obj = ckpt.load(sess.f_best)
        sd = obj["students"]
    else:
        step, o = sess.latest_valid()
        if o is None:
            raise LDKitError("no valid checkpoint in session")
        sd = o["students"]
    return cfg, {int(l): s for l, s in sd.items()}


def evaluate(sess, which="best", out=print):
    from .modelio import load_model
    cfg, sds = _students(sess, which)
    model, dev = load_model(cfg["model"])
    ctrl = HybridController(model, cfg["model"]["layers_path"], cfg["model"]["attn_attr"])
    studs = {}
    for l, sd in sds.items():
        m = build_student(text_cfg(model).hidden_size, cfg["student"]).to(dev)
        m.load_state_dict(sd)
        studs[l] = m.eval()
    g = torch.Generator().manual_seed(1234)
    ev = torch.randint(0, text_cfg(model).vocab_size, (8, cfg["train"]["seq_len"]), generator=g)
    if cfg["data"]["source"] != "random":
        from . import data as datamod
        _, ev = datamod.build(cfg, text_cfg(model).vocab_size, cfg["train"]["seq_len"])
    from .evaluate import compare_stream
    res = compare_stream(model, ctrl, studs, ev, 2, dev)
    out("teacher : ppl %.3f" % res["teacher_ppl"])
    out("hybrid  : ppl %.3f  KL %.4f  top-1 agree %.1f%%  (converted layers %s, weights: %s)" % (
        res["ppl"], res["kl_to_teacher"], 100 * res["top1_agree"], sorted(studs), which))
    return res


def export(sess, which, path, out=print):
    cfg, sds = _students(sess, which)
    obj = {"layers": sorted(sds), "student_cfg": {k: cfg["student"][k] for k in cfg["student"]},
           "model": cfg["model"]["name"], "students": {str(l): sd for l, sd in sds.items()}}
    torch.save(obj, path)
    out("wrote %s (%d student layers, %s weights). Load with torch.load(..., weights_only=True)." % (path, len(sds), which))
    try:
        from safetensors.torch import save_file
        flat = {"layer%d.%s" % (l, k): v.contiguous() for l, sd in sds.items() for k, v in sd.items()}
        sp = os.path.splitext(path)[0] + ".safetensors"
        save_file(flat, sp)
        out("wrote %s" % sp)
    except ImportError:
        pass
