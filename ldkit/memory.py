"""Memory safety: know what a model needs BEFORE touching its weights, and refuse instead of freezing the machine.

Structure and parameter count come from the config on the `meta` device (no weights are read or allocated), so inspecting
or pre-flighting a 1.7B model costs a few MB of RAM. Weights are only loaded after the check passes, and are loaded
straight onto the GPU (device_map) so they never sit fully in CPU RAM.
"""
import torch

from . import backends
from .errors import ModelLoadError

GIB = 2 ** 30
ITEMSIZE = {"float32": 4, "bfloat16": 2, "float16": 2}


def ram_available():
    """Bytes of RAM the kernel says can be given to a process without swapping (None if unknown)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        import psutil
        return psutil.virtual_memory().available
    except Exception:
        return None


def vram_free(device):
    """(free, total) bytes of accelerator memory, or None (cpu, or a backend that cannot report it)."""
    return backends.mem_info(device) if backends.is_gpu(device) else None


def resolve_dtype(name, device):
    """'auto' -> bf16 on GPUs that support it, else fp16; fp32 on CPU. Explicit names pass through."""
    if name != "auto":
        if name not in ITEMSIZE:
            raise ModelLoadError("unknown dtype '%s'" % name, hint="Use auto, bfloat16, float16 or float32.")
        return name
    if backends.is_gpu(device):
        return "bfloat16" if backends.bf16_supported(device) else "float16"
    return "float32"


def meta_model(mcfg):
    """The model's structure with no weights (zero RAM). Downloads/reads only config files."""
    from transformers import AutoConfig, AutoModelForCausalLM
    try:
        cfg = AutoConfig.from_pretrained(mcfg["name"], trust_remote_code=mcfg.get("trust_remote_code", False))
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=mcfg.get("trust_remote_code", False))
    except Exception as e:
        from .errors import explain
        raise ModelLoadError("cannot read the model structure of '%s': %s" % (mcfg["name"], e),
                             hint=explain(e) or "Check the name, or run `ldkit download <id>` first and use the local folder.")
    return model


def vocab_size(mcfg):
    """Vocabulary size without loading weights (None if it cannot be known before building the model)."""
    name = str(mcfg["name"])
    if name == "tiny":
        return mcfg["tiny"]["vocab"]
    if name.startswith("py:"):
        return None
    from transformers import AutoConfig
    try:
        cfg = AutoConfig.from_pretrained(name, trust_remote_code=mcfg.get("trust_remote_code", False))
        return (cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg).vocab_size
    except Exception:
        return None


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def check_fits(params, dtype, device, out=print, train_overhead_gib=1.0):
    """Raise ModelLoadError when the weights cannot fit where they are going; return a short report otherwise."""
    wbytes = params * ITEMSIZE[dtype]
    ram = ram_available()
    notes = []
    if backends.is_gpu(device):
        info = vram_free(device)
        if info is None:  # backend cannot report free memory (e.g. some MPS/XPU builds): cannot pre-check, proceed
            return ["cannot query free memory on %s; the OOM handler will lower the batch size if needed" % device]
        free, total = info
        need = wbytes * 1.05 + train_overhead_gib * GIB
        if wbytes * 1.05 > free:
            raise ModelLoadError(
                "model needs %.1f GiB of VRAM as %s but only %.1f GiB of %.1f GiB is free on %s"
                % (wbytes / GIB, dtype, free / GIB, total / GIB, device),
                hint="Close other GPU programs (`%s`), pick a smaller model (Qwen3-1.7B or 0.6B on an 8 GB card), or "
                     "use dtype bfloat16/float16 instead of float32. 4-bit loading is not implemented." % backends.SMI[backends.kind_of(device)])
        if need > free:
            notes.append("weights fit (%.1f GiB) but only %.1f GiB headroom is left for activations: use train.batch_size 1-2, "
                         "short train.seq_len and student.checkpoint: true" % (wbytes / GIB, (free - wbytes) / GIB))
        if ram is not None and ram < 1.0 * GIB:
            raise ModelLoadError("only %.2f GiB of system RAM is available" % (ram / GIB),
                                 hint="Close other programs (browser tabs, other VS Code windows). Weights stream to the GPU but "
                                      "need ~1 GiB of RAM to do it.")
    else:
        if ram is not None and wbytes * 1.3 > ram:
            raise ModelLoadError(
                "loading %.1f GiB of weights on the CPU needs about %.1f GiB but only %.1f GiB of RAM is available"
                % (wbytes / GIB, wbytes * 1.3 / GIB, ram / GIB),
                hint="This is what freezes machines. Use a GPU (model.device: cuda), a smaller model, or model.dtype: bfloat16 "
                     "(half the memory).")
    return notes


def _from_pretrained(name, dtype, **kw):
    from transformers import AutoModelForCausalLM
    import transformers
    td = getattr(torch, dtype)
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    key = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"  # older versions would silently ignore `dtype`
    return AutoModelForCausalLM.from_pretrained(name, **{key: td}, **kw)


def load_weights(mcfg, dtype, device):
    """Load weights directly onto `device` without a full CPU copy when `accelerate` is available."""
    kw = {"trust_remote_code": mcfg.get("trust_remote_code", False), "low_cpu_mem_usage": True}
    try:
        __import__("accelerate")   # presence check only
        have_acc = True
    except ImportError:
        have_acc = False
    if have_acc and device != "cpu":
        return _from_pretrained(mcfg["name"], dtype, device_map={"": backends.device_map_name(device)}, **kw)
    model = _from_pretrained(mcfg["name"], dtype, **kw)  # CPU path (or no accelerate): checked to fit by the caller
    return model.to(device)
