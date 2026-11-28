"""One place that knows which accelerator is in use. Everything else asks this module instead of calling torch.cuda.*.

Supported through PyTorch's own backends (no vendor kernels of our own):
    cuda  NVIDIA            torch.cuda
    rocm  AMD (HIP)         torch.cuda  (the ROCm build of PyTorch exposes HIP through the `cuda` device type)
    xpu   Intel GPUs        torch.xpu   (SYCL / oneAPI under the hood)
    mps   Apple silicon     torch.mps
    cpu   everything else
The model, student and scan use only standard tensor ops (linear, conv1d, einsum, cumsum, exp, softplus), which every one of
these backends implements. The optional fused `mamba_ssm` scan is CUDA/ROCm only and is skipped elsewhere.
"""
import torch

from .errors import BackendError

ORDER = ("cuda", "xpu", "mps")  # what `auto` tries first (cuda covers ROCm builds)
ALIASES = {"gpu": "auto", "nvidia": "cuda", "rocm": "cuda", "hip": "cuda", "amd": "cuda", "sycl": "xpu", "intel": "xpu",
           "metal": "mps", "apple": "mps"}
SMI = {"cuda": "nvidia-smi", "rocm": "rocm-smi", "xpu": "xpu-smi (or `sycl-ls`)", "mps": "Activity Monitor", "cpu": "top"}
GIB = 2 ** 30


def is_rocm():
    return getattr(torch.version, "hip", None) is not None


def _xpu():
    return getattr(torch, "xpu", None)


def _mps():
    return getattr(torch, "mps", None)


def has_cuda():
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def has_xpu():
    try:
        return _xpu() is not None and bool(_xpu().is_available())
    except Exception:
        return False


def has_mps():
    try:
        return bool(torch.backends.mps.is_available())
    except Exception:
        return False


def kind_of(device):
    """'cuda:0' -> 'cuda' or 'rocm'; 'xpu:1' -> 'xpu'."""
    t = str(device).split(":")[0]
    return ("rocm" if is_rocm() else "cuda") if t == "cuda" else t


def torch_type(device):
    return str(device).split(":")[0]


def is_gpu(device):
    return torch_type(device) in ("cuda", "xpu", "mps")


def _module(device):
    return {"cuda": torch.cuda, "xpu": _xpu(), "mps": _mps()}.get(torch_type(device))


def _install_hint(t):
    if t == "cuda":
        if getattr(torch.version, "cuda", None) is None and not is_rocm():
            return ("This PyTorch is a CPU-only build. Install the build for your GPU first (NVIDIA: a CUDA build; AMD: a ROCm "
                    "build, Linux only) from https://pytorch.org/get-started/locally/, then re-run `ldkit doctor`.")
        return "A PyTorch GPU build is installed but no GPU is usable: check the driver with `%s`." % SMI[kind_of("cuda")]
    if t == "xpu":
        return ("Intel GPU support needs an Intel GPU driver + the oneAPI runtime and a PyTorch build with XPU support "
                "(https://pytorch.org/docs/stable/notes/get_start_xpu.html). Check with `sycl-ls`.")
    if t == "mps":
        return "MPS needs Apple silicon (or an AMD GPU on macOS) and a macOS-native PyTorch build."
    return "Use model.device: cpu or auto."


def resolve(name):
    """User-facing device name -> torch device string, validated. 'auto' prefers cuda/rocm, then xpu, then mps, then cpu."""
    n = ALIASES.get(str(name).strip().lower(), str(name).strip().lower())
    if n == "auto":
        for t in ORDER:
            if {"cuda": has_cuda, "xpu": has_xpu, "mps": has_mps}[t]():
                return t
        return "cpu"
    t, _, idx = n.partition(":")
    if t not in ("cpu", "cuda", "xpu", "mps"):
        raise BackendError("unknown device '%s'" % name, hint="Use auto, cpu, cuda[:N], rocm, xpu[:N] (Intel/SYCL) or mps.")
    if t == "rocm":
        t = "cuda"
    if t == "cpu":
        return "cpu"
    ok = {"cuda": has_cuda, "xpu": has_xpu, "mps": has_mps}[t]()
    if not ok:
        raise BackendError("device '%s' requested but that accelerator is not available" % name, hint=_install_hint(t))
    if idx:
        if not idx.isdigit() or int(idx) >= count(t):
            raise BackendError("device '%s': index out of range (%d device(s) of type %s)" % (name, count(t), t),
                               hint="Run `ldkit devices` to list them.")
    return n


def count(t):
    try:
        return {"cuda": torch.cuda.device_count, "xpu": lambda: _xpu().device_count(), "mps": lambda: 1}[t]()
    except Exception:
        return 0


def device_name(device):
    t = torch_type(device)
    try:
        if t == "cuda":
            return torch.cuda.get_device_name(device)
        if t == "xpu":
            return _xpu().get_device_name(device)
        if t == "mps":
            return "Apple GPU (MPS)"
    except Exception:
        pass
    return t


def mem_info(device):
    """(free_bytes, total_bytes) or None when the backend cannot say."""
    t = torch_type(device)
    try:
        if t == "cuda":
            return torch.cuda.mem_get_info(torch.device(device))
        if t == "xpu":
            m = _xpu()
            if hasattr(m, "mem_get_info"):
                return m.mem_get_info(torch.device(device))
            total = m.get_device_properties(device).total_memory
            return max(0, total - m.memory_reserved(device)), total
        if t == "mps":
            m = _mps()
            if hasattr(m, "recommended_max_memory") and hasattr(m, "driver_allocated_memory"):
                total = m.recommended_max_memory()
                return max(0, total - m.driver_allocated_memory()), total
    except Exception:
        return None
    return None


def synchronize(device):
    m = _module(device)
    if m is not None:
        try:
            m.synchronize(device) if torch_type(device) != "mps" else m.synchronize()
        except Exception:
            pass


def empty_cache(device):
    m = _module(device)
    if m is not None and hasattr(m, "empty_cache"):
        try:
            m.empty_cache()
        except Exception:
            pass


def bf16_supported(device):
    t = torch_type(device)
    try:
        if t == "cuda":
            return bool(torch.cuda.is_bf16_supported())
        if t == "xpu":
            m = _xpu()
            return bool(m.is_bf16_supported()) if hasattr(m, "is_bf16_supported") else True
    except Exception:
        return False
    return False  # mps/cpu: stay in fp16/fp32


def oom_types():
    return tuple(x for x in (getattr(torch, "OutOfMemoryError", None), getattr(torch.cuda, "OutOfMemoryError", None),
                             getattr(getattr(torch, "xpu", None), "OutOfMemoryError", None)) if isinstance(x, type))


def device_map_name(device):
    """What accelerate/transformers want for a single-device map ('cuda' -> 'cuda:0')."""
    t = torch_type(device)
    return device if (":" in str(device) or t in ("cpu", "mps")) else "%s:0" % t


def describe_all():
    """One row per usable accelerator, for `ldkit devices` / doctor."""
    rows = []
    for t, have in (("cuda", has_cuda), ("xpu", has_xpu)):
        if have():
            for i in range(count(t)):
                d = "%s:%d" % (t, i)
                mi = mem_info(d)
                rows.append({"device": d, "kind": kind_of(d), "name": device_name(d),
                             "total_gib": round(mi[1] / GIB, 1) if mi else None, "free_gib": round(mi[0] / GIB, 1) if mi else None,
                             "bf16": bf16_supported(d)})
    if has_mps():
        mi = mem_info("mps")
        rows.append({"device": "mps", "kind": "mps", "name": device_name("mps"),
                     "total_gib": round(mi[1] / GIB, 1) if mi else None, "free_gib": round(mi[0] / GIB, 1) if mi else None,
                     "bf16": False})
    rows.append({"device": "cpu", "kind": "cpu", "name": "CPU", "total_gib": None, "free_gib": None, "bf16": False})
    return rows


def build_info():
    return {"torch": torch.__version__, "cuda": getattr(torch.version, "cuda", None), "hip": getattr(torch.version, "hip", None),
            "xpu": has_xpu() or _xpu() is not None and hasattr(torch.version, "xpu")}
