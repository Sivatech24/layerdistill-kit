"""Load a causal LM: a tiny random Qwen3-style model ('tiny', for verification), a Python-defined model, or any HF id /
local folder. HF models are size-checked on the meta device first and then loaded straight onto the target device."""
import gc

import torch

from . import memory
from .errors import ModelLoadError, explain


def pick_device(name):
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise ModelLoadError("model.device=%s but CUDA is not available" % name,
                             hint="Set model.device: cpu (or auto), or fix the driver (`nvidia-smi`).")
    return name


def load_model(mcfg, out=print):
    device = pick_device(mcfg["device"])
    name = str(mcfg["name"])
    try:
        from transformers import Qwen3Config, Qwen3ForCausalLM
    except ImportError as e:
        raise ModelLoadError("transformers not installed: %s" % e, hint="pip install transformers")
    try:
        if name.startswith("py:"):
            from .student import import_callable
            model = import_callable(name[3:])(mcfg)  # build_model(model_cfg) -> HF-style causal LM
            model = model.to(device)
        elif name == "tiny":
            t = mcfg["tiny"]
            torch.manual_seed(0)
            cfg = Qwen3Config(vocab_size=t["vocab"], hidden_size=t["hidden"], intermediate_size=t["hidden"] * 2,
                              num_hidden_layers=t["layers"], num_attention_heads=t["heads"],
                              num_key_value_heads=t["heads"], head_dim=t["hidden"] // t["heads"],
                              max_position_embeddings=1024)
            model = Qwen3ForCausalLM(cfg).to(getattr(torch, memory.resolve_dtype(
                "float32" if mcfg["dtype"] == "auto" else mcfg["dtype"], "cpu"))).to(device)
        else:
            dtype = memory.resolve_dtype(mcfg["dtype"], device)
            meta = memory.meta_model(mcfg)
            for note in memory.check_fits(memory.n_params(meta), dtype, device):
                out("note: " + note)
            del meta
            gc.collect()
            model = memory.load_weights(mcfg, dtype, device)
    except ModelLoadError:
        raise
    except Exception as e:
        raise ModelLoadError("could not load model '%s': %s" % (name, e), hint=explain(e))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, device
