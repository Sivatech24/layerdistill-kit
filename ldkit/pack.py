"""`ldkit pack`: turn a trained session into a STANDALONE model folder, laid out like a downloaded Hugging Face model.

    <out>/
        config.json                    base config + the hybrid description (which layers are Mamba, student sizes)
        model.safetensors              teacher weights (converted layers' attention removed) + the trained Mamba students
        generation_config.json, tokenizer files
        configuration_ldkit_hybrid.py  \\  small loader code; the folder needs only `transformers` + `torch`, not ldkit
        modeling_ldkit_hybrid.py       /
        ldkit_mamba_core.py            the Mamba block (a verbatim copy of ldkit/mamba.py)
        ldkit_hybrid.json              provenance: session, step, losses, sha256 of every file
        README.md

    model = AutoModelForCausalLM.from_pretrained(out, trust_remote_code=True)

The base model stays a separate download. Packing never edits it.
"""
import hashlib
import json
import os
import time

from . import __version__
from .errors import LDKitError

HYBRID_TYPE = "ldkit_hybrid"
CFG_FILE = "configuration_ldkit_hybrid.py"
MODEL_FILE = "modeling_ldkit_hybrid.py"
CORE_FILE = "ldkit_mamba_core.py"

CONFIG_SRC = '''"""Configuration of an ldkit hybrid model: the base architecture's config plus a description of the Mamba layers."""
from transformers import @@BASE_CFG@@


class LDKitHybridConfig(@@BASE_CFG@@):
    model_type = "ldkit_hybrid"

    def __init__(self, ldkit_hybrid=None, **kwargs):
        super().__init__(**kwargs)
        self.ldkit_hybrid = dict(ldkit_hybrid or {})
'''

MODEL_SRC = '''"""@@BASE_MODEL@@ whose attention sublayers at the listed positions are replaced by trained Mamba blocks (made with ldkit).

Needs only `transformers` and `torch`. Limits: one sequence at a time or equal-length prompts (no padding-aware state), no beam search.
Plain forward() calls (perplexity, scoring) are stateless and exact; generate() decodes the Mamba layers one token at a time from a
recurrent state (cost independent of context length) unless layer 0 is converted, in which case it recomputes without a cache.
"""
import warnings

import torch
import torch.nn as nn
from transformers import @@BASE_MODEL@@

from .configuration_ldkit_hybrid import LDKitHybridConfig
from .ldkit_mamba_core import MambaBlock


class _Mixer(nn.Module):
    """Sits where `self_attn` was. Ignores masks, rotary embeddings and the KV cache."""

    def __init__(self, student):
        super().__init__()
        self.student = student
        self.stateful = False
        self.state = None

    def forward(self, hidden_states=None, *args, **kwargs):
        if hidden_states is None:
            hidden_states = args[0]
        if self.stateful:
            if self.state is None or hidden_states.shape[1] > 1:      # prefill: the whole prompt
                out, self.state = self.student.forward_with_state(hidden_states)
            else:                                                       # decode: one token on the kept state
                out, self.state = self.student.step(hidden_states[:, 0], self.state)
                out = out.unsqueeze(1)
        else:
            out = self.student(hidden_states)
        return out.to(hidden_states.dtype), None


def _get(obj, path):
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


class LDKitHybridForCausalLM(@@BASE_MODEL@@):
    config_class = LDKitHybridConfig

    def __init__(self, config):
        super().__init__(config)
        h = config.ldkit_hybrid
        layers = _get(self, h["layers_path"])
        sc = h["student"]
        self._ldkit_attn = h["attn_attr"]
        self._ldkit_layers = sorted(int(i) for i in h["layers"])
        self._ldkit_sdtype = sc.get("dtype", "float32")
        old = torch.get_default_dtype()
        if self._ldkit_sdtype == "float32":
            torch.set_default_dtype(torch.float32)
        try:
            for i in self._ldkit_layers:
                blk = MambaBlock(config.hidden_size, sc["d_state"], sc["d_conv"], sc["expand"], dt_rank=sc.get("dt_rank"),
                                 chunk=sc.get("chunk", 4), checkpoint=False, backend=sc.get("backend", "auto"))
                if self._ldkit_sdtype != "float32":
                    blk = blk.to(torch.get_default_dtype())          # follows the dtype the model is being loaded in
                setattr(layers[i], self._ldkit_attn, _Mixer(blk))
        finally:
            torch.set_default_dtype(old)
        # The Mamba parameters were trained in float32: keep them there when the rest is loaded as bf16/fp16. Set on the instance, after
        # the swap: older transformers check the list inside super().__init__(), before the "student" modules exist.
        if self._ldkit_sdtype == "float32":
            self._keep_in_fp32_modules = ["student"]
            self._keep_in_fp32_modules_strict = ["student"]
        self._ldkit_dtype_checked = False

    # -- helpers ------------------------------------------------------------------------------------------------------------------
    def _ldkit_mixers(self):
        layers = _get(self, self.config.ldkit_hybrid["layers_path"])
        return [getattr(layers[i], self._ldkit_attn) for i in self._ldkit_layers]

    def reset_states(self):
        for m in self._ldkit_mixers():
            m.state = None

    def _ldkit_check_dtype(self):
        if self._ldkit_dtype_checked:
            return
        self._ldkit_dtype_checked = True
        want = torch.float32
        if self._ldkit_sdtype == "float16":                  # half-precision export: the Mamba layers follow the base weights
            want = next(p.dtype for n, p in self.named_parameters() if ".student." not in n and p.is_floating_point())
        bad = sorted({str(p.dtype) for m in self._ldkit_mixers() for p in m.student.parameters() if p.dtype != want})
        if bad:
            warnings.warn("the Mamba layers were loaded as %s, not %s; results can differ from the trained model. Update "
                          "transformers, or load with dtype=torch.%s." % (", ".join(bad), str(want).replace("torch.", ""), self._ldkit_sdtype))

    def forward(self, *args, **kwargs):
        self._ldkit_check_dtype()
        return super().forward(*args, **kwargs)

    # -- generation ---------------------------------------------------------------------------------------------------------------
    def generate(self, *args, **kwargs):
        nb = kwargs.get("num_beams", getattr(self.generation_config, "num_beams", 1)) or 1
        if nb > 1:
            raise ValueError("beam search is not supported by this hybrid model (the recurrent state is not re-ordered)")
        mask = kwargs.get("attention_mask")
        if mask is not None and mask.shape[0] > 1 and not bool(mask.all()):
            raise ValueError("padded batches are not supported (the Mamba layers do not read the attention mask): "
                             "generate one prompt at a time, or use equal-length prompts")
        use_cache = kwargs.get("use_cache", True)
        if 0 in self._ldkit_layers:       # the cache bookkeeping reads layer 0, so a converted layer 0 needs the uncached path
            kwargs["use_cache"] = use_cache = False
        mixers = self._ldkit_mixers()
        for m in mixers:
            m.stateful, m.state = bool(use_cache), None
        try:
            return super().generate(*args, **kwargs)
        finally:
            for m in mixers:
                m.stateful, m.state = False, None
'''

README = """# {title}

A hybrid of **{base}**: {n} of its {total} attention layers ({layers}) are replaced by trained Mamba (selective state-space)
blocks. Everything else is the original model's weights, unchanged. Made with ldkit {ver} from the session `{session}`
(step {step}, `{which}` weights).

## Use

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("{folder}", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained("{folder}", trust_remote_code=True, dtype="auto").to("cuda")
ids = tok("The capital of France is", return_tensors="pt").to("cuda")
print(tok.decode(model.generate(**ids, max_new_tokens=30, do_sample=False)[0]))
```

Needs `transformers` and `torch` only (the loader code is in this folder; `ldkit` is not required). Compare it with the base
model by running the same prompts and scoring text through both (see `ldkit_hybrid.json` for the training numbers).

## Limits

* One prompt at a time (or equal-length prompts): the Mamba layers do not read the attention mask. Beam search is refused.
* `forward()` is stateless and exact. `generate()` decodes the Mamba layers from a recurrent state; if layer 0 is converted it
  recomputes without a cache (slower).
* The Mamba weights are stored in the dtype named by `student_dtype` in `ldkit_hybrid.json` (float16 = the whole model is half
  precision; float32 = kept in float32 on load, `_keep_in_fp32_modules_strict`). If you see a warning that they were loaded in another
  dtype, update `transformers`.
* On a CUDA GPU with `triton` installed the Mamba layers use a fused scan kernel (state kept in float32 registers), after a one-time
  check against the portable PyTorch scan; otherwise the portable scan is used. Set `ldkit_hybrid.student.backend` to `"portable"` in
  config.json to forbid the kernel.
* The base model is a separate model and is not part of this folder. Respect its licence.

Provenance and a sha256 of every file: `ldkit_hybrid.json`.
"""


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def _class_names(model):
    import transformers
    mname, cname = type(model).__name__, type(model.config).__name__
    for n in (mname, cname):
        if getattr(transformers, n, None) is None:
            raise LDKitError("cannot pack %s: %s is not importable from `transformers`" % (mname, n),
                             hint="pack supports models whose classes ship with transformers (Llama, Qwen, Mistral, Gemma, Phi ...). "
                                  "Use `ldkit export` for the student weights of a custom model.")
    return mname, cname


def _stud_tensor(v, students_dtype):
    import torch
    v = v.detach().cpu()
    if v.is_floating_point():
        v = v.to(torch.float16 if students_dtype == "float16" else torch.float32)
    return v.contiguous()


def _dtype_name(t):
    return str(t).replace("torch.", "")


def _read_core():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mamba.py")
    with open(path, encoding="utf-8") as f:
        return f.read()


def _merge_students(sessions, which, only=None):
    """Students of one or more sessions of the SAME teacher, merged into one {layer: state_dict}. Layers must not overlap."""
    from .tools import _students
    cfg, sds, names, steps = None, {}, [], []
    for s in sessions:
        c, d = _students(s, which)
        if only is not None:
            miss = sorted(set(only) - set(d)) if len(sessions) == 1 else []
            if miss:
                raise LDKitError("layers %s have no trained student in %s" % (miss, os.path.basename(s.path.rstrip("/"))),
                                 hint="Available layers: %s" % sorted(d))
            d = {l: v for l, v in d.items() if l in set(only)}
        if cfg is None:
            cfg = c
        else:
            for k in ("name", "layers_path", "attn_attr"):
                if c["model"].get(k) != cfg["model"].get(k):
                    raise LDKitError("cannot merge sessions: model.%s differs (%r and %r)" % (k, cfg["model"].get(k), c["model"].get(k)),
                                     hint="Only sessions trained on the same teacher can be packed into one model.")
            skip = ("chunk", "checkpoint", "backend", "custom")
            sa = {k: v for k, v in cfg["student"].items() if k not in skip}
            sb = {k: v for k, v in c["student"].items() if k not in skip}
            if sa != sb:
                raise LDKitError("cannot merge sessions: the Mamba students have different shapes (%s and %s)" % (sa, sb),
                                 hint="Train the sessions with the same student settings.")
        clash = sorted(set(sds) & set(d))
        if clash:
            raise LDKitError("cannot merge sessions: layer(s) %s are converted in more than one session" % clash,
                             hint="Give each session different train.layers.")
        sds.update(d)
        names.append(os.path.basename(s.path.rstrip("/")))
        steps.append(s.read_state().get("step"))
    return cfg, sds, names, steps


def pack(sess, out_dir, which="best", dtype=None, device=None, chunk=4, verify=True, out=print, students_dtype="float32", layers=None):
    """Write the standalone hybrid model folder. Returns a dict describing it. `sess` is one session or a list of sessions of the
    same teacher with different converted layers (their students are merged into ONE model). `dtype`: dtype of the base weights
    (default: the one the session loads the teacher in); `students_dtype`: "float32" (default) or "float16" (the whole model in half
    precision); `layers`: pack only these converted layers; `chunk`: scan chunk of the packed Mamba layers (smaller = less memory,
    same numbers)."""
    import gc

    import torch
    from safetensors.torch import save_file

    from .adapters import HybridController, text_cfg
    from .compare import load_tokenizer
    from .modelio import load_model
    from .student import build_student

    sessions = list(sess) if isinstance(sess, (list, tuple)) else [sess]
    if students_dtype not in ("float32", "float16"):
        raise LDKitError("students_dtype must be float32 or float16")
    cfg, sds, sess_names, sess_steps = _merge_students(sessions, which, layers)
    if len(sessions) > 1:
        out("merging %d sessions (%s) into one model: layers %s" % (len(sessions), ", ".join(sess_names), sorted(sds)))
        out("note: these students were trained separately, each on the teacher's own layer inputs; the merged model has not been "
            "measured yet, so evaluate it before relying on it")
    if cfg["student"].get("custom"):
        raise LDKitError("pack supports the built-in Mamba student only (this session uses student.custom)",
                         hint="Use `ldkit export` for the weights of a custom student.")
    mcfg = dict(cfg["model"])
    if dtype:
        mcfg["dtype"] = dtype
    if device:
        mcfg["device"] = device
    if os.path.exists(out_dir) and os.listdir(out_dir):
        raise LDKitError("output folder %s already exists and is not empty" % out_dir, hint="Choose a new folder or delete this one.")
    os.makedirs(out_dir, exist_ok=True)

    out("loading the teacher ...")
    model, dev = load_model(mcfg, out=out)
    if text_cfg(model) is not model.config:
        raise LDKitError("pack supports text-only models; %s wraps a separate text decoder" % type(model).__name__,
                         hint="Pack a text-only checkpoint of the model, or use `ldkit export`.")
    mname, cname = _class_names(model)
    ctrl = HybridController(model, mcfg["layers_path"], mcfg["attn_attr"])
    layers = sorted(sds)
    for i in layers:
        ctrl.check_index(i)
    hidden = text_cfg(model).hidden_size
    studs = {}
    for l, sd in sds.items():
        m = build_student(hidden, cfg["student"]).to(dev)
        m.load_state_dict(sd)
        if students_dtype == "float16":
            m = m.half()                      # the reference forward below sees exactly the weights that get written
        studs[l] = m.eval()
    first = next(p for p in model.parameters() if p.is_floating_point())
    tdtype = first.dtype
    out("converted layers %s of %d; base weights %s" % (layers, ctrl.n_layers, _dtype_name(tdtype)))

    # a short reference forward of the hybrid exactly as ldkit evaluates it, kept to check the packed folder against
    g = torch.Generator().manual_seed(1234)
    ref_ids = torch.randint(0, int(text_cfg(model).vocab_size), (1, 24), generator=g).to(dev)
    with torch.no_grad(), ctrl.use(studs):
        ref = model(input_ids=ref_ids).logits.float().cpu()

    # ---- weights -------------------------------------------------------------------------------------------------------------
    prefixes = tuple("%s.%d.%s." % (ctrl.layers_path, i, ctrl.attn_attr) for i in layers)
    tied = bool(getattr(model.config, "tie_word_embeddings", False))
    tensors, seen = {}, {}
    for k, v in model.state_dict().items():
        if k.startswith(prefixes) or (tied and k == "lm_head.weight"):
            continue
        key = (v.data_ptr(), tuple(v.shape), tuple(v.stride()), v.dtype)
        if v.device.type != "meta" and key in seen:
            continue                                    # shared storage (tied weights): keep the first name only
        seen[key] = k
        t = v.detach().cpu()
        tensors[k] = (t.to(tdtype) if t.is_floating_point() else t).contiguous()
    for l, sd in sorted(sds.items()):
        for k, v in sd.items():
            tensors["%s.%d.%s.student.%s" % (ctrl.layers_path, l, ctrl.attn_attr, k)] = _stud_tensor(v, students_dtype)
    save_file(tensors, os.path.join(out_dir, "model.safetensors"), metadata={"format": "pt"})
    n_params = sum(t.numel() for t in tensors.values())
    del tensors, seen
    out("wrote model.safetensors (%.2f GB, %.2fB parameters)" % (os.path.getsize(os.path.join(out_dir, "model.safetensors")) / 1e9,
                                                                n_params / 1e9))

    # ---- config, code, tokenizer ---------------------------------------------------------------------------------------------
    st = studs[layers[0]]
    student = {"d_state": st.d_state, "d_conv": st.d_conv, "expand": st.expand, "dt_rank": st.dt_rank, "chunk": int(chunk),
               "backend": "auto", "dtype": students_dtype}
    c = model.config.to_dict()
    c.update({"architectures": ["LDKitHybridForCausalLM"], "model_type": HYBRID_TYPE,
              "auto_map": {"AutoConfig": CFG_FILE[:-3] + ".LDKitHybridConfig",
                           "AutoModelForCausalLM": MODEL_FILE[:-3] + ".LDKitHybridForCausalLM"},
              "ldkit_hybrid": {"layers": layers, "layers_path": ctrl.layers_path, "attn_attr": ctrl.attn_attr, "student": student,
                               "base_model": str(cfg["model"]["name"]), "base_architecture": mname}})
    for k in ("dtype", "torch_dtype"):
        if k in c or k == "torch_dtype" and "dtype" not in c:
            c[k] = _dtype_name(tdtype)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(c, f, indent=2, sort_keys=True)
    for name, src in ((CFG_FILE, CONFIG_SRC), (MODEL_FILE, MODEL_SRC)):
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as f:
            f.write(src.replace("@@BASE_CFG@@", cname).replace("@@BASE_MODEL@@", mname))
    with open(os.path.join(out_dir, CORE_FILE), "w", encoding="utf-8") as f:
        f.write(_read_core())
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.save_pretrained(out_dir)
    tok_note = "saved"
    try:
        tok = load_tokenizer(cfg)
        tok.save_pretrained(out_dir)
    except Exception as e:                      # the built-in byte tokenizer of the 'tiny' test model has nothing to save
        tok_note = "not saved (%s)" % str(e).splitlines()[0][:100]
        out("note: tokenizer %s" % tok_note)

    st_states = [s.read_state() for s in sessions]
    st_state = st_states[0]
    step = st_state.get("step") if len(sessions) == 1 else "; ".join("%s: %s" % (n, t) for n, t in zip(sess_names, sess_steps))
    layers_cfg = text_cfg(model)
    total = int(getattr(layers_cfg, "num_hidden_layers", None) or getattr(layers_cfg, "n_layer", None) or ctrl.n_layers)
    prov = {"ldkit_version": __version__, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "session": ", ".join(sess_names),
            "weights": which, "step": step, "best_val": (st_state.get("best_val") if len(sessions) == 1
                                                        else {n: s.get("best_val") for n, s in zip(sess_names, st_states)}), "base_model": str(cfg["model"]["name"]),
            "base_architecture": mname, "converted_layers": layers, "total_layers": total, "base_dtype": _dtype_name(tdtype),
            "student_dtype": students_dtype, "student": student, "tokenizer": tok_note, "parameters": n_params,
            "kv_cache_saving_upper_bound": round(len(layers) / float(total), 4)}
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(README.format(title="%s + Mamba hybrid" % prov["base_model"], base=prov["base_model"], n=len(layers), total=total,
                              layers=", ".join(map(str, layers)), ver=__version__, session=prov["session"], step=step, which=which,
                              folder=os.path.basename(os.path.abspath(out_dir))))
    prov["files"] = {n: {"bytes": os.path.getsize(os.path.join(out_dir, n)), "sha256": _sha256(os.path.join(out_dir, n))}
                     for n in sorted(os.listdir(out_dir)) if n != "ldkit_hybrid.json"}
    with open(os.path.join(out_dir, "ldkit_hybrid.json"), "w", encoding="utf-8") as f:
        json.dump(prov, f, indent=2, sort_keys=True)
    out("wrote %s: config, code, tokenizer %s, provenance" % (out_dir, tok_note))

    # ---- check the folder against the in-memory hybrid -----------------------------------------------------------------------
    result = {"folder": out_dir, "layers": layers, "dtype": _dtype_name(tdtype), "parameters": n_params, "step": step}
    if verify:
        del model, ctrl, studs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        result["check"] = verify_folder(out_dir, ref_ids.cpu(), ref, device=dev, out=out, students_dtype=students_dtype)
    return result


def verify_folder(folder, ids, ref_logits, device="cpu", out=print, students_dtype="float32"):
    """Load `folder` with plain transformers and compare its logits to `ref_logits` (what ldkit's own hybrid produced)."""
    import torch
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(folder, trust_remote_code=True, dtype="auto").to(device).eval()
    want = torch.float16 if students_dtype == "float16" else torch.float32
    bad = sorted({str(p.dtype) for n, p in m.named_parameters() if ".student." in n and p.dtype != want})
    with torch.no_grad():
        lg = m(input_ids=ids.to(device)).logits.float().cpu()
    diff = (lg - ref_logits).abs().max().item()
    scale = max(1.0, ref_logits.abs().max().item())
    top1 = float((lg.argmax(-1) == ref_logits.argmax(-1)).float().mean())
    tol = 1e-4 if next(m.parameters()).dtype == torch.float32 else 5e-2
    ok = (diff <= tol * scale) and top1 >= 0.999 and not bad
    res = {"max_abs_diff": diff, "top1_agree": top1, "student_params_not_fp32": bad, "ok": ok}
    out("check: loaded %s with transformers alone; max |logit diff| vs ldkit hybrid %.2e, top-1 agree %.1f%% -> %s"
        % (os.path.basename(os.path.abspath(folder)), diff, 100 * top1, "OK" if ok else "MISMATCH"))
    if bad:
        out("warning: Mamba parameters loaded as %s instead of %s (this transformers version ignores _keep_in_fp32_modules)"
            % (", ".join(bad), str(want).replace("torch.", "")))
    del m
    return res
