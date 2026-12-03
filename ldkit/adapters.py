"""Model adapter: locate decoder layers/attention, capture teacher activations, swap attention for a Mamba student.

Nothing here assumes one architecture. Layers are found by trying common attribute paths (or `model.layers_path`), and
the attention module by common names (or `model.attn_attr`). Capture and replacement work on the *call interface*
(`self_attn(hidden_states=..., **kw)` returning `(output, weights)`), which is what Llama/Qwen/SmolLM-style decoders use.
A post-swap sanity forward verifies the model still runs and stays finite.
"""
import contextlib

import torch
import torch.nn as nn

from .errors import LayerDiscoveryError, LDKitError

LAYER_PATHS = ("model.layers", "transformer.h", "model.decoder.layers", "gpt_neox.layers", "layers")
ATTN_NAMES = ("self_attn", "attn", "attention", "self_attention")


class StopForward(Exception):
    """Raised from a hook to stop the teacher forward once the target activation is captured."""


def _resolve(obj, path):
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def text_cfg(obj):
    """Config of the text decoder. Multimodal wrappers (Gemma3, Llava, Qwen-VL ...) keep it in `text_config`; for an ordinary
    model this is just `model.config`."""
    c = getattr(obj, "config", obj)
    try:
        return c.get_text_config()
    except Exception:
        return c


NON_TEXT = ("vision", "visual", "image", "audio", "speech", "video", "projector")


def _attn_candidates(model):
    """Every nn.ModuleList of >= 2 blocks whose first block holds an attention module, best guess first: the list as long as the text
    config's layer count, outside vision/audio towers, then the longest."""
    c = text_cfg(model)
    want = getattr(c, "num_hidden_layers", None) or getattr(c, "n_layer", None)
    out = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) >= 2 and any(isinstance(getattr(mod[0], a, None), nn.Module) for a in ATTN_NAMES):
            out.append((name, mod, len(mod) == want, not any(w in name.lower() for w in NON_TEXT)))
    out.sort(key=lambda t: (not t[2], not t[3], -len(t[1])))
    return out


def find_layers(model, layers_path=None):
    paths = (layers_path,) if layers_path else LAYER_PATHS
    for p in paths:
        try:
            layers = _resolve(model, p)
        except AttributeError:
            continue
        if isinstance(layers, nn.ModuleList) and len(layers) > 0:
            return p, layers
    cands = _attn_candidates(model)
    if not layers_path and cands:   # unusual layout (multimodal wrapper, custom model): take the best-matching block list
        return cands[0][0], cands[0][1]
    kind = type(model).__name__
    if not cands:
        raise LayerDiscoveryError(
            "%s has no decoder blocks with a softmax-attention module" % kind + (" at '%s'" % layers_path if layers_path else ""),
            hint="This looks like a pure state-space / non-attention model, so there is nothing to convert. For a hybrid or unusual model, "
                 "set model.layers_path and model.attn_attr.")
    found = ", ".join("%s (%d blocks)" % (n, len(m)) for n, m, _, _ in cands[:4])
    raise LayerDiscoveryError(
        "could not find the decoder layer list at '%s'" % layers_path,
        hint="Block lists that contain attention in this model: %s. Set model.layers_path to the text decoder's." % found)


def attn_name(layer, preferred=None):
    cands = (preferred,) if preferred else ATTN_NAMES
    for n in cands:
        if n and hasattr(layer, n) and isinstance(getattr(layer, n), nn.Module):
            return n
    raise LayerDiscoveryError(
        "layer has no attention module (tried %s)" % ", ".join(c for c in cands if c),
        hint="This layer may already be a linear-attention/SSM layer (hybrid models) or use another name: set "
             "model.attn_attr. Choose only standard softmax-attention layers as conversion targets.")


class Replacement(nn.Module):
    """Wraps a student so it can sit where `self_attn` was. Ignores masks/rope/cache arguments."""

    def __init__(self, student):
        super().__init__()
        self.student = student
        self.stateful = False   # True: decode with the student's recurrent state instead of re-reading the whole sequence
        self.state = None

    def reset_state(self):
        self.state = None

    def forward(self, hidden_states=None, *args, **kwargs):
        if hidden_states is None:
            hidden_states = args[0]
        if self.stateful:
            # More than one token (or no state yet) = a fresh prefill; exactly one token = a decode step on the kept state.
            # (Feeding a multi-token CONTINUATION of a cached prefix is not supported.)
            if self.state is None or hidden_states.shape[1] > 1:
                out, self.state = self.student.forward_with_state(hidden_states)
            else:
                out, self.state = self.student.step(hidden_states[:, 0], self.state)
                out = out.unsqueeze(1)
        else:
            out = self.student(hidden_states)
        return out.to(hidden_states.dtype), None


class HybridController:
    """Owns the swap. The original attention modules are never discarded, so the model can always be restored."""

    def __init__(self, model, layers_path=None, attn_attr=None):
        self.model = model
        self.layers_path, self.layers = find_layers(model, layers_path)
        try:
            self.attn_attr = attn_name(self.layers[0], attn_attr)
        except LayerDiscoveryError:
            if attn_attr:
                raise
            for layer in self.layers[1:]:     # hybrid models: layer 0 may be a state-space block; use the first attention layer's name
                try:
                    self.attn_attr = attn_name(layer)
                    break
                except LayerDiscoveryError:
                    continue
            else:
                raise
        self.n_layers = len(self.layers)
        self.originals = {}
        self.stateful = False

    def attn(self, i):
        return getattr(self.layers[i], self.attn_attr)

    def check_index(self, i):
        if not (0 <= i < self.n_layers):
            raise LayerDiscoveryError("layer index %d out of range (model has %d layers: 0..%d)"
                                      % (i, self.n_layers, self.n_layers - 1),
                                      hint="Fix sweep.layers / sweep.combos in the config.")
        if i not in self.originals:
            attn_name(self.layers[i], self.attn_attr)

    def apply(self, students, stateful=False):
        self.restore()
        for i, s in students.items():
            self.check_index(i)
            if stateful and not (hasattr(s, "step") and hasattr(s, "forward_with_state")):
                raise LDKitError("the student for layer %d has no step()/forward_with_state(), so it cannot decode with a state" % i,
                                 hint="Use the built-in Mamba student, or add those two methods to your custom student.")
            self.originals[i] = self.attn(i)
            rep = Replacement(s)
            rep.stateful = stateful
            setattr(self.layers[i], self.attn_attr, rep)
        self.stateful = stateful

    def reset_states(self):
        """Forget the recurrent state of every converted layer (call before each new generation)."""
        for i in self.originals:
            m = self.attn(i)
            if isinstance(m, Replacement):
                m.reset_state()

    def restore(self):
        for i, orig in self.originals.items():
            setattr(self.layers[i], self.attn_attr, orig)
        self.originals = {}
        self.stateful = False

    @contextlib.contextmanager
    def use(self, students, stateful=False):
        self.apply(students, stateful)
        try:
            yield
        finally:
            self.restore()

    def converted(self):
        return sorted(self.originals)


@torch.no_grad()
def capture(model, ctrl, layer, input_ids):
    """Teacher input/output of attention module `layer` for `input_ids`. Stops the forward right after the layer.

    Returns (X, Y): X = what the attention module receives (post input-norm), Y = what it returns (pre-residual).
    """
    ctrl.check_index(layer)
    box = {}
    mod = ctrl.attn(layer)
    if isinstance(mod, Replacement):
        raise LayerDiscoveryError("layer %d is already converted; cannot capture teacher activations from it" % layer)

    def pre(_m, args, kwargs):
        box["x"] = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]

    def post(_m, _args, _kwargs, out):
        box["y"] = out[0] if isinstance(out, (tuple, list)) else out
        raise StopForward

    h1 = mod.register_forward_pre_hook(pre, with_kwargs=True)
    h2 = mod.register_forward_hook(post, with_kwargs=True)
    try:
        model(input_ids=input_ids, use_cache=False)
    except StopForward:
        pass
    finally:
        h1.remove()
        h2.remove()
    if "x" not in box or "y" not in box:
        raise LayerDiscoveryError("hook did not fire for layer %d" % layer,
                                  hint="The model may not route through the module found as the attention (check model.attn_attr).")
    return box["x"], box["y"]


def sanity_forward(model, input_ids):
    """Shape + finiteness check after a swap."""
    with torch.no_grad():
        logits = model(input_ids=input_ids, use_cache=False).logits
    return bool(torch.isfinite(logits.float()).all()), tuple(logits.shape)


@torch.no_grad()
def capture_many(model, ctrl, layers, input_ids):
    """One teacher forward that records (X, Y) for several attention layers, stopping after the deepest one."""
    layers = sorted(set(layers))
    boxes, hooks, last = {}, [], layers[-1]
    for l in layers:
        ctrl.check_index(l)
        mod = ctrl.attn(l)
        if isinstance(mod, Replacement):
            raise LayerDiscoveryError("layer %d is already converted" % l)
        box = boxes[l] = {}

        def pre(_m, args, kwargs, box=box):
            box["x"] = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]

        def post(_m, _a, _k, out, box=box, l=l):
            box["y"] = out[0] if isinstance(out, (tuple, list)) else out
            if l == last:
                raise StopForward

        hooks += [mod.register_forward_pre_hook(pre, with_kwargs=True), mod.register_forward_hook(post, with_kwargs=True)]
    try:
        model(input_ids=input_ids, use_cache=False)
    except StopForward:
        pass
    finally:
        for h in hooks:
            h.remove()
    missing = [l for l, b in boxes.items() if "x" not in b or "y" not in b]
    if missing:
        raise LayerDiscoveryError("hooks did not fire for layers %s" % missing,
                                  hint="Check model.attn_attr / model.layers_path.")
    return {l: (b["x"], b["y"]) for l, b in boxes.items()}
