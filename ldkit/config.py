"""YAML config with defaults and strict validation (unknown keys are errors, with suggestions)."""
import copy
import difflib

from .errors import ConfigError

DEFAULTS = {
    "model": {"name": "tiny", "device": "auto", "dtype": "auto", "layers_path": None, "attn_attr": None,
              "trust_remote_code": False, "tokenizer": None, "tiny": {"hidden": 64, "layers": 4, "heads": 4, "vocab": 256}},
    "student": {"d_state": 16, "d_conv": 4, "expand": 1, "checkpoint": True, "dt_rank": None, "chunk": 8,
                "custom": None},
    "data": {"source": "random", "path": None, "dataset": None, "dataset_config": None, "split": "train", "text_field": "text",
             "n_train": 64, "n_eval": 16},
    "distill": {"steps": 200, "batch_size": 4, "seq_len": 64, "lr": 2e-3, "loss": "mse+cos", "seed": 0},
    "sweep": {"layers": [0], "combos": []},
    "eval": {"seq_len": 64, "latency_lens": [64, 128], "batch_size": 4},
    "output": {"dir": "runs/default"},
    "train": {"layers": [0], "batch_size": 4, "seq_len": 64, "lr": 1e-3, "warmup": 20, "loss": "mse+cos",
              "weight_decay": 0.0, "grad_clip": 1.0, "amp": "none", "reuse": 1, "seed": 0,
              "plateau_patience": 5, "plateau_factor": 0.5, "min_lr": 1e-6},
    "stop": {"max_steps": 1000, "max_minutes": None, "target_val_loss": None, "patience_evals": 20},
    "session": {"name": "session", "root": "runs", "ckpt_every": 50, "keep": 5, "eval_every": 25,
                "log_level": "INFO", "verify_after_write": True, "n_eval_batches": 8, "min_free_ram_mb": 300},
    "recovery": {"max_nan_retries": 5, "lr_backoff": 0.5, "max_restarts": 10, "restart_delay": 2.0,
                 "fallback_device": "cpu"},
    "debug": {"inject": []},
}
LOSSES = ("mse", "cos", "mse+cos")


def _merge(base, over, path=""):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if k not in base:
            hint = difflib.get_close_matches(k, list(base), n=1)
            raise ConfigError("unknown config key '%s%s'" % (path, k),
                              hint=("Did you mean '%s'?" % hint[0]) if hint else "Valid keys here: " + ", ".join(base))
        if isinstance(base[k], dict) and isinstance(v, dict):
            out[k] = _merge(base[k], v, path + k + ".")
        else:
            out[k] = v
    return out


def load_config(path=None, overrides=None):
    data = {}
    if path:
        try:
            import yaml
            with open(path) as f:
                data = yaml.safe_load(f) or {}
        except FileNotFoundError:
            raise ConfigError("config file not found: %s" % path, hint="Check the path. Bundled examples: `ldkit example`.")
        except Exception as e:  # yaml.YAMLError or OSError
            raise ConfigError("cannot parse %s: %s" % (path, e), hint="Validate the YAML syntax (indentation, colons).")
    cfg = _merge(DEFAULTS, data)
    for dotted, val in (overrides or {}).items():
        sect, _, key = dotted.partition(".")
        if sect not in cfg or key not in cfg[sect]:
            raise ConfigError("unknown override '%s'" % dotted, hint="Use section.key, e.g. distill.steps=50")
        cfg[sect][key] = val
    validate(cfg)
    return cfg


def validate(cfg):
    d, s, e = cfg["distill"], cfg["student"], cfg["eval"]
    if d["loss"] not in LOSSES:
        raise ConfigError("distill.loss '%s' invalid" % d["loss"], hint="Choose one of: " + ", ".join(LOSSES))
    for k in ("steps", "batch_size", "seq_len"):
        if not isinstance(d[k], int) or d[k] < 1:
            raise ConfigError("distill.%s must be a positive integer" % k)
    if d["lr"] <= 0:
        raise ConfigError("distill.lr must be > 0")
    for k in ("d_state", "d_conv", "expand"):
        if not isinstance(s[k], int) or s[k] < 1:
            raise ConfigError("student.%s must be a positive integer" % k)
    if cfg["data"]["source"] not in ("random", "file", "hf"):
        raise ConfigError("data.source must be random, file or hf")
    if cfg["data"]["source"] == "file" and not cfg["data"]["path"]:
        raise ConfigError("data.source=file needs data.path")
    if cfg["data"]["source"] == "hf" and not cfg["data"]["dataset"]:
        raise ConfigError("data.source=hf needs data.dataset")
    if not cfg["sweep"]["layers"] and not cfg["sweep"]["combos"]:
        raise ConfigError("sweep needs layers or combos")
    t, st, ss, rc = cfg["train"], cfg["stop"], cfg["session"], cfg["recovery"]
    if t["loss"] not in LOSSES:
        raise ConfigError("train.loss '%s' invalid" % t["loss"], hint="Choose one of: " + ", ".join(LOSSES))
    if t["amp"] not in ("none", "bf16", "fp16"):
        raise ConfigError("train.amp must be none, bf16 or fp16",
                          hint="fp16 = half-precision forward/backward with loss scaling; the optimizer keeps fp32 master weights (T4/V100-class GPUs).")
    if not t["layers"] or not all(isinstance(i, int) and i >= 0 for i in t["layers"]):
        raise ConfigError("train.layers must be a non-empty list of layer indices, e.g. [0, 5]")
    for k in ("batch_size", "seq_len", "reuse", "warmup"):
        if not isinstance(t[k], int) or t[k] < (0 if k == "warmup" else 1):
            raise ConfigError("train.%s must be a positive integer" % k)
    if not t["lr"] > 0 or not (0 < t["plateau_factor"] < 1) or t["min_lr"] < 0:
        raise ConfigError("train.lr must be > 0, plateau_factor in (0,1), min_lr >= 0")
    if not any(st[k] is not None for k in ("max_steps", "max_minutes", "target_val_loss")):
        raise ConfigError("stop needs at least one of max_steps / max_minutes / target_val_loss",
                          hint="Without one, only Ctrl-C ends a run. Set stop.max_steps to a very large number to mean 'until interrupted'.")
    for k in ("ckpt_every", "eval_every", "keep"):
        if not isinstance(ss[k], int) or ss[k] < 1:
            raise ConfigError("session.%s must be a positive integer" % k)
    if not (0 < rc["lr_backoff"] < 1):
        raise ConfigError("recovery.lr_backoff must be in (0,1)")
    if e["seq_len"] < 2:
        raise ConfigError("eval.seq_len must be >= 2")
