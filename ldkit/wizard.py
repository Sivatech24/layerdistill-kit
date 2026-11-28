"""Interactive session builder: pick/describe the model, set student parameters, choose stop rules, create the session."""
import json
import os
import sys

from .config import DEFAULTS, _merge, validate
from .errors import ConfigError, LDKitError


def ask(prompt, default=None, cast=str, check=None, choices=None):
    while True:
        suffix = " [%s]" % default if default is not None else ""
        try:
            raw = input("%s%s: " % (prompt, suffix)).strip()
        except EOFError:
            raise ConfigError("input closed", hint="Use `ldkit new --config file.yaml` for non-interactive use.")
        if raw == "" and default is not None:
            return default
        if raw.lower() in ("none", "null") and default is None:
            return None
        try:
            v = cast(raw)
            if choices and v not in choices:
                raise ValueError("choose one of: " + ", ".join(map(str, choices)))
            if check and not check(v):
                raise ValueError("invalid value")
            return v
        except ValueError as e:
            print("  ! %s" % e)


def _ints(s):
    return [int(x) for x in s.replace(",", " ").split()]


def _opt_num(cast):
    return lambda s: None if s.lower() in ("none", "") else cast(s)


def run_wizard(out=print):
    if not sys.stdin.isatty() and os.environ.get("LDKIT_WIZARD_FORCE") != "1":
        raise ConfigError("the wizard needs a terminal", hint="Pass --config file.yaml, or run in an interactive shell.")
    cfg = _merge(DEFAULTS, {})
    out("\n== 1. Model ==")
    out("  1) Hugging Face id or local folder   2) tiny random demo model   3) my own Python file defining build_model(cfg)")
    k = ask("choose", "2", choices=("1", "2", "3"))
    if k == "1":
        cfg["model"]["name"] = ask("model id or path", "Qwen/Qwen3-1.7B")
    elif k == "3":
        cfg["model"]["name"] = "py:" + ask("path/to/file.py:build_model", "my_model.py:build_model")
    cfg["model"]["device"] = ask("device (auto / cpu / cuda[:N] NVIDIA+AMD / xpu Intel / mps Apple)", "auto")
    cfg["model"]["dtype"] = ask("teacher dtype", "float32", choices=("float32", "bfloat16", "float16"))
    n_layers = None
    if ask("inspect the model now (loads it)?", "y", choices=("y", "n")) == "y":
        from .tools import inspect_model
        try:
            n_layers, _ = inspect_model(cfg["model"], out)
        except LDKitError as e:
            out("  could not inspect: %s (%s)" % (e, e.hint or ""))
    out("\n== 2. Student (what replaces attention) ==")
    s = cfg["student"]
    cfg["train"]["layers"] = ask("layers to convert (space/comma separated)", [0], cast=_ints,
                                 check=lambda v: v and all(0 <= i < (n_layers or 10**9) for i in v))
    c = ask("custom student file path.py:function (blank = built-in Mamba)", "builtin")
    s["custom"] = None if c == "builtin" else c
    if not s["custom"]:
        s["d_state"] = ask("state size d_state", s["d_state"], int, lambda v: v >= 1)
        s["d_conv"] = ask("conv width d_conv", s["d_conv"], int, lambda v: v >= 1)
        s["expand"] = ask("expansion factor", s["expand"], int, lambda v: v >= 1)
        s["checkpoint"] = ask("activation checkpointing (saves memory)", "y", choices=("y", "n")) == "y"
    out("\n== 3. Training ==")
    t = cfg["train"]
    t["lr"] = ask("learning rate", t["lr"], float, lambda v: v > 0)
    t["batch_size"] = ask("batch size", t["batch_size"], int, lambda v: v >= 1)
    t["seq_len"] = ask("sequence length", t["seq_len"], int, lambda v: v >= 2)
    t["loss"] = ask("loss (mse/cos/mse+cos)", t["loss"], choices=("mse", "cos", "mse+cos"))
    t["amp"] = ask("mixed precision (none/bf16)", t["amp"], choices=("none", "bf16"))
    d = cfg["data"]
    d["source"] = ask("data source (random/file/hf)", "random", choices=("random", "file", "hf"))
    if d["source"] == "file":
        d["path"] = ask("text file path")
    if d["source"] == "hf":
        d["dataset"] = ask("HF dataset", "wikitext")
        d["n_train"] = ask("training sequences", 2000, int)
    out("\n== 4. Run until ==")
    st = cfg["stop"]
    st["max_steps"] = ask("max steps (none = no limit)", st["max_steps"], _opt_num(int))
    st["max_minutes"] = ask("max minutes (none)", None, _opt_num(float))
    st["target_val_loss"] = ask("stop when every layer's val loss <= (none)", None, _opt_num(float))
    st["patience_evals"] = ask("stop after N evaluations without improvement", st["patience_evals"], int)
    out("\n== 5. Session folder ==")
    ss = cfg["session"]
    ss["root"] = ask("folder for sessions", ss["root"])
    ss["name"] = ask("session name", ss["name"])
    ss["ckpt_every"] = ask("checkpoint every N steps", ss["ckpt_every"], int, lambda v: v >= 1)
    ss["eval_every"] = ask("evaluate every N steps", ss["eval_every"], int, lambda v: v >= 1)
    ss["keep"] = ask("checkpoints to keep", ss["keep"], int, lambda v: v >= 1)
    validate(cfg)
    out("\nsummary:\n" + json.dumps({k: cfg[k] for k in ("model", "student", "train", "stop", "session")}, indent=1))
    if ask("create session?", "y", choices=("y", "n")) != "y":
        raise ConfigError("cancelled")
    return cfg
