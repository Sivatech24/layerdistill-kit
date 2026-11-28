"""Read a session's state, journal and logs and say what went wrong (or what to tune), with the command to run next."""
import os
from collections import Counter

from . import backends

ERR, WARN, INFO, OK = "ERROR", "WARN", "INFO", "OK"

# (substring in a failure reason, title, advice). First match wins. Substrings are lower-case.
REASONS = [
    ("out of memory", "Ran out of accelerator memory",
     "Lower train.batch_size / train.seq_len, set student.chunk: 4 and student.checkpoint: true, close other GPU programs "
     "(nvidia-smi / rocm-smi / xpu-smi), or pick a smaller model. The trainer already halves the batch automatically."),
    ("gpu failure", "The GPU/driver faulted",
     "Check `dmesg | grep -i -E 'xid|amdgpu|i915|xe'`, temperature and power, update the driver, then `ldkit train` (it resumes). "
     "recovery.fallback_device decides where the supervisor retries."),
    ("diverged", "Training diverged (NaN/Inf repeatedly)",
     "Lower train.lr (e.g. 3e-4), keep train.grad_clip at 1.0, use train.loss: mse, and check the teacher dtype (bfloat16, not float16)."),
    ("dataset", "The training data could not be prepared",
     "Dataset ids are namespace/name (e.g. Salesforce/wikitext) and need `pip install datasets` and internet. Offline: "
     "data.source: file with data.path."),
    ("tokenizer", "The tokenizer could not be loaded", "data.source needs the model's tokenizer files next to the weights; re-run `ldkit download`."),
    ("disk", "Disk full", "Free space or point session.root at a bigger disk, then `ldkit train` to resume."),
    ("low_memory", "Stopped early because system RAM ran low",
     "Close other programs (browser, other editors). Lower session.min_free_ram_mb only if you accept the freeze risk."),
    ("different student", "Checkpoint does not match the session's student setup",
     "student.* and train.layers cannot change after training started. Start a new session, or `ldkit rollback`."),
    ("not available", "The configured device is not available",
     "Run `ldkit devices`. Set model.device: auto, or install a PyTorch build for your GPU (CUDA / ROCm / XPU)."),
    ("gated", "The model is gated", "Accept the license on huggingface.co and run `hf auth login`."),
]


class Finding:
    def __init__(self, level, title, detail="", fix=""):
        self.level, self.title, self.detail, self.fix = level, title, detail, fix


def _evals(events):
    series = {}
    for e in events:
        if e["event"] == "eval":
            for l, v in e["val"].items():
                series.setdefault(int(l), []).append((e["step"], v))
    return series


def diagnose(sess):
    cfg, st, ev = sess.read_config(), sess.read_state(), sess.read_journal()
    cnt = Counter(e["event"] for e in ev)
    out = []
    status, reason = st.get("status"), st.get("reason") or ""
    live = sess.is_running()

    # -- 1. what state is the session in
    if status == "running" and not live:
        out.append(Finding(WARN, "The process is gone but the state says 'running'",
                           "A crash, power loss or kill -9 ended it without a clean stop.", "ldkit train %s   (resumes from the last good checkpoint)" % sess.path))
    elif status in ("failed", "paused"):
        low = reason.lower()
        hit = next(((t, a) for k, t, a in REASONS if k in low), None)
        out.append(Finding(ERR, hit[0] if hit else "The run %s" % status, reason, hit[1] if hit else "ldkit logs %s --errors" % sess.path))
    elif status in ("completed", "stopped"):
        out.append(Finding(OK, "Session %s" % status, reason))
    # -- 2. recovery events
    for key, title, fix in (
            ("nan_rollback", "NaN/Inf rollbacks happened", "Lower train.lr; each rollback already halved it."),
            ("oom_backoff", "The batch size was reduced after out-of-memory errors", "Set train.batch_size to the final value to avoid wasted steps."),
            ("worker_exit", "The worker process died and was restarted", "ldkit logs %s --errors" % sess.path),
            ("device_fallback", "Training fell back to another device after a GPU fault", "Check the GPU driver and temperature."),
            ("ckpt_corrupt", "A corrupt checkpoint was quarantined", "Check the disk (smartctl) and power supply; training continued from the previous one."),
            ("unclean_shutdown_detected", "The run was resumed after an unclean shutdown", "Normal after a power cut; nothing to do."),
            ("disk_full", "The disk filled up while saving", "Free space.")):
        if cnt[key]:
            out.append(Finding(WARN if key not in ("unclean_shutdown_detected",) else INFO, "%s (x%d)" % (title, cnt[key]), fix=fix))
    # -- 3. training health
    series = _evals(ev)
    spikes = [e for e in ev if e["event"] == "val_spike"]
    for s in spikes[:3]:
        out.append(Finding(WARN, "Validation spike on layer %s at step %s" % (s["layer"], s["step"]),
                           "%.4g vs best %.4g at lr %.1e. Best weights were not affected." % (s["val"], s["best"], s["lr"]),
                           "If it recurs: ldkit set %s train.lr=%.0e" % (sess.path, s["lr"] / 2)))
    if not spikes:  # sessions written before val_spike existed: detect from the eval series
        for l, ser in series.items():
            best = float("inf")
            for step, v in ser:
                if best < float("inf") and v > 10 * best:
                    out.append(Finding(WARN, "Validation spike on layer %d at step %d" % (l, step), "%.4g vs best %.4g" % (v, best),
                                       "If it recurs: lower train.lr"))
                best = min(best, v)
    for l, ser in sorted(series.items()):
        if len(ser) < 6:
            continue
        vals = [v for _, v in ser]
        best, first = min(vals), vals[0]
        tail = vals[-max(3, len(vals) // 5):]
        if best > 0.9 * first and len(vals) >= 10:
            out.append(Finding(WARN, "Layer %d is barely learning" % l, "first %.3f -> best %.3f" % (first, best),
                               "Try a different train.lr, larger student (student.expand: 2 / d_state: 32), or a different layer."))
        elif cnt["lr_reduced"] >= 4 and (min(tail) > best * 0.995):
            out.append(Finding(INFO, "Layer %d converged at %.4f" % (l, best),
                               "Validation stopped improving and the learning rate was cut %d times." % cnt["lr_reduced"],
                               "More steps will not help. To go lower: more data (data.n_train), a larger student, or a different layer."))
        elif status == "completed" and "max_steps" in reason and vals[-1] < vals[-4] * 0.98:
            out.append(Finding(INFO, "Layer %d was still improving when the step limit hit" % l, fix="ldkit set %s stop.max_steps=%d" % (sess.path, 2 * cfg["stop"]["max_steps"])))
    # -- 4. config sanity
    ne = cfg["session"].get("n_eval_batches", 2) * cfg["train"]["batch_size"]
    if ne < 8 and series:
        out.append(Finding(WARN, "The validation set is tiny (%d sequences per evaluation)" % ne,
                           "Best-checkpoint selection on so few sequences is noisy.", "ldkit set %s session.n_eval_batches=8" % sess.path))
    d = cfg["data"]
    if d["source"] != "random" and st.get("samples_seen"):
        ep = st["samples_seen"] / max(1, d["n_train"])
        if ep > 10:
            out.append(Finding(INFO, "The training set was reused about %.0f times" % ep,
                               "With few distinct sequences the student can memorise them.", "Raise data.n_train (more distinct text) in a new session."))
    # -- 5. environment
    try:
        dev = backends.resolve(cfg["model"]["device"])
        out.append(Finding(OK, "Configured device '%s' resolves to %s (%s)" % (cfg["model"]["device"], dev, backends.device_name(dev))))
    except Exception as e:
        out.append(Finding(ERR, "Configured device is not usable on this machine", str(e), "ldkit devices"))
    el = os.path.join(sess.d_logs, "errors.log")
    if os.path.exists(el) and os.path.getsize(el) > 0:
        out.append(Finding(INFO, "errors.log has entries", fix="ldkit logs %s --errors" % sess.path))
    if not out:
        out.append(Finding(OK, "Nothing wrong found"))
    return out


def format_findings(findings):
    icon = {ERR: "[x]", WARN: "[!]", INFO: "[i]", OK: "[ok]"}
    lines = []
    for f in sorted(findings, key=lambda f: [ERR, WARN, INFO, OK].index(f.level)):
        lines.append("%-4s %s" % (icon[f.level], f.title))
        if f.detail:
            lines.append("     %s" % f.detail)
        if f.fix:
            lines.append("     -> %s" % f.fix)
    return "\n".join(lines)
