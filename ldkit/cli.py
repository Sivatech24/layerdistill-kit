import argparse
import json
import os
import sys
import time
import traceback

from . import __version__
from .config import _merge, DEFAULTS, load_config, validate
from .errors import ConfigError, LDKitError, explain
from .session import Session, SessionError


def _coerce(v):
    try:
        return json.loads(v)
    except ValueError:
        return v


def _overrides(pairs):
    ov = {}
    for s in pairs or []:
        k, eq, v = s.partition("=")
        if not eq:
            raise ConfigError("bad --set '%s'" % s, hint="Use section.key=value, e.g. train.lr=0.0005")
        ov[k] = _coerce(v)
    return ov


def _session_from_cfg(cfg):
    from .session import Session
    return Session.create(cfg["session"]["root"], cfg["session"]["name"], cfg)


def cmd_run(a):
    cfg = load_config(a.config, _overrides(a.set))
    from .pipeline import run
    run(cfg)
    return 0


def cmd_new(a):
    if a.config:
        cfg = load_config(a.config, _overrides(a.set))
    else:
        from .wizard import run_wizard
        cfg = run_wizard()
    s = _session_from_cfg(cfg)
    print("created session %s\nstart it with:  ldkit train %s" % (s.path, s.path))
    return 0


def cmd_train(a):
    t = a.target
    if os.path.isfile(os.path.join(t, "session.json")):
        sess = Session.open(t)
        if a.set:
            _apply_set(sess, _overrides(a.set))
    else:
        cfg = load_config(t, _overrides(a.set))
        sess = _session_from_cfg(cfg)
        print("created session %s" % sess.path)
    if sess.is_running():
        raise SessionError("session is already running", hint="`ldkit status %s`" % sess.path)
    if a.no_supervise:
        from .trainer import Trainer
        return Trainer(sess, a.device).run()
    from .supervisor import supervise
    return supervise(sess.path, a.device)


def cmd_worker(a):
    from .trainer import Trainer
    return Trainer(Session.open(a.session), a.device).run()


def _apply_set(sess, ov):
    if sess.is_running():
        raise SessionError("session is running", hint="Stop it first (Ctrl-C / SIGTERM), then change parameters.")
    cfg = sess.read_config()
    frozen = [k for k in ov if k.startswith(("model.", "student.")) or k == "train.layers"]
    if frozen and sess.list_ckpts() and len(sess.list_ckpts()) > 0 and sess.read_state().get("step", 0) > 0:
        raise SessionError("cannot change %s after training has started" % ", ".join(frozen),
                           hint="Checkpoints depend on the student architecture and layers. Create a new session instead.")
    for dotted, val in ov.items():
        sect, _, key = dotted.partition(".")
        if sect not in cfg or key not in cfg[sect]:
            raise ConfigError("unknown parameter '%s'" % dotted, hint="Use section.key; see `ldkit status` or session.json")
        cfg[sect][key] = val
    validate(cfg)
    sess.write_config(cfg)
    sess.journal("config_changed", changes=ov)
    print("updated: " + ", ".join("%s=%s" % kv for kv in ov.items()))


def cmd_set(a):
    _apply_set(Session.open(a.session), _overrides(a.assign))
    return 0


def cmd_status(a):
    s = Session.open(a.session)
    st = s.read_state()
    cfg = s.read_config()
    live = s.is_running()
    print("session   : %s" % s.path)
    print("status    : %s%s%s" % (st.get("status"), " (LIVE, pid %s)" % st.get("pid") if live else "",
                                  "   [process is gone: crash/power loss; `ldkit train` resumes]" if st.get("status") == "running" and not live else ""))
    if st.get("reason"):
        print("reason    : %s" % st["reason"])
    print("step      : %s (last checkpoint %s)   lr %s   batch %s   restarts %s" % (
        st.get("step_live", st.get("step")), st.get("last_ckpt"), st.get("lr"), st.get("bs"), st.get("restarts", 0)))
    print("layers    : %s   device %s" % (cfg["train"]["layers"], st.get("device")))
    if st.get("best_val"):
        print("best val  : %s" % {k: round(v, 5) for k, v in st["best_val"].items()})
    print("checkpoints: %s" % [x for x, _ in s.list_ckpts()])
    print("recent events:")
    for r in s.read_journal(last=a.events):
        print("  %s %-24s %s" % (time.strftime("%H:%M:%S", time.localtime(r["t"])), r["event"],
                                  {k: v for k, v in r.items() if k not in ("t", "event", "pid")} if len(str(r)) < 200 else "..."))
    return 0


def cmd_list(a):
    root = a.root
    found = [os.path.join(root, d) for d in sorted(os.listdir(root))
             if os.path.isfile(os.path.join(root, d, "session.json"))] if os.path.isdir(root) else []
    for p in found:
        s = Session.open(p)
        st = s.read_state()
        print("%-32s %-10s step %-8s %s" % (p, st.get("status"), st.get("step"), "LIVE" if s.is_running() else ""))
    if not found:
        print("no sessions under %s" % root)
    return 0


def cmd_rollback(a):
    s = Session.open(a.session)
    if s.is_running():
        raise SessionError("session is running", hint="Stop it first.")
    if a.list:
        for step, p in s.list_ckpts():
            print("step %d  %s" % (step, p))
        return 0
    target, moved = s.rollback(a.to)
    print("rolled back to step %d; set aside checkpoints %s (kept in ckpt/rolled_back/)\nresume with: ldkit train %s" % (target, moved, s.path))
    return 0


def cmd_verify(a):
    from .tools import verify
    return 1 if verify(Session.open(a.session)) else 0


def cmd_evaluate(a):
    from .tools import evaluate
    evaluate(Session.open(a.session), a.which)
    return 0


def cmd_export(a):
    from .tools import export
    export(Session.open(a.session), a.which, a.out)
    return 0


def cmd_doctor(a):
    from .tools import doctor
    doctor()
    return 0


def cmd_download(a):
    from .download import download
    download(a.repo, a.dir, a.revision)
    return 0


def cmd_inspect(a):
    from .tools import inspect_model
    m = _merge(DEFAULTS, {})["model"]
    m.update(name=a.model, device=a.device)
    inspect_model(m)
    return 0


def build_parser():
    ap = argparse.ArgumentParser(prog="ldkit", description="Attention -> Mamba layer distillation: trainer with crash recovery")
    ap.add_argument("--version", action="version", version=__version__)
    ap.add_argument("--debug", action="store_true", help="show tracebacks")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help, **kw):
        p = sub.add_parser(name, help=help, **kw)
        p.set_defaults(fn=fn)
        return p
    p = add("run", cmd_run, "one-shot distil + evaluate + HTML report")
    p.add_argument("config", nargs="?")
    p.add_argument("--set", action="append", default=[])
    p = add("new", cmd_new, "create a session (interactive wizard, or --config)")
    p.add_argument("--config")
    p.add_argument("--set", action="append", default=[])
    p = add("train", cmd_train, "train a session until a stop rule or Ctrl-C; resumes automatically")
    p.add_argument("target", help="session folder, or a YAML config to create one")
    p.add_argument("--device")
    p.add_argument("--no-supervise", action="store_true", help="run in this process (no auto-restart)")
    p.add_argument("--set", action="append", default=[])
    p = add("worker", cmd_worker, "internal: the supervised training process")
    p.add_argument("session")
    p.add_argument("--device")
    p = add("set", cmd_set, "change parameters of a stopped session (lr, stop rules, ...)")
    p.add_argument("session")
    p.add_argument("assign", nargs="+", metavar="section.key=value")
    p = add("status", cmd_status, "state, best loss, checkpoints, recent events")
    p.add_argument("session")
    p.add_argument("--events", type=int, default=12)
    p = add("list", cmd_list, "list sessions")
    p.add_argument("root", nargs="?", default="runs")
    p = add("rollback", cmd_rollback, "return a stopped session to an earlier checkpoint (reversible)")
    p.add_argument("session")
    p.add_argument("--to", default="previous", help="step number or 'previous'")
    p.add_argument("--list", action="store_true")
    p = add("verify", cmd_verify, "checksum every checkpoint")
    p.add_argument("session")
    p = add("evaluate", cmd_evaluate, "perplexity/KL/top-1 of the hybrid vs the teacher")
    p.add_argument("session")
    p.add_argument("--which", choices=("best", "latest"), default="best")
    p = add("export", cmd_export, "write student weights (.pt, plus .safetensors if available)")
    p.add_argument("session")
    p.add_argument("out")
    p.add_argument("--which", choices=("best", "latest"), default="best")
    add("doctor", cmd_doctor, "check CUDA, dependencies, disk and atomic-write support")
    p = add("download", cmd_download, "download a model to a local folder (resumable), then train from that folder")
    p.add_argument("repo", help="e.g. Qwen/Qwen3-1.7B")
    p.add_argument("--dir", default="models")
    p.add_argument("--revision")
    p = add("inspect", cmd_inspect, "show a model's layers/attention before choosing targets")
    p.add_argument("model")
    p.add_argument("--device", default="auto")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    try:
        rc = a.fn(a)
        return rc if isinstance(rc, int) else 0
    except LDKitError as e:
        print("error: %s" % e, file=sys.stderr)
        if e.hint:
            print("hint:  %s" % e.hint, file=sys.stderr)
        return e.exit_code
    except KeyboardInterrupt:
        return 130
    except Exception as e:
        print("unexpected error: %s: %s" % (type(e).__name__, e), file=sys.stderr)
        h = explain(e)
        if h:
            print("hint:  %s" % h, file=sys.stderr)
        if a.debug:
            traceback.print_exc()
        else:
            print("(re-run with --debug for the traceback)", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
