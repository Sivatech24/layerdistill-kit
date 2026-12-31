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


def _log_env(a):
    if getattr(a, "log_level", None):
        os.environ["LDKIT_LOG_LEVEL"] = a.log_level
    if getattr(a, "json_logs", False):
        os.environ["LDKIT_LOG_FORMAT"] = "json"
    if getattr(a, "no_color", False):
        os.environ["NO_COLOR"] = "1"
    if getattr(a, "quiet", False):
        os.environ["LDKIT_LOG_LEVEL"] = "WARNING"


def cmd_train(a):
    _log_env(a)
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


def cmd_select(a):
    from .heal import select_layers
    select_layers(Session.open(a.session), a.k, a.windows, a.which, a.method)
    return 0


def cmd_heal(a):
    from .heal import heal
    layers = _ints(a.layers) if a.layers else None
    heal(Session.open(a.session), layers, a.steps, a.minutes, a.lr, a.bs, a.which, eval_every=a.eval_every, resume=not a.fresh)
    return 0


def cmd_shrink(a):
    from .shrink import shrink
    res = shrink(a.work, a.model, a.layers, a.pick, a.vocab, tuple(x for x in a.data.split(",") if x), a.n_seq, a.seq, a.bs, a.accum, a.lr, a.steps,
                 a.minutes, eval_every=a.eval_every, ckpt_every=a.ckpt_every, device=a.device or "auto", export_dir=a.out,
                 w_kl=a.w_kl, w_ce=a.w_ce, w_hid=a.w_hid, temperature=a.temperature)
    return 0 if res.get("export_check_top1", 0) > 0.95 else 1


def cmd_pack(a):
    from .pack import pack
    paths = list(a.paths)
    if len(paths) < 2:
        raise LDKitError("pack needs at least one SESSION and then the OUT folder", hint="ldkit pack SESSION [SESSION ...] OUT")
    out_dir, sess = paths[-1], [Session.open(p) for p in paths[:-1]]
    layers = _ints(a.layers) if a.layers else None
    r = pack(sess if len(sess) > 1 else sess[0], out_dir, a.which, dtype=a.dtype, device=a.device, chunk=a.chunk, verify=not a.no_verify,
             students_dtype=a.students_dtype, layers=layers)
    chk = r.get("check")
    return 0 if chk is None or chk["ok"] else 1


def cmd_doctor(a):
    from .tools import doctor
    doctor()
    return 0


def cmd_download(a):
    from .download import download
    download(a.repo, a.dir, a.revision)
    return 0


def cmd_logs(a):
    from . import logview
    s = Session.open(a.session)
    logview.show(s, a.level, a.tail, a.grep, a.errors, a.json)
    if a.follow:
        logview.follow(s, a.level)
    return 0


def cmd_diagnose(a):
    from . import diagnose
    print(diagnose.format_findings(diagnose.diagnose(Session.open(a.session))))
    return 0


def cmd_bundle(a):
    from .bundle import make_bundle
    p = make_bundle(Session.open(a.session), a.out)
    print("wrote %s  (config, state, journal, logs, environment; no weights or checkpoints)" % p)
    return 0


def cmd_report(a):
    from .report import write_session_report
    s = Session.open(a.session)
    print("wrote %s" % write_session_report(s, a.out or os.path.join(s.path, "report.html")))
    return 0


def cmd_example(a):
    import importlib.resources as ir
    root = ir.files("ldkit").joinpath("configs")
    names = sorted(p.name[:-5] for p in root.iterdir() if p.name.endswith(".yaml"))
    if not a.name:
        print("bundled example configs:\n  " + "\n  ".join(names) + "\nshow one:  ldkit example <name> [-o my.yaml]")
        return 0
    if a.name not in names:
        raise ConfigError("no example named '%s'" % a.name, hint="Available: " + ", ".join(names))
    text = root.joinpath(a.name + ".yaml").read_text()
    if a.out:
        if os.path.exists(a.out):
            raise ConfigError("%s already exists" % a.out, hint="Choose another -o path.")
        open(a.out, "w").write(text)
        print("wrote %s" % a.out)
    else:
        print(text)
    return 0


def cmd_compare(a):
    from . import compare
    sess = Session.open(a.session)
    prompts = list(a.prompt or [])
    if a.prompts_file:
        try:
            raw = open(a.prompts_file, encoding="utf-8").read()
        except OSError as e:
            raise ConfigError("cannot read %s: %s" % (a.prompts_file, e))
        prompts += [p.strip("\n") for p in raw.split("\n\n") if p.strip()]  # blank-line separated, so prompts may be multi-line
    layers = [int(x) for x in a.layers.replace(",", " ").split()] if a.layers else None
    res = compare.run_compare(sess, prompts or None, a.which, layers, a.each, a.max_new_tokens, a.chat, cache=a.cache)
    jp, hp = compare.save(sess, res, compare.load_tokenizer(sess.read_config()), a.out)
    print("\nsaved %s\n      %s" % (jp, hp))
    return 0


def _ints(text, cast=int):
    try:
        return [cast(x) for x in text.replace(",", " ").split()]
    except ValueError:
        raise ConfigError("cannot read '%s' as a list of numbers" % text, hint="Example: --lengths 512,1024,2048")


def cmd_bench(a):
    from . import bench
    bench.run_bench(Session.open(a.session), _ints(a.lengths), a.decode_tokens, a.reps, a.which, _ints(a.layers) if a.layers else None)
    return 0


def cmd_needle(a):
    from . import needle
    needle.run_needle(Session.open(a.session), _ints(a.lengths), _ints(a.depths, float), a.samples, a.which,
                      _ints(a.layers) if a.layers else None, a.seed)
    return 0


def cmd_tasks(a):
    from . import tasks
    tasks.run_tasks(Session.open(a.session), [t for t in a.tasks.replace(",", " ").split()], a.limit or None, a.num_fewshot, a.batch_size, a.which,
                    _ints(a.layers) if a.layers else None, max_length=a.max_length)
    return 0


def cmd_devices(a):
    from .tools import devices
    devices()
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
    p.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), help="console + file verbosity")
    p.add_argument("--quiet", "-q", action="store_true", help="warnings and errors only")
    p.add_argument("--json-logs", action="store_true", help="console emits JSON lines (for systemd/log shippers)")
    p.add_argument("--no-color", action="store_true")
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
    p = add("select", cmd_select, "choose the k layers whose conversion hurts least (greedy, on held-out text); writes selection.json")
    p.add_argument("session")
    p.add_argument("-k", type=int, required=True, help="how many layers to keep converted")
    p.add_argument("--windows", type=int, default=32, help="held-out text windows used to score each choice")
    p.add_argument("--which", choices=("best", "latest"), default="best")
    p.add_argument("--method", choices=("greedy", "rank"), default="greedy", help="greedy = add the best layer one at a time (measures interactions)")
    p = add("heal", cmd_heal, "train the chosen students together inside the frozen fp16 hybrid (KL to the teacher); writes healed.ldck")
    p.add_argument("session")
    p.add_argument("--layers", help="comma-separated layers (default: selection.json)")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--minutes", type=float, help="stop after this many minutes (the best weights so far are kept)")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--bs", type=int, default=2)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--which", choices=("best", "latest"), default="best", help="start from these independently trained students")
    p.add_argument("--fresh", action="store_true", help="ignore an existing healed.ldck")
    p = add("shrink", cmd_shrink, "distil a smaller plain-HF student (fewer layers, optionally a pruned vocabulary) from a teacher; resumable")
    p.add_argument("work", help="work folder (created, or resumed if it exists)")
    p.add_argument("--model", help="teacher: Hugging Face id or local folder (needed for a new work folder)")
    p.add_argument("--layers", type=int, default=14, help="how many teacher layers the student keeps (default 14)")
    p.add_argument("--pick", choices=("loss", "uniform"), default="loss", help="loss = drop the layer whose removal hurts least, one at a time")
    p.add_argument("--vocab", type=int, help="keep only the first N byte-level BPE tokens (+ special tokens), e.g. 32000")
    p.add_argument("--data", default="wikitext103", help="comma list of wikitext103, wikitext2, fineweb-edu, file:PATH (mixed evenly)")
    p.add_argument("--n-seq", type=int, default=40000, help="training windows")
    p.add_argument("--seq", type=int, default=512, help="window length in tokens")
    p.add_argument("--bs", type=int, default=4)
    p.add_argument("--accum", type=int, default=2, help="gradient accumulation steps")
    p.add_argument("--lr", type=float, help="learning rate (default 1e-4; on a resume this replaces the saved value)")
    p.add_argument("--steps", type=int, help="step limit (default 20000; on a resume this replaces the saved value)")
    p.add_argument("--minutes", type=float, help="stop after this many minutes (best weights are exported)")
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--ckpt-every", type=int, default=500)
    p.add_argument("--w-kl", type=float, default=1.0)
    p.add_argument("--w-ce", type=float, default=0.1)
    p.add_argument("--w-hid", type=float, default=1.0)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--device")
    p.add_argument("--out", help="export folder (default WORK/model)")
    p = add("pack", cmd_pack, "build a standalone hybrid model folder (config, weights, tokenizer, loader code) for transformers")
    p.add_argument("paths", nargs="+", metavar="SESSION... OUT",
                   help="one or more session folders (same teacher, different converted layers: their students are merged into ONE model), "
                        "then the new output folder")
    p.add_argument("--which", choices=("best", "latest", "healed"), default="best")
    p.add_argument("--layers", help="pack only these converted layers (comma-separated), e.g. the ones in selection.json")
    p.add_argument("--students-dtype", choices=("float32", "float16"), default="float32",
                   help="dtype of the Mamba weights in the folder; float16 = the whole model in half precision")
    p.add_argument("--dtype", choices=("auto", "bfloat16", "float16", "float32"), help="dtype of the base weights (default: as the session loads them)")
    p.add_argument("--device", help="load the teacher on this device while packing (e.g. cpu)")
    p.add_argument("--chunk", type=int, default=4, help="scan chunk of the packed Mamba layers: smaller = less memory, same numbers")
    p.add_argument("--no-verify", action="store_true", help="skip loading the folder back and comparing logits")
    p = add("logs", cmd_logs, "show/filter/follow a session's logs (--errors for warnings+tracebacks)")
    p.add_argument("session")
    p.add_argument("--level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    p.add_argument("-n", "--tail", type=int, default=50)
    p.add_argument("-f", "--follow", action="store_true")
    p.add_argument("--grep")
    p.add_argument("--errors", action="store_true")
    p.add_argument("--json", action="store_true")
    p = add("diagnose", cmd_diagnose, "explain what went wrong / what to tune, with the command to run next")
    p.add_argument("session")
    p = add("bundle", cmd_bundle, "zip config+state+journal+logs+environment for a bug report (no weights)")
    p.add_argument("session")
    p.add_argument("-o", "--out")
    p = add("report", cmd_report, "HTML report: loss curves, findings, recent events")
    p.add_argument("session")
    p.add_argument("-o", "--out")
    p = add("example", cmd_example, "list/print/copy the bundled example configs")
    p.add_argument("name", nargs="?")
    p.add_argument("-o", "--out")
    p = add("compare", cmd_compare, "run teacher and converted model on the same prompts and measure how closely they agree")
    p.add_argument("session")
    p.add_argument("--prompt", "-p", action="append", help="a prompt (repeatable); default: built-in set incl. a recall probe")
    p.add_argument("--prompts-file", help="text file, prompts separated by blank lines")
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--which", choices=("best", "latest"), default="best")
    p.add_argument("--layers", help="only swap these trained layers, e.g. 8 or 8,20")
    p.add_argument("--each", action="store_true", help="also test every converted layer on its own")
    p.add_argument("--chat", action="store_true", help="wrap prompts in the model's chat template (non-thinking)")
    p.add_argument("--cache", action="store_true", help="decode with the KV cache + recurrent state (fast; the converted layers keep a fixed-size state)")
    p.add_argument("-o", "--out", help="HTML report path")
    p = add("bench", cmd_bench, "measure prefill/decode speed and peak memory, teacher vs converted, plus analytic cache sizes")
    p.add_argument("session")
    p.add_argument("--lengths", default="512,1024,2048,4096")
    p.add_argument("--decode-tokens", type=int, default=32)
    p.add_argument("--reps", type=int, default=3, help="timed prefill repetitions per length (default 3)")
    p.add_argument("--which", choices=("best", "latest"), default="best")
    p.add_argument("--layers", help="only swap these trained layers")
    p = add("needle", cmd_needle, "needle-in-a-haystack recall, teacher vs converted, same prompts")
    p.add_argument("session")
    p.add_argument("--lengths", default="256,512,1024,2048")
    p.add_argument("--depths", default="0.1,0.5,0.9", help="needle position as a fraction of the context")
    p.add_argument("--samples", type=int, default=10, help="prompts per (length, depth) cell")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--which", choices=("best", "latest"), default="best")
    p.add_argument("--layers", help="only swap these trained layers")
    p = add("tasks", cmd_tasks, "standard benchmarks (EleutherAI lm-evaluation-harness), teacher vs converted")
    p.add_argument("session")
    p.add_argument("--tasks", default="arc_easy,hellaswag,piqa")
    p.add_argument("--limit", type=int, default=200, help="examples per task (use 0 for all)")
    p.add_argument("--num-fewshot", type=int, default=0)
    p.add_argument("--max-length", type=int, default=2048, help="longest window per document (default 2048; bounds the converted layers' memory)")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--which", choices=("best", "latest"), default="best")
    p.add_argument("--layers", help="only swap these trained layers")
    add("devices", cmd_devices, "list usable accelerators (NVIDIA / AMD ROCm / Intel XPU / Apple MPS) and what auto picks")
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
