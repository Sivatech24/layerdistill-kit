"""`ldkit logs`: filter and follow a session's logs."""
import json
import os
import re
import time

LEVELS = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40, "CRITICAL": 50}


def _render(rec):
    return "%s %-7s %s" % (time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(rec["t"])), rec["level"], rec["msg"] + (
        "\n" + rec["traceback"] if rec.get("traceback") else ""))


def iter_records(path):
    try:
        with open(path, "rb") as f:
            for raw in f:
                try:
                    yield json.loads(raw)
                except ValueError:
                    continue  # torn last line
    except OSError:
        return


def show(sess, level="INFO", tail=50, grep=None, errors=False, as_json=False, out=print):
    if errors:  # errors.log is already WARNING+ with tracebacks; print it as written
        p = os.path.join(sess.d_logs, "errors.log")
        try:
            lines = open(p, errors="replace").read().splitlines()[-tail * 4:]
        except OSError:
            lines = []
        out("\n".join(lines) if lines else "no errors or warnings logged")
        return
    rx = re.compile(grep, re.I) if grep else None
    recs = [r for r in iter_records(os.path.join(sess.d_logs, "ldkit.jsonl"))
            if LEVELS.get(r["level"], 0) >= LEVELS[level] and (not rx or rx.search(r["msg"]))]
    for r in recs[-tail:]:
        out(json.dumps(r) if as_json else _render(r))
    if not recs:
        out("no log records match")


def follow(sess, level="INFO", out=print):
    p = os.path.join(sess.d_logs, "ldkit.jsonl")
    pos = os.path.getsize(p) if os.path.exists(p) else 0
    try:
        while True:
            if os.path.exists(p) and os.path.getsize(p) < pos:
                pos = 0  # rotated
            if os.path.exists(p) and os.path.getsize(p) > pos:
                with open(p, "rb") as f:
                    f.seek(pos)
                    for raw in f.read().splitlines():
                        try:
                            r = json.loads(raw)
                        except ValueError:
                            continue
                        if LEVELS.get(r["level"], 0) >= LEVELS[level]:
                            out(_render(r))
                    pos = f.tell()
            time.sleep(0.5)
    except KeyboardInterrupt:
        return
