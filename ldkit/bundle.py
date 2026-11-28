"""`ldkit bundle`: a zip you can attach to a bug report. Config, state, journal, logs, metrics, environment. No weights, no
checkpoints, no dataset text. Your home directory path is replaced by ~ in text files."""
import importlib.metadata as md
import os
import platform
import time
import zipfile

from . import tools

PKGS = ("torch", "transformers", "accelerate", "datasets", "safetensors", "huggingface_hub", "pyyaml", "ldkit", "layerdistill-kit")


def make_bundle(sess, out_path=None):
    out_path = out_path or os.path.join(sess.path, "bundle-%s.zip" % time.strftime("%Y%m%d-%H%M%S"))
    home = os.path.expanduser("~")
    lines = []
    tools.doctor(out=lines.append)
    env = ["python %s %s" % (platform.python_version(), platform.platform())]
    for p in PKGS:
        try:
            env.append("%s==%s" % (p, md.version(p)))
        except md.PackageNotFoundError:
            pass
    text = "\n".join(env + [""] + lines)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("session.json", "state.json", "journal.jsonl", "metrics.csv"):
            p = os.path.join(sess.path, name)
            if os.path.exists(p):
                z.writestr(name, open(p, errors="replace").read().replace(home, "~"))
        for n in sorted(os.listdir(sess.d_logs)):
            if n.startswith(("ldkit", "errors")):
                z.writestr("logs/" + n, open(os.path.join(sess.d_logs, n), errors="replace").read().replace(home, "~"))
        z.writestr("environment.txt", text.replace(home, "~"))
    return out_path
