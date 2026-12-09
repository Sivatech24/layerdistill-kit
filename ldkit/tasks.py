"""`ldkit tasks`: standard benchmarks for the teacher and the hybrid, run by EleutherAI's lm-evaluation-harness (MIT, pip install lm_eval).

The harness does all task loading, prompting and scoring; this module only hands it the already-loaded model, once as the teacher and
once with the students swapped in, and puts the two results side by side. Log-likelihood tasks (hellaswag, arc_easy, piqa, winogrande...)
need no generation, so they work with the hybrid as it is.
"""
import json
import os
import time

from . import compare
from .errors import LDKitError

DEFAULT_TASKS = ("arc_easy", "hellaswag", "piqa")


def _import_lm_eval():
    try:
        import lm_eval
        from lm_eval.models.huggingface import HFLM
        return lm_eval, HFLM
    except ImportError as e:
        raise LDKitError("lm-evaluation-harness is not installed (%s)" % e, hint='pip install "lm_eval>=0.4"   (or: pip install layerdistill-kit[eval])')


KEEP = ("acc", "acc_norm", "exact_match", "f1", "pass@1", "perplexity", "word_perplexity", "byte_perplexity", "bits_per_byte")


def _metrics(res):
    """{task: {metric: (value, stderr)}} from lm_eval's results dict, keeping the main accuracy-style metrics."""
    out = {}
    for task, m in res.get("results", {}).items():
        d = {}
        for k, v in m.items():
            name = k.split(",")[0]
            if name.endswith("_stderr") or not isinstance(v, (int, float)) or name in ("alias",):
                continue
            err = m.get(name + "_stderr," + k.split(",", 1)[1]) if "," in k else None
            d[name] = (float(v), float(err) if isinstance(err, (int, float)) else None)
        out[task] = d
    return out


def run_tasks_core(model, ctrl, studs, tok, tasks, limit=None, num_fewshot=0, batch_size=2, out=print, simple_evaluate=None, hflm=None,
                   max_length=None):
    if simple_evaluate is None or hflm is None:
        lm_eval, HFLM = _import_lm_eval()
        simple_evaluate, hflm = lm_eval.simple_evaluate, HFLM
    extra = {"max_length": int(max_length)} if max_length else {}   # caps the window of long documents (the converted layers' scan memory grows with it)
    lm = hflm(pretrained=model, tokenizer=tok, batch_size=batch_size, **extra)
    kw = dict(model=lm, tasks=list(tasks), num_fewshot=num_fewshot, limit=limit, log_samples=False)
    out("teacher: %s" % ", ".join(tasks))
    t = _metrics(simple_evaluate(**kw))
    out("hybrid (layers %s): %s" % (sorted(studs), ", ".join(tasks)))
    with ctrl.use(studs):
        h = _metrics(simple_evaluate(**kw))
    rows = []
    for task in t:
        for metric, (tv, te) in t[task].items():
            if metric not in KEEP or task not in h or metric not in h[task]:
                continue
            hv, he = h[task][metric]
            rows.append({"task": task, "metric": metric, "teacher": tv, "teacher_stderr": te, "hybrid": hv, "hybrid_stderr": he, "delta": hv - tv})
    out("\n%-14s %-9s %9s %9s %9s" % ("task", "metric", "teacher", "hybrid", "delta"))
    for r in rows:
        err = " (stderr %.3f)" % r["teacher_stderr"] if r["teacher_stderr"] is not None else ""
        out("%-14s %-9s %9.4f %9.4f %+9.4f%s" % (r["task"], r["metric"], r["teacher"], r["hybrid"], r["delta"], err))
    if limit:
        out("\nlimit=%s examples per task: differences smaller than about two standard errors are not significant." % limit)
    return {"rows": rows, "tasks": list(tasks), "limit": limit, "num_fewshot": num_fewshot, "converted": sorted(studs)}


def run_tasks(sess, tasks, limit=None, num_fewshot=0, batch_size=2, which="best", layers=None, out=print, max_length=None):
    cfg, model, ctrl, studs, dev = compare.load_pair(sess, which, layers)
    tok = compare.load_tokenizer(cfg)
    res = run_tasks_core(model, ctrl, studs, tok, tasks, limit, num_fewshot, batch_size, out, max_length=max_length)
    res.update(session=sess.path, weights=which, model=str(cfg["model"]["name"]), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    d = os.path.join(sess.path, "tasks")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "tasks-%s.json" % time.strftime("%Y%m%d-%H%M%S"))
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    out("saved %s" % path)
    return res
