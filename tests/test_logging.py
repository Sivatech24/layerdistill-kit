import io
import json
import os
import zipfile

import pytest
import torch

from ldkit import diagnose, ui
from ldkit.bundle import make_bundle
from ldkit.cli import main
from ldkit.report import write_session_report
from ldkit.session import Session
from ldkit.trainer import Trainer
from tests.test_recovery import events, make, run_inproc


def test_log_files_are_written_and_errors_log_holds_warnings(tmp_path, monkeypatch):
    s = make(tmp_path, **{"debug.inject": ["nan@15"], "session.log_level": "INFO"})
    assert run_inproc(s, monkeypatch) == 0
    for n in ("ldkit.log", "ldkit.jsonl", "errors.log"):
        assert os.path.getsize(os.path.join(s.d_logs, n)) > 0, n
    recs = [json.loads(l) for l in open(os.path.join(s.d_logs, "ldkit.jsonl"))]
    assert all({"t", "level", "msg"} <= set(r) for r in recs) and any("NaN/Inf" in r["msg"] for r in recs)
    assert "NaN/Inf" in open(os.path.join(s.d_logs, "errors.log")).read()
    assert "step 10 val" not in open(os.path.join(s.d_logs, "errors.log")).read()   # INFO lines stay out of errors.log


def test_logs_command_filters_and_errors_flag(tmp_path, monkeypatch, capsys):
    s = make(tmp_path, **{"debug.inject": ["nan@15"], "session.log_level": "INFO"})
    run_inproc(s, monkeypatch)
    capsys.readouterr()
    assert main(["logs", s.path, "--level", "WARNING"]) == 0
    out = capsys.readouterr().out
    assert "NaN/Inf" in out and "val L" not in out
    assert main(["logs", s.path, "--grep", "summary"]) == 0 and "summary:" in capsys.readouterr().out
    assert main(["logs", s.path, "--errors"]) == 0 and "NaN/Inf" in capsys.readouterr().out


def test_no_duplicate_final_evaluation(tmp_path, monkeypatch):
    s = make(tmp_path)
    run_inproc(s, monkeypatch)
    assert len([e for e in events(s, "eval") if e["step"] == 40]) == 1


def test_summary_tells_you_how_to_continue_when_patience_already_hit(tmp_path):
    s = make(tmp_path)
    t = Trainer(s)
    got = []
    import logging
    h = logging.Handler(); h.emit = lambda r: got.append(r.getMessage()); t.log.addHandler(h); t.log.setLevel(logging.INFO)
    t.step = t.start_step = 7150
    t.summary("no improvement for 40 evaluations")
    text = "\n".join(got)
    assert "already stopped on its patience rule" in text and "stop.patience_evals=40" in text and "ldkit export" in text


def _fake_session(tmp_path, evals, extra=(), **ov):
    s = make(tmp_path, **ov)
    for step, v in evals:
        s.journal("eval", step=step, val=v, improved=False)
    for e in extra:
        s.journal(e[0], **e[1])
    s.update_state(status="completed", reason="no improvement for 40 evaluations", step=7150, samples_seen=14300)
    return s


def test_diagnose_flags_the_spike_and_tiny_validation_set_from_a_real_log(tmp_path):
    # the layer-20 series from the first real RTX 3050 run
    ev = [(1550, {"20": 0.4804}), (1600, {"20": 49.5813}), (1650, {"20": 0.4807})]
    s = _fake_session(tmp_path, [(50, {"20": 1.1644}), (100, {"20": 0.9083}), (150, {"20": 0.7648}), (200, {"20": 0.7306}),
                                 (250, {"20": 0.6898}), (300, {"20": 0.6644}), (400, {"20": 0.6308})] + ev,
                      **{"train.batch_size": 2, "session.n_eval_batches": 2, "data.source": "file", "data.path": "x", "data.n_train": 600})
    titles = [f.title for f in diagnose.diagnose(s)]
    assert any("Validation spike on layer 20 at step 1600" in t for t in titles)
    assert any("validation set is tiny" in t for t in titles)
    assert any("reused about 24 times" in t for t in titles)


def test_diagnose_recognises_convergence_and_failures(tmp_path):
    flat = [(50, {"0": 1.2}), (100, {"0": 0.8})] + [(i * 50, {"0": 0.5962 + (i % 2) * 1e-5}) for i in range(3, 30)]
    s = _fake_session(tmp_path, flat, extra=[("lr_reduced", {"lr": 1e-6, "step": 100})] * 6)
    assert any("converged" in f.title for f in diagnose.diagnose(s))
    s.update_state(status="failed", reason="out of memory even at batch size 1")
    f = [x for x in diagnose.diagnose(s) if x.level == "ERROR"][0]
    assert "memory" in f.title.lower() and "chunk: 4" in f.fix
    s.update_state(status="running")                       # no live process holds the lock: a crashed run
    assert any("process is gone" in x.title for x in diagnose.diagnose(s))


def test_diagnose_command_prints(tmp_path, monkeypatch, capsys):
    s = make(tmp_path)
    run_inproc(s, monkeypatch)
    capsys.readouterr()
    assert main(["diagnose", s.path]) == 0 and "Session completed" in capsys.readouterr().out


def test_bundle_has_no_weights_and_redacts_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    s = make(tmp_path)
    s.journal("x", note=str(tmp_path / "secret"))
    out = make_bundle(s, str(tmp_path / "b.zip"))
    names = zipfile.ZipFile(out).namelist()
    assert {"session.json", "journal.jsonl", "environment.txt"} <= set(names)
    assert not any(n.endswith((".ldck", ".pt", ".safetensors")) for n in names)
    assert str(tmp_path) not in zipfile.ZipFile(out).read("session.json").decode()


def test_session_report_renders_and_clips_spikes(tmp_path, monkeypatch):
    s = make(tmp_path)
    run_inproc(s, monkeypatch)
    s.journal("eval", step=45, val={"0": 500.0, "2": 0.5}, improved=False)
    p = write_session_report(s, str(tmp_path / "r.html"))
    html = open(p).read()
    assert "<svg" in html and "Validation loss" in html and "clipped" in html and "Findings" in html


def test_example_command(tmp_path, capsys):
    assert main(["example"]) == 0 and "rtx3050-8gb" in capsys.readouterr().out
    out = str(tmp_path / "c.yaml")
    assert main(["example", "rtx3050-8gb", "-o", out]) == 0 and "Qwen3-1.7B" in open(out).read()
    assert main(["example", "rtx3050-8gb", "-o", out]) == 2        # refuses to overwrite
    assert main(["example", "nope"]) == 2


def test_console_json_mode_and_live_line_off_without_tty():
    import logging
    buf = io.StringIO()
    lg = logging.getLogger("t.json"); lg.handlers.clear(); lg.propagate = False; lg.setLevel(logging.INFO)
    lg.addHandler(ui.ConsoleHandler(None, "json", buf))
    lg.warning("hello %d", 3)
    rec = json.loads(buf.getvalue())
    assert rec["level"] == "WARNING" and rec["msg"] == "hello 3"
    assert ui.LiveLine(io.StringIO()).active is False
    assert ui.fmt_duration(3725) == "1:02:05"
