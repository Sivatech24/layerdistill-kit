"""Fault-injection tests: every recovery path in the trainer/supervisor/session layer."""
import os
import signal
import subprocess
import sys
import time

import pytest
import torch

from ldkit import ckpt
from ldkit.cli import main
from ldkit.config import load_config
from ldkit.errors import ConfigError
from ldkit.session import Session, SessionBusy
from ldkit.supervisor import supervise
from ldkit.trainer import Trainer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV = dict(os.environ, PYTHONPATH=ROOT)


def make(tmp, name="s", **ov):
    base = {"session.root": str(tmp), "session.name": name, "train.layers": [0, 2], "train.seq_len": 32,
            "train.lr": 0.003, "stop.max_steps": 40, "session.ckpt_every": 10, "session.eval_every": 10,
            "recovery.restart_delay": 0.05, "session.log_level": "ERROR"}
    base.update(ov)
    return Session.create(str(tmp), name, load_config(None, base))


def run_inproc(sess, monkeypatch):
    monkeypatch.setattr(Trainer, "_signals", lambda self: None)
    return Trainer(sess).run()


def last_students(sess):
    step, obj = sess.latest_valid()
    return step, obj["students"]


def events(sess, name):
    return [e for e in sess.read_journal() if e["event"] == name]


def worker(sess, *extra):
    return subprocess.Popen([sys.executable, "-m", "ldkit", "worker", sess.path, *extra], env=ENV, cwd=ROOT,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def test_clean_run_stops_and_saves_best(tmp_path, monkeypatch):
    s = make(tmp_path)
    assert run_inproc(s, monkeypatch) == 0
    st = s.read_state()
    assert st["status"] == "completed" and st["last_ckpt"] == 40
    assert [x for x, _ in s.list_ckpts()] == [0, 10, 20, 30, 40][-5:]
    b = ckpt.load(s.f_best)
    assert set(b["students"]) == {0, 2} and all(v < 5 for v in b["val"].values())
    assert os.path.getsize(s.f_metrics) > 0 and os.path.exists(os.path.join(s.d_logs, "ldkit.log"))


def test_power_cut_resume_matches_uninterrupted_run(tmp_path, monkeypatch):
    a = make(tmp_path, "straight")
    run_inproc(a, monkeypatch)
    b = make(tmp_path, "crashy", **{"debug.inject": ["crash@25"]})
    assert worker(b).wait(60) == 137          # os._exit: nothing flushed, no finally blocks
    assert b.read_state()["status"] == "running" and not b.is_running()
    assert worker(b).wait(60) == 0
    assert events(b, "unclean_shutdown_detected") and events(b, "resumed")[0]["from_step"] == 20
    sa, wa = last_students(a)
    sb, wb = last_students(b)
    assert sa == sb == 40
    for l in wa:
        for k in wa[l]:
            assert torch.allclose(wa[l][k], wb[l][k], atol=1e-5), (l, k)


def test_real_sigkill_then_resume(tmp_path):
    s = make(tmp_path, **{"stop.max_steps": 300, "session.ckpt_every": 10})
    p = worker(s)
    t0 = time.time()
    while len(s.list_ckpts()) < 3 and time.time() - t0 < 60:
        time.sleep(0.2)
    p.send_signal(signal.SIGKILL)
    p.wait()
    assert len(s.list_ckpts()) >= 3
    assert main(["set", s.path, "stop.max_steps=60"]) == 0   # parameters can be changed between runs
    assert worker(s).wait(90) == 0
    assert s.read_state()["last_ckpt"] == 60 and events(s, "unclean_shutdown_detected")


def test_sigint_is_graceful_and_resumable(tmp_path):
    s = make(tmp_path, **{"stop.max_steps": 100000, "session.ckpt_every": 1000})
    p = worker(s)
    t0 = time.time()
    while not s.read_state().get("pid") and time.time() - t0 < 60:
        time.sleep(0.1)
    time.sleep(2.0)
    p.send_signal(signal.SIGINT)
    assert p.wait(60) == 130
    st = s.read_state()
    assert st["status"] == "stopped" and "SIGINT" in st["reason"] and st["last_ckpt"] > 0   # saved on the way out
    assert main(["set", s.path, "stop.max_steps=%d" % (st["last_ckpt"] + 5)]) == 0
    assert worker(s).wait(60) == 0


def test_corrupt_latest_checkpoint_falls_back(tmp_path, monkeypatch):
    s = make(tmp_path, **{"debug.inject": ["corrupt_latest@35"], "stop.max_steps": 35})
    run_inproc(s, monkeypatch)
    assert main(["verify", s.path]) == 1
    main(["set", s.path, "stop.max_steps=50"])
    assert run_inproc(Session.open(s.path), monkeypatch) == 0
    assert os.listdir(os.path.join(s.d_ckpt, "corrupt")) == ["step-00000035.ldck"]
    assert events(s, "ckpt_corrupt") and events(s, "resumed")[-1]["from_step"] == 30
    assert s.read_state()["last_ckpt"] == 50


def test_truncated_checkpoint_never_loads(tmp_path):
    p = str(tmp_path / "x.ldck")
    ckpt.save(p, {"w": torch.ones(100)})
    raw = open(p, "rb").read()
    open(p, "wb").write(raw[: len(raw) // 2])       # a torn write
    with pytest.raises(ckpt.CheckpointError):
        ckpt.load(p)
    open(p, "wb").write(raw[:-1] + bytes([raw[-1] ^ 1]))  # bit rot
    with pytest.raises(ckpt.CheckpointError):
        ckpt.load(p)


def test_nan_rolls_back_and_lowers_lr(tmp_path, monkeypatch):
    s = make(tmp_path, **{"debug.inject": ["nan@15"]})
    assert run_inproc(s, monkeypatch) == 0
    nb = events(s, "nan_rollback")
    assert nb and nb[0]["to_step"] == 10 and nb[0]["lr"] == pytest.approx(0.0015)
    assert s.read_state()["status"] == "completed"


def test_repeated_nan_ends_as_diverged(tmp_path, monkeypatch):
    s = make(tmp_path, **{"debug.inject": ["nan@5"], "recovery.max_nan_retries": 0})
    assert run_inproc(s, monkeypatch) == 65
    assert s.read_state()["status"] == "failed"


def test_oom_halves_batch(tmp_path, monkeypatch):
    s = make(tmp_path, **{"debug.inject": ["oom@8"], "train.batch_size": 8})
    assert run_inproc(s, monkeypatch) == 0
    assert events(s, "oom_backoff")[0]["bs"] == 4 and s.read_state()["bs"] == 4


def test_disk_full_prunes_and_retries(tmp_path, monkeypatch):
    s = make(tmp_path, **{"debug.inject": ["enospc@20"]})
    assert run_inproc(s, monkeypatch) == 0
    assert events(s, "disk_full") and s.read_state()["last_ckpt"] == 40


def test_gpu_fault_restarts_on_fallback_device(tmp_path):
    s = make(tmp_path, **{"debug.inject": ["gpu@12"]})
    assert supervise(s.path) == 0
    assert [e["code"] for e in events(s, "worker_exit")] == [75]
    assert events(s, "device_fallback")[0]["device"] == "cpu" and s.read_state()["status"] == "completed"


def test_software_failure_is_restarted_and_traceback_recorded(tmp_path):
    s = make(tmp_path, **{"debug.inject": ["exception@5"]})
    assert supervise(s.path) == 0
    assert events(s, "crash") and "ZeroDivisionError" in events(s, "crash")[0]["traceback"]
    assert s.read_state()["status"] == "completed" and s.read_state()["restarts"] == 1


def test_supervisor_gives_up_after_max_restarts(tmp_path):
    s = make(tmp_path, **{"debug.inject": ["exception@3", "exception@4"], "recovery.max_restarts": 1})
    assert supervise(s.path) == 70          # second distinct fault exceeds the budget
    assert events(s, "supervisor_giving_up")


def test_rollback_and_resume(tmp_path, monkeypatch):
    s = make(tmp_path)
    run_inproc(s, monkeypatch)
    assert main(["rollback", s.path, "--to", "20"]) == 0
    assert [x for x, _ in s.list_ckpts()] == [0, 10, 20]
    assert sorted(os.listdir(os.path.join(s.d_ckpt, "rolled_back"))) == ["step-00000030.ldck", "step-00000040.ldck"]
    assert run_inproc(Session.open(s.path), monkeypatch) == 0
    assert events(s, "resumed")[-1]["from_step"] == 20 and s.read_state()["last_ckpt"] == 40
    assert main(["rollback", s.path, "--to", "7"]) != 0


def test_one_writer_at_a_time(tmp_path):
    s = make(tmp_path)
    s.acquire()
    try:
        assert Session.open(s.path).is_running()
        with pytest.raises(SessionBusy):
            Session.open(s.path).acquire()
        assert main(["train", s.path, "--no-supervise"]) == 1
    finally:
        s.release()


def test_architecture_is_frozen_after_training(tmp_path, monkeypatch):
    s = make(tmp_path)
    run_inproc(s, monkeypatch)
    assert main(["set", s.path, "student.d_state=8"]) == 1
    assert main(["set", s.path, "train.lr=0.001", "stop.max_steps=50"]) == 0


def test_config_requires_a_stop_rule():
    with pytest.raises(ConfigError):
        load_config(None, {"stop.max_steps": None})


def test_export_and_evaluate_best(tmp_path, monkeypatch):
    s = make(tmp_path)
    run_inproc(s, monkeypatch)
    assert main(["evaluate", s.path]) == 0
    out = str(tmp_path / "student.pt")
    assert main(["export", s.path, out]) == 0
    assert set(torch.load(out, weights_only=True)["students"]) == {"0", "2"}


def test_low_ram_stops_cleanly_before_the_machine_freezes(tmp_path, monkeypatch):
    from ldkit import memory
    s = make(tmp_path, **{"stop.max_steps": 1000})
    monkeypatch.setattr(memory, "ram_available", lambda: 50 * 2 ** 20)
    assert run_inproc(s, monkeypatch) == 76
    st = s.read_state()
    assert st["status"] == "stopped" and st["reason"] == "low_memory" and st["last_ckpt"] == st["step_live"] > 0


def test_setup_failure_is_not_retried(tmp_path):
    """Regression (real log): a bad dataset made the supervisor reload the model 10 times. Deterministic setup errors must stop at once."""
    s = make(tmp_path, **{"data.source": "file", "data.path": str(tmp_path / "missing.txt"), "model.name": "tiny"})
    assert supervise(s.path) == 78
    assert events(s, "worker_exit") == [] and s.read_state()["status"] == "failed"
    assert s.read_state()["reason"]  # tokenizer or file error, whichever is hit first


def test_legacy_wikitext_name_is_mapped_and_export_without_training_is_clear(tmp_path):
    from ldkit.data import LEGACY_DATASETS
    assert LEGACY_DATASETS["wikitext"] == "Salesforce/wikitext"
    s = make(tmp_path)
    assert main(["export", s.path, str(tmp_path / "x.pt")]) == 1


def _bad_batch(monkeypatch, lo, hi):
    """A DATA-dependent failure (the same batch always overflows) - the case that looped forever on a real run."""
    orig = Trainer._forward_loss

    def bad(self, l, x):
        out = orig(self, l, x)
        return out * float("nan") if lo <= self.samples < hi else out
    monkeypatch.setattr(Trainer, "_forward_loss", bad)


def test_bad_batch_is_not_replayed_after_rollback(tmp_path, monkeypatch):
    """Rollback must move past the failing batch and keep counting retries; before the fix it replayed the batch forever."""
    s = make(tmp_path, **{"train.batch_size": 2})
    _bad_batch(monkeypatch, 46, 48)                       # step 23
    assert run_inproc(s, monkeypatch) == 0
    assert len(events(s, "nan_rollback")) == 1
    assert s.read_state()["status"] == "completed"


def test_deterministic_nan_gives_up_instead_of_looping(tmp_path, monkeypatch):
    s = make(tmp_path, **{"train.batch_size": 2, "recovery.max_nan_retries": 3})
    _bad_batch(monkeypatch, 40, 10 ** 9)                  # everything from here on is bad
    assert run_inproc(s, monkeypatch) == 65
    assert len(events(s, "nan_rollback")) == 3 and s.read_state()["status"] == "failed"


def test_fp16_skips_a_bad_batch_without_rollback(tmp_path, monkeypatch):
    s = make(tmp_path, **{"train.batch_size": 2, "train.amp": "fp16"})
    _bad_batch(monkeypatch, 46, 48)
    assert run_inproc(s, monkeypatch) == 0
    assert events(s, "nan_rollback") == [] and s.read_state()["status"] == "completed"


def test_fp16_layer_with_nan_weights_is_detected(tmp_path, monkeypatch):
    s = make(tmp_path, **{"train.batch_size": 2, "train.amp": "fp16", "recovery.max_nan_retries": 1,
                       "stop.max_steps": 260, "session.eval_every": 100, "session.ckpt_every": 100})
    _bad_batch(monkeypatch, 0, 10 ** 9)
    assert run_inproc(s, monkeypatch) == 65
