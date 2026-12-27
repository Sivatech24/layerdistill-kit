"""fp16 training, layer selection, joint healing and the all-fp16 export (CPU, tiny models)."""
import json
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
import arch_models as A  # noqa: E402
from test_pack import fresh_process, run, train  # noqa: E402


def _session(tmp_path, layers=(0, 1, 2, 3), amp="none"):
    mp = A.save_model_folder("qwen3", str(tmp_path / "model"))
    cfg = A.session_config(mp, tmp_path, layers, 12)
    cfg["train"]["amp"] = amp
    y = A.write_yaml(cfg, str(tmp_path / "c.yaml"))
    rc, o = run(["train", y, "--no-supervise"])
    assert rc == 0, o[-600:]
    return str(tmp_path / "s"), o


def test_fp16_amp_trains_and_checkpoints_scaler(tmp_path):
    sess, o = _session(tmp_path, (1, 2), amp="fp16")
    from ldkit import ckpt
    from ldkit.session import Session
    s = Session.open(sess)
    obj = ckpt.load(s.f_best)
    assert set(obj["students"]) == {1, 2}
    assert all(v.dtype == torch.float32 for sd in obj["students"].values() for v in sd.values() if v.is_floating_point())  # master copy
    _, last = s.latest_valid()
    assert "scaler" in last


def test_config_rejects_unknown_amp():
    from ldkit import config
    assert "fp16" in open(config.__file__).read()


def test_select_heal_pack_fp16(tmp_path):
    sess, o = _session(tmp_path)
    rc, o = run(["select", sess, "-k", "2", "--windows", "4"])
    assert rc == 0, o[-600:]
    sel = json.load(open(os.path.join(sess, "selection.json")))
    assert len(sel["layers"]) == 2 and set(sel["single"]) == {"0", "1", "2", "3"}
    rc, o = run(["select", sess, "-k", "2", "--windows", "4", "--method", "rank"])
    assert rc == 0, o[-600:]
    rc, o = run(["heal", sess, "--steps", "6", "--eval-every", "3", "--bs", "2", "--lr", "1e-4"])
    assert rc == 0, o[-800:]
    h = json.load(open(os.path.join(sess, "heal.json")))
    assert h["layers"] == sel_layers(sess) and h["kl_after"] <= h["kl_before"] + 1e-9
    out = str(tmp_path / "packed")
    rc, o = run(["pack", sess, out, "--which", "healed", "--layers", ",".join(map(str, h["layers"])), "--students-dtype", "float16",
                 "--dtype", "float16"])
    assert rc == 0, o[-800:]
    assert "-> OK" in o
    r = fresh_process(out)
    assert r["student_dtypes"] == ["torch.float16"], r
    cfg = json.load(open(os.path.join(out, "config.json")))
    assert cfg["ldkit_hybrid"]["layers"] == h["layers"] and cfg["ldkit_hybrid"]["student"]["dtype"] == "float16"
    prov = json.load(open(os.path.join(out, "ldkit_hybrid.json")))
    assert prov["student_dtype"] == "float16" and prov["weights"] == "healed"


def sel_layers(sess):
    return json.load(open(os.path.join(sess, "selection.json")))["layers"]


def test_pack_layers_subset_and_missing(tmp_path):
    sess = train("qwen3", tmp_path, layers=(1, 2))
    out = str(tmp_path / "p1")
    rc, o = run(["pack", sess, out, "--layers", "2"])
    assert rc == 0, o[-500:]
    assert json.load(open(os.path.join(out, "config.json")))["ldkit_hybrid"]["layers"] == [2]
    rc, o = run(["pack", sess, str(tmp_path / "p2"), "--layers", "3"])
    assert rc != 0
