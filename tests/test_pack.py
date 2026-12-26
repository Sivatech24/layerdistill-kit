"""`ldkit pack`: the standalone folder must load with plain transformers (no ldkit) and behave exactly like ldkit's own hybrid."""
import contextlib
import io
import json
import os
import subprocess
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
import arch_models as A  # noqa: E402

from ldkit import cli  # noqa: E402

PROMPT = [5, 6, 7, 8, 9, 10, 11, 12]
LOAD_AND_GENERATE = """
import json, sys, torch, transformers
from transformers import AutoModelForCausalLM
assert "ldkit" not in sys.modules
m = AutoModelForCausalLM.from_pretrained(sys.argv[1], trust_remote_code=True, **{"dtype" if tuple(map(int, __import__("transformers").__version__.split(".")[:2])) >= (4, 56) else "torch_dtype": "auto"}).eval()
assert "ldkit" not in sys.modules, "the packed folder must not need ldkit"
ids = torch.tensor([%s])
with torch.no_grad():
    g = m.generate(ids, max_new_tokens=6, do_sample=False, min_new_tokens=6)[0].tolist()
    lg = m(input_ids=ids).logits.float()
st = sorted({str(p.dtype) for n, p in m.named_parameters() if ".student." in n})
print("RESULT" + json.dumps({"tf": transformers.__version__, "gen": g[len(ids[0]):], "student_dtypes": st, "last": lg[0, -1].argmax().item()}))
""" % PROMPT


def run(args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        rc = cli.main(args)
    return rc, buf.getvalue()


def train(name, root, layers=(1, 2), dtype="float32"):
    mp = A.save_model_folder(name, str(root / "model"))
    cfg = A.session_config(mp, root, layers, 12)
    cfg["model"]["dtype"] = dtype
    y = A.write_yaml(cfg, str(root / "c.yaml"))
    rc, o = run(["train", y, "--no-supervise"])
    assert rc == 0, o[-400:]
    return str(root / "s")


def reference_tokens(sess_path, n=6):
    from ldkit.compare import greedy, greedy_cached, load_pair, hybrid
    from ldkit.session import Session
    cfg, model, ctrl, studs, dev = load_pair(Session.open(sess_path), "best")
    ids = torch.tensor([PROMPT], device=dev)
    with hybrid(ctrl, studs):
        gen = greedy(model, ids, n, set()) if 0 in studs else greedy_cached(model, ids, n, set(), ctrl)
    return gen


def fresh_process(folder):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    keep = [x for x in os.environ.get("PYTHONPATH", "").split(os.pathsep) if x and not os.path.abspath(x).startswith(root)]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(keep))               # same transformers as the test, but ldkit is NOT importable
    r = subprocess.run([sys.executable, "-c", LOAD_AND_GENERATE, folder], capture_output=True, text=True, env=env, timeout=600)
    assert r.returncode == 0, r.stderr[-800:]
    line = [l for l in r.stdout.splitlines() if l.startswith("RESULT")][-1]
    return json.loads(line[len("RESULT"):])


@pytest.mark.parametrize("name", ["qwen3", "llama", "mistral", "gpt2", "gemma2"])
def test_pack_loads_without_ldkit_and_matches(name, tmp_path):
    sess = train(name, tmp_path)
    out = str(tmp_path / "packed")
    rc, o = run(["pack", sess, out])
    assert rc == 0, o[-600:]
    assert "-> OK" in o
    for f in ("config.json", "model.safetensors", "modeling_ldkit_hybrid.py", "configuration_ldkit_hybrid.py", "ldkit_mamba_core.py",
              "ldkit_hybrid.json", "README.md", "generation_config.json"):
        assert os.path.exists(os.path.join(out, f)), f
    r = fresh_process(out)
    assert r["gen"] == reference_tokens(sess), r                       # cached decoding in the folder == ldkit's hybrid
    assert r["student_dtypes"] == ["torch.float32"], r


def test_pack_bf16_keeps_students_fp32(tmp_path):
    sess = train("llama", tmp_path, dtype="bfloat16")
    out = str(tmp_path / "packed")
    rc, o = run(["pack", sess, out])
    assert rc == 0, o[-600:]
    r = fresh_process(out)
    assert r["student_dtypes"] == ["torch.float32"], r
    cfg = json.load(open(os.path.join(out, "config.json")))
    assert cfg["ldkit_hybrid"]["layers"] == [1, 2] and "bfloat16" in json.dumps({k: v for k, v in cfg.items() if "dtype" in k})


def test_pack_layer0_converted_uses_uncached_path(tmp_path):
    sess = train("qwen3", tmp_path, layers=(0, 1))
    out = str(tmp_path / "packed")
    rc, o = run(["pack", sess, out])
    assert rc == 0, o[-600:]
    assert fresh_process(out)["gen"] == reference_tokens(sess)


def test_pack_refuses_nonempty_folder_and_records_provenance(tmp_path):
    sess = train("qwen3", tmp_path)
    out = tmp_path / "packed"
    out.mkdir()
    (out / "x").write_text("1")
    rc, o = run(["pack", sess, str(out)])
    assert rc != 0 and "not empty" in o
    out2 = str(tmp_path / "packed2")
    assert run(["pack", sess, out2])[0] == 0
    prov = json.load(open(os.path.join(out2, "ldkit_hybrid.json")))
    assert prov["converted_layers"] == [1, 2] and prov["total_layers"] == 4 and prov["step"] == 12
    assert all(len(v["sha256"]) == 64 for v in prov["files"].values())


# ---- several sessions of the same teacher (different layers) packed into ONE model ---------------------------------------------
def train_two(root, name="qwen3", layers_a=(1,), layers_b=(2, 3), dtype="float32"):
    mp = A.save_model_folder(name, str(root / "model"))
    paths = []
    for sname, layers in (("sa", layers_a), ("sb", layers_b)):
        cfg = A.session_config(mp, root, layers, 12)
        cfg["model"]["dtype"] = dtype
        cfg["session"]["name"] = sname
        y = A.write_yaml(cfg, str(root / (sname + ".yaml")))
        rc, o = run(["train", y, "--no-supervise"])
        assert rc == 0, o[-400:]
        paths.append(str(root / sname))
    return paths


def merged_reference_tokens(paths, n=6):
    from ldkit.compare import greedy, greedy_cached, load_pair, hybrid
    from ldkit.session import Session
    cfg, model, ctrl, studs, dev = load_pair(Session.open(paths[0]), "best")
    for p in paths[1:]:
        studs.update(load_pair(Session.open(p), "best")[3])
    ids = torch.tensor([PROMPT], device=dev)
    with hybrid(ctrl, studs):
        gen = greedy(model, ids, n, set()) if 0 in studs else greedy_cached(model, ids, n, set(), ctrl)
    return gen, sorted(studs)


def test_pack_merges_sessions_into_one_model(tmp_path):
    a, b = train_two(tmp_path)
    out = str(tmp_path / "merged")
    rc, o = run(["pack", a, b, out])
    assert rc == 0, o[-800:]
    assert "merging 2 sessions" in o and "-> OK" in o
    cfg = json.load(open(os.path.join(out, "config.json")))
    assert cfg["ldkit_hybrid"]["layers"] == [1, 2, 3]
    prov = json.load(open(os.path.join(out, "ldkit_hybrid.json")))
    assert prov["converted_layers"] == [1, 2, 3] and prov["session"] == "sa, sb" and prov["total_layers"] == 4
    ref, layers = merged_reference_tokens([a, b])
    assert layers == [1, 2, 3]
    r = fresh_process(out)
    assert r["gen"] == ref, r                              # the merged folder == ldkit's hybrid with all three students switched in
    assert r["student_dtypes"] == ["torch.float32"], r
    # the single-session packs are different models (fewer layers), so the merge really combined them
    one = str(tmp_path / "only_a")
    assert run(["pack", a, one])[0] == 0
    assert json.load(open(os.path.join(one, "config.json")))["ldkit_hybrid"]["layers"] == [1]


def test_pack_merge_refuses_overlap_and_different_teacher(tmp_path):
    a, b = train_two(tmp_path, layers_a=(1, 2), layers_b=(2, 3))
    rc, o = run(["pack", a, b, str(tmp_path / "x")])
    assert rc != 0 and "more than one session" in o and not os.path.exists(str(tmp_path / "x" / "model.safetensors"))
    other = tmp_path / "other"
    other.mkdir()
    c = train("llama", other, layers=(1,))                  # a different teacher (llama) than session sa (qwen3)
    rc, o = run(["pack", c, a, str(tmp_path / "y")])
    assert rc != 0 and "cannot merge" in o
