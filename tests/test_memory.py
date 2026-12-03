"""Loading must not need the whole model in CPU RAM, and an impossible load must be refused, not attempted."""
import subprocess
import sys

import pytest
import torch

from ldkit import memory
from ldkit.cli import main
from ldkit.config import DEFAULTS, _merge
from ldkit.errors import ModelLoadError
from ldkit.modelio import load_model

import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def local_model(tmp_path_factory):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    d = str(tmp_path_factory.mktemp("m") / "m")
    c = Qwen3Config(vocab_size=8000, hidden_size=512, intermediate_size=1536, num_hidden_layers=8,
                    num_attention_heads=8, num_key_value_heads=4, head_dim=64)
    Qwen3ForCausalLM(c).to(torch.bfloat16).save_pretrained(d)
    return d


@pytest.fixture(scope="module")
def big_model(tmp_path_factory):
    """~170M parameters (680 MB as fp32): large enough that loading weights dominates the process's peak memory."""
    from transformers import Qwen3Config, Qwen3ForCausalLM
    d = str(tmp_path_factory.mktemp("big") / "m")
    c = Qwen3Config(vocab_size=32000, hidden_size=1024, intermediate_size=3072, num_hidden_layers=8,
                    num_attention_heads=16, num_key_value_heads=8, head_dim=64)
    Qwen3ForCausalLM(c).to(torch.bfloat16).save_pretrained(d)
    return d


def mcfg(name, **kw):
    m = _merge(DEFAULTS, {})["model"]
    m.update(name=name, device="cpu", **kw)
    return m


def test_meta_model_has_no_weights(local_model):
    m = memory.meta_model(mcfg(local_model))
    assert all(p.is_meta for p in m.parameters()) and memory.n_params(m) > 1e6


def test_inspect_peak_ram_does_not_scale_with_weights(big_model):
    code = ("import resource,sys;from ldkit.tools import inspect_model;from ldkit.config import DEFAULTS,_merge;"
            "m=_merge(DEFAULTS,{})['model'];m.update(name=sys.argv[1],device='cpu');inspect_model(m,out=lambda s:None);"
            "print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)")
    code2 = code.replace("inspect_model(m,out=lambda s:None)", "from ldkit.modelio import load_model;load_model(m)")
    env = dict(os.environ, PYTHONPATH=ROOT)
    for _ in range(3):   # peak RSS is noisy on a loaded machine: accept the claim if any of 3 fresh measurements shows it
        inspect_rss = int(subprocess.check_output([sys.executable, "-c", code, big_model], env=env))
        load_rss = int(subprocess.check_output([sys.executable, "-c", code2, big_model], env=env))
        if load_rss - inspect_rss > 150:
            break
    assert load_rss - inspect_rss > 150, (inspect_rss, load_rss)  # MB: loading the weights costs real memory, inspecting does not


def test_dtype_auto_and_bf16_load_keeps_half_precision(local_model):
    assert memory.resolve_dtype("auto", "cpu") == "float32"
    model, _ = load_model(mcfg(local_model, dtype="bfloat16"))
    assert next(model.parameters()).dtype == torch.bfloat16
    assert not any(p.requires_grad for p in model.parameters())


def test_cpu_load_that_cannot_fit_is_refused(local_model, monkeypatch):
    monkeypatch.setattr(memory, "ram_available", lambda: 10 * 2 ** 20)
    with pytest.raises(ModelLoadError) as e:
        load_model(mcfg(local_model, dtype="float32"))
    assert "RAM" in str(e.value) and e.value.hint


def test_gpu_that_cannot_fit_is_refused(monkeypatch):
    monkeypatch.setattr(memory, "vram_free", lambda d: (1 * 2 ** 30, 8 * 2 ** 30))
    with pytest.raises(ModelLoadError) as e:
        memory.check_fits(int(1.7e9), "float32", "cuda")        # 6.8 GB of weights, 1 GiB free
    assert "VRAM" in str(e.value)
    monkeypatch.setattr(memory, "vram_free", lambda d: (int(7.2 * 2 ** 30), 8 * 2 ** 30))
    assert memory.check_fits(int(1.7e9), "bfloat16", "cuda") == []   # Qwen3-1.7B bf16 (3.4 GB) fits an RTX 3050 8 GB


def test_streaming_eval_matches_stored_logits_eval(local_model):
    from ldkit.adapters import HybridController
    from ldkit.evaluate import compare, compare_stream, teacher_logits
    from ldkit.student import build_student
    model, dev = load_model(mcfg(local_model, dtype="float32"))
    ctrl = HybridController(model)
    studs = {1: build_student(512, _merge(DEFAULTS, {})["student"])}
    ids = torch.randint(0, 8000, (4, 24))
    ref = teacher_logits(model, ids, 2, dev)
    with ctrl.use(studs):
        old = compare(model, ids, ref, 2, dev)
    new = compare_stream(model, ctrl, studs, ids, 2, dev)
    assert new["ppl"] == pytest.approx(old["ppl"], rel=1e-4) and new["top1_agree"] == pytest.approx(old["top1_agree"])
    assert new["kl_to_teacher"] == pytest.approx(old["kl_to_teacher"], rel=1e-3, abs=1e-6)


def test_download_failure_is_a_clean_error(monkeypatch, tmp_path):
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **k: (_ for _ in ()).throw(RuntimeError("403 Forbidden")))
    assert main(["download", "x/y", "--dir", str(tmp_path)]) == 1
