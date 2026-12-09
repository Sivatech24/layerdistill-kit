import os
import pytest
import torch

from ldkit.adapters import HybridController, capture, sanity_forward
from ldkit.config import load_config
from ldkit.cli import main
from ldkit.distill import distill_layer
from ldkit.errors import ConfigError, LayerDiscoveryError
from ldkit.mamba import MambaBlock, selective_scan_chunked, selective_scan_reference
from ldkit.modelio import load_model


@pytest.fixture(scope="module")
def tiny():
    cfg = load_config(None)
    model, dev = load_model(cfg["model"])
    return cfg, model, HybridController(model), dev


@pytest.mark.parametrize("L", [1, 15, 16, 37])
def test_chunked_scan_matches_reference(L):
    torch.manual_seed(1)
    b, di, n = 2, 8, 4
    u, B, C = torch.randn(b, L, di), torch.randn(b, L, n), torch.randn(b, L, n)
    dt = torch.rand(b, L, di) * 0.1 + 0.001
    A = -torch.arange(1, n + 1).float().repeat(di, 1)
    D = torch.ones(di)
    assert torch.allclose(selective_scan_chunked(u, dt, A, B, C, D), selective_scan_reference(u, dt, A, B, C, D), atol=1e-4)


def test_block_is_causal_and_finite_on_large_dt():
    m = MambaBlock(16).eval()
    x = torch.randn(1, 40, 16)
    y1 = m(x)
    x2 = x.clone(); x2[:, 30:] += 5
    assert torch.allclose(y1[:, :30], m(x2)[:, :30], atol=1e-5)
    m.dt_proj.bias.data.fill_(8.0)  # huge step sizes: must not overflow
    assert torch.isfinite(m(x * 10)).all()


def test_capture_shapes_and_forward_stops(tiny):
    cfg, model, ctrl, dev = tiny
    ids = torch.randint(0, 256, (2, 20))
    x, y = capture(model, ctrl, 1, ids)
    assert x.shape == y.shape == (2, 20, 64)


def test_distillation_reduces_loss_and_swap_restores_exactly(tiny):
    cfg, model, ctrl, dev = tiny
    ids = torch.randint(0, 256, (16, 32))
    d = dict(cfg["distill"], steps=80)
    before = model(input_ids=ids[:2]).logits
    student, st = distill_layer(model, ctrl, 0, ids, cfg["student"], d, dev, log=lambda *_: None)
    assert st["loss_last"] < 0.2 * st["loss_first"]
    with ctrl.use({0: student}):
        ok, shape = sanity_forward(model, ids[:2])
        assert ok and shape == (2, 32, 256)
        assert ctrl.converted() == [0]
        assert not torch.equal(model(input_ids=ids[:2]).logits, before)
    assert ctrl.converted() == []
    assert torch.equal(model(input_ids=ids[:2]).logits, before)


def test_bad_layer_index_has_hint(tiny):
    _, _, ctrl, _ = tiny
    with pytest.raises(LayerDiscoveryError) as e:
        ctrl.check_index(99)
    assert e.value.hint


def test_config_unknown_key_suggests():
    with pytest.raises(ConfigError) as e:
        load_config(None, {"distill.stepz": 3})
    assert "unknown override" in str(e.value)


def test_config_bad_loss_and_missing_file(tmp_path):
    with pytest.raises(ConfigError):
        load_config(None, {"distill.loss": "l9"})
    assert main(["run", str(tmp_path / "nope.yaml")]) == 2


def test_cli_end_to_end(tmp_path):
    out = tmp_path / "r"
    rc = main(["run", "--set", "output.dir=%s" % out, "--set", "distill.steps=20", "--set", "sweep.layers=[0,1]"])
    assert rc == 0 and (out / "results.json").exists() and (out / "report.html").exists()
    import json
    res = json.loads((out / "results.json").read_text())
    assert res["restore_exact"] and len(res["results"]) == 2


def _scan_inputs(scale_dt, L=40, b=2, di=8, n=4, seed=5):
    torch.manual_seed(seed)
    u, B, C = (torch.randn(b, L, di, requires_grad=True), torch.randn(b, L, n, requires_grad=True),
               torch.randn(b, L, n, requires_grad=True))
    dt = (torch.rand(b, L, di) * scale_dt + 1e-3).requires_grad_()
    A = (-torch.arange(1, n + 1).float().repeat(di, 1) * 4).requires_grad_()
    return u, dt, A, B, C, torch.ones(di, requires_grad=True)


def test_scan_gradients_match_reference():
    ins = _scan_inputs(0.3)
    g1 = torch.autograd.grad(selective_scan_chunked(*ins, chunk=8).pow(2).sum(), ins)
    g2 = torch.autograd.grad(selective_scan_reference(*ins).pow(2).sum(), ins)
    for a, b in zip(g1, g2):
        assert torch.allclose(a, b, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("scale_dt", [1.0, 5.0, 50.0])
def test_scan_backward_is_finite_for_huge_steps(scale_dt):
    """Regression: the old closed-form scan gave NaN gradients (finite loss) once dt grew during training."""
    ins = _scan_inputs(scale_dt, L=64)
    for chunk in (4, 8, 16):
        gs = torch.autograd.grad(selective_scan_chunked(*ins, chunk=chunk).pow(2).sum(), ins)
        assert all(torch.isfinite(g).all() for g in gs), (scale_dt, chunk)


def test_training_a_wide_student_stays_finite():
    torch.manual_seed(0)
    m = MambaBlock(256, chunk=8)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
    x = torch.randn(2, 64, 256)
    y = torch.tanh(torch.cumsum(x, 1) / 8)
    for _ in range(60):
        loss = (m(x) - y).pow(2).mean()
        opt.zero_grad(); loss.backward()
        assert torch.isfinite(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0))
        opt.step()
    assert loss < 0.2


def test_compare_prompts(tmp_path):
    import yaml, subprocess, sys, json, glob
    cfg = {"model": {"name": "tiny"}, "train": {"layers": [0, 2], "batch_size": 4, "seq_len": 32, "lr": 0.003},
           "stop": {"max_steps": 20}, "session": {"name": "c", "root": str(tmp_path), "ckpt_every": 10, "eval_every": 10, "log_level": "ERROR"}}
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg))
    env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    subprocess.run([sys.executable, "-m", "ldkit", "train", str(p), "--no-supervise"], check=True, capture_output=True, env=env)
    r = subprocess.run([sys.executable, "-m", "ldkit", "compare", str(tmp_path / "c"), "-p", "hello", "--max-new-tokens", "6", "--each"],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    j = json.load(open(glob.glob(str(tmp_path / "c" / "compare" / "*.json"))[0]))
    assert len(j["variants"]) == 3 and len(j["prompts"][0]["teacher"]["tokens"]) == 6
    assert glob.glob(str(tmp_path / "c" / "compare" / "*.html"))


def _tiny_qwen(layers=4, vocab=256):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=layers, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16, max_position_embeddings=512, tie_word_embeddings=False)
    return Qwen3ForCausalLM(cfg).eval()


def test_mamba_step_matches_forward():
    from ldkit.mamba import MambaBlock
    torch.manual_seed(1)
    blk = MambaBlock(32, d_state=8, chunk=4).eval()
    x = torch.randn(2, 21, 32)
    with torch.no_grad():
        full = blk(x)
        pre, st = blk.forward_with_state(x[:, :9])
        assert torch.allclose(pre, full[:, :9], atol=1e-5)
        for t in range(9, 21):
            y, st = blk.step(x[:, t], st)
            assert torch.allclose(y, full[:, t], atol=1e-4), t
        # prefill shorter than the conv window must also work
        pre2, st2 = blk.forward_with_state(x[:, :2])
        y, _ = blk.step(x[:, 2], st2)
        assert torch.allclose(y, full[:, 2], atol=1e-4)


def test_cached_generation_equals_full_recompute():
    from ldkit.adapters import HybridController
    from ldkit.mamba import MambaBlock
    from ldkit import compare
    model = _tiny_qwen()
    ctrl = HybridController(model, None, None)
    studs = {l: MambaBlock(64, d_state=8, chunk=4).eval() for l in (1, 2)}
    ids = torch.randint(0, 256, (1, 17))
    with compare.hybrid(ctrl, studs):
        gen, lg = compare.greedy_cached(model, ids, 10, set(), ctrl, keep_logits=True)
    with ctrl.use(studs):           # reference: no cache, the whole sequence recomputed every step
        for i in range(len(gen)):
            full = torch.cat([ids, torch.tensor([gen[:i]], dtype=torch.long)], 1)
            ref = model(input_ids=full, use_cache=False).logits[0, -1].float()
            assert torch.allclose(lg[i], ref, atol=1e-3), (i, float((lg[i] - ref).abs().max()))
    # teacher alone through the same function
    t_gen = compare.greedy_cached(model, ids, 6, set())
    assert t_gen == compare.greedy(model, ids, 6, set())
    assert not ctrl.converted()


def test_layer0_conversion_falls_back_to_recompute():
    from ldkit.adapters import HybridController
    from ldkit.mamba import MambaBlock
    from ldkit import compare
    from ldkit.errors import LDKitError
    model = _tiny_qwen(layers=3)
    ctrl = HybridController(model, None, None)
    studs = {0: MambaBlock(64, d_state=8, chunk=4).eval()}
    ids = torch.randint(0, 256, (1, 9))
    with compare.hybrid(ctrl, studs):
        assert not ctrl.stateful
        a = compare.generate(model, ids, 5, set(), ctrl)
    with ctrl.use(studs):
        assert a == compare.greedy(model, ids, 5, set())
    with ctrl.use(studs, stateful=True):
        with pytest.raises(LDKitError):
            compare.greedy_cached(model, ids, 3, set(), ctrl)


def _hybrid_setup(layers=(1, 2), n_layers=4):
    from ldkit.adapters import HybridController
    from ldkit.mamba import MambaBlock
    model = _tiny_qwen(layers=n_layers)
    ctrl = HybridController(model, None, None)
    return model, ctrl, {l: MambaBlock(64, d_state=8, chunk=4).eval() for l in layers}


def test_bench_core_cpu():
    from ldkit import bench
    model, ctrl, studs = _hybrid_setup()
    lines = []
    res = bench.run_bench_core(model, ctrl, studs, "cpu", [64, 128], decode_tokens=3, reps=2, out=lines.append)
    assert [r["length"] for r in res["rows"]] == [64, 128]
    r = res["rows"][1]
    assert r["teacher"]["prefill_ms"] > 0 and r["hybrid"]["decode_ms_per_token"] > 0
    assert r["teacher"]["peak_total_mib"] is None            # CPU: no accelerator peak counter, reported as n/a
    # 2 of 4 layers converted -> the analytic cache must shrink, but by less than half-plus-state
    assert 0 < r["analytic_saving_pct"] < 50
    assert not ctrl.converted()                              # teacher restored
    with pytest.raises(Exception):
        bench.run_bench_core(model, ctrl, {0: studs[1]}, "cpu", [64])


def test_needle_core_cpu_and_determinism():
    import random
    from ldkit import needle
    from ldkit.compare import ByteTokenizer
    tok = ByteTokenizer()
    ids, key, value = needle.build_prompt(tok, 300, 0.5, random.Random(5))
    assert 290 <= len(ids) <= 310 and tok.decode(ids).count(value) == 1 and key in tok.decode(ids)
    assert needle.build_prompt(tok, 300, 0.5, random.Random(5))[0] == ids
    pos_lo = tok.decode(needle.build_prompt(tok, 600, 0.1, random.Random(1))[0]).find("secret code for")
    pos_hi = tok.decode(needle.build_prompt(tok, 600, 0.9, random.Random(1))[0]).find("secret code for")
    assert pos_lo < pos_hi
    model, ctrl, studs = _hybrid_setup()
    lines = []
    res = needle.run_needle_core(model, ctrl, studs, tok, "cpu", [200, 256], [0.1, 0.9], 2, out=lines.append)
    assert len(res["cells"]) == 4 and len(res["summary"]) == 2
    assert all(0 <= c["teacher"] <= 1 and 0 <= c["hybrid"] <= 1 for c in res["cells"])
    assert not ctrl.converted()


def test_tasks_core_with_stub_harness():
    from ldkit import tasks
    model, ctrl, studs = _hybrid_setup()
    seen = []
    seen_kw = []

    class FakeLM:
        def __init__(self, pretrained, tokenizer, batch_size, **kw):
            self.m = pretrained
            seen_kw.append(kw)

    def fake_eval(model, tasks, num_fewshot, limit, log_samples):
        swapped = bool(ctrl.converted())
        seen.append(swapped)
        return {"results": {"arc_easy": {"alias": "arc_easy", "acc,none": 0.60 - 0.05 * swapped, "acc_stderr,none": 0.02,
                                         "acc_norm,none": 0.55 - 0.04 * swapped, "acc_norm_stderr,none": 0.02},
                            "wikitext": {"alias": "wikitext", "word_perplexity,none": 20.0 + 3 * swapped, "word_perplexity_stderr,none": "N/A"}}}

    lines = []
    res = tasks.run_tasks_core(model, ctrl, studs, object(), ["arc_easy"], limit=50, out=lines.append, simple_evaluate=fake_eval, hflm=FakeLM,
                               max_length=2048)
    assert seen_kw[0] == {"max_length": 2048}
    assert seen == [False, True]                     # teacher first, then the converted model
    r = {(x["task"], x["metric"]): x for x in res["rows"]}
    assert abs(r[("arc_easy", "acc")]["delta"] + 0.05) < 1e-9 and r[("arc_easy", "acc")]["teacher_stderr"] == 0.02
    assert abs(r[("wikitext", "word_perplexity")]["delta"] - 3) < 1e-9      # perplexity metrics are reported too
    assert not ctrl.converted()


def test_tasks_without_harness_gives_hint(monkeypatch):
    import builtins
    from ldkit import tasks
    from ldkit.errors import LDKitError
    real = builtins.__import__

    def fake(name, *a, **k):
        if name.startswith("lm_eval"):
            raise ImportError("no lm_eval")
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(LDKitError) as e:
        tasks._import_lm_eval()
    assert "pip install" in str(e.value) or "pip install" in (getattr(e.value, "hint", "") or "")
