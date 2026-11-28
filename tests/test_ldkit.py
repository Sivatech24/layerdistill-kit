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
