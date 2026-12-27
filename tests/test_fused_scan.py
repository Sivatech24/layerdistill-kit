"""The fused Triton scan, checked in Triton's CPU interpreter against the sequential reference and the portable chunked scan.
(Interpreter = the kernel's logic is verified; speed and GPU compilation can only be checked on a GPU: notebook 7.)"""
import os

import pytest
import torch

from ldkit import mamba as M

pytestmark = pytest.mark.skipif(not M.HAS_TRITON or os.environ.get("TRITON_INTERPRET") != "1", reason="needs triton in interpreter mode")


def make(b=2, l=37, di=24, n=12, dt_scale=0.2, seed=0, dtype=torch.float32, grad=True):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)
    u, B, C, D = r(b, l, di), r(b, l, n), r(b, l, n), r(di)
    dt = torch.rand(b, l, di, generator=g, dtype=torch.float64) * dt_scale + 1e-3
    A = -torch.rand(di, n, generator=g, dtype=torch.float64) * 4 - 0.1
    ts = [t.to(dtype).requires_grad_(grad) for t in (u, dt, A, B, C, D)]
    return ts


def test_forward_matches_reference_and_chunked():
    u, dt, A, B, C, D = make(grad=False)
    ref = M.selective_scan_reference(u, dt, A, B, C, D)
    assert torch.allclose(M.selective_scan_fused(u, dt, A, B, C, D), ref, rtol=1e-4, atol=1e-4)
    assert torch.allclose(M.selective_scan_fused(u, dt, A, B, C, D), M.selective_scan_chunked(u, dt, A, B, C, D, chunk=4), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("shape", [(1, 1, 5, 4), (3, 64, 16, 16), (2, 10, 33, 7), (1, 130, 17, 16)])
def test_forward_odd_shapes(shape):
    b, l, di, n = shape
    u, dt, A, B, C, D = make(b, l, di, n, grad=False)
    assert torch.allclose(M.selective_scan_fused(u, dt, A, B, C, D), M.selective_scan_reference(u, dt, A, B, C, D), rtol=1e-4, atol=1e-4)


def test_backward_matches_autograd_of_the_portable_scan():
    args_f = make(seed=1)
    args_c = [a.detach().clone().requires_grad_(True) for a in args_f]
    w = torch.randn(2, 37, 24)
    (M.selective_scan_fused(*args_f) * w).sum().backward()
    (M.selective_scan_chunked(*args_c, chunk=4) * w).sum().backward()
    for name, a, b in zip("u dt A B C D".split(), args_f, args_c):
        assert torch.allclose(a.grad, b.grad, rtol=2e-3, atol=2e-3), (name, (a.grad - b.grad).abs().max().item())


def test_backward_with_strongly_decaying_steps_hits_the_clamp_like_the_portable_scan():
    args_f = make(dt_scale=5.0, seed=2)          # dt*A far below -30 on many steps
    args_c = [a.detach().clone().requires_grad_(True) for a in args_f]
    w = torch.randn(2, 37, 24)
    yf = M.selective_scan_fused(*args_f)
    yc = M.selective_scan_chunked(*args_c, chunk=4)
    assert torch.allclose(yf, yc, rtol=1e-3, atol=1e-3)
    (yf * w).sum().backward()
    (yc * w).sum().backward()
    for name, a, b in zip("u dt A B C D".split(), args_f, args_c):
        assert torch.isfinite(a.grad).all(), name
        assert torch.allclose(a.grad, b.grad, rtol=5e-3, atol=5e-3), (name, (a.grad - b.grad).abs().max().item())


def test_state_hand_over_equals_one_long_scan():
    u, dt, A, B, C, D = make(l=40, grad=False)
    y_all, h_all = M.selective_scan_fused(u, dt, A, B, C, D, return_state=True)
    y1, h1 = M.selective_scan_fused(u[:, :17], dt[:, :17], A, B[:, :17], C[:, :17], D, return_state=True)
    y2, h2 = M.selective_scan_fused(u[:, 17:], dt[:, 17:], A, B[:, 17:], C[:, 17:], D, h0=h1, return_state=True)
    assert torch.allclose(torch.cat([y1, y2], 1), y_all, rtol=1e-4, atol=1e-4)
    assert torch.allclose(h2, h_all, rtol=1e-4, atol=1e-4)
    _, h_ref = M.selective_scan_chunked(u, dt, A, B, C, D, chunk=4, return_state=True)
    assert torch.allclose(h_all, h_ref, rtol=1e-4, atol=1e-4)


def test_start_state_with_gradients_is_refused_not_silently_wrong():
    u, dt, A, B, C, D = make()
    with pytest.raises(RuntimeError):
        M.selective_scan_fused(u, dt, A, B, C, D, h0=torch.zeros(2, 24, 12))


def test_half_precision_inputs_are_computed_in_fp32():
    u, dt, A, B, C, D = make(grad=False)
    y = M.selective_scan_fused(u.half(), dt.half(), A, B.half(), C.half(), D)
    assert y.dtype == torch.float16
    ref = M.selective_scan_reference(u.half().float(), dt.half().float(), A, B.half().float(), C.half().float(), D)
    assert torch.allclose(y.float(), ref, rtol=2e-3, atol=2e-3)


def test_no_state_tensor_is_stored_without_gradients():
    u, dt, A, B, C, D = make(grad=False)
    with torch.no_grad():
        y, h = M._FusedScan.apply(u, dt, A, B, C, D)
    assert h.shape == (2, 24, 12)


def block_pair(**kw):
    torch.manual_seed(0)
    a = M.MambaBlock(32, 8, 4, 1, backend="triton", **kw)
    b = M.MambaBlock(32, 8, 4, 1, backend="portable", chunk=4, **kw)
    b.load_state_dict(a.state_dict())
    return a, b


def test_mambablock_fused_equals_portable_forward_backward_and_decode():
    a, b = block_pair()
    x = torch.randn(2, 21, 32)
    xa, xb = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    ya, yb = a(xa), b(xb)
    assert M._FUSED_STATE.get("cpu") is True                      # verified on first use, then trusted
    assert torch.allclose(ya, yb, rtol=1e-3, atol=1e-3)
    ya.pow(2).sum().backward()
    yb.pow(2).sum().backward()
    assert torch.allclose(xa.grad, xb.grad, rtol=2e-3, atol=2e-3)
    for (n1, p1), (_, p2) in zip(a.named_parameters(), b.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, rtol=5e-3, atol=5e-3), n1
    # prefill with state, then decode one token == running the longer sequence
    with torch.no_grad():
        y_pre, st = a.forward_with_state(x[:, :20])
        y_step, _ = a.step(x[:, 20], st)
        assert torch.allclose(y_step, b(x)[:, 20], rtol=1e-3, atol=1e-3)


def test_broken_kernel_falls_back_with_a_warning(monkeypatch, caplog):
    M._FUSED_STATE.pop("cpu", None)
    monkeypatch.setattr(M, "selective_scan_fused", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    a, b = block_pair()
    x = torch.randn(1, 9, 32)
    with caplog.at_level("WARNING", logger="ldkit.scan"):
        y = a(x)
    assert torch.allclose(y, b(x), rtol=1e-4, atol=1e-4)
    assert any("unusable" in r.message for r in caplog.records)
    assert M._FUSED_STATE["cpu"] is False
    M._FUSED_STATE.pop("cpu", None)


@pytest.mark.parametrize("mode", ["inference_mode", "no_grad"])
def test_first_use_under_inference_mode_or_no_grad_still_verifies_and_uses_the_fused_scan(mode, monkeypatch):
    """Regression: 0.5.0 ran its one-time self-check under the caller's grad mode, so a model whose first forward was generate() or an
    inference_mode benchmark logged 'does not require grad' and silently fell back to the slow scan."""
    M._FUSED_STATE.pop("cpu", None)
    used = []
    orig = M.selective_scan_fused
    monkeypatch.setattr(M, "selective_scan_fused", lambda *a, **k: (used.append(1), orig(*a, **k))[1])
    a, _ = block_pair()
    ctx = torch.inference_mode() if mode == "inference_mode" else torch.no_grad()
    with ctx:
        a(torch.randn(1, 9, 32))
    assert M._FUSED_STATE.get("cpu") is True
    assert len(used) >= 2          # the self-check itself and the real forward
    M._FUSED_STATE.pop("cpu", None)


def test_fp16_autocast_training_step_fused_equals_portable():
    """The path used by fp16 training: the fused scan fed half-precision activations by autocast. Its gradients must equal those of the
    portable scan under the same autocast (the remaining difference to fp32 is plain fp16 rounding, not the kernel)."""
    def grads(backend, amp):
        torch.manual_seed(0)
        blk = M.MambaBlock(16, 4, 4, 1, checkpoint=False, backend=backend)
        x = torch.randn(2, 24, 16)
        if amp:
            with torch.autocast("cpu", dtype=torch.float16):
                y = blk(x)
        else:
            y = blk(x)
        y.float().pow(2).mean().backward()
        return {n: p.grad.clone() for n, p in blk.named_parameters()}
    f16, p16, f32 = grads("triton", True), grads("portable", True), grads("portable", False)
    for n in f32:
        assert torch.isfinite(f16[n]).all(), n
        assert (f16[n] - p16[n]).norm() <= 1e-3 * p16[n].norm() + 1e-9, n
        assert (f16[n] - f32[n]).norm() <= 0.3 * f32[n].norm() + 1e-9, n
