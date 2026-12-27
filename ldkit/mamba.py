"""A pure-PyTorch Mamba (selective SSM) block: runs on CPU and any GPU, no custom CUDA build needed.

The scan is computed in chunks with a closed-form log-space cumulative solution of
    h_t = exp(dt_t * A) * h_{t-1} + dt_t * u_t * B_t ,   y_t = <h_t, C_t> + D * u_t
inside each chunk (pairwise decays, all exponents <= 0), and a short sequential carry between chunks. If `mamba_ssm` is installed and a GPU is used, the fused kernel is tried and checked once
against this implementation; any mismatch or error falls back to the portable path.
"""
import logging
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def selective_scan_reference(u, dt, A, B, C, D):
    """Slow, obviously-correct sequential scan (used by the tests). u,dt:(b,l,di) A:(di,n) B,C:(b,l,n) D:(di)."""
    b, l, di = u.shape
    n = A.shape[1]
    h = u.new_zeros(b, di, n)
    ys = []
    for t in range(l):
        dA = torch.exp(dt[:, t].unsqueeze(-1) * A)
        h = dA * h + (dt[:, t] * u[:, t]).unsqueeze(-1) * B[:, t].unsqueeze(1)
        ys.append((h * C[:, t].unsqueeze(1)).sum(-1))
    return torch.stack(ys, 1) + u * D


def selective_scan_chunked(u, dt, A, B, C, D, chunk=8, min_log_decay=-30.0, h0=None, return_state=False):
    with torch.autocast(u.device.type, enabled=False):          # the arithmetic is float32 on purpose, whatever the caller's autocast
        return _scan_chunked(u, dt, A, B, C, D, chunk, min_log_decay, h0, return_state)


def _scan_chunked(u, dt, A, B, C, D, chunk=8, min_log_decay=-30.0, h0=None, return_state=False):
    """Exact chunked scan, stable in forward AND backward.

    Inside a chunk the state is h_i = sum_{j<=i} exp(cs_i - cs_j) * bx_j with cs the running sum of dt*A. Every exponent is
    <= 0 (the j > i entries are masked BEFORE the exp), so nothing can overflow. (The earlier closed form
    exp(cs) * cumsum(bx / exp(cs)) is fine forward but its gradient contains exp(-2*cs): it overflowed to NaN once training
    pushed dt up.) Chunks are linked by a short sequential carry. Memory grows with `chunk`; use 4 on small GPUs.
    """
    b, l, di = u.shape
    n = A.shape[1]
    out_dtype = u.dtype                                          # half-precision inputs: do the arithmetic in float32
    u, dt, A, B, C, D = (x.float() for x in (u, dt, A, B, C, D))
    h0 = None if h0 is None else h0.float()
    pad = (-l) % chunk
    if pad:  # dt = 0 on padded steps -> decay 1, no input: the carried state is untouched
        u = F.pad(u, (0, 0, 0, pad))
        dt = F.pad(dt, (0, 0, 0, pad))
        B = F.pad(B, (0, 0, 0, pad))
        C = F.pad(C, (0, 0, 0, pad))
    L = l + pad
    nc = L // chunk
    dA = (dt.unsqueeze(-1) * A).clamp(min=min_log_decay).view(b, nc, chunk, di, n)  # -30: e^-30 ~ 1e-13 == "forgotten"
    bx = ((dt * u).unsqueeze(-1) * B.unsqueeze(2)).view(b, nc, chunk, di, n)
    cs = dA.cumsum(2)
    diff = cs.unsqueeze(3) - cs.unsqueeze(2)                       # [.., i, j, ..] = cs_i - cs_j
    keep = torch.ones(chunk, chunk, dtype=torch.bool, device=u.device).tril().view(1, 1, chunk, chunk, 1, 1)
    decay = diff.masked_fill(~keep, -1e4).exp()                    # exponent <= 0 wherever it is used
    h_local = torch.einsum("bcijdn,bcjdn->bcidn", decay, bx)
    P = cs.exp()                                                    # decay of the state carried in from the previous chunk
    h_prev = u.new_zeros(b, di, n) if h0 is None else h0
    outs = []
    for c in range(nc):
        hc = h_local[:, c] + P[:, c] * h_prev.unsqueeze(1)
        h_prev = hc[:, -1]
        outs.append(hc)
    h = torch.stack(outs, 1).view(b, L, di, n)
    y = (h * C.unsqueeze(2)).sum(-1) + u * D
    # padded steps have dt = 0 (decay 1, no input), so h_prev is the exact state after step l
    y = y[:, :l].to(out_dtype)
    return (y, h_prev) if return_state else y


# ------------------------------------------------------------------------------------------------ fused Triton scan
# The chunked scan above builds (batch, length, d_inner, d_state) fp32 tensors and runs a Python loop over length/chunk steps:
# on a T4 that was 2-8x slower than a whole Qwen3 layer and its memory grew by ~2 MiB per token. This kernel runs the
# recurrence INSIDE the GPU: one program per (batch, block of channels), the state lives in registers, nothing of size
# length x d_inner x d_state is written when no gradient is needed. It is verified once against the portable scan
# (forward and backward) on the device in use; any error or mismatch logs a warning and falls back to the portable scan.
_LOG = logging.getLogger("ldkit.scan")
_MIN_LOG = -30.0
try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:  # no triton: the portable scan is used
    HAS_TRITON = False

if HAS_TRITON:
    @triton.jit
    def _scan_fwd_kernel(u_ptr, dt_ptr, A_ptr, B_ptr, C_ptr, D_ptr, h0_ptr, y_ptr, hs_ptr, hl_ptr, L, DI, N,
                         BD: tl.constexpr, BN: tl.constexpr, HAS_H0: tl.constexpr, STORE_H: tl.constexpr, MIN_LOG: tl.constexpr):
        pb = tl.program_id(0).to(tl.int64)
        pd = tl.program_id(1)
        d = pd * BD + tl.arange(0, BD)
        n = tl.arange(0, BN)
        dm = d < DI
        nm = n < N
        m2 = dm[:, None] & nm[None, :]
        A = tl.load(A_ptr + d[:, None] * N + n[None, :], mask=m2, other=0.0).to(tl.float32)
        Dv = tl.load(D_ptr + d, mask=dm, other=0.0).to(tl.float32)
        if HAS_H0:
            h = tl.load(h0_ptr + pb * DI * N + d[:, None] * N + n[None, :], mask=m2, other=0.0).to(tl.float32)
        else:
            h = tl.zeros([BD, BN], dtype=tl.float32)
        if STORE_H:                       # row 0 of the (L+1)-row state buffer is the start state, row t+1 the state after step t
            tl.store(hs_ptr + (pb * (L + 1) * DI + d[:, None]) * N + n[None, :], h, mask=m2)
        for t in range(0, L):
            base = pb * L + t
            dtv = tl.load(dt_ptr + base * DI + d, mask=dm, other=0.0).to(tl.float32)
            uv = tl.load(u_ptr + base * DI + d, mask=dm, other=0.0).to(tl.float32)
            Bv = tl.load(B_ptr + base * N + n, mask=nm, other=0.0).to(tl.float32)
            Cv = tl.load(C_ptr + base * N + n, mask=nm, other=0.0).to(tl.float32)
            dA = tl.exp(tl.maximum(dtv[:, None] * A, MIN_LOG))
            h = dA * h + (dtv * uv)[:, None] * Bv[None, :]
            y = tl.sum(h * Cv[None, :], axis=1) + Dv * uv
            tl.store(y_ptr + base * DI + d, y.to(y_ptr.dtype.element_ty), mask=dm)
            if STORE_H:
                tl.store(hs_ptr + (((pb * (L + 1) + t + 1) * DI) + d[:, None]) * N + n[None, :], h, mask=m2)
        tl.store(hl_ptr + pb * DI * N + d[:, None] * N + n[None, :], h, mask=m2)

    @triton.jit
    def _scan_bwd_kernel(u_ptr, dt_ptr, A_ptr, B_ptr, C_ptr, D_ptr, hs_ptr, dy_ptr, du_ptr, ddt_ptr, dBp_ptr, dCp_ptr,
                         dAp_ptr, dDp_ptr, L, DI, N, NBLK,
                         BD: tl.constexpr, BN: tl.constexpr, MIN_LOG: tl.constexpr):
        pb = tl.program_id(0).to(tl.int64)
        pd = tl.program_id(1)
        d = pd * BD + tl.arange(0, BD)
        n = tl.arange(0, BN)
        dm = d < DI
        nm = n < N
        m2 = dm[:, None] & nm[None, :]
        A = tl.load(A_ptr + d[:, None] * N + n[None, :], mask=m2, other=0.0).to(tl.float32)
        Dv = tl.load(D_ptr + d, mask=dm, other=0.0).to(tl.float32)
        dh = tl.zeros([BD, BN], dtype=tl.float32)
        dA_acc = tl.zeros([BD, BN], dtype=tl.float32)
        dD_acc = tl.zeros([BD], dtype=tl.float32)
        for i in range(0, L):
            t = L - 1 - i
            base = pb * L + t
            dtv = tl.load(dt_ptr + base * DI + d, mask=dm, other=0.0).to(tl.float32)
            uv = tl.load(u_ptr + base * DI + d, mask=dm, other=0.0).to(tl.float32)
            dyv = tl.load(dy_ptr + base * DI + d, mask=dm, other=0.0).to(tl.float32)
            Bv = tl.load(B_ptr + base * N + n, mask=nm, other=0.0).to(tl.float32)
            Cv = tl.load(C_ptr + base * N + n, mask=nm, other=0.0).to(tl.float32)
            hrow = pb * (L + 1) + t
            h_t = tl.load(hs_ptr + ((hrow + 1) * DI + d[:, None]) * N + n[None, :], mask=m2, other=0.0)
            h_p = tl.load(hs_ptr + (hrow * DI + d[:, None]) * N + n[None, :], mask=m2, other=0.0)
            dh = dh + dyv[:, None] * Cv[None, :]
            dC = tl.sum(dyv[:, None] * h_t, axis=0)
            pre = dtv[:, None] * A
            dA = tl.exp(tl.maximum(pre, MIN_LOG))
            dtu = dtv * uv
            d_dtu = tl.sum(dh * Bv[None, :], axis=1)
            dB = tl.sum(dtu[:, None] * dh, axis=0)
            dpre = dh * h_p * dA * (pre >= MIN_LOG).to(tl.float32)
            ddt = d_dtu * uv + tl.sum(dpre * A, axis=1)
            du = d_dtu * dtv + dyv * Dv
            dA_acc += dpre * dtv[:, None]
            dD_acc += dyv * uv
            dh = dh * dA
            tl.store(du_ptr + base * DI + d, du, mask=dm)
            tl.store(ddt_ptr + base * DI + d, ddt, mask=dm)
            row = (pb * NBLK + pd) * L + t
            tl.store(dBp_ptr + row * N + n, dB, mask=nm)
            tl.store(dCp_ptr + row * N + n, dC, mask=nm)
        tl.store(dAp_ptr + pb * DI * N + d[:, None] * N + n[None, :], dA_acc, mask=m2)
        tl.store(dDp_ptr + pb * DI + d, dD_acc, mask=dm)


def _scan_launch_cfg(di, n):
    bd = int(os.environ.get("LDKIT_SCAN_BD", "16"))
    return bd, triton.next_power_of_2(max(int(n), 2)), int(os.environ.get("LDKIT_SCAN_WARPS", "2"))


def _scan_forward(u, dt, A, B, C, D, h0, store_h):
    b, l, di = u.shape
    n = A.shape[1]
    y = torch.empty_like(u)
    hl = torch.empty(b, di, n, device=u.device, dtype=torch.float32)
    hs = torch.empty(b, l + 1, di, n, device=u.device, dtype=torch.float32) if store_h else hl
    bd, bn, nw = _scan_launch_cfg(di, n)
    grid = (b, triton.cdiv(di, bd))
    _scan_fwd_kernel[grid](u, dt, A, B, C, D, h0 if h0 is not None else hl, y, hs, hl, l, di, n,
                           BD=bd, BN=bn, HAS_H0=h0 is not None, STORE_H=store_h, MIN_LOG=_MIN_LOG, num_warps=nw)
    return y, hl, (hs if store_h else None)


class _FusedScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, dt, A, B, C, D):
        u, dt, A, B, C, D = (x.contiguous() for x in (u, dt, A.float(), B, C, D.float()))
        need = any(ctx.needs_input_grad)
        y, hl, hs = _scan_forward(u, dt, A, B, C, D, None, need)
        if need:
            ctx.save_for_backward(u, dt, A, B, C, D, hs)
        ctx.mark_non_differentiable(hl)
        return y, hl

    @staticmethod
    def backward(ctx, dy, _dh_last):
        u, dt, A, B, C, D, hs = ctx.saved_tensors
        b, l, di = u.shape
        n = A.shape[1]
        dy = dy.contiguous()
        bd, bn, nw = _scan_launch_cfg(di, n)
        nblk = triton.cdiv(di, bd)
        dev = u.device
        du, ddt = torch.empty(b, l, di, device=dev, dtype=torch.float32), torch.empty(b, l, di, device=dev, dtype=torch.float32)
        dBp, dCp = (torch.empty(b, nblk, l, n, device=dev, dtype=torch.float32) for _ in range(2))
        dAp, dDp = torch.empty(b, di, n, device=dev, dtype=torch.float32), torch.empty(b, di, device=dev, dtype=torch.float32)
        _scan_bwd_kernel[(b, nblk)](u, dt, A, B, C, D, hs, dy, du, ddt, dBp, dCp, dAp, dDp, l, di, n, nblk,
                                    BD=bd, BN=bn, MIN_LOG=_MIN_LOG, num_warps=nw)
        return (du.to(u.dtype), ddt.to(dt.dtype), dAp.sum(0), dBp.sum(1).to(B.dtype), dCp.sum(1).to(C.dtype),
                dDp.sum(0))


def selective_scan_fused(u, dt, A, B, C, D, h0=None, return_state=False):
    """Fused (Triton) scan with the same signature and result as `selective_scan_chunked`; differentiable (h0 carries no gradient)."""
    if not HAS_TRITON:
        raise RuntimeError("triton is not installed")
    if h0 is None:
        y, h = _FusedScan.apply(u, dt, A, B, C, D)
    else:
        if torch.is_grad_enabled() and any(x.requires_grad for x in (u, dt, A, B, C, D)):
            raise RuntimeError("the fused scan does not support a start state together with gradients")
        u, dt, A, B, C, D = (x.contiguous() for x in (u, dt, A.float(), B, C, D.float()))
        y, h, _ = _scan_forward(u, dt, A, B, C, D, h0.float().contiguous(), False)
    return (y, h) if return_state else y


_FUSED_STATE = {}   # device -> True (verified) / False (unusable)


def _fused_usable(x, backend):
    """True if the fused scan may be used for tensor x. Checked once per device: forward AND backward against the portable scan."""
    if backend in ("portable", "mamba_ssm") or not HAS_TRITON:
        return False
    interp = os.environ.get("TRITON_INTERPRET") == "1"
    if not (x.is_cuda or (interp and backend == "triton")):
        return False
    key = str(x.device)
    if key in _FUSED_STATE:
        return _FUSED_STATE[key]
    ok = False
    try:
        # the check runs lazily on the first forward, which is often under no_grad / inference_mode (generate, serving):
        # it needs gradients itself, so it must not inherit the caller's grad mode
        # autocast is switched off too: under fp16 training the first call arrives inside autocast, which would turn the portable
        # reference's einsum into fp16 and make a correct kernel look wrong
        with torch.inference_mode(False), torch.enable_grad(), torch.autocast(x.device.type, enabled=False):
            g = torch.Generator(device="cpu").manual_seed(0)
            dev, di, n, l = x.device, 24, 12, 37                    # di not a multiple of the block, n not a power of two, odd length
            mk = lambda *s: torch.randn(*s, generator=g).to(dev).requires_grad_(True)
            u, B, C = mk(2, l, di), mk(2, l, n), mk(2, l, n)
            dt = (torch.rand(2, l, di, generator=g) * 0.2 + 0.001).to(dev).requires_grad_(True)
            A = (-torch.rand(di, n, generator=g) * 4 - 0.1).to(dev).requires_grad_(True)
            D = mk(di)
            w = torch.randn(2, l, di, generator=g).to(dev)
            outs = []
            for fn in (lambda *a: selective_scan_chunked(*a, chunk=4), selective_scan_fused):
                for p in (u, dt, A, B, C, D):
                    p.grad = None
                (fn(u, dt, A, B, C, D) * w).sum().backward()
                outs.append([p.grad.clone() for p in (u, dt, A, B, C, D)] + [fn(u, dt, A, B, C, D).detach()])
            ok = all(torch.allclose(a, b, rtol=2e-3, atol=2e-3) for a, b in zip(*outs))
            if not ok:
                _LOG.warning("fused scan disagrees with the portable scan on %s; using the portable scan", key)
    except Exception as e:
        _LOG.warning("fused scan unusable on %s (%s: %s); using the portable scan", key, type(e).__name__, e)
    _FUSED_STATE[key] = ok
    if ok:
        _LOG.info("fused scan verified on %s", key)
    return ok


_FAST_STATE = {"checked": False, "ok": False}


def _try_fast_scan(u, dt, A, B, C, D):
    """mamba_ssm fused kernel, verified once against the portable scan. Returns None if unusable."""
    if not u.is_cuda:
        return None
    if _FAST_STATE["checked"] and not _FAST_STATE["ok"]:
        return None
    try:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    except Exception:
        _FAST_STATE.update(checked=True, ok=False)
        return None

    def fast(u_, dt_, A_, B_, C_, D_):
        y = selective_scan_fn(u_.transpose(1, 2).contiguous(), dt_.transpose(1, 2).contiguous(), A_,
                              B_.transpose(1, 2).contiguous(), C_.transpose(1, 2).contiguous(), D_.float(),
                              z=None, delta_bias=None, delta_softplus=False)
        return y.transpose(1, 2)

    try:
        if not _FAST_STATE["checked"]:
            g = torch.Generator(device="cpu").manual_seed(0)
            di, n = A.shape
            tu = torch.randn(1, 64, di, generator=g).to(u.device)
            tdt = (torch.rand(1, 64, di, generator=g) * 0.05 + 0.001).to(u.device)
            tB, tC = (torch.randn(1, 64, n, generator=g).to(u.device) for _ in range(2))
            ref = selective_scan_chunked(tu, tdt, A, tB, tC, D)
            got = fast(tu, tdt, A, tB, tC, D)
            _FAST_STATE.update(checked=True, ok=bool(torch.allclose(ref, got, rtol=2e-3, atol=2e-3)))
            if not _FAST_STATE["ok"]:
                return None
        return fast(u, dt, A, B, C, D)
    except Exception:
        _FAST_STATE.update(checked=True, ok=False)
        return None


class MambaBlock(nn.Module):
    """Drop-in sequence mixer: (batch, length, d_model) -> (batch, length, d_model), causal."""

    def __init__(self, d_model, d_state=16, d_conv=4, expand=1, dt_rank=None, chunk=8, checkpoint=False,
                 backend="auto", dt_min=1e-3, dt_max=1e-1):
        super().__init__()
        self.d_model, self.d_state, self.d_conv, self.expand = d_model, d_state, d_conv, expand
        self.d_inner = int(expand * d_model)
        self.dt_rank = dt_rank or max(1, math.ceil(d_model / 16))
        self.chunk, self.use_checkpoint, self.backend = chunk, checkpoint, backend
        di, n = self.d_inner, d_state
        self.in_proj = nn.Linear(d_model, 2 * di, bias=False)
        self.conv1d = nn.Conv1d(di, di, d_conv, groups=di, padding=d_conv - 1, bias=True)
        self.x_proj = nn.Linear(di, self.dt_rank + 2 * n, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, di, bias=True)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, n + 1, dtype=torch.float32)).repeat(di, 1))
        self.D = nn.Parameter(torch.ones(di))
        self.out_proj = nn.Linear(di, d_model, bias=False)
        nn.init.uniform_(self.dt_proj.weight, -self.dt_rank ** -0.5, self.dt_rank ** -0.5)
        dt = torch.exp(torch.rand(di) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)).clamp(min=1e-4)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))  # inverse softplus

    def state_bytes(self):
        """Recurrent state (fp32) a decoder would keep per sequence, independent of context length."""
        return 4 * (self.d_inner * self.d_state + self.d_inner * (self.d_conv - 1))

    def _forward(self, x, want_state=False):
        b, l, _ = x.shape
        xi, z = self.in_proj(x).chunk(2, dim=-1)
        xt = xi.transpose(1, 2)
        xi = F.silu(self.conv1d(xt)[..., :l]).transpose(1, 2)
        dt, Bm, Cm = torch.split(self.x_proj(xi), [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))
        A = -torch.exp(self.A_log.float())
        fused = _fused_usable(xi, self.backend)
        if want_state:  # the fused scan or the portable one: both hand back the exact final state
            if fused:
                y, h = selective_scan_fused(xi, dt, A, Bm, Cm, self.D, return_state=True)
            else:
                y, h = selective_scan_chunked(xi, dt, A, Bm, Cm, self.D, chunk=self.chunk, return_state=True)
            k = self.d_conv - 1
            conv = F.pad(xt, (k, 0))[..., -k:] if k > 0 else xt[..., :0]
            return self.out_proj(y * F.silu(z)), {"conv": conv.contiguous(), "ssm": h}
        y = selective_scan_fused(xi, dt, A, Bm, Cm, self.D) if fused else None
        if y is None and self.backend in ("auto", "mamba_ssm"):
            y = _try_fast_scan(xi, dt, A, Bm, Cm, self.D)
        if y is None:
            y = selective_scan_chunked(xi, dt, A, Bm, Cm, self.D, chunk=self.chunk)
        return self.out_proj(y * F.silu(z))

    def forward_with_state(self, x):
        """Prefill: the same output as forward(), plus the recurrent state (conv tail + SSM state) for decoding."""
        return self._forward(x.to(self.in_proj.weight.dtype), want_state=True)

    @torch.no_grad()
    def step(self, x, state):
        """Decode ONE token: x (batch, d_model) -> (y (batch, d_model), new state). Matches forward() on the whole sequence;
        cost and memory do not grow with the context length (that is the point of the conversion)."""
        x = x.to(self.in_proj.weight.dtype)
        xi, z = self.in_proj(x).chunk(2, dim=-1)
        win = torch.cat([state["conv"].to(xi.dtype), xi.unsqueeze(-1)], -1)          # (b, d_inner, d_conv)
        xc = F.silu((win * self.conv1d.weight[:, 0, :]).sum(-1) + self.conv1d.bias)
        dt, Bm, Cm = torch.split(self.x_proj(xc), [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))
        A = -torch.exp(self.A_log.float())
        dA = (dt.unsqueeze(-1) * A).clamp(min=-30.0).exp()
        h = dA * state["ssm"] + (dt * xc).unsqueeze(-1) * Bm.unsqueeze(1)
        y = ((h * Cm.unsqueeze(1)).sum(-1) + xc * self.D).to(z.dtype)
        return self.out_proj(y * F.silu(z)), {"conv": win[..., 1:], "ssm": h}

    def forward(self, x):
        x = x.to(self.in_proj.weight.dtype)
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(self._forward, x, use_reentrant=False)
        return self._forward(x)
