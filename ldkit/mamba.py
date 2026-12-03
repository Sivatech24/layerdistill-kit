"""A pure-PyTorch Mamba (selective SSM) block: runs on CPU and any GPU, no custom CUDA build needed.

The scan is computed in chunks with a closed-form log-space cumulative solution of
    h_t = exp(dt_t * A) * h_{t-1} + dt_t * u_t * B_t ,   y_t = <h_t, C_t> + D * u_t
inside each chunk (pairwise decays, all exponents <= 0), and a short sequential carry between chunks. If `mamba_ssm` is installed and a GPU is used, the fused kernel is tried and checked once
against this implementation; any mismatch or error falls back to the portable path.
"""
import math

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
    """Exact chunked scan, stable in forward AND backward.

    Inside a chunk the state is h_i = sum_{j<=i} exp(cs_i - cs_j) * bx_j with cs the running sum of dt*A. Every exponent is
    <= 0 (the j > i entries are masked BEFORE the exp), so nothing can overflow. (The earlier closed form
    exp(cs) * cumsum(bx / exp(cs)) is fine forward but its gradient contains exp(-2*cs): it overflowed to NaN once training
    pushed dt up.) Chunks are linked by a short sequential carry. Memory grows with `chunk`; use 4 on small GPUs.
    """
    b, l, di = u.shape
    n = A.shape[1]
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
    return (y[:, :l], h_prev) if return_state else y[:, :l]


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
        if want_state:  # always the portable scan: it hands back the exact final state
            y, h = selective_scan_chunked(xi, dt, A, Bm, Cm, self.D, chunk=self.chunk, return_state=True)
            k = self.d_conv - 1
            conv = F.pad(xt, (k, 0))[..., -k:] if k > 0 else xt[..., :0]
            return self.out_proj(y * F.silu(z)), {"conv": conv.contiguous(), "ssm": h}
        y = None
        if self.backend in ("auto", "mamba_ssm"):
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
        y = (h * Cm.unsqueeze(1)).sum(-1) + xc * self.D
        return self.out_proj(y * F.silu(z)), {"conv": win[..., 1:], "ssm": h}

    def forward(self, x):
        x = x.to(self.in_proj.weight.dtype)
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(self._forward, x, use_reentrant=False)
        return self._forward(x)
