"""Selective scan and SSM transfer function, checked against independent references (CPU, no checkpoint)."""
import math

import pytest
import torch

import ssm_analysis as SA
import ssm_ref


def test_scan_matches_scalar_reference():
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    torch.manual_seed(0)
    b, d, n, l = 2, 3, 4, 7
    u, dl = torch.randn(b, d, l), torch.randn(b, d, l)
    A = -torch.rand(d, n) - 0.5
    B, C = torch.randn(b, n, l), torch.randn(b, n, l)
    D, db = torch.randn(d), torch.randn(d)
    y = selective_scan_fn(u, dl, A, B, C, D, None, db, True, None)

    ref = torch.zeros(b, d, l, dtype=torch.float64)
    for bi in range(b):
        for di in range(d):
            h = [0.0] * n
            for t in range(l):
                dt = math.log1p(math.exp(float(dl[bi, di, t] + db[di])))
                for k in range(n):
                    h[k] = math.exp(dt * float(A[di, k])) * h[k] + dt * float(B[bi, k, t]) * float(u[bi, di, t])
                ref[bi, di, t] = sum(h[k] * float(C[bi, k, t]) for k in range(n)) + float(D[di]) * float(u[bi, di, t])
    assert (y.double() - ref).abs().max() < 1e-5


@pytest.mark.parametrize("w0", [0.0, 0.4, 1.3, 2.9])
def test_transfer_function_matches_simulation(w0):
    """Drive the scan with a cosine and compare the steady-state amplitude with |H(w0)|."""
    torch.manual_seed(0)
    d, n, L = 3, 8, 6000
    A = -torch.rand(d, n) * 4 - 0.2
    D = torch.randn(d)
    dt = torch.rand(d) * 0.3 + 0.02
    t = torch.arange(L).float()
    u = torch.cos(w0 * t)[None, None, :].repeat(1, d, 1)
    ones = torch.ones(1, n, L)
    y = ssm_ref.selective_scan_ref(u, dt[None, :, None].repeat(1, 1, L), A, ones, ones, D)[0]
    s = slice(L // 2, L)
    if w0 > 0:
        amp = ((y[:, s] * torch.exp(-1j * w0 * t[s]).to(torch.complex64)).mean(-1) * 2).abs()
    else:
        amp = y[:, s].mean(-1).abs()
    H = SA.frozen_response(dt, A, torch.ones(n), D, torch.tensor([w0]))[:, 0]
    assert (amp - H.abs()).abs().max() < 2e-3


@pytest.mark.parametrize("dtv", [1e-30, 1e-20, 1e-12, 1e-9, 1e-7, 1e-5, 1e-3, 0.05, 1.0, 5.0])
def test_transfer_function_stable_for_tiny_dt(dtv):
    """The expm1 form must stay finite where exp(dt*A) rounds to 1 in fp32 (the naive form gives 0/0 at w=0)."""
    torch.manual_seed(0)
    d, n, W = 6, 8, 24
    A = -(torch.rand(d, n) * 7 + 1)
    bc, D = torch.randn(n), torch.randn(d)
    om = torch.linspace(0, math.pi, W)
    dt = torch.full((d,), dtv)
    H = SA.frozen_response(dt, A, bc, D, om)
    assert torch.isfinite(H).all()

    if dtv >= 1e-9:  # plain formula in float64 is accurate here
        dt64 = dt.double()
        z = torch.exp(-1j * om.double())
        ref = (dt64[:, None, None] * bc.double()[None, :, None]
               / (1 - torch.exp(dt64[:, None] * A.double())[:, :, None] * z)).sum(1) + D.double()[:, None]
        rel = ((H.to(torch.complex128) - ref).abs() / (ref.abs() + 1e-9)).max().item()
        assert rel < 1e-5


def test_base_impulse_matches_base_response():
    """The DTFT of the (long) base impulse response equals the base transfer function."""
    torch.manual_seed(0)

    class Mixer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.A_log = torch.nn.Parameter(torch.rand(4, 8))
            self.D = torch.nn.Parameter(torch.randn(4))
            self.dt_proj = torch.nn.Linear(2, 4)

    m = Mixer()
    W, K = 16, 4000
    h = SA.base_impulse(m, K).double()
    w = torch.linspace(0, math.pi, W, dtype=torch.float64)
    dtft = (h[:, :, None] * torch.exp(-1j * w[None, None, :] * torch.arange(K)[None, :, None])).sum(1)
    H = SA.base_response(m, W).to(torch.complex128)
    assert ((dtft - H).abs() / H.abs()).max() < 1e-3


def test_mambavision_forward_uses_reference_scan():
    from mambavision.models.mamba_vision import mamba_vision_T
    m = mamba_vision_T(pretrained=False).eval()
    with torch.no_grad():
        out = m(torch.rand(2, 3, 224, 224))
    assert out.shape == (2, 1000)
    assert len(SA.find_mixers(m)) == 6
    assert 31 < sum(p.numel() for p in m.parameters()) / 1e6 < 33  # paper: 31.8M
