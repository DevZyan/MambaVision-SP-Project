"""Pure-PyTorch stand-in for mamba_ssm's CUDA selective scan.

MambaVision only needs `mamba_ssm.ops.selective_scan_interface.selective_scan_fn`.
The CUDA package is hard to install on Kaggle/Colab (no wheel for new Python/torch, long
compile), so `install()` registers a drop-in module backed by the reference recurrence

    h_t = exp(dt_t * A) * h_{t-1} + dt_t * B_t * u_t        y_t = C_t . h_t + D * u_t

If the real package is importable, `install()` leaves it alone. The sequences MambaVision
scans are short (196 tokens in stage 3, 49 in stage 4 at 224px), so a Python loop over
time is cheap. Math is done in fp32.
"""
import sys
import types

import torch
import torch.nn.functional as F


def selective_scan_ref(u, delta, A, B, C, D=None, z=None, delta_bias=None,
                       delta_softplus=False, return_last_state=False):
    """u, delta: (b, d, l); A: (d, n); B, C: (b, n, l) (input-dependent); D: (d,)."""
    dtype_in = u.dtype
    u, delta, A, B, C = u.float(), delta.float(), A.float(), B.float(), C.float()
    if delta_bias is not None:
        delta = delta + delta_bias.float()[None, :, None]
    if delta_softplus:
        delta = F.softplus(delta)
    b, d, l = u.shape
    deltaA = torch.exp(torch.einsum("bdl,dn->bdln", delta, A))
    deltaB_u = torch.einsum("bdl,bnl,bdl->bdln", delta, B, u)
    h = u.new_zeros(b, d, A.shape[1])
    ys = []
    for t in range(l):
        h = deltaA[:, :, t] * h + deltaB_u[:, :, t]
        ys.append(torch.einsum("bdn,bn->bd", h, C[:, :, t]))
    y = torch.stack(ys, dim=2)
    if D is not None:
        y = y + u * D.float()[None, :, None]
    if z is not None:
        y = y * F.silu(z.float())
    y = y.to(dtype_in)
    return (y, h) if return_last_state else y


def allow_checkpoint_globals():
    """MambaVision checkpoints contain an argparse.Namespace, which torch>=2.6 refuses to
    unpickle under weights_only=True. Allowlist just that class instead of turning the
    safety check off."""
    import argparse
    if hasattr(torch.serialization, "add_safe_globals"):
        torch.serialization.add_safe_globals([argparse.Namespace])


def install():
    """Make `from mamba_ssm.ops.selective_scan_interface import selective_scan_fn` work
    (and allow loading the released checkpoints, see allow_checkpoint_globals)."""
    allow_checkpoint_globals()
    try:
        import mamba_ssm.ops.selective_scan_interface  # noqa: F401
        return "mamba_ssm (CUDA)"
    except Exception:
        for k in [k for k in sys.modules if k == "mamba_ssm" or k.startswith("mamba_ssm.")]:
            del sys.modules[k]
    pkg = types.ModuleType("mamba_ssm")
    ops = types.ModuleType("mamba_ssm.ops")
    iface = types.ModuleType("mamba_ssm.ops.selective_scan_interface")
    iface.selective_scan_fn = selective_scan_ref
    iface.selective_scan_ref = selective_scan_ref
    pkg.ops, ops.selective_scan_interface = ops, iface
    pkg.__path__ = []
    ops.__path__ = []
    sys.modules.update({"mamba_ssm": pkg, "mamba_ssm.ops": ops,
                        "mamba_ssm.ops.selective_scan_interface": iface})
    return "pure-PyTorch reference scan"
