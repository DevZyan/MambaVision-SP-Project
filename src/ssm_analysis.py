"""Signal-processing view of MambaVision's SSM mixers.

Each MambaVisionMixer runs, per channel d and state n, the recurrence
    h_t = exp(dt_t A_dn) h_{t-1} + dt_t B_tn u_t ,     y_t = sum_n C_tn h_tn + D_d u_t.
If dt, B, C were constant this is an LTI system with transfer function
    H_d(w) = D_d + sum_n  dt * B_n * C_n / (1 - exp(dt A_dn) e^{-jw}).
Because dt, B, C depend on the input (selective SSM), the layer is not LTI. We therefore report
  * the BASE filter: dt from the static parameters, B = C = 1  (what the layer does "at rest"), and
  * the EFFECTIVE (frozen) filter: H evaluated with the dt, B, C actually produced at each token of
    real images, averaged over tokens, channels and images.
The frequency axis w in [0, pi] is in rad/token; we plot cycles/token = w / 2pi in [0, 0.5].
Tokens are scanned in raster order inside each attention window (14x14 in stage 3, 7x7 in stage 4),
so this is frequency along the raster scan, not 2-D image frequency.

Implementation note (matches the released code): `dt_proj` adds its bias in the Linear layer AND the
scan adds `delta_bias = dt_proj.bias` again before the softplus, so the bias enters twice.
"""
import math

import torch
import torch.nn.functional as F


def find_mixers(model):
    return [(n, m) for n, m in model.named_modules() if type(m).__name__ == "MambaVisionMixer"]


def freq_grid(W, device=None):
    return torch.linspace(0, math.pi, W, device=device)


def frozen_response(dt, A, bc, D, omega):
    """Transfer function of the frozen SSM.

    dt: (..., d) positive step sizes     A: (d, n) negative reals     bc: (..., n) = B*C
    D: (d,) skip gain                    omega: (W,) rad/token
    returns complex (..., d, W)
    """
    dt = dt.clamp_min(1e-20)                                     # true limit as dt->0 is finite (-BC/A)
    x = dt.unsqueeze(-1) * A                                     # (..., d, n), <= 0
    Abar = torch.exp(x)
    coef = dt.unsqueeze(-1) * bc.unsqueeze(-2)                   # (..., d, n)
    z = torch.exp(-1j * omega.to(torch.complex64))               # (W,)
    # 1 - Abar*z == (1 - Abar) + Abar*(1 - z); the first term via expm1 stays exact for tiny dt*A,
    # where exp(x) rounds to 1 in fp32 and the naive denominator hits 0 at w = 0.
    den = (-torch.expm1(x)).unsqueeze(-1).to(torch.complex64) + Abar.unsqueeze(-1).to(torch.complex64) * (1 - z)
    H = coef.unsqueeze(-1) / den                                 # (..., d, n, W)
    return H.sum(-2) + D.reshape(*([1] * (H.dim() - 3)), -1, 1)


def base_dt(mixer):
    """dt of the layer at rest (zero dt-projection input): softplus(bias + bias)."""
    return F.softplus(2 * mixer.dt_proj.bias.detach().float())


@torch.no_grad()
def base_response(mixer, W=128):
    A = -torch.exp(mixer.A_log.detach().float())
    dev = A.device
    bc = torch.ones(A.shape[1], device=dev)
    H = frozen_response(base_dt(mixer), A, bc, mixer.D.detach().float(), freq_grid(W, dev))
    return H.cpu()                                                       # (d, W)


@torch.no_grad()
def base_impulse(mixer, K=40):
    """Impulse response h[0..K-1] of the base filter per channel (D enters at k=0)."""
    A = -torch.exp(mixer.A_log.detach().float())
    dt = base_dt(mixer)
    Abar = torch.exp(dt[:, None] * A)                                    # (d, n)
    k = torch.arange(K, dtype=torch.float32, device=A.device)
    h = (dt[:, None, None] * Abar[:, :, None] ** k).sum(1)               # (d, K)
    h[:, 0] += mixer.D.detach().float()
    return h.cpu()


class EffectiveFilterRecorder:
    """Context manager: records the frozen frequency response at every token of every forward pass.

    Works by wrapping `selective_scan_fn` inside mambavision.models.mamba_vision (the real CUDA op or
    the reference one from ssm_ref), so the model output is unchanged.
    """

    def __init__(self, model, W=48, chunk=2):
        import mambavision.models.mamba_vision as mv
        self.mv, self.W, self.chunk = mv, W, chunk
        self.mixers = find_mixers(model)
        self.omega = freq_grid(W)
        self.cur = None
        self.reset()

    def reset(self):
        self.stats = {n: dict(sum_dw=None, sumsq=torch.zeros(self.W, dtype=torch.float64),
                              count=0, dt=[]) for n, _ in self.mixers}

    def __enter__(self):
        self.orig = self.mv.selective_scan_fn
        self.mv.selective_scan_fn = self._wrapped
        self.hooks = [m.register_forward_pre_hook(lambda mod, inp, n=n: setattr(self, "cur", (n, mod)))
                      for n, m in self.mixers]
        return self

    def __exit__(self, *exc):
        self.mv.selective_scan_fn = self.orig
        for h in self.hooks:
            h.remove()

    def _wrapped(self, u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False,
                 return_last_state=None):
        out = self.orig(u, delta, A, B, C, D, z=z, delta_bias=delta_bias,
                        delta_softplus=delta_softplus, return_last_state=return_last_state)
        self._record(delta, A, B, C, D, delta_bias)
        return out

    @torch.no_grad()
    def _record(self, delta, A, B, C, D, delta_bias):
        name, _ = self.cur
        st = self.stats[name]
        dev = delta.device
        omega = self.omega.to(dev)
        dt = F.softplus(delta.float() + delta_bias.float()[None, :, None])      # (b, d, l)
        bc = B.float() * C.float()                                              # (b, n, l)
        A, D = A.float(), D.float()
        d = dt.shape[1]
        if st["sum_dw"] is None:
            st["sum_dw"] = torch.zeros(d, self.W, dtype=torch.float64)
        for i in range(0, dt.shape[0], self.chunk):
            dtc = dt[i:i + self.chunk].permute(0, 2, 1)                         # (cb, l, d)
            bcc = bc[i:i + self.chunk].permute(0, 2, 1)                         # (cb, l, n)
            mag = frozen_response(dtc, A, bcc, D, omega).abs()                  # (cb, l, d, W)
            st["sum_dw"] += mag.sum((0, 1)).double().cpu()
            st["sumsq"] += (mag ** 2).sum((0, 1, 2)).double().cpu()
            st["count"] += mag.shape[0] * mag.shape[1]
        st["dt"].append(dt.flatten()[::97].cpu())                               # subsample for quantiles

    def results(self):
        out = {}
        for n, _ in self.mixers:
            st = self.stats[n]
            mean_dw = (st["sum_dw"] / st["count"]).float()                      # (d, W) mean |H| per channel
            dt = torch.cat(st["dt"])
            out[n] = dict(mean_dw=mean_dw, mean=mean_dw.mean(0), count=st["count"],
                          std=(st["sumsq"] / (st["count"] * mean_dw.shape[0]) - mean_dw.mean(0).double() ** 2)
                          .clamp_min(0).sqrt().float(),
                          dt_median=dt.median().item(), dt_q10=dt.quantile(.1).item(),
                          dt_q90=dt.quantile(.9).item())
        return out


def summarize(mag, omega_cycles):
    """Low-pass-ness of a magnitude response curve (W,) over omega in cycles/token."""
    dc, nyq = float(mag[0]), float(mag[-1])
    below = (mag < mag[0] / math.sqrt(2)).nonzero()
    f3 = float(omega_cycles[below[0]]) if len(below) else float("nan")
    return dict(dc=dc, nyquist=nyq, nyq_over_dc=nyq / dc if dc else float("nan"), f_3db=f3)
