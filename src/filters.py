"""Frequency-domain input perturbations for robustness sweeps.

All functions take a float tensor (B, C, H, W) with values in [0, 1] (i.e. *before*
mean/std normalisation) and return a tensor of the same shape, clamped to [0, 1].

Cutoffs are expressed as a fraction of the Nyquist frequency: 0.0 = DC only,
1.0 = the edge of the spectrum along one axis (0.5 cycles/pixel). The radial
frequency of bin (fy, fx) is  r = sqrt(fy^2 + fx^2) / 0.5  (corners reach sqrt(2)).
"""
import torch


def radial_freq(h: int, w: int, device=None) -> torch.Tensor:
    """(H, W) map of radial frequency in units of Nyquist, matching torch.fft.fft2 layout."""
    fy = torch.fft.fftfreq(h, device=device).view(-1, 1)
    fx = torch.fft.fftfreq(w, device=device).view(1, -1)
    return torch.sqrt(fy ** 2 + fx ** 2) / 0.5


def _lowpass_mask(r: torch.Tensor, cutoff: float, kind: str) -> torch.Tensor:
    if kind == "ideal":
        return (r <= cutoff).to(r.dtype)
    if kind == "gaussian":
        # cutoff = standard deviation of the Gaussian transfer function (in Nyquist units)
        return torch.exp(-(r ** 2) / (2 * max(cutoff, 1e-6) ** 2))
    raise ValueError(f"unknown mask kind {kind!r}")


def _apply_mask(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    spec = torch.fft.fft2(x.float(), dim=(-2, -1))
    return torch.fft.ifft2(spec * mask, dim=(-2, -1)).real


def lowpass(x: torch.Tensor, cutoff: float, kind: str = "ideal") -> torch.Tensor:
    mask = _lowpass_mask(radial_freq(x.shape[-2], x.shape[-1], x.device), cutoff, kind)
    return _apply_mask(x, mask).clamp(0, 1)


def highpass(x: torch.Tensor, cutoff: float, kind: str = "ideal") -> torch.Tensor:
    """Keep frequencies above `cutoff`. The DC term is removed, so the output is
    re-centred on mid-gray (0.5) before clamping, as is usual in robustness studies."""
    mask = 1.0 - _lowpass_mask(radial_freq(x.shape[-2], x.shape[-1], x.device), cutoff, kind)
    return (_apply_mask(x, mask) + 0.5).clamp(0, 1)


def bandpass(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """Keep lo < r <= hi (ideal mask). DC removed, re-centred on 0.5."""
    r = radial_freq(x.shape[-2], x.shape[-1], x.device)
    mask = ((r > lo) & (r <= hi)).to(x.dtype)
    return (_apply_mask(x, mask) + 0.5).clamp(0, 1)


def band_noise(x: torch.Tensor, lo: float, hi: float, sigma: float, generator=None) -> torch.Tensor:
    """Add Gaussian noise restricted to the band lo < r <= hi.

    The noise is scaled so its per-pixel RMS equals `sigma` (in [0, 1] pixel units),
    so different bands are compared at equal energy.
    """
    b, c, h, w = x.shape
    white = torch.randn(b, c, h, w, device=x.device, generator=generator)
    r = radial_freq(h, w, x.device)
    mask = ((r > lo) & (r <= hi)).to(x.dtype)
    noise = _apply_mask(white, mask)
    rms = noise.pow(2).mean(dim=(-3, -2, -1), keepdim=True).sqrt().clamp_min(1e-12)
    return (x + noise / rms * sigma).clamp(0, 1)


def make_filter(name: str, **kw):
    """Return a callable (B,C,H,W)->(B,C,H,W) for a named perturbation, or None for 'none'."""
    if name == "none":
        return None
    if name == "lowpass":
        return lambda x: lowpass(x, kw["cutoff"], kw.get("kind", "ideal"))
    if name == "highpass":
        return lambda x: highpass(x, kw["cutoff"], kw.get("kind", "ideal"))
    if name == "bandpass":
        return lambda x: bandpass(x, kw["lo"], kw["hi"])
    if name == "band_noise":
        return lambda x: band_noise(x, kw["lo"], kw["hi"], kw["sigma"], kw.get("generator"))
    raise ValueError(f"unknown filter {name!r}")
