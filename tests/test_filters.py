import torch

import filters as F


def _x(seed=0):
    return torch.rand(2, 3, 64, 64, generator=torch.Generator().manual_seed(seed))


def test_lowpass_above_corner_is_identity():
    x = _x()
    # radial frequency never exceeds sqrt(2) times Nyquist
    assert torch.allclose(F.lowpass(x, 1.5), x, atol=1e-5)


def test_highpass_of_lowpassed_image_vanishes():
    smooth = F.lowpass(_x(), 0.3)
    mask = 1 - F._lowpass_mask(F.radial_freq(64, 64), 0.3, "ideal")
    assert F._apply_mask(smooth, mask).abs().max() < 1e-4


def test_lowpass_plus_highpass_reconstructs():
    x = _x()
    m = F._lowpass_mask(F.radial_freq(64, 64), 0.4, "ideal")
    assert torch.allclose(F._apply_mask(x, m) + F._apply_mask(x, 1 - m), x, atol=1e-5)


def test_outputs_stay_in_unit_range():
    x = _x()
    for f in (F.make_filter("lowpass", cutoff=0.2), F.make_filter("highpass", cutoff=0.4),
              F.make_filter("bandpass", lo=0.1, hi=0.5),
              F.make_filter("band_noise", lo=0.25, hi=0.5, sigma=0.1)):
        y = f(x)
        assert y.shape == x.shape
        assert y.min() >= 0 and y.max() <= 1


def test_band_noise_has_requested_rms():
    g = torch.Generator().manual_seed(1)
    y = F.band_noise(torch.full((2, 3, 64, 64), 0.5), 0.5, 1.0, 0.05, g)
    rms = (y - 0.5).pow(2).mean().sqrt().item()
    assert abs(rms - 0.05) < 2e-3


def test_band_noise_is_band_limited():
    g = torch.Generator().manual_seed(2)
    y = F.band_noise(torch.full((1, 1, 64, 64), 0.5), 0.25, 0.5, 0.02, g) - 0.5
    r = F.radial_freq(64, 64)
    spec = torch.fft.fft2(y).abs()[0, 0]
    outside = spec[(r <= 0.25) | (r > 0.5)]
    assert outside.max() < 1e-3 * spec.max()


def test_none_filter():
    assert F.make_filter("none") is None
