"""Tests that need the released MambaVision-T weights (downloaded on first run, CPU only).

Skip them with:  pytest -m "not checkpoint"
"""
import numpy as np
import pytest
import torch

import ablate as A
import filters as F
import ssm_analysis as SA
import ssm_report as R

pytestmark = pytest.mark.checkpoint


@pytest.fixture(scope="module")
def x():
    return torch.rand(2, 3, 224, 224, generator=torch.Generator().manual_seed(0))


def test_layer_labels(mamba_t):
    labels = [R.layer_label(n) for n, _ in SA.find_mixers(mamba_t)]
    assert labels == ["S3.0", "S3.1", "S3.2", "S3.3", "S4.0", "S4.1"]


def test_zero_ablation_hooks(mamba_t, x):
    with torch.no_grad():
        base = mamba_t(x)
        outs = {}
        for v in ["none", "S3.0", "S4.1", "all"]:
            hs = A.zero_hooks(mamba_t, v)
            outs[v] = mamba_t(x)
            for h in hs:
                h.remove()
        again = mamba_t(x)
    assert torch.allclose(outs["none"], base)
    for v in ["S3.0", "S4.1", "all"]:
        assert (outs[v] - base).abs().max() > 1e-4
    assert torch.allclose(again, base), "hooks were not removed cleanly"

    with pytest.raises(ValueError):
        A.zero_hooks(mamba_t, "S9.9")


def test_ablated_mixer_output_is_zero(mamba_t, x):
    mixer = dict((R.layer_label(n), m) for n, m in SA.find_mixers(mamba_t))["S3.2"]
    seen = {}
    hs = A.zero_hooks(mamba_t, "S3.2")
    # registered after the ablation hook, so it sees the replaced output
    hs.append(mixer.register_forward_hook(lambda m, i, o: seen.setdefault("max", o.abs().max().item()) and None))
    with torch.no_grad():
        mamba_t(x)
    for h in hs:
        h.remove()
    assert seen["max"] == 0.0


def test_base_filters_are_lowpass(mamba_t):
    for _, m in SA.find_mixers(mamba_t):
        H = SA.base_response(m)
        s = SA.summarize(H.abs().mean(0), torch.linspace(0, 0.5, H.shape[1]))
        assert s["nyq_over_dc"] < 1


def test_recorder_leaves_output_unchanged(mamba_t, x):
    with torch.no_grad():
        ref = mamba_t(x)
        with SA.EffectiveFilterRecorder(mamba_t, W=16, chunk=2) as rec:
            out = mamba_t(x)
    assert torch.allclose(ref, out, atol=1e-5)
    res = rec.results()
    assert len(res) == 6
    # 2 images x 196 tokens in stage 3, 2 x 49 in stage 4
    counts = sorted({r["count"] for r in res.values()})
    assert counts == [2 * 49, 2 * 196]


def test_report_roundtrip_and_figures(mamba_t, tmp_path):
    X = torch.rand(2, 3, 224, 224, generator=torch.Generator().manual_seed(1))
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    conds = {"clean": None, "lowpass0.2": F.make_filter("lowpass", cutoff=0.2)}
    base = R.collect_base(mamba_t)
    eff = R.collect_effective(mamba_t, X, conds, mean, std, torch.device("cpu"), W=16, bs=2)

    R.save(tmp_path / "t.npz", base, eff)
    b2, e2 = R.load(tmp_path / "t.npz")
    assert all(np.allclose(base[n]["mag"], b2[n]["mag"]) for n in base)
    assert all(np.allclose(eff[c][n]["mean"], e2[c][n]["mean"]) for c in eff for n in base)

    table = R.tables(b2, e2)
    assert len(table) == 6 * (1 + len(conds))

    R.make_figures(b2, e2, str(tmp_path / "figs"))
    assert sorted(p.name for p in (tmp_path / "figs").iterdir()) == [
        "ssm_base_impulse.png", "ssm_base_vs_effective.png", "ssm_channel_lowpassness.png",
        "ssm_effective_by_condition.png"]
