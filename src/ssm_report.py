"""Collect, tabulate and plot the SSM filter analysis (see ssm_analysis.py for the definitions)."""
import json
import math

import numpy as np
import torch

import ssm_analysis as SA


def layer_label(name):
    # levels.2.blocks.1.mixer -> S3.1 (stage 3, block 1);  levels.3... -> S4.*
    p = name.split(".")
    return f"S{int(p[1]) + 1}.{p[3]}"


@torch.no_grad()
def collect_base(model, W=128, K=40):
    out = {}
    for name, m in SA.find_mixers(model):
        H = SA.base_response(m, W)
        out[name] = dict(mag=H.abs().numpy(), imp=SA.base_impulse(m, K).numpy(),
                         dt=SA.base_dt(m).cpu().numpy(), D=m.D.detach().float().cpu().numpy())
    return out


@torch.no_grad()
def collect_effective(model, X, conditions, mean, std, device, W=48, bs=16, chunk=2):
    """X: (N,3,H,W) float in [0,1] (CPU). conditions: {name: perturb_fn or None}."""
    model.to(device).eval()
    mean, std = mean.to(device), std.to(device)
    out = {}
    for cname, perturb in conditions.items():
        with SA.EffectiveFilterRecorder(model, W, chunk) as rec:
            for i in range(0, len(X), bs):
                x = X[i:i + bs].to(device)
                if perturb is not None:
                    x = perturb(x)
                model((x - mean) / std)
        out[cname] = {n: {k: (v.numpy() if torch.is_tensor(v) else v) for k, v in r.items()}
                      for n, r in rec.results().items()}
    return out


def save(path, base, eff):
    arrs, meta = {}, {"layers": list(base), "conditions": list(eff), "eff_scalars": {}}
    for n, b in base.items():
        for k, v in b.items():
            arrs[f"base__{n}__{k}"] = v
    for c, layers in eff.items():
        for n, r in layers.items():
            for k, v in r.items():
                if isinstance(v, np.ndarray):
                    arrs[f"eff__{c}__{n}__{k}"] = v
                else:
                    meta["eff_scalars"][f"{c}__{n}__{k}"] = v
    arrs["meta_json"] = np.array(json.dumps(meta))
    np.savez_compressed(path, **arrs)


def load(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta_json"]))
    base = {n: {k: z[f"base__{n}__{k}"] for k in ("mag", "imp", "dt", "D")} for n in meta["layers"]}
    eff = {}
    for c in meta["conditions"]:
        eff[c] = {}
        for n in meta["layers"]:
            r = {k: z[f"eff__{c}__{n}__{k}"] for k in ("mean_dw", "mean", "std")}
            for k in ("count", "dt_median", "dt_q10", "dt_q90"):
                r[k] = meta["eff_scalars"][f"{c}__{n}__{k}"]
            eff[c][n] = r
    return base, eff


def tables(base, eff):
    import pandas as pd
    rows = []
    for n, b in base.items():
        w = np.linspace(0, 0.5, b["mag"].shape[1])
        s = SA.summarize(torch.tensor(b["mag"].mean(0)), torch.tensor(w))
        ch = b["mag"][:, -1] / b["mag"][:, 0]
        rows.append(dict(layer=layer_label(n), source="base", channels=b["mag"].shape[0], dt_median=float(np.median(b["dt"])),
                         frac_channels_lowpass=float((ch < 1 / math.sqrt(2)).mean()), **s))
    for c, layers in eff.items():
        for n, r in layers.items():
            w = np.linspace(0, 0.5, r["mean"].shape[0])
            s = SA.summarize(torch.tensor(r["mean"]), torch.tensor(w))
            ch = r["mean_dw"][:, -1] / r["mean_dw"][:, 0]
            rows.append(dict(layer=layer_label(n), source=f"eff:{c}", channels=r["mean_dw"].shape[0], dt_median=r["dt_median"],
                             frac_channels_lowpass=float((ch < 1 / math.sqrt(2)).mean()), **s))
    return pd.DataFrame(rows)


def make_figures(base, eff, out_dir, sizes=None, dpi=150):
    """sizes: optional {'base_vs_effective','by_condition','impulse','lowpass'} -> (w, h) in inches."""
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    layers = list(base)
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(layers)))
    conds = list(eff)
    sz = dict(base_vs_effective=(12, 4.2), by_condition=(14, 7), impulse=(6.5, 4.2), lowpass=(9, 4.2))
    sz.update(sizes or {})

    # 1) base vs effective (clean)
    fig, ax = plt.subplots(1, 2, figsize=sz['base_vs_effective'], sharey=True)
    for c, n in zip(cols, layers):
        m = base[n]["mag"]; w = np.linspace(0, 0.5, m.shape[1])
        ax[0].plot(w, m.mean(0), color=c, label=layer_label(n))
        ax[0].fill_between(w, np.percentile(m, 10, 0), np.percentile(m, 90, 0), color=c, alpha=.12)
        r = eff[conds[0]][n]; w2 = np.linspace(0, 0.5, r["mean"].shape[0])
        ax[1].plot(w2, r["mean"], color=c, label=layer_label(n))
    ax[0].set_title("Base filter |H| (channel mean, 10-90% band)")
    ax[1].set_title(f"Effective (frozen) filter |H|, mean over tokens, '{conds[0]}' images")
    for a in ax:
        a.set_yscale("log"); a.set_xlabel("frequency (cycles / token, raster order)"); a.grid(alpha=.3)
    ax[0].set_ylabel("|H|"); ax[0].legend(title="layer (stage.block)", ncol=2)
    plt.tight_layout(); plt.savefig(f"{out_dir}/ssm_base_vs_effective.png", dpi=dpi); plt.close()

    # 2) effective response per layer across input conditions
    fig, axs = plt.subplots(2, 3, figsize=sz['by_condition'], sharex=True)
    for a, n in zip(axs.ravel(), layers):
        for c in conds:
            r = eff[c][n]; a.plot(np.linspace(0, 0.5, r["mean"].shape[0]), r["mean"], label=c)
        a.set_title(layer_label(n)); a.set_yscale("log"); a.grid(alpha=.3)
    for a in axs[-1]:
        a.set_xlabel("cycles / token")
    axs[0, 0].legend(); axs[0, 0].set_ylabel("mean |H|"); axs[1, 0].set_ylabel("mean |H|")
    plt.tight_layout(); plt.savefig(f"{out_dir}/ssm_effective_by_condition.png", dpi=dpi); plt.close()

    # 3) base impulse responses
    fig, a = plt.subplots(figsize=sz['impulse'])
    for c, n in zip(cols, layers):
        h = base[n]["imp"]; k = np.arange(h.shape[1])
        a.plot(k, np.median(h, 0), color=c, label=layer_label(n))
        a.fill_between(k, np.percentile(h, 10, 0), np.percentile(h, 90, 0), color=c, alpha=.12)
    a.set_yscale("symlog", linthresh=1e-2); a.set_xlabel("lag (tokens)"); a.set_ylabel("h[k]")
    a.set_title("Base impulse response (median over channels, 10-90% band)"); a.grid(alpha=.3); a.legend(ncol=2)
    plt.tight_layout(); plt.savefig(f"{out_dir}/ssm_base_impulse.png", dpi=dpi); plt.close()

    # 4) per-channel low-pass-ness: |H(Nyquist)| / |H(0)| (below 0.71 => low-pass-like)
    fig, a = plt.subplots(figsize=sz['lowpass'])
    data, labels, pos = [], [], []
    for i, n in enumerate(layers):
        data.append(base[n]["mag"][:, -1] / base[n]["mag"][:, 0]); pos.append(3 * i)
        data.append(eff[conds[0]][n]["mean_dw"][:, -1] / eff[conds[0]][n]["mean_dw"][:, 0]); pos.append(3 * i + 1)
    bp = a.boxplot(data, positions=pos, widths=.8, showfliers=False, patch_artist=True)
    for j, patch in enumerate(bp["boxes"]):
        patch.set_facecolor("tab:blue" if j % 2 == 0 else "tab:orange")
    a.axhline(1 / math.sqrt(2), color="k", ls="--", lw=.8); a.axhline(1, color="gray", ls=":", lw=.8)
    a.set_xticks([3 * i + .5 for i in range(len(layers))]); a.set_xticklabels([layer_label(n) for n in layers])
    a.set_ylabel("|H(Nyquist)| / |H(0)|"); a.set_title("Per-channel low-pass-ness (blue: base, orange: effective)")
    a.grid(alpha=.3, axis="y"); plt.tight_layout(); plt.savefig(f"{out_dir}/ssm_channel_lowpassness.png", dpi=dpi); plt.close()
