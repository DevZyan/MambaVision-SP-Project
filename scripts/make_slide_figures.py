"""Re-render the report figures at slide size (1 px = 1 canvas px on a 1920x1080 slide), larger fonts.

Inputs: results/sweeps_all.csv, results/ssm_analysis.npz.  Output: figures/slides/*.png
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import ssm_report as R  # noqa: E402

OUT = ROOT / "figures" / "slides"
OUT.mkdir(parents=True, exist_ok=True)
DPI = 100
BLUE, ORANGE = "#1F77B4", "#E8710A"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#566277", "axes.titleweight": "bold"})


def px(w, h):
    return (w / DPI, h / DPI)


def sweeps():
    df = pd.read_csv(ROOT / "results" / "sweeps_all.csv")
    names = {"mamba_vision_T": ("MambaVision-T", BLUE), "convnext_tiny.fb_in1k": ("ConvNeXt-T", ORANGE)}
    with plt.rc_context({"font.size": 15, "axes.titlesize": 19, "axes.labelsize": 16, "legend.fontsize": 15}):
        fig, ax = plt.subplots(1, 3, figsize=px(1664, 444))
        for k, (flt, title, xl) in enumerate([("lowpass", "Low-pass", "cutoff (× Nyquist)"),
                                              ("highpass", "High-pass", "cutoff (× Nyquist)"),
                                              ("band_noise", "Band noise, RMS 0.1", "band (× Nyquist)")]):
            for m, (lab, col) in names.items():
                d = df[(df["model"] == m) & (df["filter"] == flt)]
                ax[k].errorbar(range(len(d)), d["top1"], yerr=d["ci95"], marker="o", ms=6, lw=2.5, capsize=3, color=col, label=lab)
            ax[k].set_xticks(range(len(d)))
            ax[k].set_xticklabels([s.split("=")[1].replace("0.", ".") for s in d["setting"]], rotation=35, ha="right")
            ax[k].set_title(title); ax[k].set_xlabel(xl); ax[k].grid(alpha=.3)
            if k == 0:
                ax[k].set_ylabel("top-1 (%)")
        ax[0].legend(loc="upper left")
        plt.tight_layout(); plt.savefig(OUT / "sweeps.png", dpi=DPI); plt.close()


def ssm():
    base, eff = R.load(str(ROOT / "results" / "ssm_analysis.npz"))
    sizes = dict(base_vs_effective=px(1500, 525), by_condition=px(1180, 590), impulse=px(900, 580), lowpass=px(1100, 500))
    with plt.rc_context({"font.size": 14, "axes.titlesize": 16, "axes.labelsize": 15, "legend.fontsize": 13}):
        R.make_figures(base, eff, str(OUT), sizes=sizes, dpi=DPI)


if __name__ == "__main__":
    sweeps(); ssm()
    for f in sorted(os.listdir(OUT)):
        print(f)
