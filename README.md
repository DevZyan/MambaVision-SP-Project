<div align="center">

# MambaVision as a Signal Processing System

**What does a hybrid Mamba-Transformer do to the frequency content of an image?**<br>
We reproduce MambaVision-T on ImageNet-1K, test its robustness to low-pass, high-pass and band-limited noise against
ConvNeXt-T, and open up its six state-space layers to measure them as filters.

<img src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white" alt="Python 3.13">
<img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
<img src="https://img.shields.io/badge/timm-1.0.15-0081A5" alt="timm 1.0.15">
<img src="https://img.shields.io/badge/model-MambaVision--T-6E40C9" alt="MambaVision-T">
<img src="https://img.shields.io/badge/data-ImageNet--1K%20val-1F6FEB" alt="ImageNet-1K val">
<img src="https://img.shields.io/badge/tests-36%20passing-2EA043" alt="36 tests passing">
<img src="https://img.shields.io/badge/license-MIT-yellow" alt="MIT license">

<br><br>

<img src="figures/slides/sweeps.png" width="900" alt="Top-1 accuracy of MambaVision-T and ConvNeXt-T under low-pass, high-pass and band-noise perturbations">

<sub>Same 10,000 images, same masks, same noise seed. Blue: MambaVision-T · orange: ConvNeXt-T · error bars: 95% CI.</sub>

<br><br>

<sub>Signal processing course project (2026), IIT Kharagpur</sub><br>
<a href="report/MambaVision_SP_presentation.pptx"><b>📊 Slides (PowerPoint)</b></a> ·
<a href="report/notes.md"><b>📝 Lab notes</b></a>

</div>

---

## The project in one paragraph

A vision backbone is a cascade of filters. A convolution is an FIR filter, a state-space (Mamba) layer is an IIR
filter along the token sequence, and attention has no fixed frequency response at all.
[MambaVision](https://github.com/NVlabs/MambaVision) (CVPR 2025) stacks all three, which makes it a good test bed
for classical frequency analysis. We ask three questions:

1. **Does it reproduce?** The released checkpoint, run through our own evaluation code and our own selective scan,
   on the full 50,000-image validation set.
2. **Which frequencies does it rely on?** Accuracy under ideal FFT low-pass, high-pass and band-limited noise,
   compared with ConvNeXt-T, a CNN of the same size and accuracy.
3. **What do its SSM layers actually do?** Each of the six mixers treated as a filter: its *base* response from the
   static weights, and its *effective* response with the Δ, B and C it really produces on real images.

---

## What we found

Every number below comes from a file in [`results/`](results).

1. **The paper's accuracy reproduces.** 82.24% top-1 / 96.15% top-5 on all 50,000 images, against the paper's
   82.3 / 96.2 (−0.06 points, CI ±0.34). The CUDA scan kernel was replaced by a pure-PyTorch one.
2. **ConvNeXt-T is more robust at mid frequencies.** The two are tied on clean images (82.5 vs 82.2 on the subset)
   and at the extremes of every sweep. In the middle MambaVision-T falls behind, by up to **7.2 points** at
   high-pass 0.1 (54.9 vs 62.1).
3. **At rest, every SSM layer is a low-pass filter.** Gain at Nyquist is 0.20–0.46 of the gain at DC in all six
   mixers, and 74–99.7% of channels are low-pass. S3.0–S3.2 forget within 9–13 tokens; S3.3, S4.0 and S4.1
   still have a tail at 40.
4. **Real tokens flatten stage 3.** With the Δ, B, C produced by real images, stage-3 DC gain falls from about
   11–13 to 1.1–1.4 and only 54–73% of channels stay low-pass. Stage 4 keeps its shape (Nyquist/DC 0.19–0.31).
5. **The filters do not re-tune to the input.** Under low-pass, high-pass and band-noise inputs, stage-4 responses
   are unchanged (≤1%), stage-3 responses keep their shape and shift up in gain by 3–37%.
6. **No single mixer matters; all six together do.** Zeroing one mixer costs at most 1.8 points. Zeroing all six
   costs 3.1 on clean images and 13–19 on filtered ones. Without a control ablation of other layers, this does
   **not** show the SSMs cause the robustness gap.

<img src="figures/ssm_base_vs_effective.png" alt="Base filter magnitude response vs effective filter response on real images, for the six SSM mixers">

<img src="figures/ssm_effective_by_condition.png" alt="Effective filter of each SSM mixer under clean, low-pass, high-pass and band-noise inputs">

---

## Results

### Reproduction (full ImageNet-1K val, 50,000 images, fp32, one T4)

| Model | Top-1 (%) | Top-5 (%) | 95% CI | Time |
| :--- | ---: | ---: | :--- | ---: |
| MambaVision-T (ours) | **82.24** | **96.15** | ±0.34 | 14.3 min |
| MambaVision-T (paper) | 82.3 | 96.2 | — | — |
| ConvNeXt-T (ours, `convnext_tiny.fb_in1k`) | 82.05 | 95.86 | ±0.34 | 8.1 min |

### Frequency sweeps (10,000 images, 10 per class, fixed seed)

Cutoffs are fractions of Nyquist; ideal masks on the raw 224 × 224 pixels, before normalisation. Band noise has RMS
0.1 in [0, 1] pixel units. Each number is about ±0.8 at 95%.

| Input | MambaVision-T | ConvNeXt-T | Gap |
| :--- | ---: | ---: | ---: |
| Clean | 82.46 | 82.18 | +0.3 |
| Low-pass 0.1 | 14.59 | 17.58 | −3.0 |
| Low-pass 0.2 | 42.76 | 47.52 | −4.8 |
| Low-pass 0.3 | 56.93 | 60.47 | −3.5 |
| Low-pass 0.5 | 71.79 | 71.92 | −0.1 |
| High-pass 0.05 | 75.16 | 76.73 | −1.6 |
| High-pass 0.1 | 54.91 | 62.06 | **−7.2** |
| High-pass 0.2 | 15.60 | 16.61 | −1.0 |
| Noise 0–0.25 | 64.83 | 64.86 | 0.0 |
| Noise 0.25–0.5 | 62.75 | 67.10 | −4.3 |
| Noise 0.5–0.75 | 69.86 | 72.59 | −2.7 |
| Noise 1.0–1.42 | 74.40 | 74.38 | 0.0 |

<sub>Full sweep, including top-5: <code>results/sweeps_all.csv</code>.</sub>

### SSM mixers as filters (250 images)

Frequency is in cycles per token along the raster scan inside each window (14 × 14 tokens in stage 3, 7 × 7 in
stage 4), not 2-D image frequency. "Low-pass channels" = |H(Nyquist)| / |H(0)| below 1/√2.

| Mixer | Base DC gain | Base Nyquist/DC | Base low-pass channels | Effective DC gain | Effective Nyquist/DC | Effective low-pass channels |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| S3.0 | 11.35 | 0.39 | 97.5% | 1.16 | 0.76 | 54.4% |
| S3.1 | 11.69 | 0.42 | 84.4% | 1.13 | 0.50 | 72.5% |
| S3.2 | 12.89 | 0.46 | 92.5% | 1.27 | 0.54 | 55.6% |
| S3.3 | 11.13 | 0.34 | 93.1% | 1.44 | 0.54 | 61.3% |
| S4.0 | 10.01 | 0.20 | 99.7% | 5.83 | 0.20 | 97.2% |
| S4.1 | 7.02 | 0.35 | 74.4% | 8.26 | 0.31 | 97.5% |

<sub>Effective = clean images. All four input conditions: <code>results/ssm_summary.csv</code>; raw responses:
<code>results/ssm_analysis.npz</code>.</sub>

### Zero-ablation of the SSM mixers (5,000 images)

A mixer's output is replaced by zeros; its residual connection stays. Rows below the first are changes in points.
Each number is about ±1.3 at 95%.

| Mixer zeroed | Clean | Low-pass 0.2 | High-pass 0.1 | Noise 0.25–0.5 |
| :--- | ---: | ---: | ---: | ---: |
| None (top-1 %) | 81.94 | 43.22 | 54.22 | 62.34 |
| S3.0 | −0.1 | −1.5 | −1.0 | −1.5 |
| S3.1 | −0.2 | −0.7 | +0.1 | −1.8 |
| S3.2 | −0.1 | −1.0 | −0.6 | −0.6 |
| S3.3 | −0.4 | −0.4 | −0.3 | −1.3 |
| S4.0 | −0.4 | −0.3 | −0.9 | +0.1 |
| S4.1 | −0.3 | −0.2 | −0.3 | 0.0 |
| **All six** | **−3.1** | **−13.3** | **−14.0** | **−18.9** |

### What this does not show

- **Sample sizes.** Sweeps on 10,000 images, ablation on 5,000, filter analysis on 250. One noise seed.
- **Ideal masks.** Brick-wall masks cause ringing, which adds to the accuracy drop for both models.
- **Re-implemented scan.** Pure-PyTorch, not the CUDA kernel. It does reproduce the paper's accuracy.
- **Frozen-filter view.** Approximates a time-varying system; averaging |H| can hide outlier tokens.
- **No causal control.** No ablation of an equal number of attention blocks, and no fine-tuning, because of the
  compute budget.

---

## How it fits together

| Step | Code | Notebook | Output |
| :--- | :--- | :--- | :--- |
| Selective scan without CUDA | `src/ssm_ref.py` | all | drop-in `mamba_ssm` module |
| Load ImageNet val, fixed subsets | `src/data.py` | all | `results/val_subset_sub10_seed0.json` |
| FFT perturbations | `src/filters.py` | 02, 03, 04 | low-pass, high-pass, band-pass, band noise |
| Top-1 / top-5 evaluation | `src/eval.py` | 01, 02 | `results/reproduce_*.csv`, `results/sweeps_all.csv` |
| Base and effective transfer functions | `src/ssm_analysis.py`, `src/ssm_report.py` | 03 | `results/ssm_*`, `figures/ssm_*.png` |
| Zero-ablation | `src/ablate.py` | 04 | `results/ablation_all.csv` |

The SSM recurrence, per channel d and state n:

```
h_t = exp(Δ_t A_dn) h_{t-1} + Δ_t B_tn u_t        y_t = Σ_n C_tn h_tn + D_d u_t
```

With Δ, B, C held fixed this is LTI, with transfer function

```
H_d(ω) = D_d + Σ_n Δ B_n C_n / (1 − exp(Δ A_dn) e^{−jω})
```

The **base** filter uses the static weights (B = C = 1, Δ from the trained bias). The **effective** filter evaluates
H at every token with the Δ, B, C the layer actually computed, then averages |H| over tokens, channels and images.
The recorder wraps the scan function, so the model output is unchanged (checked by a test).

---

## Quickstart

Python 3.10 or newer (developed on 3.13). Everything runs on the CPU; a GPU only makes it faster.

```bash
git clone https://github.com/DevZyan/MambaVision-SP-Project.git
cd MambaVision-SP-Project
git clone https://github.com/NVlabs/MambaVision.git
git -C MambaVision checkout 7860a50
python -m venv venv
venv\Scripts\activate                       # Linux/macOS: source venv/bin/activate
pip install -r MambaVision/requirements.txt -r requirements.txt
python -m pytest                            # 36 tests, about 1 minute
python -m pytest -m "not checkpoint"        # skip the ones that download MambaVision-T (~130 MB)

# Reproduce the headline number (needs the ImageNet val set in class folders)
python src/eval.py --model mamba_vision_T --data-root <val dir> --split full

# One sweep on the 10k subset
python src/eval.py --model mamba_vision_T --data-root <val dir> --split sub10 --filter highpass --cutoffs 0.05 0.1 0.2

# Ablation
python src/ablate.py --data-root <val dir> --variants none S3.0 all --out results/ablation.csv

# Redraw the slide-size figures from results/
python scripts/make_slide_figures.py
```

`mamba-ssm` is optional: when it is missing, `src/ssm_ref.py` registers a PyTorch selective scan in its place.

### Running on Kaggle

All four experiments ran as Kaggle notebooks (T4 GPUs, internet on).

1. `pip install kaggle`, create an API token, copy `.env.example` to `.env` and fill it in.
2. `KAGGLE_USER=<you> scripts/sync_src.sh` uploads `src/` as the private dataset `<you>/mambavision-sp-src`.
3. Set `id` and `dataset_sources` in `notebooks/*/kernel-metadata.json` to your username, then
   `kaggle kernels push -p notebooks/01_reproduce` (and 02, 03, 04). Validation images: the community dataset
   `tusonggao/imagenet-validation-dataset`.
4. `kaggle kernels output <you>/<kernel> -p <dir>` downloads the results.

| Notebook | Hardware | Images | Time |
| :--- | :--- | ---: | ---: |
| `01_reproduce` | 1 × T4 | 50,000 | 14.3 min |
| `02_sweeps` | 2 × T4 | 10,000 | 36 min |
| `03_ssm_analysis` | 1 × T4 | 250 | — |
| `04_ablation` | 2 × T4 | 5,000 | about 9 min |

### Repository layout

| Path | Content |
| :--- | :--- |
| `src/` | data loading, FFT filters, evaluation, PyTorch selective scan, SSM analysis, ablation |
| `notebooks/` | the four Kaggle notebooks with their `kernel-metadata.json` |
| `scripts/` | `sync_src.sh` (Kaggle upload), `make_slide_figures.py` |
| `tests/` | pytest suite: filters, data and metrics, scan vs scalar reference, transfer function vs simulation, hooks on the real model |
| `results/` | every CSV, the SSM `.npz`, and the Kaggle run logs |
| `figures/` | plots; `figures/slides/` holds the slide-size versions |
| `report/` | the presentation and the lab notes |
| `MambaVision/` | upstream clone at `7860a50` (not tracked, see Quickstart) |

---

## Team

| Full Name | Roll Number | GitHub |
| :--- | :--- | :--- |
| Nayan Pal | 24AI10039 | [@DevZyan](https://github.com/DevZyan) |
| Aditya Shashikant Arakharao | 24AI10009 | [@CodexQuasar](https://github.com/CodexQuasar) |
| Aarjav Desai | 24AI10022 | [@aarjavasmi](https://github.com/aarjavasmi) |

- **Slides:** [`report/MambaVision_SP_presentation.pptx`](report/MambaVision_SP_presentation.pptx) (17 slides)
- **Lab notes:** [`report/notes.md`](report/notes.md): findings, bugs and caveats, phase by phase

### Bugs worth remembering

- **No `mamba-ssm` wheel on Kaggle.** Python 3.13 has no build of `mamba-ssm==2.2.4`, and compiling takes too long.
  Replaced by a PyTorch scan, checked against a scalar float64 reference to 1e-6.
- **Checkpoints would not load.** `torch>=2.6` loads with `weights_only=True` and the MambaVision checkpoints contain
  an `argparse.Namespace`. Allowlisted that one class instead of turning the check off.
- **NaN DC gain in S4.1.** The naive `1 / (1 − exp(ΔA) e^{−jω})` is 0/0 at ω = 0 when ΔA underflows in fp32.
  Rewritten with `expm1`, checked against float64 (relative error about 2e-7). Regression test in `tests/test_ssm.py`.
- **The `dt_proj` bias is added twice** in the released code (inside the linear layer and again as `delta_bias`).
  Not a bug we fixed: the analysis follows the released code so it describes the model as it runs.

---

## References

1. A. Hatamizadeh, J. Kautz, "MambaVision: A Hybrid Mamba-Transformer Vision Backbone," CVPR, 2025. [arXiv:2407.08083](https://arxiv.org/abs/2407.08083)
2. A. Gu, T. Dao, "Mamba: Linear-Time Sequence Modeling with Selective State Spaces," 2023. [arXiv:2312.00752](https://arxiv.org/abs/2312.00752)
3. Z. Liu et al., "A ConvNet for the 2020s," CVPR, 2022. [arXiv:2201.03545](https://arxiv.org/abs/2201.03545) — the ConvNeXt-T baseline.

Our code is under the [MIT License](LICENSE). MambaVision code and checkpoints are by NVIDIA, under the NVIDIA Source Code License-NC (see
[NVlabs/MambaVision](https://github.com/NVlabs/MambaVision)); this repo does not include them. ConvNeXt-T weights
come from [timm](https://github.com/huggingface/pytorch-image-models). Experiments ran on
[Kaggle Notebooks](https://www.kaggle.com/docs/notebooks).

<sub>Signal processing course project (2026), IIT Kharagpur.</sub>
