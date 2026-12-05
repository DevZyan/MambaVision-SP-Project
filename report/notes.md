# Lab notes

Running notes kept during the project, in order. Numbers here are the ones in `results/`.

## Phase 0: reading the upstream repo

Repo: NVlabs/MambaVision @ 7860a50, cloned to `MambaVision/`.

### Reproduction
- Checkpoints are downloaded from Hugging Face by `create_model(name, pretrained=True, model_path=...)` in `mambavision/models/mamba_vision.py`.
- Paper numbers in README (ImageNet-1K top-1): T 82.3, T2 82.7, S 83.3, B 84.2, L 85.0, L2 85.3.
- Per-model eval preprocessing lives in `default_cfgs`: T uses crop_pct=1.0, T2 0.98, S 0.93, B/L/L2 1.0; bicubic, 224px, ImageNet mean/std.
- `mambavision/validate_pip_model.py` is the stock eval. Problems for our use:
  - `DATA_PATH` is hard-coded to `/home/ali/Desktop/...` (only a fallback; `--data-dir` overrides it).
  - checkpoint path is hard-coded to `/tmp/model.pth.tar`, so evaluating several models in one session reuses/overwrites the same file name. Our own eval script should pass a per-model `model_path`.
  - no hook for input transforms, so it cannot run the filtering sweeps. We write our own `src/eval.py` using the same model/preprocessing config.

### SSM analysis (plan for Phase 2)
- `MambaVisionMixer` is a *selective* SSM: `dt`, `B`, `C` are computed from the input (`x_proj`, `dt_proj`), so the layer is input-dependent, not LTI. A single fixed impulse response does not exist.
- Static parameters: `A_log` (shape d_inner/2 x d_state, d_state = 8), `D`, `dt_proj.bias`.
- Plan: report (a) the *base* filter, with A from `A_log`, dt = softplus(dt_proj.bias), B = C = 1, giving a per-channel discrete impulse response h[k] = C * Abar^k * Bbar; and (b) the *effective* filter at real inputs, hooking the actual dt, B, C on validation images and averaging the magnitude responses.
- Mixers only appear in stages 3 and 4 (first half of each stage's blocks; second half are attention). Stages 1-2 are conv blocks.
- The sequence the SSM scans is a raster-order flattening of each attention window (14x14 = 196 tokens in stage 3, 7x7 = 49 in stage 4 at 224px), so frequency here is along raster order within a window, not 2D frequency. Say this explicitly in the report.

### Environment
- `mamba_ssm` needs CUDA, so nothing model-related runs on this Mac (no NVIDIA GPU, Python 3.9 system). Real runs happen on Kaggle/Colab.
- Pins: torch>=2.6 (cu124), mamba-ssm==2.2.4, timm==1.0.15. Installing mamba-ssm on Kaggle may mean a long compile unless a matching wheel is found (it did; see Phase 1).

## Phase 1 result (Kaggle, 1x T4, fp32, pure-PyTorch selective scan)
MambaVision-T, full ImageNet-1K val (50,000 images): top-1 82.242, top-5 96.146.
Paper: 82.3 / 96.2. Difference -0.06 / -0.05 points. Runtime 856 s (14.3 min) for the 50k set.
Notebook: kaggle.com/code/desaiaarjav/mambavision-sp-01-reproduce (version 4). Raw CSV: results/reproduce_mamba_vision_T_full.csv.
Fixes needed on the way: no mamba-ssm wheel for Kaggle's Python 3.13 (use src/ssm_ref.py), torch>=2.6 weights_only needs argparse.Namespace allowlisted.

## Phase 2a result: frequency-filter sweeps (notebook 02, Kaggle 2xT4, 10k val subset, fp32)
36 min wall clock. Data: results/sweeps_all.csv; figure: figures/sweeps.png.
Clean accuracy on subset: MambaVision-T 82.46, ConvNeXt-T 82.18 (each +-0.75 at 95%).
ConvNeXt-T full val: 82.05 / 95.86 (timm lists ~82.1).
Ideal (brick-wall) masks were used, so Gibbs ringing contributes to the drops.

## Phase 2b result: SSM filter analysis (notebook 03, 250 val images, MambaVision-T)
Files: results/ssm_analysis.npz, results/ssm_summary.csv, figures/ssm_*.png (4 figures).
Bug found and fixed on the way: naive 1/(1 - exp(dt*A) e^{-jw}) gives 0/0 at w=0 when dt*A underflows in fp32
(S4.1 DC gain was NaN). Fixed with expm1 form + dt clamp 1e-20; checked vs float64 (rel err ~2e-7 for dt>=1e-9).
Findings (frequency in cycles/token along raster order; tokens are 16 px apart in stage 3, 32 px in stage 4):
- Base filters (B=C=1): all 6 mixers low-pass; nyquist/DC 0.20-0.46; 74-99.7% of channels low-pass.
  S3.0-S3.2 short memory (impulse response gone by ~10 tokens), S3.3/S4.0/S4.1 long memory (tails past 40 tokens).
- Effective (frozen) filters on real images differ strongly from base in stage 3: nyquist/DC 0.50-0.76,
  DC gain ~1.1-1.4 (base ~11-13), only 54-73% of channels low-pass. Stage 4 stays strongly low-pass (0.20-0.31, 97% channels).
- Across clean / low-pass 0.2 / high-pass 0.2 / band-noise 0.25-0.5 inputs: stage-4 responses are nearly identical;
  stage-3 responses keep their shape and shift up in gain. No sign that the filters adapt to input spectrum.
- No evidence here linking SSM filter shape to the mid-frequency robustness gap vs ConvNeXt-T (not tested causally).
Caveats: mean |H| over tokens/channels can be dominated by outliers; frozen-filter view is an approximation for a time-varying system; one seed.

Correction to the Phase 2b notes: under perturbed inputs the stage-3 average gain (mean |H| over frequency, vs clean)
rises by 3% to 37% depending on layer and perturbation (largest under band noise: S3.0 +37%, S3.1 +31%); stage 4
changes by 1% or less on average. An earlier summary said "roughly 10-25%"; the range above is the measured one.

## Phase 2c result: zero-ablation of SSM mixers (notebook 04, 5k val images, 2xT4, ~9 min)
Files: results/ablation_all.csv. Unablated top-1: clean 81.94, low-pass 0.2 43.22, high-pass 0.1 54.22, noise 0.25-0.5 62.34 (each +-1.3).
Single mixer ablated: drops of -0.1..-0.4 clean, -0.2..-1.5 low-pass, +0.1..-1.0 high-pass, +0.1..-1.8 noise: mostly inside the margin.
All six ablated: -3.14 clean, -13.26 low-pass, -13.96 high-pass, -18.88 noise.
Caveat: no control ablation of non-SSM layers; filtered inputs are low-margin so any large damage hurts them more.
Not run: ablating six attention blocks as a control.
