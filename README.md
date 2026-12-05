# MambaVision as a signal processing system

Course project in signal processing, built on [NVlabs/MambaVision](https://github.com/NVlabs/MambaVision) (CVPR 2025).
We reproduce the ImageNet-1K accuracy of MambaVision-T, compare its robustness to frequency-domain
perturbations with ConvNeXt-T, and analyse its SSM (Mamba) layers as linear filters.

Team: Aditya Arakharao (24AI10009), Aarjav Desai (24AI10022), Nayan Pal (24AI10039).

Slides: [`report/MambaVision_SP_presentation.pptx`](report/MambaVision_SP_presentation.pptx) (17 slides).

## Results

| Experiment | Result |
|---|---|
| Reproduction, full ImageNet-1K val (50,000 images) | MambaVision-T 82.24% top-1 / 96.15% top-5 (paper: 82.3 / 96.2). ConvNeXt-T 82.05 / 95.86 |
| Frequency sweeps, 10k-image subset (about ±0.8 points) | ConvNeXt-T is up to 7.2 points better at mid frequencies (high-pass 0.1: 54.9 vs 62.1); tied at the extremes |
| SSM filters (6 mixers), 250 images | Low-pass at rest (Nyquist/DC gain 0.20-0.46); stage-3 filters are flatter on real tokens (DC gain about 11-13 to 1.1-1.4); filter shape barely depends on the input spectrum |
| Zero-ablation of mixers, 5k images (about ±1.3) | One mixer at a time: small drops. All six: -3.1 clean, -13 to -19 on filtered inputs. No control ablation, so not proof that SSMs specifically cause the robustness gap |

![Top-1 under low-pass, high-pass and band-noise perturbations](figures/sweeps.png)

Raw numbers are in `results/`, figures in `figures/` (`figures/slides/` holds the slide-size versions), and the
lab notes with findings, bugs and caveats for each phase are in [`report/notes.md`](report/notes.md).

## Layout

```
MambaVision/            upstream clone (NVlabs/MambaVision, commit 7860a50), unmodified, not tracked here
src/
  data.py               ImageNet val loading, fixed-seed class-balanced subsets
  filters.py            FFT low-pass / high-pass / band-pass / band-noise perturbations
  eval.py               top-1/top-5 evaluation, optional perturbation sweeps
  ssm_ref.py            pure-PyTorch selective scan (drop-in for mamba_ssm) + checkpoint allowlist
  ssm_analysis.py       base and frozen (effective) transfer functions of the SSM mixers
  ssm_report.py         collect / save / tabulate / plot the SSM analysis
  ablate.py             zero-ablation of SSM mixers under perturbations
notebooks/              01_reproduce, 02_sweeps, 03_ssm_analysis, 04_ablation (Kaggle kernels + metadata)
scripts/
  sync_src.sh           upload src/ as a private Kaggle dataset
  make_slide_figures.py re-render the figures at slide size from results/
tests/                  pytest suite (CPU)
results/                CSVs, npz, Kaggle logs
figures/                plots
report/                 lab notes and the presentation
```

## Setup

```bash
git clone https://github.com/NVlabs/MambaVision.git
git -C MambaVision checkout 7860a50
pip install -r MambaVision/requirements.txt -r requirements.txt
```

`mamba-ssm` (the CUDA kernel package) is optional: when it is missing, `src/ssm_ref.py` installs a
pure-PyTorch selective scan in its place, so everything below also runs on CPU.

## Tests

```bash
pytest                       # everything, ~1 min on CPU
pytest -m "not checkpoint"   # skip the tests that download the MambaVision-T weights (~130 MB)
```

The weights go to the system temp directory, or to `$MAMBAVISION_CKPT` if set. The tests cover the filters,
the data loading and metric code, the selective scan against a scalar reference, the transfer-function formula
against a simulated scan, and the ablation and analysis hooks on the real model.

## Running the experiments

All model runs were done on Kaggle (T4 GPUs, internet on).

1. Install the Kaggle CLI (`pip install kaggle`), create an API token, copy `.env.example` to `.env` and fill it in.
2. `KAGGLE_USER=<you> scripts/sync_src.sh` creates or updates the private dataset `<you>/mambavision-sp-src` from `src/`.
3. Set `id` and `dataset_sources` in each `notebooks/*/kernel-metadata.json` to your username, then
   `kaggle kernels push -p notebooks/01_reproduce` (and 02, 03, 04). The validation images come from the
   community dataset `tusonggao/imagenet-validation-dataset` (class folders `n########/`).
4. `kaggle kernels output <you>/<kernel> -p <dir>` downloads the results.

To redraw the slide figures from the saved results: `python scripts/make_slide_figures.py`.

The scripts in `src/` also run on their own, for example:

```bash
python src/eval.py --model mamba_vision_T --data-root <val dir> --split full
python src/eval.py --model mamba_vision_T --data-root <val dir> --split sub10 --filter highpass --cutoffs 0.1 0.2
python src/ablate.py --data-root <val dir> --variants none S3.0 all --out results/ablation.csv
```

## Notes

- **No `mamba-ssm` CUDA package on Kaggle.** Kaggle runs Python 3.13, where `mamba-ssm==2.2.4` has no wheel.
  The PyTorch scan in `src/ssm_ref.py` matches a scalar reference to 1e-6 and reproduces the paper's accuracy.
- **Checkpoint loading** needs `argparse.Namespace` allowlisted for `torch>=2.6` (done in `ssm_ref.install()`).
- **The released code adds the `dt_proj` bias twice** (in the linear layer and again as `delta_bias`). The
  analysis follows the released code.
- Frequency in the SSM analysis is in cycles per token along the raster scan inside each window, not 2-D image frequency.
- Not done: fine-tuning, and the control ablation (zeroing an equal number of attention blocks).

## Acknowledgements

MambaVision code and checkpoints are by NVIDIA ([paper](https://arxiv.org/abs/2407.08083)) and are under the
NVIDIA Source Code License-NC; see `MambaVision/LICENSE`. ConvNeXt-T weights come from `timm`.
