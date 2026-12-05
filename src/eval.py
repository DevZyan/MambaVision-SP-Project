"""Evaluate a pretrained classifier on ImageNet-1K val, optionally under a frequency perturbation.

Examples (on Kaggle, from the repo root):
  # headline reproduction on the full 50k val set
  python src/eval.py --model mamba_vision_T --data-root /kaggle/input/<val> --split full

  # low-pass sweep on the 10-per-class (10k) subset
  python src/eval.py --model mamba_vision_T --data-root /kaggle/input/<val> --split sub10 \
      --filter lowpass --cutoffs 0.1 0.2 0.3 0.5 0.7 1.0

Results are appended to a CSV (one row per model x split x filter x setting).
"""
import argparse
import csv
import math
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from data import (ListDataset, build_transform, discover_val, load_subset, make_subset,  # noqa: E402
                  save_subset)
from filters import make_filter  # noqa: E402

FIELDS = ["model", "split", "filter", "setting", "n", "top1", "top5", "ci95", "amp", "seconds"]


def load_model(name, cache_dir):
    """MambaVision via the repo's registry (pip package `mambavision`), else timm for baselines."""
    import ssm_ref
    print("selective scan backend:", ssm_ref.install())
    try:
        from mambavision import create_model
        if name.startswith("mamba_vision"):
            path = Path(cache_dir) / f"{name}.pth.tar"
            return create_model(name, pretrained=True, model_path=str(path))
    except ImportError:
        if name.startswith("mamba_vision"):
            raise
    import timm
    return timm.create_model(name, pretrained=True)


def get_cfg(model):
    cfg = getattr(model, "pretrained_cfg", None) or getattr(model, "default_cfg", None)
    if cfg is None:
        raise RuntimeError("model has no pretrained_cfg")
    return dict(cfg)


class CachedLoader:
    """Holds the preprocessed subset in RAM as uint8 (lossless: images are 8-bit after
    resize/crop) so each sweep setting skips JPEG decoding."""

    def __init__(self, X, Y, bs):
        self.X, self.Y, self.bs = X, Y, bs

    def __len__(self):
        return math.ceil(len(self.Y) / self.bs)

    def __iter__(self):
        for i in range(0, len(self.Y), self.bs):
            yield self.X[i:i + self.bs], self.Y[i:i + self.bs]


def cache_loader(loader, bs):
    xs, ys = [], []
    for x, y in tqdm(loader, desc="caching", leave=False):
        xs.append((x * 255).round().to(torch.uint8))
        ys.append(y)
    return CachedLoader(torch.cat(xs), torch.cat(ys), bs)


@torch.no_grad()
def run(model, loader, cfg, device, perturb, amp):
    mean = torch.tensor(cfg["mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device=device).view(1, 3, 1, 1)
    c1 = c5 = n = 0
    for x, y in tqdm(loader, leave=False):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if x.dtype == torch.uint8:
            x = x.float() / 255
        if perturb is not None:
            x = perturb(x)
        x = (x - mean) / std
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model(x)
        top5 = logits.float().topk(5, dim=1).indices
        hit = top5 == y.unsqueeze(1)
        c1 += hit[:, 0].sum().item()
        c5 += hit.any(1).sum().item()
        n += y.numel()
    p = c1 / n
    ci = 1.96 * math.sqrt(p * (1 - p) / n) * 100
    return 100 * c1 / n, 100 * c5 / n, n, ci


def settings(args):
    """Yield (label, kwargs) for each point of the sweep."""
    if args.filter == "none":
        yield "none", {}
    elif args.filter in ("lowpass", "highpass"):
        for c in args.cutoffs:
            yield f"cutoff={c}", {"cutoff": c}
    elif args.filter in ("bandpass", "band_noise"):
        edges = args.cutoffs  # consecutive edges define bands: [e0,e1], [e1,e2], ...
        for lo, hi in zip(edges[:-1], edges[1:]):
            kw = {"lo": lo, "hi": hi}
            if args.filter == "band_noise":
                kw["sigma"] = args.sigma
            yield f"band={lo}-{hi}", kw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--labels-csv", default=None)
    ap.add_argument("--split", choices=["full", "sub10", "sub5"], default="sub10")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--subset-file", default="results/val_subset_{split}_seed{seed}.json")
    ap.add_argument("--filter", default="none",
                    choices=["none", "lowpass", "highpass", "bandpass", "band_noise"])
    ap.add_argument("--cutoffs", type=float, nargs="*", default=[0.1, 0.2, 0.3, 0.5, 0.7, 1.0])
    ap.add_argument("--sigma", type=float, default=0.1, help="band_noise RMS in [0,1] pixel units")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--amp", action="store_true", help="fp16 autocast (default off: fp32, for fidelity)")
    ap.add_argument("--no-cache", action="store_true", help="re-decode images for every setting")
    ap.add_argument("--limit", type=int, default=0, help="debug: use only the first N samples")
    ap.add_argument("--cache-dir", default="/tmp")
    ap.add_argument("--out", default="results/eval_results.csv")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.model, args.cache_dir).to(device).eval()
    cfg = get_cfg(model)
    print(f"{args.model}: {sum(p.numel() for p in model.parameters())/1e6:.1f}M params, cfg={cfg}")

    samples, _ = discover_val(args.data_root, args.labels_csv)
    if args.split != "full":
        per = 10 if args.split == "sub10" else 5
        sf = Path(args.subset_file.format(split=args.split, seed=args.seed))
        if sf.exists():
            samples = load_subset(args.data_root, sf)
        else:
            samples = make_subset(samples, per, args.seed)
            sf.parent.mkdir(parents=True, exist_ok=True)
            save_subset(samples, args.data_root, sf)
    if args.limit:
        samples = samples[:args.limit]
    print(f"{args.split}: {len(samples)} images")

    loader = DataLoader(ListDataset(samples, build_transform(cfg)), batch_size=args.batch_size,
                        num_workers=args.workers, pin_memory=device.type == "cuda")

    if args.split != "full" and not args.no_cache:
        loader = cache_loader(loader, args.batch_size)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for label, kw in settings(args):
            if args.filter == "band_noise":
                g = torch.Generator(device=device).manual_seed(args.seed)
                kw = {**kw, "generator": g}
            perturb = make_filter(args.filter, **kw)
            t0 = time.time()
            top1, top5, n, ci = run(model, loader, cfg, device, perturb, args.amp)
            row = dict(model=args.model, split=args.split, filter=args.filter, setting=label, n=n,
                       top1=round(top1, 3), top5=round(top5, 3), ci95=round(ci, 3),
                       amp=args.amp, seconds=round(time.time() - t0, 1))
            w.writerow(row)
            f.flush()
            print(row)


if __name__ == "__main__":
    main()
