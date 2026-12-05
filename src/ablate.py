"""Zero-ablation of MambaVision SSM mixers under frequency perturbations.

For each variant (none, one mixer, or all mixers) the mixer output is replaced by zeros (the residual
connection around it is untouched) and top-1 is measured on a cached val subset under several
perturbations. Rows are appended to a CSV.

  python src/ablate.py --data-root <val dir> --variants none S3.0 S3.1 --out results/ablation_gpu0.csv
Variant names: none | all | S<stage>.<block> (S3.0..S3.3, S4.0, S4.1 for MambaVision-T).
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
import ssm_analysis as SA  # noqa: E402
import ssm_report as R  # noqa: E402
from data import ListDataset, build_transform, discover_val, make_subset  # noqa: E402
from eval import cache_loader, get_cfg, load_model, run  # noqa: E402
from filters import make_filter  # noqa: E402

FIELDS = ["variant", "condition", "n", "top1", "ci95", "seconds"]


def zero_hooks(model, variant):
    """Register hooks that zero the chosen mixers' outputs; returns the handles."""
    mixers = {R.layer_label(n): m for n, m in SA.find_mixers(model)}
    if variant == "none":
        return []
    names = list(mixers) if variant == "all" else [variant]
    for n in names:
        if n not in mixers:
            raise ValueError(f"unknown variant {n!r}; have {list(mixers)}")
    return [mixers[n].register_forward_hook(lambda m, i, o: torch.zeros_like(o)) for n in names]


def conditions(device, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    return {
        "clean": None,
        "lowpass0.2": make_filter("lowpass", cutoff=0.2),
        "highpass0.1": make_filter("highpass", cutoff=0.1),
        "noise0.25-0.5": make_filter("band_noise", lo=0.25, hi=0.5, sigma=0.1, generator=g),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--variants", nargs="+", default=["none", "all"])
    ap.add_argument("--per-class", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default="mamba_vision_T")
    ap.add_argument("--cache-dir", default="/tmp")
    ap.add_argument("--out", default="results/ablation.csv")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.model, args.cache_dir).to(device).eval()
    cfg = get_cfg(model)
    samples, _ = discover_val(args.data_root)
    sub = make_subset(samples, args.per_class, args.seed)
    if args.limit:
        sub = sub[:args.limit]
    loader = cache_loader(DataLoader(ListDataset(sub, build_transform(cfg)), batch_size=args.batch_size,
                                     num_workers=args.workers), args.batch_size)
    print(f"{len(sub)} images cached; variants={args.variants}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for variant in args.variants:
            handles = zero_hooks(model, variant)
            for cname, perturb in conditions(device, args.seed).items():
                t0 = time.time()
                top1, _, n, ci = run(model, loader, cfg, device, perturb, False)
                row = dict(variant=variant, condition=cname, n=n, top1=round(top1, 3), ci95=round(ci, 3),
                           seconds=round(time.time() - t0, 1))
                w.writerow(row)
                f.flush()
                print(row, flush=True)
            for h in handles:
                h.remove()


if __name__ == "__main__":
    main()
