"""ImageNet-1K validation loading and fixed-seed subset building.

Supports the two layouts a Kaggle upload is likely to have:
  A) class folders:   <root>/<wnid>/<img>.JPEG
  B) flat directory:  <root>/**/<img>.JPEG  plus a label file, either
       - LOC_val_solution.csv (ImageId, PredictionString "n01751748 x0 y0 x1 y1 ...")
       - any CSV with a filename column and a wnid column (pass --labels-csv)

Class index = position of the wnid in the *sorted* list of 1000 wnids, which is the
ordering used by torchvision/timm and by the released MambaVision checkpoints.
"""
import csv
import json
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

IMG_EXT = {".jpeg", ".jpg", ".png"}


def _is_wnid(s: str) -> bool:
    return len(s) == 9 and s[0] == "n" and s[1:].isdigit()


def _find_images(root: Path):
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT)


def _read_labels_csv(path: Path):
    """Return {image stem: wnid} from a labels CSV."""
    out = {}
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip().lower() for h in rows[0]]
    for row in rows[1:]:
        if not row:
            continue
        name = row[0].strip()
        # LOC_val_solution.csv: second column starts with the wnid; generic CSV: any cell that is a wnid
        wnid = next((tok for cell in row[1:] for tok in cell.split() if _is_wnid(tok)), None)
        if wnid is None:
            raise ValueError(f"no wnid found in row {row[:3]} of {path} (header={header})")
        out[Path(name).stem] = wnid
    return out


def discover_val(root, labels_csv=None):
    """Return a list of (path, class_idx) for the full validation set, plus the wnid list."""
    root = Path(root)
    imgs = _find_images(root)
    if not imgs:
        raise FileNotFoundError(f"no images under {root}")

    folder_wnids = {p.parent.name for p in imgs}
    if all(_is_wnid(w) for w in folder_wnids):  # layout A
        wnids = sorted(folder_wnids)
        idx = {w: i for i, w in enumerate(wnids)}
        samples = [(p, idx[p.parent.name]) for p in imgs]
    else:  # layout B
        if labels_csv is None:
            cands = list(root.rglob("*val*solution*.csv")) + list(root.rglob("*val*label*.csv"))
            if not cands:
                raise FileNotFoundError(
                    f"images under {root} are not in wnid folders and no labels CSV was found; "
                    f"pass labels_csv. Example folders: {sorted(folder_wnids)[:5]}")
            labels_csv = cands[0]
        stem2wnid = _read_labels_csv(Path(labels_csv))
        wnids = sorted(set(stem2wnid.values()))
        idx = {w: i for i, w in enumerate(wnids)}
        missing = [p.name for p in imgs if p.stem not in stem2wnid]
        if missing:
            raise ValueError(f"{len(missing)} images have no label, e.g. {missing[:3]}")
        samples = [(p, idx[stem2wnid[p.stem]]) for p in imgs]

    if len(wnids) != 1000:
        raise ValueError(f"expected 1000 classes, found {len(wnids)}")
    return samples, wnids


def make_subset(samples, per_class=10, seed=0):
    """Deterministic class-balanced subset: `per_class` images per class."""
    by_cls = {}
    for p, y in samples:
        by_cls.setdefault(y, []).append(p)
    rng = random.Random(seed)
    out = []
    for y in sorted(by_cls):
        files = sorted(by_cls[y])
        k = min(per_class, len(files))
        out += [(p, y) for p in rng.sample(files, k)]
    return out


def save_subset(subset, root, path):
    root = Path(root)
    json.dump([[str(p.relative_to(root)), y] for p, y in subset], open(path, "w"))


def load_subset(root, path):
    root = Path(root)
    return [(root / rel, y) for rel, y in json.load(open(path))]


def build_transform(cfg):
    """Resize + center crop from a timm-style pretrained cfg, returning a [0,1] tensor.

    Normalisation (mean/std) is deliberately NOT applied here: the eval loop applies the
    frequency perturbation to these raw pixels on the GPU and normalises afterwards, so
    the model sees exactly the filtered image.
    """
    size = cfg["input_size"][-1]
    crop_pct = cfg.get("crop_pct", 0.875)
    interp = {"bicubic": InterpolationMode.BICUBIC, "bilinear": InterpolationMode.BILINEAR}[
        cfg.get("interpolation", "bicubic")]
    resize = int(round(size / crop_pct))
    pre = T.Compose([T.Resize(resize, interpolation=interp), T.CenterCrop(size), T.ToTensor()])
    return lambda img: pre(img.convert("RGB"))


class ListDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples, self.transform = samples, transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        p, y = self.samples[i]
        with Image.open(p) as im:
            return self.transform(im), y
