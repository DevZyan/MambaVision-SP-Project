import csv

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

import data as D
import filters as F
from eval import cache_loader, run

CFG = {"input_size": (3, 32, 32), "crop_pct": 0.875, "mean": (.485, .456, .406), "std": (.229, .224, .225),
       "interpolation": "bicubic"}


def _img(path, rng):
    Image.fromarray((rng.random((40, 50, 3)) * 255).astype("uint8")).save(path)


def _fake_val(root, flat, per_class=2):
    """Tiny ImageNet-val lookalike: 1000 classes, either in wnid folders or flat plus LOC_val_solution.csv."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(1000):
        wnid = f"n{i:08d}"
        d = root if flat else root / wnid
        d.mkdir(parents=True, exist_ok=True)
        for j in range(per_class):
            name = f"ILSVRC2012_val_{i * per_class + j:08d}"
            _img(d / f"{name}.JPEG", rng)
            rows.append([name, f"{wnid} 1 2 3 4"])
    if flat:
        with open(root / "LOC_val_solution.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["ImageId", "PredictionString"])
            w.writerows(rows[::-1])  # order of the CSV must not matter
    return per_class


@pytest.mark.parametrize("flat", [False, True], ids=["folders", "flat"])
def test_discover_and_subset(tmp_path, flat):
    per = _fake_val(tmp_path, flat)
    samples, wnids = D.discover_val(tmp_path)
    assert len(samples) == 1000 * per and len(wnids) == 1000
    assert wnids == sorted(wnids)
    # class index is the position of the wnid in the sorted list
    for p, y in samples[::97]:
        assert y == int(p.stem.split("_")[-1]) // per

    a, b, c = D.make_subset(samples, 1, 0), D.make_subset(samples, 1, 0), D.make_subset(samples, 1, 1)
    assert a == b and a != c and len(a) == 1000
    assert (np.bincount([y for _, y in a]) == 1).all()

    D.save_subset(a, tmp_path, tmp_path / "sub.json")
    assert D.load_subset(tmp_path, tmp_path / "sub.json") == a


def test_missing_labels_rejected(tmp_path):
    (tmp_path / "imgs").mkdir()
    _img(tmp_path / "imgs" / "x.JPEG", np.random.default_rng(0))
    with pytest.raises(FileNotFoundError):
        D.discover_val(tmp_path)


def test_transform_range_and_shape(tmp_path):
    _img(tmp_path / "a.JPEG", np.random.default_rng(0))
    x, y = D.ListDataset([(tmp_path / "a.JPEG", 3)], D.build_transform(CFG))[0]
    assert x.shape == (3, 32, 32) and y == 3
    assert 0 <= x.min() and x.max() <= 1


class _Linear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.l = torch.nn.Linear(3 * 32 * 32, 10)

    def forward(self, x):
        return self.l(x.flatten(1))


def test_cache_is_lossless_and_gives_same_metrics(tmp_path):
    rng = np.random.default_rng(0)
    samples = []
    for i in range(40):
        p = tmp_path / f"{i}.JPEG"
        _img(p, rng)
        samples.append((p, i % 4))

    def loader():
        return DataLoader(D.ListDataset(samples, D.build_transform(CFG)), batch_size=16)

    ref = torch.cat([x for x, _ in loader()])
    cached = cache_loader(loader(), 16)
    assert torch.equal(ref, torch.cat([x.float() / 255 for x, _ in cached]))

    m, dev = _Linear().eval(), torch.device("cpu")
    for f in (None, F.make_filter("lowpass", cutoff=0.3), F.make_filter("highpass", cutoff=0.2)):
        assert run(m, loader(), CFG, dev, f, False) == run(m, cached, CFG, dev, f, False)


def test_run_metrics():
    """Model that predicts the label stored in the input: top-1 = top-5 = 100, CI = 0."""
    cfg = {"mean": (0, 0, 0), "std": (1, 1, 1)}
    ys = torch.arange(20) % 10
    xs = ys.float().view(-1, 1, 1, 1).expand(-1, 3, 4, 4).contiguous()
    loader = [(xs[i:i + 8], ys[i:i + 8]) for i in range(0, 20, 8)]

    class Oracle(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.one_hot(x[:, 0, 0, 0].long(), 10).float()

    top1, top5, n, ci = run(Oracle(), loader, cfg, torch.device("cpu"), None, False)
    assert (top1, top5, n, ci) == (100.0, 100.0, 20, 0.0)

    class Wrong(torch.nn.Module):  # label sits in 2nd place: top-1 = 0, top-5 = 100
        def forward(self, x):
            y = x[:, 0, 0, 0].long()
            return torch.nn.functional.one_hot(y, 10).float() + 2 * torch.nn.functional.one_hot((y + 1) % 10, 10)

    top1, top5, _, _ = run(Wrong(), loader, cfg, torch.device("cpu"), None, False)
    assert (top1, top5) == (0.0, 100.0)
