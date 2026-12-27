"""Loading and preprocessing. Images are held in memory as tensors for speed."""
import csv
import numpy as np, torch
from PIL import Image
from .config import *


def metadata(split):
    with open(DATA / "metadata.csv") as f:
        return [r for r in csv.DictReader(f) if r["split"] == split]


def load(split):
    """Return float images in [0,1], NCHW, and integer labels (order = metadata order)."""
    rows = metadata(split)
    x = np.stack([np.asarray(Image.open(DATA / r["file"])) for r in rows])
    y = np.array([CLASSES.index(r["label"]) for r in rows])
    return torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255, torch.from_numpy(y)


def load_masks(split):
    return np.unpackbits(np.load(DATA / f"masks_{split}.npz")["masks"], axis=-1)[..., :IMG].astype(bool)


def channel_stats(x):
    return x.mean((0, 2, 3)), x.std((0, 2, 3))


def augment(x, gen):
    """Label-preserving geometric augmentation only: flips and 90-degree rotations (per batch).
    Colour jitter is deliberately excluded because it would alter the label-defining attribute."""
    r = torch.randint(0, 2, (3,), generator=gen).tolist()
    flip = torch.rand(len(x), generator=gen).to(x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    if r[0]: x = x.flip(2)
    if r[1]: x = x.transpose(2, 3)
    return x
