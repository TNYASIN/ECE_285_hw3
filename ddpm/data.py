"""Histopathology image dataset. Finds images recursively, so the exact folder layout does not matter."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm

IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def find_images(root, exclude=("mask",)):
    paths = [p for p in Path(root).rglob("*")
             if p.suffix.lower() in IMG_EXT and not any(e and e in str(p).lower() for e in exclude)]
    return sorted(paths)


def load_image(path, size):
    """Open as RGB, resize shorter side to `size`, center-crop to size x size. Returns uint8 (3,H,W)."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = img.size
    l, t = (w - size) // 2, (h - size) // 2
    img = img.crop((l, t, l + size, t + size))
    return torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1)


class HistoDataset(Dataset):
    """Preloads all images into RAM (5k x 3 x 64 x 64 uint8 ~ 60 MB)."""

    def __init__(self, root, size=64, exclude=("mask",), augment=True):
        self.paths = find_images(root, exclude)
        if not self.paths:
            raise FileNotFoundError(f"No images found under {root}")
        self.data = torch.stack([load_image(p, size) for p in tqdm(self.paths, desc="loading images")])
        self.augment = augment

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        x = self.data[i].float() / 127.5 - 1.0          # [-1, 1]
        if self.augment:                               # tissue has no canonical orientation
            if torch.rand(()) < 0.5:
                x = x.flip(2)
            if torch.rand(()) < 0.5:
                x = x.flip(1)
            x = torch.rot90(x, int(torch.randint(0, 4, ())), dims=(1, 2))
        return x
