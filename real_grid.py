"""Save a grid of randomly chosen real images, processed exactly as for training (64x64 center crop).

  python real_grid.py --data /kaggle/input/datasets/rushilprajapati/data-final/data/Histopathology --out report/real.png

train.py's real_grid.png shows the first 64 files in name order, which come from only a few sources;
this grid is a random sample of the whole dataset. Runs on CPU in seconds.
"""
import argparse
import random

import torch
from torchvision.utils import save_image

from ddpm import find_images, load_image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="report/real.png")
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--img_size", type=int, default=64)
    p.add_argument("--exclude", default="mask")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    paths = random.Random(a.seed).sample(find_images(a.data, tuple(a.exclude.split(","))), a.n)
    x = torch.stack([load_image(q, a.img_size) for q in paths]).float() / 255
    save_image(x, a.out, nrow=8)
    print(f"saved {a.n} random real images to {a.out}")


if __name__ == "__main__":
    main()
