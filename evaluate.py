"""FID and Inception Score with PyTorch-Ignite (same metric classes as the course's linked blog post).

  python evaluate.py --real /kaggle/input/data-final --fake runs/ddpm64/gen/images

Both real and generated images are processed identically: loaded at --img_size (the training
resolution), scaled to [0, 1], then bilinearly resized to 299x299 for InceptionV3.

Two FIDs are reported. "FID" is ignite's default FID(), as in the blog: it is computed on InceptionV3's
1000-class softmax outputs, so its values are tiny (~0.01-1). "FID_pool2048" uses the 2048-d pool features
that standard FID uses (Heusel et al., pytorch-fid), giving values on the usual scale.
"""
import argparse
import json

import torch
import torch.nn.functional as F
from ignite.metrics import FID, InceptionScore
from ignite.metrics.gan.utils import InceptionModel
from tqdm import tqdm

from ddpm import find_images, load_image


def load_all(paths, size):
    return torch.stack([load_image(p, size) for p in tqdm(paths, desc="loading")])


def to_inception(x_uint8, device):
    x = x_uint8.to(device).float() / 255.0
    return F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--real", required=True, help="dataset root (searched recursively)")
    p.add_argument("--fake", required=True, help="folder of generated images")
    p.add_argument("--img_size", type=int, default=64)
    p.add_argument("--exclude", default="mask")
    p.add_argument("--batch_size", type=int, default=100)
    p.add_argument("--save", default=None, help="optional path for a JSON with the scores")
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    real = load_all(find_images(a.real, tuple(a.exclude.split(","))), a.img_size)
    fake = load_all(find_images(a.fake, ()), a.img_size)
    n = min(len(real), len(fake))
    g = torch.Generator().manual_seed(0)
    real = real[torch.randperm(len(real), generator=g)[:n]]
    fake = fake[:n]
    print(f"evaluating on {n} real / {n} generated images")

    fid = FID(device=device)                                       # ignite default: softmax outputs
    fid_pool = FID(num_features=2048, device=device,                # standard FID: pool features
                   feature_extractor=InceptionModel(return_features=True, device=device))
    is_fake = InceptionScore(device=device)
    is_real = InceptionScore(device=device)        # reference: IS of real data at the same resolution
    with torch.no_grad():
        for i in tqdm(range(0, n, a.batch_size), desc="inception"):
            fb = to_inception(fake[i:i + a.batch_size], device)
            rb = to_inception(real[i:i + a.batch_size], device)
            fid.update((fb, rb))
            fid_pool.update((fb, rb))
            is_fake.update(fb)
            is_real.update(rb)

    res = {"n": n, "FID": float(fid.compute()), "FID_pool2048": float(fid_pool.compute()),
           "IS_generated": float(is_fake.compute()),
           "IS_real": float(is_real.compute())}
    print(json.dumps(res, indent=2))
    if a.save:
        with open(a.save, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
