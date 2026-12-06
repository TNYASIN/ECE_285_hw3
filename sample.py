"""Generate images with the EMA weights of a trained checkpoint.

  python sample.py --ckpt runs/ddpm64/ckpt_last.pt --n 5000 --out runs/ddpm64/gen
  python sample.py --ckpt runs/ddpm64/ckpt_last.pt --n 64 --sampler ddpm --out runs/ddpm64/gen_ddpm
"""
import argparse
import os
from argparse import Namespace

import torch
from torchvision.utils import save_image
from tqdm import tqdm

from train import build


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--batch_size", type=int, default=250)
    p.add_argument("--sampler", default="ddim", choices=["ddim", "ddpm"])
    p.add_argument("--steps", type=int, default=100, help="DDIM steps (ignored for ddpm, which uses all T)")
    p.add_argument("--eta", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location=device)
    targs = Namespace(**ck["args"])
    model, diffusion = build(targs, device)
    model.load_state_dict(ck["ema"])
    model.eval()

    torch.manual_seed(a.seed)
    os.makedirs(f"{a.out}/images", exist_ok=True)
    k = 0
    for start in tqdm(range(0, a.n, a.batch_size)):
        b = min(a.batch_size, a.n - start)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            x = diffusion.sample(model, (b, 3, targs.img_size, targs.img_size), device, a.sampler, a.steps, a.eta)
        x = (x.float() + 1) / 2
        if start == 0:
            save_image(x[:64], f"{a.out}/grid.png", nrow=8)
        for img in x:
            save_image(img, f"{a.out}/images/{k:05d}.png")
            k += 1
    print(f"saved {k} images to {a.out}/images")


if __name__ == "__main__":
    main()
