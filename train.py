"""Train a DDPM on histopathology images.

Example:
  python train.py --data /kaggle/input/data-final --out runs/ddpm64
  python train.py --data ~/data/data-final --out runs/ddpm64 --resume   # continue a stopped run
"""
import argparse
import csv
import json
import os
import shutil
import time

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from ddpm import UNet, GaussianDiffusion, EMA, HistoDataset


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="root folder of the dataset (searched recursively)")
    p.add_argument("--out", default="runs/ddpm64")
    p.add_argument("--exclude", default="mask", help="comma-separated substrings of paths to skip")
    p.add_argument("--img_size", type=int, default=64)
    # model
    p.add_argument("--ch", type=int, default=64)
    p.add_argument("--ch_mult", default="1,2,3,4")
    p.add_argument("--num_res", type=int, default=2)
    p.add_argument("--attn_res", default="16")
    p.add_argument("--dropout", type=float, default=0.1)
    # diffusion
    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--schedule", default="linear", choices=["linear", "cosine"])
    # optimisation
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=1000, help="linear LR warm-up steps")
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--no_amp", action="store_true", help="disable mixed precision")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    # bookkeeping
    p.add_argument("--sample_every", type=int, default=10, help="epochs between preview grids/checkpoints")
    p.add_argument("--keep_every", type=int, default=0,
                   help="also keep a copy ckpt_epXXXX.pt every N epochs, e.g. for FID vs. training length (0 = off)")
    p.add_argument("--time_limit", type=float, default=0, help="hours; stop cleanly before this (0 = no limit)")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def build(args, device):
    model = UNet(ch=args.ch, ch_mult=tuple(int(c) for c in args.ch_mult.split(",")),
                 num_res=args.num_res, attn_res=tuple(int(r) for r in args.attn_res.split(",")),
                 dropout=args.dropout, img_size=args.img_size).to(device)
    diffusion = GaussianDiffusion(T=args.T, schedule=args.schedule).to(device)
    return model, diffusion


def main():
    args = get_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(f"{args.out}/samples", exist_ok=True)
    with open(f"{args.out}/config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    ds = HistoDataset(args.data, args.img_size, tuple(args.exclude.split(",")))
    print(f"{len(ds)} training images")
    if not 4000 < len(ds) < 6500:
        print("WARNING: expected ~5179 Histopathology images. Is --data the data/Histopathology folder?")
    save_image(ds.data[:64].float() / 255, f"{args.out}/real_grid.png", nrow=8)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                    num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)

    model, diffusion = build(args, device)
    print(f"U-Net parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))
    use_amp = device == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema = EMA(model, args.ema_decay)

    step, start_epoch = 0, 0
    ckpt_path = f"{args.out}/ckpt_last.pt"
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"]); ema.model.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        step, start_epoch = ck["step"], ck["epoch"] + 1
        print(f"resumed from epoch {ck['epoch']} (step {step})")

    log_mode = "a" if args.resume and os.path.exists(f"{args.out}/loss.csv") else "w"
    log_f = open(f"{args.out}/loss.csv", log_mode, newline="")
    log = csv.writer(log_f)
    if log_mode == "w":
        log.writerow(["step", "epoch", "loss", "lr"])

    def save_ckpt(epoch):
        torch.save({"model": model.state_dict(), "ema": ema.model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(), "step": step,
                    "epoch": epoch, "args": vars(args)}, ckpt_path)

    t0 = time.time()
    for epoch in range(start_epoch, args.epochs):
        model.train()
        running = 0.0
        for x in dl:
            x = x.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = diffusion.loss(model, x)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update(model, step)
            step += 1
            running += loss.item()
            log.writerow([step, epoch, f"{loss.item():.6f}", f"{sched.get_last_lr()[0]:.2e}"])
        log_f.flush()
        hrs = (time.time() - t0) / 3600
        print(f"epoch {epoch:4d} | step {step:6d} | loss {running / len(dl):.4f} | {hrs:.2f} h")

        out_of_time = args.time_limit and hrs > args.time_limit
        if (epoch + 1) % args.sample_every == 0 or epoch == args.epochs - 1 or out_of_time:
            imgs = diffusion.sample(ema.model, (64, 3, args.img_size, args.img_size), device, "ddim", 50)
            save_image((imgs + 1) / 2, f"{args.out}/samples/epoch_{epoch + 1:04d}.png", nrow=8)
            save_ckpt(epoch)
        if args.keep_every and (epoch + 1) % args.keep_every == 0:
            save_ckpt(epoch)
            shutil.copy(ckpt_path, f"{args.out}/ckpt_ep{epoch + 1:04d}.pt")
        if out_of_time:
            print("time limit reached; re-run with --resume to continue")
            break
    log_f.close()


if __name__ == "__main__":
    main()
