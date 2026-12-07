# Denoising Diffusion Models for Histopathology Images (ECE 285, HW3)

A DDPM ([Ho et al., 2020](https://arxiv.org/abs/2006.11239)) implemented in PyTorch and trained on the
Histopathology class (5,179 images) of the Kaggle dataset
[`rushilprajapati/data-final`](https://www.kaggle.com/datasets/rushilprajapati/data-final), at 64×64 resolution.
Sample quality is measured with FID and Inception Score using
[PyTorch-Ignite](https://pytorch-ignite.ai/blog/gan-evaluation-with-fid-and-is/). The report is in
[`report/report.tex`](report/report.tex).

## Results

5,000 generated vs. 5,000 real images, sampled with DDIM (100 steps) from the EMA weights. One NVIDIA T4 (Kaggle).

| Model                                   | FID, standard (2048-d) ↓ | FID, Ignite default ↓ | IS ↑ |
| --------------------------------------- | ------------------------ | --------------------- | ---- |
| Real images (reference)                 | –                        | –                     | 2.99 |
| Linear β schedule, 300 epochs (24k steps, 3.2 h) | 58.8            | 0.0295                | 2.11 |
| Linear β schedule, 600 epochs (48k steps)        | 35.8            | 0.0176                | 2.33 |
| Linear β schedule, 900 epochs (72k steps, ~10 h) | **25.1**        | **0.0121**            | **2.51** |
| Cosine β schedule, 300 epochs (24k steps)        | 122.8           | 0.0659                | 1.83 |

**Two FIDs.** Ignite's default `FID()` is computed on InceptionV3's 1000-class softmax outputs, which gives
values far below the usual range. `evaluate.py` also reports the standard FID on 2048-d pool features
(Heusel et al., 2017; the same features as pytorch-fid), which is the one to compare with other work. Inception is an
ImageNet model, so IS is low even for real histopathology images; compare against the real-image IS.

Training longer keeps improving the samples even though the loss plateaus near 0.032 by epoch 300; FID is
still falling at 900 epochs. The 600/900-epoch models were obtained by resuming the 300-epoch run:
`python train.py --data $DATA --out runs/ddpm64 --epochs 900 --keep_every 300 --resume`.

Training with a fixed seed is reproducible: an independent rerun of the linear model gave identical scores.

| Real (random sample) | Linear, 300 epochs | Linear, 900 epochs | Cosine, 300 epochs |
| --- | --- | --- | --- |
| ![real](report/real.png) | ![linear 300](report/samples.png) | ![linear 900](report/samples_900.png) | ![cosine](report/cosine.png) |

All models were sampled with the same DDIM seed, so tiles in the same position start from the same noise.

## Code

```
ddpm/model.py      U-Net noise predictor: ResBlocks, sinusoidal time embedding, GroupNorm, self-attention at 16x16
ddpm/diffusion.py  forward process q(x_t|x_0), L_simple loss, linear/cosine schedules, DDPM and DDIM samplers, EMA
ddpm/data.py       finds images recursively, resizes + center-crops to 64x64, preloads into RAM, flip/rot90 augmentation
train.py           training loop: AMP, EMA, grad clipping, LR warm-up, loss.csv log, preview grids,
                   --resume, --time_limit, --keep_every (snapshot checkpoints)
sample.py          generate N images from a checkpoint's EMA weights (DDIM or full 1000-step DDPM)
evaluate.py        FID (Ignite default and standard 2048-d) and Inception Score of generated vs. real images
plot_loss.py       training loss curve with moving average
real_grid.py       grid of randomly chosen real images, preprocessed as for training
run_all.sh         train -> sample -> evaluate -> plot
report/report.tex  2-page NeurIPS-format report
```

Default hyperparameters (all saved to `runs/<name>/config.json`): 20.76M-parameter U-Net, base channels 64 with
multipliers (1, 2, 3, 4), 2 res blocks per level, dropout 0.1; T = 1000, linear β from 1e-4 to 0.02;
AdamW, lr 2e-4, 1000 warm-up steps, batch size 64, grad clip 1.0, EMA decay 0.999, fp16 mixed precision.

## Reproducing

```
pip install -r requirements.txt
```

Download the dataset (`kaggle datasets download -d rushilprajapati/data-final --unzip`). **Point `--data` at the
`data/Histopathology` folder, not the dataset root**: the dataset has six classes (Blot-Gel, FACS, Histopathology,
Macroscopy, Microscopy, Non-scientific) and images are found recursively. `train.py` warns if it doesn't find
about 5,179 images.

```
DATA=/path/to/data-final/data/Histopathology

# linear schedule, full pipeline (train -> sample 5000 -> FID/IS -> loss plot)
bash run_all.sh $DATA runs/ddpm64

# cosine schedule
python train.py --data $DATA --out runs/cosine --schedule cosine --epochs 300
python sample.py --ckpt runs/cosine/ckpt_last.pt --n 5000 --out runs/cosine/gen
python evaluate.py --real $DATA --fake runs/cosine/gen/images --save runs/cosine/scores.json

# random real-image grid for the figure
python real_grid.py --data $DATA --out report/real.png
```

A stopped run continues with the same command plus `--resume`. To continue a finished run for longer and keep
snapshots, e.g. `python train.py --data $DATA --out runs/ddpm64 --epochs 900 --keep_every 300 --resume`.

On a T4, one epoch (80 steps) takes about 38 s, so 300 epochs take about 3.2 h; sampling 5,000 images with DDIM
(100 steps) takes about 21 min, and FID/IS about 3 min.

### On Kaggle

Add `rushilprajapati/data-final` and this code (uploaded as a private dataset) as notebook inputs, set the
accelerator to GPU and turn Internet on. Then use a single cell, so the working directory and variables can't
get lost between cells, and `set -e` stops at the first error:

```
%%bash
set -e
cp -r /kaggle/input/<your-code-dataset>/* /kaggle/working/
cd /kaggle/working/ece285_hw3_ddpm
pip install -q pytorch-ignite
DATA=/kaggle/input/datasets/rushilprajapati/data-final/data/Histopathology
bash run_all.sh $DATA runs/ddpm64
```

Check the first lines interactively (`5179 training images`, first epoch), then use
**Save Version → Save & Run All** so the run continues in the background (12 h limit). `run_all.sh` passes
`--time_limit 10` so that sampling and evaluation still fit.
