#!/usr/bin/env bash
# Full pipeline: train -> sample -> evaluate -> plot.
# Usage: bash run_all.sh /path/to/data-final/data/Histopathology [run_dir]
# Point at the Histopathology folder only: data-final has 6 classes and images are found recursively.
set -e
DATA=${1:?give the dataset folder}
RUN=${2:-runs/ddpm64}

python train.py --data "$DATA" --out "$RUN" --epochs 300 --time_limit 10 --resume
python sample.py --ckpt "$RUN/ckpt_last.pt" --n 5000 --out "$RUN/gen"
python evaluate.py --real "$DATA" --fake "$RUN/gen/images" --save "$RUN/scores.json"
python plot_loss.py --log "$RUN/loss.csv" --out report/loss_curve.pdf
cp "$RUN/gen/grid.png" report/samples.png
python real_grid.py --data "$DATA" --out report/real.png
echo "done -> $RUN/scores.json, report/*.pdf|png"
