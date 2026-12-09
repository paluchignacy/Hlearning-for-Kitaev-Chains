#!/bin/bash
# Krótki trening próbny: czas epoki dla alpha = 0 i 1 (przed pełnym sweepem).
#   sbatch --export=ALL,N=2 slurm/smoke.sbatch
#SBATCH -J qd-smoke
#SBATCH -p el9
#SBATCH -A app-installers
#SBATCH -n 1
#SBATCH -c 7
#SBATCH -t 01:00:00
#SBATCH -o logs/smoke.%j.out
source slurm/env.sh
N=${N:-2}
for alpha in 0 1; do
  python train.py --data data/train/N$N/dataset.npz --ood-data data/ood/N$N/dataset.npz \
      --encoder cnn_s --alpha $alpha --epochs 2 --n-train 500 --n-test 200 --outdir runs_smoke
done
