#!/bin/bash
# Sweep na Rysach (GPU V100). Siatkę ustawiają zmienne; liczba zadań = python sweep.py ... --count
#   sbatch --array=0-5 --export=ALL,N=2,ALPHAS="0 0.5 1",ENCODERS="cnn_s cnn_m" slurm/sweep_gpu.sbatch
#SBATCH -J qd-sweep-gpu
#SBATCH -p gpu
#SBATCH -A app-installers
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 12:00:00
#SBATCH -o logs/sweep_gpu.%A_%a.out
source slurm/env_rysy.sh
N=${N:-2}; ALPHAS=${ALPHAS:-"0 0.5 1"}; ENCODERS=${ENCODERS:-"cnn_s cnn_m"}
NTRAIN=${NTRAIN:-1000}; SEEDS=${SEEDS:-0}; EPOCHS=${EPOCHS:-40}; MARGIN=${MARGIN:-0.3}
python sweep.py --data data/train/N$N/dataset.npz --alpha $ALPHAS --encoder $ENCODERS \
    --n-train $NTRAIN --seed $SEEDS --task $SLURM_ARRAY_TASK_ID -- \
    --epochs $EPOCHS --head-margin $MARGIN --ood-data data/ood/N$N/dataset.npz --outdir runs $EXTRA
