#!/bin/bash
# Siatka alpha x encoder x n_train jako tablica zadań. Liczba zadań: python sweep.py <argumenty> --count
#   sbatch --array=0-19 --export=ALL,N=2 slurm/sweep.sbatch
#SBATCH -J qd-sweep
#SBATCH -p el9
#SBATCH -A app-installers
#SBATCH -n 1
#SBATCH -c 7
#SBATCH -t 12:00:00
#SBATCH -o logs/sweep.%A_%a.out
source slurm/env.sh
N=${N:-2}
python sweep.py --data data/train/N$N/dataset.npz \
    --alpha 0 0.25 0.5 0.75 1 --encoder cnn_s cnn_m cnn_l vit_t --n-train 1000 --seed 0 \
    --task $SLURM_ARRAY_TASK_ID -- --epochs 60 --ood-data data/ood/N$N/dataset.npz --outdir runs
