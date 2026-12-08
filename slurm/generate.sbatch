#!/bin/bash
# Zbiór treningowy + OOD (poszerzone zakresy theta). Użycie:
#   sbatch --export=ALL,N=2,SAMPLES=3000 slurm/generate.sbatch
#SBATCH -J qd-gen
#SBATCH -p el9
#SBATCH -A app-installers
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 28
#SBATCH -t 04:00:00
#SBATCH -o logs/gen.%j.out
source slurm/env.sh
N=${N:-2}; SAMPLES=${SAMPLES:-3000}; OOD=${OOD:-500}
python generate_qd_galleries.py --N $N --samples $SAMPLES --seed 42 --outdir data/train --no-sample-files
python generate_qd_galleries.py --N $N --samples $OOD --seed 7 --range-scale 1.5 --outdir data/ood --no-sample-files
