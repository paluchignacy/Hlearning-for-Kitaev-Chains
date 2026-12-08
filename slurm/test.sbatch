#!/bin/bash
# Testy dekodera (zgodność z generatorem, gradient) + budowa enkoderów.
#SBATCH -J qd-test
#SBATCH -p el9
#SBATCH -A app-installers
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 00:30:00
#SBATCH -o logs/test.%j.out
source slurm/env.sh
python test_decoder.py --grid 8
python models.py
