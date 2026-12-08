# Wspólne środowisko dla zadań na Topoli (source z plików .sbatch).
# PINNS_ENV: środowisko conda z torch/torchvision/timm (patrz README, "Środowisko").
module load apps/anaconda/2024-10
eval "$(conda shell.bash hook)"
conda activate "${PINNS_ENV:-$HOME/envs/pinns}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
cd "${PINNS_DIR:-$HOME/pinns}"
