# Wspólne środowisko dla zadań na Topoli (source z plików .sbatch).
# PINNS_ENV: venv z torch/torchvision/timm na bazie apps/anaconda (patrz README, "Środowisko").
module load apps/anaconda/2024-10
source "${PINNS_ENV:-$HOME/envs/pinns}/bin/activate"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
cd "${PINNS_DIR:-$HOME/pinns}"
