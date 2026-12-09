# Środowisko na Rysach (GPU): venv z torch 2.5.1+cu121 (CentOS 7, glibc 2.17), patrz README.
source "${PINNS_ENV:-$HOME/envs/pinns}/bin/activate"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
cd "${PINNS_DIR:-$HOME/pinns}"
