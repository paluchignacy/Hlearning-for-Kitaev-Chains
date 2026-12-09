# Supervised vs physics-informed: uczenie Hamiltonianu kropek kwantowych

Enkoder (sieć) odczytuje z mapy prądu I(V1, V2) parametry Hamiltonianu θ = (δ, t, U_ij), a physics-decoder
(równanie master) odtwarza z θ̂ mapę. Trening z lossem mieszanym:

```
L = (1 − α)·‖θ̂ − θ‖²  +  α·‖I − PD(θ̂)‖²        α = 0: supervised,  α = 1: physics-informed (jak Hlearning)
```

Osie eksperymentu: złożoność danych (N = 2, 3, 4, liczba próbek), złożoność modelu (preset enkodera), α.

| N | θ | wymiar H |
|---|---|---|
| 2 | δ₁, δ₂, t₁₂, U₁₂ | 16 |
| 3 | 3δ, 3t, 3U (trójkąt) | 64 |
| 4 | 4δ, 4t, 4U + 2U przekątne (kwadrat) | 256 |

## Pliki

| plik | rola |
|---|---|
| `qd_common.py` | geometrie, stałe (U, E_Z, Γ, k_BT, bias), zakresy θ: wspólne dla wszystkich |
| `generate_qd_galleries.py` | generator map (numpy, równolegle `--workers`), zbiór OOD `--range-scale` |
| `qd_decoder.py` | `MasterEquationDecoder`: ta sama fizyka w PyTorch, różniczkowalna |
| `models.py` | enkodery: `cnn_s/m/l`, `resnet18/34`, `vit_t/s/m` |
| `qd_data.py` | `dataset.npz` → DataLoadery (podział train/test, normalizacja map) |
| `train.py` | jeden trening z danym α; korzysta z `Hlearning/utils_nn.py` (Autoencoder, Experiments, plot_loss) |
| `sweep.py` | siatka α × enkoder × n_train × seed, jedno zadanie na indeks (tablica Slurm) |
| `collect.py` | `runs/*/metrics.json` → `results.csv` + mapy cieplne enkoder × α |
| `test_decoder.py` | dekoder == generator (N = 2, 3, 4), gradient == różnice skończone |
| `slurm/` | zadania na Topolę |

Z submodułu `Hlearning` kod jest importowany, nie kopiowany (`sys.path`), submoduł pozostaje bez zmian.

## Środowisko

```
git clone --recursive git@github.com:paluchignacy/Quantum-dot-chains.git ~/pinns
module load apps/anaconda/2024-10
python -m venv ~/envs/pinns            # bez --system-site-packages: numpy/scipy z pip, nie z anacondy (MKL)
source ~/envs/pinns/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install timm numpy scipy matplotlib
```
`slurm/env.sh` aktywuje `$PINNS_ENV` (domyślnie `~/envs/pinns`) i przechodzi do `$PINNS_DIR` (domyślnie `~/pinns`).
Konto `-A` w plikach `.sbatch` ustawić na własny grant.

### Rysy (GPU)

Partycja `gpu` (Tesla V100 32 GB), dostęp przez Topolę. CentOS 7 (glibc 2.17), więc PyTorch przypięty do 2.5.1:
```
/apps/common/conda/2023.03/bin/python -m venv ~/envs/pinns
source ~/envs/pinns/bin/activate
pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cu121 torch==2.5.1 torchvision==0.20.1
pip install --only-binary=:all: "pillow<11" timm numpy scipy matplotlib
```
Aktywacja w zadaniach: `slurm/env_rysy.sh`; sweep: `slurm/sweep_gpu.sbatch`.
Krok dekodera (N=2, paczka 32 map, forward + backward): V100 0.34 s, CPU Topola 5.2 s (7 rdzeni) / 3.8 s (28 rdzeni).

## Kolejność

```
mkdir -p logs
sbatch slurm/test.sbatch                                     # 1. testy dekodera
sbatch --export=ALL,N=2,SAMPLES=3000 slurm/generate.sbatch  # 2. dane: data/train/N2, data/ood/N2
python sweep.py --data data/train/N2/dataset.npz --list     # 3. podgląd siatki (domyślnie 5 α × 4 enkodery)
sbatch --array=0-19 --export=ALL,N=2 slurm/sweep.sbatch     # 4. trening całej siatki
python collect.py --runs runs --out results_summary          # 5. tabela + mapy cieplne
```

Pojedynczy przebieg: `python train.py --data data/train/N2/dataset.npz --encoder cnn_m --alpha 0.5 --epochs 60`.

## Wyniki jednego przebiegu (`runs/<nazwa>/`)

- `history.csv`: loss treningowy i testowy (θ i mapa) w każdej epoce, k_BT, lr, czas
- `metrics.json`: końcowe metryki na teście i OOD: `theta_mse_norm`, `theta_mae_meV` (per parametr), `map_mse`
- `loss.png`, `recon.png` (mapy wejściowe vs odtworzone), `predictions.npz` (θ i θ̂), `encoder.pt`

## Opcje warte uwagi

- `--n-train`: liczba próbek treningowych (złożoność danych obok N)
- `--kbt-start 0.05`: curriculum temperatury w dekoderze (gładsze mapy na początku treningu, potem k_BT = 0.01)
- `--head-margin`: o ile θ̂ może wyjść poza zakres treningowy (ważne dla OOD)
- `--chunk`: pikseli na raz w dekoderze; domyślnie 4096 / 256 / 16 dla N = 2 / 3 / 4

## Uwagi

- numpy z anacondy (MKL, Intel OpenMP) zaimportowane przed torch powoduje błędne wyniki wielowątkowego torcha
  (dekoder N = 4: różnice do 0.4 nA albo „macierz osobliwa”). Dlatego venv ma własne numpy/scipy z pip,
  a skrypty importują torch przed numpy.

- α > 0 jest drogie: dekoder liczy 4096 diagonalizacji i rozwiązań równania master na mapę w każdym kroku.
  Dla N = 4 (wymiar 256) to wielokrotnie więcej niż dla N = 2; czas warto zmierzyć na kilku epokach przed pełną siatką.
- Mapy mają ostre cechy (k_BT = 0.01 < krok siatki 0.035), więc gradient L_PI może być słaby; stąd `--kbt-start`.
