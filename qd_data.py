"""Zbiór danych: mapy prądu z dataset.npz (generate_qd_galleries.py) -> (x, x, theta).

Format próbki jak w Hlearning CustomDataset: (wejście enkodera, cel rekonstrukcji, parametry).
Mapy dzielone przez stałą i_scale (średnie maksimum prądu w zbiorze treningowym),
żeby wejście i loss rekonstrukcji były rzędu 1.
"""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from qd_common import N_from_n_params


def load_npz(path):
    d = np.load(path)
    maps = d['current_nA'].astype(np.float32)
    theta = d['theta'].astype(np.float32)
    return maps, theta


class QDMapDataset(Dataset):
    def __init__(self, maps, theta, i_scale):
        self.x = torch.from_numpy(maps / i_scale)[:, None]  # (S, 1, G, G)
        self.theta = torch.from_numpy(theta)

    def __len__(self):
        return len(self.theta)

    def __getitem__(self, i):
        return self.x[i], self.x[i], self.theta[i]


def make_loaders(path, n_train=None, n_test=500, batch_size=32, seed=0, extra_test=()):
    """Losowy podział train/test (stały dla danego seed). n_train = None -> wszystko poza testem.

    extra_test: ścieżki do dodatkowych zbiorów testowych (np. poszerzony zakres theta, OOD).
    """
    maps, theta = load_npz(path)
    S = len(theta)
    if n_test >= S:
        raise ValueError(f'n_test={n_test} >= liczba próbek {S}')
    perm = np.random.default_rng(seed).permutation(S)
    test_idx = perm[:n_test]
    train_idx = perm[n_test:] if n_train is None else perm[n_test:n_test + n_train]
    if n_train is not None and len(train_idx) < n_train:
        raise ValueError(f'za mało próbek: potrzeba {n_train} + {n_test}, jest {S}')
    i_scale = float(np.mean(maps[train_idx].max(axis=(1, 2))))
    info = dict(N=N_from_n_params(theta.shape[1]), grid=maps.shape[-1], i_scale=i_scale,
                n_train=len(train_idx), n_test=len(test_idx))
    g = torch.Generator().manual_seed(seed)
    train = DataLoader(QDMapDataset(maps[train_idx], theta[train_idx], i_scale),
                       batch_size=batch_size, shuffle=True, generator=g)
    test = DataLoader(QDMapDataset(maps[test_idx], theta[test_idx], i_scale), batch_size=batch_size)
    extra = {}
    for p in extra_test:
        m, th = load_npz(p)
        extra[str(p)] = DataLoader(QDMapDataset(m, th, i_scale), batch_size=batch_size)
    return train, test, extra, info
