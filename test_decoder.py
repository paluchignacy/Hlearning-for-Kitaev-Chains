#!/usr/bin/env python3
"""Testy dekodera PyTorch względem generatora numpy.

1. Mapy dekodera == mapy QuantumDots (generator) dla N = 2, 3, 4 na małej siatce.
2. Gradient autograd == różnice skończone (N = 2).
3. Generator po refaktoryzacji losuje te same theta co wcześniej (results/N2/parameters.csv, jeśli jest).

  python test_decoder.py [--grid 6] [--N 2 3 4]
"""
import torch  # noqa: F401  przed numpy (patrz README, "Uwagi")
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from generate_qd_galleries import QuantumDots, draw_parameters
from qd_common import GATE_RANGE
from qd_decoder import MasterEquationDecoder


def check_maps(N, grid, seed=1):
    rng = np.random.default_rng(seed)
    t, u, A, offsets, theta, names = draw_parameters(N, rng)
    v = np.linspace(*GATE_RANGE, grid)
    ref = QuantumDots(N, t, u).map(v, v, offsets, A, verbose=False)['current_nA']
    dec = MasterEquationDecoder(N, grid=grid)
    got = dec(torch.tensor(theta[None], dtype=torch.float64))[0].numpy()
    err = np.max(np.abs(got - ref))
    scale = max(np.max(np.abs(ref)), 1e-12)
    ok = err < 1e-6 * max(scale, 1e-3)
    print(f'[{"OK" if ok else "BŁĄD"}] N={N} grid={grid}: max|dekoder - generator| = {err:.2e} nA (max prąd {scale:.3g} nA)')
    return ok


def check_grad(grid=8, h=1e-6, seed=2, kBT=0.05):
    rng = np.random.default_rng(seed)
    *_, theta, names = draw_parameters(2, rng)
    dec = MasterEquationDecoder(2, grid=grid, kBT=kBT)  # cieplej: więcej niezerowych pikseli
    w = torch.tensor(np.random.default_rng(3).normal(size=(grid, grid)))
    f = lambda th: (dec(th[None])[0] * w).sum()  # noqa: E731
    th = torch.tensor(theta, dtype=torch.float64, requires_grad=True)
    g = torch.autograd.grad(f(th), th)[0].numpy()
    fd = np.array([(f(torch.tensor(theta + h * e)) - f(torch.tensor(theta - h * e))).item() / (2 * h)
                   for e in np.eye(len(theta))])
    rel = np.max(np.abs(g - fd)) / max(np.max(np.abs(fd)), 1e-12)
    ok = rel < 1e-3
    print(f'[{"OK" if ok else "BŁĄD"}] gradient N=2: autograd {np.round(g, 4)} vs różnice skończone {np.round(fd, 4)} (rel {rel:.1e})')
    return ok


def check_reproducible(path=Path('results/N2/parameters.csv')):
    if not path.exists():
        print(f'[--] pominięto test powtarzalności (brak {path})')
        return True
    with path.open() as f:
        old = np.array([[float(r[k]) for k in ('delta1', 'delta2', 't12', 'U12')] for r in csv.DictReader(f)])
    rng = np.random.default_rng(np.random.SeedSequence([42, 2]))
    new = np.array([draw_parameters(2, rng)[4] for _ in range(len(old))])
    ok = np.allclose(old, new)
    print(f'[{"OK" if ok else "BŁĄD"}] generator losuje te same theta co {path} (max różnica {np.max(np.abs(old - new)):.1e})')
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--grid', type=int, default=6)
    p.add_argument('--N', type=int, nargs='+', default=[2, 3, 4])
    a = p.parse_args()
    torch.set_default_dtype(torch.float64)
    results = [check_maps(N, a.grid) for N in a.N] + [check_grad(), check_reproducible()]
    raise SystemExit(0 if all(results) else 1)


if __name__ == '__main__':
    main()
