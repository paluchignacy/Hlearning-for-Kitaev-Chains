"""Wspólne definicje układu kropek: geometrie, stałe, zakresy theta.

Jedno źródło prawdy dla generatora (generate_qd_galleries.py), enkoderów (models.py)
i dekodera (qd_decoder.py). Energie w meV, prąd w nA.
"""
import numpy as np

CURRENT_NA_PER_RATE = 243.4135  # e * (1 meV / hbar) w nA

# Parametry stałe (nieprzewidywane przez sieć).
CONSTANTS = dict(U=1.0, EZ=0.12, gamma=0.003, kBT=0.01, bias=0.15)

# Zakres napięć bramek (osie mapy), meV.
GATE_RANGE = (-1.6, 0.6)

# Indeksy kropek od 0: (krawędzie z t i U, przekątne tylko z U, kropki przy elektrodach L/R).
GEOMETRIES = {
    2: ([(0, 1)], [], (0, 1)),
    3: ([(0, 1), (1, 2), (0, 2)], [], (0, 1)),
    4: ([(0, 1), (0, 2), (1, 3), (2, 3)], [(0, 3), (1, 2)], (2, 3)),
}


def param_names(N):
    """Kolejność theta: delta_i, t_ij (krawędzie), U_ij (krawędzie + przekątne)."""
    edges, diagonals, _ = GEOMETRIES[N]
    return ([f'delta{i+1}' for i in range(N)]
            + [f't{i+1}{j+1}' for i, j in edges]
            + [f'U{i+1}{j+1}' for i, j in edges + diagonals])


def param_ranges(N, scale=1.0):
    """Zakresy losowania theta (lo, hi). scale > 1 poszerza je wokół środka (test generalizacji)."""
    edges, diagonals, _ = GEOMETRIES[N]
    d = [(-.12, .12)] * N if N == 2 else [(-.10, .10)] * N
    if N == 3:
        d[2] = (-.12, .12)
    t = [(.025, .095) if N == 2 else (.03, .08)] * len(edges)
    u = [(.16, .36) if N == 2 else (.18, .32)] * len(edges) + [(.10, .17)] * len(diagonals)
    lo, hi = np.array(d + t + u, dtype=float).T
    if scale != 1.0:
        mid, half = (lo + hi) / 2, (hi - lo) / 2 * scale
        lo, hi = mid - half, mid + half
    return lo, hi


def n_params(N):
    return len(param_names(N))


def N_from_n_params(n):
    return {n_params(N): N for N in GEOMETRIES}[n]


def gate_matrix(N):
    """A (N, 2): kropki przy elektrodach czują tylko swoją bramkę, pozostałe po 0.5 z każdej."""
    _, _, leads = GEOMETRIES[N]
    A = np.full((N, 2), .5)
    A[leads[0]] = [1, 0]
    A[leads[1]] = [0, 1]
    return A


def offsets_from_delta(d, N):
    """eps_i = offsets_i + (A V)_i; kropki bez elektrody dostają dodatkowo średnie delta kropek przy elektrodach."""
    _, _, leads = GEOMETRIES[N]
    offsets = np.array(d, dtype=float).copy()
    for i in range(N):
        if i not in leads:
            offsets[i] += np.mean(np.asarray(d)[list(leads)])
    return offsets
