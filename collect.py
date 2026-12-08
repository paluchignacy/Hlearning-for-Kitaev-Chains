#!/usr/bin/env python3
"""Zbiera runs/*/metrics.json do tabeli i rysuje mapy cieplne: encoder (wg liczby wag) x alpha.

  python collect.py --runs runs --out results_summary
Wynik: results.csv oraz heatmap_N{N}_n{n_train}_{metryka}.png (średnia po seedach).
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METRICS = {'theta_mse_norm': 'błąd theta (MSE, znorm.)', 'map_mse': 'błąd rekonstrukcji mapy (MSE)'}


def load(runs):
    rows = []
    for f in sorted(Path(runs).glob('*/metrics.json')):
        m = json.loads(f.read_text())
        c = m['config']
        row = dict(name=c['name'], N=c['N'], encoder=c['encoder'], n_weights=c['n_weights'],
                   alpha=c['alpha'], n_train=c['n_train'], seed=c['seed'], epochs=c['epochs'],
                   train_time_s=m['train_time_s'])
        for key in ('test', 'ood0'):
            if key in m:
                for met in METRICS:
                    row[f'{key}_{met}'] = m[key][met]
        rows.append(row)
    return rows


def heatmaps(rows, out):
    groups = defaultdict(list)
    for r in rows:
        groups[(r['N'], r['n_train'])].append(r)
    for (N, n), rs in groups.items():
        encs = sorted({r['encoder'] for r in rs}, key=lambda e: next(r['n_weights'] for r in rs if r['encoder'] == e))
        alphas = sorted({r['alpha'] for r in rs})
        for split in ('test', 'ood0'):
            for met, label in METRICS.items():
                key = f'{split}_{met}'
                Z = np.full((len(encs), len(alphas)), np.nan)
                for i, e in enumerate(encs):
                    for j, al in enumerate(alphas):
                        vals = [r[key] for r in rs if r['encoder'] == e and r['alpha'] == al and r.get(key) is not None]
                        if vals:
                            Z[i, j] = np.mean(vals)
                if np.all(np.isnan(Z)):
                    continue
                fig, ax = plt.subplots(figsize=(1.3 * len(alphas) + 2.5, 0.6 * len(encs) + 1.8), layout='constrained')
                im = ax.imshow(np.log10(Z), cmap='viridis_r', aspect='auto')
                for i in range(len(encs)):
                    for j in range(len(alphas)):
                        if np.isfinite(Z[i, j]):
                            ax.text(j, i, f'{Z[i, j]:.2g}', ha='center', va='center', fontsize=8, color='w')
                nw = {r['encoder']: r['n_weights'] for r in rs}
                ax.set_xticks(range(len(alphas)), [f'{a:g}' for a in alphas])
                ax.set_yticks(range(len(encs)), [f'{e} ({nw[e]:,})' for e in encs])
                ax.set_xlabel('alpha  (0 = supervised, 1 = physics-informed)')
                ax.set_title(f'N={N}, n_train={n}, {split}: {label}')
                fig.colorbar(im, ax=ax, label='log10')
                fig.savefig(out / f'heatmap_N{N}_n{n}_{key}.png', dpi=130)
                plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', default='runs')
    p.add_argument('--out', default='results_summary')
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load(a.runs)
    if not rows:
        raise SystemExit(f'brak {a.runs}/*/metrics.json')
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / 'results.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    heatmaps(rows, out)
    print(f'{len(rows)} przebiegów -> {out}/results.csv + heatmapy')


if __name__ == '__main__':
    main()
