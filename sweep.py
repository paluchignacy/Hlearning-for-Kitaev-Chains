#!/usr/bin/env python3
"""Siatka eksperymentów: alpha x encoder x n_train x seed -> jedno wywołanie train.py na zadanie.

  python sweep.py --data data/N2/dataset.npz --alpha 0 0.5 1 --encoder cnn_s cnn_m --count
  python sweep.py ... --list                  # wypisz wszystkie konfiguracje
  python sweep.py ... --task 3 -- --epochs 60 # uruchom konfigurację nr 3 (np. $SLURM_ARRAY_TASK_ID)
Argumenty po `--` trafiają bez zmian do train.py.
"""
import argparse
import itertools
import sys


def configs(a):
    return list(itertools.product(a.alpha, a.encoder, a.n_train, a.seed))


def main():
    argv = sys.argv[1:]
    extra = []
    if '--' in argv:
        i = argv.index('--')
        argv, extra = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', required=True)
    p.add_argument('--alpha', type=float, nargs='+', default=[0, 0.25, 0.5, 0.75, 1])
    p.add_argument('--encoder', nargs='+', default=['cnn_s', 'cnn_m', 'cnn_l', 'vit_t'])
    p.add_argument('--n-train', type=int, nargs='+', default=[1000])
    p.add_argument('--seed', type=int, nargs='+', default=[0])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--count', action='store_true')
    g.add_argument('--list', action='store_true')
    g.add_argument('--task', type=int)
    a = p.parse_args(argv)
    cfg = configs(a)
    if a.count:
        print(len(cfg))
    elif a.list:
        for i, (alpha, enc, n, s) in enumerate(cfg):
            print(f'{i:4d}  alpha={alpha:<5g} encoder={enc:<9s} n_train={n:<6d} seed={s}')
    else:
        alpha, enc, n, s = cfg[a.task]
        import train
        train.main(['--data', a.data, '--alpha', str(alpha), '--encoder', enc,
                    '--n-train', str(n), '--seed', str(s)] + extra)


if __name__ == '__main__':
    main()
