#!/usr/bin/env python3
"""Trening enkodera z mieszanym lossem: L = (1 - alpha) * L_sup + alpha * L_PI.

  L_sup = MSE(theta_hat, theta)       theta znormalizowane do [0, 1] zakresami z qd_common
  L_PI  = MSE(I, PD(theta_hat))       mapy podzielone przez i_scale; PD = MasterEquationDecoder

alpha = 0: czysty supervised (dekoder nieużywany w treningu), alpha = 1: czysty physics-informed (jak Hlearning).

Z Hlearning (submoduł) używane bezpośrednio: Autoencoder (parameters/train/eval),
Experiments (__init__, run_training), count_parameters, plot_loss.

Przykład:
  python train.py --data data/N2/dataset.npz --encoder cnn_m --alpha 0.5 --epochs 60
Wyniki w runs/<nazwa>/: config.json, history.csv, metrics.json, loss.png, recon.png, encoder.pt, predictions.npz
"""
import torch  # noqa: F401  przed numpy: inaczej MKL/OpenMP z anacondy psuje wielowątkowy torch (patrz README)
import argparse
import csv
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'Hlearning'))
import utils_nn  # noqa: E402  (Hlearning)

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from models import build_encoder, param_ranges  # noqa: E402
from qd_common import CONSTANTS  # noqa: E402
from qd_data import make_loaders  # noqa: E402
from qd_decoder import MasterEquationDecoder  # noqa: E402


class PDModel(utils_nn.Autoencoder):
    """Autoencoder z Hlearning z własnym enkoderem i dekoderem (równanie master).

    Dziedziczy parameters() (tylko wagi enkodera), train(), eval(). forward pozwala pominąć dekoder
    (alpha = 0), bo jest drogi.
    """

    def __init__(self, encoder, decoder, i_scale):
        nn.Module.__init__(self)
        self.bypass = False
        self.encoder, self.decoder, self.i_scale = encoder, decoder, i_scale

    def forward(self, xp, decode=True):
        x, _ = xp
        theta_hat = self.encoder(x)
        x_hat = self.decoder(theta_hat)[:, None] / self.i_scale if decode else None
        return [theta_hat, x_hat]


class MixedExperiments(utils_nn.Experiments):
    """Experiments z Hlearning z lossem mieszanym alpha; run_training() dziedziczone."""

    def __init__(self, device, model, train_loader, test_loader, optimizer, scheduler,
                 alpha, lo, hi, outdir, kbt_schedule=None):
        super().__init__(device, model, train_loader, test_loader, optimizer, scheduler,
                         criterion=nn.MSELoss(), bypass=False)
        self.alpha, self.lo, self.hi = alpha, lo.to(device), hi.to(device)
        self.outdir, self.kbt_schedule = outdir, kbt_schedule
        self.history, self.epoch, self.t0 = [], 0, time.time()

    def norm(self, theta):
        return (theta - self.lo) / (self.hi - self.lo)

    def loss(self, output, sample, parameters):
        theta_hat, x_hat = output
        loss_p = self.criterion(self.norm(theta_hat), self.norm(parameters))
        loss_c = self.criterion(x_hat, sample) if x_hat is not None else torch.tensor(float('nan'))
        return loss_p, loss_c

    def _run(self, loader, train):
        decode = self.alpha > 0
        tot_p = tot_c = 0.
        for sample, sample0, parameters in loader:
            sample, sample0, parameters = (z.to(self.device) for z in (sample, sample0, parameters))
            if train:
                self.optimizer.zero_grad()
            with torch.set_grad_enabled(train):
                output = self.model([sample, parameters], decode=decode)
                loss_p, loss_c = self.loss(output, sample0, parameters)
                if train:
                    loss = (1 - self.alpha) * loss_p + (self.alpha * loss_c if decode else 0.)
                    loss.backward()
                    self.optimizer.step()
            tot_p += loss_p.item()
            tot_c += loss_c.item()
        return tot_p / len(loader), tot_c / len(loader)

    def train(self, epoch_number):
        self.epoch = epoch_number
        if self.kbt_schedule is not None:
            self.model.decoder.kBT = self.kbt_schedule(epoch_number)
        self.model.train()
        self.train_p, self.train_c = self._run(self.train_loader, train=True)
        return self.train_p, self.train_c

    def test(self):
        self.model.eval()
        test_p, test_c = self._run(self.test_loader, train=False)
        row = dict(epoch=self.epoch, train_p=self.train_p, train_c=self.train_c, test_p=test_p,
                   test_c=test_c, kBT=self.model.decoder.kBT, lr=self.optimizer.param_groups[0]['lr'],
                   time_s=round(time.time() - self.t0, 1),
                   max_rss_MB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1))
        self.history.append(row)
        print(' '.join(f'{k}={v:.4g}' if isinstance(v, float) else f'{k}={v}' for k, v in row.items()), flush=True)
        with open(self.outdir / 'history.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(self.history)
        return test_p, test_c

    @torch.no_grad()
    def evaluate(self, loader, decode=True):
        """Metryki końcowe: błąd theta (znormalizowany i w meV per parametr) i błąd rekonstrukcji mapy."""
        self.model.eval()
        th, th_hat, map_err, examples = [], [], [], None
        for sample, sample0, parameters in loader:
            sample, sample0, parameters = (z.to(self.device) for z in (sample, sample0, parameters))
            theta_hat, x_hat = self.model([sample, parameters], decode=decode)
            th.append(parameters.cpu())
            th_hat.append(theta_hat.cpu())
            if decode:
                map_err.append(((x_hat - sample0) ** 2).mean((1, 2, 3)).cpu())
                if examples is None:
                    examples = (sample0[:4].cpu(), x_hat[:4].cpu())
        th, th_hat = torch.cat(th), torch.cat(th_hat)
        err = th_hat - th
        nerr = self.norm(th_hat.to(self.device)) - self.norm(th.to(self.device))
        res = dict(theta_mse_norm=float((nerr ** 2).mean()),
                   theta_mae_meV=err.abs().mean(0).tolist(),
                   theta_mae_norm=nerr.abs().mean(0).cpu().tolist(),
                   map_mse=float(torch.cat(map_err).mean()) if map_err else None)
        return res, th.numpy(), th_hat.numpy(), examples


def plot_recon(examples, path, names=('wejście', 'rekonstrukcja')):
    x, x_hat = examples
    n = len(x)
    fig, ax = plt.subplots(2, n, figsize=(3 * n, 6), squeeze=False, layout='constrained')
    for k in range(n):
        vmax = float(x[k].max())
        for r, img in enumerate((x[k, 0], x_hat[k, 0])):
            ax[r, k].imshow(img, origin='lower', cmap='inferno', vmin=0, vmax=vmax)
            ax[r, k].set_title(f'{names[r]} #{k}')
            ax[r, k].axis('off')
    fig.savefig(path, dpi=120)
    plt.close(fig)


def provenance():
    """Metadane do porównań między przebiegami (benchmark): wersja kodu, maszyna, biblioteki, Slurm."""
    commit = os.environ.get('PINNS_COMMIT')
    if not commit and (ROOT / '.commit').exists():
        commit = (ROOT / '.commit').read_text().strip()
    if not commit:
        try:
            commit = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True,
                                    text=True, check=True).stdout.strip()
        except Exception:
            commit = None
    import timm
    return dict(commit=commit, host=platform.node(), python=platform.python_version(),
                torch=torch.__version__, numpy=np.__version__, timm=timm.__version__,
                slurm_job=os.environ.get('SLURM_JOB_ID'), slurm_array_task=os.environ.get('SLURM_ARRAY_TASK_ID'),
                started=time.strftime('%Y-%m-%d %H:%M:%S'))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', required=True, help='dataset.npz z generate_qd_galleries.py')
    p.add_argument('--ood-data', nargs='*', default=[], help='dodatkowe zbiory testowe (np. --range-scale 1.5)')
    p.add_argument('--encoder', default='cnn_m', help='preset z models.PRESETS')
    p.add_argument('--alpha', type=float, default=0.0, help='0 = supervised, 1 = physics-informed')
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--n-train', type=int, default=None, help='liczba próbek treningowych (oś złożoności danych)')
    p.add_argument('--n-test', type=int, default=300)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--head-margin', type=float, default=0.1, help='o ile wyjście może wyjść poza zakres treningowy')
    p.add_argument('--kbt-start', type=float, default=None,
                   help='curriculum temperatury w dekoderze: od kbt-start do 0.01 w 1. połowie epok')
    p.add_argument('--chunk', type=int, default=None, help='pikseli na raz w dekoderze (pamięć)')
    p.add_argument('--threads', type=int, default=None)
    p.add_argument('--no-final-maps', action='store_true', help='nie licz rekonstrukcji map w ocenie końcowej')
    p.add_argument('--outdir', default='runs')
    p.add_argument('--name', default=None)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    torch.manual_seed(a.seed)
    threads = a.threads or int(os.environ.get('SLURM_CPUS_PER_TASK', 0)) or None
    if threads:
        torch.set_num_threads(threads)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_loader, test_loader, extra, info = make_loaders(
        a.data, a.n_train, a.n_test, a.batch, a.seed, a.ood_data)
    N, grid = info['N'], info['grid']
    name = a.name or f'N{N}_{a.encoder}_a{a.alpha:g}_n{info["n_train"]}_s{a.seed}'
    out = Path(a.outdir) / name
    out.mkdir(parents=True, exist_ok=True)

    lo, hi, names = param_ranges(N)
    encoder = build_encoder(a.encoder, lo, hi, img_size=grid, margin=a.head_margin).to(device)
    decoder = MasterEquationDecoder(N, grid=grid, chunk=a.chunk).to(device)
    model = PDModel(encoder, decoder, info['i_scale'])
    n_w = utils_nn.count_parameters(model.encoder)

    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[a.epochs // 3, 2 * a.epochs // 3])
    kbt_schedule = None
    if a.kbt_start:
        k0, k1, half = a.kbt_start, CONSTANTS['kBT'], max(1, a.epochs // 2)
        kbt_schedule = lambda ep: k1 if ep > half else k0 * (k1 / k0) ** ((ep - 1) / half)  # noqa: E731

    config = dict(vars(a), **info, name=name, n_weights=n_w, param_names=names, device=str(device),
                  threads=torch.get_num_threads(), provenance=provenance())
    (out / 'config.json').write_text(json.dumps(config, indent=1))
    print(f'{name}: N={N}, {info["n_train"]} train / {info["n_test"]} test, encoder {a.encoder} '
          f'({n_w:,} wag), alpha={a.alpha}, device={device}, threads={torch.get_num_threads()}', flush=True)

    run = MixedExperiments(device, model, train_loader, test_loader, optimizer, scheduler,
                           a.alpha, lo, hi, out, kbt_schedule)
    t0 = time.time()
    train_loss, val_loss = run.run_training(a.epochs)
    train_time = time.time() - t0
    utils_nn.plot_loss(train_loss, val_loss, title=name, path=str(out))

    model.decoder.kBT = CONSTANTS['kBT']
    decode = not a.no_final_maps
    metrics = dict(config=config, train_time_s=round(train_time, 1))
    metrics['test'], th, th_hat, ex = run.evaluate(test_loader, decode)
    np.savez_compressed(out / 'predictions.npz', theta=th, theta_hat=th_hat, names=names)
    if ex is not None:
        plot_recon(ex, out / 'recon.png')
    for i, (path, loader) in enumerate(extra.items()):
        metrics[f'ood{i}'], th, th_hat, _ = run.evaluate(loader, decode)
        metrics[f'ood{i}']['data'] = path
        np.savez_compressed(out / f'predictions_ood{i}.npz', theta=th, theta_hat=th_hat)
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=1))
    torch.save(model.encoder.state_dict(), out / 'encoder.pt')
    print(json.dumps({k: v for k, v in metrics.items() if k != 'config'}, indent=1))


if __name__ == '__main__':
    main()
