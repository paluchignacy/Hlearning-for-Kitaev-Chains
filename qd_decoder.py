"""Różniczkowalny physics-decoder: theta -> mapa prądu I(V1, V2) z równania master.

Ta sama fizyka co QuantumDots w generate_qd_galleries.py, przepisana na PyTorch:
  1. eps = offsets(delta) + A V                       dla każdego piksela
  2. H w każdym sektorze (N_up, N_down): U, Zeeman, eps, U_ij, t_ij
  3. diagonalizacja (eigh z poszerzonym gradientem, odporna na degeneracje)
  4. elementy macierzowe |<j|d|i>|^2 dla kropek przy elektrodach
  5. szybkości z reguły Fermiego (sigmoid), mu_L = +bias/2, mu_R = -bias/2
  6. stan stacjonarny: (eta I - Q) P = eta/D  (jak w generatorze)
  7. prąd I = (I_L - I_R)/2 w nA

Wejście: theta (B, n_params). Wyjście: mapa (B, grid, grid), wiersze = V2, kolumny = V1.
Obliczenia w float64.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from qd_common import CONSTANTS, CURRENT_NA_PER_RATE, GATE_RANGE, GEOMETRIES, gate_matrix


def _sign(state, orb):
    return -1.0 if bin(state & ((1 << orb) - 1)).count('1') % 2 else 1.0


class SafeEigh(torch.autograd.Function):
    """eigh z gradientem F_ij = d/(d^2 + b^2) zamiast 1/d (d = l_j - l_i): skończony przy degeneracjach."""

    @staticmethod
    def forward(ctx, A, broadening):
        L, V = torch.linalg.eigh(A)
        ctx.save_for_backward(L, V)
        ctx.broadening = broadening
        return L, V

    @staticmethod
    def backward(ctx, gL, gV):
        L, V = ctx.saved_tensors
        Vt = V.transpose(-1, -2)
        inner = torch.zeros_like(V)
        if gV is not None:
            d = L[..., None, :] - L[..., :, None]
            inner = inner + d / (d ** 2 + ctx.broadening ** 2) * (Vt @ gV)
        if gL is not None:
            inner = inner + torch.diag_embed(gL)
        gA = V @ inner @ Vt
        return 0.5 * (gA + gA.transpose(-1, -2)), None


class MasterEquationDecoder(nn.Module):
    """Physics decoder bez wag uczonych. kBT można zmieniać w trakcie treningu (curriculum)."""

    def __init__(self, N, grid=64, kBT=None, bias=None, chunk=None, use_checkpoint=None,
                 eig_broadening=1e-6, eta=1e-12):
        super().__init__()
        c = CONSTANTS
        self.N, self.grid = N, grid
        self.kBT = c['kBT'] if kBT is None else kBT
        self.bias = c['bias'] if bias is None else bias
        self.gamma = c['gamma']
        self.eig_broadening, self.eta = eig_broadening, eta
        edges, diagonals, leads = GEOMETRIES[N]
        self.edges, self.pairs, self.leads = edges, edges + diagonals, leads
        self.n_edges = len(edges)
        dim = 4 ** N
        self.dim = dim

        # Sektory (N_up, N_down); bit 2i = kropka i spin up, bit 2i+1 = spin down.
        keys, states = [], []
        for up in range(N + 1):
            for dn in range(N + 1):
                st = [s for s in range(dim)
                      if sum((s >> (2 * i)) & 1 for i in range(N)) == up
                      and sum((s >> (2 * i + 1)) & 1 for i in range(N)) == dn]
                keys.append((up, dn))
                states.append(st)
        self.keys = keys
        key_index = {k: i for i, k in enumerate(keys)}
        self.slices, pos = [], 0
        for st in states:
            self.slices.append(slice(pos, pos + len(st)))
            pos += len(st)

        f64 = dict(dtype=torch.float64)
        self._occ, self._base, self._pair, self._hop = [], [], [], []
        for (up, dn), st in zip(keys, states):
            m = len(st)
            idx = {s: i for i, s in enumerate(st)}
            n = np.array([[((s >> (2 * i)) & 1) + ((s >> (2 * i + 1)) & 1) for i in range(N)]
                          for s in st], dtype=float)
            base = c['U'] * np.sum(n == 2, axis=1) + c['EZ'] / 2 * (up - dn)
            pair = np.stack([n[:, i] * n[:, j] for i, j in self.pairs], axis=1)
            hop = np.zeros((len(edges), m, m))
            for e, (i, j) in enumerate(edges):
                for col, s in enumerate(st):
                    for spin in (0, 1):
                        a, b = 2 * i + spin, 2 * j + spin
                        for src, dst in ((a, b), (b, a)):
                            if (s >> src) & 1 and not (s >> dst) & 1:
                                mid = s ^ (1 << src)
                                hop[e, idx[mid ^ (1 << dst)], col] += _sign(s, src) * _sign(mid, dst)
            self._occ.append(torch.tensor(n, **f64))
            self._base.append(torch.tensor(base, **f64))
            self._pair.append(torch.tensor(pair, **f64))
            self._hop.append(torch.tensor(hop, **f64))

        # Operatory anihilacji d_{kropka,spin}: sektor k -> sektor dest (tylko kropki przy elektrodach).
        self._annih = []  # (lead 0/1, k, dest, D)
        for lead, dot in enumerate(leads):
            for spin in (0, 1):
                orb = 2 * dot + spin
                for k, (up, dn) in enumerate(keys):
                    dest = (up - (spin == 0), dn - (spin == 1))
                    if dest not in key_index:
                        continue
                    di = key_index[dest]
                    dest_idx = {s: i for i, s in enumerate(states[di])}
                    D = np.zeros((len(states[di]), len(states[k])))
                    for col, s in enumerate(states[k]):
                        if (s >> orb) & 1:
                            D[dest_idx[s ^ (1 << orb)], col] = _sign(s, orb)
                    if D.any():
                        self._annih.append((lead, k, di, torch.tensor(D, **f64)))

        v = torch.linspace(*GATE_RANGE, grid, **f64)
        V1, V2 = torch.meshgrid(v, v, indexing='xy')  # [wiersz = V2, kolumna = V1]
        gates = torch.stack([V1.reshape(-1), V2.reshape(-1)], dim=1)
        self.register_buffer('gate_eps', gates @ torch.tensor(gate_matrix(N), **f64).T)  # (P, N)
        nonlead = torch.ones(N, **f64)
        nonlead[list(leads)] = 0
        self.register_buffer('nonlead', nonlead)

        P = grid * grid
        self.chunk = chunk or max(16, min(P, P * 256 // dim ** 2))
        self.use_checkpoint = (self.chunk < P) if use_checkpoint is None else use_checkpoint
        self._device = torch.device('cpu')

    def _move(self, device):
        if device != self._device:
            mv = lambda xs: [x.to(device) for x in xs]
            self._occ, self._base, self._pair, self._hop = map(mv, (self._occ, self._base, self._pair, self._hop))
            self._annih = [(l, k, d, D.to(device)) for l, k, d, D in self._annih]
            self._device = device

    def split_theta(self, theta):
        N, E = self.N, self.n_edges
        d, t, u = theta[:, :N], theta[:, N:N + E], theta[:, N + E:]
        offsets = d + self.nonlead * d[:, list(self.leads)].mean(-1, keepdim=True)
        return offsets, t, u

    def forward(self, theta):
        out_dtype = theta.dtype
        theta = theta.to(torch.float64)
        self._move(theta.device)
        offsets, t, u = self.split_theta(theta)
        parts = []
        for start in range(0, self.gate_eps.shape[0], self.chunk):
            g = self.gate_eps[start:start + self.chunk]
            if self.use_checkpoint and torch.is_grad_enabled():
                parts.append(checkpoint(self._current, offsets, t, u, g, use_reentrant=False))
            else:
                parts.append(self._current(offsets, t, u, g))
        I = torch.cat(parts, dim=1)
        return I.view(-1, self.grid, self.grid).to(out_dtype)

    def _current(self, offsets, t, u, gate_eps):
        eps = offsets[:, None, :] + gate_eps[None]  # (B, p, N)
        B, p = eps.shape[:2]
        E, Vs = [], []
        for occ, base, pair, hop in zip(self._occ, self._base, self._pair, self._hop):
            diag = base + eps @ occ.T + (u @ pair.T)[:, None, :]
            H = torch.diag_embed(diag)
            if self.n_edges:
                H = H + torch.einsum('be,emn->bmn', t, hop)[:, None]
            e, vec = SafeEigh.apply(H, self.eig_broadening)
            E.append(e)
            Vs.append(vec)

        rates = eps.new_zeros(B, p, self.dim, self.dim)
        blocks = []
        kT, mus = self.kBT, (self.bias / 2, -self.bias / 2)
        for lead, k, di, D in self._annih:
            a, b = self.slices[di], self.slices[k]
            amp = Vs[di].transpose(-1, -2) @ D @ Vs[k]  # <dest|d|k>
            R = amp ** 2
            delta = E[di][..., :, None] - E[k][..., None, :]  # E_dest - E_k
            mu = mus[lead]
            out = self.gamma * R * torch.sigmoid((-delta - mu) / kT)  # elektron ucieka: k -> dest
            inc = self.gamma * R.transpose(-1, -2) * torch.sigmoid((delta.transpose(-1, -2) + mu) / kT)  # wchodzi: dest -> k
            rates[..., a, b] += out
            rates[..., b, a] += inc
            blocks.append((lead, a, b, out, inc))

        Q = rates - torch.diag_embed(rates.sum(-2))
        eye = torch.eye(self.dim, dtype=Q.dtype, device=Q.device)
        rhs = Q.new_full((B, p, self.dim, 1), self.eta / self.dim)
        P = torch.linalg.solve(self.eta * eye - Q, rhs).squeeze(-1)
        P = P.clamp_min(0)
        P = P / P.sum(-1, keepdim=True)

        I_lead = [0.0, 0.0]
        for lead, a, b, out, inc in blocks:
            I_lead[lead] = (I_lead[lead]
                            + (inc * P[..., a][..., None, :]).sum((-1, -2))
                            - (out * P[..., b][..., None, :]).sum((-1, -2)))
        return CURRENT_NA_PER_RATE * 0.5 * (I_lead[0] - I_lead[1])  # (B, p)
