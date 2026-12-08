#!/usr/bin/env python3
"""Generate spinful Hubbard transport galleries for DQD, triangle and square.
Dependencies: numpy scipy matplotlib. Energies in meV, current in nA.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import csv
import argparse
from dataclasses import dataclass
from pathlib import Path
import time
from multiprocessing import Pool
import numpy as np
from scipy.linalg import eigh
from scipy.special import expit
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import spsolve, lsqr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from qd_common import (CURRENT_NA_PER_RATE, GATE_RANGE, GEOMETRIES, gate_matrix,
                       offsets_from_delta, param_names, param_ranges)

@dataclass
class Config:
    N: int = 2
    U: float = 1.0
    U_nn: float = 0.25
    t: float = 0.05
    EZ: float = 0.12
    gamma_left: float = 0.003
    gamma_right: float = 0.003
    kBT: float = 0.01
    bias: float = 0.15


def default_gate_matrix(N):
    # N=2 exactly reproduces (epsL,epsR) axes of the reference script.
    x = np.linspace(0, 1, N)
    return np.stack((1-x, x), axis=1)


def _fermion_sign(state, orbital):
    return -1 if (state & ((1 << orbital)-1)).bit_count() % 2 else 1


class SpinfulChain:
    def __init__(self, cfg, leads=None):
        self.cfg = cfg
        self.leads = tuple(leads) if leads is not None else (0, cfg.N-1)
        self.N = N = cfg.N
        if N not in (2,3,4):
            raise ValueError('Supported N=2,3,4')
        self.dim = 4**N
        self.states = {}
        self.state_positions = {}
        for up in range(N+1):
            for dn in range(N+1):
                key = (up,dn)
                states = [s for s in range(self.dim)
                          if sum((s>>(2*i))&1 for i in range(N)) == up
                          and sum((s>>(2*i+1))&1 for i in range(N)) == dn]
                self.states[key] = states
                self.state_positions[key] = {s:i for i,s in enumerate(states)}
        self.keys = list(self.states)
        self.offsets = {}
        pos = 0
        for key in self.keys:
            self.offsets[key] = slice(pos, pos+len(self.states[key]))
            pos += len(self.states[key])
        self.diag_n = {}
        self.static_H = {}
        for key, states in self.states.items():
            m = len(states)
            n = np.array([[((s>>(2*i))&1)+((s>>(2*i+1))&1)
                           for i in range(N)] for s in states], dtype=float)
            self.diag_n[key] = n
            diag = cfg.U*np.sum(n==2,axis=1) + cfg.U_nn*np.sum(n[:,:-1]*n[:,1:],axis=1)
            diag += cfg.EZ/2*(key[0]-key[1])
            H = np.diag(diag)
            idx = self.state_positions[key]
            for col,s in enumerate(states):
                for i in range(N-1):
                    for spin in range(2):
                        a,b=2*i+spin,2*(i+1)+spin
                        for src,dst in ((a,b),(b,a)):
                            if (s>>src)&1 and not ((s>>dst)&1):
                                mid=s^(1<<src)
                                target=mid^(1<<dst)
                                H[idx[target],col] += cfg.t*_fermion_sign(s,src)*_fermion_sign(mid,dst)
            self.static_H[key] = H
        # Sparse annihilation operators between neighboring particle sectors.
        self.annihilation = {}
        for dot in self.leads:
            for spin in range(2):
                orb=2*dot+spin
                for key,states in self.states.items():
                    dest=(key[0]-(spin==0),key[1]-(spin==1))
                    if dest not in self.states: continue
                    D=np.zeros((len(self.states[dest]),len(states)))
                    dest_idx=self.state_positions[dest]
                    for j,s in enumerate(states):
                        if (s>>orb)&1:
                            D[dest_idx[s^(1<<orb)],j]=_fermion_sign(s,orb)
                    if np.any(D): self.annihilation[(dot,spin,key)]=(dest,D)

    def calculate(self, eps, *, return_diagnostics=False):
        cfg=self.cfg
        eps=np.asarray(eps,dtype=float)
        if eps.shape != (self.N,): raise ValueError('eps must have shape (N,)')
        energies=np.zeros(self.dim)
        vectors={}
        charges=np.zeros(self.dim)
        for key in self.keys:
            H=self.static_H[key]+np.diag(self.diag_n[key]@eps)
            e,v=eigh(H,check_finite=False)
            sl=self.offsets[key]
            energies[sl]=e
            charges[sl]=key[0]+key[1]
            vectors[key]=v
        ground=np.argmin(energies)
        charge=charges[ground] # N_total commutes with H; integer ground-state charge
        rates=np.zeros((self.dim,self.dim))
        signed_left=np.zeros_like(rates)
        signed_right=np.zeros_like(rates)
        for dot,gamma,mu,signed in ((self.leads[0],cfg.gamma_left,cfg.bias/2,signed_left),
                                    (self.leads[1],cfg.gamma_right,-cfg.bias/2,signed_right)):
            for spin in range(2):
                for key in self.keys:
                    entry=self.annihilation.get((dot,spin,key))
                    if entry is None: continue
                    dest,D=entry
                    a=self.offsets[dest]; b=self.offsets[key]
                    R=np.abs(vectors[dest].T @ D @ vectors[key])**2
                    # Removal: initial state in b, final in a.
                    delta=energies[a,None]-energies[None,b]
                    out=gamma*R*expit((-delta-mu)/cfg.kBT)
                    rates[a,b]+=out
                    signed[a,b]-=out
                    # Addition: reverse of removal.
                    inc=gamma*R.T*expit((delta.T+mu)/cfg.kBT)
                    rates[b,a]+=inc
                    signed[b,a]+=inc
        # Uniform infinitesimal restart resolves numerical non-uniqueness of
        # near-disconnected Markov sectors. This is a numerical regularization,
        # not an additional physical lead transition.
        Q=rates.copy()
        np.fill_diagonal(Q,-np.sum(rates,axis=0))
        eta=1e-12
        # Solve (eta*I-Q)p=eta/dim, with sum(p)=1.
        p=np.linalg.solve(eta*np.eye(self.dim)-Q,
                          np.full(self.dim,eta/self.dim))
        if np.min(p)<-1e-8 or not np.all(np.isfinite(p)):
            raise RuntimeError('Stationary solve failed')
        p=np.maximum(p,0);p/=p.sum()
        IL=CURRENT_NA_PER_RATE*np.sum(signed_left*p[None,:])
        IR=CURRENT_NA_PER_RATE*np.sum(signed_right*p[None,:])
        if return_diagnostics: return charge,0.5*(IL-IR),abs(IL+IR),p
        return charge,0.5*(IL-IR),abs(IL+IR)

    def map(self, v1, v2, offsets=None, A=None, verbose=True):
        v1=np.asarray(v1);v2=np.asarray(v2)
        if offsets is None: offsets=np.zeros(self.N)
        if A is None: A=default_gate_matrix(self.N)
        A=np.asarray(A)
        if A.shape != (self.N,2): raise ValueError('A must have shape (N,2)')
        charge=np.empty((len(v2),len(v1)))
        current=np.empty_like(charge)
        mismatch=np.empty_like(charge)
        for row,y in enumerate(v2):
            if verbose: print(f'N={self.N} row {row+1}/{len(v2)}',flush=True)
            for col,x in enumerate(v1):
                eps=np.asarray(offsets)+A@np.array([x,y])
                charge[row,col],current[row,col],mismatch[row,col]=self.calculate(eps)
        return dict(charge=charge,current_nA=current,mismatch_nA=mismatch,
                    v1=v1,v2=v2,offsets=np.asarray(offsets),gate_matrix=A)


# GEOMETRIES (indeksy kropek od 0) w qd_common.py.

class QuantumDots(SpinfulChain):
    def __init__(self, N, t, u, bias=.15):
        edges, diagonals, leads = GEOMETRIES[N]
        super().__init__(Config(N=N, U_nn=0., t=0., bias=bias), leads=leads)
        for key, states in self.states.items():
            n = self.diag_n[key]
            H = self.static_H[key] + np.diag(sum(val*n[:,i]*n[:,j]
                for (i,j),val in zip(edges+diagonals,u)))
            idx = self.state_positions[key]
            for col,s in enumerate(states):
                for (i,j),val in zip(edges,t):
                    for spin in (0,1):
                        a,b = 2*i+spin,2*j+spin
                        for src,dst in ((a,b),(b,a)):
                            if (s>>src)&1 and not (s>>dst)&1:
                                mid = s^(1<<src)
                                H[idx[mid^(1<<dst)],col] += val*_fermion_sign(s,src)*_fermion_sign(mid,dst)
            assert np.allclose(H,H.T)
            self.static_H[key] = H

def draw_parameters(N,rng,range_scale=1.0):
    """theta ~ U(lo, hi) z qd_common.param_ranges; kolejność losowań dla N=2 jak w pierwszej wersji."""
    edges, diagonals, leads = GEOMETRIES[N]
    lo, hi = param_ranges(N, range_scale)
    p = rng.uniform(lo, hi)
    d, t, u = p[:N], p[N:N+len(edges)], p[N+len(edges):]
    return t,u,gate_matrix(N),offsets_from_delta(d,N),p,param_names(N)

def gallery(arr,v,N,out,kind):
    cols=min(5,len(arr)); rows=(len(arr)+cols-1)//cols
    fig,axes=plt.subplots(rows,cols,figsize=(3.1*cols,3.1*rows),squeeze=False,layout='constrained')
    current=kind=='current'; vmax=max(float(np.max(arr)),1e-12) if current else 2*N
    for k,ax in enumerate(axes.flat):
        if k>=len(arr): ax.axis('off'); continue
        im=ax.imshow(arr[k],origin='lower',extent=[v[0],v[-1],v[0],v[-1]],vmin=0,vmax=vmax,cmap='inferno' if current else 'viridis',interpolation='nearest')
        ax.set(title=f'#{k+1:02d}',xlabel='V1 [meV]',ylabel='V2 [meV]')
    fig.colorbar(im,ax=list(axes.flat),label='Current [nA]' if current else 'Ground-state charge')
    fig.suptitle(f'N={N} | '+('Sequential current' if current else 'Equilibrium charge'))
    fig.savefig(out/f'{kind}_gallery.png',dpi=150); plt.close(fig)

def _compute(job):
    N,t,u,A,offsets,v,bias=job
    start=time.perf_counter()
    data=QuantumDots(N,t,u,bias).map(v,v,offsets,A,verbose=False)
    return data,time.perf_counter()-start

def generate(N,grid,samples,seed,bias,outdir,workers=1,range_scale=1.0,gallery_size=10,sample_files=True):
    out=Path(outdir)/f'N{N}'; out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(np.random.SeedSequence([seed,N])); v=np.linspace(*GATE_RANGE,grid)
    draws=[draw_parameters(N,rng,range_scale) for _ in range(samples)]  # losowanie zawsze sekwencyjne
    names=draws[0][5]; A=draws[0][2]
    jobs=[(N,t,u,A_,off,v,bias) for t,u,A_,off,p,_ in draws]
    maps=[]; charges=[]; errors=[]; rows=[]; t0=time.perf_counter()
    pool=Pool(workers) if workers>1 else None
    results=pool.imap(_compute,jobs) if pool else map(_compute,jobs)
    for k,(data,dt) in enumerate(results):
        p=draws[k][4]
        maps.append(data['current_nA']); charges.append(data['charge']); errors.append(data['mismatch_nA'])
        row=dict(sample=k,**dict(zip(names,p)),peak_nA=float(np.max(maps[-1])),max_mismatch_nA=float(np.max(errors[-1])))
        rows.append(row)
        if sample_files: np.savez_compressed(out/f'sample_{k:02d}.npz',**data,theta=p,parameter_names=names,bias=bias)
        if k<10 or (k+1)%max(1,samples//20)==0 or k+1==samples:
            print(f'N={N} {k+1}/{samples}: peak={row["peak_nA"]:.4f} nA, mismatch={row["max_mismatch_nA"]:.2e}, '
                  f'{dt:.1f}s/mapa, razem {time.perf_counter()-t0:.0f}s',flush=True)
    if pool: pool.close(); pool.join()
    lo,hi=param_ranges(N,range_scale)
    np.savez_compressed(out/'dataset.npz',current_nA=np.array(maps),charge=np.array(charges),theta=np.array([d[4] for d in draws]),
                        parameter_names=names,v1=v,v2=v,gate_matrix=A,offsets=np.array([d[3] for d in draws]),
                        mismatch_nA=np.array(errors),bias=bias,lead_dots=np.array(GEOMETRIES[N][2])+1,U=1.,EZ=.12,kBT=.01,
                        gamma_left=.003,gamma_right=.003,N=N,seed=seed,range_scale=range_scale,theta_lo=lo,theta_hi=hi)
    with (out/'parameters.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    g=max(1,min(gallery_size,samples))
    gallery(maps[:g],v,N,out,'current'); gallery(charges[:g],v,N,out,'charge')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--N',nargs='+',type=int,choices=[2,3,4],default=[2,3,4]); p.add_argument('--samples',type=int,default=10)
    p.add_argument('--grid',type=int,default=64); p.add_argument('--seed',type=int,default=42); p.add_argument('--bias',type=float,default=.15); p.add_argument('--outdir',default='qd_galleries')
    p.add_argument('--workers',type=int,default=int(os.environ.get('SLURM_CPUS_PER_TASK',1)),help='procesy równoległe (domyślnie SLURM_CPUS_PER_TASK)')
    p.add_argument('--range-scale',type=float,default=1.0,help='poszerzenie zakresów theta (np. 1.5 = zbiór OOD)')
    p.add_argument('--gallery',type=int,default=10,help='ile map w galeriach PNG')
    p.add_argument('--no-sample-files',action='store_true',help='bez sample_XX.npz (tylko dataset.npz)')
    a=p.parse_args()
    if a.samples<1 or a.grid<2: p.error('samples >= 1 and grid >= 2 required')
    for N in sorted(set(a.N)): generate(N,a.grid,a.samples,a.seed,a.bias,a.outdir,a.workers,a.range_scale,a.gallery,not a.no_sample_files)

if __name__=='__main__': main()
