#!/usr/bin/env python3
"""Is the bond picture of the charge response physics or an artefact of the local kernel (E31; second review §3.1)?  Exact response of the atomic charges to atomic potentials at fixed Hamiltonian, by perturbation theory over all occupied and virtual orbitals:
chi_ab = 4 sum_(i occ, j virt) t_a t_b / (e_j - e_i),  t_a = 1/2 sum_(mu in a) [C_mu,i (SC)_mu,j + C_mu,j (SC)_mu,i];  compared with the response J M J^t of the learned kernel. Checked against a finite difference.
Run: python3 chi_exact.py"""
import time
import numpy as np, torch
import torch_dftb as D, lo_torch as L, stencil as S
from stability_test import load
from screen_test import Screen
from screen_cheap import MODEL
from chain_test import polyene
dev, f8 = 'cuda', torch.float64


def exact_chi(b, dq):
    H = b.hscc(dq)[0][0]; Sm = b.S[0]; Li = torch.linalg.inv(torch.linalg.cholesky(Sm)); no = int(b.nocc[0]); f = lambda H: (lambda e, U: (e, Li.T @ U))(*torch.linalg.eigh(Li @ H @ Li.T)); e, U = f(H); ok = e < 55; SU = Sm @ U; at = lambda M: M.reshape(b.N, 4, *M.shape[1:]).sum(1); t = at(0.5 * (U[:, :no, None] * SU[:, None, ok][:, :, no:] + SU[:, :no, None] * U[:, None, ok][:, :, no:])); w = 1 / (e[ok][no:][None] - e[:no, None]); return 4 * torch.einsum('aij,bij,ij->ab', t, t, w), f, H, Sm, at, no


def facts(X, b):
    r = b.r[0]; off = ~torch.eye(b.N, dtype=torch.bool, device=dev); w = X.abs(); A = (off & (r < 1.9)).to(f8); Lp = torch.diag(A.sum(1)) - A; c = float((X * Lp).sum() / (Lp * Lp).sum()); return [float(w[off & (r < R)].sum() / w[off].sum()) for R in (1.9, 3.0, 4.0, 6.0)] + [c, 1 - float((X - c * Lp).pow(2).sum() / X.pow(2).sum()), float(torch.linalg.eigvals((X @ b.gam[0]).cpu()).real.max())]


if __name__ == '__main__':
    base, M = load(*MODEL); sk = D.SKTables(dev, f8); t0 = time.time(); fmt = lambda v: ' '.join(f'{q:.2f}' for q in v[:4]) + f'  c {v[4]:.3f}  bond model explains {v[5] * 100:3.0f} %  g {v[6]:.2f}'; print('share of the off-diagonal response within 1.9 / 3 / 4 / 6 Å:   exact   |   learned kernel   | relative difference of the two')
    for n, c in enumerate(q for q in S.test_cases() if q['kind'] == 'random' and (not q['big'] or q['name'] in ('ribbon6_N', 'helicene', 'polyacetylene_N'))):
        b = D.Batch(sk, c['z'], c['x']); b.exact(); o = torch.ones(1, c['C'].shape[2], dtype=f8, device=dev)
        with torch.no_grad(): s = L.evaluate(b, c['C'], o, exact='newton'); X, f, H, Sm, at, no = exact_chi(b, s['dq']); Xm = Screen(M).chi(b, c['C'], dict(s, Res=s['Res'] @ s['Z']), c['mask'].to(f8))
        if n == 0:
            v = torch.zeros(4 * b.N, dtype=f8, device=dev); v[4:8] = 1e-4; q = [at((2 * (U := f(H + sg * 0.5 * Sm * (v[:, None] + v[None]))[1])[:, :no] * (Sm @ U)[:, :no]).sum(1)) for sg in (1, -1)]; assert float((-(q[0] - q[1]) / 2e-4 - X[:, 1]).abs().max()) < 1e-4, 'perturbation theory against finite difference'
        print(f"{c['name']:20s} gap {c['gap']:.1f}  {fmt(facts(X, b))}  |  {fmt(facts(Xm, b))}  |  {float((X - Xm).norm() / X.norm()):.2f}", flush=True)
    for lab, d in (('strong', (1.34, 1.47)), ('weak', (1.38, 1.42))):
        for n in (6, 12, 24, 48): z, x = polyene(n, *d); b = D.Batch(sk, torch.tensor(z, device=dev)[None], torch.tensor(x, device=dev, dtype=f8)[None]); b.exact(); X = exact_chi(b, b.dq)[0]; print(f'polyene, {lab} alternation, n = {n:2d}, gap {float(b.gap[0]):.2f}: exact {fmt(facts(X, b))}', flush=True)
    print(f'{time.time() - t0:.0f} s')
