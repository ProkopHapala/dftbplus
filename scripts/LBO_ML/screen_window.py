#!/usr/bin/env python3
"""Window for the strength c of the bond screening (E24), from charge space only. chi = response of the kernel, chi_b = c x bond Laplacian; one step multiplies charge errors by
T = 1 - (1 - chi (1/gamma + chi_b)^-1)(1 + chi gamma)  (assumes that the kernel is exact at frozen charges). Stable if all |T| < 1. g = largest eigenvalue of chi gamma: without screening T = -g.
Run: python3 screen_window.py <model file> <config>"""
import sys
import numpy as np, torch
import torch_dftb as D, lo_torch as L, stencil as S
from stability_test import load
from screen_test import Screen
dev, f8 = 'cuda', torch.float64

if __name__ == '__main__':
    base, M = load(sys.argv[1], dict(q.split('=') for q in sys.argv[2].split(','))); sk = D.SKTables(dev, f8); cs = (0.0765, 0.12, 0.16, 0.2, 0.25, 0.35, 0.5, 1.0); print('g; then lowest / highest T for c = ' + ' '.join(map(str, cs)))
    for c in S.test_cases():
        if c['kind'] != 'random': continue
        b = D.Batch(sk, c['z'], c['x']); o = torch.ones(1, c['C'].shape[2], dtype=f8, device=dev); g = b.gam[0]; I = torch.eye(b.N, dtype=f8, device=dev)
        with torch.no_grad(): s = L.evaluate(b, c['C'], o, exact='newton'); X = Screen(M).chi(b, c['C'], dict(s, Res=s['Res'] @ s['Z']), c['mask'].to(f8))
        ev = lambda A: torch.linalg.eigvals(A.cpu()).real; A = ((b.r[0] < 1.9) & (I == 0)).to(f8); Lp = torch.diag(A.sum(1)) - A; out = []
        for k in cs: t = ev(I - (I - X @ torch.linalg.solve(I + g @ (k * Lp), g)) @ (I + X @ g)); out.append(f'{float(t.min()):+.2f}/{float(t.max()):+.2f}')
        print(f"{c['name']:20s} {b.N:4d} atoms gap {c['gap']:.1f}  g = {float(ev(X @ g).max()):.2f}   " + '  '.join(out), flush=True)
