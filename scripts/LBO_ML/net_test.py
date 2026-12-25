#!/usr/bin/env python3
"""Trained networks in the real OpenCL flow (LMO2, one step per geometry) on molecules never used in training (E45). Exact references once, same for all networks.
Run: python3 net_test.py <molecule> <eps> <smooth|rough|away> <delta> <geometries> <net.pt[@step length][d = damping of reversing steps][p<strength of the pull to the start orbitals>]> ...     prints mean force error of 9 geometries [eV/Å], worst one, geometry of failure, largest overlap"""
import os, sys
import numpy as np
from lmo_cl import LMO2, context, molecule, rms
from step_size import path
name, eps, kind, d, n = sys.argv[1], float(sys.argv[2]), sys.argv[3], float(sys.argv[4]), int(sys.argv[5]); ctx, q = context(); m = molecule(name); xs = path(m['x'], 'smooth' if kind == 'away' else kind, d, n); 
if kind == 'away':                                                       # as smooth, plus a steady collective deformation that ends 1 Å from the start and never returns
    g = np.random.default_rng(8); y = m['x'] - m['x'].mean(0); y /= np.ptp(y, axis=0).max(); D = y @ g.normal(size=(3, 3)) + np.einsum('na,nb,kab->nk', y, y, g.normal(size=(3, 3, 3))); D /= np.linalg.norm(D, axis=1).max(); xs = [x + D * k / (n - 1) for k, x in enumerate(xs)]
idx = sorted({int(v) for v in np.linspace(min(8, n - 1), n - 1, 9)}); ref = {}
for a in sys.argv[6:]:
    fn, st = (a.split('@') + ['1'])[:2]; st, pu = (st.split('p') + ['0'])[:2]; os.environ['LMO_NET'] = fn; s = LMO2(ctx, q, m, xs, eps=eps, push=(1.0, 0.0), step=float(st.strip('d') or 1)); s.shove = 1; s.pull = float(pu); s.damp = 'd' in st; e, R, end = [], 0, ''
    if not ref:
        for k in idx: s.restart(xs[k]); ref[k] = s.exact()[0]
    s.restart(xs[0]); [(s.estep(), s.eval_forces()) for _ in range(6)]
    for k, x in enumerate(xs[1:], 1):
        s.move(x); s.estep(); s.eval_forces()
        if k % 10 == 0 or k in idx:
            r = abs(s.get('r', (s.no, 16))).max(); R = max(R, r)
            if not np.isfinite(r) or r > 0.5: end = f'FAILED at {k}'; break
        if k in ref: e.append(rms(s.F() - ref[k]))
    print(f'{name:18s} {eps:.0e} {kind} {d} Å {n:4d}  {a:26s} mean {np.mean(e) if e else np.nan:.4f}  worst {max(e) if e else np.nan:.4f}  overlap {R:.3f} {end}' + (f'  shortened now: {(s.get("dm", (s.nx, 4)) < 0.95).mean() * 100:.1f} %' if s.damp else ''), flush=True); s = None
