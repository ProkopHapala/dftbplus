#!/usr/bin/env python3
"""E48: neighbour lists and supports rebuilt on the way (LMO2.rebuild), on prescribed smooth paths. Every method sees the same geometries:
  fixed      lists that contain the whole path (known in advance), supports of the first geometry
  skin s     lists around the last rebuild + s Å; a rebuild when a pair that is not in the lists comes within its cutoff
Path: collective deformation that grows to AMPL Å (default 1.5, largest atom) and back, at most STEP (default 0.02) Å per geometry. Printed: force error against exact electrons (mean of the quarters, largest), rebuilds, time per geometry without and with rebuilds, sizes.
Run: python3 rebuild_test.py <molecule> [seed] [skins, e.g. 0.2,0.4,0.8]"""
import os, sys, time
os.environ.setdefault('OPENBLAS_NUM_THREADS', '8')
import numpy as np
from lmo_cl import LMO2, context, molecule, rms
EPS, AMPL, STEP = float(os.environ.get('EPS', 1e-5)), float(os.environ.get('AMPL', 1.5)), float(os.environ.get('STEP', 0.02))


def path(x, seed):
    g = np.random.default_rng(seed); y = (x - x.mean(0)) / np.ptp(x, axis=0).max(); D = y @ g.normal(size=(3, 3)) + np.einsum('na,nb,kab->nk', y, y, g.normal(size=(3, 3, 3))); D -= D.mean(0); D /= np.linalg.norm(D, axis=1).max(); n = int(np.pi * AMPL / STEP); return [x + AMPL * np.sin(np.pi * k / n) * D for k in range(n + 1)]


def run(s, P, check):
    """Forces at the geometries of check, time per geometry without rebuilds, sizes at the end."""
    t = time.time(); s.restart(P[0])
    while time.time() - t < 1.5: s.estep(); s.eval_forces(); s.q.finish()            # the GPU raises its clock only under load
    s.restart(P[0]); [(s.estep(), s.eval_forces()) for _ in range(6)]; n0, t0 = s.nre, s.tre; F, ms = {}, []
    for k, x in enumerate(P[1:], 1):
        s.q.finish(); r = s.tre; t = time.perf_counter(); s.move(x); s.estep(); s.eval_forces(); s.q.finish(); ms.append((time.perf_counter() - t - (s.tre - r)) * 1e3)
        if k in check: F[k] = s.F()
    return F, np.median(ms), s.nre - n0, (s.tre - t0) * 1e3 / len(ms), f'{s.kx.sum(1).mean():.0f} atoms per group, {s.nb / s.N:.0f} neighbours, pairs {s.ko.mean() * 100:.0f} %'


if __name__ == '__main__':
    name, seed = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1; skins = [float(v) for v in (sys.argv[3] if len(sys.argv) > 3 else '0.2,0.4,0.8').split(',')]; ctx, q = context(); m = molecule(name); P = path(m['x'], seed); every = max(1, len(P) // int(os.environ.get('NREF', 24))); ks = list(range(every, len(P), every)); R = LMO2(ctx, q, m, P, eps=EPS, push=(1.0, 0.0), rcut=float(os.environ.get('RCUT', 5.35))); ref = {}
    for k in ks: R.restart(P[k]); ref[k] = R.exact()[0]
    d = [np.linalg.norm(x[:, None] - x[None], axis=2) + 9 * np.eye(len(x)) for x in P[::10]]; print(f'{name}, {R.N} atoms, seed {seed}, {len(P)} geometries, deformation {AMPL} Å, eps {EPS:.0e}, shortest distance on the path {min(v.min() for v in d):.2f} Å, gap at the last reference {R.sn.gap:.2f} eV', flush=True)
    LMO2.leave = float(os.environ.get('LEAVE', LMO2.leave)); LMO2.cf, LMO2.adapt = float(os.environ.get('CF', LMO2.cf)), float(os.environ.get('ADAPT', LMO2.adapt))
    for lab, s in [('fixed', lambda: R)] + [(f'skin {v}', lambda v=v: LMO2(ctx, q, m, [P[0]], eps=EPS, push=(1.0, 0.0), skin=v)) for v in skins]:
        s = s(); F, ms, n, tr, note = run(s, P, ks); e = np.array([rms(F[k] - ref[k]) for k in ks]); print(f'  {lab:9s} ' + ' '.join(f'{v.mean():.4f}' for v in np.array_split(e, 4)) + f'  max {e.max():.4f}  {n:3d} rebuilds, {ms:.2f} + {tr:.2f} ms;  {note}', flush=True)
