#!/usr/bin/env python3
"""Force error as a function of the GEOMETRY STEP and of the number of electronic steps (E38), independent of any optimizer: all methods follow the same given paths. OpenCL f32 (lmo_cl.py), reference = exact electrons through the same force kernels.
delta = mean over the path of the largest atomic displacement per geometry [Å].
smooth: one fixed curve (4 random modes per atom, 0.03 Å rms per coordinate, plus a slow collective deformation of 0.15 Å), sampled with larger and larger steps, like a longer MD time step.   rough: independent random displacements, the history is useless.
Run: python3 step_size.py <molecule> <smooth|rough> <delta,delta,...> [measured geometries] [Newton iterations for the inverse overlap]      NZ1: Newton iterations at the later steps (1 fails after jumps of 0.1 Å); MIX=0: electronic steps of one geometry not mixed"""
import os, sys, time
import numpy as np
from lmo_cl import LMO, context, molecule, rms
WARM, AMP = 7, 0.02                                                     # AMP: amplitude of each random mode [Å]


def path(x0, kind, delta, n, seed=3):
    g = np.random.default_rng(seed); step = lambda X: np.mean([np.linalg.norm(b - a, axis=1).max() for a, b in zip(X[:-1], X[1:])])
    if kind == 'rough': X = [g.normal(size=x0.shape) for _ in range(n)]; c = delta / step(X); return [x0 + c * v for v in X]
    A, ph, w = g.normal(size=(4, *x0.shape)) * AMP, g.uniform(0, 2 * np.pi, (4, *x0.shape)), np.array([0.6, 0.8, 1.0, 1.2])[:, None, None]; y = (x0 - x0.mean(0)) / np.ptp(x0, axis=0).max(); D = y @ g.normal(size=(3, 3)) + np.einsum('na,nb,kab->nk', y, y, g.normal(size=(3, 3, 3))); D *= 7.5 * AMP / np.linalg.norm(D, axis=1).max()
    f = lambda h: [x0 + (A * np.sin(w * h * k + ph)).sum(0) + D * np.sin(0.3 * h * k) for k in range(n)]; lo, hi = 1e-3, 3.0
    for _ in range(40): h = np.sqrt(lo * hi); lo, hi = (h, hi) if step(f(h)) < delta else (lo, h)
    return f(h)


if __name__ == '__main__':
    name, kind, deltas = sys.argv[1], sys.argv[2], [float(v) for v in sys.argv[3].split(',')]; ng = int(sys.argv[4]) if len(sys.argv) > 4 else 16; nz = int(sys.argv[5]) if len(sys.argv) > 5 else 2; ctx, q = context(); m = molecule(name); NEL = (1, 2, 3, 5)
    for d in deltas:
        t0 = time.time(); xs = path(m['x'], kind, d, WARM + ng); s = LMO(ctx, q, m, xs); s.nz0 = nz; s.nz1 = int(os.environ.get('NZ1', 2)); s.depth = int(os.environ.get('MIX', 2)); ref = []
        for x in xs[WARM:]: s.restart(x); F, E = s.exact(); ref.append((F, E))
        print(f"{name} {s.N} atoms, {kind}, step {d} Å (rms {np.mean([rms(b - a) for a, b in zip(xs[:-1], xs[1:])]):.3f}), rms force {np.mean([rms(F) for F, _ in ref]):.2f} eV/Å, gap {s.sn.gap:.2f} eV | force error [eV/Å] mean (worst) for {NEL} electronic steps", flush=True)
        for lab, net, five in [v for v in (('14 numbers, last', False, False), ('14 numbers, five', False, True), ('learned, last', True, False), ('learned, five', True, True)) if kind == 'smooth' or not v[2]]:           # rough: the history is never used
            out = []
            for n in NEL:
                s.net, s.five = net, five; s.restart(xs[0]); [s.estep() for _ in range(6)]; e = []; s.used = 0
                for k, x in enumerate(xs[1:], 1):
                    s.move(x); [s.estep() for _ in range(n)]
                    if k >= WARM: e.append(rms(s.eval_forces().F() - ref[k - WARM][0]))
                out.append('  failed        ' if not np.isfinite(e).all() or max(e) > 5 else f'{np.mean(e):.5f} ({max(e):.4f})')
            print(f'   {lab:17s} ' + '  '.join(out) + (f'   history used {s.used}/{len(xs) - 1}' if five else ''), flush=True)
        print(f'   {time.time() - t0:.0f} s', flush=True); s = None
