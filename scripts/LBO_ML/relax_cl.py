#!/usr/bin/env python3
"""E47: real relaxation in OpenCL with ONE electronic step per geometry (LMO2). L-BFGS without line search (moves up to STEP, default 0.1 Å) on our own forces; the path is not known in advance (neighbour lists with a skin).
Start: smooth collective deformation AMPL Å (default 0.3) + noise 0.03 Å (largest displacements). The final force is checked with exact electrons at the last geometry.
Then the recorded path is replayed: force error of every method on the same geometries, the shadow code included (20 copies of the first geometry in front for its history).
Run: python3 relax_cl.py <molecule> <force limit eV/Å> <max geometries> <seed> [replay] [exact]     environment: STEP, AMPL, EPS, SKIN [Å], ONLY="E48" (names from VAR), START=lewis (no diagonalization, E49)"""
import os, sys, time
os.environ.setdefault('OPENBLAS_NUM_THREADS', '8')
import numpy as np
from lmo_cl import LMO2, context, molecule, rms
EPS, STEP = float(os.environ.get('EPS', 1e-5)), float(os.environ.get('STEP', 0.1)); VAR = {'E45 (pull only)': dict(tail=0.0, jump=False, adapt=0.0), 'E46': dict(adapt=0.0), 'E48': {}, 'E48, 2 steps': dict(n=2)}
VAR = {k: v for k, v in VAR.items() if k in os.environ.get('ONLY', k).split(';')}
big = lambda f: float(np.linalg.norm(f, axis=1).max())


def lbfgs(force, x, ftol, nmax, k0=70.0, step=0.1, mem=30):
    """As lbfgs() in history_test.py, in numpy. Returns path, largest force of every geometry, converged."""
    H, xs, fm, f = [], [x], [], force(x)
    while True:
        fm.append(big(f))
        if not np.isfinite(fm[-1]) or fm[-1] < ftol or len(xs) > nmax: return xs, fm, fm[-1] < ftol
        q, al = -f, []
        for s, y, r in reversed(H): a = r * (s * q).sum(); al.append(a); q = q - a * y
        q = q / k0
        for (s, y, r), a in zip(H, reversed(al)): q = q + s * (a - r * (y * q).sum())
        d = -q; d = d * min(1.0, step / big(d)); x = x + d; fn = force(x); y = f - fn; sy = (d * y).sum(); f = fn; xs.append(x)
        if sy > 1e-4 * np.linalg.norm(d) * np.linalg.norm(y): H = (H + [(d, y, 1 / sy)])[-mem:]


def start(x, seed, ampl):
    g = np.random.default_rng(seed); y = (x - x.mean(0)) / np.ptp(x, axis=0).max(); D = y @ g.normal(size=(3, 3)) + np.einsum('na,nb,kab->nk', y, y, g.normal(size=(3, 3, 3))); D -= D.mean(0); r = g.normal(size=x.shape); return x + ampl * D / big(D) + 0.03 * r / big(r)


class Ours:
    """Forces of one method, geometry after geometry."""
    def __init__(self, s, n=1, **o): self.s, self.n, self.ms = s, n, []; [setattr(s, k, v) for k, v in dict(dict(shove=1, pull=0.01, tail=0.35, jump=True, cf=0.6, adapt=0.1), **o).items()]; self.x0 = None
    def __call__(self, x):
        s = self.s
        if self.x0 is None: self.x0 = x; s.restart(x); [(s.estep(), s.eval_forces()) for _ in range(6 if s.start == 'exact' else 1)]; self.used = 0; return s.F()
        s.q.finish(); t = time.perf_counter(); s.move(x); [s.estep() for _ in range(self.n)]; s.eval_forces(); F = s.F(); self.used = s.used; self.ms.append((time.perf_counter() - t) * 1e3); return F


if __name__ == '__main__':
    name, ftol, nmax, seed, opt = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:]; ctx, q = context(); m = molecule(name); x0 = start(m['x'], seed, float(os.environ.get('AMPL', 0.3)))
    s = LMO2(ctx, q, m, [x0], eps=EPS, push=(1.0, 0.0), skin=float(os.environ.get('SKIN', 0.4)), start=os.environ.get('START', 'exact')); exact = lambda x: (s.restart(x), s.exact())[1]
    f0 = big(exact(x0)[0])
    print(f'{name}, {s.N} atoms, seed {seed}, L-BFGS to {ftol} eV/Å, eps {EPS:.0e}, skin {s.skin}, orbitals at the start: {s.start}' + (f' ({s.tcold:.2f} s)' if s.start == 'lewis' else '') + f'; start: gap {s.sn.gap:.2f} eV, largest force {f0:.2f}', flush=True); keep = None
    for lab, o in (([('exact electrons', None)] if 'exact' in opt else []) + list(VAR.items())):
        n0, t0 = s.nre, s.tre; f = (lambda x: exact(x)[0]) if o is None else Ours(s, **o); xs, fm, ok = lbfgs(f, x0, ftol, nmax, step=STEP); F, E = exact(xs[-1]) if np.isfinite(fm[-1]) else (np.full_like(x0, np.nan), np.nan)
        print(f'  {lab:16s} {len(xs) - 1:4d} geometries {"converged" if ok else "NOT converged"}, own largest force {fm[-1]:.4f}, TRUE {big(F):.4f}, energy {E:.4f} eV, moved {big(xs[-1] - x0):.2f} Å' + ('' if o is None else f', five frames used {f.used} times, {np.median(f.ms):.2f} ms, {s.nre - n0} rebuilds {1e3 * (s.tre - t0):.0f} ms'), flush=True)
        if lab == 'E48': keep = xs
    if 'replay' in opt:
        from shadow_compare import shadow
        P = [x0] * 20 + keep; ref = [exact(x)[0] for x in keep]; k = np.arange(1, len(keep)); third = np.array_split(k, 3); d = [big(b - a) for a, b in zip(keep[:-1], keep[1:])]
        print(f'  replay of the E48 path, {len(k)} geometries, step {np.mean(d):.3f} Å on average; mean force error [eV/Å] in the first, second, last third; time')
        rep = lambda lab, F, ms, note='': print(f'    {lab:32s} ' + '  '.join(f'{np.mean([rms(F[i] - ref[i]) for i in t]):.4f}' for t in third) + f'   {ms:6.2f} ms  {note}', flush=True)
        for lab, o in VAR.items(): f = Ours(s, **o); rep(lab, [f(x) for x in keep], np.median(f.ms))
        for cfg, lab in ((('mol', 'shadow, molecule code'),) if s.N < 110 else ()) + (('2 4 0', 'shadow, crystal code, 2 inner'), ('3 4 0', 'shadow, crystal code, 3 inner')):
            F, ms, note = shadow(m['z'], P, cfg, f'relax_{name}_{seed}_{cfg.replace(" ", "_")}'); rep(lab, F[20:], ms, note) if F is not None else print(f'    {lab:32s} failed {note}')
