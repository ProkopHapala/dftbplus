#!/usr/bin/env python3
"""E45: time of one geometry (one electronic step, forces) with and without the pull to the start orbitals. Run: python3 pull_time.py <molecule> [eps]"""
import sys, time
import numpy as np
from lmo_cl import LMO2, context, molecule
from step_size import path
ctx, q = context(); m = molecule(sys.argv[1]); xs = path(m['x'], 'smooth', .02, 30); s = LMO2(ctx, q, m, xs, eps=float(sys.argv[2]) if len(sys.argv) > 2 else 1e-5, push=(1.0, 0.0)); s.tail, s.jump, s.adapt = 0.0, False, 0.0; s.shove = 1
def geo(x): s.move(x); s.estep(); s.eval_forces()
s.restart(xs[0]); t0 = time.time(); k = 0
while time.time() - t0 < 2: geo(xs[1 + k % 2]); k += 1; q.finish()
T = {0.0: [], 0.01: []}
for r in range(12):
    for p in T: s.pull = p; s.restart(xs[0]); q.finish(); t = time.perf_counter(); [geo(x) for x in xs[1:]]; q.finish(); T[p].append((time.perf_counter() - t) / 29 * 1e3)
print(f'{sys.argv[1]} {s.N} atoms: ' + ', '.join(f'pull {p}: {np.median(v):.3f} ms' for p, v in T.items()))
