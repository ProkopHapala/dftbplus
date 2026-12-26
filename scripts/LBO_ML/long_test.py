#!/usr/bin/env python3
"""E44: LMO2 (two products, one push after the move) with ONE electronic step on 400 consecutive geometries (smooth, 0.02 Å). Run: python3 long_test.py <molecule> <eps> [shove] [cf]"""
import sys, time
import numpy as np
from lmo_cl import LMO2, context, molecule, rms
from step_size import path
name, eps = sys.argv[1], float(sys.argv[2]); ctx, q = context(); m = molecule(name); xs = path(m['x'], 'smooth', float(sys.argv[5]) if len(sys.argv) > 5 else .02, 400); s = LMO2(ctx, q, m, xs, eps=eps, push=(1.0, 0.0)); s.pull, s.tail, s.jump, s.adapt = 0.0, 0.0, False, 0.0; s.shove = int(sys.argv[3]) if len(sys.argv) > 3 else 1; s.cf = float(sys.argv[4]) if len(sys.argv) > 4 else 0.6
idx = [25, 50, 100, 150, 200, 250, 300, 350, 399]; F = {}; s.restart(xs[0]); [(s.estep(), s.eval_forces()) for _ in range(6)]
for k, x in enumerate(xs[1:], 1):
    s.move(x); s.estep(); s.eval_forces()
    if k in idx: F[k] = s.F()
out = []
for k in idx: s.restart(xs[k]); out.append(f'{k}: {rms(F[k] - s.exact()[0]):.4f}')
print(f'{name} eps {eps:.0e} shove {s.shove} cf {s.cf}: ' + ' '.join(out), flush=True)
