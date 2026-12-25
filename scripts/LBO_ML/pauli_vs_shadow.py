#!/usr/bin/env python3
"""E42: localized orbitals without inverse overlap on exactly the paths of shadow_compare.py (E39), one electronic step per geometry; the shadow numbers are in the labbook.
Run: python3 pauli_vs_shadow.py <molecule> <smooth|rough> <delta> <geometries> [eps ...]"""
import sys, time
import numpy as np
from lmo_cl import LMO, context, molecule, rms
from step_size import path
WARM = 20
name, kind, d, ng = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]); ctx, q = context(); m = molecule(name); xs = path(m['x'], kind, d, WARM + ng)
for eps in [float(v) for v in sys.argv[5:]] or [1e-4]:
    s = LMO(ctx, q, m, xs, eps=eps, push=(1.0, 0.0)); s.five = kind == 'smooth'
    if eps == ([float(v) for v in sys.argv[5:]] or [1e-4])[0]:
        ref = []
        for x in xs[WARM:]: s.restart(x); ref.append(s.exact()[0])
    for p in (0, 3):
        s.pauli = p; t = time.time()
        while time.time() - t < 1: s.restart(xs[0]); [s.estep() for _ in range(6)]; q.finish()
        e, ms = [], []
        for k, x in enumerate(xs[1:], 1):
            q.finish(); t = time.perf_counter(); s.move(x); s.estep(); s.eval_forces(); F = s.F(); ms.append((time.perf_counter() - t) * 1e3)
            if k >= WARM: e.append(rms(F - ref[k - WARM]))
        s.prof = []; s.move(xs[-1]); s.estep(); s.eval_forces(); n = len(s.prof); s.prof = None
        print(f"{name}, {s.N} atoms, {kind} {d} Å, eps {eps:.0e}, {'no inverse' if p else 'inverse   '}: {np.mean(e):.4f} ({max(e):.4f}) eV/Å  {np.median(ms[WARM - 1:]):6.2f} ms  {n} launches", flush=True)
