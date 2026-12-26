#!/usr/bin/env python3
"""E44: two combined products (H C, S C) per geometry with extrapolated charges (LMO2), against E42 (seven products) on the shadow paths of E39.
Run: python3 two_products.py <molecule> <smooth|rough> <delta> <geometries> [eps] [variant names, comma list]"""
import sys, time
import numpy as np
from lmo_cl import LMO, LMO2, context, molecule, rms
from step_size import path
WARM = 20
VAR = {'E42': (LMO, dict(pauli=3, pre=1)), 'two': (LMO2, {}), 'two,c1': (LMO2, dict(cf=1.0)), 'two,c.34': (LMO2, dict(cf=0.341)), 'two,order2': (LMO2, dict(order=2)), 'two,shove': (LMO2, dict(shove=1)), 'two,shove,c1': (LMO2, dict(shove=1, cf=1.0)), 'two,shove,c.34': (LMO2, dict(shove=1, cf=0.341)), 'E46': (LMO2, dict(shove=1, pull=0.01, tail=0.35, jump=True))}
if __name__ == '__main__':
    name, kind, d, ng = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]); eps = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-4; ctx, q = context(); m = molecule(name); xs = path(m['x'], kind, d, WARM + ng); ref = None; S = {c: c(ctx, q, m, xs, eps=eps, push=(1.0, 0.0)) for c in (LMO, LMO2)}
    s = S[LMO]; ref = []
    for x in xs[WARM:]: s.restart(x); ref.append(s.exact()[0])
    print(f'{name}, {s.N} atoms, {kind} {d} Å, eps {eps:.0e}: mean (worst) force error [eV/Å] at 1, 2 electronic steps, time, launches', flush=True)
    for v in sys.argv[6].split(';') if len(sys.argv) > 6 else VAR:
        c, o = VAR[v]; s = S[c]; [setattr(s, k, w) for k, w in dict(dict(cf=0.6, order=1, shove=0, pull=0.0, tail=0.0, jump=False, adapt=0.0), **o).items()]; s.five = kind == 'smooth'; out = []
        for n in (1, 2):
            t = time.time()
            while time.time() - t < 0.7: s.restart(xs[0]); s.estep(); s.eval_forces(); q.finish()
            s.restart(xs[0]); [(s.estep(), s.eval_forces()) for _ in range(6)]; e, ms = [], []
            for k, x in enumerate(xs[1:], 1):
                q.finish(); t = time.perf_counter(); s.move(x); [s.estep() for _ in range(n)]; s.eval_forces(); F = s.F(); ms.append((time.perf_counter() - t) * 1e3)
                if k >= WARM: e.append(rms(F - ref[k - WARM]))
            s.prof = []; s.move(xs[-1]); [s.estep() for _ in range(n)]; s.eval_forces(); l = len(s.prof); s.prof = None; out.append(f'{np.mean(e):.4f} ({max(e):.4f}) {np.median(ms[WARM - 1:]):6.2f} ms {l:3d}')
        print(f'   {v:16s} ' + '  |  '.join(out), flush=True)
