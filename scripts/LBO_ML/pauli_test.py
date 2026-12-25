#!/usr/bin/env python3
"""E42: orbitals without any inverse overlap. Overlapping orbitals are only pushed apart (weight, dead zone); force error and time against the version with the inverse.
Run: python3 pauli_test.py <molecule> <smooth|rough> <delta> [geometries]     env EPS: support cut-off"""
import os, sys, time
import numpy as np
from lmo_cl import LMO, context, molecule, rms
from step_size import path, WARM
name, kind, d = sys.argv[1], sys.argv[2], float(sys.argv[3]); ng = int(sys.argv[4]) if len(sys.argv) > 4 else 12; ctx, q = context(); m = molecule(name); xs = path(m['x'], kind, d, WARM + ng); ref = None
for push in ((1.0, 0.0),):
    s = LMO(ctx, q, m, xs, eps=float(os.environ.get('EPS', 1e-4)), push=push); s.five = kind == 'smooth'
    if ref is None:
        ref = []
        for x in xs[WARM:]: s.restart(x); ref.append(s.exact()[0])
        print(f'{name}, {s.N} atoms, {kind} {d} Å: mean (worst) force error [eV/Å], median time of a whole geometry', flush=True)
    for lab, p, ef in (('inverse, 14 products', 0, 0), ('no inverse, 3 products', 2, 0), ('same + 1 push after the move', 2, 1), ('same + 2 pushes', 2, 2), ('1 push, 2 products', 3, 1)):
        out = []
        for n in (1, 2, 3):
            s.pauli, s.pre = p, ef; t = time.time()
            while time.time() - t < 0.5: s.restart(xs[0]); s.estep(); q.finish()
            s.restart(xs[0]); [s.estep() for _ in range(6)]; e, ms, ov = [], [], []
            for k, x in enumerate(xs[1:], 1):
                q.finish(); t = time.perf_counter(); s.move(x); [s.estep() for _ in range(n)]; s.eval_forces(); q.finish(); ms.append((time.perf_counter() - t) * 1e3)
                if k >= WARM: e.append(rms(s.F() - ref[k - WARM])); ov.append(abs(s.get('r', (s.no, 16))).max())
            out.append(f'{n}: {np.mean(e):.4f} ({max(e):.3f}) {np.median(ms):5.2f} ms')
        print(f'   push {push[0]:.1f} beyond {push[1]:.1f}, {lab:29s} ' + '   '.join(out) + f'   largest overlap {max(ov):.3f}', flush=True)
