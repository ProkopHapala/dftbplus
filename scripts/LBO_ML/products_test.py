#!/usr/bin/env python3
"""E40: (1) fewer orbital-orbital products per geometry, force error and time; (2) origin of the accuracy floor: supports (eps) or orbital pairs (tol).
Run: python3 products_test.py products <molecule> <smooth|rough> <delta> [geometries]  (env EPS: support cut-off, VARS: which variants, e.g. 06)     python3 products_test.py floor <molecule>"""
import os, sys, time
import numpy as np
from lmo_cl import LMO, context, molecule, rms
from step_size import path, WARM

VAR = (('as before, 14 products', 2, 2, False), ('forces with 1 inverse it., 12', 2, 1, False), ('start with 1 inverse it., 12', 1, 2, False), ('fast first residual, 13', 2, 2, True), ('all three, 9', 1, 1, True), ('forces + fast residual, 11', 2, 1, True), ('Pauli: Z = 2 - O, 0 products', 2, 2, False))     # name, nz0, nzf, fast

if __name__ == '__main__':
    what, name = sys.argv[1:3]; ctx, q = context(); m = molecule(name)
    if what == 'products':
        kind, d = sys.argv[3], float(sys.argv[4]); ng = int(sys.argv[5]) if len(sys.argv) > 5 else 12; xs = path(m['x'], kind, d, WARM + ng); s = LMO(ctx, q, m, xs, eps=float(os.environ.get('EPS', 1e-4))); s.five = kind == 'smooth'; ref = []
        for x in xs[WARM:]: s.restart(x); ref.append(s.exact()[0])
        print(f'{name}, {s.N} atoms, {s.keep.sum(0).mean():.0f} atoms per orbital, {kind} {d} Å: mean (worst) force error [eV/Å], median time of a whole geometry', flush=True)
        for lab, a, b, c in [v for i, v in enumerate(VAR) if str(i) in os.environ.get('VARS', '0123456')]:
            out = []
            for n in (1, 2, 3):
                s.nz0, s.nzf, s.fast, s.pauli = a, b, c, lab.startswith('Pauli'); t = time.time()
                while time.time() - t < 1: s.restart(xs[0]); [s.estep() for _ in range(6)]; q.finish()
                e, ms = [], []
                for k, x in enumerate(xs[1:], 1):
                    q.finish(); t = time.perf_counter(); s.move(x); [s.estep() for _ in range(n)]; s.eval_forces(); q.finish(); ms.append((time.perf_counter() - t) * 1e3)
                    if k >= WARM: e.append(rms(s.F() - ref[k - WARM]))
                out.append(f'{n} step: {np.mean(e):.5f} ({max(e):.4f}) {np.median(ms):6.2f} ms')
            print(f'   {lab:32s} ' + '   '.join(out), flush=True)
    else:
        x1 = path(m['x'], 'smooth', 0.03, 3)[2]
        for eps, tol in ((1e-4, 3e-4), (1e-4, 3e-5), (1e-5, 3e-4), (1e-5, 3e-5), (1e-6, 3e-5)):
            s = LMO(ctx, q, m, [m['x'], x1], eps=eps, tol=tol); s.move(x1); out = []; Fx = s.exact()[0]
            for n in range(1, 31):
                s.estep()
                if n in (3, 10, 20, 30): out.append(f'{rms(s.eval_forces().F() - Fx):.5f}')
            print(f'{name} eps {eps:.0e} tol {tol:.0e}: atoms per orbital {s.keep.sum(0).mean():.0f}, orbital pairs {s.ko.mean() * 100:.0f} %, force error after 3, 10, 20, 30 steps {" ".join(out)}', flush=True)
