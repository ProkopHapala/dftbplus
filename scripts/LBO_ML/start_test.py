#!/usr/bin/env python3
"""E49: start from Lewis orbitals instead of a diagonalization (LMO2(start='lewis'), cold_start). Force error after every step, for the 14 numbers alone and with the network from step 3; time; size of the supports against the start from exact orbitals.
The geometry is deformed as in relax_cl.py (AMPL Å collective + 0.03 Å noise, AMPL = 0: as stored).
Run: python3 start_test.py <molecule> [seed] [steps]      environment: AMPL (0.3), EPS (1e-5)"""
import os, sys, time
os.environ.setdefault('OPENBLAS_NUM_THREADS', '8')
import numpy as np
from lmo_cl import LMO2, context, molecule, rms
from relax_cl import start
if __name__ == '__main__':
    name, seed, steps = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1, int(sys.argv[3]) if len(sys.argv) > 3 else 14; eps = float(os.environ.get('EPS', 1e-5)); A = float(os.environ.get('AMPL', 0.3)); ctx, q = context(); m = molecule(name); x = start(m['x'], seed, A) if A else m['x']; kw = dict(eps=eps, push=(1.0, 0.0), skin=0.4)
    COLD = dict(LMO2.COLD); LMO2.COLD = dict(COLD, steps=0, grow=()); s = LMO2(ctx, q, m, [x], start='lewis', **kw); s.sn.set(s.get('H0', (s.nb, 16)), s.get('S', (s.nb, 16)), s.get('gam', (s.N, s.N))); t = time.time(); C = s.sn.exact(); tx = time.time() - t; F, E = s.exact()
    print(f'{name}, {s.N} atoms, seed {seed}, deformation {A} Å, gap {s.sn.gap:.2f} eV, eps {eps:.0e}; diagonalization until self-consistent {tx:.2f} s', flush=True)
    for lab, nf in (('14 numbers', 999), ('network from step 4', COLD['net_from'])):
        LMO2.COLD = dict(COLD, steps=0, grow=()); s = LMO2(ctx, q, m, [x], start='lewis', **kw); out = []; s.shove = 1
        def look(k): f = s.F(); out.append(f'{rms(f - F):.3f}')
        s.cold_start(look, **dict(COLD, steps=steps, net_from=nf, push=1)); s.estep(); s.eval_forces(); e = (s.total() - E) / s.N * 1e3; nx = s.kx.sum(1).mean()
        ts = []
        for _ in range(2): LMO2.COLD = dict(COLD, net_from=nf); u = LMO2(ctx, q, m, [x], start='lewis', **kw); q.finish(); ts.append(u.tcold)
        print(f'  {lab:20s} ' + ' '.join(out) + f' | energy error {e:.4f} meV/atom, {nx:.0f} atoms per group; 10 steps {min(ts):.2f} s, of it lists on the host {u.tlist:.2f}', flush=True)
