#!/usr/bin/env python3
"""Why is one learned step less accurate than a shadow step (E33)? All starts and corrections are compared at the SAME geometries of a 300 K trajectory (0.5 fs), each time from CONVERGED earlier states, so nothing can build up.
Force error [eV/Å] (rms over atoms, geometric mean over geometries) = start error x what the correction leaves.
Starts: turned = last orbitals turned; linear, quadratic = extrapolated from 2, 3 geometries.  Corrections: none; 14 numbers; learned; ideal = exact linear solve inside the supports at fixed charges, with screening from the exact response; converged = 40 steps.
Run: python3 error_sources.py <molecule>"""
import sys, time
import numpy as np, torch
import torch_dftb as D, lo_torch as L, stencil as S
from stability_test import load
from screen_test import Screen
from screen_cheap import MODEL
from relax_test import Repulsion
from floor_test import CoupledNewton
from dynamics import Carry, system, MASS, ACC, KB
dev, f8 = 'cuda', torch.float64; KW = dict(S.SOLVER[1], zexact=True)      # exact inverse overlap everywhere: 'newton' adds an error of its own when orbitals overlap (E27)

if __name__ == '__main__':
    name = sys.argv[1]; sk = D.SKTables(dev, f8); rep = Repulsion(); base, M = load(*MODEL); sc = Screen(M, 'scalar', 0.341); t0 = time.time(); m, b0, C0, mask, home, occ = system(sk, name, np.load(f'{D.ROOT}/relaxed_{name}.npy')); ms = MASS[b0.z[0]][:, None]; g = torch.Generator(dev).manual_seed(4); v = torch.randn(b0.N, 3, dtype=f8, device=dev, generator=g) * (KB * 600 * ACC / ms).sqrt(); v = v - (ms * v).sum(0) / ms.sum()
    q = Carry(sk, rep, b0.z, b0.x, C0, mask, home, sc, base, nel=8); q.move(b0.x); x = b0.x.clone(); f = q.forces(); H = []; res = {}; I = torch.eye(1)
    for it in range(1, 61):
        v = v + 0.25 * ACC * f / ms; xn = x + 0.5 * v[None]; Q = L.local_rotation(x, xn, b0.real, q.b.r); H = [L.rotate(h, Q) for h in [q.C] + H][:3]; q.move(xn); x = xn; f = q.forces(); v = v + 0.25 * ACC * f / ms
        if it % 10 or len(H) < 3: continue
        b = q.b; Cx, _ = b.exact(tol=1e-9); Fx = L.forces(sk, b.z, x, Cx, occ); err = lambda C: float((L.forces(sk, b.z, x, C, occ) - Fx).pow(2).sum(-1).mean().sqrt()); starts = dict(turned=H[0], linear=2 * H[0] - H[1], quadratic=3 * H[0] - 3 * H[1] + H[2])
        for s, C in starts.items():
            C = C * mask
            with torch.no_grad(): out = {'none': C, '14 numbers': L.run(b, C, mask, occ, Screen(base, 'scalar', 0.341), 1, exact=False, **KW)[0][1], 'learned': L.run(b, C, mask, occ, sc, 1, exact=False, **KW)[0][1], 'ideal, fixed charges': L.run(b, C, mask, occ, CoupledNewton(base), 1, exact=False, **dict(KW, zexact=True))[0][1], 'ideal, screened': L.run(b, C, mask, occ, Screen(CoupledNewton(base), 'exact') if b0.N < 45 else Screen(CoupledNewton(base), 'bond', 0.1), 1, exact=False, **dict(KW, zexact=True))[0][1], 'converged in the supports': L.run(b, C, mask, occ, sc, 40, exact=False, **KW)[0][-1]}
            for k, c in out.items(): res.setdefault(k, {}).setdefault(s, []).append(err(c))
    print(f'{name}, {b0.N} atoms, rms force {float(f.pow(2).sum(1).mean().sqrt()):.2f} eV/Å; ' + f'{"start:":28s}' + '  '.join(f'{s:>10s}' for s in ('turned', 'linear', 'quadratic')))
    for k, r in res.items(): print(f'  correction {k:28s} ' + '  '.join(f'{np.exp(np.mean(np.log(v))):10.5f}' for v in r.values()))
    print(f'{time.time() - t0:.0f} s')
