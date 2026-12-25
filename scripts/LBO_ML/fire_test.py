#!/usr/bin/env python3
"""Relaxation with FIRE, the real use of the method (E32): ONE electronic step per geometry, carried inverse overlap, scalar screening. Same FIRE for all methods; stops when the largest OWN force is below ftol.
Reported: geometry steps, TRUE largest force and true energy (converged electrons) at the final geometry, against FIRE with exact electrons.
Run: python3 fire_test.py <ftol eV/Å> <largest number of geometries> <molecule> ... [big: time steps twice as long, moves up to 0.25 Å]"""
import sys, time
import numpy as np, torch
import torch_dftb as D, lo_torch as L, stencil as S
from stability_test import load
from screen_test import Screen
from screen_cheap import MODEL, starts
from relax_test import Repulsion
from dynamics import Carry
dev, f8 = 'cuda', torch.float64


def fire(force, move, x, ftol, nmax, dt=0.05, dtmax=0.25, step=0.1):
    """FIRE with unit masses, time in units where a = F [eV/Å -> Å]; displacement per step limited to `step` Å. force(): current forces; move(x): new geometry, False if the electrons collapsed."""
    v = torch.zeros_like(x[0]); al, npos, up = 0.1, 0, 0; f = force()
    for it in range(nmax + 1):
        fm = float(f.norm(dim=1).max())
        if fm < ftol or it == nmax: return x, it, fm, up
        if float((f * v).sum()) > 0:
            npos += 1; v = (1 - al) * v + al * f * v.norm() / f.norm()
            if npos > 5: dt = min(dt * 1.1, dtmax); al *= 0.99
        else: v = 0 * v; dt *= 0.5; al = 0.1; npos = 0; up += 1
        v = v + dt * f; d = dt * v; d = d * min(1.0, step / float(d.norm(dim=1).max())); x = x + d[None]
        if not move(x): return x, it + 1, np.nan, up
        f = force()


if __name__ == '__main__':
    BIG = 'big' in sys.argv; FK = dict(dt=0.1, dtmax=0.5, step=0.25) if BIG else {}; ftol, nmax, names = float(sys.argv[1]), int(sys.argv[2]), [q for q in sys.argv[3:] if q != 'big']; sk = D.SKTables(dev, f8); rep = Repulsion(); base, M = load(*MODEL); mols = {m['name']: m for m in S.load_mols('test') + [D.load('helicene')]}
    sc = lambda m: Screen(m, 'scalar', 0.341); cheap = Screen(M, 'scalar', 0.341, pred=base, ps=1.3)
    for name, b0, C0, mask, occ in starts(sk, names):
        home = torch.tensor(mols[name]['home'], device=dev)[None]; print(f'{name}, {b0.N} atoms, stop at own force {ftol} eV/Å (largest {nmax} geometries)', flush=True); Eref = None
        class Exact:
            def __init__(s): s.move(b0.x)
            def move(s, x): s.x = x; b = D.Batch(sk, b0.z, x); s.C, s.E = b.exact(); return True
            def force(s): y = s.x[0].detach().requires_grad_(True); return L.forces(sk, b0.z, s.x, s.C, occ)[0] - torch.autograd.grad(rep(b0.z[0], y), y)[0]
        for lab, kw in (('exact', None), ('learned, 1 step', dict(model=cheap)), ('learned, 1 step, adaptive', dict(model=cheap, adapt=True)), ('14 numbers, 1 step', dict(model=sc(base))), ('learned, 2 steps', dict(model=cheap, nel=2))):
            t0 = time.time()
            if kw is None: q = Exact(); x, n, fm, up = fire(q.force, q.move, b0.x.clone(), ftol, nmax, **FK); Eref = float(q.E) + float(rep(b0.z[0], x[0])); print(f'  exact                      {n:4d} geometries, largest force {fm:.4f}   ({time.time() - t0:.0f} s)', flush=True); continue
            q = Carry(sk, rep, b0.z, b0.x, C0, mask, home, base=base, **kw); q.move(b0.x); x, n, fm, up = fire(q.forces, lambda x: q.move(x).alive(), b0.x.clone(), ftol, nmax, **FK)
            if not np.isfinite(fm): print(f'  {lab:26s} COLLAPSED at geometry {n}', flush=True); continue
            E, F = q.exact(True); print(f'  {lab:26s} {n:4d} geometries, own force {fm:.4f}, TRUE largest force {float(F.norm(dim=1).max()):.4f}, true energy {(E - Eref) / b0.N * 1e3:+.3f} meV/atom against exact FIRE, overlap eigenvalues {min(q.lmin):.2f}-{max(q.lmax):.2f}' + (f', {q.changes} support changes' if q.adapt else '') + f'   ({time.time() - t0:.0f} s)', flush=True)
