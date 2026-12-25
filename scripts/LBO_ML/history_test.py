#!/usr/bin/env python3
"""Five-frame start (E35, third review T1, T2, T10): one electronic step per geometry, start = 1.65, -0.08, -0.77, 0.04, 0.16 times the last five corrected orbitals, turned.
md:   independent NVE runs, 0.5 fs, 600 K at a minimum. Force error against converged DFTB every `every` steps: mean, worst [eV/Å], mean relative [%]; change of the true energy.
fire: relaxation as in fire_test.py (E32).
Variants: last, five = network (cheap charge prediction); 14last, 14five = 14 numbers; five.1 = 10 % projection of the increment; +a = adaptive supports; +r = history dropped when FIRE stops; +s = history used only while it predicts the positions (safe); /o0.03 = pull towards orthogonality, /t0.1 = towards the overlap of the converged first orbitals, /d0.1 = only the part of overlaps above 0.1 (weight 0.3).
Run: python3 history_test.py md <molecule> <steps> <every> <variant> ... | fire <ftol> <nmax> <molecule> <variant> ... | lbfgs (same arguments); variant exact = converged electrons. SEED=5: other velocities"""
import os, sys, time
import numpy as np, torch
import torch_dftb as D, lo_torch as L, stencil as S
from stability_test import load
from screen_test import Screen
from screen_cheap import MODEL, starts
from relax_test import Repulsion
from dynamics import Carry, system, MASS, ACC, KB
from fire_test import fire
dev, f8 = 'cuda', torch.float64; FIVE = (1.65, -0.08, -0.77, 0.04, 0.16)


def variant(lab, base, M):
    k = lab.replace('+a', '').replace('+r', '').replace('+s', '').split('/')[0]; m = Screen(base, 'scalar', 0.341) if k.startswith('14') else Screen(M, 'scalar', 0.341, pred=base, ps=1.3); return dict(model=m, adapt='+a' in lab, check='+s' in lab, coef=FIVE if 'five' in k else None, phys=0.1 if k.endswith('.1') else False)


def lbfgs(force, move, x, ftol, nmax, k0=70.0, step=0.1, mem=30):
    """L-BFGS without line search, first inverse Hessian 1/k0 [eV/Å^2], largest atomic move `step` Å, pairs with negative curvature skipped. Returns as fire()."""
    H, up, f = [], 0, force()
    for it in range(nmax + 1):
        fm = float(f.norm(dim=1).max())
        if fm < ftol or it == nmax: return x, it, fm, up
        q = -f.clone(); al = []
        for s, y, r in reversed(H): a = r * float((s * q).sum()); al.append(a); q = q - a * y
        q = q / k0
        for (s, y, r), a in zip(H, reversed(al)): q = q + s * (a - r * float((y * q).sum()))
        d = -q; d = d * min(1.0, step / float(d.norm(dim=1).max())); x = x + d[None]
        if not move(x): return x, it + 1, np.nan, up
        fn = force(); y = f - fn; sy = float((d * y).sum()); f = fn
        if sy > 1e-4 * float(d.norm() * y.norm()): H = (H + [(d, y, 1 / sy)])[-mem:]
        else: up += 1                                                      # counted: negative curvature


class Exact:
    def __init__(s, sk, rep, b0, occ): s.sk, s.rep, s.z, s.occ = sk, rep, b0.z, occ; s.move(b0.x)
    def move(s, x): s.x = x; s.C, s.E = D.Batch(s.sk, s.z, x).exact(); return s
    def alive(s): return True
    def forces(s): y = s.x[0].detach().requires_grad_(True); return L.forces(s.sk, s.z, s.x, s.C, s.occ)[0] - torch.autograd.grad(s.rep(s.z[0], y), y)[0]
    def exact(s, F): return float(s.E), s.forces()


def carry(lab, sk, rep, b0, C0, mask, home, base, M):
    q = Carry(sk, rep, b0.z, b0.x, C0, mask, home, base=base, **variant(lab, base, M))
    if '/' in lab:
        p = lab.replace('+a', '').replace('+r', '').replace('+s', '').split('/')[1]; q.kw.update(orth=0.3, dead=float(p[1:])) if p[0] == 'd' else q.kw.update(orth=float(p[1:]))
        if p[0] == 't':
            with torch.no_grad(): C = L.run(q.b, C0, mask, q.occ, q.model, 15, exact=False, **dict(S.SOLVER[1], zexact=True))[0][-1]; q.kw['rref'] = L.evaluate(q.b, C, q.occ, exact=True)['r']
    return q


def md(sk, rep, base, M, name, steps, every, sel):
    m, b0, C0, mask, home, occ = system(sk, name, np.load(f'{D.ROOT}/relaxed_{name}.npy')); ms = MASS[b0.z[0]][:, None]; g = torch.Generator(dev).manual_seed(int(os.environ.get('SEED', 4))); v0 = torch.randn(b0.N, 3, dtype=f8, device=dev, generator=g) * (KB * 600 * ACC / ms).sqrt(); v0 = v0 - (ms * v0).sum(0) / ms.sum(); dt = 0.5; kin = lambda v: float(0.5 * (ms * v * v).sum() / ACC)
    print(f'{name}, {b0.N} atoms, {steps} steps', flush=True)
    for lab in sel:
        t0 = time.time(); q = carry(lab, sk, rep, b0, C0, mask, home, base, M); x, v = b0.x.clone(), v0.clone(); f = q.forces(); E0 = q.exact() + kin(v); e, rel, dE, ok = [], [], np.nan, True
        for it in range(1, steps + 1):
            v = v + 0.5 * dt * ACC * f / ms; x = x + dt * v[None]; q.move(x); ok = q.alive()
            if not ok: break
            f = q.forces(); v = v + 0.5 * dt * ACC * f / ms
            if it % every == 0: E, Fx = q.exact(True); dE = (E + kin(v) - E0) / b0.N * 1e3; e.append(float((Fx - f).pow(2).sum(1).mean().sqrt())); rel.append(float((Fx - f).norm() / Fx.norm()) * 100)
        s = f'mean {np.mean(e):.5f} worst {max(e):.5f} at {(int(np.argmax(e)) + 1) * every:4d} | {np.mean(rel):.3f} % | dE {dE:+.2f} meV/atom' if e else ''
        print(f'  {lab:10s} {s} | overlap {min(q.lmin):.2f}-{max(q.lmax):.2f}, inverse defect {max(q.defect):.0e}' + ('' if ok else f'  COLLAPSED at step {it}') + f'   ({time.time() - t0:.0f} s)', flush=True)


if __name__ == '__main__':
    sk = D.SKTables(dev, f8); rep = Repulsion(); base, M = load(*MODEL)
    if sys.argv[1] == 'md': md(sk, rep, base, M, sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:])
    else:
        ftol, nmax = float(sys.argv[2]), int(sys.argv[3]); mols = {m['name']: m for m in S.load_mols('test') + [D.load('helicene')]}
        for name, b0, C0, mask, occ in starts(sk, [sys.argv[4]]):
            home = torch.tensor(mols[name]['home'], device=dev)[None]; print(f'{name}, {b0.N} atoms, {sys.argv[1]} to {ftol} eV/Å')
            for lab in sys.argv[5:]:
                t0 = time.time(); q = Exact(sk, rep, b0, occ) if lab == 'exact' else carry(lab, sk, rep, b0, C0, mask, home, base, M); q.move(b0.x); old = [None]
                def F():
                    f = q.forces()
                    if '+r' in lab and old[0] is not None and float((f * (q.x[0] - old[0])).sum()) < 0: q.hist = []           # FIRE will stop here: the motion is no longer smooth
                    return f
                def mv(x): old[0] = q.x[0]; return q.move(x).alive()
                x, n, fm, up = (fire if sys.argv[1] == 'fire' else lbfgs)(F, mv, b0.x.clone(), ftol, nmax)
                if not np.isfinite(fm): print(f'  {lab:10s} COLLAPSED at geometry {n}', flush=True); continue
                E, Fx = q.exact(True); Er = float(rep(b0.z[0], x[0])) if lab == 'exact' else 0.0; sk_ = f', history skipped {q.skipped}' if '+s' in lab else ''; print(f'  {lab:14s} {n:4d} geometries, {up} stops{sk_}, own force {fm:.4f}, TRUE {float(Fx.norm(dim=1).max()):.4f}, true energy {E + Er:.4f} eV, force error at the end {float((Fx - q.forces()).pow(2).sum(1).mean().sqrt()):.5f}   ({time.time() - t0:.0f} s)', flush=True)
