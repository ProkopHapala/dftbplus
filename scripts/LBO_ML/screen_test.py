#!/usr/bin/env python3
"""Charge screening inside the step (E24; second opinion §7): dC = -M (Res + dRes[dv]),  dv = gamma dq,  dq = (1 + chi gamma)^-1 dq0.
dq0 = charges moved by the plain step -M Res (occupied part of the step projected out, so mixing of orbitals moves no charge); chi = J M J^t = charge response of the kernel M itself.
  exact: chi from N unit potentials (upper limit of what screening can bring)    bond: chi = c x Laplacian of the bond graph (r < 1.9 Å), one number c, charge conserved
Reported: first step force error, 10 steps without mixing, and how local chi is. Run: python3 screen_test.py <model file> <config>"""
import sys, time
import numpy as np, torch
import torch_dftb as D, lo_torch as L, stencil as S
from stability_test import load
dev, f8 = 'cuda', torch.float64; KW = S.SOLVER[1]


def bond_solve(b, Lap, q, k):
    """dq from (1 + chi gamma) dq = dq0 by k conjugate-gradient iterations in the gamma inner product (there the matrix is symmetric and positive): one product with gamma per iteration, chi only over bonds. q [B, N]"""
    r = q[..., None]; x = torch.zeros_like(r); gr = b.gam @ r; p, gp, rz = r, gr, (r * gr).sum(1, keepdim=True)
    for _ in range(k): Ap = p + Lap @ gp; a = rz / (Ap * gp).sum(1, keepdim=True).clamp(min=1e-300); x = x + a * p; r = r - a * Ap; gr = b.gam @ r; rn = (r * gr).sum(1, keepdim=True); be = rn / rz.clamp(min=1e-300); p, gp, rz = r + be * p, gr + be * gp, rn
    return x


class Screen:
    """kind: exact, bond (c = conductance per bond, it = CG iterations, 0 = direct solve), scalar (dq = c dq0, no bond graph, no solve). pred: cheaper model that predicts dq0 (scaled with ps)."""
    def __init__(self, mod, kind='exact', c=None, it=0, pred=None, ps=1.0): self.mod, self.kind, self.c, self.key, self.it, self.pred, self.ps = mod, kind, c, None, it, pred, ps
    def moved(self, b, C, st, X):                                    # charge moved by the step X
        SC, Z = st['SC'], st['Z']; X = X - C @ (Z @ (SC.mT @ X)); return (2 * ((X @ Z) * SC + (C @ Z) * (b.S @ X)).sum(-1)).reshape(X.shape[0], -1, 4).sum(2)
    def dres(self, b, C, st, v):                                     # change of the residual by atomic potentials v [n, N]
        SC, Z = st['SC'], st['Z']; v = v.repeat_interleave(4, 1)[..., None]; Y = 0.5 * (v * SC + b.S @ (v * C)); return (Y - SC @ (Z @ (C.mT @ Y))) @ Z
    def chi(self, b, C, st, mask, chunk=16):
        N = b.N; I = torch.eye(N, dtype=f8, device=dev); return torch.cat([self.moved(b, C, st, -mask * self.mod(b, C, dict(st, Res=self.dres(b, C, st, I[k:k + chunk])), mask)) for k in range(0, N, chunk)]).T
    def __call__(self, b, C, st, mask):
        X0 = mask * (self.pred or self.mod)(b, C, st, mask); q0 = self.moved(b, C, st, X0) * (self.ps if self.pred else 1.0)
        if self.kind == 'scalar': return self.mod(b, C, dict(st, Res=st['Res'] + self.dres(b, C, st, (b.gam @ (self.c * q0)[..., None])[..., 0])), mask)
        if self.key is not b:
            if self.kind == 'exact': self.X = self.chi(b, C, st, mask)
            else: A = ((b.r < 1.9) & b.real[:, :, None] & b.real[:, None] & ~torch.eye(b.N, dtype=torch.bool, device=dev)).to(f8); self.X = self.c * (torch.diag_embed(A.sum(2)) - A)
            self.key = b
        dq = bond_solve(b, self.X, q0, self.it) if self.it and self.kind == 'bond' else torch.linalg.solve(torch.eye(b.N, dtype=f8, device=dev) + self.X @ b.gam, q0[..., None]); return self.mod(b, C, dict(st, Res=st['Res'] + self.dres(b, C, st, (b.gam @ dq)[..., 0])), mask)


def table(lab, mod, cases):
    s8 = D.SKTables(dev, f8); F, bad, err, t0 = [[], [], []], [], [], time.time()
    for c in cases:
        b = D.Batch(s8, c['z'], c['x']); o = torch.ones(1, c['C'].shape[2], dtype=f8, device=dev); m = c['mask'].to(f8)
        with torch.no_grad():
            if hasattr(mod, 'key'): mod.key = None
            Cs = L.run(b, c['C'], m, o, mod, 3, exact=False, **KW)[0]; Cl = L.run(b, c['C'], m, o, mod, 10, depth=0, exact=False, **KW)[0][-1]; ok = bool(torch.isfinite(Cl).all()) and float(L.evaluate(b, Cl, o)['r'].abs().max()) < 0.6; E = [float(L.evaluate(b, q, o, exact='newton')['E'][0] - c['E'][0]) / b.N * 1e3 for q in (c['C'], Cl)] if ok else [0, 1]
        for k in (1, 2, 3): F[k - 1].append(float((L.forces(s8, b.z, b.x, Cs[k], o) - c['F']).pow(2).sum(-1).mean().sqrt()))
        if ok and abs(E[1]) < E[0]: err.append(max(E[1], 1e-3))
        else: bad.append(f"{c['name']}/{c['kind']}")
    g = lambda v: float(np.exp(np.mean(np.log(v)))); print(f'{lab:34s} force error, steps 1 2 3: ' + ' '.join(f'{g(f):.4f}' for f in F) + f' | 10 steps without mixing: {len(bad)} of {len(cases)} fail, energy error {g(err) if err else np.nan:.3f} meV/atom   ({time.time() - t0:.0f} s)', flush=True)


if __name__ == '__main__':
    base, M = load(sys.argv[1], dict(q.split('=') for q in sys.argv[2].split(','))); sk = D.SKTables(dev, f8); cases = [c for c in S.test_cases() if not c['big'] or c['name'] == 'helicene']; print(f'{len(cases)} cases'); cs = {}
    for lab, mod in (('14 numbers', base), ('learned', M)):
        near = []; fit = []
        for c in cases:
            if c['kind'] != 'random': continue
            b = D.Batch(sk, c['z'], c['x']); o = torch.ones(1, c['C'].shape[2], dtype=f8, device=dev)
            with torch.no_grad(): X = Screen(mod).chi(b, c['C'], L_st := (lambda s: dict(s, Res=s['Res'] @ s['Z']))(L.evaluate(b, c['C'], o, exact='newton')), c['mask'].to(f8))
            r = b.r[0]; off = ~torch.eye(b.N, dtype=torch.bool, device=dev); w = X.abs(); bond = off & (r < 1.9); near.append([float(w[off & (r < R)].sum() / w[off].sum()) for R in (1.9, 3.0, 4.0, 6.0)] + [float(X.sum(0).abs().max() / X.diagonal().mean()), float((X - X.T).norm() / X.norm()), float(X.diagonal().mean())]); A = bond.to(f8); Lp = torch.diag(A.sum(1)) - A; fit.append([float((X * Lp).sum()), float((Lp * Lp).sum()), float((X * X).sum())])
        n, q = np.mean(near, 0), np.sum(fit, 0); cs[lab] = q[0] / q[1]; print(f'{lab}: chi, share of the off-diagonal part within 1.9 / 3 / 4 / 6 Å: ' + ' '.join(f'{x:.2f}' for x in n[:4]) + f'; charge not conserved {n[4]:.1e}, asymmetry {n[5]:.2f}, mean diagonal {n[6]:.3f} e/eV; bond model c = {cs[lab]:.4f} e/eV explains {q[0]**2 / q[1] / q[2] * 100:.0f} %', flush=True)
    for lab, mod in (('14 numbers', base), ('learned', M)):
        table(lab, mod, cases); table(lab + ' + bond screening', Screen(mod, 'bond', cs[lab]), cases); table(lab + ' + exact screening', Screen(mod), cases)
