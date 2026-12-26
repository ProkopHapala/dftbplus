#!/usr/bin/env python3
"""Which error grows? (E45)  The path is followed in f64 PyTorch (train_path.step); at chosen geometries the atoms are stopped and the complete map (5 orbital sets, 5 charge sets) is linearized: power iteration for its largest eigenvalue. > 1 = grows even with atoms at rest.
Then the character of the growing change dC: part inside the occupied space (rotation among orbitals), outside (density error), change of the overlap, share of charges; and the eigenvalue without charge feedback / without the network's couplings.
Run: python3 growth_mode.py <molecule> <eps> <net.pt> <geometry,geometry,...>"""
import sys
import numpy as np, torch
import torch_dftb as D, lo_torch as L, stencil as S, train_path as P
from stability_test import load
from lmo_cl import LMO2, context, molecule, rms
from step_size import path
dev, f8 = 'cuda', torch.float64


def setup(name, eps, xs):
    ctx, q = context(); m = molecule(name); s = LMO2(ctx, q, m, xs, eps=eps, push=(1.0, 0.0)); s.pull, s.tail, s.jump, s.adapt = 0.0, 0.0, False, 0.0; s.restart(xs[0]); T = lambda v: torch.tensor(v, dtype=f8, device=dev); g = np.empty(s.sn.m, int); [g.__setitem__(np.array(o), i) for i, o in enumerate(s.gr)]; mask = T(np.repeat(s.kx[g].T, 4, axis=0) * s.sn.phys[:, None] * 1.0)[None]
    return T(s.full())[None] * mask, T(s.get('qs', s.N))[None], mask, torch.tensor(m['z'], device=dev)[None], torch.ones(1, s.sn.m, device=dev, dtype=f8), T


def spectrum(b, r0, mask, occ, net, C, q, n=60, fixq=False, five=True):
    """Largest growth per geometry with atoms at rest, by finite differences around the state; returns it and the direction."""
    five_ = 5 if five else 1; gen = torch.Generator(dev).manual_seed(0); base = P.State(b.x, C, q); base.C = [C] * five_; base.q = [q] * five_
    def f(dC, dq): s = P.State(b.x, C, q); s.C = [C + d for d in dC]; s.q = [q + d * (not fixq) for d in dq]; P.step(s, b, r0, mask, occ, net, five); return s.C[:five_], s.q[:five_]
    zc, zq = f([0 * C] * five_, [0 * q] * five_); u = [torch.randn(C.shape, dtype=f8, device=dev, generator=gen) * mask for _ in range(five_)]; p = [torch.randn(q.shape, dtype=f8, device=dev, generator=gen) for _ in range(five_)]; h = 1e-5; g = []
    for k in range(n):
        a = (sum((x**2).sum() for x in u) + sum((x**2).sum() for x in p)).sqrt(); u, p = [x / a * h for x in u], [x / a * h * (not fixq) for x in p]; nu, nq = f(u, p); u, p = [x - z for x, z in zip(nu, zc)], [x - z for x, z in zip(nq, zq)]; g.append(float((sum((x**2).sum() for x in u) + sum((x**2).sum() for x in p)).sqrt() / h))
    return float(np.exp(np.mean(np.log(g[-20:])))), u[0], p[0]


if __name__ == '__main__':
    name, eps, fn = sys.argv[1], float(sys.argv[2]), sys.argv[3]; at = [int(v) for v in sys.argv[4].split(',')]; m = molecule(name); xs = path(m['x'], 'smooth', .02, max(at + [400]))[:max(at) + 1]; C, q, mask, z, occ, T = setup(name, eps, xs); sk = D.SKTables(dev, f8); _, net = load(fn, P.CFG); b = D.Batch(sk, z, T(xs[0])[None]); r0 = b.r; s = P.State(b.x, C, q)
    with torch.no_grad():
        for k in range(1, max(at) + 1):
            b = D.Batch(sk, z, T(xs[k])[None]); C, SC, r, dq = P.step(s, b, r0, mask, occ, net, k >= 5)
            if k in at:
                Cx, E = b.exact(tol=1e-8); e = P.errors(b, C, r, dq, Cx, b.dq, b.N); lam, dC, dp = spectrum(b, r0, mask, occ, net, C, s.q[0]); l1 = spectrum(b, r0, mask, occ, net, C, s.q[0], fixq=True)[0]; l0 = spectrum(b, r0, mask, occ, net, C, s.q[0], five=False)[0]; bn = net.bnet; net.bnet = None; l2 = spectrum(b, r0, mask, occ, net, C, s.q[0])[0]; net.bnet = bn; pm = net.pair; net.pair = None; Rr, net.R = net.R, 0; b.owner = None; l3 = spectrum(b, r0, mask, occ, net, C, s.q[0])[0]; net.pair, net.R = pm, Rr; b.owner = None
                O = Cx.mT @ (b.S @ dC); ins = Cx @ O; n2 = lambda X: float((X * (b.S @ X)).sum()); w = dC[0].pow(2).sum(0); top = w.argsort(descending=True)[:3].tolist(); A = C.mT @ b.hscc(b.dq)[0] @ C; e_ = A[0].diagonal(); sup = (mask[0, ::4].sum(0)); aw = dC[0].reshape(-1, 4, dC.shape[2]).pow(2).sum(1); home = [int(aw[:, t].argmax()) for t in top]; wc = [float((C[0].reshape(-1, 4, C.shape[2])[h, :, t]**2).sum()) for h, t in zip(home, top)]
                print(f'{k:4d} density error {float(e[0].sqrt()):.5f}, overlap {float(r.abs().max()):.4f}, gap {float(b.gap[0]):.2f} | growth {lam:.3f}; charges fixed {l1:.3f}; no history {l0:.3f}; no orbital coupling {l2:.3f}; no pair blocks {l3:.3f} | mode: inside occupied {n2(ins) / n2(dC):.2f}, charges {float(dp.pow(2).sum() / (dp.pow(2).sum() + dC.pow(2).sum())):.2f}, orbitals {top} share {[round(float(w[t] / w.sum()), 2) for t in top]} energy {[round(float(e_[t]), 1) for t in top]} atoms {[int(sup[t]) for t in top]}, mostly on atom {home} where the orbital has weight {[f"{v:.0e}" for v in wc]}', flush=True)
