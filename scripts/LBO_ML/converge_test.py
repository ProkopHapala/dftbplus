#!/usr/bin/env python3
"""What limits the forces: truncation, or slowly converging / oscillating modes? Dense f64 version of the sparse step.
Charge error (max, against the exact solution) is the cheap stand-in for the force error. Run: python3 converge_test.py <system> <eps>
  plain    : C += dC                         damp : C += 0.7 dC
  anderson : dC mixed with the last 2 steps so that the preconditioned residual is smallest (dot products only, no extra H application)
  cg       : conjugate directions with a line search on the total energy (one extra evaluation per step), many steps = truncation floor"""
import os, sys
import numpy as np
import sparse_step as P

name, eps = sys.argv[1], float(sys.argv[2]); theta = np.load(f'{P.ROOT}/theta_1e-04.npy', allow_pickle=True).item(); s, d = P.prepared(name); keep = d['loss'] > eps
for k in (0, 1): keep[s.home[:, k], np.arange(s.m)] = True
mask = keep[s.at] * 1.0; C0 = d['C'].astype(float) * mask; Eref = float(d['Eref']); ex = np.linalg.norm
qex = np.bincount(s.at, (d['D'].astype(float) * s.S).sum(1), s.N)


def charges(C): SC = s.S @ C; r = np.eye(s.m) - C.T @ SC; return np.bincount(s.at, 2 * ((C + C @ (r + r @ r)) * SC).sum(1), s.N)


def report(lab, Cs):
    out = [((P.reference_step(s, C, mask, theta)[0] - Eref) / s.N * 1e3, np.abs(charges(C) - qex).max()) for C in Cs]; print(f'  {lab:9s} dE ' + ' '.join(f'{a:8.3f}' for a, _ in out) + '   dq max ' + ' '.join(f'{b:.4f}' for _, b in out))


def plain(n, f=1.0):
    C = C0; out = [C]
    for _ in range(n): C = C + f * (P.reference_step(s, C, mask, theta)[2] - C); out.append(C)
    return out


def anderson(n, depth=2):
    C = C0; hC, hG = [], []; out = [C]
    for _ in range(n):
        g = P.reference_step(s, C, mask, theta)[2] - C; hC.append(C); hG.append(g); hC, hG = hC[-depth - 1:], hG[-depth - 1:]; Cn = C + g
        if len(hG) > 1:
            dG = np.array([g - x for x in hG[:-1]]).reshape(len(hG) - 1, -1); dC = [C - x for x in hC[:-1]]; A = dG @ dG.T; c = np.linalg.solve(A + 1e-10 * np.trace(A) * np.eye(len(A)), dG @ g.ravel())
            for ci, a, b in zip(c, dC, dG): Cn = Cn - ci * (a + b.reshape(g.shape))
        C = Cn; out.append(C)
    return out


def cg(n):
    C = C0; out = [C]; D = None
    for _ in range(n):
        E0, _, Cn = P.reference_step(s, C, mask, theta); g = Cn - C
        if D is None: D = g
        else: b = max(0.0, np.vdot(g, g - go) / np.vdot(go, go)); D = g + b * D
        go = g; h = 0.05; Ep, Em = (P.reference_step(s, C + t * D, mask, theta)[0] for t in (h, -h)); sl, cu = (Ep - Em) / (2 * h), (Ep + Em - 2 * E0) / h**2
        if sl > 0 or cu <= 0: D = None; C = C + 0.5 * g
        else: C = C + min(-sl / cu, 4.0) * D
        out.append(C)
    return out


print(f'{name}, eps {eps:.0e}, {keep.sum(0).mean():.0f} atoms per orbital')
report('plain', plain(6)); report('damp 0.7', plain(6, 0.7)); report('anderson', anderson(6)); x = cg(25); report('cg', x[:7]); report('cg 15,25', [x[15], x[25]])
