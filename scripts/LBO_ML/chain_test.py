#!/usr/bin/env python3
"""Does the charge strength g = max eigenvalue of chi gamma grow with the length of a conjugated chain (IDEAS S6)? Polyenes H(CH)nH with bond alternation, planar, ideal geometry; chi of the full kernel. Also lowest / highest charge factor T for several c.
Run: python3 chain_test.py <model file> <config>"""
import sys, time
import numpy as np, torch
import torch_dftb as D, lo_torch as L, stencil as S
from stability_test import load
from screen_test import Screen
dev, f8 = 'cuda', torch.float64


def polyene(n, d1=1.36, d2=1.45):
    """n carbons (even), all-trans; returns z, x, bonds (sigma and pi)."""
    c, x, a = [], np.zeros(3), np.deg2rad(30)
    for i in range(n): c.append(x.copy()); x = x + (d1 if i % 2 == 0 else d2) * np.array([np.cos(a), np.sin(a) * (1 if i % 2 == 0 else -1), 0])
    c = np.array(c); h = [c[i] + 1.09 * np.array([0, -1. if i % 2 == 0 else 1., 0]) for i in range(n)]; h += [c[0] + 1.09 * np.array([-np.cos(a), np.sin(a), 0]), c[-1] + 1.09 * np.array([np.cos(a), -np.sin(a), 0])]; return np.array([1] * n + [0] * (n + 2)), np.concatenate([c, np.array(h)])


if __name__ == '__main__':
    base, M = load(sys.argv[1], dict(q.split('=') for q in sys.argv[2].split(','))); sk = D.SKTables(dev, f8); cs = (0.12, 0.2, 0.35); t0 = time.time(); print('T lowest/highest for c = ' + ' '.join(map(str, cs)))
    for alt, (d1, d2) in (('strong alternation', (1.34, 1.47)), ('weak alternation', (1.38, 1.42))):
        for n in (6, 12, 24, 48, 72):
            z, x = polyene(n, d1, d2); b = D.Batch(sk, torch.tensor(z, device=dev)[None], torch.tensor(x, device=dev, dtype=f8)[None]); Co, _ = b.exact(); m = Co.shape[2]; occ = torch.ones(1, m, dtype=f8, device=dev); lw = torch.zeros(1, 4 * b.N, m, dtype=f8, device=dev); k = 0; X = b.x[0]     # Lewis start: sp2 pairs along the bonds, p_z pairs on double bonds
            def hyb(i, u, w=3**-0.5): v = torch.zeros(4 * b.N, dtype=f8, device=dev); v[4 * i] = w; v[4 * i + 1:4 * i + 4] = (1 - w * w)**0.5 * u[[1, 2, 0]] if z[i] else 0; v[4 * i] = 1.0 if z[i] == 0 else w; return v
            for i in range(b.N):
                for j in range(i + 1, b.N):
                    r = float((X[i] - X[j]).norm())
                    if r < 1.6 and z[i] + z[j] > 0 and k < m: u = (X[j] - X[i]) / r; lw[0, :, k] = hyb(i, u) + hyb(j, -u); k += 1
            for i in range(0, n, 2): lw[0, 4 * i + 2, k] = lw[0, 4 * i + 6, k] = 1.0; k += 1          # order y, z, x
            assert k == m, (k, m); C0 = L.localize(b, Co, lw, occ); H = b.hscc(b.dq)[0]; e = (C0 * (H @ C0)).sum(1); keep = b.atoms(2 * C0**2 * (torch.diagonal(H, dim1=1, dim2=2)[..., None] - e[:, None]).clamp(min=2.0)) > S.EPS; mask = keep.repeat_interleave(4, 1).to(f8) * b.ao[..., None]; C = C0 * mask; I = torch.eye(b.N, dtype=f8, device=dev); g = b.gam[0]
            with torch.no_grad(): s = L.evaluate(b, C, occ, exact='newton'); Q = Screen(M).chi(b, C, dict(s, Res=s['Res'] @ s['Z']), mask)
            ev = lambda A: torch.linalg.eigvals(A.cpu()).real; A = ((b.r[0] < 1.9) & (I == 0)).to(f8); Lp = torch.diag(A.sum(1)) - A; T = [ev(I - (I - Q @ torch.linalg.solve(I + g @ (c * Lp), g)) @ (I + Q @ g)) for c in cs]
            print(f'{alt:20s} n = {n:3d}  gap {float(b.gap[0]):.2f} eV, start error {float(L.evaluate(b, C, occ, exact=True)["E"][0] - b.exact()[1][0]) / b.N * 1e3:.3f} meV/atom, atoms per orbital {float(keep.sum(1).double().mean()):.0f}   g = {float(ev(Q @ g).max()):.2f}   T ' + '  '.join(f'{float(t.min()):+.2f}/{float(t.max()):+.2f}' for t in T) + f'   ({time.time() - t0:.0f} s)', flush=True)
