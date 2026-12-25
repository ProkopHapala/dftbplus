#!/usr/bin/env python3
"""Cheaper charge screening (E26; second review §1-3).  tab: fixed geometry (32 cases) and 11 relaxations with one step per geometry;  pred: scale of the 14 numbers as charge predictor;  eig: complex spectrum of the charge factor T and its transient growth.
Run: python3 screen_cheap.py tab <part 0|1> | eig"""
import sys, time
import numpy as np, torch
import torch_dftb as D, lo_torch as L, stencil as S
from stability_test import load
from screen_test import Screen, table
from relax_test import relax, Repulsion
dev, f8 = 'cuda', torch.float64; MODEL = ('roll_800_J0_c0.2.pt', dict(R='4', L='0', W='32', B='1', H='1', P='1', O='8'))


def starts(sk, names=None, seed=23):
    rng = np.random.default_rng(seed); out = []
    for m in S.load_mols('test') + [D.load('helicene')]:
        x = L.deform(m['x'], 'random', 0.5, rng) + rng.normal(size=m['x'].shape) * 0.03
        if names and m['name'] not in names: continue
        b0 = D.make_batch(sk, [m], dev, f8, [x]); Co, _ = b0.exact(); occ = torch.ones(1, Co.shape[2], dtype=f8, device=dev); C0 = L.localize(b0, Co, torch.tensor(m['lewis'], device=dev)[None], occ); mask = L.support(b0, C0, b0.hscc(b0.dq)[0], S.EPS, torch.tensor(m['home'], device=dev)[None]).repeat_interleave(4, 1).to(f8) * b0.ao[..., None]; out.append((m['name'], b0, C0 * mask, mask, occ))
    return out


if __name__ == '__main__':
    sk = D.SKTables(dev, f8); base, M = load(*MODEL); cases = S.test_cases(); t0 = time.time()
    if sys.argv[1] == 'tab':
        V = [('bond 0.2, direct', Screen(M, 'bond', 0.2)), ('bond 0.2, 2 iterations', Screen(M, 'bond', 0.2, it=2))] + [(f'scalar {a}', Screen(M, 'scalar', a)) for a in (0.25, 0.3, 0.341, 0.4)]
        W = [(f'charges from 14 numbers x {p}, {k} {a}', Screen(M, k, a, it=2, pred=base, ps=p)) for k, a in (('bond', 0.2), ('scalar', 0.341)) for p in (1.0, 1.3)]
        rep = Repulsion(); st = starts(sk); small = [c for c in cases if not c['big'] or c['name'] == 'helicene']
        for lab, mod in (V, W)[int(sys.argv[2])]:
            table(lab, mod, small); F, dead = [], []
            for name, b0, C0, mask, occ in st:
                mod.key = None; x, lg = relax(sk, rep, b0.z, b0.x, C0, mask, occ, mod, 1, 20, (1, 3, 5, 10, 20))
                if x is None: dead.append(name)
                else: F.append([q[3] for q in lg])
            F = np.array(F); print('      relaxation, geometry 1/3/5/10/20: ' + ' '.join(f'{q:.4f}' for q in np.exp(np.log(F).mean(0))) + f' | worst at the end {F[:, -1].max():.4f} | collapsed {len(dead)} {" ".join(dead)}   ({time.time() - t0:.0f} s)', flush=True)
    else:
        print('largest |T|, largest |Im|, largest amplification of a charge error over 1, 2, 3, 5 steps (2-norm): bond 0.2 | scalar 0.341 | none')
        for c in cases:
            if c['kind'] != 'random': continue
            b = D.Batch(sk, c['z'], c['x']); o = torch.ones(1, c['C'].shape[2], dtype=f8, device=dev); g = b.gam[0]; I = torch.eye(b.N, dtype=f8, device=dev)
            with torch.no_grad(): s = L.evaluate(b, c['C'], o, exact='newton'); X = Screen(M).chi(b, c['C'], dict(s, Res=s['Res'] @ s['Z']), c['mask'].to(f8))
            A = ((b.r[0] < 1.9) & (I == 0)).to(f8); Lp = 0.2 * (torch.diag(A.sum(1)) - A); out = []
            for G in (torch.linalg.solve(I + g @ Lp, g), 0.341 * g, 0 * g):
                T = (I - (I - X @ G) @ (I + X @ g)).cpu(); w = torch.linalg.eigvals(T); P = T; n = []
                for k in range(1, 6): n.append(float(torch.linalg.matrix_norm(P, 2))); P = P @ T
                out.append(f'{float(w.abs().max()):.2f} {float(w.imag.abs().max()):.0e} ' + '/'.join(f'{n[k - 1]:.2f}' for k in (1, 2, 3, 5)))
            print(f"{c['name']:20s} g {float(torch.linalg.eigvals((X @ g).cpu()).abs().max()):.2f}   " + '  |  '.join(out), flush=True)
    print(f'{time.time() - t0:.0f} s')
