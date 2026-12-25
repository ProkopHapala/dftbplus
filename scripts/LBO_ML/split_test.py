#!/usr/bin/env python3
"""Separate the response to moving atoms from the correction of old electronic errors (E21; second opinion §1). ONE electronic step per geometry:
  dC = -M_safe Res - (M_learned - M_safe) (Res - Res_old),   Res_old = residual left at the previous geometry, turned with the atoms. At fixed geometry the learned part vanishes.
Relaxation as in relax_test.py. Run: python3 split_test.py <model file> <config> [geometry steps] [molecule ...]"""
import sys, time
import numpy as np, torch
import torch_dftb as D, lo_torch as L, stencil as S
from relax_test import relax, Repulsion
from stability_test import load
from screen_test import Screen
CS = (0.0738, 0.0765)      # e/eV per bond, from screen_test.py: 14 numbers, learned
dev, f8 = 'cuda', torch.float64


class Split:
    def __init__(self, safe, learned, damp=1.0): self.safe, self.learned, self.damp, self.old = safe, learned, damp, None
    def turn(self, b, C, occ, Q):
        with torch.no_grad(): st = L.evaluate(b, C, occ, exact='newton'); self.old = L.rotate(st['Res'] @ st['Z'], Q)
    def __call__(self, b, C, st, mask):
        G = self.damp * self.safe(b, C, st, mask)
        if self.old is not None: s = dict(st, Res=st['Res'] - self.old); G = G + self.learned(b, C, s, mask) - self.damp * self.safe(b, C, s, mask); self.old = None      # only in the first step at a new geometry
        return G


if __name__ == '__main__':
    base, M = load(sys.argv[1], dict(q.split('=') for q in sys.argv[2].split(','))); steps = int(sys.argv[3]) if len(sys.argv) > 3 else 20; SCR = 'screen' in sys.argv; names = [q for q in sys.argv[4:] if q != 'screen'] or ['test_peptide', 'test_sugar', 'test_dye', 'test_cyanine_like', 'helicene']
    sk = D.SKTables(dev, f8); rep = Repulsion(); mols = {m['name']: m for m in S.load_mols('test')}; rng = np.random.default_rng(11); check = [k for k in (1, 3, 5, 10, 20, 40, 60) if k <= steps]; t0 = time.time()
    for name in names:
        m = mols.get(name) or D.load(name); b0 = D.make_batch(sk, [m], dev, f8, [L.deform(m['x'], 'random', 0.5, rng) + rng.normal(size=m['x'].shape) * 0.03]); Co, _ = b0.exact(); occ = torch.ones(1, Co.shape[2], dtype=f8, device=dev); C0 = L.localize(b0, Co, torch.tensor(m['lewis'], device=dev)[None], occ); mask = L.support(b0, C0, b0.hscc(b0.dq)[0], S.EPS, torch.tensor(m['home'], device=dev)[None]).repeat_interleave(4, 1).to(f8) * b0.ao[..., None]; C0 = C0 * mask
        full = lambda x: float(D.Batch(sk, b0.z, x).exact()[1]) + float(rep(b0.z[0], x[0])); xr, lg = relax(sk, rep, b0.z, b0.x, Co, mask, occ, None, 0, steps, check); Er = full(xr); print(f'{name}, {b0.N} atoms; exact relaxation: largest force ' + ' '.join(f'{q[1]:.3f}' for q in lg), flush=True)
        variants = ((('learned + screening, 1', Screen(M, 'bond', CS[1]), 1), ('learned + exact scr., 1', Screen(M), 1), ('split + screening, 1', Split(Screen(base, 'bond', CS[0]), Screen(M, 'bond', CS[1])), 1), ('learned + screening, 2', Screen(M, 'bond', CS[1]), 2)) if SCR else (('14 numbers, 1 step', base, 1), ('learned, 1 step', M, 1), ('split, 1 step', Split(base, M), 1), ('split, safe part x 0.7', Split(base, M, 0.7), 1), ('split, safe part x 0.4', Split(base, M, 0.4), 1), ('14 numbers, 2 steps', base, 2), ('split, then 14 numbers', Split(base, M), 2), ('learned, 2 steps', M, 2)))
        for lab, mod, nel in variants:
            x, lg = relax(sk, rep, b0.z, b0.x, C0, mask, occ, mod, nel, steps, check)
            if x is None: print(f'   {lab:24s} FAILED at geometry {lg[-1][0]}; force error before ' + ' '.join(f'{q[3]:.4f}' for q in lg[:-1]), flush=True); continue
            print(f'   {lab:24s} force error at {"/".join(str(q[0]) for q in lg)}: ' + ' '.join(f'{q[3]:.4f}' for q in lg) + ' | energy error ' + ' '.join(f'{q[2]:.3f}' for q in lg) + f' | own force {lg[-1][1]:.3f} | final geometry {(full(x) - Er) / b0.N * 1e3:+.3f} meV/atom', flush=True)
    print(f'{time.time() - t0:.0f} s')
