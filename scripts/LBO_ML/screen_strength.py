#!/usr/bin/env python3
"""How strong must the one-number bond screening be (E24)? Extreme eigenvalues of the repeated step (without mixing, state after 3 learned steps) and relaxation with one step per geometry, for several c [e/eV per bond].
Run: python3 screen_strength.py <model file> <config> <c> <c> ..."""
import sys, time
import numpy as np, torch
import torch_dftb as D, lo_torch as L, stencil as S
from stability_test import load
from screen_test import Screen, table
from modes_test import Lin
from relax_test import relax, Repulsion
dev, f8 = 'cuda', torch.float64

if __name__ == '__main__':
    base, M = load(sys.argv[1], dict(q.split('=') for q in sys.argv[2].split(','))); sk = D.SKTables(dev, f8); rep = Repulsion(); mols = {m['name']: m for m in S.load_mols('test')}; cases = S.test_cases(); small = [c for c in cases if not c['big'] or c['name'] == 'helicene']; t0 = time.time(); start = {}; rng = np.random.default_rng(11)
    for name in ('test_peptide', 'test_sugar', 'test_dye', 'test_cyanine_like', 'helicene'):      # same start geometries as in split_test.py
        m = mols.get(name) or D.load(name); b0 = D.make_batch(sk, [m], dev, f8, [L.deform(m['x'], 'random', 0.5, rng) + rng.normal(size=m['x'].shape) * 0.03]); Co, _ = b0.exact(); occ = torch.ones(1, Co.shape[2], dtype=f8, device=dev); C0 = L.localize(b0, Co, torch.tensor(m['lewis'], device=dev)[None], occ); mask = L.support(b0, C0, b0.hscc(b0.dq)[0], S.EPS, torch.tensor(m['home'], device=dev)[None]).repeat_interleave(4, 1).to(f8) * b0.ao[..., None]; start[name] = (b0, C0 * mask, mask, occ)
    for lab, mod in [(f'c = {c}', Screen(M, 'bond', float(c))) for c in sys.argv[3:]] + [('exact', Screen(M))]:
        table(lab, mod, small)
        for name in ('test_dye', 'test_cyanine_like', 'helicene'):
            c = next(q for q in cases if q['name'] == name and q['kind'] == 'random'); line = ''
            if lab != 'exact':
                with torch.no_grad(): Cs = L.run(D.Batch(sk, c['z'], c['x']), c['C'], c['mask'].to(f8), torch.ones(1, c['C'].shape[2], dtype=f8, device=dev), M, 3, exact=False, **S.SOLVER[1])[0][-1]
                w, _ = Lin(sk, c, mod, base, {}, False, Cs).modes(4); line = 'eigenvalues ' + ' '.join(f'{x.real:+.2f}' for x in w)
            b0, C0, mask, occ = start[name]; mod.key = None; x, lg = relax(sk, rep, b0.z, b0.x, C0, mask, occ, mod, 1, 40, (5, 10, 20, 30, 40)); print(f'   {name:18s} {line:42s} relaxation, 1 step, force error at 5/10/20/30/40: ' + ' '.join(f'{q[3]:.4f}' for q in lg) + (' FAILED' if x is None else ''), flush=True)
    print(f'{time.time() - t0:.0f} s')
