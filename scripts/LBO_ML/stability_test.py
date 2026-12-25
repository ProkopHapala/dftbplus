#!/usr/bin/env python3
"""Is the electronic step stable when repeated at a FIXED geometry? Energy error [meV/atom] and largest |1-O| after 1, 5, 10, 20, 40 steps, with and without mixing (depth 2 / 0), for several pushes towards orthogonality.
Run: python3 stability_test.py <model file> <config>"""
import sys
import numpy as np, torch
import torch_dftb as D, lo_torch as L, stencil as S
dev, f8 = 'cuda', torch.float64


def load(fn, cfg):
    g = lambda k, d=0: int(cfg.get(k, d)); base = L.Fitted14(S.TH, dev, f8); M = S.Stencil(base, float(cfg.get('R', 4)), g('W', 32), g('L', 1), H=g('H'), P=g('P'), G=g('G'), F=g('F'), N=g('N', 1), B=g('B'), O=g('O')).to(dev).double(); M.load_state_dict(torch.load(f'{D.ROOT}/{fn}', map_location=dev)); return base, M


if __name__ == '__main__':
    base, M = load(sys.argv[1], dict(q.split('=') for q in sys.argv[2].split(','))); sk = D.SKTables(dev, f8); ks = (1, 5, 10, 20, 40)
    for c in S.test_cases():
        if c['kind'] != 'random' or c['name'] not in ('test_dye', 'test_peptide', 'test_cyanine_like', 'helicene'): continue
        b = D.Batch(sk, c['z'], c['x']); occ = torch.ones(1, c['C'].shape[2], dtype=f8, device=dev); m = c['mask'].to(f8); print(c['name'])
        for lab, mod in (('14 numbers', base), ('learned', M)):
            for depth in (2, 0):
                for orth in (0.0, 0.2):
                    C, out, st = c['C'], [], dict(S.SOLVER[1], orth=orth)
                    with torch.no_grad():
                        try: Cs = L.run(b, C, m, occ, mod, max(ks), depth=depth, exact=False, **st)[0]
                        except torch._C._LinAlgError: Cs = None
                        for k in ks:
                            if Cs is None or not torch.isfinite(Cs[k]).all() or Cs[k].abs().max() > 5: out.append('FAILED'); continue
                            r = float((torch.eye(C.shape[2], dtype=f8, device=dev) - Cs[k][0].T @ b.S[0] @ Cs[k][0]).abs().max())
                            try: out.append(f'{float(L.evaluate(b, Cs[k], occ, exact=True)["E"][0] - c["E"][0]) / b.N * 1e3:.3f} ({r:.2f})')
                            except torch._C._LinAlgError: out.append('SINGULAR')
                    print(f'   {lab:11s} {"mixing   " if depth else "no mixing"} orth {orth}: ' + '  '.join(out), flush=True)
