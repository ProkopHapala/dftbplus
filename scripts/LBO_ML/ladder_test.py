#!/usr/bin/env python3
"""Baseline ladder (IDEAS S8, first part): relaxation with ONE electronic step per geometry, all with the same start, supports, turning and bond screening. Is the network better than a few fitted numbers?
Per method: geometric mean over the molecules of the force error [eV/Å] at geometry 1, 3, 5, 10, 20, worst value at the last one, collapses.
Run: python3 ladder_test.py <geometry steps> <c> <model file:config> ..."""
import sys, time
import numpy as np, torch
import torch_dftb as D, lo_torch as L, stencil as S
from stability_test import load
from screen_test import Screen
from few_numbers import Few
from relax_test import relax, Repulsion
dev, f8 = 'cuda', torch.float64

if __name__ == '__main__':
    steps, c = int(sys.argv[1]), float(sys.argv[2]); sk = D.SKTables(dev, f8); rep = Repulsion(); check = [k for k in (1, 3, 5, 10, 20, 40) if k <= steps]; rng = np.random.default_rng(23); base = L.Fitted14(S.TH, dev, f8); t0 = time.time()
    def few(k): m = Few(base, k).to(dev); m.load_state_dict(torch.load(f'{D.ROOT}/few_{k}.pt', map_location=dev)); return m
    meth = [('14 numbers', base, 1), ('14 refitted', few('e'), 1), ('14 numbers + screening', Screen(base, 'bond', c), 1), ('14 refitted + screening', Screen(few('e'), 'bond', c), 1), ('14 coupled (A) + screening', Screen(few('A'), 'bond', c), 1), ('14 refitted + screening, 2 steps', Screen(few('e'), 'bond', c), 2)]
    for a in sys.argv[3:]: fn, cfg = a.split(':'); M = load(fn, dict(q.split('=') for q in cfg.split(',')))[1]; meth.append((fn[:-3] + ' + scr.', Screen(M, 'bond', c), 1))
    st = []
    for m in S.load_mols('test') + [D.load('helicene')]:
        b0 = D.make_batch(sk, [m], dev, f8, [L.deform(m['x'], 'random', 0.5, rng) + rng.normal(size=m['x'].shape) * 0.03]); Co, _ = b0.exact(); occ = torch.ones(1, Co.shape[2], dtype=f8, device=dev); C0 = L.localize(b0, Co, torch.tensor(m['lewis'], device=dev)[None], occ); mask = L.support(b0, C0, b0.hscc(b0.dq)[0], S.EPS, torch.tensor(m['home'], device=dev)[None]).repeat_interleave(4, 1).to(f8) * b0.ao[..., None]; st.append((m['name'], b0, C0 * mask, mask, occ))
    print(f'{len(st)} molecules, one start each; force error at geometry ' + '/'.join(map(str, check)))
    for lab, mod, nel in meth:
        F, E, dead = [], [], []
        for name, b0, C0, mask, occ in st:
            if hasattr(mod, 'key'): mod.key = None
            x, lg = relax(sk, rep, b0.z, b0.x, C0, mask, occ, mod, nel, steps, check)
            if x is None or not np.isfinite([q[3] for q in lg]).all(): dead.append(name); continue
            F.append([q[3] for q in lg]); E.append(lg[-1][2])
        F = np.array(F); print(f'{lab:34s} ' + ' '.join(f'{q:.4f}' for q in np.exp(np.log(F).mean(0))) + f' | worst at the end {F[:, -1].max():.4f}, energy error {max(E):.3f} meV/atom | collapsed {len(dead)} {" ".join(dead)}   ({time.time() - t0:.0f} s)', flush=True)
