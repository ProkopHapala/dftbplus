#!/usr/bin/env python3
"""How far do a few fitted numbers get if the orbitals are coupled through the occupied Hamiltonian (E23; second opinion §4)?
  dC = - sum_k D_k Res B_k,   D_k one number per element and s/p,   A' = (A Z + 8)/8 (occupied Hamiltonian in units of the 14-number model)
  e : B = 1, diag(A')  (the 14 numbers, refitted)    A : 1, A'    eo : 1, diag(A'), off-diagonal part    A2 : 1, A', A'^2    A3 : up to A'^3
Same training and tests as train_roll.py with J=0. Run: python3 few_numbers.py <iterations> <variant> ..."""
import sys, time
import numpy as np, torch
import torch_dftb as D, lo_torch as L, stencil as S
from train_roll import references, on_training, stability, KW, FLOOR
from screen_test import Screen
dev, f8 = 'cuda', torch.float64


class Few(torch.nn.Module):
    K = dict(e=2, A=2, eo=3, A2=3, A3=4)                                  # 'e:0.34' = trained with scalar screening of that strength
    def __init__(self, base, kind): super().__init__(); self.kind = kind; t = base.t[:, [0, 1]].clone(); t = torch.cat([t, torch.zeros(4, 2, self.K[kind] - 2, dtype=f8, device=dev)], -1); t[..., 2:] += t[..., 1:2] if kind == 'eo' else 0; self.t = torch.nn.Parameter(t)
    def forward(self, b, C, st, mask):
        t = self.t[:, [0, 1, 1, 1]][b.z.clamp(min=0)].flatten(1, 2); R = mask * st['Res']; m = R.shape[-1]; I = torch.eye(m, dtype=R.dtype, device=dev); A = (st['A'] @ st['Z'] + 8 * I) / 8; dg = torch.diagonal(A, dim1=1, dim2=2)[:, None]
        X = [R, R * dg] if self.kind in ('e', 'eo') else [R, R @ A]
        if self.kind == 'eo': X.append(R @ (A * (1 - I)))
        while len(X) < self.K[self.kind]: X.append(X[-1] @ A)
        return -sum(t[..., k:k + 1] * x for k, x in enumerate(X))


def fit(kind, refs, iters, lr=2e-3):
    kind, _, al = kind.partition(':'); net = Few(L.Fitted14(S.TH, dev, f8), kind).to(dev); opt = torch.optim.Adam(net.parameters(), lr=lr); mod = Screen(net, 'scalar', float(al)) if al else net; bad = 0
    for it in range(iters):
        for g in opt.param_groups: g['lr'] = lr * min(1, (it + 1) / 20) * 0.5 * (1 + np.cos(np.pi * it / iters))
        b, C, m, o, Cx, Ex, good = refs[it % len(refs)]; nat = (b.z >= 0).sum(1); st = []; L.run(b, C, m, o, mod, 1, exact=False, on_state=st.append, **KW); den = lambda s: o.sum(1) - (s['Z'] * ((T := s['SC'].mT @ Cx) @ T.mT)).sum((1, 2)); e = [s['E'] - Ex for s in st]; d = [den(s) for s in st]
        q = ((e[1].clamp(min=0) + FLOOR * nat) / (e[0].clamp(min=0) + FLOOR * nat).detach()).sqrt() + ((d[1].clamp(min=0) + 1e-6 * nat) / (d[0].clamp(min=0) + 1e-6 * nat).detach()).sqrt(); loss = (q.clamp(max=20) * good).sum() / good.sum(); opt.zero_grad(); loss.backward()
        if torch.isfinite(net.t.grad).all(): opt.step()
        else: bad += 1
    return mod, bad


if __name__ == '__main__':
    iters = int(sys.argv[1]); cases = S.test_cases(); pool = torch.load(f'{D.ROOT}/pool.pt', map_location=dev, weights_only=False); refs, _ = references(pool, 20, 32, 1); new, _ = references(pool, 4, 32, 77); print('force error [eV/Å]: training molecules, steps 1 2 | 10 unseen, steps 1 2 3 | 4 larger, steps 1 2 3 | 10 steps without mixing: failures of 40, energy error [meV/atom]')
    for kind in ['14'] + sys.argv[2:]:
        t0 = time.time(); mod, bad = (L.Fitted14(S.TH, dev, f8), 0) if kind == '14' else fit(kind, refs, iters)
        if kind != '14': torch.save(getattr(mod, 'mod', mod).state_dict(), f'{D.ROOT}/few_' + kind.replace(':', '_a') + '.pt')
        nn = 7 * Few.K.get(kind.split(':')[0], 2); a, r, s = on_training(mod, new), S.evaluate_model(mod, cases, S=1), stability(mod, cases); print(f'{kind:4s} ' + ' '.join(f'{x:.4f}' for x in a) + ' | ' + ' | '.join(' '.join(f'{r[k][1][j]:.4f}' for j in (1, 2, 3)) for k in (False, True)) + f' | {s[0]}, {s[1]:.3f}   ({nn} numbers, {bad} skipped, {time.time() - t0:.0f} s)', flush=True)
