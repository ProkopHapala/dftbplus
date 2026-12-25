#!/usr/bin/env python3
"""Limit of ONE common operator per molecule with charge screening, for three objectives (E30; second review §9): energy, occupied space (density), forces. Moved atoms (0.1 Å), orbitals turned, one step.
Reported on 32 unseen perturbations, geometric mean of (after one step / before): energy error, density error, rms force error; and the force error itself [eV/Å].
Run: python3 operator_force.py <iterations> <molecule>"""
import sys, time
import numpy as np, torch
import torch_dftb as D, lo_torch as L, stencil as S
from stability_test import load
from screen_test import Screen
from screen_cheap import MODEL
from operator_test import Common
dev, f8 = 'cuda', torch.float64; KW = S.SOLVER[1]; B = 32

if __name__ == '__main__':
    it, name = int(sys.argv[1]), sys.argv[2]; sk = D.SKTables(dev, f8); base, M = load(*MODEL); rng = np.random.default_rng(3); t0 = time.time(); m = next(q for q in S.load_mols('test') if q['name'] == name); b0 = D.make_batch(sk, [m], dev, f8); Co, _ = b0.exact(); no = Co.shape[2]; o1 = torch.ones(1, no, dtype=f8, device=dev); C0 = L.localize(b0, Co, torch.tensor(m['lewis'], device=dev)[None], o1); mk = L.support(b0, C0, b0.hscc(b0.dq)[0], S.EPS, torch.tensor(m['home'], device=dev)[None]).repeat_interleave(4, 1).to(f8) * b0.ao[..., None]
    with torch.no_grad(): C0 = L.run(b0, C0 * mk, mk, o1, base, 30, exact=False, **KW)[0][-1]
    n = 4 * B; x = torch.tensor(np.stack([L.deform(m['x'], ('noise', 'random')[k % 2], 0.1, rng) for k in range(n)]), device=dev, dtype=f8); z = b0.z.expand(B, -1); occ, mask = o1.expand(B, -1), mk.expand(B, -1, -1); data = []
    def force(x, C, graph=False): y = x.detach().requires_grad_(True); return -torch.autograd.grad(L.evaluate(D.Batch(sk, z, y), C, occ, exact=True)['E'].sum(), y, create_graph=graph)[0]
    def dens(st, Cx): T = st['SC'].mT @ Cx; return no - (st['Z'] * (T @ T.mT)).sum((1, 2))
    for i in range(0, n, B):
        b = D.Batch(sk, z, x[i:i + B]); Cx, Ex = b.exact(tol=1e-8); C = L.rotate(C0.expand(B, -1, -1), torch.cat([L.local_rotation(b0.x, x[k:k + 1], b0.real, b0.r) for k in range(i, i + B)])); s = L.evaluate(b, C, occ, exact=True); Fx = force(b.x, Cx); data.append((b, C, Cx, Ex, Fx, (s['E'] - Ex).detach(), dens(s, Cx).detach(), (force(b.x, C) - Fx).pow(2).sum((1, 2)).detach()))
    def errs(mod, d, F=True, graph=False):
        b, C, Cx, Ex, Fx, e0, d0, f0 = d; b.owner = None; C1 = L.run(b, C, mask, occ, mod, 1, exact=False, **KW)[0][1]; s = L.evaluate(b, C1, occ, exact=True); return (s['E'] - Ex) / e0, dens(s, Cx) / d0, (force(b.x, C1, graph) - Fx).pow(2).sum((1, 2)) / f0 if F else None
    def show(lab, mod, extra=''):
        with torch.no_grad(): e, d, _ = errs(mod, data[3], False); b = data[3][0]; b.owner = None; C1 = L.run(b, data[3][1], mask, occ, mod, 1, exact=False, **KW)[0][1]
        f = (force(b.x, C1) - data[3][4]).pow(2).sum((1, 2)); g = lambda v: float(torch.exp(torch.log(v.clamp(min=1e-9)).mean())); print(f'{lab:44s} energy {g(e):.4f}  density {g(d):.4f}  force {g(f / data[3][7])**0.5:.4f}  = {g(f / b0.N)**0.5:.4f} eV/Å   {extra} ({time.time() - t0:.0f} s)', flush=True)
    print(f'{name}, {b0.N} atoms, scalar screening 0.341'); show('14 numbers', Screen(base, 'scalar', 0.341)); show('network (not fitted to this molecule)', Screen(M, 'scalar', 0.341)); show('converged in the supports: 40 steps', type('X', (), dict(__call__=lambda s, b, C, st, m: L.run(b, C, m, occ, base, 40, exact=False, **KW)[0][-1] - C - 0.5 * C * torch.diagonal(st['r'], dim1=1, dim2=2)[:, None]))())
    for form, a in (('SK blocks 4 Å + B', dict(sk=1, B=True)), ('4x4 blocks 4 Å + B', dict(full=1, B=True))):
        for obj in ('energy', 'density', 'force'):
            net = Common(base, b0, C0, mk, **a); mod = Screen(net, 'scalar', 0.341); ps = list(net.parameters()); opt = torch.optim.Adam(ps, lr=0.01); bad = 0
            for k in range(it):
                for g in opt.param_groups: g['lr'] = 0.01 * min(1, (k + 1) / 20) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * k / it)))
                r = errs(mod, data[k % 3], obj == 'force', True)[('energy', 'density', 'force').index(obj)]; loss = torch.log(r.clamp(min=0) + 1e-5).mean(); opt.zero_grad(); loss.backward()
                if all(torch.isfinite(p.grad).all() for p in ps): opt.step()
                else: bad += 1
            show(f'{form}, fitted to {obj}', mod, f'{bad} skipped' if bad else '')
