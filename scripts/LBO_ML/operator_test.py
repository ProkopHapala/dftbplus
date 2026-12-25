#!/usr/bin/env python3
"""Does ONE set of numbers per molecule work for many perturbations (E22; second opinion §2)? Unlike capacity_test.py, the free numbers are common to all perturbations of the molecule and are tested on perturbations not used in the fit.
Classes: nuclei = moved atoms (noise and smooth, 0.1 Å), orbitals turned; electrons = random change of the orbitals inside the supports at the reference geometry; own = states after 1-3 own learned steps without mixing.
Reported: energy error left after one step / before it (geometric mean over 32 unseen perturbations). Run: python3 operator_test.py <iterations> <molecule> ['form|class' ...]"""
import sys, time
import numpy as np, torch
import torch_dftb as D, lo_torch as L, stencil as S
from capacity_test import Free
from stability_test import load
dev, f8 = 'cuda', torch.float64


class Common(Free):
    def __init__(self, base, b, C, mask, **kw): one = type('b', (), dict(r=b.r[:1])); super().__init__(base, one, C[:1], mask[:1], **kw)
    def forward(self, b, C, st, mask):
        n = C.shape[0]; keep = (self.d, self.g, self.f, self.B); self.__dict__['_x'] = None; ex = lambda p: p.expand(n, *p.shape[1:])
        R = mask * st['Res']; R = R + mask * (R @ self.B) if self.B is not None else R; N4, m = C.shape[1:]; N = N4 // 4; e = ((st['e'] + 8) / 8)[:, None]; G = self.base(b, C, dict(st, Res=R), mask)
        if len(self.d): G = G * torch.exp(torch.stack([self.d[0][..., 0]] + [self.d[0][..., 1]] * 3, 2).reshape(1, N4, m))
        if len(self.g): p = S.sk_blocks(ex(self.g[0] * self.near[..., None, None]), b.u); G = G - p[0] @ R - (p[1] @ R) * e
        if len(self.f): q = (self.f[0] * self.near[..., None, None, None]).permute(0, 1, 3, 2, 4, 5).reshape(1, N4, N4, 2); G = G - q[..., 0] @ R - (q[..., 1] @ R) * e
        return mask * G


if __name__ == '__main__':
    it, name = int(sys.argv[1]), sys.argv[2]; sk = D.SKTables(dev, f8); base, M = load('roll_800_J0.pt', dict(R='4', L='0', W='32', B='1', H='1', P='1', O='8')); kw = S.SOLVER[1]; rng = np.random.default_rng(3); gen = torch.Generator(dev).manual_seed(5); t0 = time.time()
    m = next(q for q in S.load_mols('test') if q['name'] == name); b0 = D.make_batch(sk, [m], dev, f8); Co, _ = b0.exact(); no = Co.shape[2]; o1 = torch.ones(1, no, dtype=f8, device=dev); C0 = L.localize(b0, Co, torch.tensor(m['lewis'], device=dev)[None], o1); mk = L.support(b0, C0, b0.hscc(b0.dq)[0], S.EPS, torch.tensor(m['home'], device=dev)[None]).repeat_interleave(4, 1).to(f8) * b0.ao[..., None]
    with torch.no_grad(): C0 = L.run(b0, C0 * mk, mk, o1, base, 30, exact=False, **kw)[0][-1]
    NT, NV = 96, 32; n = NT + NV; occ = torch.ones(n, no, dtype=f8, device=dev); mask = mk.expand(n, -1, -1); z = b0.z.expand(n, -1)
    x = torch.tensor(np.stack([L.deform(m['x'], ('noise', 'random')[k % 2], 0.1, rng) for k in range(n)]), device=dev, dtype=f8)
    def ref(x):
        E, g = zip(*[((q := D.Batch(sk, z[i:i + 32], x[i:i + 32])).exact()[1], q.gap) for i in range(0, n, 32)]); return torch.cat(E), torch.cat(g)
    data = {}
    with torch.no_grad():
        En, gap = ref(x); assert float(gap.min()) > 0.3, gap.min(); Q = torch.cat([L.local_rotation(b0.x, x[k:k + 1], b0.real, b0.r) for k in range(n)]); Cn = L.rotate(C0.expand(n, -1, -1), Q); data['nuclei'] = (x, Cn, En)
        x0 = b0.x.expand(n, -1, -1); E0 = b0.exact()[1].expand(n); W = -base(b0, C0, dict(e=L.evaluate(b0, C0, o1)['e'], Res=torch.ones_like(C0)), mk); V = torch.randn(n, *C0.shape[1:], device=dev, dtype=f8, generator=gen) * W * mk; V = V / V.pow(2).sum((1, 2), keepdim=True).sqrt(); a = 0.05 * no**0.5; data['electrons'] = (x0, C0 + a * V, E0)
        Co_ = []
        for i in range(0, n, 32): q = D.Batch(sk, z[i:i + 32], x[i:i + 32]); Cs = L.run(q, Cn[i:i + 32], mask[i:i + 32], occ[i:i + 32], M, 3, depth=0, exact=False, **kw)[0]; Cc = L.run(q, Cn[i:i + 32], mask[i:i + 32], occ[i:i + 32], base, 60, exact=False, **kw)[0][-1]; Co_.append(torch.stack([Cc[k] + 3 * (Cs[1 + k % 3][k] - Cc[k]) for k in range(len(q.z))]))      # error against the converged orbitals, times 3: otherwise it is as small as the truncation error
        data['own'] = (x, torch.cat(Co_), En)
    bat = {(k, i): D.Batch(sk, z[i:i + 32], v[0][i:i + 32]) for k, v in data.items() for i in range(0, n, 32)}
    def ratio(k, i, mod):
        C, E = data[k][1][i:i + 32], data[k][2][i:i + 32]; b = bat[k, i]; b.owner = None; Cs = L.run(b, C, mask[:32], occ[:32], mod, 1, exact=False, **kw)[0]; e = [(L.evaluate(b, c, occ[:32], exact=True)['E'] - E) for c in Cs]; return (e[1] / e[0]).clamp(min=1e-6), e[0]
    def test(mod):
        with torch.no_grad(): return {k: float(torch.exp(torch.log(ratio(k, NT, mod)[0]).mean())) for k in data}
    with torch.no_grad(): print(f'{name}: {b0.N} atoms, {no} orbitals, {int(mk.sum())} free coefficients, {3 * b0.N - 6} vibrations; energy error before the step [meV/atom]: ' + ', '.join(f'{k} {float(ratio(k, NT, base)[1].mean()) / b0.N * 1e3:.2f}' for k in data))
    show = lambda l, f, r, n_=0, bad=0: print(f'{l:26s} fitted on {f:10s} ' + '  '.join(f'{k} {v:.4f}' for k, v in r.items()) + f'   {n_} numbers, {time.time() - t0:.0f} s' + (f', {bad} skipped' if bad else ''), flush=True)
    with torch.no_grad(): fl = {k: float(torch.exp(torch.log(torch.clamp((L.evaluate(bat[k, NT], L.run(bat[k, NT], data[k][1][NT:], mask[:32], occ[:32], base, 60, exact=False, **kw)[0][-1], occ[:32], exact=True)['E'] - data[k][2][NT:]) / ratio(k, NT, base)[1], min=1e-6)).mean())) for k in data}
    show('60 mixed steps (floor)', '-', fl)
    show('14 numbers', '-', test(base)); show('network', '-', test(M))
    for lab, a, lr in (('diagonal', {}, 0.03), ('SK blocks 4 Å', dict(sk=1), 0.01), ('SK blocks 4 Å + B', dict(sk=1, B=True), 0.01), ('4x4 blocks 4 Å + B', dict(full=1, B=True), 0.01), ('4x4 blocks, all pairs + B', dict(full=1, B=True, R=99.), 0.01)):
        for f in ('nuclei', 'electrons', 'own', 'all'):
            if len(sys.argv) > 3 and f'{lab}|{f}' not in sys.argv[3:]: continue
            mod = Common(base, b0, C0, mk, **a); ps = list(mod.parameters()); opt = torch.optim.Adam(ps, lr=lr); bad = 0; cl = list(data) if f == 'all' else [f]
            for k in range(it):
                for g in opt.param_groups: g['lr'] = lr * min(1, (k + 1) / 20) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * k / it)))
                r, _ = ratio(cl[k % len(cl)], 32 * (k // len(cl) % 3), mod); loss = torch.log(r + 1e-5).mean(); opt.zero_grad(); loss.backward()
                if all(torch.isfinite(p.grad).all() for p in ps): opt.step()
                else: bad += 1
            show(lab, f, test(mod), sum(p.numel() for p in ps), bad)
