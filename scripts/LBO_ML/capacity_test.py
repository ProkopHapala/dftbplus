#!/usr/bin/env python3
"""Can ONE step reach the exact solution in principle? The outputs of the network are replaced by free numbers, optimized for every molecule separately on its own energy.
Error after one step against the exact solution. Run: python3 capacity_test.py [iterations] [nets: how well networks memorize 24 molecules] [why: with name tags]"""
import sys, time
import numpy as np, torch
import torch_dftb as D, lo_torch as L, stencil as S
dev, f8 = 'cuda', torch.float64


class Free(torch.nn.Module):
    """dC = -(diagonal of the 14 numbers) x (factors per atom, orbital, s/p) Res - blocks Res;  optional: second pass with frozen charges, or coupling matrix B_ij, or anything (free dC)."""
    def __init__(self, base, b, C, mask, sk=0, full=0, R=4.0, passes=1, B=False, factors=True, dC=False, chan=2):
        super().__init__(); n, N, m = C.shape[0], C.shape[1] // 4, C.shape[2]; z = lambda *s: torch.nn.Parameter(torch.zeros(*s, device=dev, dtype=f8)); self.base, self.passes = base, passes; self.near = ((b.r < R) & b.real[:, :, None] & b.real[:, None]).to(f8) if hasattr(b, 'real') else (b.r < R).to(f8)
        self.d = torch.nn.ParameterList([z(n, N, m, 2) for _ in range(passes if factors else 0)]); self.g = torch.nn.ParameterList([z(n, N, N, 5, 2) for _ in range(passes if sk else 0)]); self.f = torch.nn.ParameterList([z(n, N, N, 4, 4, chan) for _ in range(passes if full else 0)]); self.B = z(n, m, m) if B else None; self.dC = z(*C.shape) if dC else None
    def one(self, k, b, C, st, Rm, mask):
        n, N4, m = C.shape; N = N4 // 4; e = ((st['e'] + 8) / 8)[:, None]; s2 = dict(st, Res=Rm); G = self.base(b, C, s2, mask)
        if len(self.d): G = G * torch.exp(torch.stack([self.d[k][..., 0]] + [self.d[k][..., 1]] * 3, 2).reshape(n, N4, m))
        if len(self.g): p = S.sk_blocks(self.g[k] * self.near[..., None, None], b.u); G = G - p[0] @ Rm - (p[1] @ Rm) * e
        if len(self.f):
            q = (self.f[k] * self.near[..., None, None, None]).permute(0, 1, 3, 2, 4, 5).reshape(n, N4, N4, -1); G = G - q[..., 0] @ Rm
            if q.shape[-1] > 1: G = G - (q[..., 1] @ Rm) * e
        return mask * G
    def forward(self, b, C, st, mask):
        if self.dC is not None: return mask * self.dC
        R0 = mask * st['Res']
        if self.B is not None: R0 = R0 + mask * (st['Res'] @ self.B)
        X = self.one(0, b, C, st, R0, mask)
        for k in range(1, self.passes): X = X + self.one(k, b, C, st, mask * (st['Res'] + (st['H'] @ X - b.S @ X @ (st['Z'] @ st['A'])) @ st['Z']), mask)     # residual after the first pass at frozen charges: one more H X, S X
        return X


def fit(model, b, C, mask, occ, Ex, it, lr, sel=slice(None)):
    ps = [p for p in model.parameters()]; opt = torch.optim.Adam(ps, lr=lr); kw = S.SOLVER[1]; bad = 0
    for i in range(it):
        for g in opt.param_groups: g['lr'] = lr * min(1, (i + 1) / 20) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * i / it)))
        if hasattr(b, 'owner'): b.owner = None
        Cs, Es = L.run(b, C, mask, occ, model, 1, **kw); err = (Es[1] - Ex) / (Es[0] - Ex); loss = torch.log(err.clamp(min=0) + 1e-5)[sel].sum(); opt.zero_grad(); loss.backward()
        if all(p.grad is None or torch.isfinite(p.grad).all() for p in ps): opt.step()
        else: bad += 1
    if bad: print(f'  {bad} of {it} iterations skipped: non-finite gradient')
    if hasattr(b, 'owner'): b.owner = None
    with torch.no_grad(): return L.run(b, C, mask, occ, model, 1, **kw)[0][1]


if __name__ == '__main__':
    it = int(sys.argv[1]) if len(sys.argv) > 1 else 400; sk = D.SKTables(dev, f8); pool = torch.load(f'{D.ROOT}/pool.pt', map_location=dev, weights_only=False); gen = torch.Generator(dev).manual_seed(7); base = L.Fitted14(S.TH, dev, f8)
    with torch.no_grad(): b, C, mask, occ = pool.sample(D.SKTables(dev, torch.float32), 24, gen); C, mask = C.to(f8), mask.to(f8); occ = occ.to(f8); b = D.Batch(sk, b.z, b.x.to(f8)); Cx, Ex = b.exact(); k = Cx.shape[2]; assert float(occ[..., k:].abs().sum()) == 0; C, mask, occ = C[..., :k], mask[..., :k], occ[..., :k]
    keep = b.gap > 0.5; print(f'{int(keep.sum())} of 24 training-type molecules, {float(b.nocc.double().mean()):.0f} orbitals on average, one step; energy [meV/atom] / rms force [eV/Å], geometric mean; worst molecule; largest |1-O|'); nat = (b.z >= 0).sum(1); Fx = L.forces(sk, b.z, b.x, Cx, occ)
    def report(lab, Cn, n=0, t=0, sel=slice(None)):
        E = ((L.evaluate(b, Cn, occ, exact=True)['E'] - Ex) / nat * 1e3).clamp(min=1e-5)[keep][sel]; F = ((L.forces(sk, b.z, b.x, Cn, occ) - Fx).pow(2).sum((1, 2)) / nat).sqrt()[keep][sel]; r = float(L.evaluate(b, Cn, occ)['r'].abs().max()); g = lambda q: float(torch.exp(torch.log(q).mean())); print(f'{lab:58s} {g(E):8.4f} / {g(F):.4f}   worst {float(E.max()):7.3f} / {float(F.max()):.4f}   {r:.2f}   {n} numbers per molecule, {t:.0f} s', flush=True)
    report('start', C); M = S.Stencil(base, 4., 16, 0, 1, 0, 0, 1, 1).to(dev).double(); M.load_state_dict(torch.load(f'{D.ROOT}/stencil_R4_L0_H1_P1_W16_S1_lossE.pt', map_location=dev))
    with torch.no_grad(): c1 = L.run(b, C, mask, occ, M, 1, **S.SOLVER[1])[0][1]; H = b.hscc(L.evaluate(b, C, occ, exact=True)['dq'])[0]; Li = torch.linalg.inv(torch.linalg.cholesky(b.S)); U = torch.linalg.eigh(Li @ H @ Li.mT)[1]; ca = (Li.mT @ U)[:, :, :C.shape[2]] * occ[:, None]
    report('trained network', c1); report('full diagonalization, start charges', ca)
    if 'control' in sys.argv:                                     # wide and long, WITHOUT tags
        for lab, L_ in (('no tags, width 96, 3x longer', 0), ('no tags, neighbour sum L=1, width 96, 3x longer', 1)): t0 = time.time(); torch.manual_seed(0); m = S.Stencil(base, W=96, L=L_, R=4., v=1, H=1, P=1, B=1).to(dev).double(); report(f'24 mol: {lab}', fit(m, b, C, mask, occ, Ex, 3 * it, 5e-3), sum(p.numel() for p in m.parameters()) // 24, time.time() - t0)
        sys.exit()
    if 'why' in sys.argv:                                         # why can a network not memorize? random name tags for atoms / orbitals remove every conflict between equal inputs
        assert keep.all(); g = torch.Generator(dev).manual_seed(3); ta, to = (torch.randn(24, k, 128, device=dev, dtype=f8, generator=g) for k in (b.z.shape[1], C.shape[2])); K = dict(R=4., v=1, H=1, P=1, B=1)
        for lab, W, L_, a, o, k, f in (('present', 32, 0, 0, 0, 24, 1), ('atom tags', 32, 0, 1, 0, 24, 1), ('atom + orbital tags', 32, 0, 1, 1, 24, 1), ('present', 32, 0, 0, 0, 1, 1), ('atom + orbital tags', 32, 0, 1, 1, 1, 1), ('neighbour sum L=1', 32, 1, 0, 0, 24, 1), ('present, 3x longer', 32, 0, 0, 0, 24, 3), ('atom + orbital tags, width 96, 3x longer', 96, 0, 1, 1, 24, 3)):
            for nm, q in (('tag_atom', ta if a else None), ('tag_orb', to if o else None)):
                if q is not None: setattr(b, nm, q)
                elif hasattr(b, nm): delattr(b, nm)
            t0 = time.time(); torch.manual_seed(0); m = S.Stencil(base, W=W, L=L_, **K).to(dev).double(); s = slice(0, k); report(f'{k:2d} mol: {lab}', fit(m, b, C, mask, occ, Ex, it * f, 5e-3, s), sum(p.numel() for p in m.parameters()) // k, time.time() - t0, s)
        sys.exit()
    if 'nets' in sys.argv:
        for lab, F, N in (('present', 0, 1), ('sees the residual', 1, 1), ('2 passes', 0, 2), ('sees the residual, 2 passes', 1, 2)): t0 = time.time(); torch.manual_seed(0); m = S.Stencil(base, 4., 32, 0, 1, 0, 0, 1, 1, 0, F, N).to(dev).double(); report(f'network, width 32, these 24 only: {lab}', fit(m, b, C, mask, occ, Ex, it, 5e-3), 0, time.time() - t0)
        sys.exit()
    for lab, kw, lr in (('any dC inside the supports (limit of truncation)', dict(dC=True), 3e-3), ('diagonal factors only', {}, 0.03), ('present form: factors + 5 SK numbers x 2, 4 Å', dict(sk=1), 0.01), ('  same, without limit of range', dict(sk=1, R=99.), 0.01), ('general 4x4 blocks x 2, 4 Å', dict(full=1), 0.01), ('present form + free B_ij', dict(sk=1, B=True), 0.01), ('present form, 2 passes at frozen charges', dict(sk=1, passes=2), 0.01)):
        t0 = time.time(); m = Free(base, b, C, mask, **kw); report(lab, fit(m, b, C, mask, occ, Ex, it, lr), sum(p.numel() for p in m.parameters()) // 24, time.time() - t0)
    for W in (16, 64):
        t0 = time.time(); torch.manual_seed(0); m = S.Stencil(base, 4., W, 0, 1, 0, 0, 1, 1).to(dev).double(); report(f'network, width {W}, trained on these 24 only', fit(m, b, C, mask, occ, Ex, 2 * it, 5e-3), 0, time.time() - t0)
