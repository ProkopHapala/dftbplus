#!/usr/bin/env python3
"""Short training of the learned step on small molecules, everything on the GPU, data made on the fly, tested on larger unseen systems.
No reference solution enters the loss: loss = sum_k w_k (E_k - E_b) / (E_0 - E_b), E_k = total energy after k learned steps (variational: lower is better),
E_b = energy after 6 steps of the fixed 14-number model, only a scale. Model = 14-number model * exp(net) + pair table + charge response, all corrections start at zero.
Run: python3 train_guess.py [seconds=100] [batch=24] [parts: any of n,p,q = net, pair table, charge response] [short: smaller test]"""
import sys, time
import numpy as np, torch
import torch_dftb as D, lo_torch as L
dev = 'cuda'; f4 = torch.float32; EPS = 1e-4
SMALL = ['benzene', 'pyridine', 'pyrrole', 'azaindol', 'benzoic_acid', 'butandiol', 'uracil', 'thymine', 'citosine', 'adenine', 'guanine', 'CHONH2', 'diamin_C4', 'terephthalic_acid', 'formic_dimer', 'nNonan', 'adenine-thymine', 'PTCDI', 'pyridone_dimer', 'benzoicamid_dimer', 'porphirin', 'PTCDA', 'pentacene', 'dicarboxylic', 'polyyne_N']
TEST = ['ribbon6_N', 'GC_stack7', 'helicene', 'polyacetylene_N']


class Learned(torch.nn.Module):
    """dC = -M Res on the support. Inputs are invariants of the pair (atom, orbital), outputs scale the s and the p part: rotational covariance is exact.
    Pair table: Slater-Koster blocks from neighbours up to RP, applied to the residual INSIDE the support. q: answer to the charge change that the step itself causes."""
    RP, NR = 3.2, 8
    def __init__(self, base, parts='npq', width=32):
        super().__init__(); self.base, self.parts = base, parts; self.emb = torch.nn.Parameter(0.3 * torch.randn(4, 6)); self.net = torch.nn.Sequential(torch.nn.Linear(6 + 7, width), torch.nn.SiLU(), torch.nn.Linear(width, width), torch.nn.SiLU(), torch.nn.Linear(width, 3))
        torch.nn.init.zeros_(self.net[-1].weight); torch.nn.init.zeros_(self.net[-1].bias); self.tab = torch.nn.Parameter(torch.zeros(4, 4, self.NR, 4, 2)); self.chg = torch.nn.Parameter(torch.zeros(4))

    def pair_matrix(self, b):
        z = b.z.clamp(min=0); B, N = z.shape; r = b.r; c = torch.linspace(0.9, self.RP, self.NR, device=r.device, dtype=r.dtype); f = torch.exp(-((r[..., None] - c) / 0.35)**2) * ((1 - (r / (self.RP + 0.5))**2).clamp(min=0)**2)[..., None]
        T = self.tab.to(r.dtype)[z[:, :, None], z[:, None]]; g = torch.einsum('bijn,bijnkq->bijkq', f, T); gt = g.transpose(1, 2); u = b.u; I = torch.eye(3, device=r.device, dtype=r.dtype); out = []
        for q in (0, 1):
            ss, ps, pp = (0.5 * (g + gt)[..., k, q] for k in (0, 2, 3)); sp = g[..., 1, q]; ps_ = gt[..., 1, q]; M = torch.zeros(B, N, N, 4, 4, device=r.device, dtype=r.dtype)
            M[..., 0, 0] = ss; M[..., 0, 1:] = sp[..., None] * u; M[..., 1:, 0] = -ps_[..., None] * u; M[..., 1:, 1:] = (ps - pp)[..., None, None] * u[..., :, None] * u[..., None, :] + pp[..., None, None] * I; out.append(M.permute(0, 1, 3, 2, 4).reshape(B, 4 * N, 4 * N))
        return out

    def forward(self, b, C, st, mask):
        G = self.base(b, C, st, mask); z = b.z.clamp(min=0); B, N4, m = C.shape; N = N4 // 4; e = st['e']
        if 'n' in self.parts:
            C4 = C.reshape(B, N, 4, m)**2; ws, wp = C4[:, :, 0], C4[:, :, 1:].sum(2); o = torch.ones_like(ws); g = lambda x: (torch.log10(x + 1e-6) + 3) / 3; co = torch.exp(-((b.r - 1.0) / 0.5).clamp(min=0)**2).sum(-1) / 4; s_i = ws.sum(1, keepdim=True)
            F = torch.stack([g(ws), g(wp), ((e + 10) / 8)[:, None] * o, s_i * o, st['dq'][..., None] * 2 * o, (st['v'][:, ::4])[..., None] / 4 * o, co[..., None] * o], -1); out = self.net(torch.cat([self.emb.to(C.dtype)[z][:, :, None].expand(B, N, m, 6), F], -1))
            G = G * torch.exp(torch.stack([out[..., 0]] + [out[..., 1]] * 3, 2).reshape(B, N4, m).clamp(-3, 3))
        if 'p' in self.parts:
            if getattr(b, 'pm', None) is None or b.pm_owner is not self: b.pm = self.pair_matrix(b); b.pm_owner = self
            R = mask * st['Res']; x = ((e + 8) / 8)[:, None]; G = G - b.pm[0] @ R - (b.pm[1] @ R) * x
        if 'q' in self.parts:                                                                           # first-order charges of the step -> potential -> correction
            dq = b.atoms(4 * (mask * G * st['SC']).sum(-1)); v = (b.gam @ dq[..., None]).repeat_interleave(4, 1); vi = (v * C * st['SC']).sum(1, keepdim=True); G = G + self.base(b, C, dict(e=e, Res=(v - vi) * st['SC']), mask) * self.chg.to(C.dtype)[z].repeat_interleave(4, 1)[..., None]
        return G


class Pool:
    """Localized converged states of all training molecules, `nv` distorted variants of each, kept on the GPU (a few MB)."""
    def __init__(self, sk, names, nv=3, seed=0):
        rng = np.random.default_rng(seed); mols, xs = [], []
        for nm in names:
            m = D.load(nm)
            for v in range(nv): mols.append(m); xs.append(m['x'] if v == 0 else L.deform(m['x'], 'random', 0.15, rng) + rng.normal(size=m['x'].shape) * 0.02)
        dt = torch.float64; b = D.make_batch(sk, mols, dev, dt, xs); Co, E = b.exact(); m = Co.shape[2]; occ = (torch.arange(m, device=dev)[None] < b.nocc[:, None]).to(dt); lew, home = np.zeros((len(mols), 4 * b.N, m)), np.zeros((len(mols), m, 2), int)
        for i, q in enumerate(mols): a, k = q['lewis'].shape; lew[i, :a, :k] = q['lewis']; home[i, :k] = q['home']
        A = Co.mT @ (b.S @ torch.tensor(lew, device=dev)); smin = torch.linalg.svdvals(A + torch.diag_embed(1 - occ)).amin(1); C = L.localize(b, Co, torch.tensor(lew, device=dev), occ); keep = L.support(b, C, b.hscc(b.dq)[0], EPS, torch.tensor(home, device=dev)); self.mask = (keep.repeat_interleave(4, 1) * b.ao[..., None] * occ[:, None]).to(f4)
        ok = (b.gap > 0.5) & (occ.sum(1) == b.nocc) & (smin > 0.1); [print(f'  Lewis start of {names[i // nv]} misses occupied space: smallest singular value {float(smin[i]):.1e}') for i in torch.nonzero(smin <= 0.1)[:, 0].tolist()]; print(f'pool: {len(mols)} states of {len(names)} molecules, {b.N} atoms padded, SCF residual {b.scf_residual:.0e}, {int((~ok).sum())} dropped (gap < 0.5 eV or bad Lewis start)'); self.ok = torch.nonzero(ok)[:, 0]
        self.z, self.x, self.r, self.real, self.C, self.occ = b.z, b.x.to(f4), b.r.to(f4), b.real, C.to(f4) * self.mask, occ.to(f4); self.bond = (b.r < L.RC)

    def sample(self, sk, B, gen, rich=False):
        """New geometry: smooth random strain (linear + quadratic field) scaled to a largest bond change of 0.005 - 0.08 Å and at most 1 Å displacement, plus 0 - 0.03 Å noise.
        rich: all wavelengths: smooth part up to 0.10 Å bond change, plus 4 random waves of wavelength 2.5 - 12 Å (0 - 0.06 Å), plus noise of 0 - 0.06 Å rms per coordinate."""
        i = self.ok[torch.randint(len(self.ok), (B,), device=dev, generator=gen)]; self.last = i; x, real = self.x[i], self.real[i][..., None].to(f4); n = lambda *s: torch.randn(*s, device=dev, generator=gen); u = lambda *s: torch.rand(*s, device=dev, generator=gen)
        c = (x * real).sum(1, keepdim=True) / real.sum(1, keepdim=True); y = (x - c) * real; ln = y.norm(dim=-1).amax(1)[:, None, None]; d = (y @ n(B, 3, 3) + 0.7 * torch.einsum('bna,bnc,bkac->bnk', y, y, n(B, 3, 3, 3)) / ln) * real
        if rich:
            k = n(B, 4, 3); k = k / k.norm(dim=-1, keepdim=True) * 2 * np.pi / (2.5 * 4.8**u(B, 4, 1)); wave = torch.einsum('bnw,bwc->bnc', torch.sin(torch.einsum('bna,bwa->bnw', x, k) + 6.2832 * u(B, 1, 4)), n(B, 4, 3)) * 0.06 * u(B, 1, 1) + 0.06 * u(B, 1, 1) * n(*x.shape)
        r0 = self.r[i]; x1 = x + 0.01 * d; dr = (((x1[:, None] - x1[:, :, None]).norm(dim=-1) - r0).abs() * self.bond[i]).amax((1, 2)) / 0.01; s = torch.minimum(0.005 * (20 if rich else 16)**u(B) / dr, 1.0 / d.norm(dim=-1).amax(1)); x = x + (s[:, None, None] * d + (wave if rich else 0.03 * u(B, 1, 1) * n(*x.shape))) * real
        b = D.Batch(sk, self.z[i], x); C = L.rotate(self.C[i], L.local_rotation_fast(self.x[i], x, self.real[i], r0)); return b, C, self.mask[i], self.occ[i]


def test(models, cases=(('noise', 0.1), ('shear', 0.3), ('bend_in', 0.3), ('twist', 1.0), ('random', 0.5)), names=TEST, steps=3):
    """Larger unseen systems, f64, exact references. Table: energy error [meV/atom] / rms force error [eV/Å] after 0..steps steps."""
    dt = torch.float64; sk = D.SKTables(dev, dt); rng = np.random.default_rng(5); tot = {k: [] for k in models}
    for name in names:
        m = D.load(name); b0 = D.make_batch(sk, [m], dev, dt); no = int(b0.nocc[0]); occ = torch.ones(1, no, dtype=dt, device=dev); Co, E0 = b0.exact(); C0 = L.localize(b0, Co, torch.tensor(m['lewis'], device=dev)[None], occ)
        mask = L.support(b0, C0, b0.hscc(b0.dq)[0], EPS, torch.tensor(m['home'], device=dev)[None]).repeat_interleave(4, 1).to(dt) * b0.ao[..., None]; C0 = C0 * mask
        for kind, amp in cases:
            b = D.make_batch(sk, [m], dev, dt, [L.deform(m['x'], kind, amp, rng)]); Cx, Ex = b.exact()
            if float(b.gap[0]) < 0.2 or b.scf_residual > 1e-4: continue
            Fx = L.forces(sk, b.z, b.x, Cx, occ); C = L.rotate(C0, L.local_rotation(b0.x, b.x, b0.real, b0.r))
            for lab, mod in models.items():
                with torch.no_grad(): Cs, Es = L.run(b, C, mask, occ, mod, steps)
                tot[lab].append([[float(e[0] - Ex[0]) / b.N * 1e3 for e in Es], [float((L.forces(sk, b.z, b.x, c, occ) - Fx).pow(2).sum(-1).mean().sqrt()) for c in Cs], (name, kind, amp)])
    print(f'  {"":26s}' + '   '.join(f'{k:^43s}' for k in models)); ref = next(iter(models))
    for i, r in enumerate(tot[ref]): print(f'  {r[2][0]:16s}{r[2][1]:8s}{r[2][2]:.1f}' + '   '.join(' '.join(f'{a:5.2f}/{f:.3f}' for a, f in zip(*tot[k][i][:2])).rjust(43) for k in models))
    print('  geometric mean            ' + '   '.join(' '.join(f'{np.exp(np.mean([np.log(max(t[0][j], 1e-3)) for t in tot[k]])):5.2f}/{np.exp(np.mean([np.log(t[1][j]) for t in tot[k]])):.3f}' for j in range(steps + 1)).rjust(43) for k in models))


if __name__ == '__main__':
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 100; B = int(sys.argv[2]) if len(sys.argv) > 2 else 24; parts = sys.argv[3] if len(sys.argv) > 3 else 'np'
    torch.manual_seed(0); t0 = time.time(); th = f'{D.ROOT}/theta_1e-04.npy'; pool = Pool(D.SKTables(dev, torch.float64), SMALL); short = len(sys.argv) > 4; print(f'  prepared in {time.time()-t0:.1f} s'); sk = D.SKTables(dev, f4); base = L.Fitted14(th, dev, f4); model = Learned(base, parts).to(dev); gen = torch.Generator(dev).manual_seed(1)
    opt = torch.optim.Adam([dict(params=list(model.net.parameters()) + [model.emb], lr=2e-3), dict(params=[model.tab, model.chg], lr=2e-3)]); K = 3; wk = [0, 1.0, 1.0, 1.0]; it = 0; t0 = time.time(); acc = []
    while (el := time.time() - t0) < secs:
        for g in opt.param_groups: g['lr'] = 2e-3 * min(1, (it + 1) / 50) * 0.5 * (1 + np.cos(np.pi * min(1, el / secs)))
        with torch.no_grad(): b, C, mask, occ = pool.sample(sk, B, gen); _, Eb = L.run(b, C, mask, occ, base, 6)
        _, Es = L.run(b, C, mask, occ, model, K); scale = (Eb[0] - Eb[-1]).clamp(min=1e-4 * b.N); rel = torch.stack([(Es[k] - Eb[-1]) / scale for k in range(K + 1)]); relb = torch.stack([(Eb[k] - Eb[-1]) / scale for k in range(K + 1)])
        loss = sum(wk[k] * rel[k].clamp(max=3).mean() * 4**(k - 1) for k in range(1, K + 1)); opt.zero_grad(); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gn): print('  non-finite gradient at', it, '- step skipped; worst start: state', int(pool.last[(Es[0] - Eb[-1]).argmax()])); it += 1; continue
        opt.step(); it += 1; acc.append(torch.stack([rel.mean(1), relb.mean(1)]).detach())
        if it % 200 == 0: a = torch.stack(acc).mean(0).cpu().numpy(); acc = []; print(f'  {it:5d} {el:5.0f} s  relative energy error after 1,2,3 steps: learned {a[0,1]:.4f} {a[0,2]:.4f} {a[0,3]:+.4f}   14 numbers {a[1,1]:.4f} {a[1,2]:.4f} {a[1,3]:.4f}', flush=True)
    print(f'trained: {it} batches of {B} in {time.time()-t0:.0f} s, {(time.time()-t0)/max(it,1)*1e3:.0f} ms each, {torch.cuda.max_memory_allocated()/2**20:.0f} MB, {sum(p.numel() for p in model.parameters())} parameters; charge response {model.chg.detach().cpu().numpy().round(2)}')
    torch.save(model.state_dict(), f'{D.ROOT}/model_{parts}.pt'); model.base = L.Fitted14(th, dev, torch.float64); model.double(); kw = dict(cases=(('noise', 0.1), ('shear', 0.3), ('random', 0.5)), names=['ribbon6_N', 'helicene', 'polyacetylene_N']) if short else {}; test({'14 numbers': model.base, f'learned ({parts})': model}, **kw)
