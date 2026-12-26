#!/usr/bin/env python3
"""Learned local operator ("stencil") with element embeddings, and scans of its range, size and loss.
dC = -M Res on the support;  M = diag part (atom, orbital) + pair blocks M_ab for r_ab < R.
  atoms : h_a = embedding(element) + charge, potential; L = 0 or 1 sum over neighbours < RENV (invariants of distances and of neighbour directions); no deeper message passing by decision, see ML_Design.md
  pairs : 5 Slater-Koster numbers x 2 energy channels = MLP(h_a, h_b, radial(r)); one network for all element pairs, nothing grows with the number of elements
  orbitals: scale of the diagonal part = MLP(h_a, weights of the orbital on the atom, orbital energy, s share)
Loss after each step k (all from quantities the step computes anyway, no reference solution):
  E: total energy, relative to the drop reached by the 14-number model;  R: preconditioned Schroedinger residual on the support;  O: |1 - Ct S C|  (R, O relative to the start, square roots)
Run: python3 stencil.py [iterations] cfg cfg ...    cfg = comma list of R= (Å, 0 = diagonal only) W= L= loss=letters of E R O and, with n= (number of reference batches), D (density matrix error) Q (charge error); K= steps in the loss seed= lr= v=0|1 (directional sums) T=1 (one radial table per element pair instead of the embedding network) U=1 (pair blocks also read the residual outside the support) H=1 (H0, S Slater-Koster values as pair input) S=0|1 (old|corrected step, default 1) F=1 (orbital network sees the residual) N=2 (second pass at frozen charges; c=0: without coupling of orbitals) B=1 (orbital coupling, bt= tolerance eV) A=1 (training deformations of all wavelengths) H=2 (H, S instead of the distance) O= width of the atom-orbital network (default W) P=1 (pi character of the orbital on the atom) G=1 (atom shape)"""
import os, sys, time
import numpy as np, torch
import torch_dftb as D, lo_torch as L
from train_guess import Pool, EPS
dev = 'cuda'; f4, f8 = torch.float32, torch.float64; TH = f'{D.ROOT}/theta_1e-04.npy'
mlp = lambda a, w, b, n=1: torch.nn.Sequential(torch.nn.Linear(a, w), torch.nn.SiLU(), *[m for _ in range(n - 1) for m in (torch.nn.Linear(w, w), torch.nn.SiLU())], torch.nn.Linear(w, b))
def zero_last(m): torch.nn.init.zeros_(m[-1].weight); torch.nn.init.zeros_(m[-1].bias); return m


def sk_blocks(g, u):
    """Symmetric matrices (B, 4N, 4N), one per energy channel, from Slater-Koster numbers g[B,N,N,5,q] = ss, sp, pp-sigma, pp-pi, (unused)."""
    B, N = g.shape[:2]; gt = g.transpose(1, 2); I = torch.eye(3, device=g.device, dtype=g.dtype); out = []
    for q in (0, 1):
        ss, ps, pp = (0.5 * (g + gt)[..., k, q] for k in (0, 2, 3)); sp, ps_ = g[..., 1, q], gt[..., 1, q]
        top = torch.cat([ss[..., None], sp[..., None] * u], -1)[..., None, :]; low = torch.cat([-(ps_[..., None] * u)[..., None], (ps - pp)[..., None, None] * u[..., :, None] * u[..., None, :] + pp[..., None, None] * I], -1); out.append(torch.cat([top, low], -2).permute(0, 1, 3, 2, 4).reshape(B, 4 * N, 4 * N))
    return out


class Stencil(torch.nn.Module):
    RENV = 4.0; RBOND = 2.6                                               # Å; RBOND: range of the bond tensor (Si: 3.6)
    def __init__(self, base, R=4.0, W=32, L=1, v=1, T=0, U=0, H=0, P=0, G=0, F=0, N=1, B=0, c=1, bt=0.1, O=0):
        super().__init__(); self.couple, self.btol = c, bt; self.bnet = zero_last(mlp(5, 16, 2, 2)) if B else None; self.seeR, self.np = F, N; self.full, self.HS, self.pi, self.geo = U, H, P, G; self.base, self.R, self.W, self.vec = base, R, W, v; self.emb = torch.nn.Parameter(0.5 * torch.randn(4, W)); self.inp = mlp(W + 2 + 3 * G, W, W)
        self.nr = max(4, int(round((R - 0.8) / 0.35)) + 1) if R > 0 else 0; self.ne = 10; self.msg = torch.nn.ModuleList(mlp(2 * W + self.ne, W, W) for _ in range(L)); self.upd = torch.nn.ModuleList(mlp(W * (3 if v else 2), W, W) for _ in range(L))
        self.pair = zero_last(mlp(2 * W + self.nr + 10 * (H > 0), W, 10 * N, 2)) if R > 0 and not T else None; self.tab = torch.nn.Parameter(torch.zeros(4, 4, self.nr, 10 * N)) if R > 0 and T else None; self.orb = zero_last(mlp(W + 4 + P + 4 * F, O or W, 2 * N, 2))

    def rbf(self, r, R, n): c = torch.linspace(0.9, R, n, device=r.device, dtype=r.dtype); return torch.exp(-((r[..., None] - c) / (0.6 * (R - 0.9) / (n - 1) + 0.05))**2)

    def shape(self, b):
        """Bond tensor T_a = sum_b f(r) u u^T (nearest neighbours, f -> 0 at 2.6 Å); returns coordination, pyramidality, planarity if switched on."""
        if not (self.geo or self.pi): return []
        f = (1 - (b.r / self.RBOND)**2).clamp(min=0)**2; b.T = torch.einsum('bij,bijk,bijl->bikl', f, b.u, b.u); s = torch.einsum('bij,bijk->bik', f, b.u)
        return [torch.stack([b.T.diagonal(dim1=-2, dim2=-1).sum(-1) - 1, (s**2).sum(-1), 5 * torch.linalg.det(b.T)], -1)] if self.geo else []

    def sk_values(self, b):
        """ss, sp, ps, pp-sigma, pp-pi of H0 (/10 eV) and S of every pair, read back from the blocks."""
        out = []
        for M, c in ((b.H0, 0.1), (b.S, 1.0)):
            B, N = b.z.shape; K = c * M.reshape(B, N, 4, N, 4).transpose(2, 3); u = b.u; pp = torch.einsum('bijk,bijkl,bijl->bij', u, K[..., 1:, 1:], u)
            out += [K[..., 0, 0], (K[..., 0, 1:] * u).sum(-1), (K[..., 1:, 0] * u).sum(-1), pp, 0.5 * (K[..., 1:, 1:].diagonal(dim1=-2, dim2=-1).sum(-1) - pp)]
        return torch.stack(out, -1)

    def prepare(self, b, st):
        """Everything that depends only on geometry and start charges: once per geometry."""
        z = b.z.clamp(min=0); B, N = z.shape; r, dt = b.r, b.r.dtype; h = self.inp(torch.cat([self.emb[z], (2 * st['dq'])[..., None].to(dt), (st['v'][:, ::4] / 4)[..., None].to(dt)] + self.shape(b), -1)); ex = lambda h: (h[:, :, None].expand(B, N, N, self.W), h[:, None].expand(B, N, N, self.W))
        fe = ((1 - (r / self.RENV)**2).clamp(min=0)**2)[..., None]; re = self.rbf(r, self.RENV, self.ne)
        for m, u in zip(self.msg, self.upd):
            x = m(torch.cat([*ex(h), re], -1)) * fe; f = [h, x.sum(2)]
            if self.vec: V = torch.einsum('bijw,bijk->biwk', x, b.u); f.append((V**2).sum(-1))
            h = h + u(torch.cat(f, -1))
        if hasattr(b, 'tag_atom'): h = h + b.tag_atom[..., :self.W]          # memorization test only (capacity_test.py)
        b.h = h; b.pm = None
        if self.R > 0:
            fc = ((1 - (r / self.R)**2).clamp(min=0)**2)[..., None]; rb = self.rbf(r, self.R, self.nr) * (self.HS != 2); g = ((self.pair(torch.cat([*ex(h), rb] + ([self.sk_values(b)] if self.HS else []), -1)) if self.tab is None else torch.einsum('bijn,bijnk->bijk', rb, self.tab[z[:, :, None], z[:, None]])) * fc * 0.1).reshape(B, N, N, self.np, 5, 2); b.pm = [q for k in range(self.np) for q in sk_blocks(g[:, :, :, k], b.u)]
        b.owner = self

    def forward(self, b, C, st, mask):
        if getattr(b, 'owner', None) is not self: self.prepare(b, st)
        X = self.one(0, b, C, st, st['Res'] if self.bnet is None else self.mix(C, st, mask), mask)
        for k in range(1, self.np): X = mask * X; X = X + self.one(k, b, C, st, st['Res'] + (st['H'] @ X - b.S @ (X @ (st['Z'] @ st['A'] if self.couple else torch.diag_embed(st['e'])))) @ st['Z'], mask)        # residual left by the first pass, charges frozen
        return X

    def mix(self, C, st, mask):
        """Res_i + sum_j Res_j B_ji for orbitals with |A_ij| > btol: B = A phi1 + r phi2, phi = net(|A|, |r|, e_j, e_i): odd in the sign of each orbital, so signs cancel. Only blocks inside both supports count."""
        A, r, e = st['A'], st['r'], (st['e'] + 8) / 8; m = A.shape[-1]; on = (A.abs() > self.btol) & ~torch.eye(m, dtype=torch.bool, device=A.device); f = torch.stack([A.abs() / 3, torch.log10(A.abs() + 1e-3), 20 * r.abs(), e[:, :, None].expand(-1, m, m), e[:, None].expand(-1, m, m)], -1); p = self.bnet(f)
        self.partners = float(on.sum() / (C.abs().amax(1) > 0).sum()); Rm = mask * st['Res']; return mask * (Rm + Rm @ (on * (A * p[..., 0] + 5 * r * p[..., 1])))

    def one(self, k, b, C, st, Res, mask):
        B, N4, m = C.shape; N = N4 // 4; C4 = C.reshape(B, N, 4, m); ws, wp = C4[:, :, 0]**2, (C4[:, :, 1:]**2).sum(2); g = lambda x: (torch.log10(x + 1e-6) + 3) / 3; e = st['e']; o = torch.ones_like(ws); f = [g(ws), g(wp), ((e + 10) / 8)[:, None] * o, ws.sum(1, keepdim=True) * o]; Rm = mask * Res
        if self.pi: f.append(torch.einsum('baki,bakl,bali->bai', C4[:, :, 1:], b.T, C4[:, :, 1:]) / (wp + 1e-6))
        if self.seeR: R4 = Rm.reshape(B, N, 4, m); rs, rp = R4[:, :, 0]**2, (R4[:, :, 1:]**2).sum(2); f += [g(rs), g(rp), R4[:, :, 0] * C4[:, :, 0] / ((rs + 1e-8) * (ws + 1e-8)).sqrt(), (R4[:, :, 1:] * C4[:, :, 1:]).sum(2) / ((rp + 1e-8) * (wp + 1e-8)).sqrt()]    # size of the residual and its sign relative to the orbital: invariant to rotation and to the sign of the orbital
        out = self.orb(torch.cat([b.h[:, :, None].expand(B, N, m, self.W) + (b.tag_orb[:, None, :, :self.W] if hasattr(b, 'tag_orb') else 0), torch.stack(f, -1)], -1))[..., 2 * k:2 * k + 2]; G = self.base(b, C, dict(e=e, Res=Res), mask) * torch.exp(torch.stack([out[..., 0]] + [out[..., 1]] * 3, 2).reshape(B, N4, m).clamp(-3, 3))
        if b.pm is not None: Rq = Res if self.full else Rm; G = G - b.pm[2 * k] @ Rq - (b.pm[2 * k + 1] @ Rq) * ((e + 8) / 8)[:, None]
        return G


def load_mols(kind): d = np.load(f'{D.ROOT}/molecules.npz', allow_pickle=True)['data']; return [m for m in d if (m['fam'] == 'test') == (kind == 'test')]


def make_pool(nv=2):
    import train_guess as TG; mols = {m['name']: m for m in load_mols('train')}
    for n in ('formic_dimer', 'adenine-thymine', 'pyridone_dimer', 'formic_azaindole_dimer'):                       # hydrogen-bonded pairs
        try: mols[n] = D.load(n)
        except FileNotFoundError: pass
    old = D.load; D.load = lambda n, g=0: mols[n]
    try: return Pool(D.SKTables(dev, f8), list(mols), nv)
    finally: D.load = old


BIG = ['ribbon6_N', 'helicene', 'GC_stack7', 'polyacetylene_N']; CASES = (('noise', 0.1), ('shear', 0.3), ('random', 0.5))


def test_cases():
    """Exact references for the test set, computed once and kept on disk (float64)."""
    fn = f'{D.ROOT}/stencil_test.pt'
    if os.path.exists(fn): return torch.load(fn, map_location=dev, weights_only=False)
    sk = D.SKTables(dev, f8); rng = np.random.default_rng(5); out = []
    for m in load_mols('test') + [D.load(n) for n in BIG]:
        b0 = D.make_batch(sk, [m], dev, f8); no = int(b0.nocc[0]); occ = torch.ones(1, no, dtype=f8, device=dev); Co, _ = b0.exact(); C0 = L.localize(b0, Co, torch.tensor(m['lewis'], device=dev)[None], occ); mask = L.support(b0, C0, b0.hscc(b0.dq)[0], EPS, torch.tensor(m['home'], device=dev)[None]).repeat_interleave(4, 1).to(f8) * b0.ao[..., None]
        for kind, amp in CASES:
            b = D.make_batch(sk, [m], dev, f8, [L.deform(m['x'], kind, amp, rng)]); Cx, Ex = b.exact()
            if float(b.gap[0]) < 0.3 or b.scf_residual > 1e-4: print('  test case dropped (gap %.2f eV):' % float(b.gap[0]), m['name'], kind); continue
            out.append(dict(name=m['name'], kind=kind, z=b.z, x=b.x, C=L.rotate(C0 * mask, L.local_rotation(b0.x, b.x, b0.real, b0.r)), mask=mask.to(torch.bool), E=Ex, F=L.forces(sk, b.z, b.x, Cx, occ), gap=float(b.gap[0]), big=m['name'] in BIG))
    torch.save(out, fn); return out


SOLVER = {0: {}, 1: dict(orth=0., zexact='newton', grad=True)}      # S=0: push to orthogonality, plain residual; S=1: orbitals may overlap, true energy gradient


def evaluate_model(model, cases, steps=3, S=0):
    """Geometric means over cases: energy error [meV/atom], rms force error [eV/Å], largest |1 - Ct S C|, after 0..steps steps; separately for the 10 test molecules and the 4 larger systems."""
    sk = D.SKTables(dev, f8); res = {False: [], True: []}; kinds = {}
    for c in cases:
        b = D.Batch(sk, c['z'], c['x']); occ = torch.ones(1, c['C'].shape[2], dtype=f8, device=dev); rs = []
        with torch.no_grad(): Cs, Es = L.run(b, c['C'], c['mask'].to(f8), occ, model, steps, on_state=lambda st: rs.append(float(st['r'].abs().max())), **SOLVER[S])
        res[c['big']].append([[max(float(e[0] - c['E'][0]) / b.N * 1e3, 1e-3) for e in Es], [float((L.forces(sk, b.z, b.x, C, occ) - c['F']).pow(2).sum(-1).mean().sqrt()) for C in Cs], rs])
        kinds.setdefault('noise' if c['kind'] == 'noise' else 'smooth', []).append(res[c['big']][-1][1])
    out = {k: np.exp(np.log(np.array(v)).mean(0)) for k, v in res.items()}; out['kinds'] = ' '.join(f'{k} ' + ' '.join(f'{q:.4f}' for q in np.exp(np.log(np.array(v)).mean(0))[1:]) for k, v in kinds.items()); return out


def train(cfg, pool, iters, B=32):
    torch.manual_seed(cfg.get('seed', 0)); sk = D.SKTables(dev, f4); base = L.Fitted14(TH, dev, f4); model = Stencil(base, cfg.get('R', 4.0), int(cfg.get('W', 32)), int(cfg.get('L', 1)), int(cfg.get('v', 1)), int(cfg.get('T', 0)), int(cfg.get('U', 0)), *(int(cfg.get(k, 0)) for k in 'HPGF'), int(cfg.get('N', 1)), int(cfg.get('B', 0)), int(cfg.get('c', 1)), cfg.get('bt', 0.1), int(cfg.get('O', 0))).to(dev); gen = torch.Generator(dev).manual_seed(1); lr = cfg.get('lr', 3e-3); opt = torch.optim.Adam(model.parameters(), lr=lr); bad = 0; w = cfg.get('loss', 'E'); K = int(cfg.get('K', 1)); kw = SOLVER[int(cfg.get('S', 1))]
    fixed = []
    if 'n' in cfg:                                                # fixed set of n batches with self-consistent reference solutions
        t0 = time.time()
        for _ in range(int(cfg['n'])):
            with torch.no_grad(): b, C, mask, occ = pool.sample(sk, B, gen, rich=bool(cfg.get('A', 0))); Cx, _ = b.exact(tol=1e-4); fixed.append((b, C, mask, occ, Cx, ((b.gap > 0.5) & torch.isfinite(Cx).flatten(1).all(1)).to(f4)))
        print(f'  {len(fixed)} reference batches in {time.time()-t0:.0f} s, {sum(float((1 - f[5]).sum()) for f in fixed):.0f} samples unused, SCF residual up to {max(f[0].scf_residual for f in fixed):.0e}')
    for it in range(iters):
        for g in opt.param_groups: g['lr'] = lr * min(1, (it + 1) / 30) * 0.5 * (1 + np.cos(np.pi * it / iters))
        if fixed: b, C, mask, occ, Cx, good = fixed[it % len(fixed)]; b.owner = None
        with torch.no_grad():
            if not fixed: b, C, mask, occ = pool.sample(sk, B, gen, rich=bool(cfg.get('A', 0))); good = torch.ones(B, device=dev)
            Cb, _ = L.run(b, C, mask, occ, base, 5, exact=False, **kw); Eb = L.evaluate(b, Cb[-1], occ, exact=True)['E']; M0 = -base(b, C, dict(e=L.evaluate(b, C, occ)['e'], Res=torch.ones_like(C)), mask)
        S = []; _, Es = L.run(b, C, mask, occ, model, K, on_state=S.append, **kw); scale = (Es[0].detach() - Eb).clamp(min=1e-4 * b.N); av = lambda q: (q * good).mean(); loss = sum(av(((Es[k] - Eb) / scale).clamp(max=3).to(f4)) * 4**(k - 1) for k in range(1, K + 1)) * ('E' in w)
        if 'D' in w: q = [occ.sum(1) - (s['Z'] * ((T := s['SC'].mT @ Cx) @ T.mT)).sum((1, 2)) for s in S]; loss = loss + sum(av((q[k] / (q[0].detach() + 1e-4)).clamp(max=3)) * 4**(k - 1) for k in range(1, K + 1))
        if 'Q' in w: dx = b.dq if fixed else None; q = [((s['dq'] - dx)**2).sum(1) for s in S]; loss = loss + sum(av((q[k] / (q[0].detach() + 1e-5)).clamp(max=3)) for k in range(1, K + 1))
        if 'R' in w: q = [(mask * M0 * s['Res']**2).sum((1, 2)) for s in S]; loss = loss + 0.3 * sum(((q[k] + 1e-7) / (q[0].detach() + 1e-5)).sqrt().clamp(max=3).mean() for k in range(1, K + 1))
        if 'O' in w: q = [(s['r']**2).sum((1, 2)) for s in S]; loss = loss + 0.3 * sum(((q[k] + 1e-7) / (q[0].detach() + 1e-5)).sqrt().clamp(max=3).mean() for k in range(1, K + 1))
        opt.zero_grad(); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(gn): opt.step()
        else: bad += 1
    if bad: print(f'  {bad} of {iters} batches skipped: non-finite gradient')
    model.base = L.Fitted14(TH, dev, f8); return model.double()


def show(lab, r, extra=''): print(f'{lab:32s}' + ' | '.join(' '.join(f'{r[k][0][j]:5.2f}/{r[k][1][j]:.4f}' for j in (1, 2, 3)) + f'  {r[k][2][3]:.4f}' for k in (False, True)) + '  ' + extra + '\n' + ' ' * 34 + 'force error by deformation, steps 1 2 3: ' + r['kinds'], flush=True)


if __name__ == '__main__':
    iters = int(sys.argv[1]); t0 = time.time(); cases = test_cases(); print(f'{len(cases)} test cases, {time.time()-t0:.0f} s'); t0 = time.time(); fp = f'{D.ROOT}/pool.pt'
    if os.path.exists(fp): pool = torch.load(fp, map_location=dev, weights_only=False)
    else: pool = make_pool(); torch.save(pool, fp)
    print(f'pool: {len(pool.ok)} states, {time.time()-t0:.0f} s\n{"":32s}10 molecules: steps 1, 2, 3  |1-O| | 4 larger systems: steps 1, 2, 3  |1-O|      (meV/atom / eV/Å)')
    if 'base' in sys.argv: [show(f'14 numbers, S={s}', evaluate_model(L.Fitted14(TH, dev, f8), cases, S=s)) for s in (0, 1)]
    for c in sys.argv[2:]:
        if c == 'base': continue
        cfg = {k: (v if k == 'loss' else float(v)) for k, v in (x.split('=') for x in c.split(','))}; t0 = time.time(); m = train(cfg, pool, iters); t1 = time.time(); r = evaluate_model(m, cases, S=int(cfg.get('S', 1))); show(c, r, f'{sum(p.numel() for p in m.parameters())} par, {(t1-t0)/iters*1e3:.0f} ms/it, test {time.time()-t1:.0f} s' + (f', {m.partners:.1f} coupled orbitals (last test case)' if m.bnet is not None else ''))
        torch.save(m.state_dict(), f'{D.ROOT}/stencil_{c.replace("=", "").replace(",", "_")}.pt')
