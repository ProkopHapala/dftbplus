#!/usr/bin/env python3
"""E50: training of the network on cold starts, i.e. LARGE changes of the orbitals: Lewis orbitals -> solution, network from step 1. Same flow as LMO2.cold_start (lmo_cl.py): pushes, growing supports, charges, Anderson mixing; dense and masked, f32, exact f64 references made at the start.
Loss: mean over the steps of log(density error per atom) + 0.3 log(charge error per atom), gradients through W steps. A share `mix` of the batches are paths near the solution (train_path.py), so that the network keeps its accuracy there.
Run: python3 train_cold.py check [molecule]                  this flow against OpenCL, force error after every step
     python3 train_cold.py <minutes> <name> [key=value ...]   keys: mix (0.5), W (3), P (batches, 40), a (learning rate), K (steps, 8), zero (1: start from the 14 numbers instead of the present network), seed      writes cold_<name>.pt"""
import os, sys, time
os.environ.setdefault('OPENBLAS_NUM_THREADS', '8')
import numpy as np, torch
import torch_dftb as D, lo_torch as L, stencil as S, train_path as TP
from stability_test import load
Paths = TP.Paths                                                        # the stored paths were pickled by train_path.py run as main script
dev, f4, f8 = 'cuda', torch.float32, torch.float64; EPS, CF, TAIL, GROW, RSTART = 1e-5, 0.6, 0.35, (1, 2, 3, 5, 8), 3.0


def state(b, C, n, occ):
    """All products at charges n of the Hamiltonian, as in TP.step."""
    I = torch.diag_embed(occ); H, v = b.hscc(n); HC, SC = H @ C, b.S @ C; r = I - C.mT @ SC; A = C.mT @ HC; rA = r @ A; Z = I + r
    return dict(SC=SC, r=r, Z=Z, HC=HC, A=A, H=H, dq=n, v=v, e=torch.diagonal(A, dim1=1, dim2=2), Res=HC @ Z - SC @ (A + rA + rA.mT))


class Cold:
    """One batch of cold starts."""
    def __init__(self, sk, z, x, lewis, home, occ): self.sk, self.z, self.occ = sk, z, occ; self.b = b = D.Batch(sk, z, x); self.I = torch.diag_embed(occ); self.lewis = lewis / (lewis * (b.S @ lewis)).sum(1, keepdim=True).clamp(min=1e-6).sqrt(); self.home = home; self.start()
    def start(self):
        b = self.b; d = torch.minimum(*(torch.gather(b.r + torch.diag_embed(torch.full(b.r.shape[:2], -99.0, device=dev, dtype=b.r.dtype)), 2, self.home[:, None, :, j].expand(-1, b.N, -1)) for j in (0, 1))); self.at = (d < RSTART) & (self.occ[:, None] > 0); self.k = 0; self.C = self.lewis * self.mask()
        for _ in range(6): self.push()
        self.q = self.n = self.charges(); self.hC, self.hG = [], []
    def mask(self): return (self.at.repeat_interleave(4, 1) * self.b.ao[..., None]).to(self.lewis.dtype)
    def push(self): self.C = self.C + 0.5 * self.mask() * (self.C @ (self.I - self.C.mT @ self.b.S @ self.C))
    def charges(self): SC = self.b.S @ self.C; r = self.I - self.C.mT @ SC; self.r = r; return self.b.atoms(2 * ((self.C + self.C @ r) * SC).sum(-1)) - self.b.q0
    def grow(self):
        with torch.no_grad(): st = state(self.b, self.C, self.q, self.occ); de = (torch.diagonal(st['H'], dim1=1, dim2=2)[..., None] - st['e'][:, None]).clamp(min=2.0); X = -st['Res'] / de * self.b.ao[..., None] * self.occ[:, None]; new = self.b.atoms(2 * X**2 * de) > EPS; keep = self.b.atoms(2 * self.C**2 * de) > EPS / 4; h = torch.zeros_like(self.at); [h.scatter_(1, self.home[:, None, :, j], True) for j in (0, 1)]; at = (self.at & (keep | h)) | (~self.at & new); at &= self.occ[:, None] > 0; add = (at & ~self.at).repeat_interleave(4, 1) * X
        self.at = at; self.C = self.C * self.mask() + add; self.hC, self.hG = [], []
    def step(self, net):
        self.k += 1
        if self.k in GROW: self.grow()
        self.n = self.n + CF * (self.q - self.n)
        for _ in range(3): self.push()
        C, M = self.C, self.mask(); st = state(self.b, C, self.n, self.occ); self.b.owner = None; t = self.b.atoms(C.detach()**2).repeat_interleave(4, 1); G = M * (net(self.b, C, st, M) * (1 - TAIL * 1e-4 / (1e-4 + t)) + 0.5 * C @ st['r']); self.hC, self.hG = (self.hC + [C])[-3:], (self.hG + [G])[-3:]; Cn = C + G
        if len(self.hG) > 1:
            dg = torch.stack([(G - g).detach() for g in self.hG[:-1]], 1).flatten(2); A = dg @ dg.mT; tr = A.diagonal(dim1=1, dim2=2).sum(-1)[:, None, None]; c = torch.linalg.solve(A + (1e-5 * tr + 1e-12) * torch.eye(A.shape[-1], device=dev, dtype=C.dtype), dg @ G.detach().flatten(1)[..., None])[..., 0]
            for j in range(len(self.hG) - 1): Cn = Cn - c[:, j, None, None] * (C - self.hC[j] + G - self.hG[j])
        self.C = Cn; self.q = self.charges()
    KEYS = ('C', 'q', 'n', 'r', 'at')
    def save(self): return {k: getattr(self, k) for k in self.KEYS}, list(self.hC), list(self.hG), self.k
    def restore(self, s): [setattr(self, k, v) for k, v in s[0].items()]; self.hC, self.hG, self.k = list(s[1]), list(s[2]), s[3]
    def splice(self, bad, s):
        """Samples marked bad continue from the state s."""
        w = lambda a, b: torch.where(bad.view(-1, *[1] * (a.dim() - 1)), a, b); [setattr(self, k, w(s[0][k], getattr(self, k))) for k in self.KEYS]; self.hC, self.hG = [w(a, b) for a, b in zip(s[1], self.hC)], [w(a, b) for a, b in zip(s[2], self.hG)]
    def detach(self): self.C, self.q, self.n = self.C.detach(), self.q.detach(), self.n.detach(); self.hC, self.hG = [c.detach() for c in self.hC], [g.detach() for g in self.hG]


def make(mols, B, n, seed, amp=0.5):
    """n batches of B molecules of similar size, deformed as in relax_cl.start (0 - amp Å collective + 0.03 Å noise), with exact references."""
    rng = np.random.default_rng(seed); s8, s4 = D.SKTables(dev, f8), D.SKTables(dev, f4); mols = sorted(mols, key=lambda m: len(m['z'])); out = []; drop = 0
    for k in range(n):
        c = rng.integers(len(mols)); ms = [mols[i] for i in rng.choice(np.arange(max(0, c - B), min(len(mols), c + B)), B)]; B_ = B if max(len(m['z']) for m in ms) < 32 else max(2, B // 4); ms = ms[:B_]; N = max(len(m['z']) for m in ms); mo = max(m['lewis'].shape[1] for m in ms); z, x, lw, hm, oc = -np.ones((B_, N), int), np.zeros((B_, N, 3)), np.zeros((B_, 4 * N, mo)), np.zeros((B_, mo, 2), int), np.zeros((B_, mo))
        for i, m in enumerate(ms):
            a, j = m['lewis'].shape; y = (m['x'] - m['x'].mean(0)) / np.ptp(m['x'], axis=0).max(); F = y @ rng.normal(size=(3, 3)) + np.einsum('na,nb,kab->nk', y, y, rng.normal(size=(3, 3, 3))); F -= F.mean(0); g = rng.normal(size=y.shape); big = lambda v: np.linalg.norm(v, axis=1).max(); z[i, :a // 4] = m['z']; x[i, :a // 4] = m['x'] + amp * rng.uniform() * F / big(F) + 0.03 * g / big(g); x[i, a // 4:] = 1e3 + 50 * np.arange(N - a // 4)[:, None]; lw[i, :a, :j] = m['lewis']; hm[i, :j] = m['home']; oc[i, :j] = 1
        T = lambda v, t=f8: torch.tensor(v, dtype=t, device=dev); zt = torch.tensor(z, device=dev); b = D.Batch(s8, zt, T(x)); Cx, E = b.exact(tol=1e-6); good = (b.gap > 0.5) & torch.isfinite(E) & torch.isfinite(Cx).flatten(1).all(1); cov = torch.linalg.svdvals(Cx.mT @ (b.S @ L.masked_lowdin(T(lw), b.S, T(oc))) + torch.diag_embed(1 - T(oc))).amin(1); good &= cov > 0.3; drop += int((~good).sum()); out.append(dict(z=zt, x=T(x, f4), lewis=T(lw, f4), home=torch.tensor(hm, device=dev), occ=T(oc, f4), Cx=torch.nan_to_num(Cx).to(f4), qx=b.dq.to(f4), good=good, nat=(zt >= 0).sum(1)))
    print(f'  {n} batches of cold starts, {drop} samples unusable, {torch.cuda.memory_allocated() / 2**20:.0f} MB', flush=True); return out, s4


def begin(P, sk): return Cold(sk, P['z'], P['x'], P['lewis'], P['home'], P['occ'])
def error(c, P): return TP.errors(c.b, c.C, c.r, c.q, P['Cx'], P['qx'], P['nat'])


def curve(net, first, V, sk, K=10):
    """Geometric mean of the density error (root, per atom) after every step; share of failed samples. first: step from which the network is used, before it the 14 numbers."""
    o, fail, n = [], 0, 0
    with torch.no_grad():
        for P in V:
            c = begin(P, sk); e = []
            for k in range(1, K + 1): c.step(net if k >= first else net.base); e.append(error(c, P)[0].sqrt())
            e = torch.stack(e); bad = ~torch.isfinite(e[-1]) | (e[-1] > 0.03); fail += int((bad & P['good']).sum()); n += int(P['good'].sum()); o.append(e[:, P['good'] & ~bad])
    return ' '.join(f'{v:.4f}' for v in torch.exp(torch.log(torch.cat(o, 1) + 1e-7).mean(1)).tolist()) + f'  failed {fail} of {n}'


def molecules(kind):
    ok = lambda m: np.linalg.norm(m['lewis'], axis=0).min() > 0.1 and len(m['z']) > 3 and 2 * m['lewis'].shape[1] == np.array([1, 4, 5, 6])[m['z']].sum(); M = S.load_mols('test') if kind == 'test' else S.load_mols('train') + [D.load(q) for q in TP.LARGE] * 4; out = [m for m in M if ok(m)]
    print(f'  {kind}: {len(out)} of {len(M)} molecules, left out: ' + ', '.join(sorted({m["name"] for m in M if not ok(m)}))); return out


def network(fn=TP.START): net = load(fn, TP.CFG)[1] if fn else S.Stencil(L.Fitted14(S.TH, dev, f8), 4.0, 32, 0, H=1, P=1, B=1, O=8).to(dev); net.base = L.Fitted14(S.TH, dev, f4); return net.float()


def train(name, minutes, c):
    P, W, K = int(c.get('P', 40)), int(c.get('W', 3)), int(c.get('K', 8)); lr = c.get('a', 1e-3); mix = c.get('mix', 0.5); T, sk = make(molecules('train'), 16, P, 1); V, _ = make(molecules('test'), 10, 12, 77); torch.manual_seed(int(c.get('seed', 0))); rng = np.random.default_rng(5); net = network(None if c.get('zero') else TP.START); ld = lambda f: torch.load(f'{D.ROOT}/{f}', map_location=dev, weights_only=False); show = lambda f: curve(net, f, V, sk)
    ws, VP = [], []; gen = torch.Generator(dev).manual_seed(5)
    if mix: ws = [TP.Walker(q, sk, 0.05, gen) for f in ('paths_pool_1e-05_8_40_16_1.pt', 'paths_pool_pairs_1e-05_4_40_16_1.pt', 'paths_pool_large_1e-05_5_40_16_1.pt') for q in ld(f).L]; VP = [ld('paths_pool_1e-05_4_40_16_77.pt'), ld('paths_pool_large_1e-05_1_40_16_77.pt')]
    near = lambda: ' | '.join(TP.measure(net, v, sk) for v in VP); print(f'  unseen molecules, density error after steps 1..10\n  before, network from step 4: {show(4)}\n  before, network from step 1: {show(1)}\n  before, paths: {near()}', flush=True); opt = torch.optim.Adam(net.parameters(), lr=lr); t0 = time.time(); it = skipped = 0; hist, rate = [], [1.0]; cur = None
    while (f := (time.time() - t0) / (60 * minutes)) < 1:
        for g in opt.param_groups: g['lr'] = lr * min(1, (it + 1) / 50) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * f)))
        it += 1; loss = 0
        if ws and rng.uniform() < mix:
            w = ws[rng.integers(len(ws))]; G = len(w.P['X'])
            if w.k + 4 >= G: w.reset()
            w.s.detach(); good = w.P['good'].clone()
            for _ in range(4):
                (e, q), R, bad = w.advance(net); good = good & ~bad; loss = loss + torch.where(good, torch.log(e + 1e-8) + 0.3 * torch.log(q + 1e-8), 0.0).sum() / good.sum().clamp(min=1) / 4
                if bool(bad.any()): break
            g = w.probe(net, 3) if not bad.any() else torch.zeros(1, 1, device=dev); loss = loss + 10 * (torch.where(torch.isfinite(g), g, 0.0) - 1.7).clamp(min=0).pow(2).sum(-1).mean()
        else:
            if cur is None or cur[0].k >= K: Q = T[rng.integers(len(T))]; cur = [begin(Q, sk), Q]
            co, Q = cur; co.detach(); w = None; s0 = co.save(); e0 = error(co, Q)[0]; good = Q['good']; w_ = min(W if np.mean(rate[-100:]) < 0.02 and it > 200 else 1, K - co.k)
            for _ in range(w_): co.step(net); e, q = error(co, Q); fin = good & torch.isfinite(e) & torch.isfinite(q); loss = loss + torch.where(fin, torch.log(e + 1e-8) + 0.3 * torch.log(q + 1e-8), 0.0).sum() / fin.sum().clamp(min=1) / w_
            with torch.no_grad():                                     # samples that got worse go on from a step with the 14 numbers
                bad = ~torch.isfinite(e) | (e > e0.clamp(min=1e-6) * 1.5); rate.append(float((bad & good).float().sum() / good.sum().clamp(min=1))); hist.append(float(loss.detach()))
                if bool(bad.any()): s1 = co.save(); co.restore(s0); [co.step(net.base) for _ in range(w_)]; s2 = co.save(); co.restore(s1); co.splice(bad, s2); cur = None if not bool(torch.isfinite(torch.where(good[:, None, None], co.C, 0)).all()) else cur
        opt.zero_grad(); loss.backward() if torch.is_tensor(loss) and loss.requires_grad else None; gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if torch.isfinite(gn): opt.step()
        else: skipped += 1; cur = None
        if w is not None: w.s.detach(); w.repair(bad | (R > 0.3))
        if it % 200 == 0: print(f'  {it} {time.time() - t0:.0f} s, loss of cold starts {np.nanmean(hist[-100:]):.3f}, got worse {np.mean(rate[-100:]) * 100:.1f} %, skipped {skipped}, {torch.cuda.max_memory_allocated() / 2**20:.0f} MB', flush=True)
    torch.save(net.state_dict(), f'{D.ROOT}/cold_{name}.pt'); np.savez(f'{D.ROOT}/cold_{name}.npz', **{k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()}); print(f'  {it} iterations\n  after, network from step 1: {show(1)}\n  after, network from step 4: {show(4)}\n  after, paths: {near()}', flush=True)


def check(name='test_dye', K=10):
    from lmo_cl import LMO2, context, molecule, rms; from relax_cl import start
    ctx, q = context(); m = molecule(name); x = start(m['x'], 1, 0.3); T = lambda v, t=f4: torch.tensor(v, dtype=t, device=dev)[None]; s8 = D.SKTables(dev, f8); z = torch.tensor(m['z'], device=dev)[None]; b8 = D.Batch(s8, z, T(x, f8)); Cx, _ = b8.exact(tol=1e-7); occ = torch.ones(1, Cx.shape[2], dtype=f8, device=dev); Fx = L.forces(s8, z, b8.x, Cx, occ); net = network(); P = dict(Cx=Cx.float(), qx=b8.dq.float(), nat=torch.tensor([len(m['z'])], device=dev))
    for first in (4, 99):
        c = Cold(D.SKTables(dev, f4), z, T(x), T(m['lewis']), torch.tensor(np.asarray(m['home']), device=dev)[None], occ.float()); a = []
        with torch.no_grad(): E = [(c.step(net if k >= first else net.base), a.append(c.C.double()), float(error(c, P)[0].sqrt()))[2] for k in range(1, K + 1)]
        fe = [float((L.forces(s8, z, b8.x, v, occ) - Fx).pow(2).sum(-1).mean().sqrt()) for v in a]; COLD = dict(LMO2.COLD); LMO2.COLD = dict(COLD, steps=0, grow=()); s = LMO2(ctx, q, m, [x], eps=EPS, push=(1.0, 0.0), skin=0.4, start='lewis'); LMO2.COLD = COLD; F = s.exact()[0]; o = []; s.cold_start(lambda k: o.append(rms(s.F() - F)), push=1, steps=K, net_from=first)
        print(f'{name}, network from step {first}; force error [eV/Å]\n  PyTorch ' + ' '.join(f'{v:.4f}' for v in fe) + '\n  OpenCL  ' + ' '.join(f'{v:.4f}' for v in o) + '\n  density error ' + ' '.join(f'{v:.4f}' for v in E))


if __name__ == '__main__':
    if sys.argv[1] == 'check': [check(n) for n in sys.argv[2:] or ['test_dye']]
    else: train(sys.argv[2], float(sys.argv[1]), {k: float(v) for k, v in (a.split('=') for a in sys.argv[3:])})
