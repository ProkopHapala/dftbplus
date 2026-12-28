#!/usr/bin/env python3
"""Training of the local kernel in the flow of E44 (LMO2 in lmo_cl.py): one electronic step per geometry along a path, extrapolated orbitals and charges, no inverse overlap, no charge prediction. f32; exact f64 references made at the start.
Every batch keeps its state (orbitals, history, charges) and moves on along its path; gradients run through the last W geometries only. So the network sees the errors it accumulates itself, also slowly growing ones.
Loss: mean of log(density error per atom) + 0.3 log(charge error per atom).   Paths: smooth, 0.005-0.04 Å per geometry; every fourth batch is rough (0.03-0.12 Å, history not used).
Run: python3 train_path.py check <molecule>  |  python3 train_path.py <minutes> <name> [key=value ...]   keys: pull (to the start orbitals, 0 = off), P batches of paths per support size, G geometries, B samples, W g weight and lim limit of the overshoot penalty, a learning rate, noise, eps (support; 0 = both 1e-4 and 1e-5), seed"""
import os, sys, time
import numpy as np, torch
import torch_dftb as D, lo_torch as L, stencil as S
from stability_test import load
dev, f4, f8 = 'cuda', torch.float32, torch.float64; FIVE = (1.65, -0.08, -0.77, 0.04, 0.16); CF = 0.6; PULL = 0.01; CFG = dict(R='4', L='0', W='32', B='1', H='1', P='1', O='8'); START = 'roll_800_J0_c0.2.pt'


def overshoot(b, C, H, v, n, mask, occ, net, U, k=1):
    """Largest step per unit error for every orbital: |dX| / |U| with U followed by power iteration (kept by the caller). An error is multiplied by 1 - this in one step: > 2 grows, and with the five-frame history already > ~1.7 (E45).
    Linear response of the step at fixed charges and fixed network outputs (the network is linear in the residual)."""
    I = torch.diag_embed(occ); HC, SC = H @ C, b.S @ C; r = I - C.mT @ SC; Z = I + r; A = C.mT @ HC; st = dict(SC=SC, r=r, Z=Z, HC=HC, A=A, H=H, dq=n, v=v, e=torch.diagonal(A, dim1=1, dim2=2))
    for j in range(k):
        U = U / (U.pow(2).sum(1, keepdim=True).sqrt() + 1e-12); HU, SU = H @ U, b.S @ U; T = C.mT @ HU; O = C.mT @ SU; dA = T + T.mT; dr = -(O + O.mT)
        with torch.set_grad_enabled(j == k - 1 and any(p.requires_grad for p in net.parameters()) and torch.is_grad_enabled()): X = mask * (net(b, C, dict(st, Res=HU @ Z + HC @ dr - SU @ (A + r @ A + A @ r) - SC @ (dA + dr @ A + A @ dr + r @ dA + dA @ r)), mask) + 0.5 * (C @ dr + U @ r))
        if j < k - 1: U = X.detach()
    return X.pow(2).sum(1).add(1e-20).sqrt() * occ, X.detach()


class State:
    """Orbitals and charges of the last geometries (turned with the atoms), newest first."""
    def __init__(self, x, C, q, ref=None): self.x, self.C, self.q, self.ref = x, [C], [q], ref
    def detach(self): self.C, self.q = [c.detach() for c in self.C], [q.detach() for q in self.q]


def step(s, b, r0, mask, occ, net, five, stats=None):
    """One geometry: same operations as LMO2.move, estep, forces with shove = 1, order = 1. Returns C, S C, R and the output charges."""
    I = torch.diag_embed(occ); Rot = L.local_rotation_fast(s.x, b.x, b.real, r0); s.C = [L.rotate(c, Rot) for c in s.C]; s.x = b.x
    if five and len(s.C) == 5: C, n = sum(w * c for w, c in zip(FIVE, s.C)), sum(w * q for w, q in zip(FIVE, s.q))
    else: C, n = s.C[0], s.q[0]
    if s.ref is not None: s.ref = L.rotate(s.ref, Rot); C = C + PULL * (s.ref - C)          # weak pull to the turned start orbitals (E45)
    C = C + 0.5 * mask * (C @ (I - C.mT @ b.S @ C)); H, v = b.hscc(n); HC, SC = H @ C, b.S @ C; r = I - C.mT @ SC; A = C.mT @ HC; rA = r @ A; Z = I + r
    st = dict(SC=SC, r=r, Z=Z, HC=HC, A=A, H=H, dq=n, v=v, e=torch.diagonal(A, dim1=1, dim2=2), Res=HC @ Z - SC @ (A + rA + rA.mT)); C = C + mask * (net(b, C, st, mask) + 0.5 * C @ r)
    SC = b.S @ C; r = I - C.mT @ SC; q = b.atoms(2 * ((C + C @ r) * SC).sum(-1)) - b.q0; s.C = [C] + s.C[:4]; s.q = [n + CF * (q - n)] + s.q[:4]; return C, SC, r, q


def errors(b, C, r, q, Cx, qx, nat):
    """Density error (part of the orbitals outside the exact occupied space) and charge error, both squared, per atom."""
    Y = C - Cx @ (Cx.mT @ (b.S @ C)); return ((Y + Y @ r) * (b.S @ Y)).sum((1, 2)).clamp(min=0) / nat + r.pow(2).sum((1, 2)).pow(2) / nat, (q - qx).pow(2).sum(1) / nat


def paths(pool, B, G, gen, rough):
    """[G, B, N, 3]: geometries starting at stored localized states."""
    i = pool.ok[torch.randint(len(pool.ok), (B,), device=dev, generator=gen)]; x, real = pool.x[i].double(), pool.real[i][..., None].double(); n = lambda *s: torch.randn(*s, device=dev, generator=gen, dtype=f8); u = lambda *s: torch.rand(*s, device=dev, generator=gen, dtype=f8); cap = lambda y: y.norm(dim=-1).amax(-1)
    if rough: d = 0.03 * 4**u(B); y = n(G - 1, B, *x.shape[1:]) * real; st = cap(torch.cat([y[:1], y[1:] - y[:-1]])).mean(0); return i, torch.cat([x[None], x + y * (d / st)[:, None, None]]), d
    d = 0.005 * 8**u(B); A, ph = 0.02 * n(4, *x.shape) * real, 2 * np.pi * u(4, *x.shape); w = torch.tensor([0.6, 0.8, 1.0, 1.2], device=dev, dtype=f8)[:, None, None, None]; y = (x - (x * real).sum(1, keepdim=True) / real.sum(1, keepdim=True)) * real; y = y / cap(y)[:, None, None]; F = (y @ n(B, 3, 3) + torch.einsum('bna,bnc,bkac->bnk', y, y, n(B, 3, 3, 3))) * real; F = F * 0.15 / cap(F)[:, None, None]
    f = lambda h: torch.stack([(A * (torch.sin(w * h[:, None, None] * k + ph) - torch.sin(ph))).sum(0) + F * torch.sin(0.3 * h * k)[:, None, None] for k in range(G)]); h = torch.full((B,), 0.1, device=dev, dtype=f8)
    for _ in range(4): X = f(h); h = (h * d / cap(X[1:] - X[:-1]).mean(0)).clamp(max=3)
    return i, x + f(h), d


LARGE = ('PTCDA', 'PTCDI', 'pentacene', 'porphirin', 'nHexadecan_dicarboxylic', 'benzoicamid_dimer', 'adenine-thymine')      # 30-50 atoms: orbitals end INSIDE the molecule; in the small ones a support covers nearly every atom


def stacked_pool(eps, n=60, seed=4, lo=6, hi=15, extra=()):
    """Two small training molecules on top of each other (random partner, turn, shift, closest contact as in stacks): tails that reach a neighbour without bonds to it (E45)."""
    import train_guess as TG; rng = np.random.default_rng(seed); mols = [m for m in S.load_mols('train') if lo <= len(m['z']) <= hi]; out = {}
    turn = lambda l, R: L.rotate(torch.tensor(l, dtype=f8)[None], torch.tensor(R.T.copy(), dtype=f8)[None, None].expand(1, len(l) // 4, 3, 3))[0].numpy()        # p parts turn with the molecule: x -> x R
    def flat(m): x = m['x'] - m['x'].mean(0); V = np.linalg.svd(x, full_matrices=False)[2].T; return x @ V, turn(m['lewis'], V)                # thinnest direction last
    while len(out) < n:
        a, b = (mols[k] for k in rng.integers(len(mols), size=2)); (xa, la), (xb, lb) = flat(a), flat(b); w = rng.uniform(0, 2 * np.pi); Rw = np.array([[np.cos(w), np.sin(w), 0], [-np.sin(w), np.cos(w), 0], [0, 0, 1]]); lb = turn(lb, Rw); xb = xb @ Rw + np.append(rng.normal(size=2) * 0.8, 2.5); na, nb = len(xa), len(xb); lim = np.where((a['z'][:, None] == 0) & (b['z'][None] == 0), 2.3, np.where((a['z'][:, None] == 0) | (b['z'][None] == 0), 2.7, 3.3)) + rng.uniform(-0.1, 0.4)
        while (np.linalg.norm(xa[:, None] - xb[None], axis=2) < lim).any(): xb[:, 2] += 0.05
        lw = np.zeros((4 * (na + nb), la.shape[1] + lb.shape[1])); lw[:4 * na, :la.shape[1]] = la; lw[4 * na:, la.shape[1]:] = lb; nm = f'stack{len(out)}'; out[nm] = dict(name=nm, z=np.concatenate([a['z'], b['z']]), x=np.concatenate([xa, xb]), lewis=lw, home=np.concatenate([a['home'], np.asarray(b['home']) + na]))
    out.update({q: D.load(q) for q in extra}); old, e0 = D.load, TG.EPS; D.load = lambda q, g=0: out[q]; TG.EPS = eps
    try: return S.Pool(D.SKTables(dev, f8), list(out), 2 if extra else 1)
    finally: D.load, TG.EPS = old, e0


class Paths:
    """Fixed set of paths with exact electrons at every geometry."""
    def __init__(self, pool, P, G, B, seed, all_rough=False):
        s8 = D.SKTables(dev, f8); gen = torch.Generator(dev).manual_seed(seed); self.L = []; t0 = time.time()
        for p in range(P):
            rough = all_rough or p % 4 == 3; i, X, d = paths(pool, B, G, gen, rough); ref = []; good = torch.ones(B, device=dev, dtype=torch.bool); no = int(pool.occ[i].sum(1).max())
            qs = []
            for k in range(G): b = D.Batch(s8, pool.z[i], X[k]); Cx, E = b.exact(tol=1e-5, dq=None if k == 0 else torch.nan_to_num(qs[-1] if rough or k == 1 else 2 * qs[-1] - qs[-2])); qs.append(b.dq); good &= (b.gap > 0.5) & torch.isfinite(E); ref.append((torch.nan_to_num(Cx).to(f4), b.dq.to(f4)))
            self.L.append(dict(i=i, X=X.to(f4), ref=ref, good=good, rough=rough, d=d, no=no, C0=pool.C[i][..., :no], mask=pool.mask[i][..., :no], occ=pool.occ[i][:, :no], z=pool.z[i], r0=pool.r[i], nat=(pool.z[i] >= 0).sum(1)))
        print(f'  {P} x {B} paths of {G} geometries, {sum(int((~q["good"]).sum()) for q in self.L)} unusable, {time.time() - t0:.0f} s, {torch.cuda.memory_allocated() / 2**20:.0f} MB', flush=True)


def cached(fp, pool, P, G, B, seed):
    fn = f'{D.ROOT}/paths_{os.path.basename(fp)[:-3]}_{P}_{G}_{B}_{seed}.pt'
    if not os.path.exists(fn): torch.save(Paths(pool, P, G, B, seed), fn)
    return torch.load(fn, map_location=dev, weights_only=False)


class Walker:
    """State of one batch on its path."""
    def __init__(self, P, sk, noise=0.0, gen=None): self.P, self.sk, self.noise, self.gen = P, sk, noise, gen; self.reset()
    def reset(self):
        P = self.P; C = P['C0']; C = C + self.noise * torch.randn(C.shape, device=dev, generator=self.gen) * P['mask'] * C.abs().clamp(min=0.02) if self.noise else C; self.k = 0; self.s = State(P['X'][0], C, P['ref'][0][1], P['C0'] if PULL else None); self.ok = P['good'].clone()
    U = None
    def probe(self, net, k=1):
        P = self.P; b = self.b; C = self.s.C[0].detach(); n = self.s.q[0].detach(); H, v = b.hscc(n); b.owner = None
        if self.U is None: self.U = torch.randn(C.shape, device=dev, generator=self.gen) * P['mask']; k = 12
        self.U = torch.where(torch.isfinite(self.U).flatten(1).all(1)[:, None, None], self.U, P['mask']); g, self.U = overshoot(b, C, H, v, n, P['mask'], P['occ'], net, self.U, k); return g
    def batch(self): return D.Batch(self.sk, self.P['z'], self.P['X'][self.k])
    def advance(self, net):
        P = self.P; self.k += 1; b = self.b = self.batch(); C, SC, r, q = step(self.s, b, P['r0'], P['mask'], P['occ'], net, not P['rough']); e = errors(b, C, r, q, *P['ref'][self.k], P['nat']); R = r.detach().abs().amax((1, 2)); bad = ~(torch.isfinite(R) & torch.isfinite(e[0]) & torch.isfinite(e[1])); return e, R, bad
    def repair(self, bad):
        """Samples that failed go back to exact charges and the start orbitals turned to the present geometry; without history."""
        P, s = self.P, self.s; C = L.rotate(P['C0'], L.local_rotation_fast(P['X'][0], s.x, P['z'] >= 0, P['r0'])); w = bad[:, None, None]; s.C = [torch.where(w, C, c) for c in s.C]; s.q = [torch.where(bad[:, None], P['ref'][self.k][1], q) for q in s.q]


def measure(net, V, sk):
    """All paths from start to end: geometric mean of the density and charge error (roots, per atom), share of failures, largest growth."""
    D_, Q, fail, n, G = [], [], 0, 0, []
    with torch.no_grad():
        for P in V.L:
            w = Walker(P, sk); dead = ~P['good']; first = dead.clone()
            while w.k < len(P['X']) - 1:
                (e, q), R, bad = w.advance(net); bad = bad | (R > 0.3); dead |= bad; w.repair(bad)
                if w.k % 13 == 5: G.append(w.probe(net, 12).amax(1)[P['good']])
                if w.k > 5: D_.append(torch.where(dead, torch.nan, e.sqrt())); Q.append(torch.where(dead, torch.nan, q.sqrt()))
            fail += int((dead & ~first).sum()); n += int((~first).sum())
    g = lambda v: float(torch.exp(torch.nanmean(torch.log(torch.stack(v) + 1e-7)))); return f'density {g(D_):.5f}, charges {g(Q):.5f}, failed {fail} of {n}, overshoot: worst {float(torch.cat(G).max()):.2f}, above 1.6 in {float((torch.cat(G) > 1.6).float().mean()) * 100:.0f} %'


def train(name, minutes, c):
    P, G, B, W = (int(c.get(k, v)) for k, v in (('P', 8), ('G', 40), ('B', 16), ('W', 4))); lr = c.get('a', 1e-3); globals()['PULL'] = c.get('pull', 0.01); print(f'  pull {PULL}'); sk = D.SKTables(dev, f4); fs = [f'{D.ROOT}/pool.pt', f'{D.ROOT}/pool_1e-05.pt']; ld = lambda f: torch.load(f, map_location=dev, weights_only=False); sel = {0: fs, 1e-4: fs[:1], 1e-5: fs[1:]}[c.get('eps', 0)]; T, V = [cached(f, ld(f), P, G, B, 1) for f in sel], [cached(f, ld(f), 4, G, B, 77) for f in fs]; fk = f'{D.ROOT}/pool_pairs_1e-05.pt'; K = int(c.get('K', 4)); T += [cached(fk, ld(fk), K, G, B, 1)] if K else []; T[0].L = [q for t in T for q in t.L]; T = T[0]; V.append(cached(fk, ld(fk), 2, G, B, 77)); fl = f'{D.ROOT}/pool_large_1e-05.pt'; KL = int(c.get('KL', 5)); V.append(cached(fl, ld(fl), 1, G, B, 77)); T.L += cached(fl, ld(fl), KL, G, B, 1).L if KL else []; T.L += T.L[2 * P:] * int(c.get('rep', 1));          # stacks and large molecules several times, at different places of their paths
    show = lambda: ' | '.join(f'supports {l}: ' + measure(net, v, sk) for l, v in zip(('1e-4', '1e-5', '1e-5 stacked', '1e-5 large'), V)); torch.manual_seed(int(c.get('seed', 0))); gen = torch.Generator(dev).manual_seed(5); _, net = load(START, CFG); net.base = L.Fitted14(S.TH, dev, f4); net = net.float(); print('  before: new paths:', show(), flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=lr); ws = [Walker(q, sk, c.get('noise', 0.05), gen) for q in T.L]
    for w in ws:                                                       # spread the batches over their paths
        with torch.no_grad():
            for _ in range(int(torch.randint(G - W - 1, (1,)))): _, R, bad = w.advance(net); w.repair(bad | (R > 0.3))
    t0 = time.time(); it = 0; hist = []; skipped = broken = 0
    while (f := (time.time() - t0) / (60 * minutes)) < 1:
        for g in opt.param_groups: g['lr'] = lr * min(1, (it + 1) / 30) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * f)))
        w = ws[it % len(ws)]; it += 1
        if w.k + W >= G: w.reset()
        w.s.detach(); good = w.P['good'].clone(); loss = 0
        for _ in range(W):
            (e, q), R, bad = w.advance(net); good = good & ~bad; l = torch.log(e + 1e-8) + 0.3 * torch.log(q + 1e-8) + 5 * (R > 0.1) * e.clamp(max=1).sqrt(); loss = loss + torch.where(good, l, 0.0).sum() / good.sum().clamp(min=1) / W; broken += int((bad & w.P['good']).sum())
            if bool(bad.any()): break
        g = w.probe(net, 3) if c.get('g', 10) and not bad.any() else torch.zeros(1, 1, device=dev); loss = loss + c.get('g', 10) * (torch.where(torch.isfinite(g), g, 0.0) - c.get('lim', 1.5)).clamp(min=0).pow(2).sum(-1).mean()
        opt.zero_grad(); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if torch.isfinite(gn): opt.step()
        else: skipped += 1
        w.s.detach(); w.repair(bad | (R > 0.3)); hist.append(float(loss.detach()))
        if it % 100 == 0: print(f'  {it} {time.time() - t0:.0f} s, loss {np.nanmean(hist[-100:]):.3f}, skipped {skipped}, broken {broken}', flush=True)
    torch.save(net.state_dict(), f'{D.ROOT}/path_{name}.pt'); np.savez(f'{D.ROOT}/path_{name}.npz', **{k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()}); print(f'  {it} iterations, {(time.time() - t0) / it * 1e3:.0f} ms each, {torch.cuda.max_memory_allocated() / 2**20:.0f} MB\n  after:  new paths:', show(), flush=True)


def check(name, n=20):
    """Same path, same start: PyTorch f32 against OpenCL f32."""
    from lmo_cl import LMO2, context, molecule, rms; from step_size import path
    ctx, q = context(); m = molecule(name); xs = path(m['x'], 'smooth', .02, n); s = LMO2(ctx, q, m, xs, push=(1.0, 0.0)); s.pull, s.tail, s.jump, s.adapt = 0.0, 0.0, False, 0.0; s.shove = 1; s.restart(xs[0]); N = s.N; T = lambda v: torch.tensor(v, dtype=f4, device=dev); sk = D.SKTables(dev, f4); z = torch.tensor(m['z'], device=dev)[None]; g = np.empty(s.sn.m, int); [g.__setitem__(np.array(o), i) for i, o in enumerate(s.gr)]
    mask = T(np.repeat(s.kx[g].T, 4, axis=0) * s.sn.phys[:, None] * 1.0)[None]; X = [T(x)[None] for x in xs]; b = D.Batch(sk, z, X[0]); w = State(X[0], T(s.full())[None] * mask, T(s.get('qs', N))[None]); occ = torch.ones(1, s.sn.m, device=dev); _, net = load(START, CFG); net.base = L.Fitted14(S.TH, dev, f4); net = net.float(); r0 = b.r
    for k in range(1, n):
        s.move(xs[k]); used = s.good; s.estep(); s.eval_forces(); b = D.Batch(sk, z, X[k])
        with torch.no_grad(): C, SC, r, dq = step(w, b, r0, mask, occ, net, bool(used))
        if k in (1, 2, 5, 6, 10, n - 1): Cc = s.full(); print(f'  geometry {k}, history {bool(used)}: largest difference of C {abs(C[0].cpu().numpy() - Cc).max():.1e}, charges {abs(dq[0].cpu().numpy() - s.get("dq", N)).max():.1e}, overlap {float(r.abs().max()):.4f} / {abs(s.get("r", (s.no, 16))).max():.4f}', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'check': check(sys.argv[2])
    elif sys.argv[1] == 'make':                                        # references only (s = stacked pairs, l = 30-50 atoms): make [s|l]<eps> <P> <G> <B> <seed>
        st = sys.argv[2][0] in 'sl'; lg = sys.argv[2][0] == 'l'; eps = float(sys.argv[2].lstrip('sl')); fp = f'{D.ROOT}/' + (f'pool_{"large" if lg else "pairs"}_{eps:.0e}.pt' if st else 'pool.pt' if eps == 1e-4 else f'pool_{eps:.0e}.pt')
        if st and not os.path.exists(fp): torch.save(stacked_pool(eps, 20, 8, 13, 24, LARGE) if lg else stacked_pool(eps), fp)
        if not os.path.exists(fp): import train_guess as TG; TG.EPS = eps; torch.save(S.make_pool(), fp)
        V = cached(fp, torch.load(fp, map_location=dev, weights_only=False), *[int(v) for v in sys.argv[3:7]]); sk = D.SKTables(dev, f4); d = []
        for P in V.L:                                                  # error of the exact localized orbitals cut to their supports, with 1 + R
            b = D.Batch(sk, P['z'], P['X'][0]); C = P['C0']; I = torch.diag_embed(P['occ']); C = C + 0.5 * P['mask'] * (C @ (I - C.mT @ b.S @ C)); r = I - C.mT @ b.S @ C; q = b.atoms(2 * ((C + C @ r) * (b.S @ C)).sum(-1)) - b.q0; d.append(torch.stack(errors(b, C, r, q, *P['ref'][0], P['nat'])).sqrt()[:, P['good']])
        print('  supports alone: density %.5f, charges %.5f' % tuple(torch.cat(d, 1).log().mean(1).exp().tolist()))
    else: train(sys.argv[2], float(sys.argv[1]), {k: float(v) for k, v in (x.split('=') for x in sys.argv[3:])})
