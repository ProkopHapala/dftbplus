#!/usr/bin/env python3
"""Short carried orbitals Q with a slaved tail T (E69): one kernel gives the tail on the shell from the residual of Q, a second one the update of the core, which sees H T - S T A. Only Q and the charges are carried on. f32.
One geometry (as variant d+f of slaved_tail_test.py):  T(Q) | Q += K [kernel(residual of Q + T) + 1/2 Q r] | T(Q) again | charges, energy, forces from Q + T
  train <name> [core=1e-3: number or name of core_of() in slaved_tail_test.py] [min=6] [init=t_tail_8000] [sep=1: own kernel for T] [fb=1] [ex=0.5, eng=0.5: weights of the force error with the exact inverse and with the engine density X (2 - O) X'] [W=4 geometries in the loss] [a=1e-3] [g=5: weight of the stability penalty] [seed=0]
        [pe=3: stability probe every 3rd iteration] [fe=2: forces at every 2nd geometry; both with the weight scaled up] [ce=250: iterations between checks] [tl=46, vl=46: length of the training paths and of the held-out paths with small steps; 46 hides failures that come later: use 150] [lim=1.6: the stability penalty starts here]
        every ce iterations: force error on held-out training paths (VAL, 46 geometries, failed paths included); stops without 3 % gain in 1000 iterations; keeps the best weights
  test <name,...> [set=mol|rib] [long=150]    name: a trained one | raw:<core> untrained | one, full2: long orbitals with t_tail_8000 | two:<name of train_two.py>
        mol: the 16 paths of E60 / E61; rib: ribbon6x12, ribbon6x24 on the paths of bench_two.py (0.02 Å smooth, 0.1 Å jumps)
  pull=<p> (train and test): pull towards the start orbitals per geometry, default 0.01
  do=<0|1> (train and test): 1 (default): the clean-up before the step aims at the core overlap 1 - dO, dO = overlap made by the tail. This term makes trained short cores grow slowly over 50 - 200 geometries (small steps, ribbons); the probe (one electronic step) does not see it. do=0 stops it; pull=0.03 only for some cores
  refs                                       exact references of the ribbon paths (CPU, stored)
Failed path (overlap error > 0.3 or not finite): restarted from the start orbitals and counted; in the mean `all` it enters with the force error at the geometry where it failed (at most 10 eV/Å) for all later checks."""
import copy, os, sys, time, resource
os.environ.setdefault('DEV', 'cuda')
import numpy as np, torch, torch.autograd.forward_ad as fw
import slaved_tail_test as ST
import train_two as TW
X, T, TP, L, D, pace, f4, f8, OUT = ST.X, ST.T, ST.TP, ST.L, ST.D, ST.pace, ST.f4, ST.f8, ST.OUT; dev = 'cuda'
NAP = float(os.environ.get('NAP', 0))                                      # pause after every iteration as a fraction of its time, to leave the GPU to others
DO = 1                                                                   # 1: the clean-up before the step aims at the overlap 1 - dO of the core (dO = overlap made by the tail), 0: at 1
VAL = (26, 27, 43, 50)                                                  # batches of multi_mio.pt kept out of the training: 2 with large, 2 with small steps, 18 paths, 2 ribbons
diag = lambda M: torch.diagonal(M, dim1=1, dim2=2); prim = lambda t: fw.unpack_dual(t).primal


def own(P, Q): return torch.diag_embed((P * Q).sum(1))


class Tail(torch.nn.Module):
    def __init__(self, c): super().__init__(); self.c = c; self.C = TW.Two.load(c.get('init', 't_tail_8000')); self.T = TW.Two.load(c.get('init', 't_tail_8000')) if int(c.get('sep', 1)) else None; q = c.get('core', '1e-3'); self.core = q if q[0] in 'ushonmywedaqck' else float(q); self.fb = int(c.get('fb', 1))


def core_mask(P, w, spec):
    """Core at the start and, for spheres with own radii, what ST.spheres() needs to move them (else None). Spheres are not cut by the long support: purely geometric."""
    if not isinstance(spec, str): return X.core(P, w, spec), None
    b = D.Batch(T.tables('mio', f8), P['z'], P['X'][0].double()); core = lambda e: X.core(P, w, e).double(); p = dict(b=b, z=P['z'], C0=P['C0'].double(), occ=P['occ'].double(), x=P['X'][0].double(), core=core, long=P['mask'].double(), dq=P['ref'][0][1].double()); K = ST.core_of(p, spec).to(f4); s = p.get('sph'); return K if s else K * P['mask'], dict(s, r=s['r'].to(f4), w=s['w'].to(f4)) if s else None


class Geo:
    """Electrons at one geometry with fixed input charges."""
    def __init__(self, M, b, n, K, reg, occ): self.M, self.b, self.n, self.K, self.reg, self.occ = M, b, n, K, reg, occ; self.I = torch.diag_embed(occ); self.H, self.v = b.hscc(n); self.full = ((K + reg) > 0).to(f4); self.bb = [copy.copy(b), copy.copy(b)]; [setattr(q, 'owner', None) for q in self.bb]
    def net(self, k, C, HC, SC, r, A, mask):
        """Kernel on the residual; what it reads besides the residual counts as fixed in the linear response."""
        rA = r @ A; m = self.M.T if k and self.M.T is not None else self.M.C; return m(self.bb[k], prim(C), dict(H=self.H, dq=self.n, v=self.v, A=prim(A), r=prim(r), e=prim(diag(A)), Res=HC + HC @ r - SC @ (A + rA + rA.mT)), mask)
    def parts(self, C): HC, SC = self.H @ C, self.b.S @ C; return HC, SC, self.I - C.mT @ SC, C.mT @ HC
    def tail(self, C, HC, SC, r, A): t = self.reg * self.net(1, C, HC, SC, r, A, self.full); o = SC.mT @ t; return t + 0.5 * self.reg * (C @ (r - o - o.mT))
    def core(self, C):
        HC, SC, r, A = self.parts(C)
        if self.M.fb: t = self.tail(C, HC, SC, r, A); HT, S_ = self.H @ t, self.b.S @ t; o, a = SC.mT @ t, HC.mT @ t; r = r - o - o.mT - own(t, S_); A = A + a + a.mT + own(t, HT); HC, SC = HC + HT, SC + S_
        return C + self.K * (self.net(0, C, HC, SC, r, A, self.K) + 0.5 * C @ r)
    def out(self, C):
        """Tail, 1 - overlap of Q + T (tail-tail between different orbitals left out), overlap error of Q alone, charges."""
        HC, SC, r, A = self.parts(C); t = self.tail(C, HC, SC, r, A); S_ = self.b.S @ t; o = SC.mT @ t; dO = o + o.mT + own(t, S_); q = self.b.atoms(2 * (((C + t) @ (self.I + r - dO)) * (SC + S_)).sum(-1)) - self.b.q0; return t, r - dO, r, dO, q


def energy(b, Q, t, occ, how):
    """Energy at fixed Q, T: `ex` exact inverse overlap, `eng` 2 - O without the tail-tail part between different orbitals."""
    Y = Q + t; SY = b.S @ Y; O = Y.mT @ SY
    if how == 'ex': Z = torch.linalg.inv(O + torch.diag_embed(1 - occ)) * occ[:, None] * occ[..., None]
    else: M = t.mT @ (b.S @ t); Z = 2 * torch.diag_embed(occ) - O + M - torch.diag_embed(diag(M))
    YZ = Y @ Z; dq = b.atoms(2 * (YZ * SY).sum(-1)) - b.q0; return 2 * (YZ * (b.H0 @ Y)).sum((1, 2)) + 0.5 * (dq * (b.gam @ dq[..., None])[..., 0]).sum(1)


class Flow:
    """One batch on its path; interface of Pair in train_two.py."""
    def __init__(self, P, sk, M, noise=0.0, gen=None, long=0):
        G = len(P['X'])
        if long: ix = [abs((k + G - 1) % (2 * G - 2) - (G - 1)) for k in range(long)]; P = dict(P, X=P['X'][ix], ref=[P['ref'][i] for i in ix], F=[P['F'][i] for i in ix])
        self.P, self.sk, self.M = P, sk, M; self.w = T.Walk(P, {'mio': sk}, {'mio': 0.0}); self.K0, self.sph = core_mask(P, self.w, M.core); self.K = self.K0; self.moved = 0; self.occ = P['occ']; self.gr = self.sph['g'] if self.sph else ST.groups(self.K, self.occ); self.Q0 = P['C0'] * self.K; self.noise, self.gen, self.U = noise, gen, None; self.reset()
    def reset(self): self.K = self.K0; C = self.Q0; C = C + self.noise * torch.randn(C.shape, device=dev, generator=self.gen) * self.K * C.abs().clamp(min=0.02) if self.noise else C; self.k = 0; self.s = TP.State(self.P['X'][0], C, self.P['ref'][0][1], self.Q0); self.dO = 0
    def detach(self): self.s.detach(); self.dO = self.dO.detach() if torch.is_tensor(self.dO) else 0
    def repair(self, bad):
        P, s = self.P, self.s; C = L.rotate(self.Q0, L.local_rotation_fast(P['X'][0], s.x, P['z'] >= 0, P['r0'])) * (self.K if self.sph else 1); s.C = [torch.where(bad[:, None, None], C, c) for c in s.C]; s.q = [torch.where(bad[:, None], P['ref'][self.k][1], q) for q in s.q]
        if torch.is_tensor(self.dO): self.dO = torch.where(bad[:, None, None], 0.0, self.dO)
    def advance(self):
        P, s = self.P, self.s; self.k += 1; b = self.b = D.Batch(self.sk, P['z'], P['X'][self.k]); I = torch.diag_embed(self.occ); Rot = L.local_rotation_fast(s.x, b.x, b.real, P['r0']); s.C = [L.rotate(c, Rot) for c in s.C]; s.x = b.x; s.ref = L.rotate(s.ref, Rot)
        if self.sph: K = (ST.spheres(b.x, self.sph).repeat_interleave(4, 1) * b.ao[..., None] * self.occ[:, None]).to(f4); self.moved += (K != self.K).float().sum() / 4 / self.occ.sum(); self.K = K  # atoms enter with 0, leave with what they carry
        C, n = (sum(w * c for w, c in zip(TP.FIVE, s.C)), sum(w * q for w, q in zip(TP.FIVE, s.q))) if not P['rough'] and len(s.C) == 5 else (s.C[0], s.q[0]); C = C + TP.PULL * (s.ref - C); C = C * self.K if self.sph else C; C = C + 0.5 * self.K * (C @ (I - C.mT @ b.S @ C - self.dO))
        reg = ST.region_of(b, self.K, self.gr, 'L', P['mask'], self.occ).to(f4); g = self.g = Geo(self.M, b, n, self.K, reg, self.occ); C = g.core(C); self.t, self.r, r, dO, q = g.out(C); self.C, self.q = C, q; self.dO = dO if self.M.fb and DO else 0
        s.C = [C] + s.C[:4]; s.q = [n + TP.CF * (q - n)] + s.q[:4]; R = r.detach().abs().amax((1, 2)); return R, ~(torch.isfinite(R) & torch.isfinite(q).all(1))
    def probe(self, k=3):
        """Largest change of Q by one electronic step per unit error (power iteration kept between calls), of the whole step with tail and feedback; > 2 grows (E45)."""
        C, g = self.C.detach(), Geo(self.M, self.b, self.g.n.detach(), self.K, self.g.reg, self.occ)
        if self.U is None: self.U = torch.randn(C.shape, device=dev, generator=self.gen) * self.K; k = 12
        self.U = torch.where(torch.isfinite(self.U).flatten(1).all(1)[:, None, None], self.U, self.K)
        for j in range(k):
            U = self.U / (self.U.pow(2).sum(1, keepdim=True).sqrt() + 1e-12)
            with torch.set_grad_enabled(j == k - 1 and torch.is_grad_enabled()), fw.dual_level(): Y = fw.unpack_dual(g.core(fw.make_dual(C, U))).tangent - U
            self.U = Y.detach()
        return Y.pow(2).sum(1).add(1e-20).sqrt() * self.occ
    def forces(self, hows):
        """Mean squared force errors per atom, differentiable."""
        P = self.P; x = P['X'][self.k].detach().requires_grad_(True); b = D.Batch(self.sk, P['z'], x); return [(-torch.autograd.grad(energy(b, self.C, self.t, self.occ, h).sum(), x, create_graph=torch.is_grad_enabled(), retain_graph=True)[0] - P['F'][self.k]).pow(2).sum((1, 2)) / P['nat'] for h in hows]


def data(): return [T.on_gpu(P) if P['eps'] < 2e-5 and P['good'].any() else None for P in torch.load(f'{D.ROOT}/multi_mio.pt', weights_only=False, mmap=True)]


# ---------------------------------------------------------------- test
def run(p, s8, two=False):
    """Whole path; force errors [2 densities, checks, B] in f64, failed, the errors with failures included."""
    P = p.P; N = len(P['X']); dead = ~P['good']; at = (N // 2, 3 * N // 4, N - 1); E, A = [], []; hit = torch.zeros(2, len(dead), device=dev, dtype=f8); o = P['occ'].double(); mv = p.w if two else p
    def err(C, t): F = P['F'][mv.k].double(); return torch.stack([((ST.force(s8, P['z'], P['X'][mv.k].double(), C.double(), t.double(), o, h, None)[2] - F).pow(2).sum((1, 2)) / P['nat']).sqrt() for h in ('ex', 'eng')])
    with torch.no_grad():
        while mv.k < N - 1:
            if two: _, R, bad = p.advance(); C = mv.s.C[0]; t = 0 * C
            else: R, bad = p.advance(); C, t = p.C, p.t
            pace.tick(); bad = (bad | (R > 0.3)) & P['good']; new = bad & ~dead
            if bool(new.any()) and P['F'][mv.k] is not None:
                try: e = torch.nan_to_num(err(torch.nan_to_num(C), torch.nan_to_num(t)), nan=10., posinf=10.).clamp(max=10.)
                except torch.linalg.LinAlgError as x_: e = 10.0; print(f'    failed path at geometry {mv.k}, error set to the limit of 10 eV/Å: {str(x_)[:90]}', flush=True)  # used only for the paths that failed here
                hit = torch.where(new, e, hit)
            elif bool(new.any()): hit = torch.where(new, 10.0, hit)
            dead = dead | bad; p.repair(bad)
            if mv.k in at: C = torch.where(bad[:, None, None], mv.s.C[0], C); t = torch.where(bad[:, None, None], 0.0, t); e = err(C, t); E.append(e); A.append(torch.maximum(e, hit))
    return torch.stack(E, 1), torch.stack(A, 1), dead & P['good']


gm = lambda v: float(v.double().clamp(min=1e-6).log().mean().exp()) if v.numel() else float('nan')
def score(ps, s8):
    out = {}
    for p in ps: p.noise = 0; p.reset(); _, A, dead = run(p, s8); q = out.setdefault('large' if p.P['rough'] else 'small', [[], 0]); q[0].append(A[:, :, p.P['good']].flatten(1)); q[1] += int(dead.sum())
    r = {k: (gm(torch.cat(q[0], 1)[0]), gm(torch.cat(q[0], 1)[1]), q[1]) for k, q in out.items()}; return float(np.exp(np.mean([np.log(v) for q in r.values() for v in q[:2]]))), r


def train(name, c):
    torch.manual_seed(int(c.get('seed', 0))); gen = torch.Generator(dev).manual_seed(5 + int(c.get('seed', 0))); M = Tail(c).to(dev); par = [p for p in M.parameters() if p.requires_grad]; lr, W, tmax, wg = float(c.get('a', 1e-3)), int(c.get('W', 4)), 60 * float(c.get('min', 6)), float(c.get('g', 5)); pe, fe, ce = int(c.get('pe', 3)), int(c.get('fe', 2)), int(c.get('ce', 250)); wf = [(h, float(c.get(h, 0.5))) for h in ('ex', 'eng')]; opt = torch.optim.Adam(par, lr=lr); sk, s8 = T.tables('mio', f4), T.tables('mio', f8); t0 = time.time()
    with torch.no_grad(): Ps = data(); ws = [Flow(P, sk, M, 0.05, gen, int(c.get('tl', 46))) for j, P in enumerate(Ps) if P and j not in VAL]; vs = [Flow(Ps[j], sk, M, long=46 if Ps[j]['rough'] else int(c.get('vl', 46))) for j in VAL]; del Ps
    print(f'{name}: {c}, {sum(p.numel() for p in par)} numbers, {len(ws)} batches, atoms per orbital {np.mean([float(ST.at4(p.K).sum() / p.occ.sum()) for p in ws]):.1f}, {time.time() - t0:.0f} s', flush=True); t0 = time.time(); hist, curve = [], []; it = broken = skipped = 0; best = (9e9, None, 0); why = 'time'
    def check():
        v, r = score(vs, s8); curve.append((it, v)); print(f'  {it:5d} {time.time() - t0:4.0f} s, loss {np.nanmean(hist[-500:]) if hist else np.nan:6.2f} | held out: {v:.4f} | ' + ' | '.join(f'{k} ex {q[0]:.4f} eng {q[1]:.4f} failed {q[2]}' for k, q in r.items()) + f' | broken {broken}, skipped {skipped}, GPU {torch.cuda.max_memory_allocated() / 2**20:.0f} MB, RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GB, {pace.summary()}', flush=True); return v
    best = (check(), copy.deepcopy(M.state_dict()), 0); last = time.time()
    while True:
        f = (time.time() - t0) / tmax; stop = f >= 1
        if stop or it and it % ce == 0:
            v = check()
            if v < best[0]: best = (v, copy.deepcopy(M.state_dict()), it)
            old = [q for i, q in curve if i <= it - 1000]
            if not stop and old and min(q for i, q in curve if i > it - 1000) > 0.97 * min(old): why = 'no gain of 3 % in 1000 iterations'; stop = True
            if stop: break
        for g in opt.param_groups: g['lr'] = lr * min(1, (it + 1) / 30) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * f)))
        p = ws[int(torch.randint(len(ws), (1,)))]; P = p.P
        if p.k + W >= len(P['X']): p.reset()
        p.detach(); good = P['good'].clone(); loss = 0
        for j in range(W):
            R, bad = p.advance(); good = good & ~bad & (R < 0.5)
            if bool((bad & P['good']).any()): broken += 1; break
            e, q = TP.errors(p.b, p.C + p.t, p.r, p.q, *P['ref'][p.k], P['nat']); l = torch.log(e + 1e-8) + 0.3 * torch.log(q + 1e-8) + 5 * (R > 0.1) * e.clamp(max=1).sqrt()
            if j % fe == fe - 1:
                for (h, a), F in zip(wf, p.forces([h for h, _ in wf])): l = l + fe * a * torch.log(F + 1e-6)
            loss = loss + torch.where(good, torch.nan_to_num(l), 0.0).sum() / good.sum().clamp(min=1) / W
        if wg and it % pe == 0 and not bool(bad.any()): g = p.probe(); loss = loss + pe * wg * (torch.where(torch.isfinite(g) & (g < 6) & good[:, None], g, 0.0) - float(c.get('lim', 1.6))).clamp(min=0).pow(2).sum(-1).mean()
        opt.zero_grad()
        if torch.is_tensor(loss) and loss.requires_grad:
            loss.backward(); gn = torch.nn.utils.clip_grad_norm_(par, 1.0)
            if torch.isfinite(gn): opt.step()
            else: skipped += 1
            hist.append(float(loss.detach()))
        p.detach(); p.repair(bad | (R > 0.3)); pace.tick(); it += 1; t1 = time.time(); time.sleep(NAP * min(1.0, t1 - last)); last = time.time()
    torch.save(dict(c=c, net=best[1], it=best[2], curve=curve), f'{OUT}/tt_{name}.pt'); print(f'  {name}: stopped at {it} ({why}), kept iteration {best[2]}, held out {best[0]:.4f}, curve ' + ' '.join(f'{i}:{v:.4f}' for i, v in curve), flush=True)


def get(n):
    """Model and kind of flow."""
    if n in ('one', 'full2'): return TW.Two(dict(init='t_tail_8000', mode=n)), True
    if n[:4] == 'two:': return TW.get(n[4:]), True
    if n[:4] == 'raw:': return Tail(dict(core=n[4:])).to(dev), False
    q = torch.load(f'{OUT}/tt_{n}.pt', map_location=dev, weights_only=False); M = Tail(q['c']).to(dev); M.load_state_dict(q['net']); return M, False


def test(names, which, long):
    sk, s8 = T.tables('mio', f4), T.tables('mio', f8); tot, size = {}, {}; t0 = time.time()
    Ps = [P for P in torch.load(f'{D.ROOT}/multi_mio_test.pt', weights_only=False, mmap=True) if P['eps'] < 2e-5 and P['good'].any()] if which == 'mol' else [torch.load(ribbon_file(s, k), weights_only=False) for s in ('ribbon6x12', 'ribbon6x24') for k in ('large', 'small')]
    for P in Ps:
        P = T.on_gpu(P); rib = torch.tensor(['ribbon' in q for q in P['names']], device=dev); kind = 'large' if P['rough'] else 'small'; lg = long if which == 'mol' else 0
        for n in names:
            M, two = get(n)
            with torch.no_grad(): p = TW.Pair(P, {'mio': sk}, {'mio': 0.0}, M, long=lg) if two else Flow(P, sk, M, long=lg)
            E, A, dead = run(p, s8, two); good = P['good']
            if not two: z = size.setdefault((n, which), [0, 0, 0, 0]); q = float(p.occ.sum()); z[0] += float(ST.at4(p.K0).sum()); z[1] += q; z[2] += float(p.moved) * q; z[3] += q * p.k
            for lab, sel in (((kind, good), (kind + ' ribbon', good & rib)) if which == 'mol' else ((f'{kind} {P["names"][0]}', good),)): t = tot.setdefault((lab, n), [[], [], 0, 0]); t[0].append(E[:, :, sel & ~dead].flatten(1)); t[1].append(A[:, :, sel].flatten(1)); t[2] += int((dead & sel).sum()); t[3] += int(sel.sum())
            del p; torch.cuda.empty_cache()
    for lab in sorted({k[0] for k in tot}):
        for n in names:
            if (lab, n) in tot and tot[lab, n][3]: E, A, l, a = tot[lab, n]; E, A = torch.cat(E, 1), torch.cat(A, 1); print(f'  {lab:18s} {n:22s} ex {gm(E[0]):.4f} eng {gm(E[1]):.4f} | all paths ex {gm(A[0]):.4f} eng {gm(A[1]):.4f} (90 % {float(A[0].quantile(.9)):.4f}, worst {float(A[0].max()):.4f}) | failed {l} of {a}', flush=True)
    for (n, _), z in size.items(): print(f'  {n:22s} atoms per orbital {z[0] / z[1]:.1f}, atoms entering or leaving per orbital and geometry {z[2] / z[3]:.3f}')
    print(f'  {time.time() - t0:.0f} s, GPU {torch.cuda.max_memory_allocated() / 2**20:.0f} MB, RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GB')


ribbon_file = lambda s, k: f'{OUT}/ribpath_{s}_{k}.pt'
def refs(N=150, eps=1e-5):
    """Ribbon paths of N geometries with exact forces at the three checks, in the form of multi_mio_test.pt."""
    import bench_two as B; ST.DEV = T.dev = TP.dev = L.dev = 'cpu'; sk = D.SKTables('cpu', f8); at = (0, N // 2, 3 * N // 4, N - 1)
    for name in ('ribbon6x12', 'ribbon6x24'):
        m = B.system(name); z = torch.tensor(m['z'])[None]
        for kind in ('large', 'small'):
            fn = ribbon_file(name, kind)
            if os.path.exists(fn): continue
            t0 = time.time(); xs = torch.tensor(np.array(B.path(m['x'], kind, N))); F = [None] * N; dq = None; gaps = []
            for k in at:
                fk = f'{fn[:-3]}_{k}.npz'
                if os.path.exists(fk): q = np.load(fk); C, dq, gap = (torch.tensor(q[v]) for v in ('C', 'dq', 'gap')); F[k] = torch.tensor(q['F']); b = D.Batch(sk, z, xs[k][None])
                else:
                    b = D.Batch(sk, z, xs[k][None]); C, _ = b.exact(tol=1e-6, dq=dq); dq, gap = b.dq, b.gap; o = torch.ones(1, C.shape[2], dtype=f8); F[k] = ST.force(sk, z, xs[k][None], C, 0 * C, o, 'ex', None)[2]; np.savez(fk, C=C.numpy(), dq=dq.numpy(), gap=gap.numpy(), F=F[k].numpy()); print(f'  {name} {kind} geometry {k}: gap {float(gap):.2f} eV, SCF residual {b.scf_residual:.0e}, {time.time() - t0:.0f} s', flush=True)
                gaps.append(float(gap))
                if k == 0: o = torch.ones(1, C.shape[2], dtype=f8); C0 = L.localize(b, C, torch.tensor(m['lewis'])[None].double(), o); mask = ST.ao4(L.support(b, C0, b.hscc(dq)[0], eps, torch.tensor(m['home'])[None]), b, o); ref0 = (C.to(f4), dq.to(f4)); r0 = b.r.to(f4); q0 = b.q0.to(f4)
            torch.save(dict(meth='mio', names=[name], eps=eps, X=xs[:, None].to(f4), ref=[ref0] * N, good=torch.tensor([min(gaps) > 0.5]), rough=kind == 'large', C0=C0.to(f4) * mask.to(f4), mask=mask.to(f4), occ=o.to(f4), z=z, r0=r0, nat=b.real.sum(1), q0=q0, F=[f.to(f4) if f is not None else None for f in F], H=[], S=[]), fn); print(f'  {fn} written', flush=True)


if __name__ == '__main__':
    a = [q for q in sys.argv[2:] if '=' not in q]; kv = dict(q.split('=') for q in sys.argv[2:] if '=' in q)
    if 'pull' in kv: TP.PULL = float(kv['pull'])
    if 'do' in kv: DO = int(kv['do'])
    if sys.argv[1] == 'train': train(a[0], kv)
    elif sys.argv[1] == 'test': test(a[0].split(','), kv.get('set', 'mol'), int(kv.get('long', 150)))
    elif sys.argv[1] == 'refs': refs()
    else: raise SystemExit(__doc__)
