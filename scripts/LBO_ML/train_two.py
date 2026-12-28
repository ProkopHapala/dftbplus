#!/usr/bin/env python3
"""Two-level step (E60): short orbitals Q (complete step inside the core), their change as a coarse correction of the long orbitals C, then the step of C without tail-tail products. Short trainings with a TIME budget, for comparing variants, not for the last digit.
  train <name> <methods> mode=<one|full2|two> [min=3] [core=3e-3] [sep=1: own kernel for Q] [gate=0|1|2: coarse change taken fully | 3 numbers | small network that sees the change of Q and C - Q] [pull=0.1] [tt=1: tail-tail products dropped | 0: complete products, as in the OpenCL engine; use pull=0.01] [lean=1: Q takes the predicted charges of C, one H per geometry] [init=t_tail_8000] [seed=0]
  test <method> <name,...> [long=150]        unseen molecules, eps 1e-5, ribbons also separately; a name with '=mode' runs untrained weights in that mode (e.g. t_tail_8000=two)"""
import os, sys, time
import numpy as np, torch
import core_tail_test as X
T, TP, L, D, pace, dev, f4, f8, CFG = X.T, X.TP, X.L, X.D, X.pace, X.dev, X.f4, X.f8, X.CFG
lg = lambda x: (torch.log10(x + 1e-12) + 6) / 3


class Gate(torch.nn.Module):
    """C += g1 dQ + g2 (Q - K C), charges += g3 dq. kind 1: three numbers; 2: g1, g2 per atom and orbital from invariant sizes. Starts at g1 = g3 = 1, g2 = 0."""
    def __init__(self, kind):
        super().__init__(); self.kind = kind; self.g = torch.nn.Parameter(torch.tensor([1., 0., 1.])); self.net = torch.nn.Sequential(torch.nn.Linear(8, 24), torch.nn.SiLU(), torch.nn.Linear(24, 24), torch.nn.SiLU(), torch.nn.Linear(24, 2)) if kind == 2 else None
        if self.net: torch.nn.init.zeros_(self.net[-1].weight); torch.nn.init.zeros_(self.net[-1].bias)
    def forward(self, C, n, dQ, dq, Q, K):
        if not self.kind: return C + dQ, n + dq
        g1, g2 = self.g[0], self.g[1]; d = Q - K * C
        if self.net:
            B, N4, m = C.shape; at = lambda v: (v**2).reshape(B, N4 // 4, 4, m).sum(2); a, c, e = at(dQ), at(C), at(d); w = lambda v: v.sum(1, keepdim=True).expand_as(a); o = self.net(torch.stack([lg(a), lg(c), lg(e), lg(w(a)), lg(w(e)), lg(w(a).amax(2, keepdim=True).expand_as(a)), lg((dq**2).sum(1))[:, None, None].expand_as(a), K[:, ::4]], -1)); g1, g2 = (g1 + o[..., 0]).repeat_interleave(4, 1), (g2 + o[..., 1]).repeat_interleave(4, 1)
        return C + g1 * dQ + g2 * d, n + self.g[2] * dq


class Two(torch.nn.Module):
    def __init__(self, c):
        super().__init__(); self.c = c; self.mode = c.get('mode', 'two'); init = c.get('init', 't_tail_8000'); self.C, self.sh = self.load(init), not torch.load(f'{D.ROOT}/multi_net_{init}.pt', map_location='cpu', weights_only=False)['raw']; two = self.mode == 'two'; self.Q = self.load(init) if two and int(c.get('sep', 0)) else None; self.gate = Gate(int(c.get('gate', 0))).to(dev) if two else None; self.core, self.pull = float(c.get('core', 3e-3)), float(c.get('pull', 0.1)); self.tt = int(c.get('tt', 1)); self.lean = int(c.get('lean', 0))
    @staticmethod
    def load(name): n = T.network(name); n.base.t = torch.nn.Parameter(n.base.t.detach().clone()) if not isinstance(n.base.t, torch.nn.Parameter) else n.base.t; return n


def plain(): CFG.update(K=None, tt=0, push=0, own=1, pull=0, dC=None, gate=None, hier=0, pg=0, goal=None)


class Pair:
    """Walk of one batch in the mode of the model."""
    def __init__(self, P, sk, sh, M, noise=0.0, gen=None, long=0):
        G = len(P['X'])
        if long: ix = [abs((k + G - 1) % (2 * G - 2) - (G - 1)) for k in range(long)]; P = dict(P, X=P['X'][ix], ref=[P['ref'][i] for i in ix], **{q: [P[q][i] for i in ix] for q in ('F', 'H', 'S') if P[q]})
        self.P, self.M = P, M; plain(); self.w = T.Walk(P, sk, sh, noise, gen); self.K = X.core(P, self.w, M.core) if M.mode == 'two' else None; self.w2 = T.Walk(dict(P, mask=self.K, C0=P['C0'] * self.K), sk, sh, noise, gen) if self.K is not None else None
    def reset(self): self.w.reset(); self.w2.reset() if self.w2 else None
    def detach(self): self.w.s.detach(); self.w2.s.detach() if self.w2 else None
    def repair(self, bad): self.w.repair(bad); self.w2.repair(bad) if self.w2 else None
    def advance(self):
        M, w, P = self.M, self.w, self.P; plain(); self.Q = None
        if self.w2:
            CFG.update(pg=0)
            if M.lean: self.w2.s.q = list(w.s.q)
            Q, dC, dq, _ = X.short_step(self.w2, w, M.Q or M.C, P['mask']); dq = 0 * dq if M.lean else dq; self.Q = Q; CFG.update(K=self.K, tt=M.tt, push=M.tt, pull=M.pull, gate=lambda C, n: M.gate(C, n, dC, dq, Q, self.K))
        out = w.advance(M.C); plain()
        if M.mode == 'full2':
            C, SC, r, q = X.ORIG(w.s, w.b, P['r0'], P['mask'], P['occ'], M.C, False); del w.s.C[1], w.s.q[1]; e = TP.errors(w.b, C, r, q, *P['ref'][w.k], P['nat']); R = r.detach().abs().amax((1, 2)); out = e, R, ~(torch.isfinite(R) & torch.isfinite(e[0]) & torch.isfinite(e[1]))
        return out


def data(m, part): return [P for P in torch.load(f'{D.ROOT}/multi_{m}{part}.pt', weights_only=False, mmap=True) if P['eps'] < 2e-5 and P['good'].any()]


def train(name, meths, c):
    ms = meths.split(','); torch.manual_seed(int(c.get('seed', 0))); M = Two(c); par = [p for p in M.parameters() if p.requires_grad]; lr, W, tmax = float(c.get('a', 1e-3)), 4, 60 * float(c.get('min', 3)); opt = torch.optim.Adam(par, lr=lr); gen = torch.Generator(dev).manual_seed(5 + int(c.get('seed', 0))); sks = {m: T.tables(m, f4) if m not in T.FIX else None for m in ms}; shs = {m: T.shift(m) if M.sh else 0.0 for m in ms}
    with torch.no_grad(): groups = [[Pair(T.on_gpu(P), sks, shs, M, 0.05, gen, 46) for P in data(m, '')] for m in ms]
    print(f'{name}: {meths} {c}, {sum(p.numel() for p in par)} numbers, batches {[len(g) for g in groups]}', flush=True); t0 = time.time(); hist = []; it = broken = skipped = 0
    while (f := (time.time() - t0) / tmax) < 1:
        for g in opt.param_groups: g['lr'] = lr * min(1, (it + 1) / 30) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * f)))
        ws = groups[it % len(ms)]; p = ws[int(torch.randint(len(ws), (1,)))]; w = p.w
        if w.k + W >= len(p.P['X']): p.reset()
        p.detach(); good = p.P['good'].clone(); loss = 0
        for _ in range(W):
            (e, q), r, bad = p.advance(); good = good & ~bad & (r < 0.5)
            if bool((bad & p.P['good']).any()): broken += 1; break
            l = torch.log(e + 1e-8) + 0.3 * torch.log(q + 1e-8) + 5 * (r > 0.1) * e.clamp(max=1).sqrt()
            l = l + (torch.log(w.force_error() + 1e-6) if p.P['F'] else torch.log(w.energy_error().clamp(min=0).float() + 1e-6))
            if p.w2: l = l + 0.2 * torch.log(p.w2.density_error(p.w2.s.C[0])[0] + 1e-8)                   # Q stays a solution of its own
            loss = loss + torch.where(good, torch.nan_to_num(l), 0.0).sum() / good.sum().clamp(min=1) / W
        if not bool(bad.any()): v, net = (p.w2, M.Q or M.C) if p.w2 and it % 2 else (w, M.C); g = v.probe(net, 3); loss = loss + 5 * (torch.where(torch.isfinite(g) & (g < 6) & good[:, None], g, 0.0) - 1.6).clamp(min=0).pow(2).sum(-1).mean()
        opt.zero_grad()
        if torch.is_tensor(loss) and loss.requires_grad:
            loss.backward(); gn = torch.nn.utils.clip_grad_norm_(par, 1.0)
            if torch.isfinite(gn): opt.step()
            else: skipped += 1
            hist.append(float(loss.detach()))
        p.detach(); p.repair(bad | (r > 0.3)); pace.tick(); it += 1
    k = max(1, len(hist) // 6); torch.save(dict(c=c, net=M.state_dict(), it=it), f'{D.ROOT}/two_{name}.pt'); print(f'  {it} iterations, {time.time() - t0:.0f} s, loss in sixths ' + ' '.join(f'{np.nanmean(hist[i:i + k]):.2f}' for i in range(0, k * 6, k)) + f', broken {broken}, skipped {skipped}, gate {[round(float(v), 3) for v in M.gate.g] if M.gate else "-"}, {torch.cuda.max_memory_allocated() / 2**20:.0f} MB, {pace.summary()}', flush=True)


def get(n):
    if '=' in n: i, m = n.split('='); return Two(dict(init=i, mode=m))
    q = torch.load(f'{D.ROOT}/two_{n}.pt', map_location=dev, weights_only=False); M = Two(q['c']); M.load_state_dict(q['net']); return M


def test(m, names, long=150):
    sk, s8 = {m: T.tables(m, f4) if m not in T.FIX else None}, T.tables(m, f8) if m not in T.FIX else None; tot = {}
    for P in data(m, '_test'):
        P = T.on_gpu(P); rib = torch.tensor(['ribbon' in q for q in P['names']], device=dev)
        for n in names:
            M = get(n)
            with torch.no_grad(): p = Pair(P, sk, {m: T.shift(m) if M.sh else 0.0}, M, long=long)
            w = p.w; N = len(p.P['X']); dead = ~P['good']; E, F = [], []
            with torch.no_grad():
                while w.k < N - 1:
                    _, r, bad = p.advance(); pace.tick(); bad = bad | (r > 0.3); dead = dead | bad; p.repair(bad)
                    if w.k in (N // 2, 3 * N // 4, N - 1):
                        E.append(w.energy_error() * 1e3)
                        if s8 is not None:
                            with torch.enable_grad(): f = L.forces(s8, P['z'], p.P['X'][w.k].double(), w.s.C[0].double(), P['occ'].double())
                            F.append(((f - p.P['F'][w.k]).pow(2).sum((1, 2)) / P['nat']).sqrt())
            ok = P['good'] & ~dead; s = 'large' if P['rough'] else 'small'
            for key, sel in ((s, ok), (s + ' ribbon', ok & rib)): al = P['good'] & (rib if 'rib' in key else ~rib | rib); t = tot.setdefault((key, n), [[], [], 0, 0]); t[2] += int((al & dead).sum()); t[3] += int(al.sum()); t[0] += torch.stack(E)[:, sel].double().clamp(min=1e-5).flatten().tolist(); t[1] += torch.stack(F)[:, sel].double().flatten().tolist() if F else []
    print(f'{m}, unseen molecules, {long} geometries: energy [meV/atom], force [eV/Å]'); g = lambda v: f'{np.exp(np.mean(np.log(v))):.4f} (90 % {np.quantile(v, .9):.4f}, worst {max(v):.4f})' if v else '-'
    for key in ('large', 'small', 'large ribbon', 'small ribbon'):
        for n in names:
            if (key, n) in tot and tot[key, n][3]: E, F, l, a = tot[key, n]; print(f'  {key:12s} {n:18s} energy {g(E):42s} force {g(F):42s} failed {l} of {a}', flush=True)


if __name__ == '__main__':
    a = sys.argv; kv = dict(q.split('=') for q in a[4:]) if a[1] == 'train' else {}
    train(a[2], a[3], kv) if a[1] == 'train' else test(a[2], a[3].split(','), int(a[4].split('=')[1]) if len(a) > 4 else 150)
