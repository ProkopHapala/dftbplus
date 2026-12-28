#!/usr/bin/env python3
"""Core + tail orbitals, C = K + T, without new training: which orbital-orbital products can be dropped, and what should be carried to the next geometry? (M1 in IDEAS.md)
Support of eps 1e-5 = core (eps of the core, larger) + tail. Dense masked algebra: tests accuracy, not time. `cost` = orbital-orbital operations left, 1 - (n_tail / n)^2 per atom, relative to the full support.
  full     everything exact inside the support (present method)
  noTT     tail-tail left out of C'SC and C'HC, between DIFFERENT orbitals; own tail kept (cheap)
  noTTd    as noTT, own tail left out too
  proj     as noTT, and on its tail atoms an orbital sees only the cores of the others (C R, SC A, HC R)
  push     as noTT, and tail-tail left out of the products with R only (all of the orthogonalization: C R, HC R); SC A is complete
  near     as push, and SC A on tail atoms without tails of the others if |A_ij| < NEAR eV
  onlyR, onlyA   as noTT, but only in C'SC / only in C'HC
  everyN   as push, but every N-th geometry is complete (N = 2, 4, 8)
  pullN    as push, tails pulled to the turned start orbitals with weight N/100 instead of 0.01
  Two orbitals carried: Q = short, normalized, solved by its own complete step inside the core; C = long. Names two_<options>:
     d = the change of Q and its charges in this geometry is added to C before the step of C (coarse correction)
     t = tail-tail dropped as in push;  h = the same, but T = C - Q (also inside the core) instead of the part of C outside the core
     pN = tails of C pulled with weight N/100 to the tails made from the residual of Q (their products are NOT in `cost`);  sN = pulled to the turned start orbitals instead (free)
  full2    two complete steps per geometry (upper limit for a second step); full2k: the second one only updates the core
  frozen   as proj, tails turned and extrapolated, corrected only by the push
  rebuild  only the core is carried; the tail is made new at each geometry from the residual, for energy and forces
  short    core only
Run: SK_DIR=<sets> python3 core_tail_test.py <network> <method> <core eps,...> [variant,...] [long=<number of geometries>]"""
import os, sys, time
import numpy as np, torch
import train_multi as T
TP, L, D, pace, dev, f4, f8 = T.TP, T.L, T.D, T.pace, T.dev, T.f4, T.f8
CFG = dict(K=None, tt=0, own=1, proj=0, push=0, near=0, frozen=0, A=1, R=1, every=0, pull=0, Q=None, dC=None, dq=None, goal=None, pg=0, hier=0, gate=None)                       # K: core mask


NEAR = float(os.environ.get('NEAR', 0.3))


def tail(C, K): return C - CFG['Q'] if CFG['hier'] else (1 - K) * C


def drop(C, XT, K):                                                      # T' X T, the part to leave out
    M = tail(C, K).mT @ XT; return M if not CFG['own'] else M - torch.diag_embed(torch.diagonal(M, dim1=1, dim2=2))


def right(Y, YK, X, K, small=True):                                                  # Y X; on tail atoms of orbital i only the cores of the others, and i itself
    if not (CFG['proj'] or CFG['push'] and small or CFG['near']): return Y @ X
    if CFG['near'] and not small:
        n = (X.abs() > NEAR).to(X.dtype); t = (CFG['full'] - K)[:, ::4]; s = CFG.setdefault('stat', [0., 0.]); f = CFG['full'][:, ::4]; s[0] += float(((t @ n) * t).sum()); s[1] += float((f.sum(2)**2).sum()); return K * (Y @ X) + (1 - K) * (YK @ X + (Y - YK) @ (X * n))
    d = torch.diagonal(X, dim1=1, dim2=2)[:, None]; return K * (Y @ X) + (1 - K) * (YK @ X + (Y - YK) * d)


def step(s, b, r0, mask, occ, net, five, stats=None):
    """TP.step with the products of CFG."""
    K = CFG['K']
    CFG['n'] = CFG.get('n', 0) + 1
    if K is None or CFG['every'] and CFG['n'] % CFG['every'] == 0: return ORIG(s, b, r0, mask, occ, net, five, stats)
    I = torch.diag_embed(occ); Rot = L.local_rotation_fast(s.x, b.x, b.real, r0); s.C = [L.rotate(c, Rot) for c in s.C]; s.x = b.x
    if five and len(s.C) == 5: C, n = sum(w * c for w, c in zip(TP.FIVE, s.C)), sum(w * q for w, q in zip(TP.FIVE, s.q))
    else: C, n = s.C[0], s.q[0]
    if s.ref is not None: s.ref = L.rotate(s.ref, Rot); C = C + (TP.PULL + (1 - K) * max(CFG['pull'] - TP.PULL, 0)) * (s.ref - C)
    if CFG['dC'] is not None: C, n = C + CFG['dC'], n + CFG['dq']
    if CFG['gate'] is not None: C, n = CFG['gate'](C, n)
    if CFG['pg']: C = C + CFG['pg'] * (1 - K) * mask * (CFG['goal'] - C)
    kp = (lambda C: CFG['Q']) if CFG['hier'] else (lambda C: K * C)
    over = lambda C, SC: I - C.mT @ SC + (drop(C, b.S @ tail(C, K), K) if CFG['tt'] and CFG['R'] else 0)
    C = C + 0.5 * mask * right(C, kp(C), over(C, b.S @ C), K); H, v = b.hscc(n); HC, SC = H @ C, b.S @ C; r = over(C, SC); A = C.mT @ HC - (drop(C, H @ tail(C, K), K) if CFG['tt'] and CFG['A'] else 0); rA = r @ A; Z = I + r; HK, SK = H @ kp(C), b.S @ kp(C)
    st = dict(SC=SC, r=r, Z=Z, HC=HC, A=A, H=H, dq=n, v=v, e=torch.diagonal(A, dim1=1, dim2=2), Res=HC + right(HC, HK, r, K) - right(SC, SK, A + rA + rA.mT, K, small=False)); C = C + (K if CFG['frozen'] else mask) * net(b, C, st, mask) + 0.5 * mask * right(C, kp(C), r, K)
    SC = b.S @ C; r = over(C, SC); q = b.atoms(2 * ((C + right(C, kp(C), r, K)) * SC).sum(-1)) - b.q0; s.C = [C] + s.C[:4]; s.q = [n + TP.CF * (q - n)] + s.q[:4]; return C, SC, r, q


ORIG = TP.step; TP.step = step


def force1(sk, P, x, C, K, cut):
    """Force with the first-order inverse overlap 2 - O, as in the engine; cut: O without tail-tail."""
    x = x.detach().requires_grad_(True); b = D.Batch(sk, P['z'], x); o = P['occ'].double(); I = torch.diag_embed(o)
    def Z(O, I_): t = (1 - K) * C; M = t.mT @ (b.S @ t) if cut else 0 * O; M = M - torch.diag_embed(torch.diagonal(M, dim1=1, dim2=2)); return 2 * I - (O * o[:, None] * o[..., None] - M)
    return -torch.autograd.grad(L.evaluate(b, C, o, exact=Z)['E'].sum(), x)[0]


def core(P, w, eps):
    b = w.P and D.Batch(w.sk, P['z'], P['X'][0]) if not P['H'] else T.Fixed(P['z'], P['X'][0], P['H'][0], P['S'][0], P['q0']); H = b.hscc(P['ref'][0][1])[0]; C = P['C0']; big = b.atoms(C**2).topk(2, dim=1).indices.mT; return L.support(b, C, H, eps, big).repeat_interleave(4, 1).to(f4) * P['mask']


VAR = dict(full=dict(), noTT=dict(tt=1), noTTd=dict(tt=1, own=0), proj=dict(tt=1, proj=1), push=dict(tt=1, push=1), near=dict(tt=1, push=1, near=1), frozen=dict(tt=1, proj=1, frozen=1), rebuild=None, short=None, onlyR=dict(tt=1, A=0), onlyA=dict(tt=1, R=0), **{f'every{k}': dict(tt=1, push=1, every=k) for k in (2, 4, 8)}, **{f'pull{k}': dict(tt=1, push=1, pull=k / 100) for k in (3, 10, 30)})


def short_step(w2, w, mod, full):
    """Step of the short orbitals Q; its change against the prediction, and the tails it implies."""
    s, P, k = w2.s, w2.P, w2.k + 1; Rot = L.local_rotation_fast(s.x, P['X'][k], P['z'] >= 0, P['r0']); C = [L.rotate(c, Rot) for c in s.C]; five = not P['rough'] and len(C) == 5
    C, q = (sum(a * c for a, c in zip(TP.FIVE, C)), sum(a * c for a, c in zip(TP.FIVE, s.q))) if five else (C[0], s.q[0]); C = C + TP.PULL * (L.rotate(s.ref, Rot) - C) if s.ref is not None else C
    keep = CFG['K']; CFG['K'] = None; _, r, bad = w2.advance(mod); CFG['K'] = keep; w2.repair(bad | (r > 0.3)); Q = w2.s.C[0]; ok = (~(bad | (r > 0.3)))[:, None]; return Q, torch.where(ok[..., None], Q - C, 0.), torch.where(ok, w2.s.q[0] - q, 0.), rebuilt(w2, mod, full) if CFG['pg'] else None


def options(v):
    pull = 0
    if 's' in v: v, q = v.split('s'); pull = int(q) / 100
    o = v[4:].split('p'); return dict(pull=pull, tt=int('t' in o[0] or 'h' in o[0]), push=int('t' in o[0] or 'h' in o[0]), hier=int('h' in o[0]), pg=int(o[1]) / 100 if len(o) > 1 else 0), 'd' in o[0]


def main(name, meth, cores, var, long=0):
    net = T.network(name); mod = net.base if net.only else net; sk, s8 = {meth: T.tables(meth, f4)}, T.tables(meth, f8); sh = {meth: 0.0 if net.raw else T.shift(meth)}; tot = {}; t0 = time.time()
    for P in torch.load(f'{D.ROOT}/multi_{meth}_test.pt', weights_only=False, mmap=True):
        if P['eps'] > 2e-5 or not P['good'].any(): continue
        P = T.on_gpu(P); G = len(P['X'])
        if long: ix = [abs((k + G - 1) % (2 * G - 2) - (G - 1)) for k in range(long)]; P['X'] = P['X'][ix]; P['ref'] = [P['ref'][i] for i in ix]; P['F'] = [P['F'][i] for i in ix]; P['rough'] = P['rough']      # back and forth on the same path
        full = P['mask']; n = len(P['X']); at = [n // 2, 3 * n // 4, n - 1]
        for ec in cores:
            K = core(P, Walk0(P, sk, sh), ec); nf, nk = (m.reshape(m.shape[0], -1, 4, m.shape[2]).amax(2).sum(2) for m in (full, K)); cost = [float((nf**2 - (nf - nk)**2).sum() / (nf**2).sum()), float((nk**2).sum() / (nf**2).sum())]; size = [float(nk.sum() / P['occ'].sum()), float(nf.sum() / P['occ'].sum())]
            for v in var:
                if v == 'full' and ec != cores[0]: continue
                P['mask'] = K if v in ('rebuild', 'short') else full; C0 = P['C0']; P['C0'] = C0 * P['mask']; CFG.update(K=None, tt=0, own=1, proj=0, push=0, near=0, frozen=0, A=1, R=1, every=0, pull=0, n=0, Q=None, dC=None, dq=None, goal=None, pg=0, hier=0, full=full); CFG.pop('stat', None)
                two = v[:4] == 'two_'
                if two: o, dd = options(v); CFG.update(K=K, **o); w2 = T.Walk(dict(P, mask=K, C0=C0 * K), sk, sh)
                elif v not in ('full', 'rebuild', 'short', 'full2', 'full2k'): CFG.update(K=K, **VAR[v])
                w = T.Walk(P, sk, sh); dead = ~P['good']; E, F, F1, rr, rr2 = [], [], [], [], []
                with torch.no_grad():
                    while w.k < n - 1:
                        if two: Q, dC, dq, CFG['goal'] = short_step(w2, w, mod, full); CFG['Q'] = Q; CFG['dC'], CFG['dq'] = (dC, dq) if dd else (None, None)
                        _, r, bad = w.advance(mod)
                        if v[:5] == 'full2': _, _, r_, _ = ORIG(w.s, w.b, P['r0'], full if v == 'full2' else K, P['occ'], mod, False); full_ = w.s.C[0]; w.s.C[0] = full_ if v == 'full2' else full_; del w.s.C[1], w.s.q[1]; r = r_.abs().amax((1, 2)); bad = bad | ~torch.isfinite(r)
                        pace.tick()
                        if two: rr2.append(((w.s.C[0] - Q)**2).sum((1, 2)) / P['occ'].sum(1))
                        pace.tick(); bad = bad | (r > 0.3); dead = dead | bad; w.repair(bad)
                        if w.k in at:
                            keep = w.s.C[0]
                            if v == 'rebuild': w.s.C[0] = rebuilt(w, mod, full)
                            E.append(w.energy_error() * 1e3); C = w.s.C[0].double(); x = P['X'][w.k].double(); w0 = w.sk
                            with torch.enable_grad(): f, g = L.forces(s8, P['z'], x, C, P['occ'].double()), force1(s8, P, x, C, K.double(), v != 'full')
                            e_ = lambda f: ((f - P['F'][w.k]).pow(2).sum((1, 2)) / P['nat']).sqrt(); F.append(e_(f)); F1.append(e_(g)); O = C.mT @ (w.b.S.double() @ C) - torch.diag_embed(P['occ'].double()); rr.append(O.abs().amax((1, 2))); w.s.C[0] = keep
                ok = P['good'] & ~dead
                if rr2: q_ = torch.stack(rr2)[:, ok]; print(f'    {v} core {ec:.0e} {"large" if P["rough"] else "small"}: |C - Q|^2 per orbital, first quarter {float(q_[:n // 4].mean()):.5f}, last {float(q_[-n // 4:].mean()):.5f}') if os.environ.get('VERBOSE') and q_.numel() else None
                t = tot.setdefault(('large' if P['rough'] else 'small', ec if v != 'full' else 0, v), [[], [], [], [], [], 0, 0]); t[5] += int((dead & P['good']).sum()); t[6] += int(P['good'].sum()); [t[i].extend(torch.stack(q)[:, ok].double().clamp(min=1e-7).flatten().tolist()) for i, q in enumerate((E, F, F1, rr))]; t[4].append(cost + size + [CFG['stat'][0] / CFG['stat'][1] if 'stat' in CFG else np.nan]); P['mask'], P['C0'] = full, C0
    CFG.update(K=None); print(f'{name}, {meth}, {long or 16} geometries, {time.time() - t0:.0f} s; energy [meV/atom], force [eV/Å] with exact inverse (90 %, worst) and as in the engine (first order; tail-tail dropped)')
    g = lambda q: np.exp(np.mean(np.log(q))) if q else float('nan')
    for (s, ec, v), (E, F, F1, R, c, lost, m) in sorted(tot.items(), key=lambda q: (q[0][0], q[0][1])): c = np.mean(c, 0); print(f'  {s} core {ec:7.0e} {v:9s} atoms {c[2] if ec else c[3]:5.1f} of {c[3]:.1f}, cost {1 if v == "full" else 2 if v == "full2" else c[0] + c[1] if v[:4] == "two_" and ("t" in v[4:] or "h" in v[4:]) else 1 + c[1] if v[:4] == "two_" or v == "full2k" else c[1] if v == "short" else c[0]:.2f}' + (f' (SC A {c[0] + c[4]:.2f})' if v == 'near' else '') + f' | energy {g(E):.4f} | force {g(F):.4f} (' + (f'{np.quantile(F, .9):.4f}, {max(F):.4f}' if F else '-') + f') | engine {g(F1):.4f} | overlap {g(R):.4f}' + (f' FAILED {lost} of {m}' if lost else ''), flush=True)


def Walk0(P, sk, sh): return T.Walk(P, sk, sh)


def rebuilt(w, mod, full):
    """T.tails, with the full support instead of a shell of 3 Å."""
    P, b, C, occ, m = w.P, w.b, w.s.C[0], w.P['occ'], w.P['mask']; I = torch.diag_embed(occ); SC = b.S @ C; R = I - C.mT @ SC; q = b.atoms(2 * ((C + C @ R) * SC).sum(-1)) - b.q0; H, v = b.hscc(q); HC = H @ C; A = C.mT @ HC; rA = R @ A; Z = I + R; st = dict(SC=SC, r=R, Z=Z, HC=HC, A=A, H=H, dq=q, v=v, e=torch.diagonal(A, dim1=1, dim2=2), Res=HC @ Z - SC @ (A + rA + rA.mT))
    X = C + (full - m).clamp(min=0) * mod(b, C, st, full); return X + 0.5 * full * (X @ (I - X.mT @ (b.S @ X)))


if __name__ == '__main__':
    a = [q for q in sys.argv[1:] if not q.startswith('long=')]; lg = [int(q[5:]) for q in sys.argv[1:] if q.startswith('long=')]; main(a[0], a[1], [float(q) for q in a[2].split(',')], a[3].split(',') if len(a) > 3 else ['full', 'noTT', 'push', 'near', 'rebuild', 'short'], lg[0] if lg else 0)
