#!/usr/bin/env python3
"""Training of the local kernel on the states it produces itself (float64, exact references made at the start, nothing on disk).
Start of every training step: orbitals of the undistorted geometry, turned, plus j = 0..J of the model's own steps WITHOUT mixing; then ONE step is trained. Without this (J=0) the model never sees its own errors and repeated steps can be unstable.
Loss: sqrt of the remaining share of the energy error + of the density error, one step. Reported: error on training molecules (capacity) and on unseen systems (transfer), and 10 steps without mixing (stability).
Run: python3 train_roll.py <iterations> <config> ...     config as in stencil.py plus J=, n= reference batches, a= largest learning rate, M=0 error relative to the state before the step (old), c= strength of the bond screening [e/eV] (see screen_test.py)"""
import sys, time
import numpy as np, torch
import torch_dftb as D, lo_torch as L, stencil as S
from screen_test import Screen
dev, f4, f8 = 'cuda', torch.float32, torch.float64; KW = S.SOLVER[1]; FLOOR = 1e-5                          # eV per atom: below this an error counts as zero


def build(cfg, base): g = lambda k, d=0: int(cfg.get(k, d)); return S.Stencil(base, cfg.get('R', 4.0), g('W', 32), g('L'), H=g('H', 1), P=g('P', 1), G=g('G'), F=g('F'), N=g('N', 1), B=g('B', 1), O=g('O', 8)).to(dev).double()


def references(pool, n, B, seed):
    s4, s8, gen, out, drop = D.SKTables(dev, f4), D.SKTables(dev, f8), torch.Generator(dev).manual_seed(seed), [], 0
    for _ in range(n):
        with torch.no_grad():
            b, C, m, o = pool.sample(s4, B, gen, rich=True); b = D.Batch(s8, b.z, b.x.double()); Cx, Ex = b.exact(tol=1e-6); k = Cx.shape[2]; o = o[:, :k].double(); C, m = C[..., :k].double(), m[..., :k].double(); st = L.evaluate(b, C, o, exact='newton'); good = (b.gap > 0.5) & torch.isfinite(Ex) & (st['r'].abs().amax((1, 2)) < 0.3); drop += int((~good).sum())
            C = torch.where(good[:, None, None], C, Cx * (m > 0)); out.append((b, C, m, o, Cx, Ex, good.double()))
    return out, drop


def train(cfg, refs, iters):
    torch.manual_seed(int(cfg.get('seed', 0))); base = L.Fitted14(S.TH, dev, f8); model = build(cfg, base); net = model; model = Screen(net, 'bond', cfg['c']) if 'c' in cfg else net; lr, J = cfg.get('a', 3e-3), int(cfg.get('J', 4)); opt = torch.optim.Adam(net.parameters(), lr=lr); gen = torch.Generator('cpu').manual_seed(2); bad = unstable = rolled = 0; hist = []
    for it in range(iters):
        for g in opt.param_groups: g['lr'] = lr * min(1, (it + 1) / 50) * (0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * it / iters)))
        b, C, m, o, Cx, Ex, good = refs[int(torch.randint(len(refs), (1,), generator=gen))]; b.owner = None; nat = (b.z >= 0).sum(1); j = int(torch.randint(J + 1, (1,), generator=gen)); C0 = C
        with torch.no_grad():
            s0 = L.evaluate(b, C, o, exact='newton'); E0 = s0['E'] - Ex; D0 = o.sum(1) - (s0['Z'] * ((T := s0['SC'].mT @ Cx) @ T.mT)).sum((1, 2))
            for _ in range(j):                                      # own steps, no mixing; a sample whose error grows beyond 3 x the start keeps its last good state
                st = L.evaluate(b, C, o, exact='newton'); Cn = L.run(b, C, m, o, model, 1, depth=0, exact=False, **KW)[0][1]; sn = L.evaluate(b, torch.nan_to_num(Cn), o, exact='newton'); ok = torch.isfinite(Cn).flatten(1).all(1) & torch.isfinite(sn['E']) & (sn['E'] - Ex < 3 * E0 + FLOOR * nat) & (sn['r'].abs().amax((1, 2)) < 0.3); C = torch.where(ok[:, None, None], Cn, C); unstable += int(((~ok) * good).sum()); rolled += int(good.sum())
        b.owner = None; S_ = []; Cs, _ = L.run(b, C, m, o, model, 1, exact=False, on_state=S_.append, **KW); den = lambda s: o.sum(1) - (s['Z'] * ((T := s['SC'].mT @ Cx) @ T.mT)).sum((1, 2)); e = [s['E'] - Ex for s in S_]; d = [den(s) for s in S_]
        if cfg.get('M', 1): e[0], d[0] = E0, D0                     # error left after j + 1 steps relative to the START, not to the state before the step: nearly converged states then weigh little
        q = ((e[1].clamp(min=0) + FLOOR * nat) / (e[0].detach().clamp(min=0) + FLOOR * nat)).sqrt() + ((d[1].clamp(min=0) + 1e-6 * nat) / (d[0].detach().clamp(min=0) + 1e-6 * nat)).sqrt(); loss = (q.clamp(max=20) * good).sum() / good.sum()
        opt.zero_grad(); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); hist.append(float(loss))
        if torch.isfinite(gn): opt.step()
        else: bad += 1
    return model, hist, bad, unstable / max(rolled, 1)


def on_training(model, refs):
    s8 = D.SKTables(dev, f8); F = [[], []]
    for b, C, m, o, Cx, Ex, good in refs:
        b.owner = None
        with torch.no_grad(): Cs = L.run(b, C, m, o, model, 2, exact=False, **KW)[0]
        Fx = L.forces(s8, b.z, b.x, Cx, o); nat = (b.z >= 0).sum(1)
        for k in (1, 2): F[k - 1].append((((L.forces(s8, b.z, b.x, Cs[k], o) - Fx).pow(2).sum((1, 2)) / nat).sqrt())[good > 0])
    return [float(torch.cat(f).log().mean().exp()) for f in F]


def stability(model, cases, k=10):
    s8 = D.SKTables(dev, f8); fail, err = 0, []
    for c in cases:
        b = D.Batch(s8, c['z'], c['x']); o = torch.ones(1, c['C'].shape[2], dtype=f8, device=dev); e0 = float(L.evaluate(b, c['C'], o, exact=True)['E'][0] - c['E'][0])
        with torch.no_grad(): C = L.run(b, c['C'], c['mask'].to(f8), o, model, k, depth=0, exact=False, **KW)[0][-1]; E = float(L.evaluate(b, C, o, exact='newton')['E'][0] - c['E'][0]) if torch.isfinite(C).all() else np.nan
        if not np.isfinite(E) or abs(E) > e0: fail += 1
        else: err.append(max(E, 1e-6) / b.N * 1e3)
    return fail, float(np.exp(np.mean(np.log(err)))) if err else np.nan


if __name__ == '__main__':
    iters = int(sys.argv[1]); cases = S.test_cases(); pool = torch.load(f'{D.ROOT}/pool.pt', map_location=dev, weights_only=False); t0 = time.time(); cs = [{k: float(v) for k, v in (x.split('=') for x in c.split(','))} for c in sys.argv[2:]]; refs, drop = references(pool, int(max(c.get('n', 60) for c in cs)), 32, 1); new, _ = references(pool, 4, 32, 77); print(f'{len(refs) * 32} reference samples in {time.time() - t0:.0f} s, {drop} unusable; {torch.cuda.memory_allocated() / 2**20:.0f} MB', flush=True)
    print('force error [eV/Å]: training molecules, new deformations, steps 1 2 | 10 unseen molecules, steps 1 2 3 | 4 unseen larger systems, steps 1 2 3 | 10 steps without mixing: failures, energy error [meV/atom]')
    for name, mod in [('14 numbers', L.Fitted14(S.TH, dev, f8))] + list(zip(sys.argv[2:], cs)):
        t0 = time.time(); note = ''
        if isinstance(mod, dict): c = mod; mod, h, bad, un = train(c, refs[:int(c.get('n', 60))], iters); q = max(len(h) // 10, 1); note = f'loss {np.mean(h[:q]):.3f} -> {np.mean(h[-q:]):.3f}, own steps refused {un * 100:.1f} %, {bad} batches skipped, {sum(p.numel() for p in getattr(mod, "mod", mod).parameters())} par, {time.time() - t0:.0f} s'; torch.save(getattr(mod, 'mod', mod).state_dict(), f'{D.ROOT}/roll_{iters}_{name.replace("=", "").replace(",", "_")}.pt')
        a, r, s = on_training(mod, new), S.evaluate_model(mod, cases, S=1), stability(mod, cases); print(f'{name:34s} ' + ' '.join(f'{x:.4f}' for x in a) + ' | ' + ' | '.join(' '.join(f'{x:.4f}' for x in r[k][1][1:]) for k in (False, True)) + f' | {s[0]} of {len(cases)}, {s[1]:.3f}   {note}', flush=True)
