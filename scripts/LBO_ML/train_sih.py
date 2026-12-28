#!/usr/bin/env python3
"""Pilot (E52): the learned step for hydrogenated silicon nanocrystals with defects, pbc-0-3 tables. Same network and flow as train_path.py (one electronic step per geometry, no inverse overlap); Si takes the place of C, its lengths are those of silicon.
Crystals: gen_sih.mjs (generator of FireCore: facets, 5/7 rings, dimers, silyl) + bulk defects made here: vacancy filled with 4 H, vacancy with two new Si-Si bonds, bond switch (rings of 5 and 7 inside).
Tested on crystals larger than any in the training and on held-out small ones.
Run: node gen_sih.mjs ../../debug/omm_local/sih/crystals.json
     python3 train_sih.py crystals           defects, relaxation (springs, then a few steps with exact DFTB) -> sih/molecules.npz
     python3 train_sih.py refs               localized states and exact electrons along paths -> sih/refs.pt
     python3 train_sih.py train <minutes> <name> [key=value]     keys: a learning rate, W geometries in the gradient, base=1 only the 6 numbers, seed
     python3 train_sih.py cut <eps>              the same paths with supports cut at another threshold -> sih/refs_<eps>.pt; use with REFS=refs_<eps>.pt in the environment
                                             more keys of train: it=<iterations, instead of minutes>, NW width of the network (orbital part NW/4), F weight of log(force error^2), rest=1 compare with the resting state inside the supports
     python3 train_sih.py rough <eps>            adds rough paths: test part 'rough' (PARTS), training in refs_<eps>_r.pt
     python3 train_sih.py test <name> ...    force error on the test paths;  CF=<charge factor, 0.4: with 0.6 the charges of crystals above 95 atoms diverge> PARTS=big EPS=<support threshold, 1e-5> in the environment"""
import json, os, sys, time
os.environ.setdefault('SK_DIR', '/home/prokophapala/SIMULATIONS/dftbplus/slakos/pbc/pbc-0-3'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '8')
import numpy as np, torch
import torch_dftb as D, lo_torch as L, stencil as S, train_guess as TG, train_path as TP
D.ELEMS[:] = ['H', 'Si', 'Si', 'Si']; D.Q0['Si'] = 4.; L.RC = 2.8; S.Stencil.RBOND = 3.6; TG.EPS = 1e-5; RNET = 5.5; TP.CF = float(os.environ.get('CF', 0.4))      # slots 2, 3 are unused copies
dev, f4, f8 = 'cuda', torch.float32, torch.float64; OUT = f'{D.ROOT}/../sih'; REFS = os.environ.get('REFS', 'refs.pt'); BIG = 95                                  # crystals above BIG atoms are only for the test


def adjacency(n, bonds): A = np.zeros((n, n), bool); A[bonds[:, 0], bonds[:, 1]] = A[bonds[:, 1], bonds[:, 0]] = True; return A


def bulk_defect(z, x, bonds, kind, rng):
    """One defect inside the crystal; new (z, x, bonds) or None if there is no place for it."""
    n = len(z); A = adjacency(n, bonds); si = lambda a: np.nonzero(A[a] & (z == 1))[0]; full = [a for a in range(n) if z[a] == 1 and len(si(a)) == 4]
    if not full: return None
    a = int(rng.choice(full)); nb = si(a)
    if kind == 'switch':                                               # bond switch of Wooten, Winer and Weaire: c-a-b-d -> c-b, a-d
        b = int(rng.choice(nb)); c = [q for q in si(a) if q != b]; d = [q for q in si(b) if q != a]; opt = [(p, q) for p in c for q in d if not A[p, q] and not A[p, b] and not A[a, q]]
        if not opt: return None
        c, d = max(opt, key=lambda o: np.linalg.norm(x[o[0]] - x[o[1]]) + rng.uniform(0, 0.1)); A[a, c] = A[c, a] = A[b, d] = A[d, b] = False; A[a, d] = A[d, a] = A[b, c] = A[c, b] = True
    else:
        A[a] = A[:, a] = False; new = []
        if kind == 'vacancy2': A[nb[0], nb[1]] = A[nb[1], nb[0]] = A[nb[2], nb[3]] = A[nb[3], nb[2]] = True
        else: new = [(i, x[i] + 1.48 * (x[a] - x[i]) / np.linalg.norm(x[a] - x[i])) for i in nb]
        k = np.arange(n) != a; ix = np.cumsum(k) - 1; z, x, A = z[k], np.vstack([x[k]] + [p[None] for _, p in new]), A[np.ix_(k, k)]; m = len(z); B = np.zeros((m + len(new),) * 2, bool); B[:m, :m] = A; z = np.append(z, np.zeros(len(new), int))
        for j, (i, _) in enumerate(new): B[m + j, ix[i]] = B[ix[i], m + j] = True
        A = B
    return z, x, np.argwhere(np.triu(A))


def springs(z, x, bonds):
    """Bond lengths, tetrahedral angles and contacts; only to get near the minimum with the given bonds."""
    from scipy.optimize import minimize
    n = len(z); A = adjacency(n, bonds); T = lambda v: torch.tensor(v); i, j = bonds.T; r0 = T(np.where(z[i] + z[j] == 2, 2.35, 1.49)); tr = T(np.array([(a, *np.nonzero(A[a])[0][[p, q]]) for a in range(n) if z[a] == 1 for p in range(4) for q in range(p)])); near = A | (A.astype(int) @ A > 0) | np.eye(n, dtype=bool); p, q = np.nonzero(np.triu(~near)); far = T(np.array([2.1, 3.0, 3.6])[z[p] + z[q]])
    def f(v):
        y = torch.tensor(v.reshape(-1, 3), requires_grad=True); u, w = (y[tr[:, k]] - y[tr[:, 0]] for k in (1, 2)); E = 5 * ((y[i] - y[j]).norm(dim=1) - r0).pow(2).sum() + ((u * w).sum(1) / u.norm(dim=1) / w.norm(dim=1) + 1 / 3).pow(2).sum() + 2 * (far - (y[p] - y[q]).norm(dim=1)).clamp(min=0).pow(2).sum(); E.backward(); return E.item(), y.grad.numpy().ravel()
    return minimize(f, x.ravel(), jac=True, method='L-BFGS-B', options=dict(maxiter=300)).x.reshape(-1, 3)


def lewis(z, x, bonds):
    """One orbital per bond from sp3 hybrids; [4N, bonds], AO order s, y, z, x."""
    C = np.zeros((4 * len(z), len(bonds)))
    for k, (a, b) in enumerate(bonds):
        for p, q in ((a, b), (b, a)):
            u = (x[q] - x[p]) / np.linalg.norm(x[q] - x[p]); C[4 * p, k] = 0.5 if z[p] else 1.0
            if z[p]: C[4 * p + 1:4 * p + 4, k] = np.sqrt(0.75) * u[[1, 2, 0]]
    return C


def crystals(steps=20):
    from relax_test import Repulsion; from relax_cl import lbfgs
    Q = json.load(open(f'{OUT}/crystals.json')); raw, out = [], []; rng = np.random.default_rng(1); drop = []; seen = set(); t0 = time.time()
    for q in Q:
        if not q['Z']: continue
        z = (np.array(q['Z']) == 14).astype(int); raw.append((q['name'], z, np.array(q['pos'], float).reshape(-1, 3), np.array(q['bonds'], int).reshape(-1, 2)))
    for nm, z, x, b in list(raw):
        if nm in ('sphere4.5', 'sphere5', 'sphere5.5', 'sphere6', 'cube', 'octahedron', 'sphere6.5', 'sphere7.5'):
            for kind in ('vacancyH', 'vacancy2', 'switch'):
                for s in range(2):
                    r = bulk_defect(z, x, b, kind, rng)
                    if r is not None: raw.append((f'{nm}_{kind}{s}', *r))
    sk = D.SKTables(dev, f8); rep = Repulsion()
    for nm, z, x, b in raw:
        A = adjacency(len(z), b); val = A.sum(1); key = (len(z), len(b), tuple(np.round(np.sort(np.linalg.eigvalsh(A + 0.3 * np.diag(z))), 6)))         # same bonds = same crystal
        if (val != np.where(z == 1, 4, 1)).any(): drop.append(f'{nm}: valence'); continue
        if key in seen: continue
        seen.add(key); x = springs(z, x, b); zt = torch.tensor(z, device=dev)[None]; st = dict(dq=None)
        def force(y): c = D.Batch(sk, zt, torch.tensor(y, device=dev)[None]); C, _ = c.exact(tol=1e-5, dq=st['dq']); st.update(dq=c.dq, gap=float(c.gap)); v = c.x[0].clone().requires_grad_(True); return (L.forces(sk, zt, c.x, C, torch.ones(1, C.shape[2], dtype=f8, device=dev))[0] - torch.autograd.grad(rep(zt[0], v), v)[0]).cpu().numpy()
        xs, fm, _ = lbfgs(force, x, 0.05, steps if len(z) <= 90 else steps // 2); x = xs[int(np.nanargmin(fm))]; d = np.linalg.norm(x[b[:, 0]] - x[b[:, 1]], axis=1) / np.where(z[b].sum(1) == 2, 2.35, 1.49)
        if st['gap'] < 0.5 or not d.max() < 1.25: drop.append(f'{nm}: gap {st["gap"]:.2f} eV, longest bond {d.max():.2f}'); continue
        out.append(dict(name=nm, z=z, x=x, lewis=lewis(z, x, b), home=b, fam='sih')); print(f'  {nm:26s} {len(z):4d} atoms, largest force {fm[0]:.2f} -> {np.nanmin(fm):.3f} eV/Å in {len(xs) - 1} steps, gap {st["gap"]:.2f} eV, bonds {d.min():.2f} - {d.max():.2f}, {time.time() - t0:.0f} s', flush=True)
    np.savez_compressed(f'{OUT}/molecules.npz', data=np.array(out, dtype=object)); print(f'{len(out)} crystals; dropped: ' + '; '.join(drop))


def split():
    M = list(np.load(f'{OUT}/molecules.npz', allow_pickle=True)['data']); small = sorted((m for m in M if len(m['z']) <= BIG), key=lambda m: m['name']); big = [m for m in M if len(m['z']) > BIG]; k = np.random.default_rng(3).permutation(len(small)); h = set(k[:8].tolist()); return [m for i, m in enumerate(small) if i not in h], [small[i] for i in sorted(h)], big


def pool(ms, nv=1): old = D.load; q = {m['name']: m for m in ms}; D.load = lambda n, g=0: q[n]; r = TG.Pool(D.SKTables(dev, f8), list(q), nv); D.load = old; return r


def refs(P=9, G=24):
    tr, ho, big = split(); print('held out:', ', '.join(m['name'] for m in ho)); print('large:', ', '.join(f'{m["name"]} {len(m["z"])}' for m in big)); tr.sort(key=lambda m: len(m['z'])); h = len(tr) // 2; R = dict(train=[], small=[], big=[])
    for part, ms, n, B, seed in (('train', tr[:h], P, 6, 1), ('train', tr[h:], P, 3, 2), ('small', ho, 2, 4, 77), ('big', big, 6, 1, 78)): p = pool(ms); print(f'  {part}: atoms in a support {float(p.mask[:, ::4].sum() / p.occ.sum()):.0f} of {np.mean([len(m["z"]) for m in ms]):.0f}', flush=True); R[part] += TP.Paths(p, n, G, B, seed).L; torch.save(R, f'{OUT}/refs.pt'); torch.cuda.empty_cache()


def cut(eps):
    """Start orbitals and supports of all stored paths for another threshold; geometries and exact references stay."""
    R = torch.load(f'{OUT}/refs.pt', map_location=dev, weights_only=False); tr, ho, big = split(); tr.sort(key=lambda m: len(m['z'])); h = len(tr) // 2; n = len(R['train']) // 2; TG.EPS = eps
    for Ps, ms in ((R['train'][:n], tr[:h]), (R['train'][n:], tr[h:]), (R['small'], ho), (R['big'], big)):
        p = pool(ms); print(f'  eps {eps:.0e}: atoms in a support {float(p.mask[:, ::4].sum() / p.occ.sum()):.0f} of {np.mean([len(m["z"]) for m in ms]):.0f}')
        for P in Ps: assert torch.equal(p.z[P['i']], P['z']) and (p.x[P['i']] - P['X'][0]).abs().max() < 1e-4, 'pool and stored paths differ'; P.update(C0=p.C[P['i']][..., :P['no']], mask=p.mask[P['i']][..., :P['no']])
    torch.save(R, f'{OUT}/refs_{eps:.0e}.pt')


def rough(eps, P=4, G=24):
    """More paths with rough steps (0.03-0.12 Å): test part 'rough' (large crystals) in refs_<eps>.pt, and the same plus training paths in refs_<eps>_r.pt."""
    fn = f'{OUT}/refs_{eps:.0e}'; R = torch.load(fn + '.pt', map_location=dev, weights_only=False); tr, _, big = split(); tr.sort(key=lambda m: len(m['z'])); h = len(tr) // 2; TG.EPS = eps
    R['rough'] = TP.Paths(pool(big), 6, G, 1, 178, True).L; torch.save(R, fn + '.pt')
    for ms, B, seed in ((tr[:h], 6, 11), (tr[h:], 3, 12)): R['train'] += TP.Paths(pool(ms), P, G, B, seed, True).L
    torch.save(R, fn + '_r.pt')


def network(name=None, W=32):
    q = torch.load(f'{OUT}/{name}.pt', map_location=dev, weights_only=False) if name else None; W = q['net']['emb'].shape[1] if q else W; torch.manual_seed(0); b = L.Fitted14(S.TH, dev, f4); b.t = b.t.clone(); b.t[1:] = torch.tensor([[0.12, 0.04]] * 4, device=dev); net = S.Stencil(b, RNET, W, 0, H=1, P=1, B=1, O=W // 4).to(dev).float()       # start of Si: about the numbers of C
    if name: b.t = q['t']; net.load_state_dict(q['net'])
    return net


def force_error(sk, P, k, C):
    """Squared force error per atom of orbitals C at geometry k, differentiable in C."""
    x = P['X'][k].detach().requires_grad_(True); F = -torch.autograd.grad(L.energy_at(sk, P['z'], x, C, P['occ']).sum(), x, create_graph=True)[0]; return (F - P['F'][k]).pow(2).sum((1, 2)) / P['nat']


def targets(Ps, sk, rest, steps=15):
    """Exact forces for the loss; rest: density and charges are compared with the resting state INSIDE the supports instead of the exact one (E53)."""
    s8 = D.SKTables(dev, f8); six = network('six').base; t0 = time.time()
    for P in Ps:
        o = P['occ'].double(); P['F'] = [L.forces(s8, P['z'], P['X'][k].double(), P['ref'][k][0].double(), o).float() for k in range(len(P['X']))]; new = []
        for k in range(len(P['X']) if rest else 0): C = floors(P, k, s8, sk, six, steps)[1]; b = D.Batch(s8, P['z'], P['X'][k].double()); C = L.masked_lowdin(C, b.S, o); new.append((C.float(), (b.atoms(2 * (C * (b.S @ C)).sum(-1)) - b.q0).float()))
        if rest: P['ref'] = new
    print(f'  targets: {time.time() - t0:.0f} s', flush=True)


def train(name, minutes, c):
    R = torch.load(f'{OUT}/{REFS}', map_location=dev, weights_only=False); sk = D.SKTables(dev, f4); net = network(c.get('from'), int(c.get('NW', 32))); NI = int(c.get('it', 0)); wF = float(c.get('F', 0)); rest = int(c.get('rest', 0)); only = int(c.get('base', 0)); W = int(c.get('W', 4)); lr = float(c.get('a', 2e-3)); net.base.t.requires_grad_(True); model = net.base if only else net
    if wF or rest: targets(R['train'], sk, rest)
    opt = torch.optim.Adam([dict(params=[net.base.t], s=1.0)] + ([] if only else [dict(params=net.parameters(), s=1.0)]), lr=lr); gen = torch.Generator(dev).manual_seed(5); torch.manual_seed(int(c.get('seed', 0))); ws = [TP.Walker(p, sk, 0.05, gen) for p in R['train']]; show = lambda: ' | '.join(f'{k}: ' + (TP.measure(net, type('V', (), dict(L=R[k])), sk) if not only else density(model, R[k], sk)) for k in ('small', 'big')); print(f'  before: {show()}', flush=True); t0 = time.time(); it = skipped = broken = 0; hist = []
    while (f := it / NI if NI else (time.time() - t0) / (60 * minutes)) < 1:
        for g in opt.param_groups: g['lr'] = lr * min(1, (it + 1) / 30) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * f)))
        w = ws[int(torch.randint(len(ws), (1,)))]; it += 1
        if w.k + W >= len(w.P['X']): w.reset()
        w.s.detach(); good = w.P['good'].clone(); loss = 0
        for _ in range(W):
            (e, q), r, bad = w.advance(model); good = good & ~bad; lF = wF * torch.log(force_error(sk, w.P, w.k, w.s.C[0]) + 1e-7) if wF and not bool(bad.any()) else 0.0; loss = loss + torch.where(good, lF + torch.log(e + 1e-8) + 0.3 * torch.log(q + 1e-8) + 5 * (r > 0.1) * e.clamp(max=1).sqrt(), 0.0).sum() / good.sum().clamp(min=1) / W; broken += int((bad & w.P['good']).sum())
            if bool(bad.any()): break
        if not only and not bool(bad.any()): g = w.probe(net, 3); loss = loss + 10 * (torch.where(torch.isfinite(g), g, 0.0) - 1.5).clamp(min=0).pow(2).sum(-1).mean()
        opt.zero_grad(); loss.backward(); gn = torch.nn.utils.clip_grad_norm_([net.base.t] + ([] if only else list(net.parameters())), 1.0)
        if torch.isfinite(gn): opt.step()
        else: skipped += 1
        w.s.detach(); w.repair(bad | (r > 0.3)); hist.append(float(loss.detach()))
        if it % (500 if NI else 100) == 0: print(f'  {it} {time.time() - t0:.0f} s, loss {np.nanmean(hist[-100:]):.3f}, skipped {skipped}, broken {broken}, {torch.cuda.max_memory_allocated() / 2**20:.0f} MB', flush=True)
    torch.save(dict(t=net.base.t.detach(), net=net.state_dict()), f'{OUT}/{name}.pt'); print(f'  {it} iterations; numbers of H s, Si s, Si p: {np.round(net.base.t.detach().cpu().numpy()[[0, 1, 1], [0, 0, 1]], 3).tolist()}\n  after:  {show()}', flush=True)


def density(model, V, sk):
    """As TP.measure without the overshoot, for the 6 numbers."""
    o = []
    with torch.no_grad():
        for P in V:
            w = TP.Walker(P, sk)
            while w.k < len(P['X']) - 1: (e, q), r, bad = w.advance(model); w.repair(bad | (r > 0.3)); o += [torch.stack([e, q]).sqrt()[:, P['good'] & ~bad]] if w.k > 5 else []
    return 'density %.5f, charges %.5f' % tuple(torch.exp(torch.log(torch.cat(o, 1) + 1e-7).mean(1)).tolist())


def floors(P, k, s8, sk, model, steps=40):
    """Limits at geometry k: exact localized orbitals cut to the support, and the same after many steps at rest without pull (what one step per geometry could reach at best)."""
    X, o = P['X'][k], P['occ'].double(); b8 = D.Batch(s8, P['z'], X.double()); Rot = L.local_rotation_fast(P['X'][0], X, P['z'] >= 0, P['r0']); C = L.localize(b8, P['ref'][k][0].double(), L.rotate(P['C0'], Rot).double(), o) * P['mask']; s = TP.State(X, C.float(), P['ref'][k][1]); b = D.Batch(sk, P['z'], X)
    with torch.no_grad():
        for _ in range(steps): TP.step(s, b, P['r0'], P['mask'], P['occ'], model, False)
    return C, s.C[0].double()


def test(names, at=(6, 12, 18, 23)):
    """Electronic force error [eV/Å, rms per atom] along the test paths, one step per geometry; 'none': extrapolation and push only."""
    R = torch.load(f'{OUT}/{REFS}', map_location=dev, weights_only=False); sk, s8 = D.SKTables(dev, f4), D.SKTables(dev, f8); zero = lambda b, C, st, mask: 0 * C; ms = dict(small=split()[1], big=split()[2]); eps = float(os.environ.get('EPS', 0))
    for part in ms if eps else ():                                     # same paths, start orbitals cut at another threshold
        TG.EPS = eps; p = pool(ms[part]); print(f'  {part}: eps {eps:.0e}, atoms in a support {float(p.mask[:, ::4].sum() / p.occ.sum()):.0f} of {np.mean([len(m["z"]) for m in ms[part]]):.0f}')
        for P in R[part]: P.update(C0=p.C[P['i']][..., :P['no']], mask=p.mask[P['i']][..., :P['no']])
    models = dict(none=zero, **{n: (network(n).base if n.startswith('six') else network(n)) for n in names})
    tot = {}
    for part in os.environ.get('PARTS', 'small big').split():
        for P in R[part]:
            row = {}; Fx = {}; o = P['occ'].double(); fl = []
            for k in at: X = P['X'][k].double(); F0 = L.forces(s8, P['z'], X, P['ref'][k][0].double(), o); fl.append([((L.forces(s8, P['z'], X, C, o) - F0).pow(2).sum((1, 2)) / P['nat']).sqrt()[P['good']].cpu().numpy() for C in floors(P, k, s8, sk, models[names[0]])])
            for j, nm in enumerate(('cut', 'rest')): row[nm] = (np.array([q[j] for q in fl]).mean(1), 0)
            for nm, mod in models.items():
                w = TP.Walker(P, sk); v = []; lost = 0
                while w.k < max(at):
                    with torch.no_grad(): _, r, bad = w.advance(mod); lost += int((bad | (r > 0.3)).sum()); w.repair(bad | (r > 0.3))
                    if w.k in at:
                        o = P['occ'].double(); X = P['X'][w.k].double()
                        if w.k not in Fx: Fx[w.k] = L.forces(s8, P['z'], X, P['ref'][w.k][0].double(), o)
                        v.append(((L.forces(s8, P['z'], X, w.s.C[0].double(), o) - Fx[w.k]).pow(2).sum((1, 2)) / P['nat']).sqrt()[P['good']].cpu().numpy())
                row[nm] = (np.array(v).mean(1), lost)
            for n, (v, l) in row.items(): tot.setdefault((part, 'rough' if P['rough'] else 'smooth'), {}).setdefault(n, []).append(v)
            print(f'  {part}, {"/".join(str(int(n)) for n in P["nat"])} atoms, {"rough" if P["rough"] else "smooth"} steps of {"/".join(f"{float(d):.3f}" for d in P["d"])} Å: ' + ' | '.join(f'{n} ' + ' '.join(f'{q:.4f}' for q in v) + (f' ({l} restarts)' if l else '') for n, (v, l) in row.items()), flush=True)

    for k, q in tot.items(): print(f'  MEAN {k[0]} {k[1]} ({len(q["cut"])} batches), geometric mean / worst: ' + ' | '.join(f'{n} {np.exp(np.log(np.array(v)).mean()):.4f} / {np.max(v):.4f}' for n, v in q.items()))


if __name__ == '__main__':
    a = sys.argv; kv = lambda l: dict(q.split('=') for q in l)
    if a[1] == 'crystals': crystals()
    elif a[1] == 'refs': refs(**{k: int(v) for k, v in kv(a[2:]).items()})
    elif a[1] == 'cut': cut(float(a[2]))
    elif a[1] == 'rough': rough(float(a[2]))
    elif a[1] == 'train': train(a[3], float(a[2]), kv(a[4:]))
    else: test(a[2:])
