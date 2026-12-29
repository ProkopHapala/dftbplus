#!/usr/bin/env python3
"""One sphere per group of 4 orbitals against one sphere per orbital inside the group (IDEAS.md 8d). Static, no network; harness, exact orbitals and optimum inside a support (row b) from slaved_tail_test.py.
Groups are the same for all rules: `near` = group_near() of the engine with 8 Å (default), `centres` = near_groups(), `old` = group() without a distance limit; made from the numeric lists of eps 1e-3.
Cost: m1 = entries orbital x atom / orbitals, m2 = blocks group x atom (union of the 4 orbitals) / orbitals * 4, i.e. both in atoms per orbital (m2 of full groups = atoms per group).
Rules (home atoms always belong to the support):
  N  numeric list at eps            G  group sphere of the engine: centre = mean of the home atoms, radius = farthest atom of the united numeric list
  C  as G, centre = mean of the four weight centroids          B  smallest sphere around the united numeric list (lower bound for any single sphere set by the farthest atom)
  L  as G, centre = mean position of the atoms of the united numeric list
  O  own sphere per orbital: own weight centroid, radius = its own farthest atom          P  own smallest sphere around the numeric list of the orbital
  suffix q<t>  radius holds all but the part 10^-t of the weight c² (of the orbital, or summed over the group); x<f>  radius times f; q=<c>, x=<c>: t or f such that m2 (with suffix 1: m1) is c times that of N at eps; write c as 1.0, a final 1 is the suffix
  suffix e=<c>  (as Ge=1.0) the rule as it is, with its own eps such that the cost is c times that of N at eps: the fair comparison at equal cost. q and x cut off near atoms that matter
  suffix M  only atoms of the molecules of the home atoms (stack), F  of the molecules joined by hydrogen bonds (the planar pair)      suffix 1  coefficients free only in the own support of each orbital (cost m1); without: in the united one (cost m2, what the engine does)
Run:  python3 orbital_spheres_test.py geo <system,...> <eps,...> [group=near]
      python3 orbital_spheres_test.py acc <system> <eps> <rule,...> [group=near] [its=60]      force error of the optimum in the support
Log and results: debug/omm_local/spheres_py/."""
import sys, time, json, resource
import slaved_tail_test as Q
from slaved_tail_test import np, torch, T, f8, at4, ao4
OUT = f'{Q.D.ROOT}/../spheres_py'; Q.os.makedirs(OUT, exist_ok=True); LOG = open(f'{OUT}/orbital_spheres.log', 'a')
def say(s): print(s, flush=True); LOG.write(s + '\n'); LOG.flush()
qs = lambda v, f='.1f': ' / '.join(format(float(np.quantile(v, x)), f) for x in (.5, .9, 1))


def group_near(k, c, d=8.0):
    """group_near() of lmo_topology.rs: longest lists first; joins the orbital with the smallest symmetric difference to the union that shares an atom and has its centre within d of the first one."""
    K = k.T.astype(np.float32); size = K.sum(1); free = np.ones(len(K), bool); out = []
    for i in np.argsort(-size, kind='stable'):
        if not free[i]: continue
        g = [i]; free[i] = False; u = K[i].copy(); near = np.linalg.norm(c - c[i], axis=1) <= d
        while len(g) < 4:
            s = K @ u; w = np.where(free & near & (s > 0), u.sum() + size - 2 * s, 1e9); j = w.argmin()
            if w[j] >= 1e9: break
            g.append(j); free[j] = False; u = np.maximum(u, K[j])
        out.append(np.array(g))
    return out


def small_ball(y, n=500):
    """Centre of the smallest sphere around the points y (Badoiu and Clarkson)."""
    c = y.mean(0)
    for i in range(1, n): c = c + (y[np.linalg.norm(y - c, axis=1).argmax()] - c) / (i + 1)
    return c


class Rules:
    """All supports of one system as boolean arrays [N, m]."""
    def __init__(s, p, how):
        s.p = p; b = p['b']; assert b.B == 1 and bool(b.real.all()) and bool((p['occ'] > 0).all()); s.x = p['x'][0].numpy(); c, w = Q.centres(p); s.c, s.w = c[0].numpy(), w[0].numpy(); s.N, s.m = s.w.shape; s.main = w[0].topk(2, dim=0).indices; s.mol = Q.bonded(p, s.main[None], 99)[0].numpy()
        z = p['z'][0].numpy(); H, X_ = z == Q.D.ELEMS.index('H'), np.isin(z, [Q.D.ELEMS.index(e) for e in 'NO' if e in Q.D.ELEMS]); r_ = b.r[0].numpy(); link = (s.mol.astype(np.float32) @ s.mol.T.astype(np.float32) > 0) | ((r_ < 2.3) & ((H[:, None] & X_) | (X_[:, None] & H))) | np.eye(s.N, dtype=bool)
        for _ in range(12): link = (link.astype(np.float32) @ link) > 0
        s.pair = link[:, s.main[0].numpy()]                                   # molecules joined by hydrogen bonds H...N, H...O < 2.3 Å: the planar base pair of the stack
        k = s.numeric(1e-3); s.gr = group_near(k, s.c) if how == 'near' else [np.array(g) for g in Q.group(k)] if how == 'old' else [q[q < s.m].numpy() for q in Q.near_groups(c, p['occ'])[0] if bool((q < s.m).any())]; assert sorted(np.concatenate(s.gr)) == list(range(s.m))
        s.dist = lambda c: np.linalg.norm(s.x[:, None] - c[None], axis=2); s.home = np.zeros((s.N, s.m), bool); s.home[s.main.numpy(), np.arange(s.m)] = True; s.homes = [np.unique(s.main.numpy()[:, g]) for g in s.gr]; s.cg = np.array([s.x[h].mean(0) for h in s.homes])
    def numeric(s, eps): return at4(s.p['core'](eps))[0].numpy() > 0
    def join(s, k): return np.array([k[:, g].any(1) for g in s.gr]).T                        # [N, G]
    def spread(s, u): o = np.zeros((s.N, s.m), bool); [o.__setitem__((slice(None), g), u[:, [i]]) for i, g in enumerate(s.gr)]; return o
    def cost(s, k): return k.sum() / s.m, s.join(k).sum() * 4 / s.m
    def make(s, rule, eps):
        """Own supports of the orbitals [N, m] (before the union), and the parameter found for q=, x=."""
        if 'e=' in rule:                                                      # own eps of this rule, so that its cost equals c times that of N at eps
            kd, c = rule.split('e='); one = c.endswith('1'); mol = 'F' * c.rstrip('1').endswith('F'); j = 0 if one else 1; aim = float(c.rstrip('1').rstrip('F')) * s.cost(s.numeric(eps))[j]; lo, hi = -5.0, 0.0
            for _ in range(14): t = 0.5 * (lo + hi); k = s.make(kd + mol, 10**t)[0]; lo, hi = (lo, t) if s.cost(k)[j] < aim else (t, hi)
            assert abs(s.cost(k)[j] / aim - 1) < 0.03, f'{rule}: cost {s.cost(k)[j]:.1f} instead of {aim:.1f}'; return k, 10**t
        r = rule.rstrip('1'); mol = r[-1] in 'MF'; frag = s.pair if r[-1] == 'F' else s.mol; r = r.rstrip('MF'); kd, r = r[0], r[1:]; k = s.numeric(eps); u = s.join(k)
        if kd == 'N': assert not r and not mol, rule; return k, None
        if kd in 'OP': c, on, w, up = s.c if kd == 'O' else np.array([small_ball(s.x[a]) for a in k.T]), k, s.w, lambda q: q
        else: c = {'G': lambda: s.cg, 'C': lambda: np.array([s.c[g].mean(0) for g in s.gr]), 'B': lambda: np.array([small_ball(s.x[a]) for a in u.T]), 'L': lambda: np.array([s.x[a].mean(0) for a in u.T])}[kd](); on, w, up = u, np.array([s.w[:, g].mean(1) for g in s.gr]).T, s.spread
        d = s.dist(c); far = np.where(on, d, 0).max(0); o = d.argsort(0); do = np.take_along_axis(d, o, 0); cw = np.take_along_axis(w, o, 0)[::-1].cumsum(0)[::-1]; cw = np.vstack([cw[1:], 0 * cw[:1]])      # weight outside the sphere through atom i
        def f(a, t): R = far * t if a == 'x' else do[(cw > 10.0**-t).sum(0), np.arange(len(far))]; q = up(d <= R + 1e-6); return (q & (frag if kd in 'OP' else s.spread(s.join(frag))) if mol else q) | s.home
        if not r: return f('x', 1.0), None
        if r[1] != '=': return f(r[0], float(r[1:])), float(r[1:])
        j = 0 if rule.endswith('1') else 1; aim = float(r[2:]) * s.cost(k)[j]; lo, hi = (0.05, 3.0) if r[0] == 'x' else (0.0, 12.0); assert s.cost(f(r[0], lo))[j] < aim < s.cost(f(r[0], hi))[j], f'{rule}: cost {aim:.1f} outside the range'
        for _ in range(30): t = 0.5 * (lo + hi); lo, hi = (t, hi) if s.cost(f(r[0], t))[j] < aim else (lo, t)
        return f(r[0], hi), hi


def geo(systems, epss, how):
    sk = T.tables('mio', f8)
    for name in systems:
        t0 = time.time(); s = Rules(Q.problem(name, sk), how); off = np.concatenate([np.linalg.norm(s.c[g] - s.cg[i], axis=1) for i, g in enumerate(s.gr)]); n4 = np.bincount([len(g) for g in s.gr], minlength=5)[1:]; d = s.dist(s.c); o = d.argsort(0); do = np.take_along_axis(d, o, 0); cw = np.take_along_axis(s.w, o, 0).cumsum(0); qr = lambda f: do[(cw < f).sum(0), np.arange(s.m)]
        say(f'=== {name}, groups {how}: {s.m} orbitals in {len(s.gr)} groups (with 1, 2, 3, 4 orbitals: {n4}). Median / 90 % / max: centre of an orbital from the centre of its group {qs(off, ".2f")} Å; radius holding 90 % of c² {qs(qr(.9))}, 95 % {qs(qr(.95))}, 99.9 % {qs(qr(.999))} Å')
        for eps in epss:
            k = s.numeric(eps); u = s.join(k); own = np.where(k, d, 0).max(0); dg = s.dist(s.cg); Rg = np.where(u, dg, 0).max(0); mx = np.array([own[g].max() for g in s.gr]); say(f'  eps {eps:.0e}: own radius (farthest atom of the list) {qs(own)} Å, group radius (engine) {qs(Rg)} Å, group radius minus largest own radius in the group {qs(Rg - mx, ".2f")} Å, largest / smallest own radius in a group {qs([own[g].max() / max(own[g].min(), .5) for g in s.gr], ".2f")}')
            n1, n2 = s.cost(k); stack = not s.mol.all()
            for r in ['N', 'G', 'C', 'L', 'B', 'O', 'P'] + (['GM', 'BM', 'OM', 'PM', 'GF', 'BF', 'OF', 'PF'] if stack else []): q = s.make(r, eps)[0]; a, c = s.cost(q); say(f'    {r:3s} m1 {a:6.1f} ({a / n1:.2f}), m2 {c:6.1f} ({c / n2:.2f}); holes (in the support, not in the united numeric list) {((s.join(q) & ~u).sum() * 4 / s.m):.1f}')
            def drop(d, on, f): return np.array([np.quantile(d[on[:, j], j], f, method='lower') for j in range(on.shape[1])])   # radius that keeps the part f of the LISTED atoms
            for f in (.95, .9, .8):
                g = dg <= drop(dg, u, f) + 1e-6; o1 = d <= drop(d, k, f) + 1e-6; oo = s.join(o1); say(f'    without the farthest {(1 - f) * 100:.0f} % of the listed atoms: atoms in the sphere / listed atoms in it: group {g.sum() / (g & u).sum():.2f}, own spheres {o1.sum() / (o1 & k).sum():.2f}, own united {oo.sum() / (oo & u).sum():.2f}; blocks against N: group {g.sum() / u.sum():.2f}, own united {oo.sum() / u.sum():.2f}')
            obb = 0
            for j in range(u.shape[1]): y = s.x[u[:, j]]; o0 = y.mean(0); V = np.linalg.svd(y - o0)[2]; z = (y - o0) @ V.T; za = (s.x - o0) @ V.T; obb += ((za >= z.min(0) - 1e-6) & (za <= z.max(0) + 1e-6)).all(1).sum()
            aab = sum(((s.x >= s.x[a].min(0) - 1e-6) & (s.x <= s.x[a].max(0) + 1e-6)).all(1).sum() for a in u.T); say(f'    box around the united numeric list: turned to its axes {obb * 4 / s.m / n2:.2f}, along x, y, z {aab * 4 / s.m / n2:.2f} of the blocks of N')
        say(f'  {time.time() - t0:.0f} s')


def acc(name, eps, rules, how, its):
    sk = T.tables('mio', f8); p = Q.problem(name, sk); s = Rules(p, how); b, occ, C0 = p['b'], p['occ'], p['C0']; Ex, _, Fx = Q.force(sk, p['z'], p['x'], p['C'], 0 * p['C'], occ, 'ex', None); n1, n2 = s.cost(s.numeric(eps)); gr = torch.full((1, len(s.gr), 4), s.m); [gr[0, i].__setitem__(slice(len(g)), torch.tensor(g)) for i, g in enumerate(s.gr)]
    for r in rules:
        t0 = time.time(); k, t = s.make(r, eps); a, c = s.cost(k); one = r.endswith('1'); K = ao4(torch.tensor(k if one else s.spread(s.join(k)))[None].double(), b, occ); X_, _, _, e, n = Q.relax(b, Q.L_push(b, C0, K, occ), K, occ, gr, its=its); o = []
        for how_ in ('ex', 'eng'): E, _, F = Q.force(sk, p['z'], p['x'], X_, 0 * X_, occ, how_, K); o += [float((E - Ex)[0]) / b.N * 1e3, float(((F - Fx).pow(2).sum() / b.N).sqrt()), float((F - Fx).norm(dim=-1).max())]
        say(f'{name} {how} eps {eps:.0e} {r:8s}' + (f' (parameter {t:.3f})' if t else '') + f' coefficients in the {"own" if one else "united"} supports | m1 {a:6.1f} ({a / n1:.2f}) m2 {c:6.1f} ({c / n2:.2f}) | force {o[1]:.4f} (max {o[2]:.4f}) eV/Å, energy {o[0]:.3f} meV/atom | first-order inverse: force {o[4]:.4f} | gradient {e:.0e} after {n}, {time.time() - t0:.0f} s, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GB')
        with open(f'{OUT}/acc.jsonl', 'a') as f: f.write(json.dumps(dict(system=name, group=how, eps=eps, rule=r, par=t, m1=a, m2=c, r1=a / n1, r2=c / n2, its=its, dE=o[0], F=o[1], Fmax=o[2], Feng=o[4], grad=e)) + '\n')


if __name__ == '__main__':
    a = [q for q in sys.argv[1:] if '=' not in q or ',' in q or q[0] in 'NGCLBOP']; kw = dict(q.split('=') for q in sys.argv[1:] if q not in a); assert set(kw) <= {'group', 'its'}, kw
    if len(a) < 3 or kw.get('group', 'near') not in ('near', 'centres', 'old'): raise SystemExit(__doc__)
    with torch.no_grad():
        if a[0] == 'geo': geo(a[1].split(','), [float(e) for e in a[2].split(',')], kw.get('group', 'near'))
        elif a[0] == 'acc': acc(a[1], float(a[2]), a[3].split(','), kw.get('group', 'near'), int(kw.get('its', 60)))
        else: raise SystemExit(__doc__)
