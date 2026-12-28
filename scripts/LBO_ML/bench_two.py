#!/usr/bin/env python3
"""Accuracy and time of whole geometries (H, S, gamma, electrons, forces read back) for the single step, two full steps and the two-level step, in OpenCL f32 on the SAME paths. Reference: diagonalization in f64 of the same H0, S through the same force kernels.
  python3 bench_two.py acc  <system,...> <small|large> <method,...>  [geometries=40] [checks=6] [seed=3]
  python3 bench_two.py time <system,...> <small|large> <method,...> [rounds=5]
  python3 bench_two.py shadow <system,...> <cfg;cfg;...>  [measured=12]       real shadow code (Rust test shadow_on_path, program in SHADOW_EXE, tables in RUST_DFTB_SLAKOS_ROOT/mio/mio-1-1) on small steps; cfg: '2 4 0' crystal code, 'mol' molecule code
system: name of a test molecule, stack<k>, ribbon<w>x<L>.   method: std:<net>[:eps] engine standard (charge prediction after jumps, mixing)  one:<net>[:eps]  full2:<net>  two:<net>[:lean[:tolerance of the pairs of Q, default 3e-4[:eps of C]]]     net: name of two_<net>.pt
time: methods take turns within every round, so that drifts of the clock hit all of them; medians over rounds, spread = quartiles of the rounds."""
import os, sys, time
os.environ.setdefault('SK_DIR', os.path.expanduser('~/SIMULATIONS/dftbplus/slakos/mio-1-1')); os.environ.setdefault('OPENBLAS_NUM_THREADS', '3')
import numpy as np, pyopencl as cl
from lmo_two import One, LMOTwo, export, ROOT
import lmo_cl
from lmo_cl import context, rms
from molecules import record
from molecules_rich import ribbon
from make_big import stack
WARM = 8


def path(x0, kind, n, seed=3):
    """small: smooth modes, 0.02 Å per geometry (largest atomic step, path of step_size.py); large: independent jumps, 0.1 Å."""
    from step_size import path as p; return p(x0, 'smooth', .02, n, seed) if kind == 'small' else p(x0, 'rough', .1, n, seed)


def system(n):
    if n[:5] == 'stack': sym, x = stack('../../data/xyz/guanine-cytosine.xyz', int(n[5:]))
    elif n[:6] == 'ribbon' and 'x' in n: sym, x = ribbon(*map(int, n[6:].split('x')))
    else: return {m['name']: m for m in np.load(f'{ROOT}/molecules_rich.npz', allow_pickle=True)['data']}[n]
    _, m, why = record(n, 'big', n, list(sym), np.asarray(x, float)); assert m, why; return m


_exact, _seen = lmo_cl.System.exact, {}
def exact(self, *a, **k):
    """The start orbitals of a system are the same for all methods: diagonalized once per process."""
    import hashlib; key = hashlib.sha1(self.H0.tobytes() + self.S.tobytes()).hexdigest()
    if key not in _seen: _seen[key] = (_exact(self, *a, **k), self.q, self.gap, self.e)
    C, self.q, self.gap, self.e = _seen[key]; return C
lmo_cl.System.exact = exact


def build(ctx, q, m, xs, meth):
    k, net, *o = meth.split(':'); os.path.exists(f'{ROOT}/two_{net}_info.npy') or export(net)
    return LMOTwo(ctx, q, m, xs, net, lean=int(o[0]) if o and o[0] else None, qtol=float(o[1]) if len(o) > 1 and o[1] else 3e-4, eps=float(o[2]) if len(o) > 2 else 1e-5) if k == 'two' else standard(One(ctx, q, m, xs, net, eps=float(o[0]) if o else 1e-5)) if k == 'std' else One(ctx, q, m, xs, net, n=2 if k == 'full2' else 1, eps=float(o[0]) if o else 1e-5)


def standard(s): s.tail, s.adapt, s.jump, s.depth, s.cf = 0.35, 0.1, True, 2, 0.6; return s


def acc(systems, kind, meths, n=40, checks=6, seed=3):
    ctx, q = context()
    for name in systems:
        t0 = time.time(); m = system(name); xs = path(m['x'], kind, WARM + n, seed); at = np.unique(np.linspace(WARM, len(xs) - 1, checks).astype(int)); ref = None
        for meth in meths:
            s = build(ctx, q, m, xs, meth); c = s.C if isinstance(s, LMOTwo) else s
            if ref is None:
                ref = {}; fn = f'{ROOT}/../bench_ref_{name}_{kind}_{len(xs)}_{checks}{"" if seed == 3 else f"_s{seed}"}.npz'; X = np.array(xs)      # exact forces are kept on disk, valid only for the same path
                old = np.load(fn) if os.path.exists(fn) else None
                if old is not None and np.array_equal(old['X'], X) and np.array_equal(old['at'], at): ref = {k: (f, e) for k, f, e in zip(at, old['F'], old['E'])}
                else:
                    for k in at: c.restart(xs[k]); ref[k] = c.exact()
                    np.savez(fn, X=X, at=at, F=np.array([ref[k][0] for k in at]), E=np.array([ref[k][1] for k in at]))
                print(f'{name}, {c.N} atoms, {kind} steps, {len(xs)} geometries, seed {seed}, gap {c.sn.gap:.2f} eV, rms force {np.mean([rms(f) for f, _ in ref.values()]):.2f} eV/Å', flush=True)
            s.restart(xs[0]); e, u = [], []
            for k, x in enumerate(xs[1:], 1):
                s.geo(x)
                if k in ref: e.append(rms(s.F() - ref[k][0])); u.append((c.total() - ref[k][1]) / c.N * 1e3)
            print(f'   {meth:28s} force error {np.mean(e):.5f} (worst {max(e):.4f}) eV/Å   energy {np.mean(u):8.4f} meV/atom   overlap {abs(c.get("r", (c.no, 16))).max():.4f}' if np.isfinite(e).all() else f'   {meth:28s} FAILED', flush=True); s = c = None
        print(f'   {time.time() - t0:.0f} s', flush=True)


def shadow(systems, cfgs, measured=12, warm=20):
    import subprocess; from dftb_data import HA; from lmo_cl import ELEMS; ctx, q = context(); exe = os.environ['SHADOW_EXE']
    for name in systems:
        m = system(name); xs = path(m['x'], 'small', warm + measured); at = np.unique(np.linspace(warm, len(xs) - 1, min(4, measured)).astype(int)); s = One(ctx, q, m, xs, 'one'); ref = {}
        for k in at: s.restart(xs[k]); ref[k] = s.exact()[0]
        print(f'{name}, {s.N} atoms, small steps, shadow code', flush=True); s = None
        for cfg in cfgs:
            fn = f'{ROOT}/../shadow_two_{name}_{cfg.replace(" ", "_")}.txt'
            with open(fn, 'w') as f: f.write(f"{len(m['z'])} {len(xs)} {warm}\n" + ' '.join(ELEMS[k] for k in m['z']) + '\n'); np.savetxt(f, np.concatenate(xs), fmt='%.10f')
            if os.path.exists(fn + '.f'): os.replace(fn + '.f', fn + '.old')
            r = subprocess.run([exe, 'shadow_on_path', '--ignored', '--nocapture'], capture_output=True, text=True, env=dict(os.environ, SHADOW_PATH=os.path.abspath(fn), SHADOW_CFG=cfg)); l = [v[v.index('SHADOW settled'):] for v in r.stdout.split('\n') if 'SHADOW settled' in v]
            if not l: print(f'   shadow {cfg}: FAILED {(r.stderr.strip().splitlines() or ["?"])[-3:]}'); continue
            F = np.loadtxt(fn + '.f').reshape(len(xs), -1, 3) * HA; e = [rms(F[k] - ref[k]) for k in at]; print(f'   shadow {cfg:8s} force error {np.mean(e):.5f} (worst {max(e):.4f}) eV/Å   | {l[0]}', flush=True)


def timing(systems, kind, meths, rounds=5):
    ctx, q = context(); pq = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE); from scale_profile_groups import purpose
    for name in systems:
        m = system(name); xs = path(m['x'], kind, 40); S = [build(ctx, q, m, xs, a) for a in meths]; W = [[] for _ in meths]; K = [[] for _ in meths]; G = [{} for _ in meths]; nl = [0] * len(meths); t0 = time.time()
        while time.time() - t0 < 1.5: S[0].restart(xs[0]); [S[0].geo(x) for x in xs[1:]]; q.finish()             # GPU clock up
        for r in range(rounds):
            for i in np.roll(np.arange(len(S)), r):
                s = S[i]; s.restart(xs[0]); [s.geo(x) for x in xs[1:WARM]]; w = []
                for x in xs[WARM:]: q.finish(); t = time.perf_counter(); s.geo(x); s.F(); w.append((time.perf_counter() - t) * 1e3)
                W[i].append(np.median(w)); s.q = pq; s.restart(xs[0]); [s.geo(x) for x in xs[1:WARM]]; o = []
                for x in xs[WARM:WARM + 12]:
                    s.prof = []; s.geo(x); pq.finish(); nl[i] = len(s.prof); g = {}
                    for kn, ev in s.prof: d = (ev.profile.end - ev.profile.start) * 1e-6; g[purpose(kn)] = g.get(purpose(kn), 0) + d
                    o.append(g)
                s.prof = None; s.q = q; o = {k: np.median([g.get(k, 0) for g in o]) for k in o[0]}; K[i].append(sum(o.values())); [G[i].setdefault(k, []).append(v) for k, v in o.items()]
        c = getattr(S[0], 'C', S[0]); print(f'\n### {name}, {S[0].N} atoms, {kind} steps, gap {c.sn.gap:.2f} eV, {rounds} rounds: clock per geometry [ms] (quartiles), kernels [ms], launches')
        for i, a in enumerate(meths): p = np.percentile(W[i], [25, 50, 75]); s = S[i]; sz = f'groups pairs C {s.C.no} Q {s.Q.no}, blocks C {s.C.nx} Q {s.Q.nx}' if isinstance(s, LMOTwo) else f'group pairs {s.no}, blocks {s.nx}'; print(f'   {a:28s} {p[1]:7.3f} ({p[0]:.3f}-{p[2]:.3f}) x{p[1] / np.median(W[0]):.2f}   kernels {np.median(K[i]):7.3f}  {nl[i]} launches  {sz}\n      ' + ', '.join(f'{k} {np.median(v):.3f}' for k, v in sorted(G[i].items(), key=lambda z: -np.median(z[1]))), flush=True)
        S = s = None


if __name__ == '__main__':
    a = [v for v in sys.argv[1:] if '=' not in v]; kw = {k: int(v) for k, v in (z.split('=') for z in sys.argv[1:] if '=' in z)}
    if a[0] == 'shadow': shadow(a[1].split(','), a[2].split(';'), kw.get('measured', 12))
    elif a[0] == 'acc': acc(a[1].split(','), a[2], a[3].split(','), kw.get('geometries', 40), kw.get('checks', 6), kw.get('seed', 3))
    else: timing(a[1].split(','), a[2], a[3].split(','), kw.get('rounds', 5))
