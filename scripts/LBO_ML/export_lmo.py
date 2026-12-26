#!/usr/bin/env python3
"""Files for the Rust engine (rust_dftb/src/methods/sparse/lmo_topology.rs, lmo_engine.rs), raw little-endian, in debug/omm_local/export/.
Run: python3 export_lmo.py params                 lmo_params.bin: the 14 numbers, network near the solution (LMO_NET), network for cold starts (LMO_COLD, default cold_only.pt)
     python3 export_lmo.py arrays <molecule> ...  <molecule>/<array>.bin: index arrays of LMO2 after a cold start (test same_as_numpy)
     python3 export_lmo.py path <molecule> ...    <molecule>/path_*.bin: a smooth path with one jump, exact forces and those of LMO2 (test follows_a_path)"""
import sys
from lmo_cl import *
from relax_cl import start

OUT = f'{ROOT}/../export'; ORDER = ['emb'] + [f'{n}.{k}.{w}' for n in ('inp',) for k in (0, 2) for w in ('weight', 'bias')] + [f'{n}.{k}.{w}' for n in ('pair', 'orb', 'bnet') for k in (0, 2, 4) for w in ('weight', 'bias')]


def params():
    th = np.load(f'{ROOT}/theta_1e-04.npy', allow_pickle=True).item(); v = [np.array([[th.get((k, e, l), 0.0) for l in 'sp' for k in (0, 1)] for e in ELEMS])]
    for fn in (None, os.environ.get('LMO_COLD', 'cold_only.pt')): w = weights(fn); assert set(w) == set(ORDER), set(w) ^ set(ORDER); v += [w[k] for k in ORDER]
    os.makedirs(OUT, exist_ok=True); np.concatenate([a.ravel() for a in v]).astype('<f4').tofile(f'{OUT}/lmo_params.bin'); print(f'{OUT}/lmo_params.bin: {sum(a.size for a in v)} numbers')


def path(name, n=24, step=0.05, jump=12, exact=True):
    """Straight smooth path, `step` Å per geometry for the atom that moves most, with a sudden random change of 0.05 Å at geometry `jump`. exact = False: only the start is diagonalized, the test then compares the rest with LMO2 only."""
    ctx, q = context(); m = molecule(name); x0 = start(m['x'], 1, 0.3); D = start(m['x'], 2, 1.0) - m['x']; D /= np.linalg.norm(D, axis=1).max(); r = np.random.default_rng(3).normal(size=x0.shape); r *= 0.05 / np.linalg.norm(r, axis=1).max(); X = [x0 + step * k * D + (k >= jump) * r for k in range(n)]; kw = dict(eps=1e-5, push=(1.0, 0.0), skin=0.4, start='lewis'); LMO2.cold_net = 'cold_only.pt'; LMO2.adapt = 0.1
    s = LMO2(ctx, q, m, [x0], **kw); s.estep(); P = [s.eval_forces().F()]; [(s.move(x), s.estep(), P.append(s.eval_forces().F())) for x in X[1:]]; nre = s.nre; ref = []
    for k, x in enumerate(X): ref.append((s.restart(x), s.exact())[1] if exact or k == 0 else (np.full_like(x, np.nan), np.nan))
    d = f'{OUT}/{name}'; os.makedirs(d, exist_ok=True); open(f'{d}/path_species.txt', 'w').write(' '.join(ELEMS[k] for k in m['z'])); [np.array(v, '<f8').tofile(f'{d}/path_{k}.bin') for k, v in dict(x=X, python=P, exact=[f for f, _ in ref], energy=[e for _, e in ref]).items()]; print(f'{name}: {n} geometries, {nre} rebuilds, mean force error {np.mean([rms(a - f) for a, (f, _) in zip(P, ref)]):.4f}, {d}', flush=True)


def arrays(names):
    ctx, q = context()
    for name in names:
        m = molecule(name); x = start(m['x'], 1, 0.3); s = LMO2(ctx, q, m, [x], eps=1e-5, push=(1.0, 0.0), skin=0.4, start='lewis'); out = {}; put, new = s.put, {}
        nrm = lambda k: np.sqrt((s.get(k, (s.nb, 4, 4))**2).sum((1, 2))); sn, hn = nrm('S'), nrm('H0'); br, cb = s.brow_h, s.b_col; t0 = s.tre; s.put = lambda k, v: (out.__setitem__(k, np.ascontiguousarray(v)), put(k, v)); s.rebuild(x, first=True); dt = s.tre - t0      # the norms of the start are used, as in rebuild(first)
        rc = np.array([[s.T['rec'][4 * a + b][1] for b in range(4)] for a in range(4)]) * BOHR; assert (s.brow_h == br).all() and (s.b_col == cb).all(); d = f'{ROOT}/../export/{name}'; os.makedirs(d, exist_ok=True)
        out.update(species=np.asarray(s.z).astype(u4), x=np.asarray(x, float), param=np.concatenate([[s.rcut, s.skin, s.tol], rc.ravel(), [1e3 * dt]]), xcol=out['xblk'][:, 1].copy(), cnorm=s.cn0.astype(f4), snorm=s.bn0[0][br, cb].astype(f4), hnorm=s.bn0[1][br, cb].astype(f4))
        for k, v in out.items():
            if k not in ('Cref',): v.astype(v.dtype.newbyteorder('<')).tofile(f'{d}/{k}.bin')
        print(f'{name}: {s.N} atoms, {s.G} groups, {len(out)} arrays, rebuild in numpy {1e3 * dt:.0f} ms, {os.path.abspath(d)}', flush=True)


if __name__ == '__main__': k = sys.argv[1]; params() if k == 'params' else arrays(sys.argv[2:]) if k == 'arrays' else [path(n) for n in sys.argv[2:]]
