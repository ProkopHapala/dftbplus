#!/usr/bin/env python3
"""Index arrays of LMO2 (lmo_cl.py) after a cold start, as raw little-endian files, for the comparison with the Rust port (rust_dftb/src/methods/sparse/lmo_topology.rs, test same_as_numpy).
Run: python3 export_lmo.py <molecule> ...     writes debug/omm_local/export/<molecule>/<array>.bin"""
import sys
from lmo_cl import *
from relax_cl import start

if __name__ == '__main__':
    ctx, q = context()
    for name in sys.argv[1:]:
        m = molecule(name); x = start(m['x'], 1, 0.3); s = LMO2(ctx, q, m, [x], eps=1e-5, push=(1.0, 0.0), skin=0.4, start='lewis'); out = {}; put, new = s.put, {}
        nrm = lambda k: np.sqrt((s.get(k, (s.nb, 4, 4))**2).sum((1, 2))); sn, hn = nrm('S'), nrm('H0'); br, cb = s.brow_h, s.b_col; t0 = s.tre; s.put = lambda k, v: (out.__setitem__(k, np.ascontiguousarray(v)), put(k, v)); s.rebuild(x, first=True); dt = s.tre - t0      # the norms of the start are used, as in rebuild(first)
        rc = np.array([[s.T['rec'][4 * a + b][1] for b in range(4)] for a in range(4)]) * BOHR; assert (s.brow_h == br).all() and (s.b_col == cb).all(); d = f'{ROOT}/../export/{name}'; os.makedirs(d, exist_ok=True)
        out.update(species=np.asarray(s.z).astype(u4), x=np.asarray(x, float), param=np.concatenate([[s.rcut, s.skin, s.tol], rc.ravel(), [1e3 * dt]]), xcol=out['xblk'][:, 1].copy(), cnorm=s.cn0.astype(f4), snorm=s.bn0[0][br, cb].astype(f4), hnorm=s.bn0[1][br, cb].astype(f4))
        for k, v in out.items():
            if k not in ('Cref',): v.astype(v.dtype.newbyteorder('<')).tofile(f'{d}/{k}.bin')
        print(f'{name}: {s.N} atoms, {s.G} groups, {len(out)} arrays, rebuild in numpy {1e3 * dt:.0f} ms, {os.path.abspath(d)}', flush=True)
