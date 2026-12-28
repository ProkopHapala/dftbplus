#!/usr/bin/env python3
"""Single learned step with term lists: the kernels on orbital pairs of LMO2 replaced by those of omm_terms.cl. Same buffers, same equations, same results within f32 rounding.
The lists are built ONCE per set of supports (patterns(), called by the constructor and by rebuild()), never per geometry: the kernels do no table lookups and no branches.
What makes it faster, measured on a RTX 3090: aligned 16-byte loads; about 1000 threads per compute unit instead of 100; charges from the product that the density needs anyway; density and projections once per symmetric pair.
  python3 lmo_terms.py equal <system,...> [geometries=40]     forces of this engine against `One` on the same path
  python3 lmo_terms.py accuracy <system,...> [small|large]    force error of all flows against diagonalization
  python3 lmo_terms.py time <system,...>                      device time per kernel, the flows in turns; rounds with another program on the GPU are dropped"""
import os, sys, time
import numpy as np, pyopencl as cl
from lmo_two import One
from lmo_cl import LMO2, SRC, f4, u4
NONE = 0xFFFFFFFF
# vload4 on a float pointer promises 4-byte alignment only: NVIDIA compiles it to four scalar loads. All our buffers hold whole float4, so the access is made aligned
ALIGNED = '#define vload4(i, p) (((__global const float4*)(p))[i])\n#define vstore4(v, i, p) (((__global float4*)(p))[i] = (v))\n#define vload16(i, p) (((__global const float16*)(p))[i])\n#define vstore16(v, i, p) (((__global float16*)(p))[i] = (v))\n'
FLAT = 'HPFMXUD'                                                         # H rows of H, S times C; P projection, one of (g, h), (h, g); F all pairs; M product of pair matrices; X push and mix; U right product on Y; D density
WF, WR = 32, 256                                                         # work-group of the flat kernels (one warp) and of the residual
STAGE_MAX = 223                                                          # staged blocks of the residual: 2 x 64 B each + 16 kB of partial sums = 45 kB; with the full 48 kB of the card the launch fails (OUT_OF_RESOURCES)
HIT = 0.4                                                                # H C, S C by the list if fewer than this part of the (neighbour, group) pairs exist; else the row of H staged for 32 groups (os_apply) is faster
CHUNKS, KTR = 65536, 32                                                  # terms per chunk = terms / CHUNKS within 4 .. 16; terms per chunk of the residual


def order(x):
    """Recursive bisection along the longest side: neighbours in space become neighbours in the order. Returns the rank of every point."""
    def cut(i):
        if len(i) < 2: return [i]
        y = x[i]; s = i[np.argsort(y[:, np.ptp(y, axis=0).argmax()], kind='stable')]; h = len(s) // 2; return cut(s[:h]) + cut(s[h:])
    r = np.empty(len(x), int); r[np.concatenate(cut(np.arange(len(x))))] = np.arange(len(x)); return r


def clusters(K, x, size, cap, w):
    """Rows of the pattern K (bool) in clusters of up to `size` with similar patterns; the sum of w in a cluster stays below cap. Returns cluster and lane of every row; clusters are numbered along the bisection order of x."""
    K = K.astype(f4); n = K.sum(1); free = np.ones(len(K), bool); C = []
    if w.max() > cap: raise ValueError(f'{w.max()} blocks for one row, room for {cap}')
    for i in np.argsort(-n, kind='stable'):
        if not free[i]: continue
        g = [i]; free[i] = False; u = K[i].copy(); s = w[i]
        while len(g) < size:
            d = np.where(free & (w + s <= cap), u.sum() + n - 2 * (K @ u), np.inf); j = d.argmin()
            if not np.isfinite(d[j]): break
            g.append(j); free[j] = False; u = np.maximum(u, K[j]); s = s + w[j]
        C.append(g)
    r = order(np.array([x[g].mean(0) for g in C])); cl_, lane = np.empty(len(K), int), np.empty(len(K), int)
    for i, g in enumerate(C): cl_[g] = r[i]; lane[g] = np.arange(len(g))
    return cl_, lane


def expand(first, count):
    """All candidates of all outputs: output number and candidate."""
    o = np.repeat(np.arange(len(count)), count); return o, first[o] + np.arange(len(o)) - np.repeat(np.cumsum(count) - count, count)
def batches(count, size):
    """Slices of the outputs with about `size` candidates each: bounds the memory of the list building."""
    c = np.concatenate([[0], np.cumsum(count)]); i = 0
    while i < len(count): j = max(i + 1, int(np.searchsorted(c, c[i] + size, 'right')) - 1); yield i, j; i = j
def fill(n, cap, stop=None):
    """Consecutive outputs with n chunks each -> groups of at most cap chunks. stop: sorted ends that no group may cross. Returns the bounds."""
    c = np.concatenate([[0], np.cumsum(n)]); g = [0]; e = 0; stop = np.array([len(n)]) if stop is None else stop
    while g[-1] < len(n):
        if g[-1] >= stop[e]: e += 1
        g.append(min(int(stop[e]), int(np.searchsorted(c, c[g[-1]] + cap, 'right')) - 1))
    return np.array(g), c


def flat(sort, first, count, terms, out, batch=2000000):
    """List of one flat kernel. Per output: sort = keys of the order (last key first), candidates first .. first + count, out (4 numbers). terms(o, k) -> left block, right block (NONE: no such term) of candidate k of output o."""
    s = np.lexsort(sort); first, count, out = first[s], count[s], out[s]; tm, n = [], np.zeros(len(s), int)
    for a, b in batches(count, batch): o, k = expand(first[a:b], count[a:b]); l, r = terms(s[a:b][o], k); ok = r != NONE; ok &= l != NONE; tm.append(np.array([l[ok], r[ok]], u4).T); n[a:b] = np.bincount(o[ok], minlength=b - a)
    tm = np.ascontiguousarray(np.concatenate(tm)); KT = int(np.clip(len(tm) // CHUNKS, 4, 16)); kt = np.maximum(KT, -(-n // WF)); ch = np.maximum(-(-n // kt), 1); g, cc = fill(ch, WF); nw = len(g) - 1; w = np.repeat(np.arange(nw), np.diff(g)); loc = cc[:-1] - cc[g[w]]      # outputs with more than WF * KT terms fill one group with longer chunks
    it = np.zeros((nw * WF, 2), u4); q = np.repeat(np.arange(len(n)), ch); r = np.arange(len(q)) - np.repeat(cc[:-1], ch); it[w[q] * WF + loc[q] + r] = np.array([(np.cumsum(n) - n)[q] + r * kt[q], np.clip(n[q] - r * kt[q], 0, kt[q])]).T
    return dict(wg=np.array([g[:-1], g[1:]], u4).T.copy(), it=it, un=np.array([loc, ch], u4).T.copy(), out=np.ascontiguousarray(out), tm=tm)


def staged(t, lane, col, first, count, terms, out, batch=2000000):
    """Lists of the residual kernel: up to four outputs (lanes) of one cluster t and column share their streamed blocks. terms(o, k) -> staged block, streamed block."""
    s = np.lexsort((lane, col, t)); t, lane, col, first, count, out = t[s], lane[s], col[s], first[s], count[s], out[s]; tb = np.concatenate([np.nonzero(np.diff(t, prepend=-1))[0], [len(t)]]); W4 = WR // 16; A = dict(rwg=[], rstage=[], rit=[], rct=[], run=[], rout=[]); nst = nct = nun = nsmax = 0
    for x, y in batches(np.add.reduceat(count, tb[:-1]), batch):
        a, b = tb[x], tb[y]; o, k = expand(first[a:b], count[a:b]); st, sr = terms(s[a:b][o], k); ok = st != NONE; o, st, sr = o[ok], st[ok].astype(np.int64), sr[ok].astype(np.int64); tt = t[a:b]
        new = np.concatenate([[True], (np.diff(tt) != 0) | (np.diff(col[a:b]) != 0)]); unit = np.cumsum(new) - 1; nu = unit[-1] + 1; ut = tt[new]; ou = np.zeros((nu, 4, 4), u4); ou[:, :, 0] = NONE; ou[unit, lane[a:b]] = out[a:b]
        big = sr.max(initial=0) + 1; ck, inv = np.unique(unit[o] * big + sr, return_inverse=True); bs = st.max(initial=0) + 1; sk, si = np.unique(tt[o] * bs + st, return_inverse=True); c0 = np.searchsorted(sk, np.arange(ut[0], ut[-1] + 2) * bs); nsmax = max(nsmax, int(np.diff(c0).max()))
        S = np.zeros((len(ck), 4), np.int64); S[inv, lane[a:b][o]] = si - c0[tt[o] - ut[0]] + 1; ct = np.array([ck % big, S[:, 0] | S[:, 1] << 16, S[:, 2] | S[:, 3] << 16, 0 * ck]).T.astype(u4)
        nc = np.bincount(ck // big, minlength=nu); kt = np.maximum(KTR, -(-nc // W4)); ch = np.maximum(-(-nc // kt), 1); g, cc = fill(ch, W4, np.concatenate([np.nonzero(np.diff(ut))[0] + 1, [nu]])); nw = len(g) - 1; w = np.repeat(np.arange(nw), np.diff(g)); loc = cc[:-1] - cc[g[w]]
        it = np.zeros((nw * W4, 2), u4); q = np.repeat(np.arange(nu), ch); r = np.arange(len(q)) - np.repeat(cc[:-1], ch); it[w[q] * W4 + loc[q] + r] = np.array([nct + (np.cumsum(nc) - nc)[q] + r * kt[q], np.clip(nc[q] - r * kt[q], 0, kt[q])]).T; tc = ut[g[:-1]] - ut[0]
        for n, v in zip(A, (np.array([nun + g[:-1], nun + g[1:], nst + c0[tc], c0[tc + 1] - c0[tc]], u4).T, (sk % bs).astype(u4), it, ct, np.array([loc, ch], u4).T, ou.reshape(-1, 4))): A[n].append(v)
        nst += len(sk); nct += len(ck); nun += nu
    return {k: np.ascontiguousarray(np.concatenate(v)) for k, v in A.items()}, nsmax


def lists(P, kx, ky, ko, rp, ci, x, nog):
    """All lists. P = arrays of Sparse.patterns, kx, ky, ko = bool patterns of X, Y, O, rp, ci = neighbours, x = positions (only for the order of the outputs), nog = orbitals per group. Returns the arrays and the largest number of staged blocks."""
    G, N = kx.shape; posX, posY, posO, mir = P['posX'], P['posY'], P['posO'], P['mir']; I = lambda v: np.asarray(v).astype(int); xrow, orow, arow, ablk = I(P['xrow']), I(P['orow']), I(P['arow']), I(P['ablk']); og = I(P['oblk'])[:, 1]; xa = I(P['xblk'])[:, 1]; sx, so, sa = np.diff(xrow), np.diff(orow), np.diff(arow); L = {}
    tg, lg = clusters(kx, (kx @ x) / kx.sum(1)[:, None], 4, 1 << 30, np.ones(G, int)); ta, la = clusters(kx.T, x, 4, STAGE_MAX, ky.sum(0)); O4 = lambda *a: np.array([np.broadcast_to(v, len(a[0])) for v in a]).T.astype(u4); add = lambda f, *a: L.update({f'{k}_{f}': v for k, v in flat(*a).items()})
    g, h = I(P['oblk']).T; n = len(g); u = np.nonzero((tg[g] < tg[h]) | ((tg[g] == tg[h]) & (g <= h)))[0]; gu, hu = g[u], h[u]       # outputs of the same left cluster are neighbours in the lists, so their blocks are in the caches at the same time
    add('P', (hu, lg[gu], tg[gu]), xrow[gu], sx[gu], lambda o, k: (k, posY[hu[o], xa[k]]), O4(u, mir[u], np.asarray(nog)[gu], 0)); add('F', (h, lg[g], tg[g]), xrow[g], sx[g], lambda o, k: (k, posY[h[o], xa[k]]), O4(np.arange(n), 0, 0, 0)); add('M', (h, lg[g], tg[g]), orow[g], so[g], lambda o, k: (k, posO[og[k], h[o]]), O4(np.arange(n), 0, 0, 0))
    g1, a1 = I(P['xblk']).T; n = len(g1); add('X', (g1, la[a1], ta[a1]), orow[g1], so[g1], lambda o, k: (posX[og[k], a1[o]], k), O4(np.arange(n), 0, 0, 0)); r, nsmax = staged(ta[a1], la[a1], g1, orow[g1], so[g1], lambda o, k: (posY[og[k], a1[o]], mir[k]), O4(np.arange(n), posY[g1, a1], 0, 0)); L.update(r)
    g2, a2 = I(P['yblk']).T; add('U', (g2, la[a2], ta[a2]), orow[g2], so[g2], lambda o, k: (posX[og[k], a2[o]], k), O4(np.arange(len(g2)), posX[g2, a2], 0, 0))
    rp, ci = I(rp), I(ci); add('H', (g2, la[a2], ta[a2]), rp[a2], np.diff(rp)[a2], lambda o, k: (k, posX[g2[o], ci[k]]), O4(np.arange(len(g2)), 0, 0, 0))
    a, b = np.repeat(np.arange(N), np.diff(I(rp))), I(ci); pos = np.full((N, N), -1, np.int32); pos[a, b] = np.arange(len(a)); u = np.nonzero((ta[a] < ta[b]) | ((ta[a] == ta[b]) & (a <= b)))[0]; a, b = a[u], b[u]
    if (pos[b, a] < 0).any(): raise ValueError('neighbour pattern of H, S is not symmetric')
    add('D', (b, la[a], ta[a]), arow[a], sa[a], lambda o, k: (ablk[k, 0], posY[ablk[k, 1], b[o]]), O4(u, pos[b, a], 0, 0)); L['yrowa'] = np.concatenate([[0], np.cumsum(ky.sum(0))]).astype(u4); L['odiag'] = (g == h).astype(u4); return L, nsmax


class Terms(One):
    """`One` with the kernels of omm_terms.cl. What they do not cover (rebuild of the lists, geometries that the history does not predict, later steps at one geometry) runs through the old kernels on the same buffers. fast = False: old flow, with aligned loads."""
    fast, NSR = False, None
    WORK = {**LMO2.WORK, 'ny': dict(LMO2.WORK['ny'], qy=1)}
    def __init__(self, ctx, *a, **k):
        super().__init__(ctx, *a, **k); self.p_old = self.p; push = k.get('push', (1., 0.)); src = lambda n: open(SRC + 'methods/sparse/' + n).read(); self.NSR = STAGE_MAX + 1 if self.skin else self.nsmax + 1; self.b['qy'] = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, 4 * self.ny)
        self.p = cl.Program(ctx, src('sparse_hs.cl') + src('sparse_gamma.cl') + ALIGNED + src('omm_sparse.cl') + src('omm_learned.cl') + src('omm_terms.cl')).build(options=[f'-DDMAX={self.dmax}', '-cl-mad-enable', '-cl-fast-relaxed-math', '-DDFAC=1.0f', f'-DPUSH={push[0]:.3f}f', f'-DDEAD={push[1]:.4f}f', '-DSTEP=1.000f', f'-DWF={WF}', f'-DWR={WR}', f'-DNSR={self.NSR}'])
        self.p_new = self.p; self.flow('terms'); self.restart(self.x)
    FLOWS = ('old', 'aligned', 'terms')
    def flow(self, f):
        """For comparisons, never inside a geometry: old = program and flow of LMO2, aligned = the same kernels with aligned loads, terms = this engine."""
        if f not in self.FLOWS: raise ValueError(f'unknown flow {f}')
        self.p, self.fast, self.k = self.p_old if f == 'old' else self.p_new, f == 'terms', {}
    def patterns(self, kx, ky, ko, rp, ci):
        P, dmax = super().patterns(kx, ky, ko, rp, ci); t0 = time.perf_counter(); L, self.nsmax = lists(P, kx, ky, ko, rp, ci, self.xl, [len(o) for o in self.gr]); self.tterms = time.perf_counter() - t0; self.index_bytes = {k: v.nbytes for k, v in L.items()}; self.nwg = {f: len(L['wg_' + f]) for f in FLAT}; self.nwr = len(L['rwg']); self.hit = len(L['tm_H']) / (np.diff(np.asarray(rp).astype(int)) @ ky.sum(0)); self.hlist = self.hit < HIT or len(L['tm_H']) < CHUNKS                    # measured on 29 .. 812 atoms; small systems: the list always
        if self.NSR and self.nsmax >= self.NSR: raise RuntimeError(f'residual: {self.nsmax} staged blocks in one work-group, kernel compiled for {self.NSR - 1}')
        return {**P, **L}, dmax
    def terms(self, kn, f, *a): self.run(kn, (self.nwg[f] * WF,), (WF,), *[f'{v}_{f}' for v in ('wg', 'it', 'un', 'out', 'tm')], *a)
    def res(self, Z): self.run('ot_residual', (self.nwr * WR,), (WR,), 'rwg', 'rstage', 'rit', 'rct', 'run', 'rout', 'HC', 'SC', Z, 'K', 'Res')
    def mul(self, P, Q, B, C): self.terms('ot_multiply', 'M', P, Q, B, C) if self.fast else super().mul(P, Q, B, C)
    def residual(self):
        if not self.fast: return super().residual()
        self.sandwich('A', 'K'); self.res('Zm')
    def pair(self): self.terms('ot_apply2', 'H', 'H', 'S', 'C', 'HC', 'SC') if self.fast and self.hlist else super().pair()
    def moved_overlap(self): self.terms('ot_apply', 'H', 'S', 'C', 'SC') if self.hlist else self.apply('S', 'C', 'SC'); self.terms('ot_project', 'P', 'C', 'SC', 'r')
    def push(self):
        if not self.fast: return super().push()
        self.terms('ot_push', 'X', 'odiag', 'C', 'r', 'Lm'); self.item('ol_push', self.nx, 'Lm', 'C')
    def first_order(self): self.mul('r', 'A', 'A', 'L'); self.lin(2, 'L', -1, 'A', 'K', 1)           # K = Z A Z to first order in r
    def estep(self):
        if not self.fast or not self.new or (self.jump and not self.good) or self.shove_all: return super().estep()
        N = self.N; [(self.moved_overlap(), self.push()) for _ in range(self.shove)]
        self('os_potential', N, 'gam', 'nq', 'v'); self('os_hamiltonian', self.nb, 'brow', 'col', 'H0', 'S', 'v', 'H'); self.pair(); self.terms('ot_project2', 'P', 'C', 'HC', 'SC', 'A', 'r'); self.first_order(); self.res('r')
        if self.net: self.prepare('nq')
        self.new = False; self.update(np.int32(self.net))
    def item(self, kn, n, *a, wg=64):
        """ol_mix with the network (from update()) goes to its replacement, everything else as before."""
        if self.fast and kn == 'ol_mix' and a[7]: return self.terms('ot_mix', 'X', 'odiag', 'Res', 'B', 'C', 'r', 'Rm', 'Lm')
        super().item(kn, n, *a, wg=wg)
    def forces(self):
        if not self.fast or self.order == 2: return super().forces()
        self.pair(); self.terms('ot_project2', 'P', 'C', 'HC', 'SC', 'A', 'r'); self.fresh = True; self.terms('ot_right_charge', 'U', 'C', 'r', 'SC', 'U', 'qy'); self.item('ot_charges', self.N, 'yrowa', 'ywork', 'qy', 'q0', 'dq'); self.item('ol_charge_next', self.N, 'gam', 'dq', 'nq', f4(round(self.cfa, 2)), 'qs', 'dv', 'v')
        self.terms('ot_shift', 'F', 'xblk', 'C', 'SC', 'dv', 'T'); self.item('ot_shift_add', self.no, 'mir', 'T', 'A'); self.first_order(); self.terms('ot_right', 'U', 'C', 'K', 'E'); self.terms('ot_density', 'D', 'C', 'U', 'E', 'D', 'W')


def pair_of_engines(ctx, q, name, n):
    import bench_two as B; m = B.system(name); xs = B.path(m['x'], 'small', n); return B.build(ctx, q, m, xs, 'std:one'), B.standard(Terms(ctx, q, m, xs, 'one')), xs


def engine(ctx, q, name, kind, n): import bench_two as B; m = B.system(name); xs = B.path(m['x'], kind, n); return B.standard(Terms(ctx, q, m, xs, 'one')), xs
def foreign():
    """Other compute processes on the GPU (the desktop's browser does not count)."""
    import subprocess; o = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,name', '--format=csv,noheader'], capture_output=True, text=True, check=True).stdout; return [l[:60] for l in o.splitlines() if l.split(',')[0] != str(os.getpid()) and 'chrome' not in l]


def equal(names, n=40):
    from lmo_cl import context, rms; ctx, q = context()
    for name in names:
        a, b, xs = pair_of_engines(ctx, q, name, n + 1); a.restart(xs[0]); b.restart(xs[0]); d, w, c, f0 = [], [], [], []
        for x in xs[1:]: a.geo(x); b.geo(x); fa, fb = a.F(), b.F(); d.append(rms(fa - fb)); w.append(abs(fa - fb).max()); c.append(abs(a.get('dq', a.N) - b.get('dq', b.N)).max()); f0.append(rms(fa))
        if not np.isfinite(d).all(): raise FloatingPointError(f'{name}: forces not finite')
        a.restart(xs[0]); r = []
        for x in xs[1:]: a.geo(x); r.append(a.F())
        a.restart(xs[0]); r2 = []
        for x in xs[1:]: a.geo(x); r2.append(a.F())
        print(f'{name}, {a.N} atoms, {n} geometries: force difference new - old rms {np.mean(d):.1e} (worst geometry {max(d):.1e}), largest component {max(w):.1e} eV/Å; charges {max(c):.1e} e; forces rms {np.mean(f0):.2f} eV/Å; old engine twice: {max(abs(x - y).max() for x, y in zip(r, r2)):.1e}\n   last 5 geometries, largest component: ' + ' '.join(f'{v:.1e}' for v in w[-5:]), flush=True)


def timing(names, rounds=5):
    from lmo_cl import context; ctx, q = context(); pq = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
    for name in names:
        b, xs = engine(ctx, q, name, 'small', 40); flows = b.FLOWS; R = [[] for _ in flows]; K = [{} for _ in flows]; sp = [[] for _ in flows]; nl = [0] * len(flows); t0 = time.time(); s = b; bad = done = 0
        while time.time() - t0 < 1.5: b.restart(xs[0]); [b.geo(x) for x in xs[1:]]; q.finish()               # GPU clock up
        while done < rounds:
            keep = [len(v) for v in R]; f0 = foreign()
            for i in np.roll(np.arange(len(flows)), done):
                s.flow(flows[i]); s.q = pq; s.restart(xs[0]); [s.geo(x) for x in xs[1:8]]
                for x in xs[8:20]:
                    pq.finish(); s.prof = []; s.geo(x); pq.finish(); P = [(k, e.profile.start, e.profile.end) for k, e in s.prof]; nl[i] = len(P); R[i].append(sum(z - y for _, y, z in P) * 1e-6); sp[i].append((max(p[2] for p in P) - min(p[1] for p in P)) * 1e-6); c = {}
                    for k, y, z in P: c.setdefault(k, []).append((z - y) * 1e-3)
                    for k, v in c.items(): K[i].setdefault(k, []).append((len(v), sum(v)))
                s.prof = None; s.q = q
            if f0 or foreign():                                          # another program computed on the GPU: the round is worthless
                bad += 1; [v.__delitem__(slice(n, None)) for w in (R, sp) for v, n in zip(w, keep)]; [v.__delitem__(slice(n, None)) for k, n in zip(K, keep) for v in k.values()]; time.sleep(2)
                if bad > 10: raise RuntimeError(f'{name}: GPU busy with other programs {foreign()}, no clean timing')
            else: done += 1
        if bad: print(f'{name}: {bad} rounds dropped, other programs on the GPU')
        mb = sum(b.index_bytes.values()) / 2**20; print(f'\n### {name}: {b.N} atoms, groups {b.G}, blocks C {b.nx}, Y {b.ny}, H {b.nb}, group pairs {b.no}; lists of terms {b.tterms:.2f} s, {mb:.1f} MB (once per set of supports); H C by the {"list" if b.hlist else "staged row"}, hit rate {b.hit:.2f}; staged blocks {b.nsmax}\n   MB: ' + ' '.join(f'{f} {sum(v for k, v in b.index_bytes.items() if k.endswith("_" + f)) / 2**20:.2f}' for f in FLAT) + f' residual {sum(b.index_bytes[k] for k in ("rwg", "rstage", "rit", "rct", "run", "rout")) / 2**20:.2f}')
        for i, f in enumerate(flows): p = np.percentile(R[i], [50, 25, 75]); print(f'   {f:20s} kernels {p[0]:.3f} ms ({p[1]:.3f}-{p[2]:.3f})  span {np.median(sp[i]):.3f} ms  {nl[i]} launches  x{np.median(R[0]) / p[0]:.2f}')
        for i in (0, 1, 2): print(f'   {flows[i]}: ' + ', '.join(f'{k}{f" x{int(v[0][0])}" if v[0][0] > 1 else ""} {np.median([z[1] for z in v]):.0f}' for k, v in sorted(K[i].items(), key=lambda kv: -np.median([z[1] for z in kv[1]]))), flush=True)
        s = b = None


def accuracy(names, kind='small', n=40, checks=6):
    """Force error against diagonalization in f64 at the same geometries, all flows on the same path (as bench_two.py acc)."""
    from bench_two import WARM; from lmo_cl import context, rms; ctx, q = context()
    for name in names:
        s, xs = engine(ctx, q, name, kind, WARM + n); at = np.unique(np.linspace(WARM, len(xs) - 1, checks).astype(int)); ref = {}
        for k in at: s.restart(xs[k]); ref[k] = s.exact()
        for f in s.FLOWS:
            s.flow(f); s.restart(xs[0]); e, u = [], []; n0 = s.nre
            for k, x in enumerate(xs[1:], 1):
                s.geo(x)
                if k in ref: e.append(rms(s.F() - ref[k][0])); u.append((s.total() - ref[k][1]) / s.N * 1e3)
            print(f'{name} {kind} {f:8s} force error {np.mean(e):.6f} (worst {max(e):.6f}) eV/Å   energy {np.mean(u):.5f} meV/atom   list rebuilds {s.nre - n0}' + ('' if np.isfinite(e).all() else '   FAILED'), flush=True)
        s = None


if __name__ == '__main__': dict(accuracy=lambda a: accuracy(a[0].split(','), *a[1:2]),equal=lambda a: equal(a[0].split(','), int(a[1]) if len(a) > 1 else 40), time=lambda a: timing(a[0].split(',')))[sys.argv[1]](sys.argv[2:])
