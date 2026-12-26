#!/usr/bin/env python3
"""Timing and correctness of the sparse occupied-orbital step on the GPU (omm_sparse.cl), against the same step with dense C in our fastest dense kernels (shadow_solid.cl).
Start: localized orbitals of ANOTHER geometry, supports from one tolerance eps, step coefficients fitted on small molecules (truncated_guess.py).
Run: python3 sparse_step.py <system> [eps eV] [pair tolerance]      e.g. ribbon6_400 1e-4 1e-4
     python3 sparse_step.py prepare <system> [eps]         CPU part only (diagonalization), cached next to the matrices"""
import os, sys, time
import numpy as np
import pyopencl as cl
import learned_guess as G, truncated_guess as T
from dftb_data import Snap, localize, lowdin, ROOT, HA
G.configure(0.0, 2); SRC = os.path.dirname(os.path.abspath(__file__)) + '/../../rust_dftb/src/'
NONE = 0xFFFFFFFF; f4 = np.float32


def prepared(name, a=0, b=1):
    """Snapshot b, localized orbitals of snapshot a, and the exact energy of b."""
    s = Snap(name, b); fn = f'{ROOT}/{name}/start_{a}{b}.npz'
    if not os.path.exists(fn):
        s0 = Snap(name, a); st = s0.state(localize(s0, s0.exact())); w = 2 * st['C']**2 * np.maximum(np.diag(st['H'])[:, None] - np.diag(st['L']), 2.0)
        ex = s.state(s.exact()); np.savez(fn, C=st['C'].astype(f4), loss=np.add.reduceat(w, s0.off[:-1]).astype(f4), Eref=ex['E'], D=(2 * ex['C'] @ ex['C'].T).astype(f4), gap=s.eps[s.m] - s.eps[s.m - 1])
    return s, np.load(fn)


def group(keep, k=4):
    """Orbitals with the most similar supports share a group: smallest symmetric difference to the union."""
    K = keep.T.astype(f4); size = K.sum(1); free = np.ones(len(K), bool); out = []
    for i in np.argsort(-size):
        if not free[i]: continue
        g = [i]; free[i] = False; u = K[i].copy()
        while len(g) < k and free.any(): d = np.where(free, u.sum() + size - 2 * (K @ u), 1e9); j = d.argmin(); g.append(j); free[j] = False; u = np.maximum(u, K[j])
        out.append(g)
    return out


class Sparse:
    def __init__(self, ctx, q, sn, C0, keep, theta, pair_tol, mats=None, extra='', opts=()):      # mats = (row_ptr, col_idx, H0 blocks [eV], S blocks) instead of the exported files; extra = OpenCL sources placed before omm_sparse.cl
        self.q, self.N = q, sn.N; N = sn.N; gr = group(keep); self.gr = gr; Gn = len(gr); self.G = Gn; norb = sn.norb
        kx = np.array([keep[:, g].any(1) for g in gr]); d = f'{ROOT}/{sn.name}/g{sn.g}/'; mats = mats or (np.load(d + 'row_ptr.npy').astype(np.uint32), np.load(d + 'col_idx.npy').astype(np.uint32), (np.load(d + 'h0.npy') * HA).astype(f4), np.load(d + 's.npy')); rp, ci = mats[:2]; brow = np.repeat(np.arange(N), np.diff(rp)).astype(np.uint32)
        adj = np.zeros((N, N), f4); adj[brow, ci] = 1; ky = (kx.astype(f4) @ adj) > 0; ko = (kx.astype(f4) @ ky.T.astype(f4)) > 0; assert (ko == ko.T).all()
        if pair_tol > 0:                                            # drop orbital pairs with |overlap| < tol and |energy coupling| < 10 eV * tol; then Y shrinks to where a kept partner has coefficients
            C = C0 * keep[sn.at]; o = np.zeros((sn.m, Gn), f4); o[np.concatenate(gr), np.repeat(np.arange(Gn), [len(g_) for g_ in gr])] = 1
            if not extra: v = np.maximum(np.abs(C.T @ (sn.S @ C)), np.abs(C.T @ (sn.hscc(sn.q) @ C)) / 10).astype(f4) > pair_tol
            if extra:                                               # geometry will change: bound by the norms of the atom blocks, since overlaps that vanish by symmetry (sigma-pi in a flat molecule) appear once it is distorted
                bn = lambda M: np.sqrt(np.add.reduceat(np.add.reduceat(M**2, sn.off[:-1], 0), sn.off[:-1], 1)); c = np.sqrt(np.add.reduceat(C**2, sn.off[:-1], 0)); v = np.maximum(c.T @ (bn(sn.S) @ c), c.T @ (bn(sn.hscc(sn.q)) @ c) / 10) > pair_tol
            ko &= (o.T @ (v @ o)) > 0; ko |= np.eye(Gn, dtype=bool); ky &= (ko.astype(f4) @ kx.astype(f4)) > 0
        I, dmax = self.patterns(kx, ky, ko, rp, ci); self.dmax = dmax + self.dslack
        C = np.zeros((N * 4, Gn * 4), f4); ao = np.arange(N * 4)[(np.arange(N * 4) % 4) < np.repeat(norb, 4)]; self.ao = ao; self.orb = np.array([4 * i + j for i, g_ in enumerate(gr) for j in range(len(g_))]); self.idx = np.concatenate(gr)
        mask = keep[sn.at]; tmp = np.zeros((sn.n, Gn * 4), f4); tmp[:, self.orb] = (C0 * mask)[:, self.idx]; C[ao] = tmp; X = C.reshape(N, 4, Gn, 4).transpose(2, 0, 1, 3)[kx]
        th = np.array([[theta.get((k, e, l), 0.0) for l in 'sp' for k in (0, 1)] for e in sn.sym], f4); self.en = cl.cltypes.make_float4(G.E0, 1 / G.EW, 0.01, 0)
        R = lambda x: cl.Buffer(ctx, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(x)); W = lambda n: R(np.zeros((n, 16), f4))
        self.b = b = dict(**{k_: R(v_) for k_, v_ in I.items()}, Xa=W(self.nx), row=R(rp), col=R(ci), brow=R(brow), th=R(th), nog=R(np.array([len(g_) for g_ in gr], np.uint32)),
            H0=R(mats[2]), S=R(mats[3]), H=W(self.nb), gam=R(sn.gam.astype(f4)), q0=R(sn.q0.astype(f4)), dq=R(np.zeros(N, f4)), v=R(np.zeros(N, f4)), qb=R(np.zeros(self.nx, f4)),
            C=R(X), hC=W(3 * self.nx), hF=W(3 * self.nx), part=R(np.zeros((256, 8), f4)), mix=R(np.zeros(2, f4)), SC=W(self.ny), HC=W(self.ny), U=W(self.ny), E=W(self.ny), r=W(self.no), Zm=W(self.no), A=W(self.no), L=W(self.no), L2=W(self.no), D=W(self.nb), W=W(self.nb))
        self.C0 = X; self.p = cl.Program(ctx, extra + open(SRC + 'methods/sparse/omm_sparse.cl').read() + (open(SRC + 'methods/sparse/omm_learned.cl').read() if extra else '')).build(options=[f'-DDMAX={self.dmax}', '-cl-mad-enable', '-cl-fast-relaxed-math', *opts]); self.k = {}
        self.bytes = sum(x.size for x in b.values()); self.prof = None

    dslack = 0                                                      # room for more neighbours of an atom in the compiled kernels (lists rebuilt on the way)
    def patterns(self, kx, ky, ko, rp, ci):
        """Index arrays of the supports: kx group x atom (C), ky (H C, S C), ko group x group. Returns the arrays by buffer name and the largest number of neighbours."""
        N, Gn = self.N, len(kx); brow = np.repeat(np.arange(N), np.diff(rp)); self.kx, self.ky, self.ko = kx, ky, ko; self.nb = len(ci)
        def pat(k): r, c = np.nonzero(k); p = np.full(k.shape, NONE, np.uint32); p[r, c] = np.arange(len(r)); return np.concatenate([[0], np.cumsum(k.sum(1))]).astype(np.uint32), np.array([r, c], np.uint32).T.copy(), p
        xrow, xblk, posX = pat(kx); _, yblk, posY = pat(ky); orow, oblk, posO = pat(ko); mir = posO[oblk[:, 1], oblk[:, 0]]; u = np.nonzero(oblk[:, 0] <= oblk[:, 1])[0]; up = np.array([oblk[u, 0], oblk[u, 1], u, mir[u]], np.uint32).T.copy()
        a, g = np.nonzero(kx.T); ablk = np.array([posX[g, a], g], np.uint32).T.copy(); arow = np.concatenate([[0], np.cumsum(kx.sum(0))]).astype(np.uint32)
        self.nx, self.ny, self.no, self.nu = len(xblk), len(yblk), len(oblk), len(up)
        posA = np.full((N, Gn), NONE, np.uint32); posA[a, g] = np.arange(len(a)); ay, gy = np.nonzero(ky.T); ywork = np.array([posY[gy, ay], gy], np.uint32).T.copy(); y0 = np.concatenate([[0], np.cumsum(ky.sum(0))])
        job = np.array([(i, s_, y0[i + 1], 0) for i in range(N) for s_ in range(y0[i], y0[i + 1], 32)], np.uint32); self.njob = len(job); dmax = int(np.diff(rp).max())
        return dict(xrow=xrow, xblk=xblk, yblk=yblk, oblk=oblk, orow=orow, up=up, mir=mir, posX=posX, posY=posY, posO=posO, job=job, ywork=ywork, posA=posA, arow=arow, ablk=ablk), dmax

    def __call__(self, kn, cnt, *args):
        key = (kn,) + tuple(a if isinstance(a, str) else int(a) for a in args if isinstance(a, (str, np.integer))); wg = 32 if kn == 'os_apply' else 1 if kn == 'os_mix_solve' else 64
        if key not in self.k: k = cl.Kernel(self.p, kn); k.set_args(*([] if kn in ('os_apply', 'os_mix_solve') else [np.uint32(cnt)]), *[self.b[a] if isinstance(a, str) else a for a in args]); self.k[key] = k
        if kn == 'os_apply': cnt = cnt * wg
        ev = cl.enqueue_nd_range_kernel(self.q, self.k[key], (-(-cnt // wg) * wg,), (wg,))
        if self.prof is not None: self.prof.append((kn, ev))

    def evaluate(self):
        N, G_ = np.uint32(self.N), np.uint32(self.G); s = self
        s('os_atom_order', s.nx, 'ablk', 'C', 'Xa'); s('os_apply', s.njob, G_, 'job', 'ywork', 'posA', 'row', 'col', 'S', 'Xa', 'SC'); s('os_project', s.nu, N, 'up', 'xrow', 'xblk', 'posY', 'C', 'SC', 'r', np.int32(1), 'nog'); s('os_multiply', s.no, G_, 'oblk', 'orow', 'posO', 'r', 'r', 'r', 'Zm')
        s('os_charge_blocks', s.nx, N, 'xblk', 'orow', 'oblk', 'posY', 'C', 'SC', 'Zm', 'qb'); s('os_charges', s.N, 'arow', 'ablk', 'qb', 'q0', 'dq'); s('os_potential', s.N, 'gam', 'dq', 'v'); s('os_hamiltonian', s.nb, 'brow', 'col', 'H0', 'S', 'v', 'H')
        s('os_apply', s.njob, G_, 'job', 'ywork', 'posA', 'row', 'col', 'H', 'Xa', 'HC'); s('os_project', s.nu, N, 'up', 'xrow', 'xblk', 'posY', 'C', 'HC', 'A', np.int32(0), 'nog')

    def step(self):
        N, G_ = np.uint32(self.N), np.uint32(self.G); s = self; s.evaluate(); s('os_multiply', s.no, G_, 'oblk', 'orow', 'posO', 'r', 'A', 'A', 'L')
        s('os_step', s.nx, N, 'xblk', 'orow', 'oblk', 'mir', 'posX', 'posY', 'posO', G_, 'C', 'SC', 'HC', 'r', 'A', 'L', 'th', s.en, np.uint32(s.it % 3), 'hC', 'hF')
        k, nh = np.int32(s.it % 3), np.int32(min(s.it, s.depth)); s.it += 1
        if nh: s('os_mix_dots', 256, np.uint32(s.nx), k, nh, 'hC', 'hF', 'part'); s('os_mix_solve', 1, np.uint32(256), nh, 'part', 'mix')
        s('os_mix', s.nx, k, nh, 'hF', 'mix', 'C')

    def finish(self):
        N, G_ = np.uint32(self.N), np.uint32(self.G); s = self; s.evaluate(); s('os_multiply', s.no, G_, 'oblk', 'orow', 'posO', 'Zm', 'A', 'A', 'L'); s('os_multiply', s.no, G_, 'oblk', 'orow', 'posO', 'L', 'Zm', 'L', 'L2')
        s('os_right', s.ny, N, 'yblk', 'orow', 'oblk', 'posX', 'C', 'Zm', f4(1), 'U'); s('os_right', s.ny, N, 'yblk', 'orow', 'oblk', 'posX', 'C', 'L2', f4(0), 'E')
        s('os_density', s.nb, N, 'brow', 'col', 'arow', 'ablk', 'posY', 'C', 'U', 'E', 'D', 'W')

    it, depth = 0, 2                                                # steps since reset, length of the mixing history

    def reset(self): self.it = 0; cl.enqueue_copy(self.q, self.b['C'], self.C0)

    def get(self, nm, shape): x = np.empty(shape, f4); cl.enqueue_copy(self.q, x, self.b[nm]); return x

    def energy(self, sn):
        D = self.get('D', (self.nb, 16)).astype(float); H0 = self.get('H0', (self.nb, 16)).astype(float); dq = self.get('dq', self.N).astype(float); return (D * H0).sum() + 0.5 * dq @ sn.gam @ dq


class Dense:
    """The same matrix products with dense C: kernels of ShadowSolid, tiles 96, registers 12 x 12, physical AO rows."""
    def __init__(self, ctx, q, sn, C0):
        self.q = q; n, na = sn.n, sn.N; ld = -(-sn.m // 8) * 8; self.n, self.ld, self.na = n, ld, na
        src = f'#define N {n}\n#define NO {ld}\n#define LN 96\n#define RB 12\n#define LSZ 64\n#define TK 16\n#define HK 4\n' + open(SRC + 'qmqm/gpu_shadow_common.cl').read() + open(SRC + 'methods/sparse/shadow_solid.cl').read(); self.p = cl.Program(ctx, src).build()
        d = f'{ROOT}/{sn.name}/g{sn.g}/'; rp, ci = np.load(d + 'row_ptr.npy').astype(np.uint32), np.load(d + 'col_idx.npy').astype(np.uint32); brow = np.repeat(np.arange(na), np.diff(rp)); self.nb = len(ci)
        pos = {(i, j): b for b, (i, j) in enumerate(zip(brow, ci))}; pairs = np.array([(i, j, b, pos[(j, i)]) for b, (i, j) in enumerate(zip(brow, ci)) if i <= j], np.int32); self.npair = len(pairs)
        R = lambda x: cl.Buffer(ctx, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(x)); O = lambda: R(np.zeros((n + 3, ld), f4)); M = lambda: R(np.zeros((ld, ld), f4)); C = np.zeros((n + 3, ld), f4); C[:n, :sn.m] = C0
        Hs = (np.load(d + 'h0.npy') * HA).astype(f4); self.b = dict(row=R(rp), col=R(ci), orb0=R(sn.off[:-1].astype(np.int32)), norb=R(sn.norb.astype(np.uint32)), pairs=R(pairs), H=R(Hs), S=R(np.load(d + 's.npy')), C=R(C), HC=O(), SC=O(), T=O(), U=O(), XO=O(), A=M(), r=M(), M=M(), L=M(), eps=R(np.zeros(ld, f4)), K=R(np.zeros_like(Hs)), W=R(np.zeros_like(Hs)), res=R(np.zeros(na * -(-ld // 128), f4)))

    def run(self, kn, gws, lws, *a): k = cl.Kernel(self.p, kn); k.set_args(*[self.b[x] if isinstance(x, str) else x for x in a]); cl.enqueue_nd_range_kernel(self.q, k, gws, lws)

    def evaluate(self):
        t = lambda i, j: ((64, -(-i // 96), -(-j // 96)), (64, 1, 1)); at = ((-(-self.ld // 128) * 32, self.na), (32, 1)); s = self
        s.run('sg_apply', *at, 'row', 'col', 'orb0', 'norb', 'H', 'S', 'C', 'HC', 'SC'); s.run('sg_project', *t(s.ld, s.ld), 'C', 'HC', 'A', np.int32(0)); s.run('sg_project', *t(s.ld, s.ld), 'C', 'SC', 'r', np.int32(1)); s.run('sg_eps', (s.ld,), None, 'A', 'eps')

    def step(self):
        t = lambda i, j: ((64, -(-i // 96), -(-j // 96)), (64, 1, 1)); at = ((-(-self.ld // 128) * 32, self.na), (32, 1)); s = self; s.evaluate()
        s.run('sg_multipliers', (s.ld // 4, s.ld), None, 'A', 'r', 'eps', 'M', 'L', np.int32(0)); s.run('sg_resid', *t(s.n, s.ld), 'HC', 'SC', 'L', 'T', np.int32(0))
        s.run('sg_precond', *at, 'row', 'col', 'orb0', 'norb', 'S', 'T', cl.cltypes.make_float4(-5, .1, .02, .9), 'eps', 'XO', 'U', 'res')       # result discarded: only its time counts

    def finish(self):
        t = lambda i, j: ((64, -(-i // 96), -(-j // 96)), (64, 1, 1)); s = self; s.evaluate(); s.run('sg_multipliers', (s.ld // 4, s.ld), None, 'A', 'r', 'eps', 'M', 'L', np.int32(1))
        s.run('sg_right', *t(s.n, s.ld), 'C', 'M', 'U'); s.run('sg_right', *t(s.n, s.ld), 'C', 'L', 'T'); s.run('sg_density', (s.npair * 32,), (32,), 'pairs', 'orb0', 'norb', 'U', 'T', 'K', 'W')


def clock(q, f, n=12):
    """Shortest of n runs: the GPU is shared and changes its clock."""
    best = 1e9
    for _ in range(n): q.finish(); t = time.perf_counter(); f(); q.finish(); best = min(best, time.perf_counter() - t)
    return best * 1e3


def reference_step(sn, C, mask, theta):
    """The same step in f64 with dense matrices: truth for the kernels."""
    SC = sn.S @ C; r = np.eye(sn.m) - C.T @ SC; Zm = r + r @ r; Y = C + C @ Zm; q = np.bincount(sn.at, 2 * (Y * SC).sum(1), sn.N); H = sn.hscc(q); HC = H @ C; A = C.T @ HC; dq = q - sn.q0; E = 2 * np.vdot(Y, sn.H0 @ C) + 0.5 * dq @ sn.gam @ dq
    x = (np.diag(A) - G.E0) / G.EW; th = np.array([[theta.get((k, sn.sym[a], 's' if c < 0 else 'p'), 0.0) for k in (0, 1)] for a, c in zip(sn.at, sn.ax)]); M = np.maximum(th[:, :1] + th[:, 1:] * x, 0.01)
    return E, r, C + mask * (-M * (HC - SC @ (A + r @ A)) + 0.5 * C @ r)


if __name__ == '__main__':
    if sys.argv[1] == 'prepare': t = time.time(); s, d = prepared(sys.argv[2]); print(sys.argv[2], s.N, 'atoms', s.m, 'orbitals, gap %.2f eV, %.1f s' % (d['gap'], time.time() - t)); sys.exit()
    name = sys.argv[1]; eps = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-4; tol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-4; ns = 5
    fn = f'{ROOT}/theta_1e-04.npy'
    if not os.path.exists(fn): t = T.train(G.TRAIN, 1e-4); np.save(fn, {k: t.theta[i] for k, i in t.keys.items()}, allow_pickle=True)
    theta = np.load(fn, allow_pickle=True).item(); s, d = prepared(name); keep = d['loss'] > eps
    for k in (0, 1): keep[s.home[:, k], np.arange(s.m)] = True
    pf = [p for p in cl.get_platforms() if 'NVIDIA' in p.name][0]; ctx = cl.Context(pf.get_devices()); q = cl.CommandQueue(ctx)
    sp = Sparse(ctx, q, s, d['C'], keep, theta, tol); k = keep.sum(0)
    print(f'{name}: {s.N} atoms, {s.m} orbitals, gap {d["gap"]:.2f} eV, eps {eps:.0e}, pair tolerance {tol:.0e} | atoms per orbital {k.mean():.0f} (max {k.max()}), per group {sp.kx.sum()/sp.G:.0f}, filling of C {sp.kx.mean()*100:.0f}%, HC {sp.ky.mean()*100:.0f}%, orbital pairs {sp.ko.mean()*100:.0f}% | {sp.bytes/2**20:.0f} MB')
    mask = keep[s.at] * 1.0; C = d['C'].astype(float) * mask; dE = lambda E: (E - float(d['Eref'])) / s.N * 1e3
    if s.n < 1200:
        E, r, C1 = reference_step(s, C, mask, theta); E1 = reference_step(s, C1, mask, theta)[0]; print(f'   f64 reference: {dE(E):.4f} -> {dE(E1):.4f} meV/atom')
    out = []; sp.depth = int(os.environ.get('MIX', 2))
    for n in range(ns + 1):
        sp.reset()
        for _ in range(n): sp.step()
        sp.finish(); out.append(dE(sp.energy(s)))
    D = sp.get('D', (sp.nb, 4, 4)); print('   GPU f32, error after 0,1,2.. steps [meV/atom]: ' + ' '.join(f'{x:.4f}' for x in out) + f'   sum of dq {sp.get("dq", s.N).sum():+.1e}')
    dd = f'{ROOT}/../check/{name}{os.environ.get("TAG", "")}'; os.makedirs(dd, exist_ok=True); s.x.tofile(dd + '/x.f64')                  # for the check by the Rust engine (omm_local_check)
    for n in range(ns + 1):
        sp.reset()
        for _ in range(n): sp.step()
        sp.finish(); (sp.get('dq', s.N) + s.q0).astype(f4).tofile(f'{dd}/q{n}.f32'); X = sp.get('C', (sp.nx, 4, 4)); full = np.zeros((sp.G, s.N, 4, 4), f4); full[sp.kx] = X; c = full.transpose(1, 2, 0, 3).reshape(s.N * 4, -1)[:, sp.orb]; o = np.empty_like(c); o[:, sp.idx] = c; o.tofile(f'{dd}/C{n}.f32')
    ts, tf = clock(q, sp.step), clock(q, sp.finish); de = Dense(ctx, q, s, d['C']); td, tg = clock(q, de.step), clock(q, de.finish)
    print(f'   time [ms]       step   density+W    3 steps + density\n   sparse C    {ts:8.2f}  {tf:8.2f}    {3*ts+tf:8.2f}\n   dense C     {td:8.2f}  {tg:8.2f}    {3*td+tg:8.2f}\n   speedup     {td/ts:8.1f}  {tg/tf:8.1f}    {(3*td+tg)/(3*ts+tf):8.1f}')
    pq = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE); sp.q = pq; sp.prof = []; sp.step(); sp.finish(); pq.finish(); tot = {}
    for kn, ev in sp.prof: tot[kn] = tot.get(kn, 0) + (ev.profile.end - ev.profile.start) * 1e-6
    print('   one step + density by kernel [ms]: ' + ', '.join(f'{a[3:]} {b:.2f}' for a, b in sorted(tot.items(), key=lambda x: -x[1])))
