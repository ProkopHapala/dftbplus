#!/usr/bin/env python3
"""Localized orbitals with ONE (or few) learned steps per geometry, everything in f32 OpenCL: turning and history, H0, S, gamma, step, density, forces. No PyTorch.
Kernels: omm_learned.cl, omm_sparse.cl (step), sparse_hs.cl, sparse_gamma.cl (assembly and forces, shared with the Rust engine). Units eV, Å.
LMO.move(x): new geometry;  LMO.estep(): one electronic step;  LMO.eval_forces(): density and forces.
Exact reference: diagonalization in f64 of the same H0, S, its density matrices sent through the SAME force kernels, so the difference contains only the electronic error.
Run: python3 lmo_cl.py check <molecule>      against PyTorch f64: H0, S, forces, one step
     python3 lmo_cl.py time <system> ...     time per geometry by part"""
import os, sys, time
os.environ.setdefault('OPENBLAS_NUM_THREADS', '8')                      # with one thread per logical core a list rebuild sometimes waits 100-200 ms for a busy core
import numpy as np, scipy.linalg as sl, pyopencl as cl
import dftb_data as DD
from dftb_data import ROOT, HA
from sparse_step import SRC, f4, group
from sparse_onestep import OneStep
ELEMS = ['H', 'C', 'N', 'O']; BOHR = 0.529177210903; SK_DIR = os.environ.get('SK_DIR', '/home/prokophapala/SIMULATIONS/dftbplus/slakos/mio/mio-1-1'); FIVE = np.array([1.65, -0.08, -0.77, 0.04, 0.16]); u4 = np.uint32


def tables():
    """Slater-Koster B-spline controls and repulsion records in the layout of pack_sk_gpu / pack_repulsive_gpu, energies in eV."""
    import re
    def nums(l):
        o = []
        for t in re.split(r'[,\s]+', l.strip()):
            if t: k, _, v = t.rpartition('*'); o += [float(v)] * (int(k) if k else 1)
        return o
    raw, on, rep = {}, {}, {}
    for a, ea in enumerate(ELEMS):
        for b, eb in enumerate(ELEMS):
            L = open(f'{SK_DIR}/{ea}-{eb}.skf').read().split('\n'); h = nums(L[0]); i = 1
            if a == b: v = nums(L[1]); on[a] = (v[2] * HA, v[1] * HA if a else 0.0, v[6]); i = 2
            r = [q for q in (nums(l) for l in L[i + 1:i + 1 + int(h[1])]) if len(q) == 20]; raw[a, b] = (h[0], np.array(r)[:, [9, 8, 5, 6, 19, 18, 15, 16]]); k = next(n for n, l in enumerate(L) if l.strip() == 'Spline'); n, rc = L[k + 1].split()[:2]; rep[a, b] = (int(n), float(rc), nums(L[k + 2]), [nums(l) for l in L[k + 3:k + 3 + int(n)]])
    nc = max(len(r) for _, r in raw.values()) + 4; ctrl = np.zeros((16, 8, nc), f4); meta = np.zeros((16, 4), np.int32); parm = np.zeros((16, 4), f4)
    for (a, b), (dr, r) in raw.items():
        f = np.vstack([r, np.zeros((4, 8))]); f[:, :4] *= HA; n = len(f); rhs = 6 * f[1:-1]; rhs[0] -= f[0]; rhs[-1] -= f[-1]; c = np.vstack([f[:1], sl.solve_banded((1, 1), np.vstack([np.ones(n - 2), 4 * np.ones(n - 2), np.ones(n - 2)]), rhs), f[-1:]]); p = 4 * a + b; ctrl[p, :, :n] = c.T; meta[p] = n, 8, 1, 0; parm[p, :2] = dr, n * dr
    mi = max(q[0] for q in rep.values()); rec = np.zeros((16, 5 + mi + 4 * (mi - 1) + 6), f4)
    for (a, b), (n, rc, ex, rows) in rep.items():
        q = rec[4 * a + b]; q[:1] = np.array([n], np.int32).view(f4); q[1:5] = rc, ex[0], ex[1] + np.log(HA), ex[2] * HA; q[5:5 + n] = [r[0] for r in rows]
        for k, r in enumerate(rows[:-1]): q[5 + mi + 4 * k:9 + mi + 4 * k] = np.array(r[2:6]) * HA
        q[5 + mi + 4 * (mi - 1):][:len(rows[-1]) - 2] = np.array(rows[-1][2:]) * HA
    return dict(ctrl=ctrl, meta=meta, parm=parm, nc=nc, on=on, rec=rec, mi=mi)


def gamma_short(a, b, r):
    """s(r) = 1 - r gamma(r), short-range part of the charge interaction; a, b = 3.2 U [Ha], r [Bohr], f64."""
    same = abs(a - b) < 1e-4; d = np.where(same, 1.0, a * a - b * b); t = 0.5 * (a + b); f = lambda a, b, d: np.exp(-a * r) * (0.5 * b**4 * a / d**2 * r - (b**6 - 3 * b**4 * a**2) / d**3); return np.where(same, np.exp(-t * r) * (1 + 0.6875 * t * r + 0.1875 * r**2 * t**2 + r**3 * t**3 / 48), f(a, b, d) + f(b, a, -d))


def gamma_table(U, n=512, h=0.05):
    r = np.arange(n) * h; o = np.zeros((16, n, 2), f4)
    for a in range(4):
        for b in range(4): s = lambda r: gamma_short(np.full(1, 3.2 * U[a]), np.full(1, 3.2 * U[b]), r); o[4 * a + b] = np.array([s(r), (s(r + 1e-4) - s(r - 1e-4)) / 2e-4 * h]).T
    return o


def weights(fn=None):
    """Weights of the trained network as plain arrays (converted once, PyTorch only then)."""
    fn = fn or os.environ.get('LMO_NET', 'roll_800_J0_c0.2.pt')               # LMO_NET: other weights of the same network
    p = f'{ROOT}/{fn[:-3]}.npz'
    if not os.path.exists(p): import torch; np.savez(p, **{k: v.cpu().numpy().astype(f4) for k, v in torch.load(f'{ROOT}/{fn}', map_location='cpu').items()})
    return dict(np.load(p))


def molecule(name):
    """Element indices, geometry, Lewis orbitals [4N, m], home atoms of the orbitals."""
    if os.path.isdir(f'{ROOT}/{name}/g0'): d = f'{ROOT}/{name}/g0/'; return dict(name=name, z=np.array([ELEMS.index(s) for s in open(d + 'species.txt').read().split()]), x=np.load(d + 'x.npy').astype(float), lewis=np.load(d + 'lewis.npy').astype(float), home=np.load(d + 'home.npy').astype(int))
    return {m['name']: m for m in np.load(f'{ROOT}/molecules.npz', allow_pickle=True)['data']}[name]


class System(DD.Snap):
    """Dense f64 view (physical orbitals only) of one geometry, for start orbitals and exact references."""
    def __init__(self, m, rp, ci, H0, S, gam):
        z = m['z']; self.name, self.g, self.sym, self.N = m['name'], 0, [ELEMS[k] for k in z], len(z); self.norb = np.where(z == 0, 1, 4); self.off = np.concatenate([[0], np.cumsum(self.norb)]); self.n = self.off[-1]; self.at = np.repeat(np.arange(self.N), self.norb); self.slot = np.concatenate([np.arange(k) for k in self.norb]); self.ax = DD.P_AXIS[self.slot]; self.phys = (np.arange(4 * self.N) % 4) < np.repeat(self.norb, 4); self.brow = np.repeat(np.arange(self.N), np.diff(rp).astype(int)); self.ci = ci.astype(int); self.q0 = np.array([1., 4., 5., 6.])[z]; self.lewis, self.home = m['lewis'][self.phys], m['home']; self.m = self.lewis.shape[1]; self.q = self.q0.copy(); self.set(H0, S, gam)
    def set(self, H0, S, gam):
        def dense(B): F = np.zeros((self.N, self.N, 4, 4)); F[self.brow, self.ci] = B.reshape(-1, 4, 4); F = F.transpose(0, 2, 1, 3).reshape(4 * self.N, -1)[np.ix_(self.phys, self.phys)]; return (F + F.T) / 2
        self.H0, self.S, self.gam = dense(H0), dense(S), (gam + gam.T).astype(float) / 2; return self
    def exact(self, tol=1e-7):
        """Self-consistent occupied eigenvectors; charges are kept as the start of the next call."""
        L = np.linalg.cholesky(self.S); q = self.q - self.q0; hq, hr = [], []
        for it in range(60):
            F = sl.solve_triangular(L, sl.solve_triangular(L, self.hscc(q + self.q0), lower=True).T, lower=True); e, U = sl.eigh((F + F.T) / 2, subset_by_index=[0, self.m]); C = sl.solve_triangular(L.T, U[:, :self.m]); r = np.bincount(self.at, 2 * (C * (self.S @ C)).sum(1), self.N) - self.q0 - q
            if abs(r).max() < tol: break
            hq.append(q); hr.append(r); hq, hr = hq[-7:], hr[-7:]; q = q + 0.3 * r
            if len(hr) > 1: dR = np.array([r - y for y in hr[:-1]]).T; dQ = np.array([hq[-1] - y for y in hq[:-1]]).T; q = q - (dQ + 0.3 * dR) @ np.linalg.lstsq(dR, r, rcond=1e-10)[0]
        else: raise RuntimeError(f'SCF not converged: {self.name}, residual {abs(r).max():.1e}, gap {e[-1] - e[-2]:.2f} eV')
        self.q = q + r + self.q0; self.gap = e[-1] - e[-2]; self.e = e[:-1]; return C


class LMO(OneStep):
    """xs: all geometries of the path (the neighbour pattern is their union; nothing is rebuilt on the way). Start: exact orbitals of xs[0], localized and cut to their supports."""
    def __init__(self, ctx, q, m, xs, eps=1e-4, tol=3e-4, net=True, rcut=5.35, push=(0.3, 0.1), step=1.0, skin=0.0, start='exact'):
        T = self.T = tables(); z = self.z = m['z']; N = self.N = len(z); self.rcut, self.skin, self.eps, self.tol = rcut, skin, eps, tol; self.dslack = 12 if skin else 0; d0 = np.linalg.norm(xs[0][:, None] - xs[0][None], axis=2); I = self.lists(xs); rp, ci, pos, nb = I['row'], I['col'], self.pos, self.nb
        U = np.array([T['on'][k][2] for k in range(4)]); self.U = U[z]; R = lambda x: cl.Buffer(ctx, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(x)); Fz = lambda *s: R(np.zeros(s, f4)); self.N, self.nb, self.q = N, nb, q; on = np.array([[T['on'][k][0]] + [T['on'][k][1]] * 3 for k in z], f4); self.net = net; W = weights()
        G = dict(xyz=R(self.xyzu(xs[0])), xold=R(self.xyzu(xs[0])), species=R(z.astype(u4)), norb=R(np.where(z == 0, 1, 4).astype(u4)), onsite=R(on), **{k: R(v) for k, v in I.items() if k != 'brow'}, meta=R(T['meta']), parm=R(T['parm']), ctrl=R(T['ctrl']), roff=R((np.arange(16) * T['rec'].shape[1]).astype(np.int32)), rec=R(T['rec']), pf=Fz(2 * self.np_, 4), pfr=Fz(max(self.nr, 1), 4), per=Fz(max(self.nr, 1)), gf=Fz(N, 4), **{k: Fz(N, 4) for k in ('fn', 'fs', 'fr', 'fd', 'ft')}, Rot=Fz(3 * N, 4), pan=Fz(N, 32), pbn=Fz(N, 32), oan=Fz(N, 8), Tb=Fz(N, 8), gp10=Fz(self.npr, 10), Pm=Fz(self.npr, 2, 16), H0=Fz(nb, 16), S=Fz(nb, 16), gam=Fz(N, N), gtab=R(gamma_table(U)), **{k.replace('.', '_'): R(v) for k, v in W.items()})
        self.b, self.k, self.prof = G, {}, None; ex = open(SRC + 'methods/sparse/sparse_hs.cl').read() + open(SRC + 'methods/sparse/sparse_gamma.cl').read(); self.p = cl.Program(ctx, ex).build(); self.x = xs[0]; self.assemble_hs()
        mat = (rp, ci, self.get('H0', (nb, 16)), self.get('S', (nb, 16))); self.sn = sn = System(m, rp, ci, mat[2], mat[3], self.gamma_host(xs[0])); self.start = start
        if start == 'exact': C = sn.exact(); C0 = DD.localize(sn, C); H = sn.hscc(sn.q); e = np.einsum('ij,ij->j', C0, H @ C0); loss = np.add.reduceat(2 * C0**2 * np.maximum(np.diag(H)[:, None] - e, 2.0), sn.off[:-1]); keep = loss > eps
        else:
            nl = np.einsum('ij,ij->j', sn.lewis, sn.S @ sn.lewis)
            if nl.min() < 0.1: raise ValueError(f"{m['name']}: Lewis orbital {nl.argmin()} is empty (norm {nl.min():.1e}), atoms {sn.home[nl.argmin()]}: wrong Lewis structure")
            C0 = sn.lewis / np.sqrt(nl); keep = np.minimum(d0[:, sn.home[:, 0]], d0[:, sn.home[:, 1]]) < self.RSTART      # Lewis orbitals, no diagonalization; supports grow in cold_start()
        for k in (0, 1): keep[sn.home[:, k], np.arange(sn.m)] = True
        self.keep, self.Cstart = keep, C0; theta = np.load(f'{ROOT}/' + os.environ.get('LMO_THETA', 'theta_1e-04.npy'), allow_pickle=True).item(); super().__init__(ctx, q, sn, C0, keep, theta, tol, mats=mat, extra=ex, opts=('-DDFAC=1.0f', f'-DPUSH={push[0]:.3f}f', f'-DDEAD={push[1]:.4f}f', f'-DSTEP={step:.3f}f')); old = self.b; self.b = {**G, **{k: v for k, v in old.items() if k not in ('H0', 'S', 'gam', 'row', 'col')}}
        self.b.update(hist=Fz(5 * self.nx, 16), eg=Fz(self.G, 4), sh=Fz(self.G, 4), M=Fz(self.nx, 8), B=Fz(self.no, 16), Rm=Fz(self.nx, 16), Lm=Fz(self.nx, 16), nq=Fz(N), qs=Fz(N), dv=Fz(N), qh=Fz(5, N), Gp=Fz(self.nx, 16), Cref=Fz(self.nx, 16), dm=R(np.ones((self.nx, 4), f4))); self.k = {}; self.prof = None; self.bytes = sum(v.size for v in self.b.values()); self.restart(xs[0])

    def lists(self, xs):
        """Neighbour lists that contain the union of the geometries xs, by buffer name. skin [Å]: they stay complete until a pair left out comes closer than its cutoff (see complete()). The Slater-Koster tables end at 5.33 Å, beyond that H0 = S = 0."""
        N, z, T = self.N, self.z, self.T; one = np.eye(N, dtype=bool); d0 = np.linalg.norm(xs[0][:, None] - xs[0][None], axis=2); r = d0
        for x in xs[1:]: r = np.minimum(r, np.linalg.norm(x[:, None] - x[None], axis=2))
        rmin = r - self.skin * ~one; rc = np.array([[T['rec'][4 * a + b][1] for b in range(4)] for a in range(4)]) * BOHR; rc = rc[z][:, z]; near = rmin < self.rcut; self.brow_h, ci = np.nonzero(near); brow = self.brow_h; rp = np.concatenate([[0], np.cumsum(near.sum(1))]).astype(u4); pos = self.pos = np.full((N, N), -1); pos[brow, ci] = np.arange(len(ci)); self.nb = len(ci); iu = np.nonzero(brow < ci)[0]; pairs = np.array([brow[iu], ci[iu], iu, pos[ci[iu], brow[iu]]], np.int32).T.copy(); self.np_ = len(pairs)
        ri, rj = np.nonzero(np.triu(rmin < rc, 1)); self.nr = len(ri)
        def adj(i, j): n = len(i); a = np.concatenate([i, j]); o = np.argsort(a, kind='stable'); return np.concatenate([[0], np.cumsum(np.bincount(a, minlength=N))]).astype(u4), (np.concatenate([2 * np.arange(n), 2 * np.arange(n) + 1])[o]).astype(np.int32)
        fp, fl = adj(pairs[:, 0], pairs[:, 1]); gp, gl = adj(ri, rj); w = (d0 < 1.9).astype(f4); w = (w @ w > 0) & ~one; nrow = np.concatenate([[0], np.cumsum(w.sum(1))]).astype(u4); ncol = np.nonzero(w)[1].astype(u4)
        p4 = (rmin < 4.0) & ~one; pa, pb = np.nonzero(p4); pi = np.zeros((N, N), int); pi[pa, pb] = np.arange(len(pa)); prs = np.array([pa, pb, pos[pa, pb], pi[pb, pa]], u4).T.copy(); prow = np.concatenate([[0], np.cumsum(p4.sum(1))]).astype(u4); self.npr = len(prs); self.xl = xs[0]; self.watch = []
        for cut, have in ((self.rcut, near), (rc, rmin < rc), (4.0, p4)): i, j = np.nonzero(np.triu(~have & (r < cut + self.skin + self.REACH), 1)); self.watch.append((i, j, np.broadcast_to(cut, (N, N))[i, j]))
        return dict(row=rp, col=ci.astype(u4), brow=brow.astype(u4), hdiag=pos[np.arange(N), np.arange(N)].astype(u4), pairs=pairs, pairs_k=pairs[:, 2].copy(), rpairs=np.array([ri, rj], np.int32).T.copy(), fp=fp, fl=fl, gp=gp, gl=gl, nrow=nrow, ncol=ncol, prs=prs, prow=prow)
    REACH, RSTART = 1.0, 3.0
    def complete(self, x):
        """Do the lists contain every pair within its cutoff at x? Pairs just outside the lists are looked at only when the atoms have moved far enough."""
        d = 2 * np.sqrt(((x - self.xl)**2).sum(1).max())
        return d < self.skin or (d < self.skin + self.REACH and all((((x[i] - x[j])**2).sum(1) >= c * c).all() for i, j, c in self.watch))
    def xyzu(self, x): return np.column_stack([x, self.U]).astype(f4)
    def gamma_host(self, x): r = np.linalg.norm(x[:, None] - x[None], axis=2) / BOHR; np.fill_diagonal(r, 1.0); a, b = np.meshgrid(3.2 * self.U, 3.2 * self.U, indexing='ij'); g = (1 - gamma_short(a, b, r)) / r; np.fill_diagonal(g, self.U); return g * HA       # f64, for the start only (ol_gamma is compiled later)
    def run(self, kn, gws, lws, *a):
        """Kernel with persistent arguments (one object per set of arguments)."""
        key = (kn,) + tuple(v if isinstance(v, str) else v.item() if isinstance(v, np.generic) else id(v) for v in a)
        if key not in self.k: k = cl.Kernel(self.p, kn); k.set_args(*[self.b[v] if isinstance(v, str) else v for v in a]); self.k[key] = k
        ev = cl.enqueue_nd_range_kernel(self.q, self.k[key], gws, lws)
        if self.prof is not None: self.prof.append((kn, ev))
    def item(self, kn, n, *a, wg=64): self.run(kn, (-(-n // wg) * wg,), (wg,), u4(n), *a)
    ZERO = np.zeros(4, f4)
    def assemble_hs(self):
        c = self; N, u = u4(self.N), lambda v: u4(v); up = lambda n, w=32: -(-n // w) * w
        for k in ('H0', 'S'): cl.enqueue_fill_buffer(self.q, self.b[k], f4(0), 0, self.b[k].size)
        if not hasattr(self, 'tap'): self.tap = cl.cltypes.make_float4(0, 0, 0, 0)
        c.run('hs_diag', (up(self.N), 1), (32, 1), N, 'hdiag', 'norb', 'onsite', 'H0', 'S', u(0)); c.run('hs_assemble', (up(self.np_), 1), (32, 1), u(self.np_), 'pairs', 'xyz', 'species', 'norb', u(4), 'meta', 'parm', 'ctrl', u(self.T['nc']), self.tap, 'H0', 'S', u(0), u(0))
    def geometry(self): self.assemble_hs(); w = -(-self.N // 32) * 32; self.run('ol_gamma', (w, w), (32, 8), u4(self.N), 'xyz', 'species', 'gtab', 'gam')
    def restart(self, x):
        """Start orbitals at the first geometry; the history is empty."""
        cl.enqueue_copy(self.q, self.b['C'], self.C0); cl.enqueue_copy(self.q, self.b['Cref'], self.C0); cl.enqueue_copy(self.q, self.b['xyz'], self.xyzu(x)); self.x = x; self.xs = []; self.slot = 0; self.used = 0; self.geometry(); cl.enqueue_copy(self.q, self.b['Zm'], np.zeros((self.no, 16), f4)); self.it = 0; self.new = True; [cl.enqueue_fill_buffer(self.q, self.b[k], f4(0), 0, self.b[k].size) for k in ('hist', 'hC', 'hF', 'Gp')]; cl.enqueue_fill_buffer(self.q, self.b['dm'], f4(1), 0, self.b['dm'].size); self.overlap(4)      # a failed run leaves NaN, and 0 x NaN = NaN
    five = True
    def move(self, x):
        """New geometry: turn the orbitals, extrapolate, assemble. The history is used only if the same weights predict the positions twice as well as the last geometry does."""
        self.xs = [self.x] + self.xs[:4]; good = self.five and len(self.xs) == 5 and np.linalg.norm(x - np.tensordot(FIVE, self.xs, 1)) < 0.5 * np.linalg.norm(x - self.x); self.used += good; b = self.b
        cl.enqueue_copy(self.q, b['xold'], b['xyz']); cl.enqueue_copy(self.q, b['xyz'], self.xyzu(x), is_blocking=False); self.item('ol_turn', self.N, 'nrow', 'ncol', 'xold', 'xyz', 'Rot'); self.slot = (self.slot + 1) % 5; self.item('ol_start', self.nx, 'xblk', 'Rot', u4(self.slot), np.int32(good), 'hist', 'C'); self.item('ol_pull', self.nx, 'xblk', 'Rot', f4(self.pull), 'Cref', 'C') if self.pull else None; self.x = x; self.geometry(); self.it = 0; self.new = True
    def prepare(self, dq='dq'):
        self.item('ol_atoms', self.N, 'species', dq, 'v', 'xyz', 'row', 'col', 'emb', 'inp_0_weight', 'inp_0_bias', 'inp_2_weight', 'inp_2_bias', 'pair_0_weight', 'orb_0_weight', 'pan', 'pbn', 'oan', 'Tb')
        self.item('ol_pairs', self.npr, 'prs', 'xyz', 'H0', 'S', 'pan', 'pbn', 'pair_0_weight', 'pair_0_bias', 'pair_2_weight', 'pair_2_bias', 'pair_4_weight', 'pair_4_bias', 'gp10'); self.item('ol_pair_blocks', self.npr, 'prs', 'xyz', 'norb', 'gp10', 'Pm')
    tail = 0.0                                                              # shorter learned step on weak atoms of an orbital: factor 1 - tail * 1e-4 / (1e-4 + weight) (E46); recommended 0.35
    adapt = 0.0
    damp, pull = False, 0.0                                                 # pull: weak pull towards the turned start orbitals, per geometry (E45)
    depth, nz0, nz1 = 2, 2, 2                                               # mixing history; Newton iterations for the inverse overlap at the first step of a geometry and at the later ones
    pre = 1                                                                 # without inverse: extra pushes after the atoms have moved (one S C and one overlap each)
    pauli, exact_forces = 0, False                                          # no inverse overlap: Z -> 1 + R, R = 1 - O. Z A Z -> 1: A + R o (e_i + e_j), no products, UNSTABLE (E42); 2: A + R A + A R, one product; 3: as 1 in the first residual (charge prediction), as 2 elsewhere. exact_forces: inverse only before the forces
    def overlap(self, nz=1):
        super().overlap(0 if self.pauli else nz); self.nres = 0
        for _ in range(self.pre if self.pauli and self.new else 0): self.item('ol_mix', self.nx, u4(self.N), 'xblk', 'orow', 'oblk', 'posX', 'Res', 'B', np.int32(0), 'C', 'r', 'Rm', 'Lm'); self.item('ol_push', self.nx, 'Lm', 'C'); super().overlap(0)
        if self.pauli: self.lin(1, 'r', 0, 'r', 'Zm')
    def sandwich(self, A, K):
        self.nres += 1
        if not self.pauli: super().sandwich(A, K)
        elif self.pauli == 1 or (self.pauli == 3 and self.nres == 1 and not self.last): self.item('ol_pauli', self.no, u4(self.G), 'oblk', 'posO', A, 'r', K)
        else: self.mul('r', A, A, 'L'); self.lin(2, 'L', -1, A, K, 1)                        # L = A + R A
    last = False
    def forces(self):
        p = self.pauli; self.pauli = 0 if self.exact_forces else p; self.last = True
        super().forces(); self.pauli = p; self.last = False
    fast = False                                                            # first residual (it only feeds the charge prediction) with Z A Z ~ Z A + A Z - A: one product instead of two
    def residual_fast(self): self.mul('Zm', 'A', 'A', 'L'); self.lin(2, 'L', -1, 'A', 'K', 1); self('os_residual', self.nx, np.uint32(self.N), 'xblk', 'orow', 'oblk', 'posY', 'HC', 'SC', 'Zm', 'K', 'Res')
    def estep(self):
        """One electronic step at the present geometry: screened residual, learned (net) or 14 numbers. Second and later steps at the same geometry are mixed (Anderson, two older steps)."""
        N, net = u4(self.N), np.int32(self.net); self.overlap(self.nz0 if self.new else self.nz1); self.charges(); self.hc(); self.residual_fast() if self.fast else self.residual()
        if self.net and self.new: self.prepare()
        self.new = False; self.update(net, True)
    def update(self, net, screen=False):
        N = u4(self.N); self.item('ol_groups', self.G, 'xrow', 'posO', 'C', 'A', 'eg', 'sh'); self.item('ol_orbitals', self.nx, 'xblk', 'C', 'eg', 'sh', 'th', self.en, net, 'oan', 'Tb', 'orb_0_weight', 'orb_0_bias', 'orb_2_weight', 'orb_2_bias', 'orb_4_weight', 'orb_4_bias', 'M')
        if self.net: self.item('ol_couple', self.no, 'oblk', 'A', 'r', 'eg', *[f'bnet_{k}_{w}' for k in (0, 2, 4) for w in ('weight', 'bias')], 'B')
        if screen: self.screen(); self.residual()
        self.item('ol_mix', self.nx, N, 'xblk', 'orow', 'oblk', 'posX', 'Res', 'B', net, 'C', 'r', 'Rm', 'Lm')
        k, nh = np.int32(self.it % 3), np.int32(min(self.it, self.depth)); self.item('ol_apply', self.nx, N, 'xblk', 'prow', 'prs', 'posX', 'eg', 'M', 'Pm', 'Rm', 'Lm', 'C', net, u4(k), 'hC', 'hF', np.int32(self.damp and self.it == 0), 'Gp', 'dm', f4(self.tail)); self.it += 1
        if nh: self('os_mix_dots', 256, u4(self.nx), k, nh, 'hC', 'hF', 'part'); self('os_mix_solve', 1, u4(256), nh, 'part', 'mix')
        self('os_mix', self.nx, k, nh, 'hF', 'mix', 'C')
    def screen(self):
        from sparse_onestep import ALPHA, PS
        N = u4(self.N); self.diag(0, 0, 'X'); self('os_overlap_change', self.nu, N, 'up', 'xrow', 'xblk', 'posY', 'X', 'SC', 'T'); self.apply('S', 'X', 'SX'); self('os_moved_blocks', self.nx, N, 'xblk', 'orow', 'oblk', 'posY', 'C', 'X', 'SC', 'SX', 'Zm', 'T', 'qb'); self('os_charges', self.N, 'arow', 'ablk', 'qb', 'qz', 'dq1'); self('os_potential_add', self.N, 'gam', 'dq1', f4(ALPHA * PS), 'v'); self('os_atom_order', self.nx, 'ablk', 'C', 'Xa'); self.hc()
    def eval_forces(self): self.forces(); self.contract(); self.adapt_cf() if self.adapt else None; return self
    def contract(self):
        """Forces from D / 2, W, charges and potentials on the device."""
        N, u = u4(self.N), u4; up = lambda n, w=32: -(-n // w) * w; self.item('ol_gamma_force', self.N, 'xyz', 'species', 'gtab', 'dq', 'gf'); self.run('hs_contract', (up(self.np_), 1), (32, 1), u(self.np_), 'pairs', 'pairs_k', 'xyz', 'species', 'norb', u(4), 'meta', 'parm', 'ctrl', u(self.T['nc']), self.tap, 'D', 'W', 'v', 'pf', u(0), u(0), u(0)); self.run('rep_eval', (up(self.nr), 1), (32, 1), u(self.nr), 'rpairs', 'xyz', 'species', u(4), 'roff', u(self.T['mi']), 'rec', 'pfr', 'per', u(0)); self.run('force_gather', (up(self.N), 1), (32, 1), N, 'fp', 'fl', 'pf', 'gp', 'gl', 'pfr', 'gf', 'fn', 'fs', 'fr', 'fd', 'ft', u(self.np_), u(self.nr))
    def F(self): return self.get('ft', (self.N, 4))[:, :3].astype(float)
    def exact(self):
        """Forces and energy [eV] with exact electrons at the present geometry: D, W of the f64 diagonalization through the same kernels."""
        s = self.sn.set(self.get('H0', (self.nb, 16)), self.get('S', (self.nb, 16)), self.get('gam', (self.N, self.N))); C = s.exact(); C4 = np.zeros((4 * s.N, s.m)); C4[s.phys] = C; e = s.e; bl = lambda M: M.reshape(s.N, 4, s.N, 4).transpose(0, 2, 1, 3)[s.brow, s.ci].reshape(-1, 16).astype(f4); dq = s.q - s.q0; b = self.b; cp = lambda k, v: cl.enqueue_copy(self.q, b[k], np.ascontiguousarray(v.astype(f4)))
        cp('D', bl(C4 @ C4.T)); cp('W', bl(2 * (C4 * e) @ C4.T)); cp('dq', dq); cp('v', s.gam @ dq); self.contract(); return self.F(), 2 * np.vdot(C, s.H0 @ C) + 0.5 * dq @ s.gam @ dq + float(self.get('per', max(self.nr, 1)).astype(float).sum())
    def total(self): D = 2 * self.get('D', (self.nb, 16)).astype(float); dq = self.get('dq', self.N).astype(float); return (D * self.get('H0', (self.nb, 16))).sum() + 0.5 * dq @ self.get('gam', (self.N, self.N)).astype(float) @ dq + float(self.get('per', max(self.nr, 1)).astype(float).sum())
    def full(self): X = self.get('C', (self.nx, 4, 4)); f = np.zeros((self.G, self.N, 4, 4)); f[self.kx] = X; c = f.transpose(1, 2, 0, 3).reshape(4 * self.N, -1)[:, self.orb]; o = np.empty_like(c); o[:, self.idx] = c; return o



class LMO2(LMO):
    """Two combined products (H C and S C in one kernel) per geometry instead of seven single ones: charges are extrapolated like the orbitals, H is built once from them, no charge prediction, no inverse overlap (E44).
    The forces use the charges of the final orbitals and are exactly those of LMO: H C changes with the charges only through S C (ol_project_shift).
    cf: part of (q - n) taken over into the history (1 / (1 + charge response)). Start value, see adapt; order: 1 = density with 1 + R, 2 = 1 + R + R R; shove: extra pushes after the move (one S C each)"""
    cf, order, shove = 0.6, 1, 1                                         # without the push after the move long runs fail (E44)
    pull, tail = 0.01, 0.35                                              # stable settings (E45, E46); 0, 0 and jump = False give the flow of E44
    def restart(self, x):
        if not hasattr(self, 'kx0'):
            nrm = lambda k: np.sqrt((self.sn_blocks(k)**2).sum((1, 2))); C4 = np.sqrt((self.C0**2).sum(1)); self.kx0, self.cn0, self.b_col = self.kx, C4, self.sn.ci; self.bn0 = np.zeros((2, self.N, self.N), f4); br, cb = self.brow_h, self.sn.ci; self.bn0[0][br, cb], self.bn0[1][br, cb] = nrm('S'), nrm('H0'); self.kxhome = np.zeros((self.G, self.N), bool); home = np.empty((self.sn.m, 2), int); home[:] = self.sn.home; g = np.empty(self.sn.m, int); [g.__setitem__(np.array(o), i) for i, o in enumerate(self.gr)]; self.kxhome[g, home[:, 0]] = self.kxhome[g, home[:, 1]] = True
        elif self.skin and (self.kx is not self.kx0 or not self.complete(x)): self.rebuild(x, first=True)
        self.cfa, self.rho = self.cf, None; self.fresh = False; self.pauli, self.pre, self.good = 2, 0, True; super().restart(x); self.charges(); [cl.enqueue_copy(self.q, self.b[k], self.b['dq']) for k in ('nq', 'qs')]
    leave = 0.25                                                        # an atom leaves the support of an orbital below leave * eps
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        if self.start == 'lewis': self.cold_start()
    COLD = dict(grow=(1, 2, 3, 5, 8), steps=10, net_from=4, res_net=1.5, push=6, shove=3, all=True)                 # with the network trained near the solution (E49)
    COLD_NET = dict(COLD, net_from=1, res_net=np.inf, least=5, stop=0.02)                                             # with weights trained on cold starts (E50, train_cold.py)
    cold_net = os.environ.get('LMO_COLD')                                # file of these weights; None: E49
    def load_net(self, fn=None): [cl.enqueue_copy(self.q, self.b[k.replace('.', '_')], np.ascontiguousarray(v)) for k, v in weights(fn).items()]
    def cold_start(self, look=None, **o):
        """Orbitals of the first geometry from Lewis orbitals, no diagonalization (E49). push: pushes that make them orthogonal; the steps in `grow` start with new supports from the residual (rebuild); shove: pushes before every step (with one only, ribbons fail); before step net_from, and while the largest residual block of the last step is above res_net [eV], the 14 numbers, then the network (it was trained near the solution and overshoots on large residuals).
        Afterwards supports are trimmed to eps, orbitals with similar supports form new groups, and these orbitals are the reference of the pull and the start of restart(). look(k): called after every step."""
        self.q.finish(); t0, r0 = time.perf_counter(), self.tre; o = {**(self.COLD_NET if self.cold_net else self.COLD), **o}; self.load_net(self.cold_net) if self.cold_net else None; self.res = []; x = self.x; cp = lambda a, b: cl.enqueue_copy(self.q, self.b[a], self.b[b]); keep = self.net, self.adapt, self.leave, self.shove; self.net, self.adapt, self.shove, self.shove_all = False, 0.0, o['shove'], o['all']
        for _ in range(o['push']): self.overlap(0); self.push()
        self.overlap(0); self.charges(); cp('nq', 'dq'); cp('qs', 'dq'); self.good = True; self.forces()
        for k in range(1, o['steps'] + 1):
            self.ncold = k; on = keep[0] and k >= o['net_from'] and (self.net or np.sqrt((self.get('Res', (self.nx, 16))**2).sum(1).max()) < o['res_net']); switch = on and not self.net; self.net = on
            if k in o['grow']: self.rebuild(x)
            if k in o['grow'] or switch: self.new, self.it = True, 0; cp('nq', 'qs')
            self.estep()
            self.eval_forces()                                          # new charges for the next step; residual of the next rebuild
            if look: look(k)
            if self.cold_net: self.res.append(float(np.sqrt((self.get('Res', (self.nx, 16))**2).sum(1).max())))      # largest block of the residual before this step [eV]
            if self.cold_net and k >= o['least'] and self.res[-1] < o['stop']: break
        self.load_net() if self.cold_net else None; self.net, self.adapt, _, self.shove = keep; self.shove_all = False; self.leave = 1.0; self.rebuild(x); self.leave = keep[2]; nrm = lambda M: np.sqrt((M**2).sum((1, 2))); self.bn0 = np.zeros((2, self.N, self.N), f4); self.geometry(); self.regroup()
        for i, k in enumerate(('S', 'H0')): self.bn0[i][self.brow_h, self.b_col] = nrm(self.get(k, (self.nb, 4, 4)))
        self.restart(x); self.q.finish(); self.tcold, self.tlist = time.perf_counter() - t0, self.tre - r0; return self
    def regroup(self):
        """Groups of four orbitals with similar supports from the present orbitals; they become the start of restart()."""
        N, G, m = self.N, self.G, len(self.orb); B = np.zeros((G, N, 4, 4), f4); B[self.kx] = self.get('C', (self.nx, 4, 4)); X = np.empty((m, N, 4), f4); X[self.idx] = B.transpose(0, 3, 1, 2).reshape(4 * G, N, 4)[self.orb]                # [orbital, atom, ao]
        ii = np.arange(N); e = np.empty(m); e[self.idx] = self.eorb.reshape(-1)[self.orb];             # energies from the last rebuild: A itself is still in the order of the old pairs
        h = np.einsum('aii->ai', self.get('H', (self.nb, 4, 4))[self.pos[ii, ii]])
        keep = (2 * X**2 * np.maximum(h[None] - e[:, None, None], 2.0)).sum(2) > self.eps; home = self.sn.home; keep[np.arange(m), home[:, 0]] = keep[np.arange(m), home[:, 1]] = True
        self.gr = group(keep.T); assert len(self.gr) == G; self.orb = np.array([4 * i + j for i, o in enumerate(self.gr) for j in range(len(o))]); self.idx = np.concatenate(self.gr); self.put('nog', np.array([len(o) for o in self.gr], u4))
        W = np.zeros((4 * G, N, 4), f4); W[self.orb] = (X * keep[:, :, None])[self.idx]; self.kx0 = np.array([keep[o].any(0) for o in self.gr]); self.C0 = np.ascontiguousarray(W.reshape(G, 4, N, 4).transpose(0, 2, 3, 1)[self.kx0]); self.cn0 = np.sqrt((self.C0**2).sum(1)); self.kxhome = np.array([[False] * N] * G)
        for i, o in enumerate(self.gr): self.kxhome[i, home[o].ravel()] = True
    shove_all = False                                                    # pushes also before the later steps at a geometry (cold start)
    nre, tre, fresh = 0, 0.0, False                                      # rebuilds of lists and supports so far, time spent on them [s]; fresh: H C, S C, K belong to the present C
    WORK = dict(nx=dict(Xa=16, qb=1, hC=48, hF=48, Res=16, X=16, Rm=16, Lm=16, Gp=16, M=8, dm=4), ny=dict(SC=16, HC=16, U=16, SX=16, E=16), no={k: 16 for k in ('r', 'Zm', 'A', 'L', 'L2', 'T', 'T2', 'K', 'B')}, nb={k: 16 for k in ('H0', 'S', 'H', 'D', 'W')}, np_=dict(pf=8), nr=dict(pfr=4, per=1), npr=dict(gp10=10, Pm=32))
    def room(self, k, n):
        """Buffer k holds at least n bytes; grows with 25 % reserve."""
        if self.b[k].size < n: self.b[k] = cl.Buffer(self.q.context, cl.mem_flags.READ_WRITE, int(1.25 * n) // 64 * 64 + 64)
    def put(self, k, v): v = np.ascontiguousarray(v); self.room(k, max(v.nbytes, 4)); cl.enqueue_copy(self.q, self.b[k], v) if v.nbytes else None
    def rebuild(self, x, first=False):
        """New neighbour lists around x, new supports and orbital pairs from the present orbitals. Groups of orbitals stay. An atom enters the support of an orbital if the coefficient that the residual asks for, c = Res / (H_mm - e), would lower the energy by more than eps (it starts with c, also in the history); it leaves below leave * eps.
        first: supports and orbitals of the start instead (restart)."""
        t0 = time.perf_counter(); N, G = self.N, self.G; kx, ky = self.kx, self.ky; own = np.zeros((G, 4), bool); own.reshape(-1)[self.orb] = True
        if first: new, blk = self.kx0, None; bS, bH = self.bn0
        else:
            if not self.fresh: self('os_potential', N, 'gam', 'nq', 'v'); self('os_hamiltonian', self.nb, 'brow', 'col', 'H0', 'S', 'v', 'H'); self.forces()
            self('os_residual', self.ny, u4(N), 'yblk', 'orow', 'oblk', 'posY', 'HC', 'SC', 'r', 'K', 'E'); E, H, S, A = self.get('E', (self.ny, 4, 4)), self.get('H', (self.nb, 4, 4)), self.get('S', (self.nb, 4, 4)), self.get('A', (self.no, 4, 4)); C, Cr, hi = self.get('C', (self.nx, 4, 4)), self.get('Cref', (self.nx, 4, 4)), self.get('hist', (5, self.nx, 4, 4))
            if not (np.isfinite(C).all() and np.isfinite(E).all()): raise FloatingPointError(f'rebuild of the lists after {self.nre} earlier ones: orbitals or residual not finite, the run had failed before')
            ii = np.arange(N); g = np.arange(G); po = np.zeros((G, G), int); po[self.ko] = np.arange(self.no); e = np.einsum('gii->gi', A[po[g, g]]); h = np.einsum('aii->ai', H[self.pos[ii, ii]]); self.eorb = e; de = lambda k: (lambda gg, aa: np.maximum(h[aa][:, :, None] - e[gg][:, None, :], 2.0))(*np.nonzero(k)); phys = (np.arange(4) < np.where(self.z == 0, 1, 4)[:, None])
            X = -E / de(ky) * phys[np.nonzero(ky)[1]][:, :, None] * own[np.nonzero(ky)[0]][:, None, :]; ly, lx = np.zeros((G, N)), np.zeros((G, N)); ly[ky] = (2 * X**2 * de(ky)).sum(1).max(1); lx[kx] = (2 * C**2 * de(kx)).sum(1).max(1)
            new = (kx & (lx > self.eps * self.leave)) | (ky & ~kx & (ly > self.eps)) | self.kxhome; full = np.zeros((G, N, 4, 4), f4); full[ky] = X
            def carry(B): f = full.copy(); f[kx] = B; return f[new]
            blk = dict(C=carry(C), Cref=carry(Cr), hist=np.array([carry(B) for B in hi])); nrm = lambda M: np.sqrt((M**2).sum((1, 2))); bS, bH = np.zeros((2, N, N), f4); br, cb = self.brow_h, self.b_col; bS[br, cb], bH[br, cb] = nrm(S), nrm(H)
        I = self.lists([x]); rp, ci = I['row'], I['col']; self.b_col = ci; adj = np.zeros((N, N), f4); adj[self.brow_h, ci] = 1; cx = np.zeros((G, 4, N), f4); cx.transpose(0, 2, 1)[new] = np.sqrt((blk['C']**2).sum(1)) if blk else self.cn0
        c = cx.reshape(4 * G, N); v = (np.maximum(c @ bS @ c.T, c @ bH @ c.T / 10) > self.tol).reshape(G, 4, G, 4).any((1, 3)); f = new.astype(f4); ky = f @ adj > 0; ko = (f @ ky.T.astype(f4) > 0) & (v | v.T) | np.eye(G, dtype=bool); ky &= ko.astype(f4) @ f > 0; P, dmax = self.patterns(new, ky, ko, rp, ci)
        if dmax > self.dmax: raise RuntimeError(f'{dmax} neighbours of one atom, kernels compiled for {self.dmax}: build LMO2 with a larger dslack')
        for k, a in {**I, **P}.items(): self.put(k, a)
        for cnt, d in self.WORK.items(): [self.room(k, 4 * w * max(getattr(self, cnt), 1)) for k, w in d.items()]
        if first: self.room('hist', 320 * self.nx); self.put('Cref', self.C0)
        else: [self.put(k, a) for k, a in blk.items()]
        cl.enqueue_fill_buffer(self.q, self.b['dm'], f4(1), 0, self.b['dm'].size); self.sn.brow, self.sn.ci = self.brow_h, ci.astype(int); self.room('C', 64 * self.nx); self.k = {}; self.q.finish(); self.nre += 1; self.tre += time.perf_counter() - t0
    def pair(self): self('os_atom_order', self.nx, 'ablk', 'C', 'Xa'); self.run('ol_apply2', (self.njob * 32,), (32,), u4(self.G), 'job', 'ywork', 'posA', 'row', 'col', 'H', 'S', 'Xa', 'HC', 'SC')
    def sn_blocks(self, k): return self.get(k, (self.nb, 4, 4))
    def move(self, x):
        if self.skin and not self.complete(x): self.rebuild(x)
        self.fresh = False; super().move(x); self.good = self.five and self.used > self.last_used; self.last_used = self.used; self.item('ol_charge_start', self.N, u4(self.slot), np.int32(self.good), 'qs', 'qh', 'nq')
    adapt, cfa, rho, CFR = 0.1, None, None, (0.2, 0.6)                     # adapt > 0: cf follows the correlation c of (q - n) at successive geometries, cf <- cf (1 + adapt c): a sign that alternates means too much, one that stays too little (E48)
    def adapt_cf(self):
        r = (self.get('dq', self.N) - self.get('nq', self.N)).astype(float); o, self.rho = self.rho, r if self.good else None
        if o is not None and self.good: c = r @ o / max(np.sqrt((r @ r) * (o @ o)), 1e-30); self.cfa = float(np.clip(self.cfa * (1 + self.adapt * c), *self.CFR))
    last_used = 0; damp = False                                          # damp: shorten steps that keep reversing, per orbital and atom (first step of a geometry only)
    def push(self): self.item('ol_mix', self.nx, u4(self.N), 'xblk', 'orow', 'oblk', 'posX', 'Res', 'B', np.int32(0), 'C', 'r', 'Rm', 'Lm'); self.item('ol_push', self.nx, 'Lm', 'C')
    jump = True                                                          # geometries that the five frames do not predict: charges from the orbitals and predicted change (step of E42) instead of the last charges (E46)
    def jump_step(self):
        from sparse_onestep import ALPHA, PS
        for _ in range(self.shove): self.overlap(0); self.push()
        self.pauli = 3; self.overlap(0); self.charges(); self.hc(); self.residual()
        if self.net: self.prepare()
        self.new = False; self.update(np.int32(self.net), True); self.pauli = 2; self.item('ol_charge_sum', self.N, 'dq', 'dq1', f4(ALPHA * PS), 'nq')
    def estep(self):
        N, net = u4(self.N), np.int32(self.net)
        if self.new and self.jump and not self.good: return self.jump_step()
        if not self.new:
            for _ in range(self.shove if self.shove_all else 0): self.overlap(0); self.push()
            self.apply('S', 'C', 'SC'); self('os_project', self.nu, N, 'up', 'xrow', 'xblk', 'posY', 'C', 'SC', 'r', np.int32(1), 'nog'); self('os_charge_blocks', self.nx, N, 'xblk', 'orow', 'oblk', 'posY', 'C', 'SC', 'r', 'qb'); self('os_charges', self.N, 'arow', 'ablk', 'qb', 'q0', 'dq'); self('os_potential', self.N, 'gam', 'nq', 'v'); self.item('ol_charge_next', self.N, 'gam', 'dq', 'nq', f4(self.cf), 'qs', 'dv', 'v'); cl.enqueue_copy(self.q, self.b['nq'], self.b['qs'])
        else:
            for _ in range(self.shove): self.overlap(0); self.push()
        self('os_potential', self.N, 'gam', 'nq', 'v'); self('os_hamiltonian', self.nb, 'brow', 'col', 'H0', 'S', 'v', 'H'); self.pair(); self.item('ol_project2', self.nu, N, 'up', 'xrow', 'xblk', 'posY', 'C', 'HC', 'SC', 'nog', 'A', 'r')
        self.mul('r', 'A', 'A', 'L'); self.lin(2, 'L', -1, 'A', 'K', 1); self('os_residual', self.nx, N, 'xblk', 'orow', 'oblk', 'posY', 'HC', 'SC', 'r', 'K', 'Res')
        if self.net and (self.new or self.shove_all): self.prepare('nq')
        self.new = False; self.update(net)
    def forces(self):
        N = u4(self.N); self.pair(); self('os_project', self.nu, N, 'up', 'xrow', 'xblk', 'posY', 'C', 'SC', 'r', np.int32(1), 'nog'); Z = 'r'; self.fresh = True
        if self.order == 2: Z = 'Zm'; self.mul('r', 'r', 'r', 'Zm')
        self('os_charge_blocks', self.nx, N, 'xblk', 'orow', 'oblk', 'posY', 'C', 'SC', Z, 'qb'); self('os_charges', self.N, 'arow', 'ablk', 'qb', 'q0', 'dq'); self.item('ol_charge_next', self.N, 'gam', 'dq', 'nq', f4(round(self.cfa, 2)), 'qs', 'dv', 'v')
        self.item('ol_project_shift', self.nu, N, 'up', 'xrow', 'xblk', 'posY', 'C', 'HC', 'SC', 'dv', 'A')
        if self.order == 2: self.mul(Z, 'A', 'A', 'L'); self.mul('L', Z, 'L', 'K')
        else: self.mul('r', 'A', 'A', 'L'); self.lin(2, 'L', -1, 'A', 'K', 1)
        self('os_right', self.ny, N, 'yblk', 'orow', 'oblk', 'posX', 'C', Z, f4(1), 'U'); self('os_right', self.ny, N, 'yblk', 'orow', 'oblk', 'posX', 'C', 'K', f4(0), 'E'); self('os_density', self.nb, N, 'brow', 'col', 'arow', 'ablk', 'posY', 'C', 'U', 'E', 'D', 'W')


def context(): c = cl.Context([p for p in cl.get_platforms() if 'NVIDIA' in p.name][0].get_devices()); return c, cl.CommandQueue(c)
rms = lambda d: float(np.sqrt((d**2).sum(1).mean()))


def check(name):
    ctx, q = context(); m = molecule(name); rng = np.random.default_rng(1); x0 = m['x']; x1 = x0 + 0.03 * rng.normal(size=x0.shape); s = LMO(ctx, q, m, [x0, x1]); s.nz0 = s.nz1 = s.nzf = 4; s.move(x1); C = s.full(); H0, S, gm = s.get('H0', (s.nb, 16)), s.get('S', (s.nb, 16)), s.get('gam', (s.N, s.N)); s.estep(); C1 = s.full(); s.eval_forces(); F1 = s.F(); E1 = s.total(); Fx, Ex = s.exact(); s.net = False; s.restart(x0); s.move(x1); s.estep(); C14 = s.full()
    import torch, torch_dftb as D, lo_torch as L, stencil as St
    from stability_test import load; from screen_test import Screen; from screen_cheap import MODEL; from relax_test import Repulsion
    f8, dev = torch.float64, 'cuda'; T = lambda v: torch.tensor(v, dtype=f8, device=dev); sk = D.SKTables(dev, f8); z = torch.tensor(m['z'], device=dev)[None]; b0, b = D.Batch(sk, z, T(x0)[None]), D.Batch(sk, z, T(x1)[None]); n = s.N; bl = lambda M: M[0].cpu().numpy().reshape(n, 4, n, 4).transpose(0, 2, 1, 3)[s.sn.brow, s.sn.ci].reshape(-1, 16); ph = s.sn.phys.reshape(n, 4); on = (ph[s.sn.brow][:, :, None] & ph[s.sn.ci][:, None]).reshape(-1, 16)
    print(f'{name}, {n} atoms. Largest differences OpenCL f32 - PyTorch f64: H0 {abs((bl(b.H0) - H0) * on).max():.1e} eV, S {abs((bl(b.S) - S) * on).max():.1e}, gamma {abs(b.gam[0].cpu().numpy() - gm).max():.1e} eV')
    g = np.empty(s.sn.m, int); [g.__setitem__(np.array(o), i) for i, o in enumerate(s.gr)]; mask = T(np.repeat(s.kx[g].T, 4, axis=0) * s.sn.phys[:, None] * 1.0)[None]; C0 = np.zeros((4 * n, s.sn.m)); C0[s.sn.phys] = s.Cstart * s.keep[s.sn.at]; Ct = L.rotate(T(C0)[None], L.local_rotation(b0.x, b.x, b0.real, b0.r)); print(f'  turned orbitals {abs(Ct[0].cpu().numpy() - C).max():.1e}'); occ = torch.ones(1, s.sn.m, dtype=f8, device=dev); base, M = load(*MODEL); kw = dict(St.SOLVER[1], zexact=True, orth=0.3, dead=0.1); rep = Repulsion(); y = T(x1).requires_grad_(True); Fr = -torch.autograd.grad(rep(z[0], y), y)[0]
    with torch.no_grad(): A = L.run(b, Ct * mask, mask, occ, Screen(M, 'scalar', 0.341, pred=base, ps=1.3), 1, exact=False, **kw)[0][-1]; A14 = L.run(b, Ct * mask, mask, occ, Screen(base, 'scalar', 0.341, pred=base, ps=1.3), 1, exact=False, **kw)[0][-1]
    Ft = (L.forces(sk, z, b.x, A, occ)[0] + Fr).cpu().numpy(); Cx, E = b.exact(tol=1e-9); Fe = (L.forces(sk, z, b.x, Cx, occ)[0] + Fr).cpu().numpy(); step = float((A - Ct * mask).abs().max())
    print(f'  change of C by one step {step:.1e}; difference: learned {abs(A[0].cpu().numpy() - C1).max():.1e}, 14 numbers {abs(A14[0].cpu().numpy() - C14).max():.1e}\n  force difference [eV/Å]: exact electrons {rms(Fe - Fx):.1e}, after one learned step {rms(Ft - F1):.1e};  electronic force error of that step: PyTorch {rms(Ft - Fe):.5f}, OpenCL {rms(F1 - Fx):.5f}; energy above exact [meV/atom] {(E1 - Ex) / n * 1e3:.4f}')


def timing(name):
    ctx, q = context(); m = molecule(name); rng = np.random.default_rng(1); xs = [m['x'] + 0.004 * k * rng.normal(size=m['x'].shape) for k in range(2)]; s = LMO(ctx, q, m, xs); out = []
    def geo(n, f=True):
        s.move(xs[geo.k % 2]); geo.k += 1; [s.estep() for _ in range(n)]; s.eval_forces() if f else None
    geo.k = 1; T = lambda f, n=12: min((q.finish(), t := time.perf_counter(), f(), q.finish(), time.perf_counter() - t)[-1] for _ in range(n)) * 1e3
    t0 = time.time()
    while time.time() - t0 < 1.5: geo(1); q.finish()                   # the GPU raises its clock only under load
    print(f'{name}: {s.N} atoms, {s.sn.m} orbitals, {s.keep.sum(0).mean():.0f} atoms per orbital, pairs {s.ko.mean() * 100:.0f} %, {s.bytes / 2**20:.0f} MB, gap {s.sn.gap:.2f} eV'); t1, t2, t3, t5 = [T(lambda: geo(n)) for n in (1, 2, 3, 5)]; s.net = False; u1 = T(lambda: geo(1)); s.net = True
    print(f'   whole geometry incl. H, S, forces [ms]: learned, 1, 2, 3, 5 steps {t1:.2f}, {t2:.2f}, {t3:.2f}, {t5:.2f}; 14 numbers, 1 step {u1:.2f}'); pq = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE); s.q = pq; s.prof = []; geo(1); pq.finish(); tot = {}
    for kn, ev in s.prof: tot[kn] = tot.get(kn, 0) + (ev.profile.end - ev.profile.start) * 1e-6
    print('   by kernel [ms]: ' + ', '.join(f'{a} {b:.2f}' for a, b in sorted(tot.items(), key=lambda x: -x[1]) if b > 0.02) + f'; sum {sum(tot.values()):.2f}, {len(s.prof)} launches', flush=True)


if __name__ == '__main__': [dict(check=check, time=timing)[sys.argv[1]](a) for a in sys.argv[2:]]
