#!/usr/bin/env python3
"""The ONE step per geometry in sparse f32 OpenCL kernels (omm_sparse.cl): overlapping orbitals, carried inverse overlap, scalar charge screening, 14 numbers. Compared with the same formula in f64 (small systems) and with a dense step in the kernels of our shadow method.
Per geometry: step() (S C, Z, charges, H C, prediction, screened H C, update) and forces() (new S C, Z, charges, H C, D and W); H0, S, gamma and the force contraction are not included, they are the same for all methods.
Run: python3 sparse_onestep.py <system> [eps eV] [pair tolerance]"""
import sys
import numpy as np, pyopencl as cl
import learned_guess as G
from sparse_step import Sparse, Dense, prepared, clock, ROOT, f4
ALPHA, PS = 0.341, 1.3


class OneStep(Sparse):
    def __init__(self, ctx, q, *a, **kw):
        super().__init__(ctx, q, *a, **kw); W = lambda n: cl.Buffer(ctx, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR, hostbuf=np.zeros((n, 16), f4)); self.b.update(Res=W(self.nx), X=W(self.nx), SX=W(self.ny), E=W(self.ny), T=W(self.no), T2=W(self.no), K=W(self.no), qz=cl.Buffer(ctx, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR, hostbuf=np.zeros(self.N, f4)), dq1=cl.Buffer(ctx, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR, hostbuf=np.zeros(self.N, f4)))
    def mul(self, P, Q, B, C): self('os_multiply', self.no, np.uint32(self.G), 'oblk', 'orow', 'posO', P, Q, B, C)
    def lin(self, a, P, b, Q, out, sym=0): self('os_lin', self.no, 'mir', f4(a), P, f4(b), Q, np.int32(sym), out)
    def __call__(self, kn, cnt, *args):                             # float arguments must be part of the key of the cached kernel
        return super().__call__(kn, cnt, *args) if not any(isinstance(a, np.floating) for a in args) else self.floats(kn, cnt, *args)
    def floats(self, kn, cnt, *args):
        key = (kn,) + tuple(a if isinstance(a, str) else float(a) for a in args if isinstance(a, (str, np.integer, np.floating)))
        if key not in self.k: k = cl.Kernel(self.p, kn); k.set_args(np.uint32(cnt), *[self.b[a] if isinstance(a, str) else a for a in args]); self.k[key] = k
        ev = cl.enqueue_nd_range_kernel(self.q, self.k[key], (-(-cnt // 64) * 64,), (64,))
        if self.prof is not None: self.prof.append((kn, ev))
    def apply(self, V, X, Y): self('os_atom_order', self.nx, 'ablk', X, 'Xa'); self('os_apply', self.njob, np.uint32(self.G), 'job', 'ywork', 'posA', 'row', 'col', V, 'Xa', Y)
    def inverse(self): self.lin(1, 'r', -1, 'Zm', 'T'); self.mul('r', 'Zm', 'T', 'L'); self.lin(1, 'Zm', 1, 'L', 'T'); self.mul('Zm', 'L', 'T', 'T2'); self.lin(1, 'T2', 0, 'T2', 'Zm', 1)       # D = 1 - O Z = r - Zm + r Zm;  Zm <- Zm + D + Zm D
    def sandwich(self, A, K): self.mul('Zm', A, A, 'L'); self.mul('L', 'Zm', 'L', K)                                                                                                       # K = Z A Z
    def overlap(self, nz=1): self.apply('S', 'C', 'SC'); self('os_project', self.nu, np.uint32(self.N), 'up', 'xrow', 'xblk', 'posY', 'C', 'SC', 'r', np.int32(1), 'nog'); [self.inverse() for _ in range(nz)]
    def hc(self): self('os_hamiltonian', self.nb, 'brow', 'col', 'H0', 'S', 'v', 'H'); self('os_apply', self.njob, np.uint32(self.G), 'job', 'ywork', 'posA', 'row', 'col', 'H', 'Xa', 'HC'); self('os_project', self.nu, np.uint32(self.N), 'up', 'xrow', 'xblk', 'posY', 'C', 'HC', 'A', np.int32(0), 'nog')
    def charges(self): N = np.uint32(self.N); self('os_charge_blocks', self.nx, N, 'xblk', 'orow', 'oblk', 'posY', 'C', 'SC', 'Zm', 'qb'); self('os_charges', self.N, 'arow', 'ablk', 'qb', 'q0', 'dq'); self('os_potential', self.N, 'gam', 'dq', 'v')
    def residual(self): self.sandwich('A', 'K'); self('os_residual', self.nx, np.uint32(self.N), 'xblk', 'orow', 'oblk', 'posY', 'HC', 'SC', 'Zm', 'K', 'Res')
    def diag(self, w, n, X): self('os_diag_step', self.nx, np.uint32(self.G), 'xblk', 'posO', 'C', 'r', 'A', 'Res', 'th', self.en, f4(w), f4(n), X)
    def step(self, screen=True):
        N = np.uint32(self.N); self.overlap(); self.charges(); self.hc(); self.residual()
        if screen:
            self.diag(0, 0, 'X'); self('os_overlap_change', self.nu, N, 'up', 'xrow', 'xblk', 'posY', 'X', 'SC', 'T'); self.sandwich('T', 'T2') if not self.cheap else None; self.apply('S', 'X', 'SX'); self('os_moved_blocks', self.nx, N, 'xblk', 'orow', 'oblk', 'posY', 'C', 'X', 'SC', 'SX', 'Zm', 'T' if self.cheap else 'T2', 'qb'); self('os_charges', self.N, 'arow', 'ablk', 'qb', 'qz', 'dq1')
            self('os_potential_add', self.N, 'gam', 'dq1', f4(ALPHA * PS), 'v'); self('os_atom_order', self.nx, 'ablk', 'C', 'Xa'); self.hc(); self.residual()
        self.diag(1, 1, 'C')
    nzf, cheap = 2, True                                            # Newton steps for Z before the forces (energy and forces are linear in its error); cheap: Z dO Z ~ dO in the charge prediction
    def forces(self):
        N = np.uint32(self.N); self.overlap(self.nzf); self.charges(); self.hc(); self.sandwich('A', 'K'); self('os_right', self.ny, N, 'yblk', 'orow', 'oblk', 'posX', 'C', 'Zm', f4(1), 'U'); self('os_right', self.ny, N, 'yblk', 'orow', 'oblk', 'posX', 'C', 'K', f4(0), 'E'); self('os_density', self.nb, N, 'brow', 'col', 'arow', 'ablk', 'posY', 'C', 'U', 'E', 'D', 'W')
    def start(self):
        cl.enqueue_copy(self.q, self.b['C'], self.C0); cl.enqueue_copy(self.q, self.b['Zm'], np.zeros((self.no, 16), f4)); self.overlap(); [self.inverse() for _ in range(4)]


def reference(sn, C, mask, theta, n):
    """n steps in f64, dense, exact inverse; energies after 0..n steps."""
    out = []; at = lambda x: np.bincount(sn.at, x, sn.N)
    for k in range(n + 1):
        SC = sn.S @ C; O = C.T @ SC; Z = np.linalg.inv(O); q = at(2 * ((C @ Z) * SC).sum(1)); dq = q - sn.q0; H = sn.hscc(q); out.append(2 * np.vdot(C @ Z, sn.H0 @ C) + 0.5 * dq @ sn.gam @ dq)
        if k == n: return out, C
        res = lambda H: (lambda HC: ((HC - SC @ (Z @ (C.T @ HC))) @ Z, np.diag(C.T @ HC)))(H @ C); th = np.array([[theta.get((p, sn.sym[a], 's' if c < 0 else 'p'), 0.0) for p in (0, 1)] for a, c in zip(sn.at, sn.ax)]); M = lambda e: np.maximum(th[:, :1] + th[:, 1:] * (e - G.E0) / G.EW, 0.01)
        R, e = res(H); X = -M(e) * R * mask; X = X - C @ (Z @ (SC.T @ X)); d = at(2 * ((X @ Z) * SC + (C @ Z) * (sn.S @ X)).sum(1)); R, e = res(sn.hscc(q + ALPHA * PS * d)); C = C + mask * (-M(e) * R + 0.5 * C * (1 - np.diag(O)))


if __name__ == '__main__':
    name = sys.argv[1]; eps = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-4; tol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-4; theta = np.load(f'{ROOT}/theta_1e-04.npy', allow_pickle=True).item(); s, d = prepared(name); keep = d['loss'] > eps
    for k in (0, 1): keep[s.home[:, k], np.arange(s.m)] = True
    ctx = cl.Context([p for p in cl.get_platforms() if 'NVIDIA' in p.name][0].get_devices()); q = cl.CommandQueue(ctx); sp = OneStep(ctx, q, s, d['C'], keep, theta, tol); dE = lambda E: (E - float(d['Eref'])) / s.N * 1e3; k = keep.sum(0)
    print(f'{name}: {s.N} atoms, {s.m} orbitals, {k.mean():.0f} atoms per orbital, {sp.kx.sum() / sp.G:.0f} per group, pairs {sp.ko.mean() * 100:.0f} %, {sp.bytes / 2**20:.0f} MB')
    def energies(n):
        o = []
        sp.start()
        for i in range(n + 1): sp.forces(); o.append(dE(sp.energy(s))); sp.step() if i < n else None       # forces() after every step, as in a relaxation
        return o
    for sp.nzf, sp.cheap in ((1, False), (2, False), (2, True), (3, True)): print(f'   GPU f32, {sp.nzf} Newton for the forces, {"cheap" if sp.cheap else "full "} prediction: error after 0..5 steps [meV/atom] ' + ' '.join(f'{x:.4f}' for x in energies(5)))
    sp.nzf, sp.cheap = 2, True
    if s.n < 1200:
        g = np.empty(s.m, int); [g.__setitem__(np.array(o), i) for i, o in enumerate(sp.gr)]; mask = sp.kx[g].T[s.at] * 1.0; r, C = reference(s, d['C'].astype(float) * keep[s.at], mask, theta, 5); print('   f64:     error after 0..5 steps            ' + ' '.join(f'{dE(x):.4f}' for x in r))
    sp.start(); old = Sparse(ctx, q, s, d['C'], keep, theta, tol); ts, tn, tf, to, tq = clock(q, sp.step), clock(q, lambda: sp.step(False)), clock(q, sp.forces), clock(q, old.step), clock(q, old.finish)
    del old; de = Dense(ctx, q, s, d['C']); td, tg = clock(q, de.step), clock(q, de.finish)
    print(f'   time [ms]: step {ts:.2f} (without screening {tn:.2f}), density + W {tf:.2f}, per geometry {ts + tf:.2f} | old 3 steps + density {3 * to + tq:.2f} | dense (shadow kernels) one step + density {td + tg:.2f} -> {(td + tg) / (ts + tf):.1f} x')
    sp.start(); pq = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE); sp.q = pq; sp.prof = []; sp.step(); sp.forces(); pq.finish(); tot = {}
    for kn, ev in sp.prof: tot[kn] = tot.get(kn, 0) + (ev.profile.end - ev.profile.start) * 1e-6
    print('   by kernel [ms]: ' + ', '.join(f'{a[3:]} {b:.2f}' for a, b in sorted(tot.items(), key=lambda x: -x[1])))
