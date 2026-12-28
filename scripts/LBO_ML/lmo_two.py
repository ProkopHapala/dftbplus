#!/usr/bin/env python3
"""Two-level step in OpenCL (E60, E61): short orbitals Q make a complete step inside their small supports; their change is added to the long orbitals C, which then make their step. One set of forces, from C.
Two LMO2 objects share geometry, H0, S, gamma and neighbour lists; the only new kernels are below. Q has its own groups of four orbitals (similar SHORT supports), so the change is passed column by column.
Settings follow the training (train_two.py, tt=0): pull 0.01, no jump step, fixed charge factor. Two differences, both needed for wide ribbons (E62): shorter steps on weak tails (0.35, without it runs end in NaN at 474 atoms) and NO pull of C towards Q (the learned g2 = 0.1 is a steady error where the short orbital is poor).
lean = 1: Q takes the charges and H of C (one H per geometry, no output charges of Q); lean = 2: also the pair part of the network of C (needs one shared network).
  python3 lmo_two.py export <name>        weights of two_<name>.pt for the engine"""
import os, sys
import numpy as np, pyopencl as cl
os.environ.setdefault('LMO_NET', 'multi_a_F_flat.pt'); os.environ.setdefault('LMO_THETA', 'theta_a_F.npy')
import lmo_cl as E
from lmo_cl import LMO2, ROOT, f4, u4
SOURCE = """
// C += g1 (Qnew - Qold) + g2 (Qnew - C) for the orbitals that have the atom in their short support. src: 4 * block + column of Q for each of the four orbitals of a block of C
#define NONE 0xFFFFFFFFu
__kernel void two_coarse(const uint cnt, __global const uint4* src, __global const float* Qn, __global const float* Qo, const float g1, const float g2, __global float* C) {
    const uint t = get_global_id(0); if (t >= cnt) return; const uint4 s = src[t]; const uint a[4] = {s.x, s.y, s.z, s.w};
    for (uint i = 0; i < 4; ++i) { if (a[i] == NONE) continue; const size_t b = 16 * (size_t)(a[i] >> 2) + (a[i] & 3);
        for (uint r = 0; r < 4; ++r) { const size_t k = 16 * (size_t)t + 4 * r + i; const float q = Qn[b + 4 * r]; C[k] += g1 * (q - Qo[b + 4 * r]) + g2 * (q - C[k]); } }
}
__kernel void two_charges(const uint cnt, __global const float* qn, __global const float* qo, const float g, __global float* n) { const uint t = get_global_id(0); if (t < cnt) n[t] += g * (qn[t] - qo[t]); }
"""
SHARED = ('xyz', 'xold', 'species', 'norb', 'onsite', 'row', 'col', 'brow', 'hdiag', 'pairs', 'pairs_k', 'rpairs', 'fp', 'fl', 'gp', 'gl', 'nrow', 'ncol', 'prs', 'prow', 'meta', 'parm', 'ctrl', 'roff', 'rec', 'Rot', 'H0', 'S', 'gam', 'gtab', 'q0')


def plain(s, adapt=0.0): s.adapt, s.tail, s.jump, s.depth, s.cf = adapt, 0.35, False, 0, 0.5; return s         # flow of the training


def export(name):
    """two_<name>.pt -> two_<name>_<C|Q>.npz (network), .npy (14 numbers), gate."""
    import torch; q = torch.load(f'{ROOT}/two_{name}.pt', map_location='cpu', weights_only=False); s = q['net']; el = ['H', 'C', 'N', 'O']
    for w in 'CQ':
        k = {a[2:]: v for a, v in s.items() if a[:2] == w + '.'}
        if not k: continue
        t = torch.load(f'{ROOT}/multi_net_{q["c"].get("init", "t_tail_8000")}.pt', map_location='cpu', weights_only=False)['t'].reshape(4, 4, 2);      # the 14 numbers are not trained by train_two.py (Fitted14 is no Module)
        np.savez(f'{ROOT}/two_{name}_{w}.npz', **{a: v.numpy().astype(f4) for a, v in k.items() if not a.startswith('base')}); np.save(f'{ROOT}/two_{name}_{w}.npy', {(p, e, l): float(t[i, j, p]) for i, e in enumerate(el) for l, j in (('s', 0), ('p', 1)) for p in (0, 1) if not (e == 'H' and l == 'p')})
    g = s.get('gate.g'); c = q['c']; info = dict(gate=[1., 0., 1.] if g is None or not int(c.get('gate', 0)) else [float(x) for x in g], core=float(c.get('core', 3e-3)), mode=c.get('mode', 'two'), sep=int(c.get('sep', 0)), lean=int(c.get('lean', 0))); np.save(f'{ROOT}/two_{name}_info.npy', info); print(name, info); return info


def use(name, w):
    if name: os.environ['LMO_NET'], os.environ['LMO_THETA'] = f'two_{name}_{w}.pt', f'two_{name}_{w}.npy'


class One(LMO2):
    """The single step (or n steps) with the weights of a training."""
    def __init__(self, ctx, q, m, xs, name=None, n=1, eps=1e-5, **k): use(name, 'C'); super().__init__(ctx, q, m, xs, eps=eps, push=(1., 0.), **k); plain(self); self.n, self.shove_all = n, n > 1
    def geo(self, x):
        self.move(x)
        for _ in range(self.n): self.estep()
        self.eval_forces()


class LMOTwo:
    def __init__(self, ctx, q, m, xs, name, eps=1e-5, core=None, lean=None, qtol=3e-4):
        i = np.load(f'{ROOT}/two_{name}_info.npy', allow_pickle=True).item(); self.g, self.lean = [f4(i['gate'][0]), f4(0), f4(i['gate'][2])], i['lean'] if lean is None else lean; core = core or i['core']; use(name, 'C'); self.C = C = LMO2(ctx, q, m, xs, eps=eps, push=(1., 0.)); use(name, 'Q' if i['sep'] else 'C'); self.Q = Q = LMO2(ctx, q, m, xs, eps=core, tol=qtol, push=(1., 0.)); plain(C), plain(Q)
        share = SHARED + (('nq', 'v', 'H') if self.lean else ()) + (('Pm', 'oan', 'Tb') if self.lean > 1 else ())
        for k in share: assert Q.b[k].size == C.b[k].size, k; Q.b[k] = C.b[k]
        Q.k = {}; Q.b['Qo'] = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, Q.b['C'].size); pos = np.full((Q.G, Q.N), -1); pos[Q.kx] = np.arange(Q.nx); at = np.empty((Q.sn.m, 2), int)
        for g, o in enumerate(Q.gr):
            for j, k in enumerate(o): at[k] = g, j
        src = np.full((C.nx, 4), 0xFFFFFFFF, u4); gg, aa = np.nonzero(C.kx)
        for b, (g, a) in enumerate(zip(gg, aa)):
            for j, k in enumerate(C.gr[g]): p = pos[at[k, 0], a]; src[b, j] = 4 * p + at[k, 1] if p >= 0 else 0xFFFFFFFF
        self.src = cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=src); p = cl.Program(ctx, SOURCE).build(); self.k1, self.k2 = cl.Kernel(p, 'two_coarse'), cl.Kernel(p, 'two_charges'); self.k1.set_args(u4(C.nx), self.src, Q.b['C'], Q.b['Qo'], self.g[0], self.g[1], C.b['C']); self.k2.set_args(u4(C.N), Q.b['qs'], Q.b['nq'], self.g[2], C.b['nq']); self.N = C.N; self.restart(xs[0])
    @property
    def q(self): return self.C.q
    @q.setter
    def q(self, v): self.C.q = self.Q.q = v
    @property
    def prof(self): return self.C.prof
    @prof.setter
    def prof(self, v): self.C.prof = self.Q.prof = v
    def restart(self, x): self.Q.restart(x); self.C.restart(x)
    def geo(self, x):
        C, Q = self.C, self.Q; N = u4(C.N); C.move(x)                    # turns C, new H0, S, gamma, predicted charges
        Q.xs = [Q.x] + Q.xs[:4]; Q.good = C.good; Q.slot = (Q.slot + 1) % 5; Q.x = x; Q.it, Q.new = 0, False; Q.item('ol_start', Q.nx, 'xblk', 'Rot', u4(Q.slot), np.int32(C.good), 'hist', 'C'); Q.item('ol_pull', Q.nx, 'xblk', 'Rot', f4(Q.pull), 'Cref', 'C')
        if not self.lean: Q.item('ol_charge_start', Q.N, u4(Q.slot), np.int32(C.good), 'qs', 'qh', 'nq')
        cl.enqueue_copy(Q.q, Q.b['Qo'], Q.b['C'])
        Q.overlap(0); Q.push(); Q('os_potential', Q.N, 'gam', 'nq', 'v'); Q('os_hamiltonian', Q.nb, 'brow', 'col', 'H0', 'S', 'v', 'H'); Q.pair(); Q.item('ol_project2', Q.nu, N, 'up', 'xrow', 'xblk', 'posY', 'C', 'HC', 'SC', 'nog', 'A', 'r'); Q.mul('r', 'A', 'A', 'L'); Q.lin(2, 'L', -1, 'A', 'K', 1); Q('os_residual', Q.nx, N, 'xblk', 'orow', 'oblk', 'posY', 'HC', 'SC', 'r', 'K', 'Res')
        if self.lean > 1: C.prepare('nq')
        else: Q.prepare('nq')
        Q.update(np.int32(1))
        if not self.lean: Q.apply('S', 'C', 'SC'); Q('os_project', Q.nu, N, 'up', 'xrow', 'xblk', 'posY', 'C', 'SC', 'r', np.int32(1), 'nog'); Q('os_charge_blocks', Q.nx, N, 'xblk', 'orow', 'oblk', 'posY', 'C', 'SC', 'r', 'qb'); Q('os_charges', Q.N, 'arow', 'ablk', 'qb', 'q0', 'dq'); Q.item('ol_charge_next', Q.N, 'gam', 'dq', 'nq', f4(Q.cf), 'qs', 'dv', 'v')
        up = lambda n: (-(-n // 64) * 64,)
        for nm, k, n in (('two_coarse', self.k1, C.nx),) + ((('two_charges', self.k2, C.N),) if not self.lean else ()):
            ev = cl.enqueue_nd_range_kernel(C.q, k, up(n), (64,))
            if C.prof is not None: C.prof.append((nm, ev))
        if self.lean:                                                    # H and the network of this geometry are there already
            C.new = False; [(C.overlap(0), C.push()) for _ in range(C.shove)]; C.pair(); C.item('ol_project2', C.nu, N, 'up', 'xrow', 'xblk', 'posY', 'C', 'HC', 'SC', 'nog', 'A', 'r'); C.mul('r', 'A', 'A', 'L'); C.lin(2, 'L', -1, 'A', 'K', 1); C('os_residual', C.nx, N, 'xblk', 'orow', 'oblk', 'posY', 'HC', 'SC', 'r', 'K', 'Res'); C.prepare('nq') if self.lean == 1 else None; C.update(np.int32(1))
        else: C.estep()
        C.eval_forces()
    def F(self): return self.C.F()


if __name__ == '__main__':
    for n in sys.argv[2:]: export(n)
