#!/usr/bin/env python3
"""Single learned step, second round of fast kernels: network, Coulomb loops, assembly and forces made parallel and fused (omm_net.cl) on top of the term lists of lmo_terms.py. Same equations, same results within f32 rounding.
What is new per geometry: the network costs a few vector products per lane instead of one long serial loop per atom; the potential and the charge force are summed in one pass without the matrix gamma; every atom gathers its own forces, no buffers per pair; orbitals after the push live in a buffer of their own (Cp); no kernel reads a dense table groups x atoms, groups x groups or atoms x atoms.
What the new flow does not cover (rebuild of the lists, geometries that the history does not predict, later steps at one geometry) runs through the old kernels on the same buffers.
  python3 lmo_net.py equal <system,...> [geometries=40]     forces of flow net against terms and old on the same path
  python3 lmo_net.py accuracy <system,...> [small|large]    force error of the flows against diagonalization
  python3 lmo_net.py time <system,...>                      device time per kernel, the flows in turns"""
import sys
import numpy as np, pyopencl as cl
import lmo_terms as LT
from lmo_terms import Terms, ALIGNED, WF, WR, NONE, flat
from lmo_cl import LMO2, SRC, FIVE, f4, u4, weights


def network(W):
    """Weights in the layout of omm_net.cl. The matrices behind the only nonlinearity of the atom part are multiplied here, in f64."""
    d = {k: v.astype(float) for k, v in W.items()}; w0, b0, w1, b1, wp, wo = (d[k] for k in ('inp.0.weight', 'inp.0.bias', 'inp.2.weight', 'inp.2.bias', 'pair.0.weight', 'orb.0.weight')); n = 32; out = np.vstack([wp[:, :n], wp[:, n:2 * n], wo[:, :n]])
    if out.shape != (72, n) or wp.shape[1] != 84 or w0.shape != (n, n + 2): raise ValueError(f'network of another shape: {out.shape}, {wp.shape}, {w0.shape}')
    return {k: np.ascontiguousarray(v, f4) for k, v in dict(n_a0=b0 + d['emb'] @ w0[:, :n].T, n_a1=w0[:, n:] * np.array([2.0, 0.25]), n_a2=out @ w1, n_a3=out @ b1, n_wf=wp[:, 2 * n:]).items()}


def sk_table(T):
    """Spline controls of H and S interleaved, one row of 8 per knot, with the linear continuation at both ends stored. Returns the table, its parameters (step, end, knots, 0) and the entries per pair."""
    c, n = T['ctrl'].transpose(0, 2, 1), T['meta'][:, 0]; o = np.zeros((16, c.shape[1] + 2, 8), f4); o[:, 1:-1] = c
    for p in range(16): o[p, 0] = 2 * c[p, 0] - c[p, 1]; o[p, n[p] + 1] = 2 * c[p, n[p] - 1] - c[p, n[p] - 2]
    par = T['parm'].copy(); par[:, 1] = (n.astype(f4) * par[:, 0]).astype(f4); par[:, 2] = n; return o, par, o.shape[1]


class Net(Terms):
    FLOWS = ('old', 'terms', 'net')
    new_net, nets, gam_ok = False, False, True
    WORK = {**Terms.WORK, 'nx': dict(Terms.WORK['nx'], Cp=16)}
    def __init__(self, ctx, q, m, xs, *a, **k):
        super().__init__(ctx, q, m, xs, *a, **k); push = k.get('push', (1., 0.)); src = lambda n: open(SRC + 'methods/sparse/' + n).read(); T = self.T; R = lambda x: cl.Buffer(ctx, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(x)); skt, par, nct = sk_table(T)
        self.b.update(Cp=cl.Buffer(ctx, cl.mem_flags.READ_WRITE, 64 * self.nx), xq=cl.Buffer(ctx, cl.mem_flags.READ_WRITE, 16 * self.N), skt=R(skt), skp=R(par), **{k: R(v) for k, v in network(weights()).items()}); self.nets = True
        self.p_net = cl.Program(ctx, src('sparse_hs.cl') + src('sparse_gamma.cl') + ALIGNED + src('omm_sparse.cl') + src('omm_learned.cl') + src('omm_terms.cl') + src('omm_net.cl')).build(options=[f'-DDMAX={self.dmax}', '-cl-mad-enable', '-cl-fast-relaxed-math', '-DDFAC=1.0f', f'-DPUSH={push[0]:.3f}f', f'-DDEAD={push[1]:.4f}f', '-DSTEP=1.000f', f'-DWF={WF}', f'-DWR={WR}', f'-DNSR={self.NSR}', f'-DNCT={nct}', f'-DMINT={T["mi"]}'])
        self.flow('net'); self.restart(self.x)
    def flow(self, f):
        self.done = self.ready = False
        if f == 'net': self.p, self.fast, self.new_net, self.k = self.p_net, True, True, {}
        else: self.new_net = False; super().flow(f)
    def load_net(self, fn=None):
        super().load_net(fn)
        if self.nets: [cl.enqueue_copy(self.q, self.b[k], v) for k, v in network(weights(fn)).items()]
    def lists(self, xs): I = super().lists(xs); self.prs_, self.prow_ = I['prs'].astype(int), I['prow'].astype(int); return {**I, 'upr': np.nonzero(I['prs'][:, 0] < I['prs'][:, 1])[0].astype(u4)}
    def patterns(self, kx, ky, ko, rp, ci):
        P, dmax = super().patterns(kx, ky, ko, rp, ci); I = lambda v: np.asarray(v).astype(int); posX, posO, posA = P['posX'], P['posO'], P['posA']; L = {}; G = len(kx); prs, prow = self.prs_, self.prow_; self.nup = int((prs[:, 0] < prs[:, 1]).sum())
        rank = lambda f, n: (lambda r: (r.__setitem__(I(P['out_' + f])[:, 0], np.arange(n)), r)[1])(np.empty(n, int)); O4 = lambda *a: np.array([np.broadcast_to(v, len(a[0])) for v in a]).T.astype(u4)      # order of the outputs as in the lists of Terms
        g, h = I(P['oblk']).T; orow, mir = I(P['orow']), I(P['mir']); u = np.nonzero(g <= h)[0]; K = flat((rank('M', len(g))[u],), orow[g[u]], np.diff(orow)[g[u]], lambda o, k: (k, posO[h[k], h[u][o]]), O4(u, mir[u], 0, 0))
        gx, ax = I(P['xblk']).T; V = flat((rank('X', len(gx)),), prow[ax], np.diff(prow)[ax], lambda o, k: (k, posX[gx[o], prs[k, 1]]), O4(np.arange(len(gx)), gx, ax, 0))
        for f, l in (('K', K), ('V', V)): L.update({f'{k}_{f}': v for k, v in l.items()}); self.nwg[f] = len(l['wg'])
        if not self.hlist:                                               # rows of H staged: list of the blocks of C per (atom, group), in the order of ywork
            rp, ci = I(rp), I(ci); yb, yg = I(P['ywork']).T; ya = I(P['yblk'])[yb, 1]; n = np.diff(rp)[ya]
            if n.max() > 255 or self.nx >= 1 << 24: raise ValueError(f'{n.max()} neighbours, {self.nx} blocks: do not fit into 8 + 24 bits')
            am, cnt = [], np.zeros(len(ya), int)
            for i, j in LT.batches(n, 2000000): o, k = LT.expand(rp[ya[i:j]], n[i:j]); x = posX[yg[i:j][o], ci[k]]; ok = x != NONE; am.append(((k - rp[ya[i:j]][o])[ok].astype(u4) << np.uint32(24)) | x[ok]); cnt[i:j] = np.bincount(o[ok], minlength=j - i)
            L['ap'], L['am'] = np.array([np.cumsum(cnt) - cnt, cnt], u4).T.copy(), np.concatenate(am).astype(u4)
        else: L['ap'], L['am'] = np.zeros((1, 2), u4), np.zeros(1, u4)
        L['gdiag'] = posO[np.arange(G), np.arange(G)].astype(u4); self.index_bytes.update({k: v.nbytes for k, v in L.items()}); return {**P, **L}, dmax
    def group(self, kn, n, *a): self.run(kn, (n * WF,), (WF,), *a)
    BLOCK = ((1000, 1), (4000, 2), (np.inf, 4))                          # atoms per work-group of the Coulomb loops by size, measured with 200 .. 10 000 atoms
    def coulomb(self, kn, *a): i = next(i for n, i in self.BLOCK if self.N <= n); self.group(f'{kn}{i}', -(-self.N // i), u4(self.N), 'xyz', 'xq', 'species', 'gtab', *a)
    # ---- flow ----
    def gamma_matrix(self):
        """The flow does not need the matrix gamma; energies and the old kernels do."""
        if not self.gam_ok: w = -(-self.N // 32) * 32; self.run('ol_gamma', (w, w), (32, 8), u4(self.N), 'xyz', 'species', 'gtab', 'gam'); self.gam_ok = True
    def geometry(self): super().geometry(); self.gam_ok = True
    def move(self, x):
        if not self.new_net or self.n > 1: return super().move(x)
        if self.skin and not self.complete(x): self.rebuild(x)
        xs = [self.x] + self.xs[:4]; good = bool(self.five and len(xs) == 5 and np.linalg.norm(x - np.tensordot(FIVE, xs, 1)) < 0.5 * np.linalg.norm(x - self.x))      # as LMO.move
        if self.jump and not good: return super().move(x)
        self.fresh = False; self.xs = xs; self.good = good; self.used += good; self.last_used = self.used; b, N = self.b, u4(self.N); cl.enqueue_copy(self.q, b['xold'], b['xyz']); cl.enqueue_copy(self.q, b['xyz'], self.xyzu(x), is_blocking=False); self.slot = (self.slot + 1) % 5; five = np.int32(good)
        self.item('nt_turn', self.N, 'nrow', 'ncol', 'xold', 'xyz', 'Rot', u4(self.slot), five, 'qs', 'qh', 'nq', 'xq'); self.item('nt_start', self.nx, 'xblk', 'Rot', u4(self.slot), five, f4(self.pull), 'hist', 'Cref', 'C'); self.x = x; self.it = 0; self.new = True; self.gam_ok = False
        self.coulomb('nt_potential', 'v'); self.item('nt_assemble', self.nb, 'brow', 'col', 'xyz', 'species', 'norb', 'onsite', 'skt', 'skp', 'v', 'H0', 'S', 'H'); self.ready = True
    ready = False                                                        # v and H of this geometry are there, the push goes to Cp
    def products(self, C, only_s=False):
        if self.hlist: return self.terms('ot_apply', 'H', 'S', C, 'SC') if only_s else self.terms('ot_apply2', 'H', 'H', 'S', C, 'HC', 'SC')
        self.run('nt_apply1', (self.njob * 32,), (32,), 'job', 'ywork', 'ap', 'am', 'row', 'S', C, 'SC') if only_s else self.run('nt_apply2', (self.njob * 32,), (32,), 'job', 'ywork', 'ap', 'am', 'row', 'H', 'S', C, 'HC', 'SC')
    def first_order(self): self.terms('nt_first_order', 'K', 'r', 'A', 'K') if self.new_net else super().first_order()
    def estep(self):
        if not self.ready: self.gamma_matrix(); return super().estep()
        if not self.net or self.shove != 1 or self.shove_all: raise RuntimeError('flow net: one push and the network, nothing else')
        self.ready = False; self.products('C', True); self.terms('ot_project', 'P', 'C', 'SC', 'r'); self.terms('nt_push', 'X', 'odiag', 'C', 'r', 'Cp'); self.products('Cp'); self.terms('ot_project2', 'P', 'Cp', 'HC', 'SC', 'A', 'r'); self.first_order(); self.res('r'); self.network(); self.new = False; self.it += 1
        self.terms('ot_mix', 'X', 'odiag', 'Res', 'B', 'Cp', 'r', 'Rm', 'Lm'); self.terms('nt_apply', 'V', 'Pm', 'Rm', 'Lm', 'Cp', 'eg', 'sh', 'th', self.en, 'oan', 'Tb', 'orb_0_weight', 'orb_0_bias', 'orb_2_weight', 'orb_2_bias', 'orb_4_weight', 'orb_4_bias', f4(self.tail), 'C')
    WIDE = 5000, 6500                                                    # from so many atoms / atom pairs on: one work-item per atom / pair instead of 32. Pairs: measured in the flow (7500 pairs: 34 against 38 us); atoms: extrapolated from 812 atoms in the flow and from replicated systems
    def network(self):
        a = 'species', 'nq', 'v', 'xyz', 'row', 'col', 'n_a0', 'n_a1', 'n_a2', 'n_a3', 'pan', 'pbn', 'oan', 'Tb'; p = 'upr', 'prs', 'xyz', 'norb', 'H0', 'S', 'pan', 'pbn', 'n_wf', 'pair_0_bias', 'pair_2_weight', 'pair_2_bias', 'pair_4_weight', 'pair_4_bias', 'Pm'
        self.item('nt_atoms_wide', self.N, *a, wg=32) if self.N >= self.WIDE[0] else self.group('nt_atoms', self.N, u4(self.N), *a); self.item('nt_pairs_wide', self.nup, *p, wg=32) if self.nup >= self.WIDE[1] else self.group('nt_pairs', self.nup, *p)
        self.group('nt_groups', self.G, u4(self.G), 'xrow', 'gdiag', 'Cp', 'A', 'eg', 'sh'); self.item('nt_couple', 4 * self.no, 'oblk', 'A', 'r', 'eg', *[f'bnet_{k}_{w}' for k in (0, 2, 4) for w in ('weight', 'bias')], 'B')
    done = False                                                         # forces() has made the charge force too
    def forces(self):
        self.done = self.new_net and self.order != 2 and self.n == 1
        if not self.done: self.gamma_matrix(); return super().forces()
        self.products('C'); self.terms('ot_project2', 'P', 'C', 'HC', 'SC', 'A', 'r'); self.fresh = True; self.terms('ot_right_charge', 'U', 'C', 'r', 'SC', 'U', 'qy'); self.group('nt_charges', self.N, u4(self.N), 'yrowa', 'ywork', 'qy', 'q0', 'xyz', 'dq', 'xq'); self.coulomb('nt_coulomb', 'dq', 'nq', f4(round(self.cfa, 2)), 'qs', 'dv', 'v', 'gf')
        self.terms('ot_shift', 'F', 'xblk', 'C', 'SC', 'dv', 'T'); self.item('ot_shift_add', self.no, 'mir', 'T', 'A'); self.first_order(); self.terms('ot_right', 'U', 'C', 'K', 'E'); self.terms('ot_density', 'D', 'C', 'U', 'E', 'D', 'W')
    def contract(self):
        if not self.done: return super().contract()
        self.group('nt_forces', self.N, 'row', 'col', 'xyz', 'species', 'norb', 'skt', 'skp', 'roff', 'rec', 'D', 'W', 'v', 'gf', 'ft')
    def exact(self): self.done = False; self.gamma_matrix(); return super().exact()
    def total(self):
        """Energy; the repulsion comes from the forces of the flow in use."""
        self.gamma_matrix(); e = super().total(); return e if not self.done else e - float(self.get('per', max(self.nr, 1)).astype(float).sum()) + float(self.get('ft', (self.N, 4))[:, 3].astype(float).sum())
    def rebuild(self, x, first=False): self.gamma_matrix() if not first else None; super().rebuild(x, first)


def engine(ctx, q, name, kind, n): import bench_two as B; m = B.system(name); xs = B.path(m['x'], kind, n); return B.standard(Net(ctx, q, m, xs, 'one')), xs


def equal(names, n=40):
    """All flows on ONE engine, geometry by geometry on the same path; also the outputs of the network at the last geometry."""
    from lmo_cl import context, rms; ctx, q = context()
    for name in names:
        s, xs = engine(ctx, q, name, 'small', n + 1); R = {}; size = dict(pan=(s.N, 32), pbn=(s.N, 32), oan=(s.N, 8), Tb=(s.N, 8), Pm=(s.npr, 32), B=(s.no, 16), v=(s.N,), dq=(s.N,), H=(s.nb, 16), K=(s.no, 16), C=(s.nx, 16))
        for f in s.FLOWS:
            s.flow(f); s.restart(xs[0]); F, Q, O = [], [], []
            for i, x in enumerate(xs[1:], 1):
                s.geo(x); F.append(s.F()); Q.append(s.get('dq', s.N))
                if i == 5: O = {k: s.get(k, v) for k, v in size.items()}
            if not np.isfinite(F).all(): raise FloatingPointError(f'{name}, flow {f}: forces not finite')
            R[f] = np.array(F), np.array(Q), O
        print(f'{name}, {s.N} atoms, {n} geometries, forces rms {np.sqrt((R["old"][0]**2).sum(2).mean()):.2f} eV/Å')
        for a, b in (('terms', 'old'), ('net', 'old'), ('net', 'terms')): d = R[a][0] - R[b][0]; r = [rms(y) for y in d]; print(f'   {a} - {b}: forces rms {np.mean(r):.1e} (worst geometry {max(r):.1e}), largest component {abs(d).max():.1e} eV/Å; charges {abs(R[a][1] - R[b][1]).max():.1e} e;   geometry 5, largest difference / largest value: ' + ' '.join(f'{k} {abs(R[a][2][k] - v).max():.0e}/{abs(v).max():.1e}' for k, v in R[b][2].items()), flush=True)
        s = None


if __name__ == '__main__':
    LT.engine = engine                                                   # timing() and accuracy() of lmo_terms.py with the flows of Net
    dict(accuracy=lambda a: LT.accuracy(a[0].split(','), *a[1:2]), equal=lambda a: equal(a[0].split(','), int(a[1]) if len(a) > 1 else 40), time=lambda a: LT.timing(a[0].split(',')))[sys.argv[1]](sys.argv[2:])
