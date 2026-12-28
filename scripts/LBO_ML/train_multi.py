#!/usr/bin/env python3
"""E54: ONE kernel for several Hamiltonians and all kinds of distortion. Flow and network of train_path.py (one electronic step per geometry), molecules of molecules_rich.py.
Hamiltonians: mio, 3ob (DFTB2, self-consistent flow with extrapolated charges); gfn2 (GFN2-xTB from tblite, converged H of every geometry kept fixed: the step at fixed H, no charge update).
Zero of energy: every method is shifted by ONE number so that the mean of the H s and C p levels is that of mio (raw=1 in `train`: no shift).
Paths: displacement = atom noise + waves of 2.5-40 Å + strain and bending in random proportions; smooth paths (0.003-0.08 Å per geometry, slow long waves and fast noise) or independent jumps (0.03-0.25 Å); bonds change by at most about 0.12 Å.
Run: python3 train_multi.py refs <method> [n=batches] [G=geometries]        -> npy/multi_<method>.pt (training) and multi_<method>_test.pt
     python3 train_multi.py train <name> <method,method,...> it=<iterations> [base=1: only the 14 numbers] [raw=1] [free=1: no element, no distance as input] [F= weight of the force error, DFTB only] [E= weight of the energy error at fixed H] [rest=1] [tail=1: the loss sees the orbitals completed by tails()] [NW=32] [every=k: only every k-th batch of the data] [a=lr] [seed]
     python3 train_multi.py test <method,...> <name> <name> ..."""
import os, sys, time
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2'); SL = os.environ.get('SLAKOS', os.path.expanduser('~/SIMULATIONS/dftbplus/slakos')); SETS = dict(mio=f'{SL}/mio-1-1', **{'3ob': f'{SL}/3ob-3-1'}); os.environ['SK_DIR'] = SETS['mio']
import numpy as np, torch
import torch_dftb as D, lo_torch as L, stencil as S, train_guess as TG, train_path as TP, pace
torch.set_num_threads(2); dev, f4, f8 = 'cuda', torch.float32, torch.float64; TP.CF = 0.5; HA, BO = D.HA, D.BOHR
FIX = ('gfn2', 'pbe', 'wb97x', 'gpaw'); DFT = FIX[1:]                         # methods with given H and S: step at fixed converged H
GFN2_LEVEL = -0.5 * (10.707211 + 10.063292)                               # eV, H 1s and C 2p of GFN2


def tables(m, dt):
    """Tables with one sign convention: the s-s overlap with H is positive. 3ob has the s functions of C, N, O with the opposite sign to mio; H and S as inputs would then mean something else."""
    D.SK_DIR = SETS[m]; t = D.SKTables(dev, dt); g = torch.sign(t.T[0, :, 90, 7])                          # columns: pp-sigma, pp-pi, sp, ss of H and S; 90 * 0.02 bohr = 0.95 Å
    assert (g != 0).all(); t.T[..., [2, 6]] *= g[:, None, None, None]; t.T[..., [3, 7]] *= (g[:, None] * g)[:, :, None, None]; t.sign = g; return t


class FreeBase(L.Fitted14):
    """Start numbers per s and p only, the same for all elements."""
    def __init__(self): super().__init__(S.TH, dev, f4); self.f = self.t[1, :2].clone()
    @property
    def full(self): return torch.stack([self.f[0], self.f[1], self.f[1], self.f[1]])[None].expand(4, 4, 2)
    def __call__(self, b, C, st, mask): self.t = self.full; return super().__call__(b, C, st, mask)


class Levels:
    """Stands in for the table of element vectors."""
    def __init__(self, net): self.net = [net]
    def __getitem__(self, z): return self.net[0].lev(self.v)


class Free(S.Stencil):
    """Kernel without element and distance as inputs: atoms are described by their own levels H_ss, H_pp (relative to the common zero), charge, potential and bond tensor; pairs by the 5 + 5 Slater-Koster values of H and S (H=2). The distance only ends the range smoothly."""
    def __init__(self, base, W): super().__init__(base, 4.0, W, 0, H=2, P=1, B=1, O=W // 4); self.lev = torch.nn.Sequential(torch.nn.Linear(3, W), torch.nn.SiLU(), torch.nn.Linear(W, W)); del self.emb; self.emb = Levels(self)
    def prepare(self, b, st):
        d = torch.diagonal(b.H0, dim1=1, dim2=2).reshape(b.B, b.N, 4); hp = b.ao.reshape(b.B, b.N, 4)[..., 1]; re = b.real.to(d.dtype); self.emb.v = torch.stack([(d[..., 0] + 8) / 8 * re, (d[..., 1:].mean(-1) + 8) / 8 * hp, hp], -1).nan_to_num(); super().prepare(b, st)

def shift(m):
    if m in DFT: import json; return json.load(open(f'{D.ROOT}/multi_shift_{m}.json'))                # DFT: mean occupied level of the same molecules equal to that of mio
    lev = lambda q: GFN2_LEVEL if q == 'gfn2' else float(0.5 * (tables(q, f8).es[0] + tables(q, f8).ep[1])); return lev('mio') - lev(m)


class Fixed(D.Batch):
    """Batch with given H and S; H does not depend on the charges."""
    def __init__(self, z, x, H, S_, q0):
        self.z, self.x = z, x; B, N = z.shape; self.B, self.N = B, N; self.real = real = z >= 0; eye = torch.eye(N, dtype=torch.bool, device=dev); d = x[:, None] - x[:, :, None]; pair = real[:, :, None] & real[:, None] & ~eye; self.r = torch.where(pair, d.norm(dim=-1), 99.0); self.d = d; self.u = (d / self.r[..., None])[..., [1, 2, 0]]
        self.ao = torch.stack([real] + [real & (z != 0)] * 3, -1).reshape(B, 4 * N).to(x.dtype); self.H0, self.S, self.q0 = H, S_, q0; self.nocc = (q0.sum(1) / 2).round().long()
    def hscc(self, dq): return self.H0, 0 * self.q0.repeat_interleave(4, 1)


def solve(H, S_, nocc):
    """Occupied orbitals (padded), gap."""
    Li = torch.linalg.inv(torch.linalg.cholesky(S_)); e, U = (q.to(dev) for q in torch.linalg.eigh((Li @ H @ Li.mT).cpu()));                                  # 2-6 times faster than on the GPU (E54)
    m = int(nocc.max()); occ = (torch.arange(m, device=dev)[None] < nocc[:, None]).to(H.dtype); return (Li.mT @ U)[:, :, :m] * occ[:, None], occ, torch.gather(e, 1, nocc[:, None])[:, 0] - torch.gather(e, 1, nocc[:, None] - 1)[:, 0]


def one_thread(): os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')


def gfn2(j):
    """Converged H [eV] and S of one geometry in 4 N functions s, y, z, x."""
    z, x = j; sys.path.insert(0, f'{D.ROOT}/../pylibs'); from tblite.interface import Calculator
    n = len(z); c = Calculator('GFN2-xTB', np.array([1, 6, 7, 8])[z], x / BO); c.set('verbosity', 0); c.set('save-integrals', 1); H, S_ = np.diag(np.full(4 * n, float(D.BIG))), np.eye(4 * n)
    try: r = c.singlepoint()
    except Exception: return H, S_, False
    C, e, s = r.get('orbital-coefficients'), r.get('orbital-energies') * HA, r.get('overlap-matrix'); ix = np.concatenate([4 * a + np.arange(1 if z[a] == 0 else 4) for a in range(n)]); sc = s @ C; assert abs(C.T @ sc - np.eye(len(e))).max() < 1e-7; H[np.ix_(ix, ix)] = (sc * e) @ sc.T; S_[np.ix_(ix, ix)] = s; return H, S_, True


def dft_path(j):
    """Converged H [eV] and S along one path in functions s, y, z, x. pyscf: GTH pseudopotentials, basis gth-szv; gpaw: PBE, LCAO, basis sz(dzp). Both have only valence s, p functions, as DFTB."""
    meth, z, X = j; n = len(z); Z = np.array([1, 6, 7, 8])[z]; ix = np.concatenate([4 * a + np.arange(1 if z[a] == 0 else 4) for a in range(n)]); off = np.cumsum([0] + [1 if q == 0 else 4 for q in z]); out = []; dm = calc = None
    if meth == 'gpaw': from gpaw import GPAW; from ase import Atoms; at = Atoms(numbers=Z, positions=X[0]); at.center(vacuum=3.5); c0 = at.positions.mean(0) - X[0].mean(0); at.calc = calc = GPAW(mode='lcao', basis='sz(dzp)', xc='PBE', h=0.22, txt=None, symmetry='off', convergence=dict(density=1e-5))
    else: from pyscf import gto, dft; perm = np.concatenate([[off[i]] + ([off[i] + 2, off[i] + 3, off[i] + 1] if z[i] else []) for i in range(n)])
    for x in X:
        H, S_ = np.diag(np.full(4 * n, float(D.BIG))), np.eye(4 * n); ok = True
        try:
            if calc: at.positions = x + c0; at.get_potential_energy(); k = calc.wfs.kpt_u[0]; h = calc.wfs.eigensolver.calculate_hamiltonian_matrix(calc.hamiltonian, calc.wfs, k) * HA; s = k.S_MM.copy(); h, s = (np.tril(q) + np.tril(q, -1).T for q in (h, s))
            else: m = gto.M(atom=list(zip(Z.tolist(), x)), basis='gth-szv', pseudo='gth-pbe', verbose=0); mf = dft.RKS(m).density_fit(); mf.xc = meth; mf.grids.level = 1; mf.conv_tol = 1e-7; mf.kernel(dm); ok = bool(mf.converged); dm = mf.make_rdm1(); h, s = mf.get_fock(dm=dm) * HA, mf.get_ovlp(); h, s = h[np.ix_(perm, perm)], s[np.ix_(perm, perm)]
            H[np.ix_(ix, ix)] = h; S_[np.ix_(ix, ix)] = s
        except Exception as e: print(f'  {meth}: {repr(e)[:120]}', flush=True); ok = False
        out.append((H, S_, ok))
    return out


def paths(x, real, bond, r0, G, gen, rough):
    """[G, B, N, 3], sizes of the steps."""
    B, N, _ = x.shape; n = lambda *s: torch.randn(*s, device=dev, generator=gen, dtype=f8); u = lambda *s: torch.rand(*s, device=dev, generator=gen, dtype=f8); w = real[..., None].double(); c = (x * w).sum(1, keepdim=True) / w.sum(1, keepdim=True); y = (x - c) * w; y = y / y.norm(dim=-1).amax(1)[:, None, None]; cap = lambda q: q.norm(dim=-1).amax(-1)
    def unit(q): q = (q - (q * w).sum(1, keepdim=True) / w.sum(1, keepdim=True)) * w; return q / cap(q)[:, None, None]
    def strain(q): z = x + 0.01 * q; return (((z[:, None] - z[:, :, None]).norm(dim=-1) - r0).abs() * bond).amax((1, 2)) / 0.01                                                      # largest bond change per unit
    def fields():
        k = n(B, 4, 3); k = k / k.norm(dim=-1, keepdim=True) * 2 * np.pi / (2.5 * 16**u(B, 4, 1)); wav = torch.einsum('bnw,bwc->bnc', torch.sin(torch.einsum('bna,bwa->bnw', x, k) + 6.2832 * u(B, 1, 4)), n(B, 4, 3)); return unit(n(*x.shape)), unit(wav), unit(y @ n(B, 3, 3) + 0.7 * torch.einsum('bna,bnc,bkac->bnk', y, y, n(B, 3, 3, 3)))
    p = u(B, 3)**3 + 1e-3; p = p / p.sum(1, keepdim=True)                                                                            # share of noise, waves, strain: usually one dominates
    if rough:
        d = 0.03 * 8**u(B); X = [x]
        for _ in range(G - 1): q = unit(sum(p[:, j, None, None] * f for j, f in enumerate(fields()))); X.append(x + 0.7 * torch.minimum(d, 0.12 / strain(q).clamp(min=1e-3))[:, None, None] * q)
        return torch.stack(X), cap(torch.stack([b - a for a, b in zip(X, X[1:])])).mean(0)
    F = [(f, a, o) for _ in range(2) for f, a, o in zip(fields(), (0.08, 0.3, 0.8), (1.0, 0.5, 0.25))]; am = [p[:, j % 3] * torch.minimum(torch.full((B,), a, device=dev, dtype=f8), 0.10 / strain(f).clamp(min=1e-3)) for j, (f, a, _) in enumerate(F)]; ph = 6.2832 * u(len(F), B); om = [o * (0.7 + 0.6 * u(B)) for _, _, o in F]
    X = lambda h: torch.stack([x + sum((a * (torch.sin(o * h * k + s) - torch.sin(s)))[:, None, None] * f for (f, _, _), a, o, s in zip(F, am, om, ph)) for k in range(G)]); d = 0.003 * 27**u(B); h = torch.full((B,), 0.1, device=dev, dtype=f8)
    for _ in range(5): st = cap(X(h)[1:] - X(h)[:-1]).mean(0); h = (h * d / st).clamp(max=1.0)
    return X(h), cap(X(h)[1:] - X(h)[:-1]).mean(0)


def refs(meth, n=60, G=16, nt=16, big=999, bigt=999):
    from multiprocessing import get_context
    M = list(np.load(f'{D.ROOT}/molecules_rich.npz', allow_pickle=True)['data']); s8 = tables(meth, f8) if meth not in FIX else None; sk0 = tables('mio', f8); lev = []; pl = get_context('spawn').Pool(2 if meth in DFT else 3, initializer=one_thread) if meth in FIX else None; t0 = time.time()
    for part in ('test',) if meth in DFT else ('train', 'test'):                                      # DFT only for validation
        ms = sorted((m for m in M if m['fam'].startswith('test') == (part == 'test') and len(m['z']) <= (bigt if part == 'test' else big)), key=lambda m: len(m['z'])); rng = np.random.default_rng(1 if part == 'train' else 2); gen = torch.Generator(dev).manual_seed(3 if part == 'train' else 4); out = []; stat = []; size = np.array([len(m['z']) for m in ms])
        for b_ in range(n if part == 'train' else nt):
            p = size / size.sum(); c = int(rng.choice(len(ms), p=p)) if part == 'train' else int((b_ // 2 + 0.5) * len(ms) / (nt // 2)); B = int(np.clip(9000 // size[c]**2, 2, 4 if meth in DFT else 12)) if part == 'train' else 3 if meth in DFT else 4; lo = max(0, min(c - B, len(ms) - 2 * B)); pick = [ms[i] for i in rng.choice(np.arange(lo, min(len(ms), lo + 2 * B)), B, replace=False)]; eps = (1e-4, 1e-5)[b_ // 2 % 2]; rough = b_ % 5 in (1, 3) if part == 'train' else b_ % 2 == 1       # large molecules more often
            q = D.make_batch(sk0, pick, dev, f8); X, d = paths(q.x, q.real, q.r < L.RC, q.r, G, gen, rough); z = q.z; nat = q.real.sum(1); good = torch.ones(B, dtype=torch.bool, device=dev); ref, Hs, Ss, F, Eh = [], [], [], [], []; gap = []; dq = None; b0 = D.Batch(sk0, z, X[0]); Cm, _ = b0.exact(tol=1e-5)
            if meth in DFT: q_ = pl.map(dft_path, [(meth, m['z'], X[:, i, :len(m['z'])].cpu().numpy()) for i, m in enumerate(pick)], chunksize=1); J = [q_[i][k] for k in range(G) for i in range(B)]
            elif pl: J = pl.map(gfn2, [(m['z'], X[k, i, :len(m['z'])].cpu().numpy()) for k in range(G) for i, m in enumerate(pick)], chunksize=4)
            for k in range(G):
                if pl:
                    H = torch.diag(torch.full((4 * q.N,), float(D.BIG), device=dev, dtype=f8)).repeat(B, 1, 1); S_ = torch.eye(4 * q.N, device=dev, dtype=f8).repeat(B, 1, 1)
                    for i, m in enumerate(pick): h, s, ok = J[k * B + i]; a = len(h); H[i, :a, :a] = torch.tensor(h, device=dev); S_[i, :a, :a] = torch.tensor(s, device=dev); good[i] &= ok
                    b = Fixed(z, X[k], H, S_, q.q0); C, occ, g = solve(H, S_, b.nocc); qx = b.atoms(2 * (C * (S_ @ C)).sum(-1)) - b.q0; Hs.append(H.to(f4)); Ss.append(S_.to(f4))
                else: b = D.Batch(s8, z, X[k]); C, _ = b.exact(tol=1e-5, dq=dq); dq = torch.nan_to_num(b.dq); qx = b.dq; H = b.hscc(qx)[0]; occ = (torch.arange(C.shape[2], device=dev)[None] < b.nocc[:, None]).double(); g = b.gap; F.append(L.forces(s8, z, X[k], C, occ).to(f4)); good &= torch.isfinite(g)
                good &= g > 0.5; gap.append(g); ref.append((torch.nan_to_num(C).to(f4), qx.to(f4))); Eh.append(2 * (C * (H @ C)).sum((1, 2))); pace.tick()
                if k == 0:
                    em = lambda C, H: ((C * (H @ C)).sum((1, 2)) / b.nocc).cpu(); lev.append(em(Cm, b0.hscc(b0.dq)[0]) - em(C, H)); m = C.shape[2]; lw, home = np.zeros((B, 4 * q.N, m)), np.zeros((B, m, 2), int)
                    for i, v in enumerate(pick): a, l = v['lewis'].shape; lw[i, :a, :l] = v['lewis']; home[i, :l] = v['home']
                    lw = torch.tensor(lw, device=dev); lw = L.localize(b0, Cm, lw, occ) if meth != 'mio' else lw           # other methods start from the localized orbitals of mio: Lewis orbitals overlap badly with the basis of 3ob
                    good &= torch.linalg.svdvals(C.mT @ (b.S @ lw) + torch.diag_embed(1 - occ)).amin(1) > 0.1; C0 = L.localize(b, C, lw, occ); keep = L.support(b, C0, H, eps, torch.tensor(home, device=dev)); mask = (keep.repeat_interleave(4, 1) * b.ao[..., None] * occ[:, None]).to(f4)
            P = dict(meth=meth, names=[m['name'] for m in pick], eps=eps, i=None, X=X.to(f4), ref=ref, good=good, rough=rough, d=d, no=m, C0=C0.to(f4) * mask, mask=mask, occ=occ.to(f4), z=z, r0=q.r.to(f4), nat=nat, q0=q.q0.to(f4), F=F, H=Hs, S=Ss, Eh=[e.cpu() for e in Eh]); out.append({k: [tuple(t.cpu() for t in v) if isinstance(v, tuple) else v.cpu() for v in w] if k in ('ref', 'F', 'H', 'S') else w.cpu() if torch.is_tensor(w) else w for k, w in P.items()})
            gg = torch.stack(gap).amin(0); stat.append((int(good.sum()), B, float(gg[good].min()) if good.any() else 9, float(keep.sum() / occ.sum())))
            if b_ % 10 == 9 or meth in DFT: print(f'  {meth} {part} {b_ + 1}: {sum(s[0] for s in stat)} of {sum(s[1] for s in stat)} paths usable, smallest gap {min(s[2] for s in stat):.2f} eV, atoms per support {np.mean([s[3] for s in stat]):.0f}, {time.time() - t0:.0f} s', flush=True)
        if meth in DFT: import json; l = torch.cat(lev); json.dump(float(l.mean()), open(f'{D.ROOT}/multi_shift_{meth}.json', 'w')); print(f'  {meth}: shift {float(l.mean()):.2f} eV, scatter between molecules {float(l.std()):.2f}')
        torch.save(out, f'{D.ROOT}/multi_{meth}{"_test" if part == "test" else ""}.pt'); del out
    if pl: pl.close()


def on_gpu(P): g = lambda v: v.to(dev) if torch.is_tensor(v) else tuple(g(q) for q in v) if isinstance(v, tuple) else [g(q) for q in v] if isinstance(v, list) and v and not isinstance(v[0], str) else v; return {k: g(v) if k != 'Eh' else [e.to(dev) for e in v] for k, v in P.items()}


class Walk(TP.Walker):
    """Path in any of the methods; sh = shift of the energy zero."""
    def __init__(self, P, sks, shs, noise=0.0, gen=None): self.sh = shs[P['meth']]; self.nel = 2 * P['occ'].sum(1); super().__init__(P, sks[P['meth']], noise, gen)
    def batch(self):
        P, k = self.P, self.k; b = Fixed(P['z'], P['X'][k], P['H'][k], P['S'][k], P['q0']) if P['H'] else D.Batch(self.sk, P['z'], P['X'][k]); b.H0 = b.H0 + self.sh * b.S if self.sh else b.H0; return b
    def density_error(self, C):
        P, b = self.P, self.b; r = torch.diag_embed(P['occ']) - C.mT @ (b.S @ C); q = b.atoms(2 * ((C + C @ r) * (b.S @ C)).sum(-1)) - b.q0; return TP.errors(b, C, r, q, *P['ref'][self.k], P['nat'])
    def energy_error(self):
        """Error of the energy at the converged H [eV/atom]: never negative, needs no derivative of H."""
        P, b, C = self.P, self.b, self.s.C[0]; H = b.hscc(P['ref'][self.k][1])[0]; O = C.mT @ (b.S @ C) + torch.diag_embed(1 - P['occ']); T = lambda Y, W: 2 * (Y * (H @ W)).double().sum((1, 2)); Cx = P['ref'][self.k][0]; dC = C - Cx @ (Cx.mT @ (b.S @ C)); Z = torch.linalg.inv(O) * P['occ'][:, None] * P['occ'][..., None]                # second order form: D - Dx through the part outside the occupied space
        eX = (Cx.mT @ (H @ Cx)); W = dC @ Z; Sx = Cx.mT @ (b.S @ C); return (2 * ((W * (H @ dC)).double().sum((1, 2)) - ((Z @ (dC.mT @ (b.S @ dC))) * (torch.linalg.inv(Sx + torch.diag_embed(1 - P['occ'])) @ eX @ Sx).mT).double().sum((1, 2)))) / P['nat']
    def force_error(self):
        P, k = self.P, self.k; x = P['X'][k].detach().requires_grad_(True); F = -torch.autograd.grad(L.energy_at(self.sk, P['z'], x, self.s.C[0], P['occ']).sum(), x, create_graph=torch.is_grad_enabled())[0]; return (F - P['F'][k]).pow(2).sum((1, 2)) / P['nat']


def tails(w, model, C=None, reach=3.0):
    """Orbitals C (default: the present ones) with the tails that the small supports cut off: one correction from the residual in the shell of atoms within `reach` [Å] around each support, then one push. Only for density, energy and forces; the orbitals that are carried on stay short."""
    P, b = w.P, w.b; C = w.s.C[0] if C is None else C; occ, m = P['occ'], P['mask']; I = torch.diag_embed(occ); x = P['X'][w.k]; near = (((x[:, None] - x[:, :, None]).norm(dim=-1) < reach) & b.real[:, None] & b.real[:, :, None]).to(f4); at = m.reshape(b.B, b.N, 4, -1).amax(2); shell = ((near @ at) > 0).to(f4).repeat_interleave(4, 1) * b.ao[..., None] * occ[:, None]
    SC = b.S @ C; R = I - C.mT @ SC; q = b.atoms(2 * ((C + C @ R) * SC).sum(-1)) - b.q0; H, v = b.hscc(q); HC = H @ C; A = C.mT @ HC; rA = R @ A; Z = I + R; st = dict(SC=SC, r=R, Z=Z, HC=HC, A=A, H=H, dq=q, v=v, e=torch.diagonal(A, dim1=1, dim2=2), Res=HC @ Z - SC @ (A + rA + rA.mT))
    X = C + (shell - m).clamp(min=0) * model(b, C, st, shell); return X + 0.5 * shell * (X @ (I - X.mT @ (b.S @ X)))


def rest(w, model, steps=30):
    """State after many steps at the present geometry without pull, from the exact orbitals cut to the supports: what one step per geometry could reach."""
    P, k = w.P, w.k; b = w.batch(); Rot = L.local_rotation_fast(P['X'][0], P['X'][k], P['z'] >= 0, P['r0']); C = L.localize(b, P['ref'][k][0], L.rotate(P['C0'], Rot), P['occ']) * P['mask']; s = TP.State(P['X'][k], C, P['ref'][k][1])
    with torch.no_grad():
        for _ in range(steps): TP.step(s, b, P['r0'], P['mask'], P['occ'], model, False)
    return s.C[0]


def network(name=None, W=32, free=0):
    q = torch.load(f'{D.ROOT}/multi_net_{name}.pt', map_location=dev, weights_only=False) if name else None; free = q.get('free', 0) if q else free; W = (q['net']['lev.2.weight'].shape[0] if free else q['net']['emb'].shape[1]) if q else W; torch.manual_seed(0); b = FreeBase() if free else L.Fitted14(S.TH, dev, f4); net = (Free(b, W) if free else S.Stencil(b, 4.0, W, 0, H=1, P=1, B=1, O=W // 4)).to(dev).float(); net.free = free
    if q: setattr(b, 'f' if free else 't', q['t']); net.load_state_dict(q['net']); net.raw, net.only = q['raw'], q['only']
    return net


def train(name, meths, c):
    ms = meths.split(','); NI = int(c['it']); only, raw, W = int(c.get('base', 0)), int(c.get('raw', 0)), int(c.get('W', 4)); tail = int(c.get('tail', 0)); wF, wE, wD = float(c.get('F', 0)), float(c.get('E', 0)), float(c.get('D', 1)); lr = float(c.get('a', 0.01 if only else 2e-3)); sks = {m: tables(m, f4) if m not in FIX else None for m in ms}; shs = {m: 0.0 if raw else shift(m) for m in ms}; print(f'  {name}: {meths}, shifts {shs}')
    net = network(None, int(c.get('NW', 32)), int(c.get('free', 0))); num = net.base.f if net.free else net.base.t; num.requires_grad_(True); model = net.base if only else net; par = [num] + ([] if only else list(net.parameters())); opt = torch.optim.Adam(par, lr=lr); gen = torch.Generator(dev).manual_seed(5); torch.manual_seed(int(c.get('seed', 0))); groups = []
    for m in ms: groups.append([Walk(on_gpu(P), sks, shs, 0.05, gen) for P in torch.load(f'{D.ROOT}/multi_{m}.pt', weights_only=False, mmap=True)[::int(c.get('every', 1))] if P['good'].any()])
    t0 = time.time(); hist = {m: [] for m in ms}; skipped = broken = 0
    for it in range(NI):
        for g in opt.param_groups: g['lr'] = lr * min(1, (it + 1) / 50) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * it / NI)))
        j = it % len(ms); ws = groups[j]; w = ws[int(torch.randint(len(ws), (1,)))]
        if w.k + W >= len(w.P['X']): w.reset()
        w.s.detach(); good = w.P['good'].clone(); loss = 0
        for _ in range(W):
            (e, q), r, bad = w.advance(model); good = good & ~bad & (r < 0.5)                                    # a diverged sample teaches nothing and its huge penalty would fill the clipped gradient
            if bool((bad & w.P['good']).any()): broken += 1; break
            short = w.s.C[0]
            if tail: w.s.C[0] = tails(w, model); e2, q2 = w.density_error(w.s.C[0]); e, q = (e * e2.clamp(min=1e-12)).sqrt() if tail < 2 else e2, (q * q2.clamp(min=1e-12)).sqrt() if tail < 2 else q2       # tail=1: half the weight on the carried orbitals, half on the completed ones
            l = wD * (torch.log(e + 1e-8) + 0.3 * torch.log(q + 1e-8)) + 5 * (r > 0.1) * e.clamp(max=1).sqrt()
            if wE: l = l + wE * torch.log(w.energy_error().clamp(min=0).float() + 1e-6)
            if wF and w.P['F']: l = l + wF * torch.log(w.force_error() + 1e-6)
            w.s.C[0] = short
            loss = loss + torch.where(good, torch.nan_to_num(l), 0.0).sum() / good.sum().clamp(min=1) / W
        if not only and not bool(bad.any()): g = w.probe(net, 3); loss = loss + 5 * (torch.where(torch.isfinite(g) & (g < 6) & good[:, None], g, 0.0) - 1.6).clamp(min=0).pow(2).sum(-1).mean()
        opt.zero_grad()
        if torch.is_tensor(loss) and loss.requires_grad:
            loss.backward(); gn = torch.nn.utils.clip_grad_norm_(par, 1.0)
            if torch.isfinite(gn): opt.step()
            else: skipped += 1
            hist[ms[j]].append(float(loss.detach()))
        w.s.detach(); w.repair(bad | (r > 0.3)); pace.tick()
        if (it + 1) % 500 == 0: print(f'  {it + 1} {time.time() - t0:.0f} s, loss ' + ' '.join(f'{m} {np.nanmean(h[-500 // len(ms):]):.3f}' for m, h in hist.items()) + f', skipped {skipped}, broken {broken}, {torch.cuda.max_memory_allocated() / 2**20:.0f} MB, {pace.summary()}', flush=True)
        if (it + 1) % 2000 == 0 or it == NI - 1: torch.save(dict(free=net.free, t=num.detach(), net=net.state_dict(), raw=raw, only=only, meths=ms, args=c, it=it + 1), f'{D.ROOT}/multi_net_{name}.pt')


if os.environ.get('GPU_GB'): torch.cuda.set_per_process_memory_fraction(float(os.environ['GPU_GB']) * 2**30 / torch.cuda.get_device_properties(0).total_memory)      # hard limit: the card is shared
ON_TRAIN = int(os.environ.get('ON_TRAIN', 0))                             # 1: test on the training paths; difference to unseen molecules = memorizing


def test(meths, names):
    """Geometric mean over paths of unseen molecules, second half of each path, and the worst: energy at converged H [meV/atom], force [eV/Å, DFTB only]."""
    ms = meths.split(','); sks = {m: tables(m, f4) if m not in FIX else None for m in ms}; sh = {m: shift(m) for m in ms}; nets = {n: network(n) for n in names}; s8 = {m: tables(m, f8) for m in ms if m not in FIX}
    for m in ms:
        tot = {}
        for P in torch.load(f'{D.ROOT}/multi_{m}{"" if ON_TRAIN else "_test"}.pt', weights_only=False, mmap=True)[::4 if ON_TRAIN else 1]:           # every 4th batch: seen by all runs, also those with every=4
            P = on_gpu(P); key = ('rough' if P['rough'] else 'smooth', P['eps'])
            for n in ['rest', 'rest+tail'] + names + [n + '+tail' for n in names]:
                net = nets[names[0] if n[:4] == 'rest' else n.replace('+tail', '')]; mod = net.base if net.only else net; w = Walk(P, sks, {m: 0.0 if net.raw else sh[m]}); dead = ~P['good']; E, F = [], []
                with torch.no_grad():
                    while w.k < len(P['X']) - 1:
                        _, r, bad = w.advance(mod); pace.tick(); bad = bad | (r > 0.3); dead = dead | bad; w.repair(bad)
                        if w.k in (len(P['X']) // 2, 3 * len(P['X']) // 4, len(P['X']) - 1):
                            keep = w.s.C[0]
                            if n[:4] == 'rest': w.s.C[0] = rest(w, mod)
                            if n[-5:] == '+tail': w.s.C[0] = tails(w, mod)
                            E.append(w.energy_error() * 1e3)
                            if P['F']:
                                w.sk, sk = s8[m], w.sk; o = P['occ'].double()
                                with torch.enable_grad(): f_ = L.forces(w.sk, P['z'], P['X'][w.k].double(), w.s.C[0].double(), o)
                                F.append(((f_ - P['F'][w.k]).pow(2).sum((1, 2)) / P['nat']).sqrt()); w.sk = sk
                            w.s.C[0] = keep
                ok = P['good'] & ~dead; t = tot.setdefault(key, {}).setdefault(n, [[], [], 0, 0]); t[2] += int((dead & P['good']).sum()); t[3] += int(P['good'].sum()); t[0] += torch.stack(E)[:, ok].double().clamp(min=1e-4).flatten().tolist(); t[1] += torch.stack(F)[:, ok].double().flatten().tolist() if F else []
        for key, q in sorted(tot.items()):
            print(f'{m} {key[0]:6s} eps {key[1]:.0e}, {next(iter(q.values()))[3]} paths')
            for n, (E, F, lost, _) in q.items(): g = lambda v: f'{np.exp(np.mean(np.log(v))):8.4f} (90 % {np.quantile(v, .9):.4f}, worst {np.max(v):.4f})' if v else '-'; print(f'    {n:14s} energy {g(E)}  force {g(F)}' + (f'  FAILED {lost}' if lost else ''), flush=True)


if __name__ == '__main__':
    a = sys.argv; kv = lambda l: dict(q.split('=') for q in l)
    if a[1] == 'refs': refs(a[2], **{k: int(v) for k, v in kv(a[3:]).items()})
    elif a[1] == 'train': train(a[2], a[3], kv(a[4:]))
    elif a[1] == 'check':                                              # energy error in f32 against the direct f64 difference
        P = on_gpu(torch.load(f'{D.ROOT}/multi_{a[2]}_test.pt', weights_only=False)[0]); w = Walk(P, {a[2]: tables(a[2], f4) if a[2] not in FIX else None}, {a[2]: shift(a[2])}); net = network(); net.eval()
        for _ in range(3):
            with torch.no_grad(): _, r, bad = w.advance(net)
            b, C, o = w.b, w.s.C[0].double(), P['occ'].double(); H = (b.hscc(P['ref'][w.k][1])[0]).double(); Cx = P['ref'][w.k][0].double(); Z = torch.linalg.inv(C.mT @ b.S.double() @ C + torch.diag_embed(1 - o)) * o[:, None] * o[..., None]; E = 2 * ((C @ Z) * (H @ C)).sum((1, 2)) - 2 * (Cx * (H @ Cx)).sum((1, 2)); print('  meV/atom: f32 formula', (w.energy_error() * 1e3).cpu().numpy().round(4), 'direct', (E / P['nat'] * 1e3).cpu().numpy().round(4))
    else: test(a[2], a[3:])
