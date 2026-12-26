#!/usr/bin/env python3
"""Batched SCC-DFTB (s, p elements) in PyTorch, all on the GPU: H0, S from Slater-Koster tables, gamma, energy of a set of occupied orbitals, exact SCF for tests.
Molecules are padded to the same number of atoms; every atom has 4 AO slots (s, py, pz, px), unused slots have S = 1, H = BIG and are masked in C. Units eV, Å.
Run: python3 torch_dftb.py      compares H0, S, gamma and the self-consistent charges with our Rust engine (exported .npy)"""
import os, re
import numpy as np
import torch

HA, BOHR, BIG = 27.211386, 0.529177210903, 60.0
SK_DIR = os.environ.get('SK_DIR', '/home/prokophapala/SIMULATIONS/dftbplus/slakos/mio/mio-1-1')
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../debug/omm_local/npy')
ELEMS = ['H', 'C', 'N', 'O']; Q0 = {'H': 1., 'C': 4., 'N': 5., 'O': 6.}


def read_skf(a, b):
    """Table [grid, 10] = H(pp_s, pp_p, sp, ss), S(same) + spare; onsite (Ep, Es, U) if a = b. Row k belongs to r = (k + 1) * dr."""
    def nums(l):
        o = []
        for t in re.split(r'[,\s]+', l.strip()):
            if t: k, _, v = t.rpartition('*'); o += [float(v)] * (int(k) if k else 1)
        return o
    L = open(f'{SK_DIR}/{a}-{b}.skf').read().split('\nSpline')[0].split('\n'); h = nums(L[0]); i = 1; on = None
    if a == b: v = nums(L[1]); on = (v[1], v[2], v[6]); i = 2
    rows = [nums(l) for l in L[i + 1:i + 1 + int(h[1])]]; rows = [r for r in rows if len(r) == 20]; T = np.array(rows)
    return h[0], T[:, [5, 6, 8, 9, 15, 16, 18, 19]], on


def memory_guard(keep=2500):
    """Stops this process when less than `keep` MB of main memory is available: the computer is used for other work and has no swap."""
    import threading, time
    def free(): return next(int(l.split()[1]) // 1024 for l in open('/proc/meminfo') if l.startswith('MemAvailable'))
    if free() < keep + 1500: raise MemoryError(f'only {free()} MB of main memory available, {keep + 1500} MB needed to start')
    def watch():
        while True:
            if free() < keep: print(f'STOPPED: only {free()} MB of main memory left (limit {keep} MB)', flush=True); os._exit(3)
            time.sleep(0.2)
    threading.Thread(target=watch, daemon=True).start()


memory_guard()


class SKTables:
    def __init__(self, dev, dt=torch.float32):
        t = {(a, b): read_skf(a, b) for a in ELEMS for b in ELEMS}; self.dr = t[(ELEMS[1], ELEMS[1])][0]; assert all(abs(x[0] - self.dr) < 1e-9 for x in t.values())
        n = max(len(x[1]) for x in t.values()); T = np.zeros((len(ELEMS), len(ELEMS), n + 60, 8))
        for i, a in enumerate(ELEMS):
            for j, b in enumerate(ELEMS): x = t[(a, b)][1]; T[i, j, :len(x)] = x
        T[..., :4] *= HA; self.T = torch.tensor(T, dtype=dt, device=dev); self.n = n
        self.es = torch.tensor([t[(a, a)][2][1] * HA for a in ELEMS], dtype=dt, device=dev); self.ep = torch.tensor([0.0 if a == 'H' else t[(a, a)][2][0] * HA for a in ELEMS], dtype=dt, device=dev)
        self.U = torch.tensor([t[(a, a)][2][2] for a in ELEMS], dtype=dt, device=dev); self.rmax = (n - 1) * self.dr * BOHR
        x = np.arange(6) - 2.0; self.w = torch.tensor(np.linalg.inv(np.vander(x, 6, increasing=True)), dtype=dt, device=dev)                 # 6-point Lagrange interpolation as polynomial coefficients

    def lookup(self, za, zb, r):
        s = r / BOHR / self.dr - 1.0; k = s.floor().long().clamp(2, self.n + 50); f = s - k; p = torch.stack([f**i for i in range(6)], -1) @ self.w
        return sum(self.T[za, zb, k + i - 2] * p[..., i, None] for i in range(6)) * (r < self.rmax)[..., None]


def gamma(r, U1, U2):
    """SCC gamma [eV]; r in Å, U in Ha."""
    r = r / BOHR; t1, t2 = 3.2 * U1, 3.2 * U2; same = (U1 - U2).abs() < 1e-5; t = 0.5 * (t1 + t2); e = torch.exp(-t * r) * (1 / r + 0.6875 * t + 0.1875 * r * t**2 + 0.02083333333 * r * r * t**3)
    d = torch.where(same, torch.ones_like(t1), t1**2 - t2**2)
    g = lambda a, b, d: torch.exp(-a * r) * (0.5 * b**4 * a / d**2 - (b**6 - 3 * b**4 * a**2) / (r * d**3))
    return HA * (1 / r - torch.where(same, e, g(t1, t2, d) + g(t2, t1, -d)))


class Batch:
    """z [B, N] element index (-1 = padding), x [B, N, 3] Å."""
    def __init__(self, sk, z, x):
        self.sk, self.z, self.x = sk, z, x; B, N = z.shape; self.B, self.N = B, N; real = z >= 0; zz = z.clamp(min=0); dt, dev = x.dtype, x.device; self.real = real
        eye = torch.eye(N, dtype=torch.bool, device=dev); d = x[:, None] - x[:, :, None]; pair = real[:, :, None] & real[:, None] & ~eye; r = torch.where(pair, d.norm(dim=-1), torch.full_like(d[..., 0], 99.0)); self.r, self.d = r, d      # d[a, b] = b - a
        u = (d / r[..., None])[..., [1, 2, 0]]; za, zb = zz[:, :, None].expand(B, N, N), zz[:, None].expand(B, N, N); self.u = u
        P, R = sk.lookup(za, zb, r), sk.lookup(zb, za, r); M = torch.zeros(B, N, N, 2, 4, 4, dtype=dt, device=dev); I = torch.eye(3, dtype=dt, device=dev); uu = u[..., :, None] * u[..., None, :]
        hp = (zz != 0).to(dt); pa, pb = hp[:, :, None, None], hp[:, None, :, None]
        for k in (0, 1):
            pps, ppp, sp, ss = P[..., 4 * k:4 * k + 4].unbind(-1); ps = R[..., 4 * k + 2]
            M[..., k, 0, 0] = ss; M[..., k, 0, 1:] = sp[..., None] * u * pb; M[..., k, 1:, 0] = -ps[..., None] * u * pa; M[..., k, 1:, 1:] = ((pps - ppp)[..., None, None] * uu + ppp[..., None, None] * I) * pa[..., None] * pb[..., None]
        ao = torch.stack([real, real & (z != 0), real & (z != 0), real & (z != 0)], -1).reshape(B, 4 * N); self.ao = ao.to(dt)
        on = torch.where(ao, torch.stack([sk.es[zz]] + [sk.ep[zz]] * 3, -1).reshape(B, 4 * N), torch.full((B, 4 * N), BIG, dtype=dt, device=dev))
        f = lambda k: M[..., k, :, :].permute(0, 1, 3, 2, 4).reshape(B, 4 * N, 4 * N); self.H0 = f(0) + torch.diag_embed(on); self.S = f(1) + torch.eye(4 * N, dtype=dt, device=dev); self.onsite = on
        U = sk.U[zz]; g = gamma(r, U[:, :, None].expand(B, N, N), U[:, None].expand(B, N, N)); self.gam = torch.where(pair, g, torch.zeros_like(g)) + torch.diag_embed(torch.where(real, U * HA, torch.zeros_like(U)))
        self.q0 = torch.where(real, torch.tensor([Q0[e] for e in ELEMS], dtype=dt, device=dev)[zz], torch.zeros_like(U)); self.nocc = (self.q0.sum(1) / 2).round().long()

    def atoms(self, v): return v.reshape(self.B, self.N, 4, *v.shape[2:]).sum(2)                                           # AO -> atom

    def hscc(self, dq): v = (self.gam @ dq[..., None])[..., 0].repeat_interleave(4, 1); return self.H0 + 0.5 * self.S * (v[:, :, None] + v[:, None]), v

    def exact(self, iters=60, tol=1e-6, dq=None):
        """Self-consistent occupied eigenvectors (padded columns = 0), energy. Only for tests and starting states."""
        m = int(self.nocc.max()); occ = (torch.arange(m, device=self.x.device)[None] < self.nocc[:, None]).to(self.x.dtype)[:, None]; L = torch.linalg.cholesky(self.S); Li = torch.linalg.inv(L); dq = torch.zeros_like(self.q0) if dq is None else dq; hd, hr = [], []
        for it in range(iters):
            F = Li @ self.hscc(dq)[0] @ Li.mT; e, U = (q.to(F.device) for q in torch.linalg.eigh(F.cpu())) if self.B == 1 else torch.linalg.eigh(F); C = (Li.mT @ U)[:, :, :m] * occ; r = self.atoms(2 * (C * (self.S @ C)).sum(-1)) - self.q0 - dq
            if r.abs().max() < tol: break
            hd.append(dq); hr.append(r); hd, hr = hd[-6:], hr[-6:]; dq = dq + 0.3 * r
            if len(hr) > 1:
                dR = torch.stack([r - y for y in hr[:-1]], -1); dD = torch.stack([hd[-1] - y for y in hd[:-1]], -1); G = dR.mT @ dR; G = G + 1e-9 * (G.diagonal(dim1=1, dim2=2).sum(-1)[:, None, None] + 1e-30) * torch.eye(G.shape[-1], device=G.device, dtype=G.dtype)
                dq = dq - ((dD + 0.3 * dR) @ torch.linalg.solve(G, dR.mT @ r[..., None]))[..., 0]
        self.scf_residual = float(r.abs().max()); self.gap = torch.gather(e, 1, self.nocc[:, None])[:, 0] - torch.gather(e, 1, self.nocc[:, None] - 1)[:, 0]; dq = dq + r; self.dq = dq
        return C, 2 * (C * (self.H0 @ C)).sum((1, 2)) + 0.5 * (dq * (self.gam @ dq[..., None])[..., 0]).sum(1)


def load(name, g=0):
    d = f'{ROOT}/{name}/g{g}/'; z = [ELEMS.index(s) for s in open(d + 'species.txt').read().split()]; return dict(name=name, z=np.array(z), x=np.load(d + 'x.npy'), lewis=np.load(d + 'lewis.npy'), home=np.load(d + 'home.npy').astype(int), q=np.load(d + 'q.npy'))


def make_batch(sk, mols, dev, dt, xs=None, N=None):
    N = N or max(len(m['z']) for m in mols); z = -np.ones((len(mols), N), int); x = np.zeros((len(mols), N, 3))
    for i, m in enumerate(mols): n = len(m['z']); z[i, :n] = m['z']; x[i, :n] = m['x'] if xs is None else xs[i]
    return Batch(sk, torch.tensor(z, device=dev), torch.tensor(x, dtype=dt, device=dev))


if __name__ == '__main__':
    dev = 'cuda'; dt = torch.float64; sk = SKTables(dev, dt)
    for name in ('guanine-cytosine', 'PTCDA', 'helicene'):
        m = load(name, 1 if name != 'x' else 0); b = make_batch(sk, [m], dev, dt); d = f'{ROOT}/{name}/g1/'; rp, ci = np.load(d + 'row_ptr.npy'), np.load(d + 'col_idx.npy'); br = np.repeat(np.arange(len(m['z'])), np.diff(rp).astype(int)); n = b.N; real = b.ao[0].cpu().numpy() > 0; out = []
        for f, A, s in (('h0', b.H0, HA), ('s', b.S, 1.0)):
            F = np.zeros((n, n, 4, 4)); F[br, ci] = np.load(d + f + '.npy') * s; D = (A[0].cpu().numpy() - F.transpose(0, 2, 1, 3).reshape(4 * n, 4 * n))[np.ix_(real, real)]; out.append(np.abs(D).max())
        C, E = b.exact(); print(f'{name:17s} max error H0 {out[0]:.1e} eV, S {out[1]:.1e}, gamma {np.abs(b.gam[0].cpu().numpy() - np.load(d + "gamma.npy") * HA).max():.1e} eV, charges {np.abs((b.dq + b.q0)[0].cpu().numpy() - m["q"]).max():.1e} e, SCF residual {b.scf_residual:.0e}, gap {float(b.gap[0]):.2f} eV')
