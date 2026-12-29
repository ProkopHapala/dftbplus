#!/usr/bin/env python3
"""Error of the forces of `lmo_bench` against exact ones: self-consistent DFTB by diagonalization in f64 on the CPU (mio-1-1, same H0, S, gamma and repulsion model), at chosen geometries of a path.
What is compared: the engine makes ONE learned electronic step per geometry with extrapolated orbitals and charges, f32; the reference is converged (charges to 1e-8 e). rms = sqrt(mean over atoms of |dF|^2), as rms() of lmo_cl.py.
  python3 exact_forces.py ref  <path file> <out.npz> <geometries, e.g. 5,50,150>     exact forces [eV/Å], energies, gaps; geometries already in out.npz are kept
  python3 exact_forces.py cmp  <out.npz> <forces file of lmo_bench> [...]            table: one line per file and geometry
  python3 exact_forces.py test <path file> <geometry>                               exact forces against differences of the energy (3 coordinates)
Path file: `path=<file>` of lmo_bench ("natoms ngeometries warm", symbols, coordinates). Forces file: `forces=<file>`; a run that failed has fewer geometries.
Memory about 0.5 GB for 400 atoms, grows with N^2: at most 500 atoms accepted."""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''; [os.environ.setdefault(k, '2') for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')]
import numpy as np, scipy.linalg as sl, torch
import torch_dftb as D, relax_test as RT
torch.set_num_threads(2); f8 = torch.float64; RT.dev = 'cpu'; NMAX = 500


def read_path(fn):
    with open(fn) as h: n, nf, _ = map(int, h.readline().split()); sym = h.readline().split(); x = np.loadtxt(h)
    assert len(sym) == n and x.shape == (n * nf, 3), f'{fn}: {n} atoms, {nf} geometries announced, {len(sym)} symbols and coordinates {x.shape} found'; return np.array([D.ELEMS.index(s) for s in sym]), x.reshape(nf, n, 3)


class Exact:
    def __init__(self, z):
        assert len(z) <= NMAX, f'{len(z)} atoms, at most {NMAX}'; self.z = z; self.zt = torch.tensor(z)[None]; self.sk = D.SKTables('cpu', f8); self.rep = RT.Repulsion(); self.dq = np.zeros(len(z))

    def scf(self, x, tol=1e-8, iters=100):
        """Orbitals, eigenvalues, charges, energy, gap; charges of the last call are the start."""
        with torch.no_grad(): b = D.Batch(self.sk, self.zt, torch.tensor(x)[None])
        p = b.ao[0].numpy() > 0; H0, S = (M[0].numpy()[np.ix_(p, p)] for M in (b.H0, b.S)); g = b.gam[0].numpy(); q0 = b.q0[0].numpy(); at = np.repeat(np.arange(len(x)), 4)[p]; m = int(b.nocc[0]); q = self.dq; hq, hr = [], []
        for it in range(iters):
            v = (g @ q)[at]; e, C = sl.eigh(H0 + 0.5 * S * (v[:, None] + v), S, subset_by_index=[0, m]); C = C[:, :m]; r = np.bincount(at, 2 * (C * (S @ C)).sum(1), len(x)) - q0 - q
            if abs(r).max() < tol: break
            hq.append(q); hr.append(r); hq, hr = hq[-7:], hr[-7:]; q = q + 0.3 * r
            if len(hr) > 1: dR = np.array([r - y for y in hr[:-1]]).T; dQ = np.array([hq[-1] - y for y in hq[:-1]]).T; q = q - (dQ + 0.3 * dR) @ np.linalg.lstsq(dR, r, rcond=1e-10)[0]
        else: raise RuntimeError(f'SCF not converged after {iters} iterations: largest charge error {abs(r).max():.1e}, gap {e[m] - e[m - 1]:.3f} eV')
        self.dq = q; E = 2 * np.vdot(C, H0 @ C) + 0.5 * q @ g @ q + float(self.rep(self.zt[0], torch.tensor(x))); return p, C, e[:m], q, E, e[m] - e[m - 1]

    def forces(self, x):
        """-dE/dx at fixed density D = 2 C C^T, W = 2 C e C^T, charges: tr D dH0 + tr (D (v_a + v_b) / 2 - W) dS + dq dgamma dq / 2 + repulsion."""
        p, C, e, q, E, gap = self.scf(x); full = lambda M: (lambda F: (F.__setitem__(np.ix_(p, p), M), torch.tensor(F))[1])(np.zeros((len(p), len(p)))); y = torch.tensor(x, requires_grad=True); b = D.Batch(self.sk, self.zt, y[None]); P = 2 * C @ C.T; v = (b.gam[0].detach().numpy() @ q).repeat(4)[p]; qt = torch.tensor(q)
        L = (full(P) * b.H0[0]).sum() + (full(P * 0.5 * (v[:, None] + v) - 2 * (C * e) @ C.T) * b.S[0]).sum() + 0.5 * qt @ b.gam[0] @ qt + self.rep(self.zt[0], y); return -torch.autograd.grad(L, y)[0].numpy(), E, gap


def reference(path, out, ks):
    z, X = read_path(path); s = Exact(z); r = dict(np.load(out)) if os.path.exists(out) else {}
    if r and (r['x0'].shape != X[0].shape or abs(r['x0'] - X[0]).max() > 1e-6): raise ValueError(f'{out} belongs to another path than {path}')
    r['x0'] = X[0]
    for k in ks:
        if f'F{k}' in r: continue
        F, E, gap = s.forces(X[k]); r[f'F{k}'], r[f'E{k}'], r[f'gap{k}'] = F, E, gap; print(f'geometry {k}: exact energy {E / len(z):.6f} eV/atom, gap {gap:.2f} eV, rms force {rms(F):.3f}, sum of forces {abs(F.sum(0)).max():.1e} eV/Å', flush=True)
        np.savez(out, **r)


def rms(d): return float(np.sqrt((d**2).sum(-1).mean()))


def compare(ref, files):
    r = np.load(ref); ks = sorted(int(k[1:]) for k in r.files if k[0] == 'F'); n = len(r['x0']); print('rms / largest force error [eV/Å] at geometry ' + '  '.join(f'{k:>15d}' for k in ks) + '     mean rms')
    for f in files:
        F = np.loadtxt(f); F = F.reshape(-1, n, 3); e = [(rms(d), np.linalg.norm(d, axis=1).max()) if k < len(F) and np.isfinite(d := F[k] - r[f'F{k}']).all() else None for k in ks]; ok = [q[0] for q in e if q]
        print(f'{os.path.basename(f):44s} ' + '  '.join(f'{q[0]:7.5f} {q[1]:7.4f}' if q else '      -       -' for q in e) + (f'   {np.mean(ok):.5f} ({len(ok)} of {len(ks)})' if ok else '   FAILED before'))


def test(path, k, h=1e-3):
    z, X = read_path(path); s = Exact(z); F = s.forces(X[k])[0]
    for i, c in ((0, 0), (len(z) // 3, 1), (len(z) // 2, 2)):
        def E(d): x = X[k].copy(); x[i, c] += d; return s.scf(x, tol=1e-10)[4]
        n = -(E(h) - E(-h)) / (2 * h); print(f'geometry {k}, atom {i}, axis {c}: force {F[i, c]:.6f}, from energies {n:.6f}, difference {F[i, c] - n:.1e} eV/Å')


if __name__ == '__main__':
    a = sys.argv[2:]; dict(ref=lambda: reference(a[0], a[1], [int(k) for k in a[2].split(',')]), cmp=lambda: compare(a[0], a[1:]), test=lambda: test(a[0], int(a[1])))[sys.argv[1]]()
