#!/usr/bin/env python3
"""Which modes make a repeated step unstable (E20)? Linearized update T = dC_next/dC at the energy minimum inside the supports, fixed geometry, no mixing.
Largest |eigenvalues| of T by Arnoldi, for the full step, with frozen charges, and with the exact inverse overlap. For the worst mode: share that changes the density (0 = orbitals only mix among themselves, 1 = purely occupied-virtual),
charge moved, mean excitation energy, number of atoms involved.  Run: python3 modes_test.py <model file> <config>"""
import sys, time
import numpy as np, torch
from scipy.sparse.linalg import LinearOperator, eigs
import torch_dftb as D, lo_torch as L, stencil as S
from floor_test import minimum
from stability_test import load
dev, f8 = 'cuda', torch.float64


class Lin:
    def __init__(self, sk, c, mod, base, kw={}, frozen=False, Cs=None):
        z, x = c['z'], c['x']; self.m = c['mask'].to(f8); self.o = torch.ones(1, c['C'].shape[2], dtype=f8, device=dev); b = D.Batch(sk, z, x); self.g = None
        if Cs is None:
            with torch.no_grad(): C = L.run(b, c['C'], self.m, self.o, base, 60, exact=False, **S.SOLVER[1])[0][-1]
            C, self.g = minimum(b, C, self.m, self.o, base, 300); Cs = C / (C * (b.S @ C)).sum(1, keepdim=True).sqrt()
        self.C, self.b1 = Cs, b; self.b = D.Batch(sk, z.repeat(2, 1), x.repeat(2, 1, 1)); self.m2, self.o2 = self.m.repeat(2, 1, 1), self.o.repeat(2, 1); self.mod, self.kw = mod, dict(S.SOLVER[1], **kw); self.on = self.m[0] > 0
        with torch.no_grad():
            st = L.evaluate(b, Cs, self.o, exact=True); self.st = st
            if frozen: h = self.b.hscc; q = st['dq'].repeat(2, 1); self.b.hscc = lambda dq: h(q)
            self.F(Cs.repeat(2, 1, 1)); self.drift = float((self.F(Cs.repeat(2, 1, 1))[0] - Cs[0]).abs().max())
    def F(self, C): return L.run(self.b, C, self.m2, self.o2, self.mod, 1, depth=0, exact=False, **self.kw)[0][1]
    def mat(self, v):
        V = torch.zeros_like(self.C); V[0][self.on] = torch.as_tensor(np.real(v).ravel().copy(), device=dev, dtype=f8); h = 1e-5 / max(float(V.abs().max()), 1e-30)
        with torch.no_grad(): f = self.F(torch.cat([self.C + h * V, self.C - h * V])); return ((f[0] - f[1]) / (2 * h))[self.on].cpu().numpy()
    def modes(self, k=6):
        n = int(self.on.sum()); w, v = eigs(LinearOperator((n, n), matvec=self.mat, dtype=float), k=k, which='LM', ncv=40, tol=1e-3, maxiter=60, v0=np.random.default_rng(0).normal(size=n)); i = np.argsort(-abs(w)); return w[i], v[:, i]
    def describe(self, v):
        v = np.real(v * np.exp(-1j * np.angle(v[np.argmax(abs(v))]))); V = torch.zeros_like(self.C[0]); V[self.on] = torch.as_tensor(v, device=dev); b, C = self.b1, self.C[0]; Sm = b.S[0]; V = V / (V * (Sm @ V)).sum().sqrt(); h = 1e-5
        Hs = b.hscc(self.st['dq'])[0][0]; Li = torch.linalg.inv(torch.linalg.cholesky(Sm)); e, U = torch.linalg.eigh(Li @ Hs @ Li.T); U = Li.T @ U; no = C.shape[1]; R = U[:, :no].T @ Sm @ C; k = (U[:, no:].T @ Sm @ V) @ torch.linalg.inv(R); real = e[no:] < 55; k = k[real]; w = k**2; gap = e[no:][real][:, None] - e[None, :no]
        q = [L.evaluate(b, (C + s * h * V)[None], self.o, exact=True)['dq'][0] for s in (1, -1)]; dq = (q[0] - q[1]) / (2 * h); a = (V * (Sm @ V)).sum(1).reshape(-1, 4).sum(1).abs(); a = a / a.sum(); qa = dq.abs() / dq.abs().sum()
        return dict(phys=float(w.sum()), dq=float(dq.norm()), exc=float((w * gap).sum() / w.sum()), atoms=float(1 / (a**2).sum()), qatoms=float(1 / (qa**2).sum()), gap=float(e[no] - e[no - 1]))


if __name__ == '__main__':
    prac = 'practical' in sys.argv      # linearize at the state after 3 learned steps with mixing instead of the minimum
    base, M = load(sys.argv[1], dict(q.split('=') for q in sys.argv[2].split(','))); sk = D.SKTables(dev, f8); t0 = time.time()
    for c in S.test_cases():
        if c['kind'] != 'random' or c['name'] not in ('test_cyanine_like', 'test_dye', 'test_peptide', 'test_sugar', 'helicene'): continue
        Cs = None
        if prac:
            with torch.no_grad(): Cs = L.run(D.Batch(sk, c['z'], c['x']), c['C'], c['mask'].to(f8), torch.ones(1, c['C'].shape[2], dtype=f8, device=dev), M, 3, exact=False, **S.SOLVER[1])[0][-1]
        for lab, mod in (('14 numbers', base), ('learned', M)):
            for what, kw, fr in (('full', {}, False), ('charges frozen', {}, True), ('exact inverse', dict(zexact=True), False)):
                A = Lin(sk, c, mod, base, kw, fr, Cs)
                if Cs is None or (lab == '14 numbers' and what == 'full'): Cs = A.C; O = A.C[0].T @ A.b1.S[0] @ A.C[0]; print(f'{c["name"]}: {A.b1.N} atoms, {int(A.on.sum())} free coefficients, energy above exact {float(A.st["E"][0] - c["E"][0]) / A.b1.N * 1e3:.4f} meV/atom, gradient {A.g or 0:.0e}, eigenvalues of CtSC from {float(torch.linalg.eigvalsh(O)[0]):.2f}, start charges to 1 step: drift {A.drift:.1e}', flush=True)
                try: w, v = A.modes()
                except Exception as e: print(f'   {lab:11s} {what:15s} Arnoldi failed: {repr(e)[:80]}'); continue
                d = A.describe(v[:, 0]); print(f'   {lab:11s} {what:15s} eigenvalues ' + ' '.join(f'{x.real:+.2f}' + (f'{x.imag:+.2f}i' if abs(x.imag) > 0.01 else '') for x in w) + f' | worst: density-changing {d["phys"]:.2f}, charge moved {d["dq"]:.2f} on {d["qatoms"]:.0f} atoms, excitation {d["exc"]:.1f} eV (gap {d["gap"]:.1f}), {d["atoms"]:.0f} atoms', flush=True)
    print(f'{time.time() - t0:.0f} s')
