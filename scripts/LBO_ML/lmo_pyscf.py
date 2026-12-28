#!/usr/bin/env python3
"""Validation in full DFT: the learned orbital step inside the shadow method of ~/git/pyscf (pyscf/scf/shadow.py, one Fock build per geometry). The diagonalization of F[D_in] is replaced by ONE learned step on localized orbitals; density mixing, energy and forces are those of ShadowScanner.
Basis gth-szv (s on H; s, p on C, N, O) with ccECP: the forces of pyscf 2.13 with GTH pseudopotentials are wrong (E54). Small closed-shell molecules only; the first geometry is a normal SCF.
Purpose: does the step work with a real self-consistent functional? NOT speed: in a small molecule the diagonalization costs nothing, the Fock matrix and the forces cost everything.
Run: python3 lmo_pyscf.py <network> <xc> <SMILES> ...       relaxation with converged SCF, shadow and shadow + learned step; same start, same optimizer"""
import importlib.util, os, sys, time
import numpy as np, torch
import train_multi as T
import pyscf.scf
from pyscf import dft, gto
D, L, TP, dev, f4 = T.D, T.L, T.TP, T.dev, T.f4; FORK = os.environ.get('PYSCF_FORK', os.path.expanduser('~/git/pyscf')) + '/pyscf/scf/'


def fork(n):                                                            # only these two files; the compiled libraries of the fork clash with the MKL of this environment
    s = importlib.util.spec_from_file_location('pyscf.scf.' + n, FORK + n + '.py'); m = importlib.util.module_from_spec(s); sys.modules['pyscf.scf.' + n] = m; s.loader.exec_module(m); return m


fork('dm_extrapolate'); SH = fork('shadow')


class LMOScanner(SH.ShadowScanner):
    """ShadowScanner with a learned step instead of the diagonalization. lewis: start for the localization, home: atoms of each orbital, from molecules.record."""
    def __init__(self, mf, z, lewis, net, shift, eps=1e-5, **k):
        super().__init__(mf, **k); self.net, self.sh, self.eps = net, shift, eps; self.lew, self.home = lewis; self.z = torch.tensor(z, device=dev)[None]; n = len(z); off = np.cumsum([0] + [1 if q == 0 else 4 for q in z]); self.a4 = np.concatenate([4 * i + np.arange(1 if z[i] == 0 else 4) for i in range(n)]); self.ao = np.concatenate([[off[i]] + ([off[i] + 2, off[i] + 3, off[i] + 1] if z[i] else []) for i in range(n)]); self.n4 = 4 * n
        self.no = mf.mol.nelectron // 2; self.q0 = torch.tensor([[1., 4., 5., 6.][q] for q in z], device=dev, dtype=f4)[None]; self.occ = torch.ones(1, self.no, device=dev); self.s = None; self.diag = False; self.n_step = 0; self.worst = 0.0

    def batch(self, F):
        H, S = np.diag(np.full(self.n4, float(D.BIG))), np.eye(self.n4); i, o = np.ix_(self.a4, self.a4), np.ix_(self.ao, self.ao); S[i] = self.S[o]; H[i] = np.asarray(F)[o] * D.HA + self.sh * self.S[o]; t = lambda v: torch.tensor(v, device=dev, dtype=f4)[None]; return T.Fixed(self.z, t(self.mf.mol.atom_coords() * D.BOHR), t(H), t(S), self.q0)

    def _scf(self, *a, **k):
        self.diag = True; e = super()._scf(*a, **k); self.diag = False; b = self.batch(self.F); C = np.zeros((self.n4, self.no)); C[self.a4] = self.mf.mo_coeff[:, :self.no][self.ao]; C = torch.tensor(C, device=dev)[None]; b8 = T.Fixed(self.z, b.x.double(), b.H0.double(), b.S.double(), self.q0.double()); o = self.occ.double(); C = L.localize(b8, C, torch.tensor(self.lew, device=dev)[None], o)
        self.mask = (L.support(b8, C, b8.H0, self.eps, torch.tensor(self.home, device=dev)[None]).repeat_interleave(4, 1) * b8.ao[..., None]).to(f4); C = C.to(f4) * self.mask; self.r0 = b.r; self.s = TP.State(b.x, C, b.atoms(2 * (C * (b.S @ C)).sum(-1)) - b.q0, C); return e

    def energy(self, Din):
        if self.diag or self.s is None: return super().energy(Din)
        mf = self.mf; self.h, self.S = mf.get_hcore(), mf.get_ovlp(); self.F, E = self.fock(Din); b = self.batch(self.F); new = float((b.x - self.s.x).abs().max()) > 1e-6
        with torch.no_grad(): _, _, r, _ = TP.step(self.s, b, self.r0, self.mask, self.occ, self.net, new)
        if not new: del self.s.C[1], self.s.q[1]                        # a second step at the same geometry replaces the first
        self.n_step += 1; self.worst = max(self.worst, float(r.abs().max())); C = np.zeros((len(self.S), self.no)); C[self.ao] = self.s.C[0][0].double().cpu().numpy()[self.a4]; w, V = np.linalg.eigh(C.T @ self.S @ C); C = C @ (V / np.sqrt(w)) @ V.T; e, U = np.linalg.eigh(C.T @ self.F @ C)       # levels inside the occupied space, for the forces
        mf.mo_energy, mf.mo_coeff, mf.mo_occ = e, C @ U, np.full(self.no, 2.); self.D, self.Do = np.asarray(Din), np.asarray(mf.make_rdm1()); self.res = abs(self.Do - self.D).max(); mf.converged, mf.e_tot = True, E + np.vdot(self.F, self.Do - self.D) + mf.energy_nuc(); return mf.e_tot


def relax(mol, scan, count, fmax=0.03, steps=60):
    from ase import Atoms; from ase.calculators.calculator import Calculator, all_changes; from ase.optimize import BFGS
    class C(Calculator):
        implemented_properties = ['energy', 'forces']
        def calculate(self, atoms=None, properties=None, system_changes=all_changes): super().calculate(atoms, properties, system_changes); e, g = scan(mol.set_geom_(atoms.positions, unit='Ang', inplace=False)); self.results = dict(energy=e * D.HA, forces=-g * D.HA / D.BOHR)
    a = Atoms([mol.atom_symbol(i) for i in range(mol.natm)], mol.atom_coords() * D.BOHR, calculator=C()); t = time.time(); opt = BFGS(a, logfile=None); ok = opt.run(fmax, steps); return a, opt.nsteps + 1, count(), time.time() - t, ok


if __name__ == '__main__':
    from molecules_rich import job; name, xc = sys.argv[1:3]; net = T.network(name); mod = net.base if net.only else net; sh = T.shift('wb97x' if xc not in ('pbe',) else 'pbe') if not net.raw else 0.0; print(f'network {name}, {xc}, shift {sh:.2f} eV')
    for smi in sys.argv[3:]:
        _, m, why = job((smi, 'dft', smi)); assert m, why; x = m['x'] + np.random.default_rng(3).normal(size=m['x'].shape) * 0.05; mol = gto.M(atom=[('HCNO'[q], p) for q, p in zip(m['z'], x)], basis='gth-szv', ecp='ccecp', verbose=0)
        def mf(): f = dft.RKS(mol).density_fit(); f.xc = xc; f.grids.level = 2; return f
        def exact(g): f = mf(); f.reset(g); f.conv_tol = 1e-9; e = f.kernel(); n = f.nuc_grad_method(); return e, n.kernel()
        fs = mf(); n = [0]; fs.callback = lambda e: n.__setitem__(0, n[0] + 1); fg = fs.nuc_grad_method().as_scanner(); s1 = SH.ShadowScanner(mf()); s2 = LMOScanner(mf(), m['z'], (m['lewis'], m['home']), mod, sh); print(f'{smi}: {len(x)} atoms', flush=True)
        for lab, sc, cnt in (('converged SCF', fg, lambda: n[0]), ('shadow', s1, lambda: s1.n_fock), ('shadow + learned step', s2, lambda: s2.n_fock)):
            try: a, ng, nf, t, ok = relax(mol, sc, cnt)
            except Exception as e: print(f'  {lab:22s} FAILED {repr(e)[:150]}', flush=True); continue
            e, g = exact(mol.set_geom_(a.positions, unit='Ang', inplace=False)); print(f'  {lab:22s} {ng:3d} geometries, {nf:3d} Fock builds, {t:5.1f} s, exact energy {e * D.HA:.4f} eV, exact largest force {np.linalg.norm(g, axis=1).max() * D.HA / D.BOHR:.3f} eV/Å' + ('' if ok else '  NOT CONVERGED') + (f', learned steps {s2.n_step}, full SCF {s2.n_scf}, overlap defect {s2.worst:.3f}' if sc is s2 else ''), flush=True)
