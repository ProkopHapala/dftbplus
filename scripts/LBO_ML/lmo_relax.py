#!/usr/bin/env python3
"""
lmo_relax.py - geometry relaxation with LOCALIZED occupied orbitals: no diagonalization, no SCF loop.
Conceptual reference code (NumPy only). Clarity first; matrices are dense, sparsity is marked [SPARSE].

=====================================================================================================
0. THE IDEA
=====================================================================================================
Any guess of the wavefunction is allowed (old orbitals, learned operator, chemical intuition...) as
long as we can cheaply
    (1) MEASURE its error, and
    (2) make a SYSTEMATIC STEP towards the solution that is guaranteed to go downhill.
A guess can then only save iterations; it can never spoil the result.

Unknowns: occupied localized orbitals (LMOs)  psi_i = sum_mu C_mu,i phi_mu,  i = 1..m = Nel/2.
They are NOT eigenvectors and need NOT be orthogonal. Only their SPAN has physical meaning.

    O = C^T S C                      overlap of the LMOs                        (m x m)
    Y = C O^-1                       dual orbitals                              (n x m)
    P = C O^-1 C^T = C Y^T           density matrix; PSP = P and Tr(PS) = m hold BY CONSTRUCTION,
                                     so there is nothing to purify              [1,2]

Total energy, a function of positions R and coefficients C TOGETHER (SCC-DFTB2-like):

    E(R,C) = 2 Tr[P H0] + 1/2 sum_AB q_A gamma_AB q_B + E_rep                                    (1)
    q_A = 2 sum_{mu in A} (PS)_mu,mu - Z_A ,   V_A = sum_B gamma_AB q_B
    H   = H0 + 1/2 S_mu,nu (V_mu + V_nu)                                                         (2)

(1) MEASURE.  Gradient with respect to C (derive from dP; the charge term is already inside H):

    Res = H C - S C (O^-1 C^T H C)     "how far is H*psi from staying inside the occupied span"  (3)
    dE/dC = 4 Res O^-1                                                                           (4)

    Res = 0  <=>  span(C) is an invariant subspace of H. This is the orbital version of
    FPS - SPF = 0 and it needs neither P nor eigenvalues. Estimated energy error of orbital i:

    err_i = 2 g_i^T M_i g_i  [eV],  g = Res O^-1,  M_i = approximate inverse of (H - e_i S), eq. (6)  (5)

    For fixed H and exact M this is the second-order energy error 2 sum_a |H_ai|^2/(e_a - e_i).
    With an approximate M it is an ESTIMATE, not a strict bound.

(2) STEP.   dC_i = -M_i (dE/dC)_i / 4   with M_i symmetric positive (semi)definite.
    Then <dE/dC, dC> <= 0 always, and a line search on the TOTAL energy (1) gives monotonic descent.
    That includes the charges, so there is no separate SCF cycle and no charge sloshing divergence.
    Direct minimization vs. SCF convergence theory: [3]. Same philosophy as OT in CP2K: [2].

    What "guaranteed" does and does not mean:
      + the energy never goes up; the iteration ends in a stationary point; E(C) >= E_exact always
      - it needs a HOMO-LUMO gap; the rate degrades as the gap closes
      - a stationary point can have a wrong occupation  -> aufbau_check() at the very end
      - with truncated orbitals we converge to the best TRUNCATED solution, E_trunc >= E_exact, and
        truncation can create extra shallow minima [4,5] -> tail_correction() measures the rest

=====================================================================================================
1. WHY LOCALIZED ORBITALS, AND NOT P OR CANONICAL ORBITALS?
=====================================================================================================
  canonical MOs : signs, order and mixing of (near-)degenerate states are arbitrary and jump between
                  geometries -> bad learning target; also delocalized -> dense.
  P             : unique and smooth, but n x n and the constraint PSP=P must be repaired.
  LMOs          : constraint built in (O^-1), only m columns with k ~ 20-60 nonzeros each, labelled by
                  chemistry (C-C sigma, C-H sigma, lone pair, pi) -> transferable -> good ML target.
                  Price: not unique. We fix the choice by STARTING local and only making local moves.
  P is never needed as a full matrix. Charges need only rows of C, Y and SC, and forces need P_mu,nu
  only for atom pairs where S or H0 is nonzero:  P = C Y^T restricted to that pattern.

"Deep = frozen, frontier = active":
  A subtle point: an LMO is a MIXTURE of canonical orbitals, so a sigma LMO is not "a low eigenvalue".
  The idea still works, because the correction is dC ~ Res_i/(e_a - e_i): sigma LMOs have a big
  denominator and a rigid environment. So we do not freeze by label, we freeze by MEASURED ERROR:
  orbital i is updated only when err_i > its share of the tolerance. Frozen orbitals still rotate
  rigidly with their atoms, as in the frozen strictly-localized-bond-orbital method [6].
  Freezing by a threshold on |F_ia|, with automatic unfreezing, is used in iOI [7].

=====================================================================================================
2. CONFINEMENT
=====================================================================================================
Fireball/SIESTA confine ATOMIC orbitals in the atom; here we confine MOLECULAR orbitals. Three levels:
  (a) HARD support: psi_i lives only on atoms within r_i of its centre(s). Fixed sparsity pattern.
      (absolutely/compact localized MOs [4]; localization regions of orbital minimization [5])
  (b) SOFT in the PRECONDITIONER: W_i = lam*(d/r_i)^4 is added to the matrix that we invert. Tails
      then grow slowly, but the converged answer is UNCHANGED, because Res contains no W.  (default)
  (c) SOFT in the ENERGY: add w_i = <psi_i|W_i|psi_i>/<psi_i|psi_i>. This is the true analogue of
      Fireball; it selects the most compact orbitals but BIASES the energy, so it must be switched
      off at the end (parameter `bias`). BigDFT optimizes its support functions with a confining
      potential of this kind [8]; an L1 penalty is another route ("compressed modes") [9].
  sigma ("deep") orbitals get small r_i and strong W; pi and lone pairs ("frontier") large r_i, weak W.

  (d) NO RADII AT ALL: adapt_support() lets the residual choose the atoms of each orbital, with ONE energy
      tolerance eps for the whole system. Tests at eps = 1e-3 eV: 0.4-0.5 meV/atom with ~26-29 AOs per
      orbital (decane, C12 polyene); fixed radii of similar average size gave 0.8 and 6.4 meV/atom.
  Note: multiplying C by a smooth envelope f(d) does NOTHING to the solution as long as f > 0, because C is
  free and absorbs it (it only changes the preconditioner). To vanish smoothly at r_c one needs an ENERGY term
  that diverges there, e.g. the SIESTA form  V0 exp[-(r_c-r_i)/(r-r_i)]/(r_c-r)  in place of W in (c), and
  then also the force term -dW/dR, which is not implemented here.

KNOWN PITFALL [4]: when supports overlap, mixing of two occupied LMOs that both almost fit in the same
region hardly changes E. These "nearly invariant modes" have tiny curvature and ruin convergence.
Cure (as in [4], simplified): remove local directions that already lie in the occupied space, eq. (6).
The threshold p_cut trades accuracy for safety. Small tests here (butane, butadiene, hexatriene) converged
equally fast for p_cut = 0.5 ... 0.999, but 0.5-0.7 cost 0.05-0.1 eV, so the default is 0.97. Real basis sets
with polarization functions may need a lower value.

=====================================================================================================
3. WHY LAZY ELECTRONS ARE GOOD FOR RELAXATION (and extrapolation is dangerous)
=====================================================================================================
Let C lag behind its optimum C*(R) by a time tau:  C = C* - tau C*_R v.  With C*_R = -E_CC^-1 E_CR:

    F(R,C) = F_BO(R) - tau [E_RC E_CC^-1 E_CR] v + O(tau^2)                                      (7)

The bracket is positive semidefinite, so electrons that lag behind act as FRICTION: a feature.
Extrapolating beyond C* means tau < 0, which HEATS the system. So a learned guess should rather
undershoot than overshoot. (First-order argument for a uniform lag; not a theorem for every update.)
Moreover F(R,C) below is the EXACT derivative -dE(R,C)/dR at fixed C, for ANY C, converged or not.
Hence electrons and atoms descend on ONE common function E(R,C), and E(R,C) >= E_BO(R).

=====================================================================================================
4. COST   (n = basis size, m = occupied ~ n/2.5, k = nonzeros per LMO)
=====================================================================================================
  operation                 this file    production
  S*C, H*C                  n^2 m        n m k  = O(n^2)   dense H,S times SPARSE C.
                                                           This helps even if H and S are NOT sparse!
  O = C^T(SC), C^T(HC)      n m^2        m^2 k  = O(n^2)   only overlapping pairs: O(n)
  O^-1                      m^3          m^3/3 Cholesky ~ n^3/50, or 1-2 Newton-Schulz steps
                                         Z <- Z(2I - O Z) from the previous Z, or the OMM functional
                                         2Tr[(2I-O) C^T H C] with shifted H, which avoids O^-1 [5]
  SC*(O^-1 C^T H C)         n m^2        THE remaining cubic term: O^-1 C^T H C decays with distance
                                         -> keep only neighbouring orbital pairs: O(n m)
  preconditioners           m k^3        m small dense blocks: ideal for BATCHED GPU routines
  charges, P_mu,nu, forces  n^2 m        n k, (pairs) k
  GPU advice: do NOT use a general sparse format. Store C as a dense (m, kmax) array plus an index
  array (m, kmax), sort orbitals by size, and use gather + batched GEMM. MOPAC/MOZYME [10,11] shows
  that LMOs work for semiempirical Hamiltonians, but its sparse Jacobi rotations suit CPUs, not GPUs.
  Sparse-C DFTB with occupied-virtual Jacobi rotations: [12].

=====================================================================================================
5. WHERE MACHINE LEARNING ENTERS (all of it is optional and safe)
=====================================================================================================
  [ML-1] initial LMOs       lewis_orbitals(): replace hand-made hybrids by coefficients predicted in
                            the local bond frame, per orbital type. Small equivariant net or a table.
  [ML-2] change of LMOs     LearnedStep: dC_i = sum_p a[type(i),p] B_p,i , where B_p are covariant
                            vectors made from the residual. Scalars a -> rotational covariance is free.
                            Now: a few numbers per type, fitted on the fly. Next: a = MLP(invariants of
                            the environment: e_i, |Res_i|, distances, charges, bond orders).
  [ML-3] preconditioner     M_i = L_i L_i^T with learned L_i: SPD by construction, so convergence
                            stays guaranteed even for a bad network. Probably the best target of all.
  [ML-4] radii r_i, lam_i   predict which orbitals need long tails.
  Training loss: use the ENERGY error (5) after the step, not |C - C_ref|; C_ref is not unique, and
  small matrix errors do not imply fewer iterations.
  SAFETY: guesses are compared by their variational energy and the lowest one wins (see relax()).

=====================================================================================================
6. STATUS (short tests: 6-32 atoms, 3 starting geometries each, toy Hamiltonian)
=====================================================================================================
  - lazy electrons (eq. 8) need 3-7 times fewer energy evaluations than tightly converged ones, and reach
    the same energies;
  - LearnedStep removes most remaining iterations, but computing its features costs about as much as it
    saves, and it is hardly better than its physics prior (1,1,0). It is a SLOT for a real model, not a
    result. To win, a model must replace B_2 (one H application) by something cheaper;
  - sigma orbitals need fewer updates than pi in conjugated chains, but in small molecules, where all atoms
    move, the difference is modest (factor ~2). Expect more when only part of a big system relaxes;
  - not tested: timing against diagonalization, GPUs, n > 100, bond breaking, charged or metallic systems.
    Bond breaking changes the orbital centres/types: rebuild them (SCDM [13]) when err_i jumps.
  Run:  python lmo_relax.py          self-test (< 1 s)
        python lmo_relax.py relax    three small relaxations (< 1 s)

=====================================================================================================
REFERENCES  (* = I know this one but did not re-open it while writing this file; check before citing)
=====================================================================================================
 [1]* McWeeny, Rev. Mod. Phys. 32, 335 (1960)                       density matrix, idempotency
 [2]* VandeVondele & Hutter, J. Chem. Phys. 118, 4365 (2003)        orbital transformation (OT)
 [3]  Cances, Kemlin, Levitt, SIAM J. Matrix Anal. Appl. 42, 243 (2021), arXiv:2004.09088
 [4]  Shi, Karaguesian, Khaliullin, arXiv:2004.05901                compact LMOs, nearly-invariant modes
 [5]  Corsetti, arXiv:1312.1549 (OMM in SIESTA); Bowler & Miyazaki, arXiv:1108.5976 (O(N) review,
      local minima); original OMM*: Mauri, Galli, Car PRB 47, 9973 (1993); Ordejon et al. PRB 48,
      14646 (1993)
 [6]  LSCF/MM with frozen, rotated strictly localized bonding orbitals: https://pfloos.github.io/WEB_LOOS/pub/6.pdf
 [7]  iOI: iterative orbital interaction, arXiv:2105.00205          freezing/unfreezing of LMOs
 [8]  Mohr et al., arXiv:1401.7441                                  BigDFT support functions
 [9]  Ozolins, Lai, Caflisch, Osher, PNAS 110, 18368 (2013)         compressed modes
 [10] Stewart, Int. J. Quantum Chem. 58, 133 (1996)                 MOZYME
 [11] https://github.com/godotalgorithm/sparse-pseudo-diag          reference code of MOZYME's solver
 [12] arXiv:1402.2880                                               sparse SCF for DFTB
 [13] Damle, Lin, Ying, arXiv:1408.4926                             SCDM: LMOs directly from columns of P
 [14]* Bitzek et al., Phys. Rev. Lett. 97, 170201 (2006)            FIRE
 [15]* Hoffmann, J. Chem. Phys. 39, 1397 (1963)                     extended Hueckel

THE HAMILTONIAN HERE IS A TOY (extended Hueckel + charges, one Gaussian per shell, crude repulsion).
It has the right structure (sp3, non-orthogonal, self-consistent, analytic forces) but NOT the right
chemistry. Replace class Model by DFTB+ H0, S, gamma and their derivatives; the rest stays.
Units: eV, Angstrom, elementary charge. q > 0 means EXTRA electrons.
"""
import sys
import time
import numpy as np

# ---------------------------------------------------------------------------------------------------
# A. TOY HAMILTONIAN    (replace by DFTB+)
# ---------------------------------------------------------------------------------------------------
#        valence  exponent[1/A^2]  e_s     e_p    Hubbard U  covalent radius
ELEM = {'H': (1, 1.50, -13.6, None, 12.0, 0.31),
        'C': (4, 1.25, -21.4, -11.4, 10.0, 0.76),
        'N': (5, 1.90, -26.0, -13.4, 12.0, 0.71),
        'O': (6, 2.50, -32.3, -14.8, 14.0, 0.66)}
K_WH, COUL = 1.75, 14.3996
REP_A, REP_RHO = 0.8, 0.28      # E_rep = sum REP_A * exp(-(r - r_cov)/REP_RHO); crude: C-C single ~1.7 A


class Model:
    """Provides S, H0, gamma, repulsion and the derivatives needed for forces."""

    def __init__(self, symbols):
        self.sym = list(symbols)
        self.N = len(self.sym)
        self.Z = np.array([ELEM[s][0] for s in self.sym], float)
        self.U = np.array([ELEM[s][4] for s in self.sym])
        self.rc = np.array([ELEM[s][5] for s in self.sym])
        at, comp, e, a = [], [], [], []
        for i, s in enumerate(self.sym):
            for c in range(1 if s == 'H' else 4):       # s, px, py, pz
                at.append(i); comp.append(c - 1)        # comp = -1 for s, 0..2 for p
                e.append(ELEM[s][2 if c == 0 else 3]); a.append(ELEM[s][1])
        self.at, self.comp = np.array(at), np.array(comp)
        self.e, self.a = np.array(e), np.array(a)
        self.n = len(at)
        self.m = int(round(self.Z.sum())) // 2
        self.first = np.array([at.index(i) for i in range(self.N)])
        # H0 = kH * S  (Wolfsberg-Helmholz [15]); the diagonal is the orbital energy
        self.kH = 0.5 * K_WH * (self.e[:, None] + self.e[None])
        np.fill_diagonal(self.kH, self.e)

    def set_geometry(self, R):
        """S and dS/dR from derivatives of f = N exp(-mu |R_A - R_B|^2): p_x is d/dA_x of an s Gaussian."""
        self.R = R = np.array(R, float)
        a, b = self.a[:, None], self.a[None]
        mu = a * b / (a + b)
        d = R[self.at][:, None] - R[self.at][None]                  # (n,n,3)
        f = (4 * a * b / (a + b)**2)**0.75 * np.exp(-mu * (d**2).sum(-1))
        ci, cj = self.comp[:, None], self.comp[None]
        pi, pj = np.broadcast_to(ci >= 0, f.shape), np.broadcast_to(cj >= 0, f.shape)
        di = np.where(pi, np.take_along_axis(d, np.maximum(np.broadcast_to(ci, f.shape), 0)[..., None], 2)[..., 0], 0)
        dj = np.where(pj, np.take_along_axis(d, np.maximum(np.broadcast_to(cj, f.shape), 0)[..., None], 2)[..., 0], 0)
        dij = (ci == cj) * 1.0
        ia, ib = 1 / np.sqrt(a), 1 / np.sqrt(b)

        def g1(x): return -2 * mu * x * f                                               # df/dA_x
        def g2(x, y, dxy): return (4 * mu**2 * x * y - 2 * mu * dxy) * f                # second derivative
        def g3(x, y, z, dxy, dxz, dyz):                                                 # third derivative
            return (-8 * mu**3 * x * y * z + 4 * mu**2 * (dxy * z + dxz * y + dyz * x)) * f
        ss, ps, sp, pp = ~pi & ~pj, pi & ~pj, ~pi & pj, pi & pj
        self.S = np.select([ss, ps, sp, pp], [f, ia * g1(di), -ib * g1(dj), -ia * ib * g2(di, dj, dij)])
        self.dS = np.empty((3,) + f.shape)                                              # dS_mu,nu/dR_A(mu)
        for c in range(3):
            z, dic, djc = d[..., c], (ci == c) * 1.0, (cj == c) * 1.0
            self.dS[c] = np.select([ss, ps, sp, pp], [g1(z), ia * g2(di, z, dic), -ib * g2(dj, z, djc),
                                                      -ia * ib * g3(di, dj, z, dij, dic, djc)])
        self.H0 = self.kH * self.S
        D = R[:, None] - R[None]
        self.D, self.r = D, np.sqrt((D**2).sum(-1))
        eta = COUL * 2 / (self.U[:, None] + self.U[None])
        self.gam = COUL / np.sqrt(self.r**2 + eta**2)                                   # Ohno
        off = ~np.eye(self.N, dtype=bool)
        x = np.where(off, REP_A * np.exp(-(self.r - self.rc[:, None] - self.rc[None]) / REP_RHO), 0)
        self.Erep = 0.5 * x.sum()
        self.dErep = (-(x / REP_RHO) / np.where(off, self.r, 1))[..., None] * D         # dE_pair/dR_A

    def forces(self, C, st):
        """F = -dE(R,C)/dR at FIXED C. Exact for ANY C:
              dE/dR = 2 sum P dH0 + sum P (V_mu+V_nu) dS - 2 sum W dS + 1/2 q dgamma q + dE_rep
              W = Y (C^T H C) Y^T = P H P ,  the energy-weighted density matrix; it comes from the dO^-1/dS term.
           [SPARSE] P and W are needed only where dS != 0: per atom pair a small (k x k) contraction."""
        V = st['V'][self.at]
        P, W = C @ st['Y'].T, st['Y'] @ st['Hoo'] @ st['Y'].T
        M = 2 * (P * (self.kH + 0.5 * (V[:, None] + V[None])) - W)
        g = np.zeros((self.N, 3))
        for c in range(3):
            np.add.at(g[:, c], self.at, 2 * (M * self.dS[c]).sum(1))
        q = st['q']
        dgam = -(self.gam**3 / COUL**2)[..., None] * self.D
        return -(g + ((q[:, None] * q[None])[..., None] * dgam).sum(1) + self.dErep.sum(1))


# ---------------------------------------------------------------------------------------------------
# B. CHEMICAL STARTING ORBITALS    [ML-1]
# ---------------------------------------------------------------------------------------------------
def lewis_orbitals(mod, R):
    """Bond orbitals and lone pairs from a Lewis structure. Returns C, types, centres.
    Conjugated systems: any Kekule structure is only a START; pi orbitals then get large supports.
    For awkward cases (aromatics, charged or metal-containing systems) use SCDM [13] on P from ONE
    diagonalization at the first geometry."""
    N, sym = mod.N, mod.sym
    r = np.linalg.norm(R[:, None] - R[None], axis=-1) + 99 * np.eye(N)
    bond = r < 1.40 * (mod.rc[:, None] + mod.rc[None])
    nb = [np.where(b)[0] for b in bond]
    unit = lambda v: v / (np.linalg.norm(v) + 1e-12)
    # greedy pi bonds: C needs 4 bonds, N 3, O 2; begin with the atom that has the fewest choices
    need = np.array([{'H': 1, 'C': 4, 'N': 3, 'O': 2}[s] - len(nb[i]) for i, s in enumerate(sym)])
    pis = []
    while True:
        opt = {i: [j for j in nb[i] if need[j] > 0] for i in range(N) if need[i] > 0}
        opt = {i: o for i, o in opt.items() if o}
        if not opt: break
        i = min(opt, key=lambda k: len(opt[k])); j = min(opt[i], key=lambda k: len(opt.get(k, [])))
        pis.append((i, j)); need[i] -= 1; need[j] -= 1
    if need.any(): raise ValueError('no closed-shell Lewis structure found; use SCDM for the start')
    cols, types, cen = [], [], []

    def add(parts, typ):
        c = np.zeros(mod.n)
        for A, cs, vp in parts:
            f = mod.first[A]; c[f] += cs
            if sym[A] != 'H': c[f + 1:f + 4] += vp
        cols.append(c); types.append(typ); cen.append([p[0] for p in parts])

    def hybrid(A, v):                       # sp^lambda hybrid pointing along v
        if sym[A] == 'H': return (A, 1.0, np.zeros(3))
        lam = max(len(nb[A]) - 1, 1) if len(nb[A]) > 1 else 2
        return (A, 1 / np.sqrt(1 + lam), np.sqrt(lam / (1 + lam)) * unit(v))
    for i in range(N):
        for j in nb[i]:
            if i < j: add([hybrid(i, R[j] - R[i]), hybrid(j, R[i] - R[j])], 'sigma')

    def normal(A):                          # normal of the local plane
        ds = [unit(R[j] - R[A]) for j in nb[A]]
        if len(ds) < 2: ds += [unit(R[k] - R[nb[A][0]]) for k in nb[nb[A][0]] if k != A]
        ds.append(np.array([0.31, 0.52, 0.79]))
        return unit(np.cross(ds[0], ds[1]))
    for i, j in pis:
        zi, zj = normal(i), normal(j)
        add([(i, 0, zi), (j, 0, zj * np.sign(zi @ zj + 1e-9))], 'pi')     # same phase = bonding
    npi = np.bincount(np.array(pis, int).ravel(), minlength=N) if pis else np.zeros(N, int)
    for A in range(N):
        for l in range(int(mod.Z[A] - len(nb[A]) - npi[A]) // 2):
            z = normal(A); s = -sum(unit(R[j] - R[A]) for j in nb[A])
            if len(nb[A]) == 1: v = (hybrid(A, s) if l == 0 else (A, 0, np.cross(z, unit(s))))
            elif len(nb[A]) == 2 and npi[A] == 0: v = hybrid(A, s + (1 if l else -1) * 1.2 * z)
            else: v = hybrid(A, s) if np.linalg.norm(s) > 0.3 else (A, 0, z)
            add([v], 'lone')
    assert len(cols) == mod.m, 'number of Lewis orbitals differs from the number of electron pairs'
    return np.array(cols).T, np.array(types), cen


def rotate_with_atoms(mod, C, Rold, Rnew, supp):
    """Zeroth-order guess: every atom carries its p-coefficients along with its neighbourhood (Kabsch).
    This is what 'frozen' means for a deep orbital: frozen in the LOCAL frame, not in space."""
    C = C.copy()
    for A in range(mod.N):
        if mod.sym[A] == 'H': continue
        w = np.exp(-(np.linalg.norm(Rold - Rold[A], axis=1) / 1.5)**2)[:, None]
        B = (w * (Rnew - Rnew[A])).T @ (Rold - Rold[A]) + 1e-3 * np.eye(3)
        U, _, Vt = np.linalg.svd(B)
        Q = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        f = mod.first[A]; C[f + 1:f + 4] = Q @ C[f + 1:f + 4]
    return C * supp


# ---------------------------------------------------------------------------------------------------
# C. ENERGY, ERROR, PRECONDITIONER
# ---------------------------------------------------------------------------------------------------
class Electrons:
    def __init__(self, mod, C, types, cen, radius, lam, bias=0.0, p_cut=0.97):
        """radius, lam: dicts {type: value}; support radius r_i [A] and strength of confinement [eV]."""
        self.mod, self.types, self.cen, self.bias = mod, types, cen, bias; self.p_cut = p_cut
        self.rad = np.array([radius[t] for t in types]); self.lam = np.array([lam[t] for t in types])
        dist = np.array([mod.r[c].min(0) for c in cen]).T[mod.at]       # (n,m) distance orbital centre - AO
        self.supp = dist <= self.rad                                    # hard support, eq. 2(a)
        self.W = self.lam * (dist / self.rad)**4                        # soft confinement, eq. 2(b,c)
        self.idx = [np.where(s)[0] for s in self.supp.T]
        self.C = self.normalize(C * self.supp)
        self.M = [None] * mod.m
        self.count = dict(evals=0, orbital_updates=0, precond=0)
        self.updates = np.zeros(mod.m, int)

    def normalize(self, C):
        return C / np.sqrt(np.einsum('mi,mi->i', C, self.mod.S @ C))

    def evaluate(self, C):
        """Energy and residual, eqs. (1)-(4). See COST table for the sparse version of each line."""
        mod = self.mod; self.count['evals'] += 1
        SC, H0C = mod.S @ C, mod.H0 @ C                     # [SPARSE] dense x sparse:  n*m*k
        O = C.T @ SC                                        # [SPARSE] only overlapping LMO pairs
        Oi = np.linalg.inv(O)                               # [SPARSE] Newton-Schulz from the previous O^-1
        Y = C @ Oi                                          # [SPARSE] Y decays like C: truncate
        q = np.bincount(mod.at, 2 * (Y * SC).sum(1), mod.N) - mod.Z      # charges WITHOUT building P
        V = mod.gam @ q
        E = 2 * (Y * H0C).sum() + 0.5 * q @ V + mod.Erep
        v = V[mod.at][:, None]
        HC = H0C + 0.5 * (v * SC + mod.S @ (v * C))
        Hoo = C.T @ HC
        Res = HC - SC @ (Oi @ Hoo)                          # [SPARSE] the last cubic term: truncate Oi@Hoo
        G = 4 * Res @ Oi
        if self.bias:                                       # biased functional, 2(c)
            nrm = np.diag(O); w = (self.W * C * C).sum(0) / nrm
            E += self.bias * w.sum(); G = G + self.bias * 2 * (self.W * C - w * SC) / nrm
        return dict(E=E, q=q, V=V, SC=SC, Oi=Oi, Y=Y, Hoo=Hoo, Res=Res, G=G, e=np.diag(Hoo) / np.diag(O))

    def build_preconditioner(self, st, which):
        """M_i = Q [ Q^T (H - e_i S + W_i) Q ]^-1 Q^T   on the support of orbital i,                      (6)
        Q = LOCAL VIRTUAL SPACE: S-orthonormal local vectors with occupation  p = <x|SPS|x>  below p_cut.
          p = 1: x lies inside the occupied span; moving along it changes nothing (a gauge direction)
          p = 0: x is virtual; the curvature is about e_a - e_i > 0
          p between, only for truncated supports: the "nearly invariant modes" of [4]: hardly any energy to
          gain, tiny curvature, ruined convergence. We drop them (p > p_cut), similar to the projector in [4].
        Eigenvalues are clamped from below, so M_i is positive semidefinite: always downhill. Price: we stop at
        the minimum within the kept directions, slightly above the best truncated energy. p_cut -> 1 recovers it.
        M_i changes slowly: reuse it for many steps.                                        [ML-3] learn it."""
        mod = self.mod; V = st['V'][mod.at]
        H = mod.H0 + 0.5 * mod.S * (V[:, None] + V[None])   # [SPARSE] only the (k x k) blocks are needed
        for i in which:                                     # small k x k problems: batch them on the GPU
            ix = self.idx[i]; b = np.ix_(ix, ix)
            s, U = np.linalg.eigh(mod.S[b]); X = U / np.sqrt(s)
            Z = X.T @ st['SC'][ix]
            p, U = np.linalg.eigh(Z @ st['Oi'] @ Z.T)
            Q = X @ U[:, p < self.p_cut]
            w, U = np.linalg.eigh(Q.T @ (H[b] - st['e'][i] * mod.S[b] + np.diag(self.W[ix, i])) @ Q)
            Q = Q @ U
            self.M[i] = (Q / np.maximum(w, 1.0)) @ Q.T      # clamp: 1 eV
            self.count['precond'] += 1

    def apply_M(self, X, which=None):
        out = np.zeros_like(X)
        for i in (range(self.mod.m) if which is None else which):
            out[self.idx[i], i] = self.M[i] @ X[self.idx[i], i]
        return out

    def orbital_errors(self, st):
        """err_i of eq. (5) in eV. This decides who is frozen.
        Use g = (dE/dC)/4 = Res O^-1 cut to the support, NOT Res cut to the support: with truncated orbitals
        only g vanishes at the minimum. The part of Res outside the supports is the TRUNCATION error, which no
        iteration can remove; see tail_correction()."""
        g = st['G'] * self.supp / 4
        return 2 * (g * self.apply_M(g)).sum(0)

    # ---- the guaranteed part -----------------------------------------------------------------------
    def minimize(self, tol, maxit=100, all_active=False, st=None):
        """Preconditioned nonlinear conjugate gradient on E(C) with an ACTIVE SET of orbitals.
        Stops when sum err_i < tol [eV]. The energy never increases."""
        C = self.C; st = st or self.evaluate(C); D = Gold = Zold = None; hist = []; act_old = None
        if self.M[0] is None: self.build_preconditioner(st, range(self.mod.m))
        for it in range(maxit):
            G = st['G'] * self.supp / 4
            Z = self.apply_M(G)
            err = 2 * (G * Z).sum(0)                        # = orbital_errors(st), eq. (5)
            hist.append((st['E'], err.sum()))
            if err.sum() < tol: break
            act = np.ones(len(err), bool) if all_active else err > 0.5 * tol / len(err)     # who needs work?
            Z = Z * act
            if D is not None and np.array_equal(act, act_old):
                beta = max(0.0, (Z * (G - Gold)).sum() / (Zold * Gold).sum())               # Polak-Ribiere+
                D = -Z + beta * D
                if (D * G).sum() >= 0: D = -Z                                               # not downhill: reset
            else: D = -Z
            slope = 4 * (D * G).sum(); t, ok = 1.0, False
            for _ in range(25):                             # line search on the TOTAL energy
                new = self.evaluate(C + t * D)
                if new['E'] <= st['E'] + 1e-4 * t * slope: ok = True; break
                curv = (new['E'] - st['E'] - slope * t) / t**2
                t = float(np.clip(-slope / (2 * curv), 0.1 * t, 0.6 * t)) if curv > 0 else 0.3 * t
            if not ok: break                                # below numerical resolution
            C, st, Gold, Zold, act_old = C + t * D, new, G, Z, act
            self.updates += act; self.count['orbital_updates'] += int(act.sum())
        self.C = C
        return st, hist

    # ---- checks at the end -------------------------------------------------------------------------
    def tail_correction(self, st):
        """Truncation error. The residual OUTSIDE the supports is computed anyway; one variational step
        along it with a diagonal preconditioner gives a LOWER estimate of what the cut tails are worth."""
        d = np.diag(self.mod.H0)[:, None] - st['e'] + 8.0
        T = -np.where(self.supp, 0, st['Res'] / np.maximum(d, 4.0)); E0 = st['E']
        slope = (st['G'] * T).sum()
        if slope > -1e-14: return 0.0
        E1 = self.evaluate(self.C + T)['E']; curv = E1 - E0 - slope
        return max(E0 - E1, slope**2 / (4 * curv) if curv > 0 else 0, 0)

    def adapt_support(self, st, eps):
        """PRINCIPLED CUTOFF: one energy tolerance eps [eV] per (orbital, atom) replaces all radii.
        For every orbital i and atom B estimate, by second-order perturbation theory, what B is worth:
          B outside:  gain_iB = 2 sum_{mu in B} Res_mu,i^2 / (H_mu,mu - e_i)      add  B if gain > eps
          B inside :  loss_iB = 2 sum_{mu in B} C_mu,i^2   (H_mu,mu - e_i)        drop B if loss < eps/10
        Res outside the support is a by-product of evaluate(): no extra cost, no global localization.
        - Supports need not be spheres: they grow ALONG a conjugated chain and stay short across it.
        - The support follows the orbital when it moves; no centre of mass has to be defined.
        - The energy jump when an atom enters is ~eps by construction, so no smooth envelope is needed for
          relaxation. The factor 10 (hysteresis) prevents flip-flopping; call this only every ~10 steps.
        Same idea as SIESTA's single "energy shift" for all atomic radii, as selected CI, and as residual-
        driven (a posteriori) mesh refinement. The denominators are crude: eps is a scale, not a bound."""
        mod = self.mod
        den = np.maximum(np.diag(mod.H0)[:, None] - st['e'], 4.0)
        A = np.zeros((mod.N, mod.n)); A[mod.at, np.arange(mod.n)] = 1       # sum over the orbitals of an atom
        gain = 2 * A @ (st['Res']**2 / den); loss = 2 * A @ (self.C**2 * den)
        inside = A @ self.supp > 0
        keep = np.where(inside, loss > 0.1 * eps, gain > eps)
        for i, c in enumerate(self.cen): keep[c, i] = True                  # never drop the home atoms
        changed = int((keep != inside).sum())
        self.supp = keep[mod.at]; self.idx = [np.where(x)[0] for x in self.supp.T]
        dist = np.array([mod.r[c].min(0) for c in self.cen]).T[mod.at]
        self.rad = np.maximum((dist * self.supp).max(0), 1.0)
        self.W = self.lam * (dist / self.rad)**4
        self.C = self.normalize(self.C * self.supp)
        self.build_preconditioner(self.evaluate(self.C), range(mod.m))
        return changed

    def aufbau_check(self, st, nit=60, seed=0):
        """Is the lowest state of the complement above the highest occupied one? Preconditioned Rayleigh
        minimization of ONE vector orthogonal to span(C): O(n^2) per step. Returns an UPPER bound of the
        LUMO, so a negative 'gap' proves a wrong occupation; a positive one is strong evidence only."""
        mod = self.mod; V = st['V'][mod.at]; rng = np.random.default_rng(seed)
        h = lambda x: mod.H0 @ x + 0.5 * (V * (mod.S @ x) + mod.S @ (V * x))
        proj = lambda x: x - self.C @ (st['Y'].T @ (mod.S @ x))
        Lc = np.linalg.cholesky(st['Oi']); homo = np.linalg.eigvalsh(Lc.T @ st['Hoo'] @ Lc)[-1]  # m x m, once
        x = proj(rng.normal(size=mod.n)); p = None
        for _ in range(nit):                                # 3-term LOBPCG
            x /= np.sqrt(x @ mod.S @ x); lam = x @ h(x)
            r = h(x) - lam * (mod.S @ x)
            B = [x, proj(r / (np.abs(np.diag(mod.H0) - lam) + 3))] + ([p] if p is not None else [])
            B = np.array([b / np.sqrt(b @ mod.S @ b + 1e-300) for b in B]).T
            s, U = np.linalg.eigh(B.T @ mod.S @ B); B = B @ (U[:, s > 1e-10] / np.sqrt(s[s > 1e-10]))
            y = B @ np.linalg.eigh(B.T @ np.array([h(b) for b in B.T]).T)[1][:, 0]
            p = y - x * (x @ mod.S @ y); x = proj(y)
        x /= np.sqrt(x @ mod.S @ x)
        return homo, x @ h(x)


# ---------------------------------------------------------------------------------------------------
# D. LEARNED STEP    [ML-2]
# ---------------------------------------------------------------------------------------------------
class LearnedStep:
    """dC_i = sum_p a[type(i), p] * B_p,i     with covariant building blocks
         B_1 = -M g,   g = Res O^-1                 local answer of each orbital
         B_2 = -M (g + L[B_1] O^-1)                 reaction to the neighbours' answers (message passing);
               L[X] = H X - S X (O^-1 C^T H C)      linearized residual (response of charges neglected)
         B_3 = last change of the orbital beyond rigid rotation (history)
    a = (1,1,0) is a plain two-step Jacobi solver, i.e. the physics baseline. Learning only re-weights it,
    so a useful model starts from few data. More layers B_p = longer range, exactly like a deeper stencil.
    Fitted on the fly by ridge regression towards (1,1,0). A real project: see [ML-2] in the header."""
    NF = 3

    def __init__(self, types, ridge=1e-3, damping=1.0):
        self.kinds = sorted(set(types)); self.t = np.array([self.kinds.index(x) for x in types])
        self.prior = np.array([1.0, 1.0, 0.0]); self.ridge, self.damping = ridge, damping
        self.AA = np.zeros((len(self.kinds), self.NF, self.NF)); self.Ab = np.zeros((len(self.kinds), self.NF))

    def features(self, el, C, st, last):
        mod = el.mod; v = st['V'][mod.at][:, None]
        B1 = -el.apply_M(st['G'] / 4)
        SX = mod.S @ B1                                     # [SPARSE] same cost as one energy evaluation
        L = mod.H0 @ B1 + 0.5 * (v * SX + mod.S @ (v * B1)) - SX @ (st['Oi'] @ st['Hoo'])
        L -= st['SC'] @ (st['Y'].T @ L)
        return np.array([B1, -el.apply_M(st['G'] / 4 + L @ st['Oi']), last])

    def coeff(self):
        a = np.empty_like(self.Ab)
        for k in range(len(a)):
            A = self.AA[k]; reg = self.ridge * (np.trace(A) / self.NF + 1e-12) * np.eye(self.NF)
            a[k] = np.linalg.solve(A + reg, self.Ab[k] + reg @ self.prior)
        return a

    def predict(self, B): return self.damping * np.einsum('pmi,ip->mi', B, self.coeff()[self.t])

    def learn(self, B, dC, S):
        """Least squares in the S metric; old geometries are forgotten slowly."""
        self.AA *= 0.9; self.Ab *= 0.9
        SB = np.einsum('mn,pni->pmi', S, B)
        for k in range(len(self.kinds)):
            s = self.t == k
            self.AA[k] += np.einsum('pmi,qmi->pq', B[:, :, s], SB[:, :, s])
            self.Ab[k] += np.einsum('pmi,mi->p', SB[:, :, s], dC[:, s])


# ---------------------------------------------------------------------------------------------------
# E. RELAXATION: FIRE for atoms, lazy electrons
# ---------------------------------------------------------------------------------------------------
def relax(mod, R, radius, lam, fmax=0.03, kappa=0.1, learn=True, maxsteps=400, verbose=True, lazy=True):
    """Tolerance of the electrons follows the forces:
         dF ~ 4 |dH/dR| |X| and err ~ 2 |X|^2 gap   =>   dF ~ c sqrt(err), c ~ 5 (eV)^1/2/A
         demand dF < kappa*Fmax   =>   tol = (kappa*Fmax/c)^2                                            (8)
    c is a rough guess; calibrate it for the real Hamiltonian. Far from the minimum the electrons are sloppy
    and cheap. FIRE [14] can be replaced by BFGS, but BFGS learns curvature from force DIFFERENCES, so it
    needs smaller kappa (~0.02) or a noise-tolerant variant."""
    c_err = 5.0; R = np.array(R, float); mod.set_geometry(R)
    C, types, cen = lewis_orbitals(mod, R)
    el = Electrons(mod, C, types, cen, radius, lam)
    ml = LearnedStep(types); last = np.zeros_like(C); wins = 0; tries = 0; saved = []
    st, h = el.minimize(1e-2); el.build_preconditioner(st, range(mod.m))
    F = mod.forces(el.C, st); v = np.zeros_like(R); dt, dtmax, alpha, npos = 0.05, 0.25, 0.1, 0
    log = []
    for step in range(maxsteps):
        fm = np.linalg.norm(F, axis=1).max()
        log.append((st['E'], fm, len(h) - 1))
        if verbose and step % 10 == 0:
            print(f'  step {step:3d}  E {st["E"]:12.5f} eV  Fmax {fm:7.4f}  electron iterations {len(h)-1}')
        if fm < fmax:                                       # confirm with well-converged electrons
            st, h = el.minimize((0.02 * fmax / c_err)**2, all_active=True); F = mod.forces(el.C, st)
            if np.linalg.norm(F, axis=1).max() < fmax: break
        # --- FIRE ---
        pw = (F * v).sum()
        if pw > 0:
            npos += 1
            v = (1 - alpha) * v + alpha * F * np.linalg.norm(v) / np.linalg.norm(F)
            if npos > 5: dt = min(1.1 * dt, dtmax); alpha *= 0.99
        elif step: v[:] = 0; dt *= 0.5; alpha, npos = 0.1, 0
        v = v + dt * F; dR = dt * v
        dR *= min(1.0, 0.15 / (np.abs(dR).max() + 1e-12))
        Rn = R + dR
        # --- electrons: rigid rotation -> optional learned step -> guaranteed minimization ---
        C0 = rotate_with_atoms(mod, el.C, R, Rn, el.supp); R = Rn; mod.set_geometry(R)
        C0 = el.normalize(C0); el.C = C0
        if step % 10 == 9: el.build_preconditioner(el.evaluate(C0), range(mod.m))    # M_i reused 10 steps
        s0 = None
        if learn:
            s0 = el.evaluate(C0); el.count['evals'] += 1    # +1: features() costs about one evaluation
            B = ml.features(el, C0, s0, last)
            if step >= 3:                                   # SAFETY: the lowest variational energy wins
                C1 = C0 + ml.predict(B); tries += 1
                s1 = el.evaluate(C1)
                if s1['E'] < s0['E']: el.C, s0 = C1, s1; wins += 1
        tol = (kappa * max(fm, fmax) / c_err)**2 if lazy else 1e-8
        st, h = el.minimize(tol, st=s0)
        last = el.C - C0
        if learn: ml.learn(B, last, mod.S)
        F = mod.forces(el.C, st)
    info = dict(steps=step, el=el, st=st, F=F, log=log, ml=ml, wins=wins, tries=tries)
    return R, info


# ---------------------------------------------------------------------------------------------------
# F. REFERENCE (diagonalization; for testing only) AND TEST MOLECULES
# ---------------------------------------------------------------------------------------------------
def exact_scf(mod, tol=1e-9, mix=0.25):
    s, U = np.linalg.eigh(mod.S); X = (U / np.sqrt(s)) @ U.T; q = np.zeros(mod.N)
    for it in range(2000):
        V = (mod.gam @ q)[mod.at]
        e, c = np.linalg.eigh(X @ (mod.H0 + 0.5 * mod.S * (V[:, None] + V[None])) @ X)
        C = X @ c[:, :mod.m]
        qn = np.bincount(mod.at, 2 * (C * (mod.S @ C)).sum(1), mod.N) - mod.Z
        if np.abs(qn - q).max() < tol: break
        q = q + mix * (qn - q)
    return 2 * (C * (mod.H0 @ C)).sum() + 0.5 * qn @ mod.gam @ qn + mod.Erep, C, e, it + 1


def polyene(n):
    """H-(CH=CH)n/2-H, planar, all-trans."""
    P = [np.zeros(3)]
    for i in range(1, n):
        a = np.deg2rad(30 if i % 2 else -30); P.append(P[-1] + (1.36 if i % 2 else 1.45) * np.array([np.cos(a), np.sin(a), 0]))
    at = []
    for i, p in enumerate(P): at += [('C', p), ('H', p + np.array([0, -1.09 if i % 2 == 0 else 1.09, 0]))]
    a = np.deg2rad(150); at.append(('H', P[0] + 1.09 * np.array([np.cos(a), np.sin(a), 0])))
    a = np.deg2rad(-30 if n % 2 == 0 else 30); at.append(('H', P[-1] + 1.09 * np.array([np.cos(a), np.sin(a), 0])))
    return [s for s, _ in at], np.array([p for _, p in at])


def alkane(n):
    at = []
    for i in range(n):
        s = 1 if i % 2 else -1; p = np.array([1.265 * i, 0.435 * s, 0]); at.append(('C', p))
        at += [('H', p + np.array([0, 0.63 * s, z])) for z in (0.89, -0.89)]
    at.append(('H', np.array([-0.89, 0.195, 0]))); s = 1 if (n - 1) % 2 else -1
    at.append(('H', np.array([1.265 * (n - 1) + 0.89, -0.195 * s, 0])))
    return [s for s, _ in at], np.array([p for _, p in at])


def formamide():
    at = [('C', 0, 0, 0), ('O', 1.05, 0.62, 0), ('N', -1.17, 0.69, 0), ('H', 0.0, -1.10, 0),
          ('H', -2.04, 0.19, 0.0), ('H', -1.17, 1.70, 0.0)]
    return [a[0] for a in at], np.array([a[1:] for a in at], float)


RADIUS = {'sigma': 2.8, 'pi': 6.0, 'lone': 4.0}    # deep: short;  frontier: long           [ML-4]
LAMBDA = {'sigma': 5.0, 'pi': 1.0, 'lone': 2.0}    # eV


def selftest():
    print('SELF-TEST'); rng = np.random.default_rng(1)
    for name, (sym, R) in dict(formamide=formamide(), butadiene=polyene(4), butane=alkane(4)).items():
        R = R + rng.normal(0, 0.05, R.shape); mod = Model(sym); mod.set_geometry(R)
        C, ty, cen = lewis_orbitals(mod, R); big = {k: 99.0 for k in RADIUS}; no = {k: 0.0 for k in RADIUS}
        el = Electrons(mod, C, ty, cen, big, no); C = el.C; st = el.evaluate(C)
        d = rng.normal(size=C.shape); h = 1e-5                                   # gradient dE/dC
        g = (el.evaluate(C + h * d)['E'] - el.evaluate(C - h * d)['E']) / (2 * h)
        F = mod.forces(C, st); x = rng.normal(size=R.shape); E = []              # force with UNCONVERGED C
        for s in (1, -1): mod.set_geometry(R + s * h * x); E.append(el.evaluate(C)['E'])
        mod.set_geometry(R)
        fd = -(E[0] - E[1]) / (2 * h)
        s2, hist = el.minimize(1e-10); Eex, _, e, nscf = exact_scf(mod)
        homo, lumo = el.aufbau_check(s2)
        mono = all(b[0] <= a[0] + 1e-9 for a, b in zip(hist, hist[1:]))
        print(f' {name:10s} dE/dC rel.err {abs(g/(st["G"]*d).sum()-1):.0e} | force rel.err {abs(fd/(F*x).sum()-1):.0e} | '
              f'E(start)-E {st["E"]-Eex:7.3f} -> {s2["E"]-Eex:.1e} eV in {len(hist)-1} it, monotonic {mono} | '
              f'HOMO/LUMO {homo:.3f}/{lumo:.3f} (exact {e[mod.m-1]:.3f}/{e[mod.m]:.3f})')
        el = Electrons(mod, C, ty, cen, RADIUS, LAMBDA); s3, hist = el.minimize(1e-8)
        print(f'            truncated: E-E_exact {s3["E"]-Eex:.4f} eV, of which tail step finds {el.tail_correction(s3):.4f} eV; '
              f'{len(hist)-1} it; mean support {el.supp.sum(0).mean():.0f} of {mod.n}')


def demo(sym, R, name, **kw):
    mod = Model(sym); t0 = time.time(); R1, inf = relax(mod, R, RADIUS, LAMBDA, **kw); el, st = inf['el'], inf['st']
    its = [l[2] for l in inf['log'][1:]]
    print(f'{name}: {mod.N} atoms, n={mod.n}, m={mod.m}; {inf["steps"]} steps, {time.time()-t0:.1f} s; '
          f'E={st["E"]:.4f}; electron iterations/step {np.mean(its):.2f}; energy evaluations {el.count["evals"]}')
    u = el.updates
    print('   updates per orbital: ' + ', '.join(f'{k} {u[el.types == k].mean():.0f}' for k in inf['ml'].kinds)
          + f' | learned guess accepted {inf["wins"]}/{inf["tries"]}')
    Eex, *_ = exact_scf(mod); homo, lumo = el.aufbau_check(st)
    print(f'   truncation error {st["E"]-Eex:.4f} eV (tail step finds {el.tail_correction(st):.4f}); gap {lumo-homo:.2f} eV')
    return R1, inf


if __name__ == '__main__':
    selftest()
    if 'relax' in sys.argv[1:]:
        for nm, (s, r) in dict(formamide=formamide(), hexatriene=polyene(6), pentane=alkane(5)).items():
            demo(s, r + np.random.default_rng(2).normal(0, 0.05, r.shape), nm, verbose=False)
