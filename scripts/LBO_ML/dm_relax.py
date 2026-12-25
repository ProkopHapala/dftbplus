#!/usr/bin/env python3
"""
dm_relax.py - density-matrix (purification) counterpart of lmo_relax.py, plus a tiny LEARNED OPERATOR that
works for BOTH representations. Same toy Hamiltonian, same energy, same FIRE, so the two can be compared.
Needs lmo_relax.py in the same folder. NumPy only.

=====================================================================================================
1. EQUATIONS  (non-orthogonal basis; P = P^T, PSP = P, Tr(PS) = m, one spin channel)
=====================================================================================================
  Purification [1]    P <- 3 PSP - 2 PSPSP       repairs idempotency. IT DOES NOT KNOW H: it returns the
                                                 nearest projector, not the ground state.
  SP2 [2]             X <- X^2 or 2X - X^2       starts from H itself, so it does give the ground state;
                                                 ~20-30 matrix products, no use of a previous P.
  Error               K = (1 - S P) H P          = "H takes the occupied space out of itself"          (1)
                      K = 0  <=>  FPS = SPF. K also tells WHERE the error is, atom pair by atom pair.
  Step                T = (1 - P S) M K ,   dP = -(T + T^T)                                            (2)
                      M ~ (H - e S)^-1 on virtual states, symmetric positive -> always downhill.
                      dP is purely occupied-virtual; to first order idempotency and Tr are kept.
  Energy change       dE = -4 sum(T*H) + 2 sum( T * (H T S - S T H) ) + O(T^3)     (charges frozen)    (3)

=====================================================================================================
2. DENSITY OR ORBITALS?  FOR THE LEARNED OPERATOR IT IS THE SAME QUESTION
=====================================================================================================
  With P = C O^-1 C^T and Res = (1 - S P) H C:      K = Res O^-1 C^T .   Therefore the SAME M gives
        orbitals:  dC = -(1 - P S) M Res            (n x m, sparse C)
        density :  dP = -(1 - P S) M K + transpose  (n x n)                                            (4)
  and both are the same physical step (checked in selftest). M acts on the ATOM index only. It never sees
  the orbital index, so it knows nothing about signs, ordering, labels, or Kekule structures.
      -> LEARN M in the density picture (unique, smooth, gauge free),  APPLY it to orbitals (cheap).

=====================================================================================================
3. LEARNED OPERATOR = "LEARNED SLATER-KOSTER TABLE"
=====================================================================================================
  M_AB (4x4 block of atom pair A,B) = Slater-Koster rotation of a few scalars:
        ss-sigma, sp-sigma, ps-sigma, pp-sigma, pp-pi  (r_AB ; elements A,B)   + on-site s and p          (5)
  * INPUT   : elements and distance; later invariants of the environment (charges, coordination, e_i...).
              K itself is NOT a network input; the step is LINEAR in K. So K = 0 gives dP = 0 exactly:
              the true solution is a fixed point for ANY weights.
  * OUTPUT  : <= 5 numbers per atom pair, <= 2 per atom. This is the stencil. Range = one cutoff.
  * EQUIVARIANT by construction, because Slater-Koster blocks rotate like H and S do.
  * TRANSFERABLE: pair-wise, no system size anywhere.
  * GPU     : the same data layout and kernels as assembly of H and S.
  TRAINING WITHOUT REFERENCE DATA: with M = sum_k theta_k B_k, T_k = (1-PS) B_k K, eq. (3) is quadratic:
        dE(theta) = -4 b.theta + 2 theta.A.theta ,  b_k = sum(T_k*H),  A_kl = sum(T_k*(H T_l S - S T_l H))
        optimum:  A theta = b                                                                          (6)
  One small linear solve. The label is the energy itself (variational principle): no diagonalization, no
  converged P needed. A and b simply ADD over molecules and iterations.
  A must be corrected for negative curvature (rare, far from the solution): eigenvalues are clamped.
  With a network theta = MLP(invariants) minimize the same dE by gradient descent; write M = L L^T with
  Slater-Koster blocks L_AB to keep M positive by construction (learned SPD preconditioners [3], SK + ML [4]).

  IMPROVEMENT: ENERGY-DEPENDENT OPERATOR.  One M cannot represent 1/(e_a - e_i) for all i. Laplace transform:
        1/(e_a - e_i) = int_0^inf dt exp(-e_a t) exp(+e_i t)  ~  sum_q w_q ...                    [5]
        T = sum_q  A_q K B_q ,   A_q = learned left (virtual) stencil, B_q = learned right (occupied) stencil  (7)
  2-3 terms suffice for typical ratios of largest to smallest gap; K B_q for orbitals means mixing of the
  residuals of neighbouring orbitals. Not implemented here.

=====================================================================================================
4. COST.  GEMM = one dense n x n product; diagonalization ~ 8-15 GEMM on our CPU test (measure on the GPU!)
=====================================================================================================
  energy and K: 3 GEMM; step: 2 GEMM (M K is only n^2 k if M is a stencil); each purification: 2-3 GEMM.
  [SPARSE] K, T, dP are needed only for near pairs. P is not: P(near) needs PSP(near), i.e. a sum over
  intermediates only -> batched small blocks. Orbitals have the smaller constant: n*m*k instead of n*n*n.

=====================================================================================================
5. STATUS (seconds-long tests, toy Hamiltonian, 6-26 atoms, 3 starts each)
=====================================================================================================
  GEMM per relaxation step:   SP2+SCF 470-680 | 'inverse' 28-44 | 'learned' 29-57 | LMO (dense C) 7-19
  The SP2 number is pessimistic: ~16 SCF cycles per step with plain linear mixing; with a good mixer ~5.
  LearnedSK (111 numbers, trained in 0.2 s on formamide, butadiene, propane, butane):
    unseen alkanes : one step removes ~98% of the energy error, better than the full inverse;
    unseen polyenes: ~90%, but converges slower than the full inverse (two-centre M is too short-sighted);
    formamide      : often not positive -> fallback in 70% of the steps -> NOT useful there yet.
  Next: L L^T form (always positive), more hetero-atom data, environment-dependent theta, eq. (7).
  Run: python dm_relax.py

REFERENCES (* = from memory, not re-opened)
 [1]* McWeeny, Rev. Mod. Phys. 32, 335 (1960);  Palser & Manolopoulos, PRB 58, 12704 (1998), canonical variant
 [2]* Niklasson, PRB 66, 155115 (2002) (SP2);  direct minimization in P: Li, Nunes, Vanderbilt, PRB 47, 10891 (1993)
 [3]  Learning sparse approximate inverse preconditioners on GPUs, arXiv:2510.27517
 [4]  DeePTB, arXiv:2307.04638: neural corrections to Slater-Koster integrals
 [5]  Haser & Almlof, J. Chem. Phys. 96, 489 (1992), Laplace transform of energy denominators
"""
import sys
import numpy as np
import lmo_relax as L


# ---------------------------------------------------------------------------------------------------
class Density:
    def __init__(self, mod, P):
        self.mod, self.P, self.M, self.gemm, self.evals = mod, P, None, 0, 0
        self.fallback = 0

    def mul(self, A, B): self.gemm += 1; return A @ B

    def purify(self, P, tol=1e-9, maxit=30):
        """McWeeny. Returns P and PS (reused by evaluate)."""
        S = self.mod.S
        for _ in range(maxit):
            PS = self.mul(P, S); PSP = self.mul(PS, P)
            if np.abs(PSP - P).max() < tol: return P, PS
            if not np.abs(PSP).max() < 1e3: break                               # diverging
            P = 3 * PSP - 2 * self.mul(PS, PSP); P = 0.5 * (P + P.T)
        raise RuntimeError('purification failed: guess too far from a projector')

    def evaluate(self, P, PS):
        mod = self.mod; self.evals += 1
        q = np.bincount(mod.at, 2 * np.diag(PS), mod.N) - mod.Z; Vq = mod.gam @ q; V = Vq[mod.at]
        H = mod.H0 + 0.5 * mod.S * (V[:, None] + V[None])                       # O(n^2)
        E = 2 * (P * mod.H0).sum() + 0.5 * q @ Vq + mod.Erep
        HP = self.mul(H, P); K = HP - self.mul(PS.T, HP)                        # eq. (1)
        return dict(E=E, q=q, V=Vq, H=H, PS=PS, HP=HP, K=K)

    def random_check(self, st, nv=8, seed=0):
        """O(n^2) estimate of |FPS-SPF| and |PSP-P| from a few random vectors, without any GEMM."""
        S, H, P = self.mod.S, st['H'], self.P
        z = np.random.default_rng(seed).choice([-1., 1.], size=(len(S), nv))
        a = H @ (P @ (S @ z)) - S @ (P @ (H @ z)); b = P @ (S @ (P @ z)) - P @ z
        return np.linalg.norm(a) / nv**.5, np.linalg.norm(b) / nv**.5

    # --- choices of M in eq. (2) ---
    def inverse_M(self, st, rc=None):
        """M = (H - e S + sigma S P S)^-1, e = mean occupied energy; sigma lifts occupied states.
        rc=None: full inverse (O(n^3), but reused for many steps). rc: rows from local clusters = stencil."""
        mod = self.mod; S = mod.S; e = (self.P * st['H']).sum() / mod.m
        A = st['H'] - e * S + 40.0 * self.mul(S, st['PS'])
        if rc is None:
            while True:                                 # Cholesky = cheap PROOF that A, hence M, is positive
                try: np.linalg.cholesky(A); return np.linalg.inv(A)
                except np.linalg.LinAlgError: A = A + 5.0 * S       # lower e: smaller but safe steps
        M = np.zeros_like(A)
        for a in range(mod.N):
            ix = np.where(mod.r[a, mod.at] <= rc)[0]; row = np.where(mod.at[ix] == a)[0]
            M[np.ix_(ix[row], ix)] = np.linalg.inv(A[np.ix_(ix, ix)])[row]
        return 0.5 * (M + M.T)

    def direction(self, st):
        T = self.mul(self.M, st['K']); T = T - self.mul(st['PS'], T)            # eq. (2)
        return T

    def minimize(self, tol, maxit=100):
        """Preconditioned conjugate gradient with line search on the total energy; each trial P is purified."""
        self.P, PS = self.purify(self.P); st = self.evaluate(self.P, PS); X = Told = None; hist = []
        it0 = self.fallback
        for it in range(maxit):
            T = self.direction(st); err = 2 * (T * st['H']).sum()               # ~ energy error [eV], cf. eq. (3)
            hist.append((st['E'], err))
            if abs(err) < tol: break
            if err < 0:                                 # uphill: M (e.g. a learned one) is not positive here
                if self.fallback > it0: break
                self.fallback += 1; self.M = self.inverse_M(st); X = None; continue     # SAFETY NET
            if X is None: X = -T
            else:
                beta = max(0., ((T - Told) * st['H']).sum() / (Told * Hold).sum())     # simplified PR+
                Y = X - self.mul(st['PS'], X); X = -T + beta * Y                # keep it occupied-virtual
                if (X * st['H']).sum() >= 0: X = -T
            slope = 4 * (X * st['H']).sum(); t, ok = 1.0, False
            for _ in range(20):
                try:
                    Pn, PS = self.purify(self.P + t * (X + X.T)); new = self.evaluate(Pn, PS)
                    if abs(np.trace(PS) - self.mod.m) < 1e-4:                   # electron count must survive
                        if new['E'] <= st['E'] + 1e-4 * t * slope: ok = True; break
                        c = (new['E'] - st['E'] - slope * t) / t**2
                        t = float(np.clip(-slope / (2 * c), .1 * t, .6 * t)) if c > 0 else .3 * t
                    else: t *= 0.3
                except RuntimeError: t *= 0.3
            if not ok: break
            Told, Hold = T, st['H']; self.P, st = Pn, new
        return st, hist

    def forces(self, st):
        """Same formula as in lmo_relax with W = P H P. Exact derivative for every idempotent P."""
        mod = self.mod; V = st['V'][mod.at]; W = self.mul(self.P, st['HP'])
        A = 2 * (self.P * (mod.kH + 0.5 * (V[:, None] + V[None])) - 0.5 * (W + W.T))
        g = np.zeros((mod.N, 3))
        for c in range(3): np.add.at(g[:, c], mod.at, 2 * (A * mod.dS[c]).sum(1))
        q = st['q']; dgam = -(mod.gam**3 / L.COUL**2)[..., None] * mod.D
        return -(g + ((q[:, None] * q[None])[..., None] * dgam).sum(1) + mod.dErep.sum(1))


def sp2(H, S, m, tol=1e-10):
    """Purification from H alone, in the Cholesky basis. Returns P and the number of GEMMs.
    The bounds of the spectrum come from Gershgorin circles; no diagonalization."""
    Z = np.linalg.inv(np.linalg.cholesky(S)).T; h = Z.T @ H @ Z; n = 4
    r = np.abs(h).sum(1) - np.abs(np.diag(h)); lo, hi = (np.diag(h) - r).min(), (np.diag(h) + r).max()
    X = (hi * np.eye(len(h)) - h) / (hi - lo)
    for _ in range(100):
        X2 = X @ X; n += 1; t, t2 = np.trace(X), np.trace(X2)
        if abs(t - t2) < tol: break
        X = X2 if abs(t2 - m) < abs(2 * t - t2 - m) else 2 * X - X2
    return Z @ X @ Z.T, n + 2


# ---------------------------------------------------------------------------------------------------
class LearnedSK:
    """M = sum_k theta_k B_k, Slater-Koster form (5), trained with (6). theta: a small table, printable."""

    def __init__(self, radial=(1.0, 1.6, 2.4, 3.2), width=0.6, rcut=4.5, onsite_only=False):
        self.radial, self.width, self.rcut, self.onsite_only = radial, width, rcut, onsite_only
        self.keys, self.A, self.b, self.theta = [], np.zeros((0, 0)), np.zeros(0), {}

    def basis(self, mod):
        at, comp = mod.at, mod.comp; el = np.array(mod.sym)[at]; B = {}; one = at[:, None] == at[None]
        s, p = comp < 0, comp >= 0; n = mod.n
        for e in sorted(set(mod.sym)):
            for nm, x in (('s', s), ('p', p)):
                if ((el == e) & x).any(): B[(e, nm)] = np.diag(1.0 * ((el == e) & x))
        if self.onsite_only: return B
        r = mod.r[at][:, at]; u = mod.D[at][:, at] / np.where(r > 0, r, 1)[..., None]       # unit vector nu -> mu
        env = np.where((r < self.rcut) & ~one, (1 - (r / self.rcut)**2)**2, 0)
        uc = np.take_along_axis(u, np.maximum(comp, 0)[:, None, None].repeat(n, 1), 2)[..., 0]   # u . axis of mu
        # u is antisymmetric, so for the column index the sign flips: vc = -uc^T would be u(mu->nu)
        vc = uc.T * -1.0                                                          # u(nu->mu) . axis of nu
        same = (comp[:, None] == comp[None]) * 1.0
        ss, pp = s[:, None] & s[None], p[:, None] & p[None]; ps = p[:, None] & s[None]; sp = ps.T
        for a in sorted(set(mod.sym)):
            for b in sorted(set(mod.sym)):
                ab = (el[:, None] == a) & (el[None] == b); sym = ab | ab.T
                for k, r0 in enumerate(self.radial):
                    f = env * np.exp(-((r - r0) / self.width)**2)
                    F = {}
                    if a <= b:
                        F['ss'] = f * sym * ss; F['pp_sigma'] = f * sym * pp * uc * vc
                        F['pp_pi'] = f * sym * pp * (same - uc * vc)
                    F['ps'] = f * (ab * ps * uc - ab.T * sp * vc)                 # p on element a, s on b
                    for nm, X in F.items():
                        if np.abs(X).max() > 1e-6: B[(a, b, nm, k)] = 0.5 * (X + X.T)
        return B

    def add_data(self, dm, st):
        """Accumulate (6) from one (not converged) density. Weight 1/|error|: relative gain matters."""
        S, H, K, PS = dm.mod.S, st['H'], st['K'], st['PS']; B = self.basis(dm.mod); ks = list(B)
        T = np.array([B[k] @ K for k in ks]); T = T - np.einsum('ab,kbc->kac', PS, T)
        b = np.einsum('kab,ab->k', T, H)
        G = H @ T @ S - S @ T @ H
        A = np.einsum('kab,lab->kl', T, G, optimize=True)
        for k in ks:
            if k not in self.keys: self.keys.append(k)
        m = len(self.keys); Ao, bo = self.A, self.b; self.A = np.zeros((m, m)); self.b = np.zeros(m)
        self.A[:len(bo), :len(bo)] = Ao; self.b[:len(bo)] = bo
        ix = [self.keys.index(k) for k in ks]; w = 1 / max(np.linalg.norm(K)**2, 1e-12)
        self.A[np.ix_(ix, ix)] += w * 0.5 * (A + A.T); self.b[ix] += w * b

    def fit(self, ridge=1e-4):
        d = np.sqrt(np.abs(np.diag(self.A)) + 1e-12); w, U = np.linalg.eigh(self.A / d / d[:, None])
        w = np.maximum(w, 0) + ridge * w.max()                                    # clamp negative curvature
        th = (U @ ((U.T @ (self.b / d)) / w)) / d; self.theta = dict(zip(self.keys, th))

    def M(self, mod): return sum(self.theta.get(k, 0.0) * B for k, B in self.basis(mod).items())


# ---------------------------------------------------------------------------------------------------
def start_density(mod, R):
    mod.set_geometry(R); C, *_ = L.lewis_orbitals(mod, R)
    return C @ np.linalg.solve(C.T @ mod.S @ C, C.T)


def relax_dm(mod, R, method='inverse', learned=None, fmax=0.03, kappa=0.1, maxsteps=400):
    """FIRE with lazy electrons, as relax() in lmo_relax.py. method:
       'inverse' - M from inverse_M(), refreshed every 10 steps;   'learned' - M = learned.M(mod)
       'sp2'     - conventional: SCF loop with SP2 purification from H, tightly converged (1e-6 in charge)"""
    R = np.array(R, float); dm = Density(mod, start_density(mod, R)); q = np.zeros(mod.N); its = []

    def electrons(tol, fresh):
        nonlocal q
        if method == 'sp2':
            for k in range(200):
                V = (mod.gam @ q)[mod.at]
                P, n = sp2(mod.H0 + 0.5 * mod.S * (V[:, None] + V[None]), mod.S, mod.m); dm.gemm += n
                PS = dm.mul(P, mod.S); qn = np.bincount(mod.at, 2 * np.diag(PS), mod.N) - mod.Z
                if np.abs(qn - q).max() < 1e-6: break
                q = q + 0.3 * (qn - q)
            dm.P = P; its.append(k + 1); return dm.evaluate(P, PS)
        if method == 'learned': dm.M = learned.M(mod)
        elif fresh:
            dm.P, PS = dm.purify(dm.P); dm.M = dm.inverse_M(dm.evaluate(dm.P, PS))
        st, h = dm.minimize(tol); its.append(len(h) - 1); return st
    st = electrons(1e-2, True); F = dm.forces(st); v = 0 * R; dt, al, npos = .05, .1, 0
    for step in range(maxsteps):
        fm = np.linalg.norm(F, axis=1).max()
        if fm < fmax:
            st = electrons((.02 * fmax / 5)**2, False); F = dm.forces(st)
            if np.linalg.norm(F, axis=1).max() < fmax: break
        if (F * v).sum() > 0:
            npos += 1; v = (1 - al) * v + al * F * np.linalg.norm(v) / np.linalg.norm(F)
            if npos > 5: dt = min(1.1 * dt, .25); al *= .99
        elif step: v[:] = 0; dt *= .5; al, npos = .1, 0
        v = v + dt * F; dR = dt * v; dR *= min(1., .15 / (np.abs(dR).max() + 1e-12))
        P = L.rotate_with_atoms(mod, dm.P, R, R + dR, 1.0)                        # rows, then columns
        dm.P = L.rotate_with_atoms(mod, P.T, R, R + dR, 1.0); R = R + dR; mod.set_geometry(R)
        st = electrons((kappa * max(fm, fmax) / 5)**2, step % 10 == 9); F = dm.forces(st)
    return R, dict(E=st['E'], steps=step, dm=dm, its=np.mean(its), fmax=np.linalg.norm(F, axis=1).max())


# ---------------------------------------------------------------------------------------------------
def train(molecules, nconf=4, onsite_only=False, seed=0):
    """Train on displaced small molecules, at several stages of convergence. No reference solutions used."""
    sk = LearnedSK(onsite_only=onsite_only); rng = np.random.default_rng(seed)
    for sym, R in molecules:
        for _ in range(nconf):
            mod = L.Model(sym); Rd = R + rng.normal(0, .05, R.shape); dm = Density(mod, start_density(mod, Rd))
            dm.P, PS = dm.purify(dm.P); dm.M = dm.inverse_M(dm.evaluate(dm.P, PS))
            for tol in (1e-1, 1e-2, 1e-4):
                st, _ = dm.minimize(tol); sk.add_data(dm, st)
    sk.fit(); return sk


def selftest():
    rng = np.random.default_rng(1); sym, R = L.formamide(); R = R + rng.normal(0, .05, R.shape)
    mod = L.Model(sym); dm = Density(mod, start_density(mod, R)); dm.P, PS = dm.purify(dm.P); st = dm.evaluate(dm.P, PS)
    F = dm.forces(st); x = rng.normal(size=R.shape); C, *_ = L.lewis_orbitals(mod, R); E = []
    for s in (1, -1):
        mod.set_geometry(R + s * 1e-5 * x); P = C @ np.linalg.solve(C.T @ mod.S @ C, C.T); E.append(dm.evaluate(P, P @ mod.S)['E'])
    mod.set_geometry(R); print('force rel.err (unconverged P): %.0e' % abs(-(E[0] - E[1]) / 2e-5 / (F * x).sum() - 1))
    # the same M on orbitals and on the density, eq. (4)
    M = dm.inverse_M(st); O = C.T @ mod.S @ C; Res = st['H'] @ C - mod.S @ dm.P @ st['H'] @ C
    dC = -(M @ Res - PS @ M @ Res); h = 1e-5; Ch = [C + s * h * dC for s in (1, -1)]
    dPc = (Ch[0] @ np.linalg.solve(Ch[0].T @ mod.S @ Ch[0], Ch[0].T) - Ch[1] @ np.linalg.solve(Ch[1].T @ mod.S @ Ch[1], Ch[1].T)) / (2 * h)
    dm.M = M; T = dm.direction(st); print('orbital step = density step: rel.diff %.0e' % (np.linalg.norm(dPc + T + T.T) / np.linalg.norm(dPc)))
    # equivariance of the learned form
    a, b, c = 0.3, 1.1, -0.7; rot = lambda t, i, j: (lambda Q: (Q.__setitem__((i, i), np.cos(t)), Q.__setitem__((j, j), np.cos(t)), Q.__setitem__((i, j), -np.sin(t)), Q.__setitem__((j, i), np.sin(t)), Q)[-1])(np.eye(3))
    Q = rot(a, 0, 1) @ rot(b, 1, 2) @ rot(c, 0, 1); D = np.eye(mod.n)
    for A in range(mod.N):
        if mod.sym[A] != 'H': f = mod.first[A]; D[f + 1:f + 4, f + 1:f + 4] = Q
    sk = LearnedSK(); B1 = sk.basis(mod); mod.set_geometry(R @ Q.T); B2 = sk.basis(mod)
    print('equivariance of %d basis matrices: max err %.0e' % (len(B1), max(np.abs(D @ B1[k] @ D.T - B2[k]).max() for k in B1)))
    mod.set_geometry(R); st, h = dm.minimize(1e-9); Eex = L.exact_scf(mod)[0]; ch = dm.random_check(st)
    print('minimize: E-E_exact %.0e eV in %d it; random-vector check |FPS-SPF| %.0e, |PSP-P| %.0e' % (st['E'] - Eex, len(h) - 1, *ch))


if __name__ == '__main__':
    selftest()
