#!/usr/bin/env python3
"""How much of the electronic error does ONE step remove, with real DFTB matrices?   (proxy of the future network: a fitted Slater-Koster table)

Start: localized orbitals of another geometry (random displacement, 0.03 Å rms per coordinate for each of the two), carried over unchanged.
Step : dC_i = -M_i Res_i.  M is one of
    diag   : 1/(H_mu - e_i)                         what the GPU solver uses now
    table  : sum_q f_q(e_i) sum_k theta_qk B_k      learned: Slater-Koster blocks B_k (elements, distance), f_q = powers of the orbital energy
    exact  : inverse of (H - e_i S) on the virtual space    the bound for any M without charge response
The table is fitted by ONE linear solve: the energy after the step is quadratic in theta (charge response included), so no reference is needed.
Run: python3 learned_guess.py [range Å] [number of energy channels]
"""
import sys, time
import numpy as np
from dftb_data import Snap, localize, lowdin

RCUT, NE = 5.0, 2                                                    # change with configure()
TRAIN = ['polyyne_N', 'PTCDA', 'guanine-cytosine', 'diamin_diether', 'dicarboxylic', 'pentacene', 'polyacetylene_N']
TEST = ['ribbon6_N', 'ribbon8_N', 'helicene']
CENTERS, WIDTH = np.arange(1.0, RCUT, 0.6), 0.6


def configure(rcut, ne):
    global RCUT, NE, CENTERS
    RCUT, NE = rcut, ne; CENTERS = np.arange(1.0, rcut, 0.6)

E0, EW = -8.0, 8.0                                                  # orbital energies are about -25..-4 eV


def basis(sn):
    """Slater-Koster matrices B_k as (key, dense n x n). Direction from nu to mu: u."""
    sym = np.array(sn.sym)[sn.at]; ax, at = sn.ax, sn.at; s, p = ax < 0, ax >= 0; n = sn.n
    d = sn.x[:, None] - sn.x[None]; r = np.linalg.norm(d, axis=2); u = d / np.where(r > 0, r, 1)[..., None]
    R = r[at][:, at]; U = u[at][:, at]; one = at[:, None] == at[None]
    uc = np.take_along_axis(U, np.maximum(ax, 0)[:, None, None].repeat(n, 1), 2)[..., 0]
    vc = np.take_along_axis(U, np.maximum(ax, 0)[None, :, None].repeat(n, 0), 2)[..., 0]
    env = np.where((R < RCUT) & ~one, (1 - (R / max(RCUT, 1e-9))**2)**2, 0.0); same = (ax[:, None] == ax[None]) * 1.0
    out = []
    for e in sorted(set(sn.sym)):
        for nm, t in (('s', s), ('p', p)):
            if ((sym == e) & t).any(): out.append(((e, nm), np.diag(1.0 * ((sym == e) & t))))
    for a in sorted(set(sn.sym)):
        for b in sorted(set(sn.sym)):
            ab = (sym[:, None] == a) & (sym[None] == b)
            for k, r0 in enumerate(CENTERS):
                f = env * np.exp(-((R - r0) / WIDTH)**2)
                if a <= b:
                    w = f * (ab | ab.T); q = p[:, None] & p[None]
                    out += [((a, b, 'ss', k), w * (s[:, None] & s[None])), ((a, b, 'pps', k), w * q * uc * vc), ((a, b, 'ppp', k), w * q * (same - uc * vc))]
                X = f * ab * (p[:, None] & s[None]) * uc; out.append(((a, b, 'ps', k), X + X.T))
    return [(k, B) for k, B in out if np.abs(B).max() > 1e-6]


def powers(e): x = (e - E0) / EW; return np.array([x**q for q in range(NE)])


class Table:
    def __init__(self): self.A, self.b, self.keys, self.theta = np.zeros((0, 0)), np.zeros(0), {}, None

    def add(self, sn, B, st):
        """Energy after C -> C - Q M Res: dE = -4 b.theta + 2 theta.A.theta, A with orbital and charge curvature."""
        Res, C, SC, H, L = st['Res'], st['C'], st['SC'], st['H'], st['L']; f = powers(np.diag(L)); keys, X = [], []
        for k, b in B:
            Y = b @ Res; Y -= C @ (SC.T @ Y)
            for q in range(NE): keys.append((q,) + k); X.append((Y * f[q]).astype(np.float32))
        X = np.array(X); K = len(X); SX = np.einsum('ab,kbi->kai', sn.S.astype(np.float32), X, optimize=True); G = np.einsum('ab,kbi->kai', H.astype(np.float32), X, optimize=True) - SX @ L.astype(np.float32)
        x = X.reshape(K, -1); A = (x @ G.reshape(K, -1).T).astype(float); b = (x @ Res.astype(np.float32).ravel()).astype(float)
        dq = np.zeros((K, sn.N)); t = np.einsum('kai,ai->ka', X, SC.astype(np.float32)) + np.einsum('kai,ai->ka', SX, C.astype(np.float32))
        for a in range(sn.N): dq[:, a] = 2 * t[:, sn.off[a]:sn.off[a + 1]].sum(1)
        A += 0.25 * dq @ sn.gam @ dq.T                              # 1/2 dq.gam.dq = 2 * (1/4 ...)
        for k in keys: self.keys.setdefault(k, len(self.keys))
        n = len(self.keys)
        if n > len(self.b): A0, b0 = self.A, self.b; self.A = np.zeros((n, n)); self.b = np.zeros(n); self.A[:len(b0), :len(b0)] = A0; self.b[:len(b0)] = b0
        ix = [self.keys[k] for k in keys]; w = 1 / (Res**2).sum(); self.A[np.ix_(ix, ix)] += w * (A + A.T) / 2; self.b[ix] += w * b

    def fit(self, ridge=1e-5):
        d = np.sqrt(np.abs(np.diag(self.A)) + 1e-12); w, U = np.linalg.eigh(self.A / d / d[:, None]); w = np.maximum(w, 0) + ridge * w.max()
        self.theta = (U @ ((U.T @ (self.b / d)) / w)) / d

    def matrices(self, sn, B): return [sum(self.theta[self.keys[(q,) + k]] * b for k, b in B if (q,) + k in self.keys) for q in range(NE)]


def step_table(Ms, st): f = powers(np.diag(st['L'])); return -sum((M @ st['Res']) * f[q] for q, M in enumerate(Ms))


def step_diag(sn, st): return -st['Res'] / np.maximum(np.diag(st['H'])[:, None] - np.diag(st['L']), 2.0)


def step_exact(sn, st):
    import scipy.linalg as sl
    Sv = sn.S; e, U = sl.eigh(st['H'], Sv); V, ev = U[:, sn.m:], e[sn.m:]; l, W = np.linalg.eigh(st['L'])
    return -V @ (((V.T @ st['Res']) @ W) / (ev[:, None] - l)) @ W.T


def pair(name, a=1, b=2):
    s0, s1 = Snap(name, a), Snap(name, b); C0 = localize(s0, s0.exact()); s1.Eref = s1.state(s1.exact())['E']; return s1, C0


def run(sn, C0, step, n, damp=1.0):
    """Errors in meV/atom after 0..n steps. Exact line search along each step stays out: the raw quality of the guess is the question."""
    st = sn.state(C0); out = [(st['E'] - sn.Eref) / sn.N * 1e3]
    for _ in range(n): st = sn.state(st['C'] + damp * step(st)); out.append((st['E'] - sn.Eref) / sn.N * 1e3)
    return out


if __name__ == '__main__':
    if len(sys.argv) > 2: configure(float(sys.argv[1]), int(sys.argv[2]))
    t0 = time.time(); T = Table(); data = []
    for nm in TRAIN:
        for a, b in ((1, 2), (3, 0)): sn, C0 = pair(nm, a, b); data.append((sn, basis(sn), sn.state(C0)))
    for rnd in range(3):                                            # later rounds see the residuals that the operator itself leaves behind
        for i, (sn, B, st) in enumerate(data):
            if rnd: st = sn.state(st['C'] + step_table(T.matrices(sn, B), st)); data[i] = (sn, B, st)
            T.add(sn, B, st)
        T.fit()
    print(f'fit: {len(T.theta)} numbers, range {RCUT} Å, {NE} energy channels, {time.time()-t0:.1f} s; error after 0,1,2,3.. steps [meV/atom]')
    fm = lambda v: ' '.join(f'{x:9.4f}' for x in v)
    for group, names in (('trained', TRAIN), ('UNSEEN molecules', TEST)):
        print(group)
        for nm in names:
            sn, C0 = pair(nm, 2, 3); Ms = T.matrices(sn, basis(sn)); lo = min(np.linalg.eigvalsh(M0)[0] for M0 in [sum(M * f for M, f in zip(Ms, powers(np.array(e)))) for e in (-22., -14., -7.)])
            print(f'  {nm:17s} N={sn.N:3d} gap {sn.eps[sn.m]-sn.eps[sn.m-1]:.2f} eV  lowest eigenvalue of M {lo:+.3f}')
            for lab, stp in (('diag', lambda st: step_diag(sn, st)), ('table', lambda st: step_table(Ms, st)), ('exact', lambda st: step_exact(sn, st))): print(f'      {lab:6s}', fm(run(sn, C0, stp, 4)))
    print(f'{time.time()-t0:.1f} s')
