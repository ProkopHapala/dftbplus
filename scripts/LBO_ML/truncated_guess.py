#!/usr/bin/env python3
"""The step that the sparse GPU kernels implement, on real DFTB matrices: truncated orbitals, learned table, no matrix inverse.
    O = Ct S C,  A = Ct H C,  r = 1 - O,  Z = 1 + r + r^2 ~ 1/O (error r^3)
    Res = HC Z - SC (Z A Z)                  residual (multipliers = Pauli forces between orbitals)
    dC  = mask * [ -sum_q M_q Res_i f_q(e_i) + 1/2 C (1 - O) ]     learned step + orthonormalization
Supports: atom B stays in orbital i if 2 sum_{mu in B} C_mu,i^2 (H_mu,mu - e_i) > eps for the OLD geometry's orbitals: no labels, one eps.
Energies are evaluated with the exact inverse of O (E_ex) and with D = 2 C Z C^T, as the GPU will do (E_Z).
Run: python3 truncated_guess.py [eps eV] [range Å] [energy channels]"""
import sys, time
import numpy as np
import learned_guess as G
from dftb_data import Snap, localize


def support(sn, st, eps):
    w = 2 * st['C']**2 * np.maximum(np.diag(st['H'])[:, None] - np.diag(st['L']), 2.0); keep = np.array([w[sn.off[a]:sn.off[a + 1]].sum(0) > eps for a in range(sn.N)])
    for k in (0, 1): keep[sn.home[:, k], np.arange(sn.m)] = True
    return keep


def series(r): return np.eye(len(r)) + r + r @ r


def state(sn, C, exact=False):
    SC = sn.S @ C; O = C.T @ SC; Z = np.linalg.inv(O) if exact else series(np.eye(sn.m) - O); Y = C @ Z
    q = np.bincount(sn.at, 2 * (Y * SC).sum(1), sn.N); H = sn.hscc(q); HC = H @ C; A = C.T @ HC; dq = q - sn.q0; L = Z @ A @ Z
    return dict(C=C, SC=SC, O=O, H=H, L=L, Res=HC @ Z - SC @ L, q=q, E=2 * np.vdot(Y, sn.H0 @ C) + 0.5 * dq @ sn.gam @ dq, e=np.diag(L))


class MaskedTable(G.Table):
    """Same fit, but each trial step is cut to the support before its energy is computed."""
    def add(self, sn, B, st, mask):
        f = G.powers(st['e']); f4 = np.float32; R = st['Res'].astype(f4); C, S, H = st['C'].astype(f4), sn.S.astype(f4), st['H'].astype(f4); SC = S @ C; Oi = np.linalg.inv(st['O']).astype(f4); L = (Oi @ (C.T @ H @ C) @ Oi)
        keys, X = [], []
        for k, b in B:
            Y0 = b.astype(f4) @ R
            for q in range(G.NE): Y = Y0 * f[q].astype(f4) * mask; keys.append((q,) + k); X.append(Y - C @ (Oi @ (SC.T @ Y)))
        X = np.array(X, f4); K = len(X); SX = np.array([S @ x for x in X]); g = np.array([H @ x for x in X]) - SX @ L; x = X.reshape(K, -1)
        A = (x @ g.reshape(K, -1).T).astype(float); b = (x @ R.ravel()).astype(float); t = (X * SC).sum(2) + (SX * C).sum(2)
        dq = 2 * np.add.reduceat(t, sn.off[:-1], axis=1).astype(float); A += 0.25 * dq @ sn.gam @ dq.T
        for k in keys: self.keys.setdefault(k, len(self.keys))
        n = len(self.keys)
        if n > len(self.b): A0, b0 = self.A, self.b; self.A = np.zeros((n, n)); self.b = np.zeros(n); self.A[:len(b0), :len(b0)] = A0; self.b[:len(b0)] = b0
        ix = [self.keys[k] for k in keys]; w = 1 / (st['Res']**2 * mask).sum(); self.A[np.ix_(ix, ix)] += w * (A + A.T) / 2; self.b[ix] += w * b


def step(sn, Ms, st, mask): f = G.powers(st['e']); return mask * (-sum((M @ st['Res']) * f[q] for q, M in enumerate(Ms)) + 0.5 * (st['C'] - st['C'] @ st['O']))


def prepare(nm, a, b, eps):
    s0 = Snap(nm, a); st0 = s0.state(localize(s0, s0.exact())); keep = support(s0, st0, eps); sn = Snap(nm, b); sn.Eref = sn.state(sn.exact())['E']; mask = keep[sn.at] * 1.0
    return sn, keep, mask, st0['C'] * mask


def train(names, eps, rounds=3, pairs=((1, 2), (3, 0))):
    T = MaskedTable(); data = []
    for nm in names:
        for a, b in pairs: sn, _, mask, C = prepare(nm, a, b, eps); data.append([sn, G.basis(sn), mask, state(sn, C)])
    for rnd in range(rounds):
        for d in data:
            if rnd: d[3] = state(d[0], d[3]['C'] + step(d[0], T.matrices(d[0], d[1]), d[3], d[2]))
            T.add(d[0], d[1], d[3], d[2])
        T.fit()
    return T


if __name__ == '__main__':
    EPS = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-4
    if len(sys.argv) > 3: G.configure(float(sys.argv[2]), int(sys.argv[3]))
    t0 = time.time(); T = train(G.TRAIN, EPS)
    print(f'eps {EPS:.0e} eV, table: {len(T.theta)} numbers, range {G.RCUT} Å, {G.NE} channels, fit {time.time()-t0:.1f} s.  E - E_exact [meV/atom] after 0,1,2.. steps; then |1-O| max')
    for nm in G.TEST + ['PTCDA', 'diamin_diether']:
        sn, keep, mask, C = prepare(nm, 2, 3, EPS); Ms = T.matrices(sn, G.basis(sn)); ex, ez, r = [], [], []
        for k in range(9):
            st = state(sn, C); r.append(np.abs(np.eye(sn.m) - st['O']).max()); ez.append((st['E'] - sn.Eref) / sn.N * 1e3); ex.append((state(sn, C, True)['E'] - sn.Eref) / sn.N * 1e3)
            C = C + step(sn, Ms, st, mask)
        k = keep.sum(0); fm = lambda v, p: ' '.join(format(x, p) for x in v)
        print(f'  {nm:15s} N={sn.N:3d} atoms/orbital mean {k.mean():.1f} max {k.max()}, filling {mask.mean()*100:.0f}%\n      E_ex {fm(ex, "8.3f")}\n      E_Z  {fm(ez, "8.3f")}\n      |1-O| {fm(r, "7.4f")}')
    print(f'{time.time()-t0:.1f} s')
