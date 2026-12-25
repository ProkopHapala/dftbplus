"""Real DFTB matrices exported by scripts/omm_local_export.rhai, and the small dense helpers shared by the prototypes. Units eV, Å; p order (py, pz, px)."""
import os
import numpy as np

HA = 27.211386
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../debug/omm_local/npy')
P_AXIS = np.array([-1, 1, 2, 0])                                    # cartesian axis of AO slot 0..3 (-1 = s)


class Snap:
    """One geometry: dense H0, S over physical AOs, gamma, charges."""
    def __init__(self, name, g):
        d = f'{ROOT}/{name}/g{g}/'; L = lambda f: np.load(d + f + '.npy')
        self.name, self.g = name, g
        self.sym = open(d + 'species.txt').read().split(); self.x = L('x'); self.N = len(self.x)
        norb, rp, ci = (L(f).astype(int) for f in ('norb', 'row_ptr', 'col_idx')); h0, s = L('h0').astype(float) * HA, L('s').astype(float)
        off = np.concatenate([[0], np.cumsum(norb)]); n = off[-1]; H, S = np.zeros((n, n)), np.zeros((n, n))
        for i in range(self.N):
            for b in range(rp[i], rp[i + 1]):
                j = ci[b]; H[off[i]:off[i + 1], off[j]:off[j + 1]] = h0[b, :norb[i], :norb[j]]; S[off[i]:off[i + 1], off[j]:off[j + 1]] = s[b, :norb[i], :norb[j]]
        self.H0, self.S = (H + H.T) / 2, (S + S.T) / 2; self.n, self.off, self.norb = n, off, norb
        self.at = np.repeat(np.arange(self.N), norb); self.slot = np.concatenate([np.arange(k) for k in norb]); self.ax = P_AXIS[self.slot]
        self.gam, self.q, self.q0 = L('gamma') * HA, L('q'), L('q0')
        keep = (np.arange(self.N * 4) % 4) < np.repeat(norb, 4); self.lewis = L('lewis')[keep]; self.kind, self.home = L('kind'), L('home')
        self.m = self.lewis.shape[1]

    def hscc(self, q):
        v = (self.gam @ (q - self.q0))[self.at]; return self.H0 + 0.5 * self.S * (v[:, None] + v[None])

    def state(self, C):
        """C made orthonormal (Löwdin); its charges, H, residual and total energy (without repulsion)."""
        C = lowdin(C, self.S); SC = self.S @ C; q = np.bincount(self.at, 2 * (C * SC).sum(1), self.N); H = self.hscc(q)
        HC = H @ C; L = C.T @ HC; dq = q - self.q0
        E = 2 * np.vdot(C, self.H0 @ C) + 0.5 * dq @ self.gam @ dq
        return dict(C=C, SC=SC, H=H, HC=HC, L=L, Res=HC - SC @ L, q=q, E=E)

    def exact(self):
        """Occupied eigenvectors at the exported self-consistent charges, polished by a few charge iterations."""
        import scipy.linalg as sl
        q = self.q
        for _ in range(3):
            e, U = sl.eigh(self.hscc(q), self.S); C = U[:, :self.m]; q1 = np.bincount(self.at, 2 * (C * (self.S @ C)).sum(1), self.N); q = 0.8 * q + 0.2 * q1
        self.eps = e; return C


def lowdin(C, S):
    w, V = np.linalg.eigh(C.T @ S @ C); return C @ (V / np.sqrt(w)) @ V.T


def localize(sn, Cocc):
    """Lewis orbitals projected on the occupied space, orthonormalized symmetrically."""
    return lowdin(Cocc @ (Cocc.T @ sn.S @ sn.lewis), sn.S)
