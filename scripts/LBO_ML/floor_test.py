#!/usr/bin/env python3
"""Where does the error floor come from? Every line is an ideal calculation or a solver, on the same start; error against the exact solution: energy [meV/atom] / rms force [eV/Å].
Run: python3 floor_test.py [trained model file] [its config]"""
import sys, time
import numpy as np, torch
import torch_dftb as D, lo_torch as L, stencil as S
dev, f8 = 'cuda', torch.float64


class LocalNewton:
    """Best step of the form dC_i = -M_i Res_i without charge response: exact inverse of (H - e_i S) in the support, occupied space shifted away."""
    def __call__(self, b, C, st, mask):
        P = C @ C.mT; H = st['H'][0] + 60 * (b.S @ P @ b.S)[0]; e = st['e'][0]; m = mask[0].T; K = (H[None] - e[:, None, None] * b.S[0][None]) * m[:, :, None] * m[:, None]; K = K + torch.diag_embed(1 - m)
        return -torch.linalg.solve(K, (m * st['Res'][0].T)[..., None])[..., 0].T[None]



class CoupledNewton:
    """Exact linear step in the supports at fixed charges, H X Z - S X Z A Z = -Res Z with occupied directions projected out (they cost no energy, so orbitals may overlap), by conjugate gradients. couple=False keeps only the diagonal of the orbital matrices: the best any kernel can do that updates orbital i from its own residual. Use with grad=True."""
    def __init__(self, base, couple=True, it=150, tol=1e-3): self.base, self.couple, self.it, self.tol = base, couple, it, tol
    def __call__(self, b, C, st, mask):
        Z = Z0 = st['Z']; W = Z @ st['A'] @ Z; Z, W = (0.5 * (q + q.mT) for q in (Z, W))
        if not self.couple: Z, W = (torch.diag_embed(torch.diagonal(q, dim1=1, dim2=2)) for q in (Z, W))
        SC = st['SC']; Qr = lambda X: X - C @ (Z0 @ (SC.mT @ X)); Ql = lambda Y: Y - SC @ (Z0 @ (C.mT @ Y)); op = lambda X: mask * Ql(st['H'] @ (q := Qr(X)) @ Z - b.S @ q @ W); M = -self.base(b, C, dict(e=st['e'], Res=torch.ones_like(C)), mask) * mask
        X = torch.zeros_like(C); R = -mask * st['Res']; R0 = float(R.norm()); Y = M * R; P = Y; rz = (R * Y).sum()
        for _ in range(self.it):
            Q = op(P); pq = (P * Q).sum()
            if float(pq) <= 0: self.note = 'negative curvature'; break
            a = rz / pq; X = X + a * P; R = R - a * Q
            if float(R.norm()) < self.tol * R0: break
            Y = M * R; rn = (R * Y).sum(); P = Y + rn / rz * P; rz = rn
        self.rel = float(R.norm()) / R0; return X


def diag(b, dq):
    """Full diagonalization with the Hamiltonian of the given charges (no truncation, no self-consistency)."""
    H = b.hscc(dq)[0][0]; Li = torch.linalg.inv(torch.linalg.cholesky(b.S[0])); e, U = torch.linalg.eigh(Li @ H @ Li.T); return (Li.T @ U)[:, :int(b.nocc[0])][None]


def minimum(b, C, mask, occ, base, it=200):
    """True minimum of the energy (exact inverse) inside the fixed supports, by L-BFGS."""
    with torch.no_grad(): w = (-base(b, C, dict(e=L.evaluate(b, C, occ)['e'], Res=torch.ones_like(C)), mask)).sqrt() * mask
    X = torch.zeros_like(C, requires_grad=True); opt = torch.optim.LBFGS([X], max_iter=it, history_size=15, line_search_fn='strong_wolfe', tolerance_grad=1e-6, tolerance_change=1e-12)
    def f(): opt.zero_grad(); E = L.evaluate(b, C + w * X, occ, exact=True)['E'].sum(); E.backward(); return E
    opt.step(f); f(); return (C + w * X).detach(), float(X.grad.abs().max())


if __name__ == '__main__':
    base = L.Fitted14(S.TH, dev, f8); sk = D.SKTables(dev, f8); fn = sys.argv[1] if len(sys.argv) > 1 else 'stencil_R4_L0.pt'; cfg = dict(x.split('=') for x in (sys.argv[2] if len(sys.argv) > 2 else 'R=4,L=0,W=32').split(','))
    M = S.Stencil(base, float(cfg['R']), int(cfg['W']), int(cfg['L']), 1, 0, 0, *(int(cfg.get(k, 0)) for k in 'HPG')).to(dev).double(); M.load_state_dict(torch.load(f'{D.ROOT}/{fn}', map_location=dev)); res, gr, t0 = {}, [], time.time(); names = []
    for c in S.test_cases():
        if c['big'] or c['kind'] != ('noise' if len(names) % 2 else 'random') or c['name'] in names: continue
        if time.time() - t0 > 45: print('  time limit: remaining molecules skipped'); break
        names.append(c['name']); b = D.Batch(sk, c['z'], c['x']); mask = c['mask'].to(f8); occ = torch.ones(1, c['C'].shape[2], dtype=f8, device=dev); C0 = c['C']; row = {}
        with torch.no_grad():
            dq0 = L.evaluate(b, C0, occ, exact=True)['dq']; Ca = diag(b, dq0); Cb = diag(b, L.evaluate(b, Ca, occ, exact=True)['dq']); row['start'] = C0; row['A1 full diagonalization, start charges'] = Ca; row['A2 second diagonalization, new charges'] = Cb
            for lab, mod, ks in (('14 numbers', base, (1, 2, 3, 10, 40)), ('learned', M, (1, 2, 3, 10, 40)), ('local Newton', LocalNewton(), (1, 2, 3, 10))):
                Cs, _ = L.run(b, C0, mask, occ, mod, max(ks), exact=False)
                for k in ks: row[f'{lab}, {k} steps'] = Cs[k]
        row['B energy minimum inside the supports'], g = minimum(b, row['learned, 3 steps'], mask, occ, base); gr.append(g)
        for k, C in row.items(): E = float(L.evaluate(b, C, occ, exact=True)['E'][0] - c['E'][0]) / b.N * 1e3; res.setdefault(k, []).append((max(E, 1e-3), float((L.forces(sk, b.z, b.x, C, occ) - c['F']).pow(2).sum(-1).mean().sqrt())))
    print(f'{len(names)} molecules, {time.time()-t0:.0f} s; L-BFGS largest gradient {max(gr):.1e}'); [print(f'{k:42s} {np.exp(np.nanmean(np.log(np.array(v)[:, 0]))):7.3f} / {np.exp(np.nanmean(np.log(np.array(v)[:, 1]))):.4f}' + ('  (some not finite)' if not np.isfinite(v).all() else '')) for k, v in res.items()]
