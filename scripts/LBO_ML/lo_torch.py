"""Localized-orbital step in batched PyTorch (dense, masked): same equations as omm_sparse.cl. Shared by the soft-mode test and the training.
State: C [B, 4N, m] with support mask; padded orbitals are zero columns."""
import numpy as np
import torch


def deform(x, kind, amp, rng=None):
    """Collective deformation of a molecule [N, 3] scaled so that the LARGEST atomic displacement (after removing rigid motion) is `amp` Å. Axes: 0 = longest."""
    c = x.mean(0); w, V = np.linalg.eigh((x - c).T @ (x - c)); V = V[:, ::-1]; y = (x - c) @ V; X, Y, Z = y.T; o = 0 * X; L = np.ptp(X) / 2
    u = {'stretch': (X, o, o), 'shear': (Y, X, o), 'bend_out': (o, o, X * X), 'bend_in': (o, X * X, o), 'twist': (o, -X * Z, X * Y), 'wave': (o, o, np.sin(np.pi * X / L) * L)}
    if kind == 'noise': d = rng.normal(size=y.shape)
    elif kind == 'random': d = y @ rng.normal(size=(3, 3)) + np.einsum('na,nb,kab->nk', y, y, rng.normal(size=(3, 3, 3))) / L     # any smooth deformation: linear + quadratic field
    else: d = np.array(u[kind]).T
    # remove translation and rotation (first order), then scale; bending is made length-preserving to second order by the scale being small
    d = d - d.mean(0); A = np.zeros((3 * len(y), 3)); E = np.eye(3)
    for k in range(3): A[:, k] = np.cross(E[k], y).ravel()
    d = d - (A @ np.linalg.lstsq(A, d.ravel(), rcond=None)[0]).reshape(-1, 3); d *= amp / np.linalg.norm(d, axis=1).max(); return (y + d) @ V.T + c


RC = 1.9        # Å, longest bond in the surroundings that define the rotation of an atom (Si: 2.8)
W_STAY = 0.1    # Å^2, weak preference for no rotation: around a straight chain the rotation about its axis is undetermined, and noise would pick it (pi orbitals turned at random)


def local_rotation(x0, x1, real, r, rc=None):
    """Best rotation of each atom's surroundings (bonded neighbours and their neighbours): [B, N, 3, 3], y = R x."""
    rc = rc or RC
    w1 = ((r < rc) & real[:, :, None] & real[:, None]).to(x0.dtype); w = ((w1 @ w1 + w1) > 0).to(x0.dtype); d0, d1 = x0[:, None] - x0[:, :, None], x1[:, None] - x1[:, :, None]
    H = torch.einsum('bij,bijk,bijl->bikl', w, d1, d0) + W_STAY * torch.eye(3, device=x0.device, dtype=x0.dtype); U, s, Vh = torch.linalg.svd(H.double()); D = torch.ones_like(s); D[..., 2] = torch.det(U @ Vh).sign(); return (U * D[..., None, :] @ Vh).to(x0.dtype)


def local_rotation_fast(x0, x1, real, r, rc=None, squarings=14):
    """Same as local_rotation, without SVD: largest eigenvector of Horn's 4x4 quaternion matrix by repeated squaring; also fine for planar surroundings."""
    rc = rc or RC
    w1 = ((r < rc) & real[:, :, None] & real[:, None]).to(x0.dtype); w = ((w1 @ w1 + w1) > 0).to(x0.dtype); d0, d1 = x0[:, None] - x0[:, :, None], x1[:, None] - x1[:, :, None]
    S = torch.einsum('bij,bijk,bijl->bikl', w, d0, d1) + W_STAY * torch.eye(3, device=x0.device, dtype=x0.dtype); a, b_, c = S.unbind(-2); (xx, xy, xz), (yx, yy, yz), (zx, zy, zz) = a.unbind(-1), b_.unbind(-1), c.unbind(-1)
    K = torch.stack([xx + yy + zz, yz - zy, zx - xz, xy - yx, yz - zy, xx - yy - zz, xy + yx, zx + xz, zx - xz, xy + yx, yy - xx - zz, yz + zy, xy - yx, zx + xz, yz + zy, zz - xx - yy], -1).reshape(*S.shape[:-2], 4, 4)
    I = torch.eye(4, dtype=K.dtype, device=K.device); s = K.norm(dim=(-1, -2), keepdim=True) + 1e-12; K = K / s + I
    for _ in range(squarings): K = K @ K; K = K / K.norm(dim=(-1, -2), keepdim=True)
    q = torch.gather(K, -1, K.norm(dim=-2).argmax(-1)[..., None, None].expand(*K.shape[:-1], 1))[..., 0]; q = q / q.norm(dim=-1, keepdim=True); w_, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w_ * z), 2 * (x * z + w_ * y), 2 * (x * y + w_ * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w_ * x), 2 * (x * z - w_ * y), 2 * (y * z + w_ * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


def rotate(C, R):
    """Turn the p coefficients (order y, z, x) with R."""
    B, N4, m = C.shape; C = C.reshape(B, N4 // 4, 4, m); ix = torch.tensor([1, 2, 0], device=C.device); Rp = R[:, :, ix][..., ix]; return torch.cat([C[:, :, :1], Rp @ C[:, :, 1:]], 2).reshape(B, N4, m)


def masked_lowdin(C, S, occ):
    O = C.mT @ S @ C + torch.diag_embed(1 - occ); w, V = torch.linalg.eigh(O); return C @ (V / w.clamp(min=1e-9).sqrt()[:, None]) @ V.mT


def localize(b, Cocc, lewis, occ): return masked_lowdin(Cocc @ (Cocc.mT @ (b.S @ lewis)), b.S, occ)


def support(b, C, H, eps, home):
    """[B, N, m]: atoms whose loss 2 sum C^2 (H_mu,mu - e_i) exceeds eps."""
    e = (C * (H @ C)).sum(1); w = 2 * C**2 * (torch.diagonal(H, dim1=1, dim2=2)[..., None] - e[:, None]).clamp(min=2.0); k = b.atoms(w) > eps
    for j in (0, 1): k.scatter_(1, home[:, None, :, j], True)
    return k


class CarriedInverse:
    """Inverse overlap carried along a path: Z <- Z (2 - O Z), so the error (1 - O Z) is squared at every evaluation. Pass it as zexact / exact; n = Newton steps per evaluation."""
    def __init__(self, n=1): self.Z, self.n = None, n
    def __call__(self, O, I):
        Z = I + (I - O) + (I - O) @ (I - O) if self.Z is None else self.Z
        for _ in range(self.n): Z = Z @ (2 * I - O @ Z)
        self.Z = (0.5 * (Z + Z.mT)).detach(); return self.Z


def evaluate(b, C, occ, exact=False):
    """Charges, Hamiltonian, residual, total energy (no repulsion). exact: True = true inverse of the overlap, 'newton' = 1 + r + r^2 and one Newton step (error r^6), False = 1 + r + r^2, CarriedInverse = from the previous call."""
    SC = b.S @ C; I = torch.diag_embed(occ); O = C.mT @ SC; r = I - O; Z = torch.linalg.inv(O + torch.diag_embed(1 - occ)) * occ[:, None] * occ[..., None] if exact is True else exact(O, I) if callable(exact) else I + r + r @ r
    if isinstance(exact, str) and exact == 'newton': Z = Z @ (2 * I - O @ Z)
    Y = C @ Z; dq = b.atoms(2 * (Y * SC).sum(-1)) - b.q0; H, v = b.hscc(dq); HC = b.H0 @ C + 0.5 * (v[..., None] * SC + b.S @ (v[..., None] * C)); A = C.mT @ HC
    E = 2 * (Y * (b.H0 @ C)).double().sum((1, 2)) + 0.5 * (dq * (b.gam @ dq[..., None])[..., 0]).double().sum(1)      # sums in f64: the differences are 1e-6 of the total
    return dict(SC=SC, r=r, Z=Z, HC=HC, A=A, H=H, dq=dq, v=v, E=E, Res=HC - SC @ (Z @ A if exact else A + r @ A), e=torch.diagonal(A, dim1=1, dim2=2))


def energy_at(sk, z, x, C, occ):
    """Energy as a differentiable function of positions at fixed C (exact inverse): its gradient is the exact force of these orbitals."""
    from torch_dftb import Batch
    b = Batch(sk, z, x); return evaluate(b, C, occ, exact=True)['E']


def forces(sk, z, x, C, occ): x = x.detach().requires_grad_(True); return -torch.autograd.grad(energy_at(sk, z, x, C, occ).sum(), x)[0]


def run(b, C, mask, occ, model, steps, depth=2, exact=True, on_state=None, orth=1.0, zexact=False, grad=False, hist=None, rref=None, dead=0.0):
    """Learned steps with Anderson mixing. Returns the list of C and of energies (true inverse) after 0..steps steps.
    orth: weight of the push towards mutual orthogonality (off-diagonal r; the norm is always restored); zexact: inverse overlap in the residual, see evaluate; grad: Res Z instead of Res, the true energy gradient / 4 for overlapping orbitals.
    rref: 1 - overlap of reference orbitals; the push orth then goes towards THAT overlap, not towards orthogonality. dead: overlaps below it are left alone, only the excess is pushed back.
    hist: [list of C, list of steps] of earlier calls, continued and updated in place (mixing across geometries; the caller turns them with the atoms)."""
    Cs, Es, hC, hG = [C], [], *(hist if hist is not None else ([], []))
    for k in range(steps + 1):
        st = evaluate(b, C, occ, exact=zexact); st['Res'] = st['Res'] @ st['Z'] if grad else st['Res']; Es.append(evaluate(b, C, occ, exact=True)['E'] if exact else st['E'])
        if on_state is not None: on_state(st)
        if k == steps: break
        rp = st['r'] if rref is None else st['r'] - rref; rp = torch.sign(rp) * (rp.abs() - dead).clamp(min=0) if dead else rp; G = mask * (model(b, C, st, mask) + 0.5 * C @ (st['r'] if orth == 1.0 and not dead else orth * (rp - torch.diag_embed(torch.diagonal(rp, dim1=1, dim2=2))) + orth * torch.diag_embed(torch.diagonal(st['r'], dim1=1, dim2=2)) + (1 - orth) * torch.diag_embed(torch.diagonal(st['r'], dim1=1, dim2=2)))); hC.append(C); hG.append(G); hC, hG = hC[-depth - 1:], hG[-depth - 1:]; Cn = C + G
        if len(hG) > 1:
            dG = torch.stack([G - g for g in hG[:-1]], 1).flatten(2); dg = dG.detach(); A = dg @ dg.mT; tr = A.diagonal(dim1=1, dim2=2).sum(-1)[:, None, None]; c = torch.linalg.solve(A + (1e-5 * tr + 1e-20) * torch.eye(A.shape[-1], device=C.device, dtype=C.dtype), dg @ G.detach().flatten(1)[..., None])[..., 0]    # coefficients without gradient: their solve is singular once a sample has converged
            for j in range(len(hG) - 1): Cn = Cn - c[:, j, None, None] * (C - hC[j] + G - hG[j])
        C = Cn; Cs.append(C)
    if hist is not None: hist[0], hist[1] = hC, hG
    return Cs, Es


class Fitted14:
    """The 14 numbers of truncated_guess.py: M = t0 + t1 (e_i + 8)/8 per element and s/p."""
    def __init__(self, path, dev, dt):
        th = np.load(path, allow_pickle=True).item(); from torch_dftb import ELEMS; self.t = torch.tensor([[[th.get((q, e, l), 0.0) for q in (0, 1)] for l in 'sppp'] for e in ELEMS], dtype=dt, device=dev)
    def __call__(self, b, C, st, mask): t = self.t[b.z.clamp(min=0)].flatten(1, 2); return -(t[..., :1] + t[..., 1:] * ((st['e'] + 8) / 8)[:, None]).clamp(min=0.01) * st['Res']
