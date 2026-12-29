#!/usr/bin/env python3
"""Slaved tails (M8 in IDEAS.md), no training: only short orbitals Q (inside a core K) are carried; the tail T on a shell of atoms outside the core follows from the residual of Q there. f64 throughout.
  r = H Q - S Q Z A, Z = (Q'SQ)^-1, A = Q'HQ; per group g of 4 orbitals and per shell atom b a small linear problem  h_bb T_b - s_bb T_b (O_gg^-1 A_gg) = -r_b  with
    raw    h_bb = H_bb, s_bb = S_bb, as in the idea. Not positive: the levels of an atom lie on both sides of the orbital energies
    shift  s_bb = S_bb, h_bb = diagonal block of H + S Q (ETA Z - Z A Z) Q'S: the levels occupied by Q are moved up to ETA; positive. One more 4 x 4 matrix per atom from S Q and Q'HQ
    block  h_bb, s_bb = diagonal blocks of (1 - SP) H (1 - PS) and (1 - SP) S (1 - PS): the space occupied by Q is projected out. Leaves large occupied parts in T: useless with a first-order inverse overlap; preconditioner of relax()
    shell  the equation of `shift` with all atoms of the shell and all orbitals coupled (conjugate gradients, start = shift): best first-order tail on this shell
    net    trained network applied to the residual on core + shell (weights NET, default t_tail_8000), as `rebuilt` in core_tail_test.py
  shell: H = every atom that H, S reach from the core (5.3 Å); L = those of them inside the long support (eps 1e-5); a number = atoms within that many Å of the core
Density of X = Q + T, energy E = 2 tr(P H0) + 1/2 dq gamma dq with dq from P S, force = -dE/dx (autograd) at fixed coefficients Q, T:
    ex   P = X (X'SX)^-1 X'
    eng  P = X (2 - O) X', O = X'SX without the tail-tail part between different orbitals (first order, as the engine)
    lin  P = Q (2 - O) Q' + Q T' + T Q', O = Q'SQ + Q'ST + T'SQ: strictly linear in T
Run (SK_DIR = mio-1-1; DEV = cpu (default) or cuda; cuda only through the lock files):
  python3 slaved_tail_test.py static <system,...> <core eps,...> [rows,...]      system: test molecule, stack<k> (with SIH=<kernel>: crystal of train_sih.py), ribbon<w>x<L>, or set<j> = batch j of the 8 test batches of E60 (last geometry)
      a core is a number (eps, support per orbital), u<eps> (united over the group of 4), s<R>, h<R> (sphere of R Å around the centre of the group), see core_of()
  python3 slaved_tail_test.py path <core eps,...> <variant,...> [long=150] [batches=0,1,..] [budget=<seconds>: skip stored results, stop in time]      dynamics of E60; variants see VARIANTS
  python3 slaved_tail_test.py terms <system,...> <core eps,...>            length of the term lists
  python3 slaved_tail_test.py widths <system,...> <eps,...>              radii of the supports against orbital energy
  python3 slaved_tail_test.py crossing <system> <core,...> [n=12]           jumps of the error when atoms enter or leave the supports
  python3 slaved_tail_test.py broad <system,...> <eps,...>                 candidate pairs of groups from bounding spheres and boxes against the true contacts
  python3 slaved_tail_test.py member <system> <small|large|away> [n=150] [budget=50]   (away: small plus a steady collective deformation that ends 1 Å from the start) how the atom lists, centres and contacts change along a path (repeat until all geometries are done)
  python3 slaved_tail_test.py grouping <system,...> <core eps,...>         padding by the groups of 4
  python3 slaved_tail_test.py table <static|path>                           averages of everything stored so far
Results are appended as npz to debug/omm_local/tails."""
import os, sys, time, glob, resource
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2'); os.environ.setdefault('OMP_NUM_THREADS', '2'); os.environ.setdefault('SK_DIR', os.path.expanduser('~/SIMULATIONS/dftbplus/slakos/mio-1-1'))
import numpy as np, torch
import core_tail_test as X
from sparse_step import group
T, TP, L, D, pace, f4, f8 = X.T, X.TP, X.L, X.D, X.pace, X.f4, X.f8; torch.set_num_threads(2); DEV = os.environ.get('DEV', 'cpu'); T.dev = TP.dev = DEV; OUT = f'{D.ROOT}/../tails'; NET = os.environ.get('NET', 't_tail_8000'); os.makedirs(OUT, exist_ok=True)
SIH = os.environ.get('SIH')                                               # name of a trained kernel of train_sih.py: hydrogenated silicon crystals (tables pbc-0-3) instead of H, C, N, O
if SIH: import train_sih as TS; T.tables = lambda m, dt: (setattr(D, 'SK_DIR', f'{T.SL}/pbc-0-3'), D.SKTables(DEV, dt))[1]
at4 = lambda m: m.reshape(m.shape[0], m.shape[1] // 4, 4, -1).amax(2)                                # AO mask -> atom mask
ao4 = lambda k, b, occ: k.to(f8).repeat_interleave(4, 1) * b.ao[..., None] * occ[:, None]


def network():
    if SIH: n = TS.network(SIH).to(DEV).double(); n.base.t = n.base.t.detach().double(); return n, 0.0
    n = T.network(NET); n = n.double(); n.base.t = n.base.t.detach().double(); return (n.base if n.only else n), (0.0 if n.raw else T.shift('mio'))


# ---------------------------------------------------------------- state, density, forces
def groups(mask, occ):
    """[B, G, 4] orbital numbers of the groups of the engine; padded orbitals and empty places = m."""
    m = mask.shape[2]; k = at4(mask).bool().cpu().numpy(); on = [np.nonzero(o)[0] for o in occ.cpu().numpy()]; gr = [[o[q] for q in group(k[i][:, o])] for i, o in enumerate(on)]; G = max(map(len, gr)); g = np.full((len(k), G, 4), m)
    for i, q in enumerate(gr):
        for j, o in enumerate(q): g[i, j, :len(o)] = o
    return torch.tensor(g, device=mask.device)


def state(b, C, occ, dq=None, H=None):
    """Residual and projections with the exact inverse; charges of C itself unless dq or H are given."""
    I = torch.diag_embed(1 - occ); SC = b.S @ C; O = C.mT @ SC; Z = torch.linalg.inv(O + I) * occ[:, None] * occ[..., None]; Z = 0.5 * (Z + Z.mT)
    q = b.atoms(2 * ((C @ Z) * SC).sum(-1)) - b.q0; v = None
    if H is None: H, v = b.hscc(q if dq is None else dq)
    HC = H @ C; A = C.mT @ HC; ZA = Z @ A; return dict(C=C, SC=SC, O=O, Z=Z, q=q, H=H, v=v, HC=HC, A=A, ZA=ZA, Res=HC - SC @ ZA)


def rho(S, Q, Tl, occ, how, K):
    I = torch.diag_embed(occ)
    if how == 'lin': o = Q.mT @ (S @ Tl); return Q @ (2 * I - Q.mT @ (S @ Q) - o - o.mT) @ Q.mT + Q @ Tl.mT + Tl @ Q.mT
    C = Q + Tl; O = C.mT @ (S @ C)
    if how == 'ex': return C @ (torch.linalg.inv(O + torch.diag_embed(1 - occ)) * occ[:, None] * occ[..., None]) @ C.mT
    M = Tl.mT @ (S @ Tl); return C @ (2 * I - O + M - torch.diag_embed(torch.diagonal(M, dim1=1, dim2=2))) @ C.mT


def energy(b, P): dq = b.atoms(2 * (P * b.S).sum(-1)) - b.q0; return 2 * (P * b.H0).sum((1, 2)) + 0.5 * (dq * (b.gam @ dq[..., None])[..., 0]).sum(1), dq


def force(sk, z, x, Q, Tl, occ, how, K):
    """Energy, charges and -dE/dx at fixed Q, T; first the derivatives with respect to H0, S, gamma, then those with respect to x: less memory."""
    with torch.enable_grad():
        x = x.detach().requires_grad_(True); b = D.Batch(sk, z, x); lv = [q.detach().requires_grad_(True) for q in (b.H0, b.S, b.gam)]; c = type('b', (), dict(H0=lv[0], S=lv[1], gam=lv[2], q0=b.q0, atoms=b.atoms)); E, dq = energy(c, rho(lv[1], Q, Tl, occ, how, K)); g = torch.autograd.grad(E.sum(), lv); F = -torch.autograd.grad(sum((q * p).sum() for q, p in zip(g, (b.H0, b.S, b.gam))), x)[0]
    return E.detach(), dq.detach(), F


# ---------------------------------------------------------------- tails
def eig4(b, st, kind):
    """Eigenvalues and vectors [B, N, 4], [B, N, 4, 4] of the pair h_bb, s_bb of every atom."""
    B, N = b.B, b.N; blk = lambda M: torch.diagonal(M.reshape(B, N, 4, N, 4), dim1=1, dim2=3).permute(0, 3, 1, 2)
    dot = lambda P, Q: torch.einsum('bnim,bnjm->bnij', P.reshape(B, N, 4, -1), Q.reshape(B, N, 4, -1)); h, s = blk(st['H']), blk(b.S)
    if kind in ('shift', 'shell', 'om'): SZ = st['SC'] @ st['Z']; h = h + ETA * dot(SZ, st['SC']) - dot(SZ @ st['A'], SZ)
    elif kind != 'raw': HZ, SZ = st['HC'] @ st['Z'], st['SC'] @ st['Z']; y = dot(HZ, st['SC']); h = h - y - y.mT + dot(SZ @ st['A'], SZ); s = s - dot(SZ, st['SC'])
    w, V = torch.linalg.eigh(0.5 * (s + s.mT)); assert float(w.min()) > 0, f'projected overlap of an atom is not positive: {float(w.min()):.2e}'
    W = V / w.sqrt()[..., None, :]; e, U = torch.linalg.eigh(W.mT @ (0.5 * (h + h.mT)) @ W); return e, W @ U


def solve4(b, st, gr, rhs, eg, floor=None):
    """T_b of all groups and atoms for the right side rhs (h T - s T O_gg^-1 A_gg = rhs). floor: smallest |denominator|, only for the preconditioner of relax(). Returns T, the denominators."""
    B, N, m = b.B, b.N, rhs.shape[2]; G = gr.shape[1]; pad = lambda M, d: torch.nn.functional.pad(M, (0, 1, 0, 1)); f = gr.flatten(1); sub = lambda M: torch.stack([M[i][gr[i][:, :, None], gr[i][:, None]] for i in range(B)]); no = (gr == m).to(f8)
    A, O = sub(pad(st['A'], 0)) - 10 * torch.diag_embed(no), sub(pad(st['O'], 0)) + torch.diag_embed(no); l = torch.linalg.cholesky(O); li = torch.linalg.inv(l); e, Y = torch.linalg.eigh(li @ (0.5 * (A + A.mT)) @ li.mT); V = li.mT @ Y; Vi = V.mT @ O                         # O^-1 A = V e V^-1
    lam, U = eg; R = torch.gather(torch.nn.functional.pad(rhs, (0, 1)), 2, f[:, None].expand(B, 4 * N, G * 4)).reshape(B, N, 4, G, 4); y = torch.einsum('bnia,bnigj,bgjk->bnagk', U, R, V); d = lam[:, :, :, None, None] - e[:, None, None]
    y = y / (d if floor is None else d.clamp(min=floor)); X_ = torch.einsum('bnia,bnagk,bgkj->bnigj', U, y, Vi).reshape(B, 4 * N, G * 4); o = torch.zeros(B, 4 * N, m + 1, dtype=f8, device=rhs.device); o.scatter_(2, f[:, None].expand(B, 4 * N, G * 4), X_); return o[..., :m], d


def coupled(b, st, gr, eg, reg, T0, it=60, tol=1e-4, om=False):
    """Second-order minimum of the energy over T in the region reg at fixed Q and H, occupied levels shifted to ETA: H' T Z - S T Z A Z = -r Z. om: second-order minimum of the functional of relax() instead: T also repairs the overlaps that the core cannot, and rotations among the occupied orbitals are free."""
    Z, SC, C, H = st['Z'], st['SC'], st['C'], st['H']; W = Z @ st['A'] @ Z; W = 0.5 * (W + W.mT); up = ETA * Z - W; op = lambda Y: reg * ((H @ Y + SC @ (up @ (SC.mT @ Y))) @ Z - b.S @ Y @ W); M_ = None
    if om:
        I2 = 2 * torch.diag_embed((C.abs().amax(1) > 0).to(f8)) - st['O']; h = st['HC'] - ETA * SC; a_ = st['A'] - ETA * st['O']
        def op(Y): SY = b.S @ Y; hY = H @ Y - ETA * SY; o = SC.mT @ Y; o = o + o.mT; a = h.mT @ Y; return reg * (hY @ I2 - h @ o - SY @ a_ - SC @ (a + a.mT))
    M = lambda Y: reg * solve4(b, st, gr, Y, eg, 0.5)[0]; dot = lambda a, c: (a * c).sum((1, 2), keepdim=True)
    Y = T0; r0 = -reg * (h @ I2 - SC @ a_ if om else st['Res'] @ Z); r = r0 - op(Y); n0 = dot(r0, r0); z = M(r); p = z; rz = dot(r, z)
    for k in range(it):
        q = op(p); pq = dot(p, q); a = rz / pq.clamp(min=1e-300); Y = Y + a * p; r = r - a * q
        if float((dot(r, r) / n0).max()) < tol**2: break
        z = M(r); rn = dot(r, z); p = z + rn / rz.clamp(min=1e-300) * p; rz = rn
    return Y, float((dot(r, r) / n0).max().sqrt()), k + 1


def shell_of(b, K, how, long):
    """Atoms next to the core [B, N, m]: H = reached by H, S (blocks not zero at this geometry); L = also in the long support; number = distance in Å."""
    N = b.N; k = at4(K); near = (b.S.reshape(b.B, N, 4, N, 4).abs().amax((2, 4)) > 0) | (b.H0.reshape(b.B, N, 4, N, 4).abs().amax((2, 4)) > 0) if how in 'HL' else b.r < float(how); near = near & b.real[:, None] & b.real[:, :, None]; s = ((near.to(k.dtype) @ k) > 0) & (k == 0); return s & (at4(long) > 0) if how == 'L' else s


def region_of(b, K, gr, how, long, occ):
    """AO mask of the tail: shell of the whole group (union over its orbitals), without the core of the orbital itself."""
    s = shell_of(b, K, how, long); u = torch.zeros(b.B, b.N, K.shape[2] + 1, dtype=torch.bool, device=K.device); i = gr.flatten(1)[:, None].expand(b.B, b.N, -1); q = torch.gather(torch.nn.functional.pad(s, (0, 1)), 2, i).reshape(b.B, b.N, -1, 4).any(-1, keepdim=True).expand(-1, -1, -1, 4).flatten(2); u.scatter_(2, i, q); return ao4(u[..., :-1], b, occ) * (1 - K) * (long if how == 'L' else 1)


def tail(b, st, gr, reg, kind, mod=None, K=None, occ=None, info=None):
    """Tail in the region reg [B, 4N, m] (0/1). kind with + : then one push, 1/2 Q (1 - O) with the overlap of Q + T to first order, on the shell only."""
    if kind[-1] == '+': t = tail(b, st, gr, reg, kind[:-1], mod, K, occ, info); o = st['SC'].mT @ t; return t + 0.5 * reg * (st['C'] @ (torch.diag_embed(occ) - st['O'] - o - o.mT))
    if kind == 'net':
        I = torch.diag_embed(occ); r = I - st['O']; Z = I + r; rA = r @ st['A']; b.owner = None; q = dict(SC=st['SC'], r=r, Z=Z, HC=st['HC'], A=st['A'], H=st['H'], dq=st['qin'], v=st['v'], e=torch.diagonal(st['A'], dim1=1, dim2=2), Res=st['HC'] @ Z - st['SC'] @ (st['A'] + rA + rA.mT)); t = reg * mod(b, st['C'], q, ((K + reg) > 0).to(f8)); b.owner = None; return t
    eg = eig4(b, st, kind); t, d = solve4(b, st, gr, -reg * st['Res'], eg); t = reg * t
    if info is not None: info['gap'] = float(d.abs().min() if kind == 'raw' else d.min()); info['neg'] = float((d < 0).to(f8).mean())
    if kind in ('shell', 'om'):
        t, res, n = coupled(b, st, gr, eg, reg, t, om=kind == 'om')
        if info is not None: info['cg'] = (res, n)
    return t


# ---------------------------------------------------------------- converged orbitals inside a support
ETA = float(os.environ.get('ETA', 5.0))                                   # eV, above all occupied levels: strength of the restoring force towards orthonormal orbitals


def relax(b, Q, K, occ, gr, slave=None, its=int(os.environ.get('ITS', 150)), tol=2e-5, depth=8, push=True, wall=None):
    """wall [B, 4N, m] in eV: penalty 2 sum wall C^2 added to the energy (soft confinement); only here, never in the errors.
    Converged orbitals inside K with their own charges. push=True: minimum of the energy with the first-order inverse overlap, tr[(2 - O)(A - ETA O)] (functional of Ordejon and Mauri): its minimum is near orthonormal and fits the first-order density of the engine. push=False: energy minimum with the exact inverse, orbitals overlap freely (floor of the core; useless with a first-order inverse).
    slave(b, st) -> T: the gradient is that of Q + T(Q), taken inside K, so T acts back on Q as a self-energy. Block solve as preconditioner, Anderson mixing per sample."""
    hC, hG = [], []; T_ = 0 * Q; q = None; I = torch.diag_embed(occ)
    for k in range(its):
        if slave: sq = state(b, Q, occ, dq=q); sq['qin'] = q if q is not None else sq['q']; T_ = slave(b, sq)
        C = Q + T_
        if push:
            SC = b.S @ C; O = C.mT @ SC; q = b.atoms(2 * ((C @ (2 * I - O)) * SC).sum(-1)) - b.q0; H, _ = b.hscc(q); HC = H @ C; A = C.mT @ HC; g = (HC - ETA * SC) @ (2 * I - O) - SC @ (A - ETA * O); g = g + wall * C if wall is not None else g; g = K * g; W = C.mT @ g; d = 4 * (ETA - torch.diagonal(A, dim1=1, dim2=2)).clamp(min=1.0); st = state(b, C, occ, H=H); R = g - SC @ W; Gp = -C @ (W * 2 / (d[:, None] + d[..., None]))
        else: st = state(b, C, occ); q = st['q']; g = st['Res'] @ st['Z']; R = st['Res']; Gp = 0.5 * Q * (occ - torch.diagonal(st['O'], dim1=1, dim2=2))[:, None]
        e = float((K * g).abs().max())
        if not np.isfinite(e): raise FloatingPointError(f'relax: not finite in iteration {k}')
        if os.environ.get('VERBOSE') and k % 10 == 0: print(f'      relax {k}: gradient {e:.1e}, overlap {float((st["O"] - I).abs().max()):.1e}')
        if e < tol: break
        # with push the preconditioner is symmetric and positive (projected on both sides), needed for stability. Factor 0.2: projected functions of neighbouring atoms overlap, the sum of the block solves overshoots (largest eigenvalue of M (H - e S) 4.6 for the peptide), and the charges respond
        ks = K if wall is None else K / (1 + wall / 15).sqrt(); Y = 0.2 * ks * solve4(b, st, gr, -ks * R, eig4(b, st, 'block'), 0.5)[0]; Y = Y - C @ (st['SC'].mT @ Y) if push else Y; G = K * (Y + Gp); hC.append(Q); hG.append(G); hC, hG = hC[-depth - 1:], hG[-depth - 1:]; Qn = Q + G
        if len(hG) > 1:
            dG = torch.stack([G - y for y in hG[:-1]], 1).flatten(2); M = dG @ dG.mT; tr = M.diagonal(dim1=1, dim2=2).sum(-1)[:, None, None]; c = torch.linalg.solve(M + (1e-9 * tr + 1e-26) * torch.eye(M.shape[-1], device=Q.device, dtype=f8), dG @ G.flatten(1)[..., None])[..., 0]
            for j in range(len(hG) - 1): Qn = Qn - c[:, j, None, None] * (Q - hC[j] + G - hG[j])
        Q = Qn
    return Q, T_, q, e, k + 1


def learned(b, Q, K, occ, mod, its=40):
    """Fixed point of the learned step of the engine inside K (first-order inverse, push, charges mixed), with the usual pull of 0.01 to the start."""
    I = torch.diag_embed(occ); q = state(b, Q, occ)['q']
    R0 = Q
    for k in range(its):
        C, SC, r, qo = learned_step(b, Q + TP.PULL * (R0 - Q), q, K, occ, I, mod); q = q + TP.CF * (qo - q); d = float((C - Q).abs().max()); Q = C
        if os.environ.get('VERBOSE'): print(f'      learned step {k}: change {d:.1e}, overlap {float(r.abs().max()):.1e}')
    return Q, q, d


def learned_step(b, C, n, mask, occ, I, net):
    """TP.step without history and pull."""
    H, v = b.hscc(n); HC, SC = H @ C, b.S @ C; r = I - C.mT @ SC; A = C.mT @ HC; rA = r @ A; Z = I + r; C = C + mask * (net(b, C, dict(SC=SC, r=r, Z=Z, HC=HC, A=A, H=H, dq=n, v=v, e=torch.diagonal(A, dim1=1, dim2=2), Res=HC @ Z - SC @ (A + rA + rA.mT)), mask) + 0.5 * C @ r)
    b.owner = None; SC = b.S @ C; r = I - C.mT @ SC; return C, SC, r, b.atoms(2 * ((C + C @ r) * SC).sum(-1)) - b.q0


# ---------------------------------------------------------------- systems
def system(name):
    """Molecule and geometry on the smooth path of bench_two.py (0.02 Å per geometry): <name>#<k>, without # the last of 48."""
    name, k = name.split('#') if '#' in name else (name, -1)
    if SIH: return {m['name']: m for m in np.load(f'{TS.OUT}/molecules.npz', allow_pickle=True)['data']}[name], int(k)
    import bench_two as B; return B.system(name), int(k)


def problem(name, sk):
    """One geometry with exact electrons: b, C0 (exact localized orbitals), occ, long support, function core(eps), reference E, dq, F, pi share."""
    if name[:3] == 'set':
        Ps = [P for P in torch.load(f'{D.ROOT}/multi_mio_test.pt', weights_only=False, mmap=True) if P['eps'] <= 2e-5 and P['good'].any()]; P = T.on_gpu(Ps[int(name[3:])]); k = len(P['X']) - 1; ok = P['good']; z, x, occ = P['z'][ok], P['X'][k][ok].double(), P['occ'][ok].double(); b = D.Batch(sk, z, x); C, E = b.exact(tol=1e-8, dq=P['ref'][k][1][ok].double()); m = occ.shape[1]; C = torch.nn.functional.pad(C, (0, m - C.shape[2]))
        Rot = L.local_rotation_fast(P['X'][0][ok].double(), x, z >= 0, P['r0'][ok].double()); C0 = L.localize(b, C, L.rotate(P['C0'][ok].double(), Rot), occ); w = T.Walk(P, {'mio': T.tables('mio', f4)}, {'mio': 0.0}); core = lambda e: X.core(P, w, e)[ok].double(); long = P['mask'][ok].double(); names = [n for n, o in zip(P['names'], ok.tolist()) if o]; kind = 'large' if P['rough'] else 'small'
    else:
        from step_size import path as walk; m, k = system(name); x = torch.tensor(walk(m['x'], 'smooth', .02, 48, 3)[k])[None].to(DEV); z = torch.tensor(m['z'])[None].to(DEV); b = D.Batch(sk, z, x); fn = f'{OUT}/exact_{"sih_" if SIH else ""}{name}.npz'; old = np.load(fn) if os.path.exists(fn) else None
        if old is not None and np.array_equal(old['x'], x.cpu().numpy()): C, E, b.dq, b.gap, b.scf_residual = (torch.tensor(old[k]).to(DEV) for k in ('C', 'E', 'dq', 'gap', 'res'))
        else: C, E = b.exact(tol=1e-8); np.savez(fn, x=x.cpu().numpy(), C=C.cpu().numpy(), E=E.cpu().numpy(), dq=b.dq.cpu().numpy(), gap=b.gap.cpu().numpy(), res=b.scf_residual)
        occ = torch.ones(1, C.shape[2], dtype=f8, device=DEV); C0 = L.localize(b, C, torch.tensor(m['lewis']).to(DEV)[None].double(), occ); H = b.hscc(b.dq)[0]; home = torch.tensor(m['home']).to(DEV)[None]; long = ao4(L.support(b, C0, H, 1e-5, home), b, occ); core = lambda e: ao4(L.support(b, C0, H, e, b.atoms(C0**2).topk(2, dim=1).indices.mT), b, occ) * long; names, kind = [name], 'single'
    print(f'{name}: {names}, {b.N} atoms, gap {[round(float(g), 2) for g in b.gap]} eV, SCF residual {float(b.scf_residual):.0e}', flush=True); return dict(b=b, z=z, x=x, C0=C0, occ=occ, long=long, core=core, names=names, kind=kind, C=C, nat=b.real.sum(1), dq=b.dq)


lab_ = lambda e: e if isinstance(e, str) else f'{e:.0e}'                # name of a core
def centres(p):
    """Weight centroids of the exact localized orbitals [B, m, 3], and weights on atoms."""
    w = (p['C0']**2).reshape(p['b'].B, p['b'].N, 4, -1).sum(2); w = w / w.sum(1, keepdim=True).clamp(min=1e-12); return torch.einsum('bnm,bnk->bmk', w, p['x']), w


def near_groups(c, occ, size=4):
    """Groups of orbitals with near centres c, the outermost orbitals first, each with its nearest free ones: no scattered leftovers, unlike group() of sparse_step.py (ribbon6x24: largest distance to the centre of the group 1.7 Å against 45)."""
    B, m = c.shape[:2]; out = torch.full((B, m, size), m, device=c.device)
    for i in range(B):
        on = torch.nonzero(occ[i])[:, 0]; x = c[i, on].cpu().numpy(); free = np.ones(len(x), bool); n = 0
        for k in np.argsort(-np.linalg.norm(x - x.mean(0), axis=1)):
            if not free[k]: continue
            q = np.where(free, np.linalg.norm(x - x[k], axis=1), np.inf); j = np.argsort(q)[:size]; j = j[np.isfinite(q[j])]; free[j] = False; out[i, n, :len(j)] = on[torch.tensor(j, device=c.device)]; n += 1
    return out


def edge_groups(c, occ, K, size=4):
    """As group() of sparse_step.py (most similar supports), but starting with the outermost orbitals instead of the largest supports: the leftovers are then near each other."""
    B, m = c.shape[:2]; out = torch.full((B, m, size), m, device=c.device); a = at4(K).cpu().numpy() > 0
    for i in range(B):
        on = np.nonzero(occ[i].cpu().numpy())[0]; x = c[i].cpu().numpy()[on]; k = a[i][:, on].T.astype(np.float32); sz = k.sum(1); free = np.ones(len(on), bool); n = 0
        for j in np.argsort(-np.linalg.norm(x - x.mean(0), axis=1)):
            if not free[j]: continue
            g = [j]; free[j] = False; u = k[j].copy()
            while len(g) < size and free.any(): d = np.where(free, u.sum() + sz - 2 * (k @ u), 1e9); q = d.argmin(); g.append(q); free[q] = False; u = np.maximum(u, k[q])
            out[i, n, :len(g)] = torch.tensor(on[g], device=c.device); n += 1
    return out


def criterion(p):
    """Weight of every atom in every orbital that decides today's supports, 2 C^2 max(H_aa - e, 2 eV) summed over the atom [B, N, m] (support() in lo_torch.py), and the orbital energies e."""
    if 'crit' not in p: b, C = p['b'], p['C0']; H = b.hscc(p['dq'])[0]; e = (C * (H @ C)).sum(1); p['crit'] = b.atoms(2 * C**2 * (torch.diagonal(H, dim1=1, dim2=2)[..., None] - e[:, None]).clamp(min=2.0)), e
    return p['crit']


def radii(p, spec):
    """One radius per orbital around its own weight centroid [B, m]. a<eps>: the farthest atom that the criterion keeps; q<f>: smallest radius that holds the part f of the summed criterion; c<Rw>@<Rs>@<e0>: Rw for orbitals with e > e0, Rs for the others; k<x>: x times the root mean square distance of its weight."""
    w, e = criterion(p); d = torch.cdist(p['x'], centres(p)[0]); d = torch.where(p['b'].real[..., None], d, 0.0)
    if spec[0] == 'a': return torch.where(w > float(spec[1:]), d, 0.0).amax(1)
    if spec[0] == 'c': Rw, Rs, e0 = map(float, spec[1:].split('@')); return torch.where(e > e0, Rw, Rs)
    if spec[0] == 'k': return float(spec[1:]) * (centres(p)[1] * d**2).sum(1).sqrt()
    o = d.argsort(1); c = torch.gather(w, 1, o).cumsum(1); k = (c < float(spec[1:]) * c[:, -1:]).sum(1, keepdim=True).clamp(max=d.shape[1] - 1); return torch.gather(torch.gather(d, 1, o), 1, k)[:, 0]


def bonded(p, main, n):
    """Atoms at most n bonds away from the main atoms [B, 2, m] of every orbital [B, N, m]; n >= 99: same molecule. Bond: r < 1.3 (sum of covalent radii)."""
    rc = torch.tensor([dict(H=.31, C=.76, N=.71, O=.66, Si=1.11)[e] for e in D.ELEMS], dtype=f8, device=p['x'].device)[p['z'].clamp(min=0)]; b = p['b']; A = ((b.r < 1.3 * (rc[:, None] + rc[..., None])) & b.real[:, None] & b.real[..., None]).to(f4); k = torch.zeros(*b.real.shape, main.shape[2], dtype=f4, device=main.device).scatter_(1, main, 1.0)
    for _ in range(n if n < 99 else b.N):
        q = ((A @ k + k) > 0).to(f4)
        if bool((q == k).all()): break
        k = q
    return k.bool()


def spheres(x, s):
    """Supports of the groups [B, N, m] at positions x: every orbital a sphere of its fixed radius around the centre of its start weights, united over fixed groups. s: r, w, g, main, ok from core_of()."""
    w, g, m = s['w'], s['g'], s['r'].shape[1]; k = ((torch.cdist(x, torch.einsum('bnm,bnk->bmk', w, x)) <= s['r'][:, None] + 1e-6) & s['ok']).scatter(1, s['main'], True); i = g.flatten(1)[:, None].expand(-1, k.shape[1], -1); q = torch.gather(torch.nn.functional.pad(k, (0, 1)), 2, i).reshape(*k.shape[:2], -1, 4).any(-1, keepdim=True).expand(-1, -1, -1, 4).flatten(2); return torch.zeros(*k.shape[:2], m + 1, dtype=torch.bool, device=k.device).scatter_(2, i, q)[..., :-1]


def core_of(p, spec):
    """Core mask of a number (eps of core(), per orbital) or of a name: u<eps> = the same, united over the groups of 4, as the engine stores it; s<R> = sphere: all atoms within R Å of the weight centroid of the group, the same support for its 4 orbitals; h<R> = sphere around the atom nearest to that centroid; o<R> = every orbital its own sphere around its own centroid; n<eps>, m<eps> = as u<eps>, but united over near_groups() or edge_groups(); w<Rc>@<R0>@<h> = sphere Rc with a soft wall for row b: penalty rising smoothly from 0 at R0 to h eV at Rc; a<eps>, q<f>, k<x>, c<Rw>@<Rs>@<e0> = own sphere of every orbital, see radii(), united over groups of 4 similar spheres; with +m<d> the radius grows by d Å (a<eps>, q<f> put it exactly at an atom, which then enters and leaves all the time when the atoms move); with +b<n> behind it only atoms within n bonds of the two main atoms (99: same molecule); e<k> = ellipsoid of k standard deviations of the orbital weights of the group (covariance + (0.5 Å)^2), groups edge_groups(); d<k> = the same with near_groups(); y<R>@<eps> = hybrid: orbitals that belong to a long group today (long_groups()) as u<eps>, all others spheres s<R>. The two main atoms of every orbital always belong to the support (reported if outside)."""
    if not isinstance(spec, str): return p['core'](spec)
    b, occ = p['b'], p['occ']
    if spec[0] == 'y':                                                   # each kind is grouped among its own
        R, e = spec[1:].split('@'); far = long_groups(p)[:, None].to(f8); out = 0
        for q, sel in (('u' + e, far), ('s' + R, 1 - far)): o_ = occ * sel[:, 0]; out = out + (core_of(dict(p, occ=o_, sub=1), q) if o_.sum() else 0)
        return out
    if spec[0] in 'aqck':                                                # own sphere of every orbital, united over groups of similar spheres
        sp, _, nb = spec.partition('+b'); sp, _, mg = sp.partition('+m'); r = radii(p, sp) + float(mg or 0); c, w = centres(p); main = w.topk(2, dim=1).indices; ok = b.real[..., None] & (bonded(p, main, int(nb)) if nb else True); k = (torch.cdist(p['x'], c) <= r[:, None] + 1e-9) & ok; k.scatter_(1, w.topk(2, dim=1).indices, True); K = ao4(k, b, occ); cl = r == r.amax(1, keepdim=True); g = edge_groups(c, occ, K) if spec[0] != 'c' else torch.cat([edge_groups(c, occ * q, K) for q in (cl, ~cl)], 1); u = torch.zeros(b.B, b.N, occ.shape[1] + 1, dtype=torch.bool, device=occ.device); n1 = float(at4(K).sum() / occ.sum())
        for i in range(b.B):
            for q in g[i]:
                q = q[q < occ.shape[1]]
                if len(q): u[i][:, q] = k[i][:, q].any(1, keepdim=True)
        K = ao4(u[..., :-1], b, occ); p['sph'] = dict(r=r, w=w, g=g, main=main, ok=ok)
        if spec[0] == 'c': n = at4(K); n0 = k.to(f8).sum(1); print('  classes, never mixed in a group: ' + '; '.join(f'{nm} {int((q & (occ > 0)).sum())} orbitals, own sphere {float((n0 * q * occ).sum() / (q * occ).sum()):.1f} atoms, in groups {float((n.sum(1) * q * occ).sum() / (q * occ).sum()):.1f}' for nm, q in (('frontier', cl), ('deep', ~cl))))
        print(f'  core {spec}: own spheres {n1:.1f} atoms per orbital, radii 10 / 50 / 90 % {[round(float(r[occ > 0].quantile(v)), 1) for v in (.1, .5, .9)]} Å; united over the groups {float(at4(K).sum() / occ.sum()):.1f}'); return K
    if spec[0] == 'w':                                                   # soft wall: list = sphere Rc, penalty h * smoothstep from R0 to Rc
        Rc, R0, h = map(float, spec[1:].split('@')); K = core_of(p, f's{Rc:g}'); d = torch.cdist(p['x'], p['centre'][:, :-1]); q = ((d - R0) / (Rc - R0)).clamp(0, 1); p['wall'] = h * (q * q * (3 - 2 * q)).repeat_interleave(4, 1); return K
    if spec[0] in 'ed': c, w = centres(p); g = near_groups(c, occ) if spec[0] == 'd' else edge_groups(c, occ, p['core'](1e-3))
    elif spec[0] in 'unm': K = p['core'](float(spec[1:])) * occ[:, None]; g = near_groups(centres(p)[0], occ) if spec[0] == 'n' else edge_groups(centres(p)[0], occ, K) if spec[0] == 'm' else groups(K, occ)
    elif spec[0] in 'sho':
        c, w = centres(p); g = p['fixed'] if 'fixed' in p else near_groups(c, occ, 1 if spec[0] == 'o' else 4)
    else: raise ValueError(f'unknown core {spec}')
    m = occ.shape[1]; pad = torch.nn.functional.pad; k = torch.zeros(b.B, b.N, m + 1, dtype=torch.bool, device=occ.device); p['centre'] = torch.zeros(b.B, m + 1, 3, dtype=f8, device=occ.device); lost = 0
    for i in range(b.B):
        for q in g[i]:
            q = q[q < m]
            if not len(q): continue
            if spec[0] in 'unm': k[i][:, q] = at4(K)[i][:, q].bool().any(1, keepdim=True); continue
            if spec[0] in 'ed': v = w[i][:, q].mean(1); o = v @ p['x'][i]; y = p['x'][i] - o; Q = (y * v[:, None]).T @ y + 0.25 * torch.eye(3, dtype=f8, device=v.device); s = ((y @ torch.linalg.inv(Q)) * y).sum(1) < float(spec[1:])**2; s = s & b.real[i]; hm = w[i][:, q].topk(2, dim=0).indices.flatten(); lost += int((~s[hm]).sum()); s[hm] = True; k[i][:, q] = s[:, None]; p['centre'][i, q] = o; continue
            o = c[i, q].mean(0); o = p['x'][i, ((p['x'][i] - o).norm(dim=1) + 99 * ~b.real[i]).argmin()] if spec[0] == 'h' else o; s = ((p['x'][i] - o).norm(dim=1) < float(spec[1:])) & b.real[i]; hm = w[i][:, q].topk(2, dim=0).indices.flatten(); lost += int((~s[hm]).sum()); s[hm] = True; k[i][:, q] = s[:, None]; p['centre'][i, q] = o
    if lost: print(f'  core {spec}: {lost} main atoms of orbitals lay outside their sphere and were added')
    return ao4(k[..., :m], b, occ)


def shape(y):
    """Aspect ratio (roots of the two largest eigenvalues of the scatter of the atoms y) and reach from their centre."""
    y = y - y.mean(0); e = torch.linalg.eigvalsh(y.T @ y); return float((e[2] / e[1].clamp(min=1e-9)).sqrt()), float(y.norm(dim=1).max())


def long_groups(p):
    """True for orbitals whose group of today (supports of eps 1e-5, united) is long: aspect ratio > 3 (roots of the two largest eigenvalues of the scatter of its atoms), or reach from the centre > 15 Å."""
    b, occ = p['b'], p['occ']; g = groups(p['long'], occ); k = at4(p['long']).bool(); m = occ.shape[1]; out = torch.zeros(b.B, m, dtype=torch.bool, device=occ.device)
    for i in range(b.B):
        for q in g[i]:
            q = q[q < m]
            if not len(q): continue
            a, r = shape(p['x'][i][k[i][:, q].any(1)]); out[i, q] = a > 3 or r > 15
    return out


def wide(p, eps=1e-3):
    """Orbitals above the largest gap of the orbital energies e = c'Hc between 10 and 90 % of the orbitals [B, m]; gap edges of the first sample."""
    e = criterion(p)[1]; out = torch.zeros_like(e, dtype=torch.bool); ed = []
    for i in range(len(e)): on = p['occ'][i] > 0; v = e[i][on].sort().values; n = len(v); a, z = int(.1 * n), max(int(.9 * n), int(.1 * n) + 1); j = a + int((v[a + 1:z + 1] - v[a:z]).argmax()); ed.append((float(v[j]), float(v[j + 1]))); out[i] = on & (e[i] > 0.5 * (v[j] + v[j + 1]))
    return out, ed[0]


def widths(systems, cores):
    """Are orbitals of higher energy wider? Radii of today's supports against e, and what the groups of 4 mix."""
    sk = T.tables('mio', f8); rk = lambda v: v.argsort().argsort().double(); cor = lambda a, c: float(np.corrcoef(a.cpu(), c.cpu())[0, 1])
    for name in systems:
        p = problem(name, sk); occ = p['occ']; m = occ.shape[1]; e = criterion(p)[1][0]; w, ed = wide(p); w = w[0]; pi = pi_share(p['b'], p['C0'])[0]
        print(f'  {name}: e percentiles 0 / 10 / 25 / 50 / 75 / 90 / 100 % {[round(float(e.quantile(v)), 1) for v in (0, .1, .25, .5, .75, .9, 1)]} eV; largest gap {ed[0]:.2f} to {ed[1]:.2f} eV, {int(w.sum())} orbitals above, {int((~w).sum())} below; pi-like (share > 0.7) above {int((w & (pi > .7)).sum())}, below {int((~w & (pi > .7)).sum())}')
        for ec in cores:
            r = radii(p, f'a{ec}')[0]; K = p['core'](ec); n = at4(K)[0].sum(0); q = lambda v: '/'.join(f'{float(v.quantile(x)):.1f}' for x in (.1, .5, .9)); g = [o[o < m] for o in groups(K, occ)[0]]; g = [o for o in g if len(o)]; k = at4(K)[0].bool(); bl = sum(float(k[:, o].any(1).sum()) for o in g); mix = [o for o in g if 0 < int(w[o].sum()) < len(o)]; rat = torch.stack([r[o].max() / r[o].min().clamp(min=0.5) for o in g]); f = torch.stack([k[:, o].any(1).sum() * len(o) / k[:, o].sum() for o in g]); bm = sum(float(k[:, o].any(1).sum()) for o in mix)
            print(f'    eps {ec:.0e}: radius 10/50/90 % wide {q(r[w])}, short {q(r[~w])} Å; atoms wide {q(n[w].double())}, short {q(n[~w].double())}; correlation of e with radius {cor(e, r):.2f} (ranks {cor(rk(e), rk(r)):.2f}), with atoms {cor(e, n.double()):.2f} (ranks {cor(rk(e), rk(n.double())):.2f}) | blocks of groups {bl:.0f}, of single orbitals / 4 {float(n.sum()) / 4:.0f}: padding {bl / float(n.sum()) * 4:.2f}; groups that mix wide and short {len(mix)} of {len(g)} ({bm / bl * 100:.0f} % of the blocks), largest / smallest radius in a group median {float(rat.median()):.2f}, 90 % {float(rat.quantile(.9)):.2f}; padding of mixed groups {np.mean([float(k[:, o].any(1).sum() * len(o) / k[:, o].sum()) for o in mix]) if mix else 0:.2f}, of the others {np.mean([float(k[:, o].any(1).sum() * len(o) / k[:, o].sum()) for o in g if not any(o is z for z in mix)]):.2f}', flush=True)


def orbital_errors(p, X_):
    """Energy error of every orbital [meV], second order at the converged H: 2 [W'HW - W'SW A]_ii with W = part of X outside the exact occupied space. The sum is the energy error at fixed H."""
    b, Cx = p['b'], p['C']; st = state(b, X_, p['occ'], dq=p['dq']); W = X_ - Cx @ (Cx.mT @ st['SC']); D1 = (W @ st['Z'] * (st['H'] @ W)).sum(1) - ((b.S @ W) * (W @ st['Z'] @ st['A'] @ st['Z'])).sum(1); return 2e3 * D1


def pi_share(b, C):
    """Part of every orbital that is antisymmetric to the local plane: p along the normal of the bonded neighbours. Only for flat molecules."""
    B, N, m = b.B, b.N, C.shape[2]; f = (b.r < 1.9).to(f8); Tn = torch.einsum('bij,bijk,bijl->bikl', f, b.u, b.u); n = torch.linalg.eigh(Tn)[1][..., 0]; p = torch.einsum('bnk,bnkm->bnm', n, C.reshape(B, N, 4, m)[:, :, 1:]); return (p**2).sum(1) / (C**2).sum(1).clamp(min=1e-12)


ROWS = 'long_cut,long_var,long_net,a,b,bn,c_H,c_L,c_3,cr_H,cs_H,cs_L,d_H,d_L,e_3,f_L,f_H,fs_L,big_H'
def static(systems, cores, rows):
    sk = T.tables('mio', f8); mod, sh = network(); assert sh == 0, f'network with a shift of the energy zero ({sh}) is not supported here'
    for name in systems:
        t0 = time.time(); p = problem(name, sk); b, occ, C0, long, nat = (p[k] for k in ('b', 'occ', 'C0', 'long', 'nat')); Ex, qx, Fx = force(sk, p['z'], p['x'], p['C'], 0 * p['C'], occ, 'ex', None); eF = lambda F: ((F - Fx).pow(2).sum((1, 2)) / nat).sqrt(); pi = pi_share(b, C0); lab = np.array(p['names']); out = []; no = occ.sum()
        print(f'  exact: energy difference to SCF {float((Ex - (2 * (p["C"] * (b.H0 @ p["C"])).sum((1, 2)) + 0.5 * (p["dq"] * (b.gam @ p["dq"][..., None])[..., 0]).sum(1))).abs().max()):.1e} eV, long support {float(at4(long).sum() / no):.1f} atoms, {time.time() - t0:.0f} s')
        def show(row, eps, Q, Tl, K, reg=None, note=''):
            t1 = time.time(); r = {}
            for how in ('ex', 'eng', 'lin'): E, dq, F = force(sk, p['z'], p['x'], Q, Tl, occ, how, K); r[how] = torch.stack([(E - Ex) / nat * 1e3, ((dq - qx).pow(2).sum(1) / nat).sqrt(), eF(F), (F - Fx).norm(dim=-1).amax(1)], -1)
            w = (Tl**2).sum(1) / (Q**2).sum(1).clamp(min=1e-12); wm, ws = w.sum() / no, w.amax(); hi, lo = ((w * g * occ).sum() / (g * occ).sum().clamp(min=1) for g in ((pi > 0.7).to(f8), (pi <= 0.7).to(f8))); na = lambda M: float(at4(M).sum() / no); sz = (na(K), na(reg) if reg is not None else 0.0); g = lambda how, j: float(r[how][:, j].abs().clamp(min=1e-9).log().mean().exp())
            if p['kind'] == 'single' and np.isfinite(g('ex', 0)):          # which orbitals carry the energy error; do orbitals in spheres stay centred
                oe = orbital_errors(p, Q + Tl); lgr = p.setdefault('longgr', long_groups(p)); wd = p.setdefault('wide', wide(p)[0]); note += f' | wide orbitals ({int(wd.sum())}) {float(oe[wd].mean()):.3f} meV, short ({int((~wd).sum())}) {float(oe[~wd].mean()):.3f}'; note += f' | error per orbital, long today ({int(lgr.sum())}) {float(oe[lgr].mean()) if lgr.any() else 0:.3f} meV, compact ({int((~lgr).sum())}) {float(oe[~lgr].mean()):.3f}'
                if isinstance(eps, str) and eps[0] in 'show':
                    Rc = float(eps[1:].split('@')[0])
                    def where(Y): u = (Y**2).reshape(1, b.N, 4, -1).sum(2)[0]; u = u / u.sum(0); d = torch.cdist(p['x'][0], p['centre'][0, :-1]); return (torch.einsum('nm,nk->mk', u, p['x'][0]) - p['centre'][0, :-1]).norm(dim=1), (u * ((d > Rc - 1) & (d <= Rc))).sum(0), (u * (d > Rc - 1)).sum(0), (u * (d > Rc)).sum(0)
                    (s0, bq, _, _), (s1, bx, _, ox) = where(Q), where(p['C']  * 0 + C0); note += f' | centroid to centre {float(s0.mean()):.2f} Å (max {float(s0.max()):.2f}; exact {float(s1.mean()):.2f}), weight in the outer 1 Å {float(bq.mean()):.1e} (max {float(bq.max()):.1e}; exact orbital there {float(bx.mean()):.1e}, outside {float(ox.mean()):.1e}, max {float(ox.max()):.1e})'
            print(f'  {lab_(eps):>7s} {row:8s} atoms {sz[0]:5.1f} + {sz[1]:5.1f} | energy {g("ex", 0):8.4f} meV/atom, charge {g("ex", 1):.5f} e, force {g("ex", 2):.5f} (max {float(r["ex"][:, 3].max()):.4f}) | eng {g("eng", 0):8.4f} {g("eng", 1):.5f} {g("eng", 2):.5f} | lin {g("lin", 0):8.4f} {g("lin", 1):.5f} {g("lin", 2):.5f} | |T|²/|Q|² {float(wm):.1e} (max {float(ws):.1e}, pi {float(hi):.1e}, sigma {float(lo):.1e}) {note} {time.time() - t1:.0f} s', flush=True)
            for i in range(b.B): out.append((lab[i], p['kind'], row, eps, *sz, float(wm), *[float(v) for how in ('ex', 'eng', 'lin') for v in r[how][i]]))
        push = lambda C, M: L_push(b, C, M, occ)
        gl = groups(long, occ); Z0 = 0 * C0
        if 'long_cut' in rows: show('long_cut', 1e-5, push(C0, long), Z0, long)
        if 'long_var' in rows: Q, _, _, e, n = relax(b, C0 * long, long, occ, gl); show('long_var', 1e-5, Q, Z0, long, note=f'gradient {e:.0e} after {n}')
        if 'long_net' in rows: Q, _, d = learned(b, push(C0, long), long, occ, mod); show('long_net', 1e-5, Q, Z0, long, note=f'last change {d:.0e}')
        for ec in cores:
            K = core_of(p, ec); gr = groups(K, occ); Q0 = push(C0, K)
            def region(how):
                return region_of(b, K, gr, how, long, occ)
            if 'a' in rows: show('a', ec, Q0, Z0, K)
            wall = p.pop('wall', None); Q1, _, q1, e, n = relax(b, Q0, K, occ, gr, wall=wall); s1 = state(b, Q1, occ); s1['qin'] = s1['q']
            if 'b' in rows: show('b', ec, Q1, Z0, K, note=f'last change {e:.0e} after {n}, overlap {float((s1["O"] - torch.diag_embed(occ)).abs().max()):.3f}')
            if 'bv' in rows: Qv, _, _, e, n = relax(b, Q0, K, occ, gr, push=False); show('bv', ec, Qv, Z0, K, note=f'gradient {e:.0e} after {n}')
            if 'bn' in rows or any(r[:2] == 'n_' for r in rows): Qn, qn, d = learned(b, Q0, K, occ, mod); sn = state(b, Qn, occ, dq=qn); sn['qin'] = qn
            if 'bn' in rows: show('bn', ec, Qn, Z0, K, note=f'last change {d:.0e}')
            for row in rows:
                if '_' not in row or row[:4] == 'long': continue
                a, how = row.split('_'); reg = region(how); info = {}; kind = dict(c='shift', cp='block', cr='raw', cs='shell', co='om', d='net', **{'c+': 'shift+', 'cs+': 'shell+', 'd+': 'net+'}).get(a)
                if a == 'n': show(row, ec, Qn, tail(b, sn, gr, reg, 'shift', info=info), K, reg, f'smallest denominator {info["gap"]:.2f} eV')
                elif kind: Tl = tail(b, s1, gr, reg, kind, mod, K, occ, info); show(row, ec, Q1, Tl, K, reg, ' '.join(f'{k} {v:.2g}' if not isinstance(v, tuple) else f'{k} {v[0]:.0e} after {v[1]}' for k, v in info.items()))
                elif a == 'e':                                             # second shell from the residual of Q + T on the next atoms
                    T1 = tail(b, s1, gr, reg, 'shift'); K2 = ((K + reg) > 0).to(f8); K0 = K; s = shell_of(b, K2, how, long); r2 = ao4(s, b, occ) * (1 - K2); s2 = state(b, Q1 + T1, occ); T2 = tail(b, s2, gr, r2, 'shift'); show(row, ec, Q1, T1 + T2, K, reg + r2)
                elif a[0] == 'f':
                    kd = dict(f='shift', fs='shell', fo='om', fn='net', **{'f+': 'shift+', 'fs+': 'shell+', 'fn+': 'net+'})[a]
                    try: Q2, T2, _, e, n = relax(b, Q1, K, occ, gr, lambda b, s: tail(b, s, gr, reg, kd, mod, K, occ)); show(row, ec, Q2, T2, K, reg, f'gradient {e:.0e} after {n}')
                    except (FloatingPointError, AssertionError, torch.linalg.LinAlgError) as x_: print(f'  {lab_(ec):>7s} {row:8s} FAILED: {x_}', flush=True)
                elif a == 'big': M = ((K + reg) > 0).to(f8); Q2, _, _, e, n = relax(b, Q1, M, occ, groups(M, occ)); show(row, ec, Q2, Z0, M, note=f'gradient {e:.0e} after {n}')
                else: raise ValueError(f'unknown row {row}')
        np.savez(f'{OUT}/static_{name}_{"_".join(map(lab_, cores))}_{int(time.time())}.npz', rows=np.array(out, dtype=object)); print(f'  {name}: {time.time() - t0:.0f} s, main memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GB', flush=True)


def L_push(b, C, M, occ, n=30):
    """Cut to M and made orthonormal inside M as far as possible."""
    C = C * M; I = torch.diag_embed(occ)
    for _ in range(n): C = C + 0.5 * M * (C @ (I - C.mT @ (b.S @ C)))
    return C


# ---------------------------------------------------------------- dynamics
VARIANTS = dict(full=dict(long=1), full2=dict(long=1, n=2), short=dict(), short2=dict(n=2),                                                      # references of E59, E60 (short = Q alone)
                **{f'{a}_{h}': dict(kind=k, shell=h, **o) for h in ('L', 'H', '3') for c, k in (('c', 'shift'), ('c+', 'shift+'), ('cs+', 'shell+'), ('d', 'net'), ('d+', 'net+')) for a, o in ((c, {}), (c + 'q', dict(q=1)), (c + 'f', dict(q=1, fb=1)), (c + 'f2', dict(q=1, fb=1, n=2)))})
#               c exact local solve, cs coupled over the shell, d trained network, + with the push on the shell | nothing: tail only for the force; q: also for the charges that are carried on; f: also back into the core residual; f2: two steps | _L, _H, _3 the shell


def geometry(s, b, r0, K, occ, net, five, v, mk):
    """TP.step in f64 (one geometry, v.n electronic steps); with feedback the residual, overlap and projection are those of Q + T to first order in T, taken inside the core."""
    I = torch.diag_embed(occ); Rot = L.local_rotation_fast(s.x, b.x, b.real, r0); s.C = [L.rotate(c, Rot) for c in s.C]; s.x = b.x
    C, n = (sum(w * c for w, c in zip(TP.FIVE, s.C)), sum(w * q for w, q in zip(TP.FIVE, s.q))) if five and len(s.C) == 5 else (s.C[0], s.q[0]); s.ref = L.rotate(s.ref, Rot); C = C + TP.PULL * (s.ref - C); C = C + 0.5 * K * (C @ (I - C.mT @ b.S @ C - getattr(s, 'dO', 0))); T_ = 0 * C; own = lambda P, Q: torch.diag_embed((P * Q).sum(1))           # dO: overlap brought by the tails at the last geometry
    for _ in range(v.get('n', 1)):
        H, w = b.hscc(n); HC, SC = H @ C, b.S @ C; r = I - C.mT @ SC; A = C.mT @ HC
        if v.get('fb'): T_ = mk(b, C, n, H, w); HT, ST = H @ T_, b.S @ T_; o = SC.mT @ T_; a = HC.mT @ T_; r = r - o - o.mT - own(T_, ST); A = A + a + a.mT + own(T_, HT); HC, SC = HC + HT, SC + ST
        rA = r @ A; Z = I + r; st = dict(SC=SC, r=r, Z=Z, HC=HC, A=A, H=H, dq=n, v=w, e=torch.diagonal(A, dim1=1, dim2=2), Res=HC @ Z - SC @ (A + rA + rA.mT)); b.owner = None; C = C + K * (net(b, C, st, K) + 0.5 * C @ r); b.owner = None
        SC = b.S @ C; r = I - C.mT @ SC; T_ = mk(b, C, n, H, w) if v.get('q') else T_
        if v.get('q'): ST = b.S @ T_; o = SC.mT @ T_; dO = o + o.mT + own(T_, ST); q = b.atoms(2 * (((C + T_) @ (I + r - dO)) * (SC + ST)).sum(-1)) - b.q0; s.dO = dO if v.get('fb') else 0           # charges of the density `eng`
        else: q = b.atoms(2 * ((C + C @ r) * SC).sum(-1)) - b.q0
        n = n + TP.CF * (q - n)
    s.C = [C] + s.C[:4]; s.q = [n] + s.q[:4]; return C, r, H, w, n


START = time.time()
def path(cores, variants, long, batches, budget=0):
    """budget [s]: skip what is stored already and stop (exit code 4) when the time is used up."""
    sk = T.tables('mio', f8); s4 = {'mio': T.tables('mio', f4)}; mod, sh = network(); assert sh == 0; Ps = [P for P in torch.load(f'{D.ROOT}/multi_mio_test.pt', weights_only=False, mmap=True) if P['eps'] <= 2e-5 and P['good'].any()]
    for j in batches:
        P = T.on_gpu(Ps[j]); G = len(P['X']); ix = [abs((k + G - 1) % (2 * G - 2) - (G - 1)) for k in range(long)]; w4 = T.Walk(P, s4, {'mio': 0.0}); occ = P['occ'].double(); full = P['mask'].double(); C0 = P['C0'].double(); X_ = P['X'].double(); r0 = P['r0'].double(); z = P['z']; at = [long // 2, 3 * long // 4, long - 1]; kind = 'large' if P['rough'] else 'small'; rib = ['ribbon' in n for n in P['names']]
        for ec in cores:
            K_ = X.core(P, w4, ec).double(); gr_ = groups(K_, occ)
            for name in variants:
                v = VARIANTS[name]; lg = v.get('long', 0)
                if lg and ec != cores[0]: continue
                if budget and os.path.exists(f'{OUT}/path_{name}_{0 if lg else ec:.0e}_{j}_{long}.npz'): continue
                if budget and time.time() - START > budget: print('  time is up, repeat the command for the rest'); sys.exit(4)
                t0 = time.time(); K = full if lg else K_; s = TP.State(X_[0], C0 * K, P['ref'][0][1].double(), C0 * K); dead = ~P['good']; rec = []; regs = {}
                def mk(b, C, n, H, w):
                    st = state(b, C, occ, H=H); st.update(qin=n, v=w); return tail(b, st, gr_, region_of(b, K, gr_, v['shell'], full, occ), v['kind'], mod, K, occ)
                with torch.no_grad():
                    for k in range(1, long):
                        b = D.Batch(sk, z, X_[ix[k]]); C, r, H, w, n = geometry(s, b, r0, K, occ, mod, not P['rough'], v, mk); R = r.abs().amax((1, 2)); bad = ~torch.isfinite(R) | ~torch.isfinite(n).all(1) | (R > 0.3); dead = dead | bad
                        if bool(bad.any()): Cs = L.rotate(C0 * K, L.local_rotation_fast(X_[0], s.x, z >= 0, r0)); s.C = [torch.where(bad[:, None, None], Cs, c) for c in s.C]; s.q = [torch.where(bad[:, None], P['ref'][ix[k]][1].double(), q) for q in s.q]; C = s.C[0]; n = s.q[0]
                        if DEV == 'cuda': pace.tick()
                        if k in at:
                            H, w = b.hscc(n) if bool(bad.any()) else (H, w); Tl = mk(b, C, n, H, w) if 'kind' in v else 0 * C; Fx = P['F'][ix[k]].double(); e_ = [((force(sk, z, X_[ix[k]], C, Tl, occ, how, K)[2] - Fx).pow(2).sum((1, 2)) / P['nat']).sqrt() for how in ('ex', 'eng', 'lin')]; rec.append(torch.stack(e_ + [(Tl**2).sum((1, 2)) / occ.sum(1)]))
                rec = torch.stack(rec).cpu().numpy(); ok = (P['good'] & ~dead).cpu().numpy(); good = P['good'].cpu().numpy(); g = lambda i: np.exp(np.log(rec[:, i][:, ok]).mean()) if ok.any() else np.nan; np.savez(f'{OUT}/path_{name}_{0 if lg else ec:.0e}_{j}_{long}.npz', rec=rec, ok=ok, good=good, kind=kind, rib=rib, name=name, eps=0 if lg else ec, atoms=float(at4(K).sum() / occ.sum()), long=long)
                print(f'  batch {j} {kind} core {0 if lg else ec:.0e} {name:6s} force ex {g(0):.4f} eng {g(1):.4f} lin {g(2):.4f}, |T|² per orbital {g(3) if "kind" in v else 0:.1e}, failed {int((good & ~ok).sum())} of {int(good.sum())}, {time.time() - t0:.0f} s', flush=True)
    print(f'  main memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GB' + (f', GPU {torch.cuda.max_memory_allocated() / 2**20:.0f} MB' if DEV == 'cuda' else ''))


# ---------------------------------------------------------------- length of the term lists
def count(kx, ky, ko, adj, ks=None, fb=False):
    """Terms per geometry of the lists of lmo_terms.py (loads of block pairs), each multiplied with the number of launches in one geometry of `Terms` (P 3, F 1, M 2, residual 1, X 2, U 2, H 2, D 1). ks: shell of the slaved tail [group, atom]; then the additional lists. Returns orbital-pair terms, atom-neighbour terms, extra terms of the tail by name."""
    i = lambda M: M.astype(np.float64); kx, ky, ko, adj = map(i, (kx, ky, ko, adj)); n = lambda M, W: float((M * W).sum()); tri = lambda M, W: 0.5 * (n(M, W) + float((np.diag(M) * np.diag(W)).sum()))
    p = dict(P=3 * tri(ko, kx @ ky.T), F=n(ko, kx @ ky.T), M=2 * n(ko, ko @ ko), R=n(kx, ko @ ky), X=2 * n(kx, ko @ kx), U=2 * n(ky, ko @ kx)); a = dict(H=2 * n(ky, kx @ adj), D=tri(adj, kx.T @ ky)); t = {}
    if ks is not None:
        s = i(ks); m = 2 if fb else 1; y1 = np.maximum(ky, s)
        # H Q, S Q on shell atoms that the core lists leave out | r there | one 4 x 4 solve ~ 4 products | Q'ST and Q'HT from S Q, H Q on the shell | push on the shell | T in the right products with 2 - O and Z A Z | density blocks with a in the shell
        t = dict(H_more=2 * n(y1 - ky, kx @ adj), residual=m * n(s, ko @ y1), solve=m * 4 * float(s.sum()), overlap=2 * m * n(ko, s @ y1.T), push=m * n(s, ko @ kx), U=2 * n(y1, ko @ s), D=0.5 * n(adj, s.T @ y1))
        if fb: t['HT'] = n(kx, s @ adj)                                 # H T, S T inside the core
        # not counted: Coulomb, H and S, the network itself (also not in the base)
    return p, a, t


def terms(systems, cores):
    sk = T.tables('mio', f8)
    for name in systems:
        p = problem(name, sk); b, occ, C0 = p['b'], p['occ'], p['C0']; N = b.N; H = b.hscc(p['dq'])[0]; bn = lambda M: M[0].reshape(N, 4, N, 4).pow(2).sum((1, 3)).sqrt().cpu().numpy() * (b.real[0][:, None] & b.real[0][None]).cpu().numpy(); s_, h_ = bn(b.S), bn(H); adj = (((s_ > 0) | (h_ > 0)) if SIH else b.r[0].cpu().numpy() < 5.35) | np.eye(N, dtype=bool); ref = None
        def lists_of(M):
            k = at4(M)[0].bool().cpu().numpy(); gr = group(k); kx = np.array([k[:, g].any(1) for g in gr]); ky = (kx.astype(f4n) @ adj) > 0; ko = (kx.astype(f4n) @ ky.T) > 0; c = ((C0 * M)[0].cpu().numpy()**2).reshape(N, 4, -1).sum(1)**0.5; v = np.maximum(c.T @ (s_ @ c), c.T @ (h_ @ c) / 10) > 3e-4; o = np.zeros((k.shape[1], len(gr)), f4n); o[np.concatenate(gr), np.repeat(np.arange(len(gr)), [len(g) for g in gr])] = 1; ko &= (o.T @ (v @ o)) > 0; ko |= np.eye(len(gr), dtype=bool); ky &= (ko.astype(f4n) @ kx) > 0; return kx, ky, ko, gr
        f4n = np.float32; kl, yl, ol, gl = lists_of(p['long'])
        if N <= 60:                                                      # the formulas against the real lists of the engine
            from sparse_step import Sparse; import lmo_terms as LT; o_ = type('s', (), {})(); o_.N = N; rp = np.concatenate([[0], np.cumsum(adj.sum(1))]); ci = np.nonzero(adj)[1]; A, _ = Sparse.patterns(o_, kl, yl, ol, rp, ci); Q_, _ = LT.lists(A, kl, yl, ol, rp, ci, p['x'][0].cpu().numpy(), [len(g) for g in gl]); c_ = count(kl, yl, ol, adj); c_ = {**c_[0], **c_[1]}; W_ = dict(P=3, F=1, M=2, X=2, U=2, H=2, D=1); print('  check: terms by formula / in the lists', {k: (round(c_[k] / w), len(Q_[f'tm_{k}'])) for k, w in W_.items()}, 'residual (formula: not shared between lanes)', round(c_['R']), len(Q_['rct']))
        lk = at4(p['long'])[0].bool().cpu().numpy()
        for ec in [1e-5] + cores:
            K = p['long'] if ec == 1e-5 else core_of(p, ec); kx, ky, ko, gr = lists_of(K); lg = np.array([lk[:, g].any(1) for g in gr]); base = count(kx, ky, ko, adj); so, sa = sum(base[0].values()), sum(base[1].values()); ref = ref or (so, sa)
            print(f'  {name} {lab_(ec)}: atoms per orbital {float(at4(K).sum() / occ.sum()):5.1f}, per group {kx.sum(1).mean():5.1f}, partners {ko.sum(1).mean():5.1f} | orbital pairs {so / ref[0]:.2f}, atom neighbours {sa / ref[1]:.2f}, all {(so + sa) / sum(ref):.2f}   [{" ".join(f"{k} {v / 1e6:.2f}M" for k, v in {**base[0], **base[1]}.items())}]')
            if ec == 1e-5: continue
            for sh, ks in (('L', ~kx & lg & ((kx.astype(f4n) @ adj) > 0)), ('H', ~kx & ((kx.astype(f4n) @ adj) > 0))):
                for fb in (False, True): e = count(kx, ky, ko, adj, ks, fb)[2]; print(f'       + tail, shell {sh} {ks.sum(1).mean():5.1f} atoms per group{", feedback" if fb else "          "}: extra {sum(e.values()) / sum(ref):.2f}, all {(so + sa + sum(e.values())) / sum(ref):.2f}   [{" ".join(f"{k} {v / 1e6:.2f}M" for k, v in e.items())}]')


def crossing(name, cores, n=12, first=30):
    """Optimum inside supports that follow the atoms, at n consecutive geometries (0.02 Å per geometry), groups and start orbitals of the first one: how much the error of energy and forces changes from one geometry to the next, when atoms enter or leave the supports."""
    sk = T.tables('mio', f8); R = {c: [] for c in cores}; keep = {}; gr0 = None
    for k in range(first, first + n):
        p = problem(f'{name}#{k}', sk); b, occ = p['b'], p['occ']; p['C0'] = p['C0'] if gr0 is None else L.localize(b, p['C'], L.rotate(C0, L.local_rotation_fast(x0, p['x'], b.real, r0)), occ); C0, x0 = p['C0'], p['x']; r0 = b.r if gr0 is None else r0; gr0 = near_groups(centres(p)[0], occ) if gr0 is None else gr0; p['fixed'] = gr0; Ex, qx, Fx = force(sk, p['z'], p['x'], p['C'], 0 * p['C'], occ, 'ex', None)
        for c in cores:
            K = core_of(p, c); Q, _, _, e, it = relax(b, L_push(b, C0, K, occ), K, occ, groups(K, occ), wall=p.pop('wall', None), its=200, tol=1e-4); E, _, F = force(sk, p['z'], p['x'], Q, 0 * Q, occ, 'ex', K); a = at4(K).bool(); R[c].append((float((E - Ex) / b.N * 1e3), (F - Fx)[0], int((a ^ keep[c]).sum()) / float(occ.sum()) if c in keep else 0., e, float(a.sum() / occ.sum()))); keep[c] = a
    for c in cores:
        E, F, x, e, a = zip(*R[c]); F = torch.stack(F); rms = F.pow(2).sum((1, 2)).div(F.shape[1]).sqrt(); d = F[1:] - F[:-1]; dr = d.pow(2).sum((1, 2)).div(F.shape[1]).sqrt(); da = d.norm(dim=-1).amax(1); dE = np.abs(np.diff(E)); print(f'  {name} {lab_(c):12s} atoms {np.mean(a):5.1f}, entering or leaving per orbital and geometry {np.mean(x[1:]):.2f} | force error {float(rms.mean()):.4f} eV/Å | its change per geometry: rms median {float(dr.median()):.4f}, largest {float(dr.max()):.4f}; one atom largest {float(da.max()):.4f} | energy error {np.mean(E):.3f} meV/atom, change median {np.median(dE):.4f}, largest {dE.max():.4f} | gradient left {max(e):.0e}', flush=True)


RCLASS = (4, 6, 8, 11, 15, 20, 25, 30, 40)                               # radius classes of the broad phase in Å; above 11 only as far as needed
def boxes(X, x, rng):
    """Pairs of groups whose axis-aligned boxes around their atoms (X [N, G], x [N, 3]) are nearer than rng."""
    lo, hi = (torch.where(X[..., None], x[:, None], s * 1e9) for s in (1, -1)); lo, hi = lo.amin(0), hi.amax(0); return torch.maximum(lo[:, None] - hi[None], lo[None] - hi[:, None]).clamp(min=0).norm(dim=-1) < rng


class Contacts:
    """Which groups touch at one geometry: true contacts of the engine and candidates from bounding volumes. gr: list of arrays of orbitals (fixed groups)."""
    def __init__(self, p, gr):
        b = p['b']; N = b.N; self.p, self.gr = p, gr; bn = lambda M: M[0].reshape(N, 4, N, 4).pow(2).sum((1, 3)).sqrt(); self.s, self.h = bn(b.S), bn(b.hscc(p['dq'])[0]); d = b.r[0]; on = (self.s > 0) | (self.h > 0); self.adj = ((on if SIH else d < 5.35) | (d < 1e-6)).to(f8); self.rng = float(d[self.adj > 0].max()) if SIH else 5.35; self.c, self.w = (q[0] for q in centres(p)); self.x = p['x'][0]; m = self.c.shape[0]; self.o = torch.zeros(m, len(gr), dtype=f8, device=d.device); self.o[torch.tensor(np.concatenate(gr)), torch.tensor(np.repeat(np.arange(len(gr)), [len(g) for g in gr]))] = 1
    def lists(self, k):
        """k [N, m]: atoms of every orbital. Returns X [N, G], centre, radius, and the contact matrices [G, G]: kept (overlap or coupling above the tolerance, as terms()), share (X_g meets the atoms that H, S reach from X_h), sphere, box, both, classes."""
        X = ((k.to(f8) @ self.o) > 0); Xf = X.to(f8); share = (Xf.mT @ self.adj @ Xf) > 0; c = ((self.p['C0'][0]**2).reshape(k.shape[0], 4, -1).sum(1) * k).sqrt(); v = (torch.maximum(c.mT @ (self.s @ c), c.mT @ (self.h @ c) / 10) > 3e-4).to(f8); kept = share & ((self.o.mT @ v @ self.o) > 0) | torch.eye(X.shape[1], dtype=torch.bool, device=X.device)
        cg = (self.o.mT @ self.c) / self.o.sum(0)[:, None]; R = torch.where(X, torch.cdist(self.x, cg), 0.0).amax(0); d = torch.cdist(cg, cg); cl = torch.tensor(RCLASS, dtype=f8, device=d.device); Rc = cl[torch.searchsorted(cl, R.clamp(max=RCLASS[-1]))]; sph = d < R[:, None] + R + self.rng; box = boxes(X, self.x, self.rng)
        assert not bool((share & ~(sph & box)).any()), 'a bounding volume misses a contact'
        return X, cg, R, dict(kept=kept, share=share, sphere=sph, box=box, both=sph & box, classes=d < Rc[:, None] + Rc + self.rng)


def fixed_groups(K, occ): m = occ.shape[1]; return [q[q < m].cpu().numpy() for q in groups(K, occ)[0] if bool((q < m).any())]


def broad(systems, cores):
    """False candidates of a broad phase with bounding spheres or boxes around today's atom lists."""
    sk = T.tables('mio', f8)
    for name in systems:
        p = problem(name, sk)
        for ec in cores:
          for how in ('engine', 'edge first'):                             # grouping
            K = p['core'](ec); m_ = p['occ'].shape[1]; gr = fixed_groups(K, p['occ']) if how == 'engine' else [g[g < m_].cpu().numpy() for g in edge_groups(centres(p)[0], p['occ'], K)[0] if bool((g < m_).any())]; ct = Contacts(p, gr); X, cg, R, q = ct.lists(at4(K)[0] > 0); G = len(gr); q['box turned'] = sum(boxes(X, ct.x @ torch.linalg.qr(torch.tensor(np.random.default_rng(s).normal(size=(3, 3)), device=DEV))[0], ct.rng).to(f8) for s in range(6)) / 6; n = {a: float(v.sum()) / G for a, v in q.items()}; h = np.histogram(R.cpu(), bins=(0,) + RCLASS)[0]; far = torch.cdist(cg, cg).max()
            print(f'  {name} eps {ec:.0e}, grouping {how}: {G} groups of {float(X.sum()) / G:.1f} atoms, system {float(far):.0f} Å long | radius 10/50/90 %/max {"/".join(f"{float(v):.1f}" for v in [R.quantile(.1), R.median(), R.quantile(.9), R.max()])} Å, in classes {" ".join(f"{r}:{int(c)}" for r, c in zip(RCLASS, h) if c)} | partners per group: ' + ', '.join(f'{a} {v:.1f}' for a, v in n.items()) + f' (all {G}) | candidates per kept pair: ' + ', '.join(f'{a} {n[a] / n["kept"]:.2f}' for a in n if a != 'kept') + ' | per sharing pair: ' + ', '.join(f'{a} {n[a] / n["share"]:.2f}' for a in ('sphere', 'box', 'box turned', 'both', 'classes')), flush=True)


def member(name, kind, n=150, budget=50., cores=(1e-3, 1e-4)):
    """Membership along a path with exact orbitals at every geometry, groups fixed at the start: atoms entering or leaving, moves of the centres, changes of the contacts. Works in slices of `budget` seconds, stored in member_*.pt; prints when all geometries are done."""
    from bench_two import path as walk; t0 = time.time(); sk = T.tables('mio', f8); fn = f'{OUT}/member_{"sih_" if SIH else ""}{name}_{kind}.pt'; m = system(name)[0]; xs = np.array(walk(m['x'], 'small' if kind == 'away' else kind, n)); g_ = np.random.default_rng(11); y_ = (m['x'] - m['x'].mean(0)) / np.ptp(m['x'], axis=0).max(); D_ = y_ @ g_.normal(size=(3, 3)) + np.einsum('na,nb,kab->nk', y_, y_, g_.normal(size=(3, 3, 3))); D_ = D_ - D_.mean(0); xs = xs + (np.arange(n) / (n - 1))[:, None, None] * D_ / np.linalg.norm(D_, axis=1).max() if kind == 'away' else xs; st = torch.load(fn, weights_only=False, map_location=DEV) if os.path.exists(fn) else None; z = torch.tensor(m['z'])[None].to(DEV)
    if st is None: st = dict(k=0, R={ec: [] for ec in cores})
    while st['k'] < n and time.time() - t0 < budget:
        k = st['k']; x = torch.tensor(xs[k])[None].to(DEV); b = D.Batch(sk, z, x); C, _ = b.exact(tol=1e-6, dq=st.get('dq')); occ = torch.ones(1, C.shape[2], dtype=f8, device=DEV)
        C0 = L.localize(b, C, torch.tensor(m['lewis']).to(DEV)[None].double() if k == 0 else L.rotate(st['C0'], L.local_rotation_fast(st['x'], x, b.real, st['r0'])), occ); p = dict(b=b, z=z, x=x, C0=C0, occ=occ, dq=b.dq, C=C); w = criterion(p)[0][0]; main = b.atoms(C0**2)[0].topk(2, dim=0).indices
        if k == 0: st['r0'] = b.r; st['w0'] = centres(p)[1]
        for ec in cores:
            u = (w > ec).scatter(0, main, True); r = st['R'][ec]
            if not r: st['gr', ec] = fixed_groups(ao4(u[None], b, occ), occ); st['u0', ec] = u; st['h', ec] = u
            hy = (st['h', ec] & (w > ec / 3)) | u; ct = Contacts(p, st['gr', ec]); X, cg, Rg, q = ct.lists(u); _, cf, Rf, qf = ct.lists(st['u0', ec]); o = dict(n=float(u.sum()), kept=q['kept'], share=q['share'], sphere=q['sphere'], fkept=qf['kept'], fshare=qf['share'], fsphere=qf['sphere'], c=ct.c, cw=torch.einsum('nm,nk->mk', st['w0'][0], x[0]), lost0=float((w * ~st['u0', ec]).sum()), lost=float((w * ~u).sum()), hyst=float((hy ^ st['h', ec]).sum()), nh=float(hy.sum()), far0=float((u ^ st['u0', ec]).sum()), new0=float((u & ~st['u0', ec]).sum()), Rg=Rg, cg=cg, Rf=Rf, cf=cf)
            pr = st.get(('prev', ec)); ch = lambda a: float((o[a] ^ pr[a]).sum()); g = o['n']; e = dict(n=o['n'], gap=float(b.gap[0]), lost0=o['lost0'], lost=o['lost'], nh=o['nh'], far0=o['far0'], new0=o['new0'], pairs={a: float(o[a].sum()) for a in ('kept', 'share', 'sphere')})
            if pr: e.update(move=float((u ^ pr['u']).sum()), hyst=o['hyst'], dc=(o['c'] - pr['c']).norm(dim=1).cpu(), dw=(o['cw'] - pr['cw']).norm(dim=1).cpu(), off=(o['c'] - o['cw']).norm(dim=1).cpu(), dR=(o['Rg'] - pr['Rg']).abs().cpu(), **{'d' + a: ch(a) for a in ('kept', 'share', 'sphere', 'fkept', 'fshare', 'fsphere')})
            for sk_ in (1.0, 2.0):                                        # list of candidates from the spheres of the frozen members with a skin: renewed when a pair is missing
                key = ('list', ec, sk_); need = o['fsphere']; new = key not in st or bool((need & ~st[key]).any())
                if new: st[key] = torch.cdist(cf, cf) < Rf[:, None] + Rf + ct.rng + sk_
                e[f'renew{sk_:g}'] = int(new)
            r.append(e); o['u'] = u; st['prev', ec] = o; st['h', ec] = hy
        st.update(k=k + 1, C0=C0, x=x, dq=b.dq)
    torch.save(st, fn + '.tmp'); os.replace(fn + '.tmp', fn); print(f'  {name} {kind}: {st["k"]} of {n} geometries, {time.time() - t0:.0f} s, main memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GB', flush=True)
    if st['k'] < n: return
    for ec in cores:
        r = st['R'][ec]; no = st['C0'].shape[2]; me = lambda a: np.mean([q[a] for q in r[1:]]); pa = lambda a: np.mean([q['pairs'][a] for q in r]); qu = lambda a: (lambda v: f'{float(v.mean()):.4f} (90 % {float(v.quantile(.9)):.4f}, max {float(v.max()):.3f})')(torch.stack([q[a] for q in r[1:]]).flatten().double()[::7]); at = [10, 50, n - 1]
        print(f'  {name} {kind} eps {ec:.0e}: {me("n") / no:.1f} atoms per orbital | in or out per orbital and geometry {me("move") / no:.3f} ({me("move") / me("n") * 100:.2f} % of the entries), with hysteresis (leave at eps/3) {me("hyst") / no:.3f} at {me("nh") / no:.1f} atoms | against the start list after {at}: changed {[round(r[i]["far0"] / no, 2) for i in at]} per orbital, of it missing {[round(r[i]["new0"] / no, 2) for i in at]}; criterion outside the list, fixed at the start {[round(r[i]["lost0"] / no * 1e3, 2) for i in at]} meV per orbital, renewed {[round(r[i]["lost"] / no * 1e3, 2) for i in at]}')
        print(f'      centroid moves per geometry {qu("dc")} Å, centre from start weights {qu("dw")} Å, distance between the two {qu("off")} Å; radius changes by {qu("dR")} Å | pairs changed per geometry, membership renewed: ' + ', '.join(f'{a} {me("d" + a) / pa(a) * 100:.2f} %' for a in ('kept', 'share', 'sphere')) + '; membership fixed: ' + ', '.join(f'{a} {me("df" + a) / pa(a) * 100:.2f} %' for a in ('kept', 'share', 'sphere')) + f' | candidate list with a skin of 1 / 2 Å renewed {sum(q["renew1"] for q in r[1:])} / {sum(q["renew2"] for q in r[1:])} times in {n - 1} geometries; smallest gap {min(q["gap"] for q in r):.2f} eV', flush=True)


def grouping(systems, cores):
    """How far apart the orbitals of one group are and what the common support costs: atom blocks of the groups against (blocks of the orbitals) / 4, for the groups of the engine (u), nearest centres (n), similar supports from the edge inwards (m)."""
    sk = T.tables('mio', f8)
    for name in systems:
        p = problem(name, sk); occ = p['occ']; c = centres(p)[0]; m = occ.shape[1]
        for e in cores:
            K = p['long'] if e == 1e-5 else p['core'](e); k = at4(K)[0].bool(); no = float(k.sum()) / 4
            for lab, g in (('u similar supports (engine)', groups(K, occ)), ('n nearest centres', near_groups(c, occ)), ('m similar, from the edge', edge_groups(c, occ, K))):
                g = [q[q < m] for q in g[0]]; g = [q for q in g if len(q)]; sp = torch.cat([(c[0, q] - c[0, q].mean(0)).norm(dim=1) for q in g]); far = torch.stack([torch.cdist(c[0, q], c[0, q]).max() for q in g]); at = torch.stack([k[:, q].any(1).sum() for q in g]).double(); ow = torch.stack([k[:, q].sum(0).double().mean() for q in g]); sh = np.array([shape(p['x'][0][k[:, q].any(1)]) for q in g]); print(f'  {name} {e:.0e} {lab:28s} groups {len(g):4d}, centre to centre of the group mean {float(sp.mean()):5.2f} Å, largest pair distance median {float(far.median()):5.2f}, 90 % {float(far.quantile(.9)):5.2f}, max {float(far.max()):5.2f}, groups over 6 Å: {int((far > 6).sum()):3d} | blocks {float(at.sum()):7.0f} against {no:7.0f} without padding ({float(at.sum()) / no:.2f}), in the groups over 6 Å {float((at * (far > 6)).sum() / at.sum()) * 100:4.1f} % | sum of squares {float((at**2).sum()) / float((ow**2).sum()):.2f} | shape of the groups: aspect median {np.median(sh[:, 0]):.2f}, 90 % {np.quantile(sh[:, 0], .9):.2f}, max {sh[:, 0].max():.2f}; reach median {np.median(sh[:, 1]):.1f} Å, max {sh[:, 1].max():.1f}; long groups (aspect > 3 or reach > 15 Å) {int(((sh[:, 0] > 3) | (sh[:, 1] > 15)).sum())}')


def table(what):
    g = lambda v: np.exp(np.mean(np.log(np.maximum(np.abs(v), 1e-9))))
    if what == 'path':
        R = {}
        for f in sorted(glob.glob(f'{OUT}/path_*.npz')):
            q = np.load(f); ok, good, rib = q['ok'], q['good'], q['rib']
            for lab, sel in (('', good), (' ribbon', good & rib)): t = R.setdefault((str(q['kind']) + lab, float(q['eps']), str(q['name']), int(q['long'])), [[], [], [], [], 0, 0, []]); [t[i].extend(q['rec'][:, i][:, ok & sel].flatten()) for i in range(4)]; t[4] += int((sel & ~ok).sum()); t[5] += int(sel.sum()); t[6].append(float(q['atoms']))
        for (kd, ec, n, lg), t in sorted(R.items()): print(f'{kd:12s} core {ec:.0e} ({np.mean(t[6]):4.1f} atoms) {n:6s} {lg}: ' + (f'force ex {g(t[0]):.4f} (90 % {np.quantile(t[0], .9):.4f}, worst {max(t[0]):.4f}) eng {g(t[1]):.4f} lin {g(t[2]):.4f} |T|² {g(t[3]):.1e}' if t[0] else 'no path left') + f' failed {t[4]} of {t[5]}')
    else:
        R = {}
        for f in sorted(glob.glob(f'{OUT}/static_*.npz')):
            for r in np.load(f, allow_pickle=True)['rows']: R[(r[0] if r[1] == 'single' else 'E60 set ' + r[1], lab_(r[3]), r[2], r[0] + os.path.basename(f).split('_')[1])] = r[4:]
        S = {}; [S.setdefault(k[:3], []).append(v) for k, v in R.items()]
        for k, v in sorted(S.items(), key=lambda q: (q[0][0], q[0][1])):
            v = np.array(v, float); lost = ~np.isfinite(v).all(1); v = v[~lost]
            if lost.any(): print(f'{k[0]:16s} core {k[1]} {k[2]:8s} FAILED {lost.sum()} of {len(lost)}')
            if not len(v): continue
            print(f'{k[0]:16s} core {k[1]} {k[2]:8s} n {len(v):2d} atoms {v[:, 0].mean():5.1f} + {v[:, 1].mean():5.1f} |T|² {v[:, 2].mean():.1e} | ' + ' | '.join(f'{h} {g(v[:, 3 + 4 * i]):8.4f} {g(v[:, 4 + 4 * i]):.5f} {g(v[:, 5 + 4 * i]):.5f} max {v[:, 6 + 4 * i].max():.4f}' for i, h in enumerate(('ex', 'eng', 'lin'))))


if __name__ == '__main__':
    a = [q for q in sys.argv[2:] if '=' not in q]; kw = dict(q.split('=') for q in sys.argv[2:] if '=' in q); fl = lambda s: [q if q[0] in 'ushonmywedaqck' else float(q) for q in s.split(',')]
    if sys.argv[1] == 'table': table(a[0])
    elif sys.argv[1] == 'widths': widths(a[0].split(','), fl(a[1]))
    elif sys.argv[1] == 'crossing':
        with torch.no_grad(): crossing(a[0], fl(a[1]), int(kw.get('n', 12)))
    elif sys.argv[1] == 'broad': broad(a[0].split(','), fl(a[1]))
    elif sys.argv[1] == 'member':
        with torch.no_grad(): member(a[0], a[1], int(kw.get('n', 150)), float(kw.get('budget', 50)))
    elif sys.argv[1] == 'grouping': grouping(a[0].split(','), fl(a[1]))
    elif sys.argv[1] == 'terms': terms(a[0].split(','), fl(a[1]))
    elif sys.argv[1] == 'path': path(fl(a[0]), a[1].split(','), int(kw.get('long', 150)), [int(q) for q in kw.get('batches', '0,1,2,3,4,5,6,7').split(',')], float(kw.get('budget', 0)))
    elif sys.argv[1] == 'static':
        with torch.no_grad(): static(a[0].split(','), fl(a[1]), (a[2] if len(a) > 2 else ROWS).split(','))
    else: raise SystemExit(__doc__)
