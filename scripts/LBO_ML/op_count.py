#!/usr/bin/env python3
"""Operation count (floating-point operations, multiply + add = 2) from the ACTUAL sparsity of stored systems: localized orbitals (LMO, with or without the learned kernel), diagonalization, density-matrix purification. NumPy only.
Run: python3 op_count.py [system ...]"""
import os, sys
import numpy as np
from dftb_data import ROOT
EPS, PAIR = 1e-4, 1e-4
W = 32; NET_PAIR = 2 * ((2 * W + 10) * W + W * W + W * 10); NET_ORB = 2 * ((W + 4) * W + W * W + W * 2)          # one evaluation of the pair and of the atom-orbital network


def load(name):
    d = f'{ROOT}/{name}/g0/'; rp, ci, x, norb = (np.load(d + f + '.npy') for f in ('row_ptr', 'col_idx', 'x', 'norb')); f = np.load(f'{ROOT}/{name}/start_01.npz'); N = len(norb); x = x.reshape(N, -1)[:, :3]; adj = np.zeros((N, N), bool); adj[np.repeat(np.arange(N), np.diff(rp)), ci] = True
    return N, norb.astype(int), x, adj, f


def counts(name):
    N, no, x, adj, f = load(name); at = np.repeat(np.arange(N), no); n = len(at); C, loss, D = f['C'], f['loss'], f['D']; m = C.shape[1]; w = no.astype(np.float32); keep = loss > EPS; F = np.float32
    A, K = adj.astype(F), keep.astype(F); reach = (A @ K) > 0; Y = reach.astype(F); C = C * keep[at]
    sup, rea, nb = w @ K, w @ Y, A @ w                                                                              # AOs per orbital in C, in H C; AO neighbours of an atom in H
    off = np.concatenate([[0], np.cumsum(no)]); d = f'{ROOT}/{name}/g0/'; rp, ci = np.load(d + 'row_ptr.npy').astype(int), np.load(d + 'col_idx.npy').astype(int); row = np.repeat(np.arange(N), np.diff(rp)); pad = np.arange(4 * N)[(np.arange(4 * N) % 4) < np.repeat(no, 4)]; V = np.zeros((m, m), F)
    for q, sc in (('s', 1.0), ('h0', 27.2114 / 10)):                                                                # pairs kept: |overlap| > tol or |energy coupling| > 10 eV tol, as in omm_sparse.cl
        M = np.zeros((4 * N, 4 * N), F); M.reshape(N, 4, N, 4)[row, :, ci, :] = np.load(d + q + '.npy').reshape(-1, 4, 4) * sc; M = M[np.ix_(pad, pad)]; X = np.abs(C.T @ (M @ C)); V = np.maximum(V, X)
        if q == 's': assert abs(np.median(np.diag(X)) - 1) < 0.05, ('norm of the orbitals', np.median(np.diag(X)))
        else: Hc = X * 10
    pairs = V > PAIR; cpl = [float((Hc > t).sum() / m - 1) for t in (0.1, 1.0)]; P = pairs.astype(F); p = P.sum(1)          # cheap bound on overlap for the pair tolerance
    c = {}; c['H C, S C'] = 2 * 2 * float((K * (w * nb)[:, None]).sum()); c['Ct SC, Ct HC'] = 2 * 2 * 0.5 * float((P * ((K * w[:, None]).T @ Y)).sum())
    small = 2 * float((P * (P @ P)).sum()); c['orbital matrices (4 products)'] = 4 * small; share = float((P * ((K * w[:, None]).T @ K)).sum()); c['residual (SC L, C r)'] = 2 * 2 * share; c['charges, potential'] = 2 * share + 2 * N * N + 2 * float(w @ A @ w); c['mixing, 14 numbers'] = 14 * float(sup.sum())
    r = np.linalg.norm(x[:, None] - x[None], axis=-1); near = ((r < 4.0) & (r > 0.1)).astype(F); blk = float(((K * w[:, None]) * (near @ (K * w[:, None]))).sum()); step = sum(c.values())
    ml = {'pair blocks x Res': 2 * 2 * blk, 'atom-orbital network, width 32': NET_ORB * float(K.sum())}; once = NET_PAIR * float(near.sum()) / 2; fin = 2 * 2 * small + 2 * 2 * share + 2 * 2 * float(((A * (K @ K.T)) * np.outer(w, w)).sum())
    B = {k: 2 * float((K * w[:, None]).sum(0) @ np.minimum(p - 1, k)) for k in (4, 10)}
    aD = np.maximum.reduceat(np.maximum.reduceat(np.abs(D), off[:-1], 0), off[:-1], 1); pur, dn = {}, {}
    for t in (1e-3, 1e-4): q = (aD > t).astype(F); u = q @ w; pur[t] = 2 * float(((w * u) * u).sum()); dn[t] = float(w @ u / n)
    return dict(cpl=cpl, N=N, n=n, m=m, nz=float(w @ nb / n), sup_at=float(K.sum(0).mean()), sup=float(sup.mean()), reach=float(rea.mean()), p=float(p.mean()), near=float(near.sum() / N), c=c, step=step, ml=ml, once=once, fin=fin, B=B, pur=pur, dn=dn, diag=9 * n**3 + 2 * n * n * m, gemm=2 * n**3)


if __name__ == '__main__':
    for s in sys.argv[1:] or ['helicene', 'ribbon6_187', 'ribbon6_400', 'ribbon6_800', 'GC_stack7', 'GC_stack14', 'GC_stack28']:
        if not os.path.exists(f'{ROOT}/{s}/start_01.npz'): print(s, 'has no start_01.npz'); continue
        q = counts(s); M = 1e6
        print(f"\n{s}: {q['N']} atoms, n={q['n']}, m={q['m']}; per orbital {q['sup_at']:.0f} atoms ({q['sup']:.0f} AO), H C reaches {q['reach']:.0f} AO, {q['p']:.0f} partner orbitals; H row {q['nz']:.0f} AO; D row {q['dn'][1e-3]:.0f} (1e-3), {q['dn'][1e-4]:.0f} (1e-4) AO; {q['near']:.0f} neighbours < 4 Å; orbitals coupled by > 0.1 eV {q['cpl'][0]:.1f}, > 1 eV {q['cpl'][1]:.1f}")
        print('  one LMO step [Mflop]: ' + ', '.join(f'{k} {v/M:.1f}' for k, v in q['c'].items()) + f"; total {q['step']/M:.1f}"); print('  learned kernel: ' + ', '.join(f'{k} {v/M:.1f}' for k, v in q['ml'].items()) + f"; pair network once {q['once']/M:.1f}; B_ij product, 4 / 10 partners {q['B'][4]/M:.2f} / {q['B'][10]/M:.2f}; final D, W {q['fin']/M:.1f}")
        print(f"  one diagonalization {q['diag']/M:.0f}; one dense product {q['gemm']/M:.0f}; one sparse D x D {q['pur'][1e-3]/M:.0f} (1e-3), {q['pur'][1e-4]/M:.0f} (1e-4)")
        # totals for one geometry; assumed: 8 self-consistency cycles, 25 products per purification, 25 steps of a plain LMO minimizer; the learned kernel: 2 steps, width 8 for the atom-orbital network
        nc, ns = 8, 25; orb8 = 2 * ((W + 4) * 8 + 8 * 8 + 16) * q['ml']['atom-orbital network, width 32'] / NET_ORB; ml = 2 * (q['step'] + q['ml']['pair blocks x Res']); T = {'SCF + diagonalization': nc * q['diag'], 'SCF + dense purification': nc * ns * q['gemm'], 'SCF + sparse purification 1e-3': nc * ns * q['pur'][1e-3], 'SCF + sparse purification 1e-4': nc * ns * q['pur'][1e-4], 'LMO, plain, 25 steps': ns * q['step'] + q['fin'], 'LMO, 14 numbers, 3 steps': 3 * q['step'] + q['fin'],
            'LMO, learned, 2 steps': ml + q['once'] + q['fin'] + 2 * q['ml']['atom-orbital network, width 32'], 'LMO, learned, 2 steps, small network': ml + q['once'] + q['fin'] + 2 * orb8, 'LMO, learned, 1 step, small network': ml / 2 + q['once'] + q['fin'] + orb8}
        ref = T['LMO, learned, 2 steps, small network']; print('  one geometry [Gflop, ratio]: ' + '; '.join(f'{k} {v/1e9:.2f} ({v/ref:.1f}x)' for k, v in T.items()))
        ms = {'ribbon6_187': 6.4, 'ribbon6_400': 10.2, 'ribbon6_800': 21.6, 'GC_stack7': 2.8, 'GC_stack14': 5.4, 'GC_stack28': 13.4}.get(s)
        if ms: rate = T['LMO, 14 numbers, 3 steps'] / ms / 1e6; print(f"  measured on the GTX 1650, 3 steps + D, W: {ms} ms = {rate:.0f} Gflop/s; at that rate learned 2 steps, small network {ref/rate/1e6:.1f} ms, sparse purification 1e-3 {T['SCF + sparse purification 1e-3']/rate/1e6:.0f} ms; diagonalization at 62 Gflop/s (f64, measured) {T['SCF + diagonalization']/62e6:.0f} ms; dense purification at 1500 Gflop/s (assumed) {T['SCF + dense purification']/1.5e9:.0f} ms")
