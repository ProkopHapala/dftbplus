#!/usr/bin/env python3
"""E44: which density is best for slightly overlapping orbitals? f64, real orbitals right after the atoms moved (R = 1 - Ct S C). Exact: C O^-1 Ct. Run: python3 density_order.py"""
import numpy as np
from lmo_cl import LMO, context, molecule
from step_size import path
ctx, q = context()
for name, d in (('test_dye', .02), ('test_dye', .1), ('test_dye', .2), ('GC_stack7', .1)):
    m = molecule(name); xs = path(m['x'], 'rough', d, 3); s = LMO(ctx, q, m, xs); s.five = False; s.move(xs[1]); s.exact(); sn = s.sn; C = s.full()[sn.phys]; S, H = sn.S, sn.hscc(sn.q); C = C / np.sqrt(np.einsum('ij,ij->j', C, S @ C)); O = C.T @ S @ C; I = np.eye(len(O)); R = I - O
    at = lambda Z, C_=C: ((C_ @ Z) * (S @ C_)).sum(1); ex = np.linalg.inv(O); P = C @ (I + R / 2); O1 = P.T @ S @ P; E = lambda Z, C_=C: 2 * np.vdot(C_ @ Z, H @ C_) / sn.N * 1e3; q0, e0 = 2 * np.bincount(sn.at, at(ex)), E(ex)
    print(f'{name} jump {d} Å: largest overlap {abs(R).max():.3f}, norm {np.linalg.norm(R, 2):.3f} | largest charge error [e], energy error [meV/atom]')
    for lab, Z, X in (('C Ct (no correction)', I, C), ('push C, then C Ct', I, P), ('C (1 + R) Ct = C (2 - O) Ct', I + R, C), ('C (1 + R + R R) Ct', I + R + R @ R, C), ('push C, then (2 - O)', 2 * I - O1, P)): print(f'   {lab:30s} {abs(2 * np.bincount(sn.at, at(Z, X)) - q0).max():.1e}  {E(Z, X) - e0:+.1e}')
