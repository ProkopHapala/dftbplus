#!/usr/bin/env python3
"""Which smooth, label-free quantity tells how far a localized orbital must reach?
Needed reach R_i(eps): distance from the home atoms to the farthest atom B with loss_iB = 2 sum_{mu in B} C_mu,i^2 (H_mu,mu - e_i) > eps. All 10 systems, geometry 1.
Descriptors: e = orbital energy; s = share of s functions in the orbital (0 = pure p, i.e. pi or p lone pair; 0.25 = sp3), continuous for pyramidal N and bent systems;
t = sqrt(sum_j L_ij^2), coupling to the other localized orbitals (delocalization)."""
import sys
import numpy as np
from dftb_data import Snap, localize
EPS = [1e-2, 1e-3, 1e-4]
names = ['polyacetylene_N', 'polyyne_N', 'ribbon6_N', 'ribbon8_N', 'helicene', 'PTCDA', 'guanine-cytosine', 'diamin_diether', 'dicarboxylic', 'pentacene']
rows = []
for nm in names:
    sn = Snap(nm, 1); st = sn.state(localize(sn, sn.exact())); C, L = st['C'], st['L']; e = np.diag(L); w = 2 * C**2 * np.maximum(np.diag(st['H'])[:, None] - e, 2.0)
    loss = np.array([w[sn.at == a].sum(0) for a in range(sn.N)]); d = np.minimum(*[np.linalg.norm(sn.x[:, None] - sn.x[sn.home[:, k]][None], axis=2) for k in (0, 1)])
    s = (C[sn.ax < 0]**2).sum(0) / (C**2).sum(0); hs = np.array([(C[(sn.ax < 0) & (sn.norb[sn.at] == 4), i]**2).sum() / (C[sn.norb[sn.at] == 4, i]**2).sum() for i in range(sn.m)])
    t = np.sqrt((L**2).sum(0) - e**2)
    for i in range(sn.m): rows.append([names.index(nm), sn.kind[i], e[i], hs[i], t[i]] + [d[loss[:, i] > x, i].max() for x in EPS] + [(loss[:, i] > x).sum() for x in EPS] + [sn.home[i, 0]])
R = np.array(rows); print('needed reach [Å] mean / 95th percentile / max;  atoms kept (mean), by Lewis label (for information only)')
for k, l in enumerate(('sigma', 'pi', 'lone')):
    q = R[R[:, 1] == k]; print(f'  {l:5s} n={len(q):4d} e {q[:,2].min():6.1f}..{q[:,2].max():5.1f}  s {q[:,3].min():.2f}..{q[:,3].max():.2f}  t {q[:,4].min():.1f}..{q[:,4].max():.1f} |' + ' |'.join(f' eps {x:.0e}: {q[:,5+j].mean():4.1f} {np.percentile(q[:,5+j],95):4.1f} {q[:,5+j].max():4.1f}, {q[:,8+j].mean():4.1f} at' for j, x in enumerate(EPS)))
print('explained variance of the reach at eps = 1e-3 (linear least squares, all orbitals)')
y = R[:, 6]; e, s, t = R[:, 2], R[:, 3], R[:, 4]; sy = [('e', [e]), ('s', [s]), ('t', [t]), ('e,e^2', [e, e*e]), ('s,s^2', [s, s*s]), ('e,s', [e, s]), ('e,s,es,s^2', [e, s, e*s, s*s]), ('e,s,t', [e, s, t]), ('label (pi or not)', [R[:, 1] == 1])]
for l, X in sy:
    X = np.array([np.ones(len(y))] + X, float).T; c = np.linalg.lstsq(X, y, rcond=None)[0]; r = y - X @ c; print(f'  {l:18s} R2 {1-r.var()/y.var():.3f}  rms error {r.std():.2f} Å')
print('orbitals between the classes: lone pairs, sorted by s share')
q = R[R[:, 1] == 2]; q = q[np.argsort(q[:, 3])]
for r in q[::max(1, len(q)//22)]: print(f'  {names[int(r[0])]:17s} atom {int(r[-1]):3d}  e {r[2]:6.1f}  s {r[3]:.2f}  t {r[4]:4.1f}  reach {r[5]:4.1f} {r[6]:4.1f} {r[7]:4.1f}')
