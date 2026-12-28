#!/usr/bin/env python3
"""Rich set of closed-shell H, C, N, O molecules for the general kernel (E54): the list of molecules.py, larger hydrocarbons, random molecules (2-6 fragments joined by single bonds) and graphene ribbons. Coordinates: RDKit + MMFF94; ribbons: ideal honeycomb.
Test molecules never enter the training: the TEST list of molecules.py, random molecules of another seed that are larger, ribbons of width 6 and long ones.
Run: python3 molecules_rich.py      -> debug/omm_local/npy/molecules_rich.npz"""
import sys, time
import numpy as np
from multiprocessing import Pool
from dftb_data import ROOT
from molecules import TRAIN, TEST, record
HC = dict(bigalkane='CCCCCCCCCCCC CCCCCCCCCCCCCCCCCC CC(C)CCCC(C)CCCC(C)CCCC(C)C C1CCC2CCCCC2C1 C1CC2CCC3CCCC4CCC(C1)C2C34 C1CCCCCCCCCCC1',
          bigconj='C=CC=CC=CC=CC=C CC(C)=CC=CC(C)=CC=CC=C(C)C=CC=C(C)C C(=Cc1ccccc1)c1ccccc1 C(C=Cc1ccccc1)=Cc1ccccc1 C#CC#CC=C C(#Cc1ccccc1)c1ccccc1',
          pah='c1cc2ccc3cccc4ccc(c1)c2c34 c1ccc2cc3cc4ccccc4cc3cc2c1 c1cc2cccc3c4cccc5cccc(c(c1)c23)c45 c1cc2ccc3ccc4ccc5ccc6ccc1c1c2c3c4c5c61 c1ccc2c(c1)c1ccccc1c1ccccc21 c1ccc2c(c1)ccc1ccc3ccc4ccccc4c3c12 c1ccc2c(c1)ccc1c2ccc2ccccc21 c1ccc(-c2ccc(-c3ccc(-c4ccccc4)cc3)cc2)cc1 c1ccc2cc3ccccc3cc2c1')
FRAG = 'C CC CCC C=C C=CC=C C#C C1CCCCC1 C1CCCC1 c1ccccc1 c1ccccc1 c1ccc2ccccc2c1 c1ccncc1 c1cncnc1 c1cc[nH]c1 c1ccoc1 c1c[nH]cn1 c1ccc2[nH]ccc2c1 CC(N)=O NC=O CNC(C)=O CC(=O)O COC CO CN CC#N C=O CC(C)=O O=C1C=CC(=O)C=C1 O=C1CCC(=O)N1 C1COCCN1 OC1CCCCC1 CN=C c1cnc2ncncc2n1 Nc1ncccn1'.split()


def embed(m, seed=1):
    from rdkit import Chem; from rdkit.Chem import AllChem
    m = Chem.AddHs(m); assert AllChem.EmbedMolecule(m, randomSeed=seed) == 0, 'no 3D structure'; AllChem.MMFFOptimizeMolecule(m, maxIters=1000); return [a.GetSymbol() for a in m.GetAtoms()], m.GetConformer().GetPositions()


def job(j):
    name, fam, src = j
    try:
        from rdkit import Chem, RDLogger; RDLogger.DisableLog('rdApp.*')
        if fam.endswith('ribbon'): sym, x = ribbon(*src); smi = name
        elif isinstance(src, str): smi = src; sym, x = embed(Chem.MolFromSmiles(smi))
        else:
            rng = np.random.default_rng(src[0]); m = None
            for k in range(src[1]):
                f = Chem.MolFromSmiles(FRAG[rng.integers(len(FRAG))])
                if m is None: m = f; continue
                pick = lambda q: int(rng.choice([a.GetIdx() for a in q.GetAtoms() if a.GetTotalNumHs() > 0 and a.GetSymbol() == 'C'])); i, l = pick(m), pick(f); n = m.GetNumAtoms(); w = Chem.RWMol(Chem.CombineMols(m, f)); w.AddBond(i, n + l, Chem.BondType.SINGLE); m = w.GetMol(); Chem.SanitizeMol(m)
            smi = Chem.MolToSmiles(m); sym, x = embed(Chem.MolFromSmiles(smi))
        return record(name, fam, smi, sym, np.asarray(x))
    except Exception as e: return name, None, repr(e)[:90]


def ribbon(w, L, edgeN=0):
    """Armchair ribbon, w dimer lines, L periods of 4.26 Å, all ends with H; edgeN: that many C-H on the long edges replaced by N."""
    a = 1.42; P = []
    for i in range(w):
        for k in range(L):
            for s in ((0., 1.) if i % 2 == 0 else (1.5, 2.5)): P.append((3 * a * k + s * a if i % 2 == 0 else 3 * a * k + (s - 3 * (s > 9)) * a, i * a * np.sqrt(3) / 2))
    P = np.array(P); nb = lambda P: np.linalg.norm(P[:, None] - P[None], axis=2) < 1.6
    while (k := nb(P).sum(1) - 1 >= 2).sum() < len(P): P = P[k]                                                                        # no dangling atoms
    A = nb(P) & ~np.eye(len(P), dtype=bool); sym, x = ['C'] * len(P), [(*p, 0.) for p in P]; edge = [i for i in range(len(P)) if A[i].sum() == 2 and (P[i, 1] < 0.1 or P[i, 1] > P[:, 1].max() - 0.1)]; rng = np.random.default_rng(w * 100 + L); N = set(rng.choice(edge, edgeN, replace=False).tolist()) if edgeN else set()
    for i in range(len(P)):
        if i in N: sym[i] = 'N'; continue
        if A[i].sum() == 2: d = sum(P[i] - P[j] for j in np.nonzero(A[i])[0]); d = d / np.linalg.norm(d); sym.append('H'); x.append((*(P[i] + 1.09 * d), 0.))
    return sym, np.array(x)


if __name__ == '__main__':
    t0 = time.time(); J = [(s, f, s) for q in (TRAIN, HC) for f, l in q.items() for s in l.split() if s not in ('O=C=O', 'c1nnco1')] + [('test_' + k, 'test', s) for k, s in TEST.items()]
    J += [(f'mix{i}', 'mix', (1000 + i, 2 + i % 5)) for i in range(260)] + [(f'test_mix{i}', 'test', (900000 + i, 5 + i % 6)) for i in range(24)]
    J += [(f'ribbon{w}_{L}' + ('N' if e else ''), 'ribbon', (w, L, e)) for w in (3, 4, 5, 7, 8, 9) for L in (2, 3, 4, 5) for e in (0, 2) if w * L <= 32] + [(f'test_ribbon{w}_{L}' + ('N' if e else ''), 'test_ribbon', (w, L, e)) for w, L in ((6, 3), (6, 5), (6, 8), (4, 9), (3, 12), (7, 7)) for e in (0, 2)]
    with Pool(8) as p: res = p.map(job, J, chunksize=2)
    ok, seen = [], set()
    for n, m, why in res:
        if m is None: print('  dropped', n, why); continue
        if m['smi'] in seen or len(m['z']) > 210: continue
        seen.add(m['smi']); ok.append(m)
    np.savez_compressed(f'{ROOT}/molecules_rich.npz', data=np.array(ok, dtype=object))
    for t in (0, 1): q = [m for m in ok if m['fam'].startswith('test') == bool(t)]; n = [len(m['z']) for m in q]; f = [m['fam'] for m in q]; print(f'{"test" if t else "training"}: {len(q)} molecules, {min(n)}-{max(n)} atoms, mean {np.mean(n):.0f};', {k: f.count(k) for k in sorted(set(f))})
    print(f'{time.time() - t0:.0f} s')
