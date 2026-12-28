#!/usr/bin/env python3
"""Training and test molecules (H, C, N, O; closed shell) from SMILES by Open Babel (3D + MMFF94), with Lewis orbitals; one small file, no matrices.
Families: aliphatic, conjugated, aromatic, heterocycles, O/N functional groups, triple bonds, H-bonded pairs are left to data/xyz. TEST molecules are never used for training.
Run: python3 molecules.py      -> debug/omm_local/npy/molecules.npz"""
import os, sys, time
import numpy as np
from multiprocessing import Pool
from dftb_data import ROOT

TRAIN = dict(
    aliphatic='CC CCC CCCC CC(C)C CC(C)(C)C CCCCCC C1CC1 C1CCC1 C1CCCC1 C1CCCCC1 C1CC2CCC1C2 C1C2CC3CC1CC(C2)C3 CCC(C)CC CC1CCCCC1',
    alkene_alkyne='C=C CC=C C=CC=C C=CC=CC=C CC(=C)C C1=CCCCC1 C1=CC=CC1 C=C(C)C=C C#C CC#C C#CC#C CC#CC C=CC#C C#Cc1ccccc1 C=C1C=CC=C1',
    aromatic='c1ccccc1 Cc1ccccc1 C=Cc1ccccc1 c1ccc2ccccc2c1 c1ccc2cc3ccccc3cc2c1 c1ccc2c(c1)ccc1ccccc12 c1ccc(cc1)-c1ccccc1 c1cc2cccc3cccc(c1)c23 c1ccc2cccc2cc1 c1ccc2c(c1)Cc1ccccc12',
    hetero6='c1ccncc1 c1cnccn1 c1cncnc1 c1ccnnc1 c1ncncn1 c1ccc2ncccc2c1 c1ccc2cnccc2c1 c1cnc2nccnc2n1 c1ccc2nc3ccccc3cc2c1 O=c1cccc[nH]1 O=c1cc[nH]cc1 C1=COC=CC1=O c1ccc2nccnc2c1',
    hetero5='c1cc[nH]c1 c1ccoc1 c1c[nH]cn1 c1cn[nH]c1 c1cocn1 c1conc1 c1ccc2[nH]ccc2c1 c1ccc2occc2c1 c1ccc2[nH]cnc2c1 c1nc[nH]n1 c1ncc2[nH]cnc2n1 c1ccc2c(c1)[nH]c1ccccc12 Cn1cccc1 c1cc[nH]c1-c1ccccn1 c1nnco1 C1=NCCN1',
    oxygen='CO CCO COC CCOCC OCCO C=O CC=O CC(C)=O OC=O CC(=O)O COC=O CC(=O)OC c1ccccc1O COc1ccccc1 O=Cc1ccccc1 OC(=O)c1ccccc1 C1CCOC1 C1COCCO1 C1CO1 O=C1C=CC(=O)C=C1 C=CC=O CC(=O)CC(C)=O OCC1OC(O)CCC1 O=C1CCCCC1 O=C=O OO COO O=CC=O O=C1OC(=O)C=C1',
    nitrogen='N CN CNC CN(C)C NCCN C1CCNCC1 C1CCNC1 C1CNCCN1 C=N CC=N CC#N C#N C=CC#N Nc1ccccc1 CN(C)c1ccccc1 N#Cc1ccccc1 NN CNN C1CN1 c1ccccc1N=Nc1ccccc1 CC=NC C=NN N=C(N)N NC(=N)C',
    mixed='NC=O CC(N)=O CNC(C)=O CN(C)C=O NC(N)=O NCC(=O)O CC(N)C(=O)O NCCO C1COCCN1 NO CON c1ccc(O)nc1 Nc1ccncc1 Nc1ccccc1O O=C1CCCN1 O=C1NC(=O)CC1 O=c1cc[nH]c(=O)[nH]1 Nc1cc[nH]c(=O)n1 Cc1c[nH]c(=O)[nH]c1=O Nc1ncnc2[nH]cnc12 OC=CC=O NC=CC=O CC(=O)Nc1ccccc1 NC(=O)c1ccccc1 O=C(O)CN N#CCO COCCN CC(=O)NCC(N)=O C=CC(N)=O N#CC=CN c1coc(n1)-c1ccccc1 OC(=O)c1ccccn1 NC(=O)c1cccnc1')
TEST = dict(
    peptide='CC(NC(C)=O)C(=O)NC(C)C(=O)NCC(=O)NC(C)C(=O)NC', caffeine='Cn1cnc2c1c(=O)n(C)c(=O)n2C', polyene='C=CC=CC=CC=CC=CC=CC=CC=CC=C', cyanine_like='NC=CC=CC=CC=CC=CC=O', sugar='OCC1OC(OC2C(CO)OC(O)C(O)C2O)C(O)C(O)C1O',
    alkane='CCCCCCC(C)CCCCC(CC)CCCCC', dye='O=C1C(=O)Nc2ccc(cc12)-c1ccc2[nH]c3ccccc3c2c1', oligopyrrole='c1cc([nH]c1)-c1ccc([nH]1)-c1ccc([nH]1)-c1ccc([nH]1)-c1ccco1', phenacene='c1ccc2c(c1)ccc1c2ccc2c1ccc1ccccc12', quinacridone='O=c1c2ccccc2[nH]c2cc3c(=O)c4ccccc4[nH]c3cc12',
    amide_aromatic='O=C(Nc1ccc(cc1)NC(=O)c1ccccc1)c1ccc(cc1)C(=O)N', azo='CN(C)c1ccc(cc1)N=Nc1ccc(cc1)C#N')


class _M:   # what lmo_relax.lewis_orbitals needs
    def __init__(s, sym): Z = {'H': 1, 'C': 4, 'N': 5, 'O': 6}; s.sym = sym; s.N = len(sym); s.Z = np.array([Z[a] for a in sym]); s.m = s.Z.sum() // 2; s.rc = np.array([dict(H=.31, C=.76, N=.71, O=.66)[a] for a in sym]); nb = [1 if a == 'H' else 4 for a in sym]; s.first = np.cumsum([0] + nb[:-1]); s.n = sum(nb)


def build(job):
    name, fam, smi = job
    from openbabel import pybel, openbabel
    openbabel.obErrorLog.SetOutputLevel(0); el = {1: 'H', 6: 'C', 7: 'N', 8: 'O'}
    try:
        p = pybel.readstring('smi', smi); p.make3D(forcefield='mmff94', steps=250); p.localopt(forcefield='mmff94', steps=250); sym = [el[a.atomicnum] for a in p.atoms]; x = np.array([a.coords for a in p.atoms]); return record(name, fam, smi, sym, x)
    except Exception as e: return name, None, repr(e)[:90]


def record(name, fam, smi, sym, x):
    """Lewis orbitals for given atoms: (name, molecule or None, reason)."""
    import lmo_relax as LR
    try:
        r = np.linalg.norm(x[:, None] - x[None], axis=-1) + 9 * np.eye(len(x)); M = _M(sym)
        if r.min() < 0.9: return name, None, f'atoms at {r.min():.2f} Å'
        c, typ, cen = LR.lewis_orbitals(M, x); full = np.zeros((4 * M.N, M.m))
        # second pi bond on an atom (triple bonds, C=C=O): lewis_orbitals gives both the same direction; turn the second one by 90 degrees about the bond
        npi = np.zeros(M.N, int); un = lambda v: v / np.linalg.norm(v)
        def normal(a):
            nb = [j for j in np.argsort(r[a]) if r[a, j] < 1.4 * (M.rc[a] + M.rc[j])]; d = [un(x[j] - x[a]) for j in nb] + [un(x[k] - x[j]) for j in nb for k in np.argsort(r[j]) if k != a and r[j, k] < 1.4 * (M.rc[j] + M.rc[k])] + [un(np.array([.31, .79, .52]))]
            return un(next(q for q in (np.cross(d[0], e) for e in d[1:]) if np.linalg.norm(q) > 0.2))
        for k in np.nonzero(typ == 'pi')[0]:
            i, j = cen[k][0], cen[k][-1]
            if i == j: continue
            ax = un(x[j] - x[i]); w = normal(i) if npi[i] <= npi[j] else normal(j); w = np.cross(ax, w) if max(npi[i], npi[j]) > 0 else w; w = un(w - ax * (ax @ w)); npi[[i, j]] += 1
            for a in (i, j): c[M.first[a] + 1:M.first[a] + 4, k] = w
        for a in range(M.N):
            f = M.first[a]; full[4 * a] = c[f]
            if sym[a] != 'H': full[4 * a + 1:4 * a + 4] = c[f + 1:f + 4][[1, 2, 0]]                  # x, y, z -> y, z, x
        return name, dict(name=name, fam=fam, smi=smi, z=np.array(['HCNO'.index(s) for s in sym]), x=x, lewis=full, home=np.array([[q[0], q[-1]] for q in cen])), ''
    except Exception as e: return name, None, repr(e)[:90]


if __name__ == '__main__':
    t0 = time.time(); jobs = [(s, f, s) for f, l in TRAIN.items() for s in l.split()] + [('test_' + k, 'test', s) for k, s in TEST.items()]
    with Pool(12) as p: res = p.map(build, jobs, chunksize=2)
    ok = [r[1] for r in res if r[1]]; [print('  dropped', n, why) for n, m, why in res if m is None]; np.savez_compressed(f'{ROOT}/molecules.npz', data=np.array(ok, dtype=object)); n = [len(m['z']) for m in ok if m['fam'] != 'test']
    print(f'{len(n)} training molecules, {min(n)}-{max(n)} atoms (mean {np.mean(n):.0f}); {sum(m["fam"] == "test" for m in ok)} test molecules, {[len(m["z"]) for m in ok if m["fam"] == "test"]} atoms; {time.time()-t0:.0f} s, {os.path.getsize(ROOT + "/molecules.npz")/1024:.0f} kB')
