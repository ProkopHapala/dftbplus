#!/usr/bin/env python3
"""Larger test geometries as XYZ in debug/omm_local/: a ribbon bent around its short axis (sigma/pi mixing everywhere) and a twisted stack of guanine-cytosine pairs."""
import numpy as np
from dftb_data import ROOT
OUT = ROOT + '/../'


def write(name, sym, x):
    d = np.linalg.norm(x[:, None] - x[None], axis=2) + 9 * np.eye(len(x)); print(name, len(sym), 'atoms, shortest distance %.2f Å' % d.min())
    open(f'{OUT}{name}.xyz', 'w').write(f'{len(sym)}\n{name}\n' + ''.join('%s %.6f %.6f %.6f\n' % (s, *r) for s, r in zip(sym, x)))


def bend(sym, x, radius):
    x = x - x.mean(0); w, V = np.linalg.eigh(x.T @ x); x = x @ V[:, ::-1]; a = x[:, 0] / radius; return sym, np.array([(radius + x[:, 2]) * np.sin(a), x[:, 1], (radius + x[:, 2]) * np.cos(a)]).T


def stack(path, n, rise=3.4, twist=36.):
    L = open(path).read().split('\n'); k = int(L[0]); r = [l.split() for l in L[2:2 + k]]; sym = [q[0] for q in r]; x = np.array([[float(v) for v in q[1:4]] for q in r])
    x -= x.mean(0); w, V = np.linalg.eigh(x.T @ x); x = x @ V[:, ::-1]; out = []
    for i in range(n): a = np.radians(twist * i); out.append(x @ np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]]) + [0, 0, rise * i])
    return sym * n, np.concatenate(out)


if __name__ == '__main__':
    d = ROOT + '/ribbon8_N/g0/'; write('bent8_N', *bend(open(d + 'species.txt').read().split(), np.load(d + 'x.npy'), 9.0))
    p = ROOT + '/../../../data/xyz/guanine-cytosine.xyz'; write('GC_stack7', *stack(p, 7)); write('GC_stack14', *stack(p, 14)); write('GC_stack28', *stack(p, 28))
