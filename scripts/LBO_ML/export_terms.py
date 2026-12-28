#!/usr/bin/env python3
"""Supports and term lists of lmo_terms.py as flat u32 files, to compare the lists built in Rust (test same_terms_as_numpy in rust_dftb/src/methods/sparse/lmo_lists.rs).
  python3 export_terms.py <system> ...      -> debug/lmo_terms/<system>/<array>.bin"""
import os, sys
import numpy as np
import lmo_terms as T
from lmo_cl import context
from dftb_data import ROOT

ctx, q = context()
for name in sys.argv[1:]:
    e, xs = T.engine(ctx, q, name, 'small', 2); d = os.path.abspath(f'{ROOT}/../../lmo_terms/{name}'); os.makedirs(d, exist_ok=True); I = e.lists([e.xl]); rp, ci = I['row'].astype(int), I['col'].astype(int); kx, ky, ko = e.kx, e.ky, e.ko
    P, _ = super(T.Terms, e).patterns(kx, ky, ko, rp, ci); L, _ = T.lists(P, kx, ky, ko, rp, ci, e.xl, [len(o) for o in e.gr])
    tg, lg = T.clusters(kx, (kx @ e.xl) / kx.sum(1)[:, None], 4, 1 << 30, np.ones(len(kx), int)); ta, la = T.clusters(kx.T, e.xl, 4, T.STAGE_MAX, ky.sum(0))      # as in lists()
    o = {**L, **{k: P[k] for k in ('xblk', 'yblk', 'oblk')}, 'hblk': np.array([np.repeat(np.arange(e.N), np.diff(rp)), ci]).T, 'row': rp, 'prs': I['prs'], 'prow': I['prow'], 'nog': np.array([len(g) for g in e.gr]), 'tg': tg, 'lg': lg, 'ta': ta, 'la': la}
    for k, v in o.items(): np.ascontiguousarray(v).astype(np.uint32).tofile(f'{d}/{k}.bin')
    print(f'{d}: {e.N} atoms, {len(o)} arrays, {sum(np.asarray(v).size for v in o.values()) * 4 / 2**20:.1f} MB', flush=True)
