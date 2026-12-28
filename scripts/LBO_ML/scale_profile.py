#!/usr/bin/env python3
"""Where does the time of ONE geometry go, and how does it grow with the number of atoms? Engine LMO2 (E44 - E46), smooth path 0.02 Å, one learned step. GPU time of every kernel from the profiling queue, sorted by purpose; whole geometry also with the clock (incl. reading the forces).
Run on an otherwise idle GPU: python3 scale_profile.py <system>:<eps> ...   systems: stack7, ribbon8x12"""
import atexit, os, signal, sys, time
import numpy as np, pyopencl as cl
from lmo_cl import LMO2, context
from step_size import path
from make_big import stack
from molecules import record
from molecules_rich import ribbon


def system(n):
    """stack<k>: k twisted guanine-cytosine pairs; ribbon<w>x<L>: armchair ribbon."""
    sym, x = stack('../../data/xyz/guanine-cytosine.xyz', int(n[5:])) if n[:5] == 'stack' else ribbon(*map(int, n[6:].split('x'))); _, m, why = record(n, 'big', n, list(sym), np.asarray(x, float)); assert m, why; return m


GROUP = {'H and S': ('hs_',), 'gamma, Coulomb potential': ('ol_gamma', 'os_potential'), 'forces, repulsion': ('force_gather', 'rep_eval'), 'products H C, S C': ('ol_apply', 'os_apply', 'os_atom_order'), 'small matrices, residual, density': ('os_', 'ol_project'), 'network': ('ol_atoms', 'ol_pair', 'ol_couple', 'ol_orbitals', 'ol_groups')}


def purpose(n): return next((g for g, p in GROUP.items() if n.startswith(p)), 'push, mixing, history')


def hold(sig):
    """Pauses (SIGSTOP) and continues our own GPU trainings during the measurement: process numbers in PAUSE."""
    for p in os.environ.get('PAUSE', '').split():
        try: os.kill(int(p), sig)
        except ProcessLookupError: pass


atexit.register(hold, signal.SIGCONT); ctx, q = context(); pq = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE); print(ctx.devices[0].name)
for a in sys.argv[1:]:
    name, eps = a.split(':'); m = system(name); xs = path(m['x'], 'smooth', .02, 24); s = LMO2(ctx, q, m, xs, eps=float(eps), push=(1., 0.)); hold(signal.SIGSTOP); time.sleep(1); t0 = time.time(); w = []
    T = []; WARM = 8                                                     # push=(1, 0) above is essential: with the default (0.3, 0.1) the overlap grows and the run ends in NaN
    def start(): s.prof = None; s.restart(xs[0]); s.estep(); s.eval_forces(); [(s.move(x), s.estep(), s.eval_forces()) for x in xs[1:WARM]]
    while time.time() - t0 < 2.0 or len(w) < 60:
        start()
        for x in xs[WARM:]: q.finish(); t = time.perf_counter(); s.move(x); s.estep(); s.eval_forces(); s.F(); w.append((time.perf_counter() - t) * 1e3)
    w = w[len(w) // 2:]; s.q = pq; t0 = time.time()
    while time.time() - t0 < 1.0 or len(T) < 30:
        start()
        for x in xs[WARM:]:
            s.prof = []; r = {}; s.move(x); i = len(s.prof); s.estep(); j = len(s.prof); s.eval_forces(); pq.finish(); ev = s.prof
            for k, (n, e) in enumerate(ev): key = ('move' if k < i else 'electrons' if k < j else 'forces', n); r[key] = r.get(key, 0) + (e.profile.end - e.profile.start) * 1e-3
            T.append((r, (ev[-1][1].profile.end - ev[0][1].profile.start) * 1e-3))
    med = {k: np.median([t[0].get(k, 0) for t in T]) for k in T[-1][0]}; tot = sum(med.values()); print(f'\n### {name} {s.N} atoms eps {eps}: clock {np.median(w):.2f} ms, kernels {tot:.0f} us, first to last {np.median([t[1] for t in T]):.0f} us, {len(ev)} launches; blocks of C {s.nx}, of S {s.nb}, pairs of orbital groups {s.no}'); g = {}; [g.__setitem__(purpose(k[1]), g.get(purpose(k[1]), 0) + v) for k, v in med.items()]; print('   ' + ' | '.join(f'{k} {v:.0f} us {100 * v / tot:.0f} %' for k, v in sorted(g.items(), key=lambda z: -z[1]))); print('   ' + ', '.join(f'{a[:1]}:{b} {v:.0f}' for (a, b), v in sorted(med.items(), key=lambda z: -z[1])), flush=True)
    hold(signal.SIGCONT); s.q = q; s.prof = None; r = s.get('Res', (s.nx, 16)); print(f'   check after the path: overlap {abs(s.get("r", (s.no, 16))).max():.4f}, largest residual block {np.sqrt((r**2).sum(1)).max():.3f} eV, largest force {np.abs(s.F()).max():.2f} eV/Å, charge sum {s.get("dq", (s.N,)).sum():.4f}', flush=True); assert np.isfinite(r).all()
