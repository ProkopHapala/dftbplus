#!/usr/bin/env python3
"""Plots of how the time of one geometry grows with the number of atoms, for the localized-orbital engine (logs of rust_dftb/src/bin/lmo_bench.rs, run with RUST_DFTB_PROF=evt) and the shadow code (logs of the test shadow_on_path, once plain and once with RUST_DFTB_PROF=evt).
  python3 plot_scaling.py <directory of logs> [out=<directory of the pictures>]
Files read: lmo_ribbon_<atoms>.txt, lmo_stack_<atoms>.txt (old kernels, first series), old_ribbon_<atoms>.txt, terms_ribbon_<atoms>.txt, terms_stack_<atoms>.txt (lmo_bench flow=old and flow=terms, run back to back), shadow_<atoms>_plain.txt, shadow_<atoms>_prof.txt. Wall time is taken from the plain runs; profiling slows the shadow code, so only the SHARES of its stages are taken from the profiled run."""
import glob, os, re, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

INK, INK2, GRID = '#191919', '#666666', '#e7e7e7'
COL = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']      # categorical slots in fixed order (dataviz reference palette, light)
LMO = {'projections Cᵀ(HC), Cᵀ(SC)': ('os_project', 'ol_project2', 'ol_project_shift', 'ot_project', 'ot_project_a', 'ot_shift', 'ot_shift_add'), 'C × small matrix': ('ol_mix', 'os_right', 'os_residual', 'os_charge_blocks', 'ol_apply', 'ot_push', 'ot_right', 'ot_right_charge', 'ot_residual', 'ot_mix_res', 'ot_step', 'nt_apply', 'nt_push'), 'pair products, density': ('os_multiply', 'os_density', 'ot_multiply', 'ot_density_one', 'nt_first_order'),
       'H C, S C': ('ol_apply2', 'os_apply', 'ot_rows', 'ot_rows2', 'ot_apply', 'ot_apply2'), 'network': ('ol_atoms', 'ol_pairs', 'ol_couple', 'ol_pair_blocks', 'ol_groups', 'ol_orbitals', 'ot_groups', 'nt_atoms', 'nt_atoms_wide', 'nt_pairs', 'nt_pairs_wide', 'nt_couple', 'nt_groups'), 'Coulomb': ('ol_gamma', 'ol_gamma_force', 'os_potential', 'ol_charge_next', 'nt_charge_sum') + tuple(f'nt_{k}{b}' for k in ('potential', 'coulomb') for b in ('', 1, 2, 4))}      # the same parts in the old flow (os_, ol_), with term lists (ot_) and with the second round of kernels (nt_)
SHA = {'dense products': ('CtHC, CtSC', 'HC - SC L', 'C M, C L'), 'sparse products': ('sparse P x', 'sparse H,S x C', 'sparse H,S x X', 'K, W on pattern'), 'H0, S, potential, forces': ('H0, S, V', 'forces', 'H of charges', 'charges')}


def lmo(fn):
    t = open(fn).read(); m = re.search(r'smooth ([\d.]+) \(([\d.]+) - ([\d.]+), (\d+) geometries', t); assert m, fn; k = {}
    for name, us in re.findall(r'^\s+(\S+)\s+x\d+\s+([\d.]+) us', t, re.M):
        if name[0] != '(': k[name] = float(us) * 1e-3
    assert k, f'{fn}: no kernel profile (run with RUST_DFTB_PROF=evt)'; g = {a: sum(v for n, v in k.items() if n in ps) for a, ps in LMO.items()}
    g['other'] = sum(k.values()) - sum(g.values()); s = re.search(r'cold start ([\d.]+)\n', t); r = re.search(r'(\d+) rebuilds of the supports that took ([\d.]+) s', t); a = re.search(r'all ([\d.]+) =', t)
    return dict(n=int(re.search(r'(\d+) atoms', t)[1]), wall=float(m[1]), lo=float(m[2]), hi=float(m[3]), parts=g, kernels=sum(k.values()), setup=float(a[1]), cold=float(s[1]), rebuild=float(r[2]) / int(r[1]))


def shadow(plain, prof):
    t = open(plain).read(); m = re.search(r'SHADOW settled \d+ ms ([\d.]+) median ([\d.]+)', t); assert m, plain; d = dict(n=int(re.search(r'_(\d+)_plain', plain)[1]), lo=float(m[1]), wall=float(m[2]), run=float(re.search(r'([\d.]+) s wall', t)[1]), ok='FAILED' not in t)
    if os.path.exists(prof):
        k = {a.strip(): float(b) for a, b in re.findall(r'^\[prof\]\s{3}(.+?)\s+[\d.]+\s+([\d.]+)\s+\d+\s', open(prof).read(), re.M) if a.strip() != 'read'}; tot = sum(k.values()); g = {a: sum(k.get(p, 0) for p in ps) for a, ps in SHA.items()}; g['other'] = tot - sum(g.values()); d['parts'] = {a: v / tot * d['wall'] for a, v in g.items()}
    return d


def axes(ax, xl, yl, title):
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel(xl, color=INK2); ax.set_ylabel(yl, color=INK2); ax.set_title(title, loc='left', color=INK, fontsize=11, fontweight='bold'); ax.grid(True, which='major', color=GRID, lw=0.8); ax.grid(False, which='minor'); ax.set_axisbelow(True)
    [s.set_visible(False) for s in ax.spines.values()]; ax.tick_params(colors=INK2, length=0); ax.set_xticks([250, 500, 1000, 2000, 4000, 8000]); ax.set_xticklabels(['250', '500', '1k', '2k', '4k', '8k']); ax.minorticks_off()


def line(ax, x, y, c, label, ls='-', dy=0.0, mark=True):
    ax.plot(x, y, ls, color=c, lw=2, marker='o' if mark else None, ms=6, mec='white', mew=1.2, zorder=3); ax.annotate(label, (x[-1], y[-1]), xytext=(7, dy), textcoords='offset points', color=INK, fontsize=9, va='center')


def fit(x, y): p = np.polyfit(np.log(x), np.log(y), 1); return p[0], np.exp(p[1])


def spread(ax, ys, at, floor=1.13):
    """Label offsets [points] so that labels at the right end do not overlap: sorted by value, pushed apart."""
    o = np.argsort(ys); pos = np.log(np.array(ys)[o]);
    for i in range(1, len(pos)): pos[i] = max(pos[i], pos[i - 1] + np.log(floor))
    d = np.zeros(len(ys)); h = ax.get_window_extent().height / np.log(ax.get_ylim()[1] / ax.get_ylim()[0]) * 72 / ax.figure.dpi; d[o] = (pos - np.log(np.array(ys)[o])) * h; return d


if __name__ == '__main__':
    src = sys.argv[1]; out = next((a[4:] for a in sys.argv[2:] if a.startswith('out=')), src); os.makedirs(out, exist_ok=True); plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans', 'savefig.dpi': 160, 'figure.facecolor': 'white'})
    R = sorted((lmo(f) for f in glob.glob(f'{src}/lmo_ribbon_*.txt')), key=lambda d: d['n']); K = sorted((lmo(f) for f in glob.glob(f'{src}/lmo_stack_*.txt')), key=lambda d: d['n']); S = sorted((shadow(f, f.replace('_plain', '_prof')) for f in glob.glob(f'{src}/shadow_*_plain.txt')), key=lambda d: d['n'])
    T, O, TK = (sorted((lmo(f) for f in glob.glob(f'{src}/{p}_*.txt')), key=lambda d: d['n']) for p in ('terms_ribbon', 'old_ribbon', 'terms_stack')); tn = np.array([d['n'] for d in T]); tw = np.array([d['wall'] for d in T]); N, NK = (sorted((lmo(f) for f in glob.glob(f'{src}/{p}_*.txt')), key=lambda d: d['n']) for p in ('net_ribbon', 'net_stack')); best = {**{d['n']: d['wall'] for d in R}, **{d['n']: d['wall'] for d in T}, **{d['n']: d['wall'] for d in N}}   # fastest learned step measured at each size (later flows are faster)
    n = np.array([d['n'] for d in R]); w = np.array([d['wall'] for d in R]); sn =np.array([d['n'] for d in S]); sw = np.array([d['wall'] for d in S])

    # 1. whole geometry: both methods
    fig, ax = plt.subplots(figsize=(8.2, 5.4)); axes(ax, 'atoms', 'wall time per geometry [ms]', 'Time of one geometry: learned step against shadow code'); big = sn >= 700; p, a = fit(sn[big], sw[big]); xe = np.array([sn[-1], 4000, 8000, 10234]); pl, al = fit(n[n >= 3000], w[n >= 3000])
    ax.plot(xe, a * xe ** p, '--', color=COL[1], lw=2, zorder=2); ax.fill_between(sn, [d['lo'] for d in S], sw, color=COL[1], alpha=0.18, lw=0)
    line(ax, sn, sw, COL[1], ''); ax.annotate(f'shadow, ribbon\nmeasured to {sn[-1]} atoms', (sn[-1], sw[-1]), xytext=(-8, 12), textcoords='offset points', ha='right', color=INK, fontsize=9); ax.annotate(f'shadow extrapolated ~N^{p:.1f}\n(not measured: 4k atoms need\nabout 25 GB of host memory)', (xe[2], a * xe[2] ** p), xytext=(12, -4), textcoords='offset points', ha='left', va='top', color=INK2, fontsize=9)
    L1 = [(n, w, COL[0], f'learned step, old kernels: ribbon  ~N^{pl:.1f}')]
    if K: L1.append((np.array([d['n'] for d in K]), np.array([d['wall'] for d in K]), COL[2], 'old kernels: stack of base pairs'))
    if T: L1.append((tn, tw, COL[3], f'term lists: ribbon  ~N^{fit(tn[tn >= 3000], tw[tn >= 3000])[0]:.1f}'))
    if TK and not N: L1.append((np.array([d['n'] for d in TK]), np.array([d['wall'] for d in TK]), COL[4], 'term lists: stack'))
    if N: x = np.array([d['n'] for d in N]); y = np.array([d['wall'] for d in N]); L1.append((x, y, COL[5], f'all new kernels: ribbon  ~N^{fit(x[x >= 3000], y[x >= 3000])[0]:.1f}'))
    if NK: L1.append((np.array([d['n'] for d in NK]), np.array([d['wall'] for d in NK]), COL[6], 'all new kernels: stack'))
    ax.set_xlim(300, 70000); ax.set_ylim(0.6, 6000); fig.canvas.draw(); dy = spread(ax, [y[-1] for _, y, _, _ in L1], 0, floor=1.3)
    for (x, y, c, l), d in zip(L1, dy): line(ax, x, y, c, l, dy=d)
    bn = np.array(sorted(best)); bw = np.array([best[i] for i in bn]); bt = bn >= (tn[0] if T else 0)                                      # ratios: shadow against the fastest learned step
    for d in S:
        if d['n'] in best: ax.annotate(f"{d['wall'] / best[d['n']]:.1f}x", (d['n'], np.sqrt(d['wall'] * best[d['n']])), ha='center', color=INK2, fontsize=9)
    for x in (4000, 8000): y = np.interp(np.log(x), np.log(bn[bt]), np.log(bw[bt])); ax.annotate(f'~{a * x ** p / np.exp(y):.0f}x', (x, np.sqrt(a * x ** p * np.exp(y))), ha='center', color=INK2, fontsize=9, style='italic')
    fig.text(0.01, 0.01, 'RTX 3090, single precision, smooth path 0.02 Å per geometry, Rust harness. Band: fastest to median geometry.\nRatios: shadow against the fastest learned step measured at that size; italic ones use the extrapolation.', color=INK2, fontsize=7.5); fig.tight_layout(rect=(0, 0.055, 1, 1)); fig.savefig(f'{out}/scaling_total.png'); plt.close(fig)

    # 2. parts of the learned step: absolute and per atom
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 5.6)); names = list(R[0]['parts']); axes(a1, 'atoms', 'device time per geometry [ms]', 'Learned step on ribbons: device time of each part'); axes(a2, 'atoms', 'device time per atom [µs]', 'The same per atom: a flat line is linear scaling')
    for ax, per in ((a1, False), (a2, True)):
        Y = [np.array([d['parts'][k] for d in R]) * (1e3 / n if per else 1) for k in names]; ax.set_xlim(300, 60000); ax.set_ylim(min(y.min() for y in Y) * 0.7, max(y.max() for y in Y) * 1.6); fig.canvas.draw(); dy = spread(ax, [y[-1] for y in Y], n[-1])
        for i, k in enumerate(names): e = fit(n[n >= 1500], Y[i][n >= 1500] * (n[n >= 1500] / 1e3 if per else 1))[0]; line(ax, n, Y[i], COL[i], f'{k}  ~N^{e:.1f}', dy=dy[i])
    fig.text(0.01, 0.01, 'Exponents: fit from 1 530 atoms up. The work of every part except Coulomb grows linearly with the atoms. Coulomb work grows as N² but is still small. Projections: time grows faster than work.', color=INK2, fontsize=8); fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f'{out}/scaling_lmo_parts.png'); plt.close(fig)

    # 2b. the flow with term lists: its parts, and the gain of each part against the old kernels of the run made right before it
    for F, tag, name, note in [x for x in ((T, 'terms', 'term lists', 'Network and Coulomb kernels are the old ones in this flow.'), (N, 'net', 'all new kernels', 'Term lists for the orbital products, new network, Coulomb, assembly and force kernels.')) if x[0] and O]:
        fn = np.array([d['n'] for d in F]); assert [d['n'] for d in O] == list(fn), f'old_ribbon_* and {tag}_ribbon_* must cover the same sizes'; fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 5.6)); names = list(F[0]['parts']); axes(a1, 'atoms', 'device time per geometry [ms]', f'Learned step with {name}: device time of each part'); axes(a2, 'atoms', f'time with old kernels / time with {name}', 'Gain of each part against the old kernels')
        Y = [np.array([d['parts'][k] for d in F]) for k in names]; G = [np.array([d['parts'][k] for d in O]) / y for k, y in zip(names, Y)]; G.append(np.array([d['kernels'] for d in O]) / np.array([d['kernels'] for d in F]))
        a1.set_xlim(600, 60000); a1.set_ylim(min(y.min() for y in Y) * 0.7, max(y.max() for y in Y) * 1.6); a2.set_xlim(600, 60000); a2.set_ylim(0.7, max(9, max(g.max() for g in G) * 1.3)); a2.set_yticks([1, 2, 3, 4, 6, 8, 12, 16]); a2.set_yticklabels(['1', '2', '3', '4', '6', '8', '12', '16']); a2.minorticks_off(); fig.canvas.draw(); dy = spread(a1, [y[-1] for y in Y], 0, floor=1.19); dg = spread(a2, [g[-1] for g in G], 0, floor=1.09)
        for i, k in enumerate(names): line(a1, fn, Y[i], COL[i], f'{k}  ~N^{fit(fn[fn >= 1500], Y[i][fn >= 1500])[0]:.1f}', dy=dy[i]); line(a2, fn, G[i], COL[i], k, dy=dg[i])
        a2.plot(fn, G[-1], '-', color=INK, lw=2.5, zorder=4); a2.annotate('whole geometry', (fn[-1], G[-1][-1]), xytext=(7, dg[-1]), textcoords='offset points', color=INK, fontsize=9, va='center', fontweight='bold')
        fig.text(0.01, 0.01, 'Rust engine, ribbons, flows run back to back. ' + note, color=INK2, fontsize=8); fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f'{out}/scaling_{tag}_parts.png'); plt.close(fig)

    # 3. parts of the shadow code
    P = [d for d in S if 'parts' in d]
    if len(P) > 1:
        fig, ax = plt.subplots(figsize=(8.2, 5.4)); axes(ax, 'atoms', 'time per geometry [ms]', 'Shadow code on ribbons: time of each part'); x = np.array([d['n'] for d in P]); names = list(P[0]['parts']); Y = [np.array([d['parts'][k] for d in P]) for k in names]; ax.set_xlim(300, 6000); ax.set_ylim(min(y.min() for y in Y) * 0.7, max(y.max() for y in Y) * 1.8); fig.canvas.draw(); dy = spread(ax, [y[-1] for y in Y], x[-1])
        for i, k in enumerate(names): line(ax, x, Y[i], COL[i], f'{k}  ~N^{fit(x[-3:], Y[i][-3:])[0]:.1f}', dy=dy[i])
        fig.text(0.01, 0.01, 'Shares of the stages from a profiled run, scaled to the wall time of a run without profiling. Exponents: fit of the last three sizes.', color=INK2, fontsize=7.5); fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f'{out}/scaling_shadow_parts.png'); plt.close(fig)

    # 4. setup, once per system
    fig, ax = plt.subplots(figsize=(8.2, 5.4)); axes(ax, 'atoms', 'time [s]', 'Cost outside the geometry loop'); ax.set_xlim(300, 90000); ax.set_ylim(1e-3, 2000); y = sn * 0 + [d['run'] for d in S]
    line(ax, sn, y, COL[1], f'shadow: whole run of 30 - 200 geometries\n(mostly the first diagonalization, one core)  ~N^{fit(sn[-3:], y[-3:])[0]:.1f}')
    L4 = [(n, np.array([d['setup'] for d in R]), COL[0], 'whole setup (mostly cold start), first version', '-'), (n, np.array([d['rebuild'] for d in R]), COL[2], 'one rebuild of lists and supports, first version', '-')]
    F = N or T; fn = np.array([d['n'] for d in F]); fl = 'all new kernels' if N else 'term lists'                                         # setup and rebuild are the same in both new flows
    if F: L4 += [(fn, np.array([d['setup'] for d in F]), COL[3], f'whole setup, {fl}', '-'), (fn, np.array([d['rebuild'] for d in F]), COL[4], f'one rebuild, {fl}', '-'), (fn, np.array([d['wall'] for d in F]) * 1e-3, INK2, f'for scale: one geometry, {fl}', ':')]
    else: L4.append((n, w * 1e-3, INK2, 'for scale: one geometry', ':'))
    fig.canvas.draw(); dy = spread(ax, [y[-1] for _, y, _, _, _ in L4], 0, floor=1.75)
    for (x, y, c, l, ls), d in zip(L4, dy): line(ax, x, y, c, l + f'  ~N^{fit(x[-3:], y[-3:])[0]:.1f}', ls=ls, dy=d)
    fig.text(0.01, 0.01, 'Rust harness, host work on 2 threads (shadow: 1). Rebuilds are those of the cold start.\nA rebuild is needed when atoms move further than the skin of the lists.', color=INK2, fontsize=7.5); fig.tight_layout(rect=(0, 0.055, 1, 1)); fig.savefig(f'{out}/scaling_setup.png'); plt.close(fig)

    print('atoms   learned step: wall, kernels [ms] | parts [ms]'); [print(f"{d['n']:6d}  {d['wall']:7.2f} {d['kernels']:7.2f} | " + '  '.join(f'{k.split(",")[0][:14]} {v:.2f}' for k, v in d['parts'].items())) for d in R]
    if T and O: print('atoms   term lists: wall, kernels [ms], gain of the kernels against the old flow, rebuild [ms] | parts [ms]'); [print(f"{d['n']:6d}  {d['wall']:7.2f} {d['kernels']:7.2f} {o['kernels'] / d['kernels']:5.2f} {d['rebuild'] * 1e3:7.1f} | " + '  '.join(f'{k.split(",")[0][:14]} {v:.2f}' for k, v in d['parts'].items())) for d, o in zip(T, O)]
    if N and O: print('atoms   all new kernels: wall, kernels [ms], gain of the kernels against the old flow, rebuild [ms] | parts [ms]'); [print(f"{d['n']:6d}  {d['wall']:7.2f} {d['kernels']:7.2f} {o['kernels'] / d['kernels']:5.2f} {d['rebuild'] * 1e3:7.1f} | " + '  '.join(f'{k.split(",")[0][:14]} {v:.2f}' for k, v in d['parts'].items())) for d, o in zip(N, O)]
    print('atoms   shadow / fastest learned step: ' + '  '.join(f"{d['n']}: {d['wall'] / best[d['n']]:.1f}x" for d in S if d['n'] in best))
    print('atoms   shadow: fastest, median [ms], whole run [s]'); [print(f"{d['n']:6d}  {d['lo']:7.2f} {d['wall']:7.2f} {d['run']:7.1f} {'' if d['ok'] else 'stopped with an error before the end of the path'}") for d in S]; print(f'shadow fit above 700 atoms: N^{p:.2f}; pictures in {out}')
