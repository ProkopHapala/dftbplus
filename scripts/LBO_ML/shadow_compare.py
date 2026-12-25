#!/usr/bin/env python3
"""Shadow method (ShadowSolid, Rust + OpenCL) against localized orbitals (lmo_cl.py) on the SAME geometries (paths of step_size.py), same GPU, same exact reference (E39).
E39 was run with the orbital refresh of the molecule code switched off (it blew up; corrected since, see KMAX in gpu_shadow.cl).
Times: one whole geometry, electrons + H0, S + forces. Shadow includes reading results to the host, which it needs for its charges.
Run: python3 shadow_compare.py <molecule> <smooth|rough> <delta,...> [measured geometries]
Build first: cd rust_dftb; cargo test --release --test md_shadow --no-run"""
import glob, json, os, subprocess, sys, time
import numpy as np
from dftb_data import HA
from lmo_cl import LMO, context, molecule, rms, ELEMS, ROOT
from step_size import path
WARM = 20                                                               # the shadow method needs more geometries than ours to forget its start
RUST = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../rust_dftb')
TARGET = json.loads(subprocess.run(['cargo', 'metadata', '--format-version', '1', '--no-deps'], capture_output=True, text=True, cwd=RUST, check=True).stdout)['target_directory']   # may be shared between projects


def shadow(z, xs, cfg, tag):
    exe = max((f for f in glob.glob(TARGET + '/release/deps/md_shadow-*') if os.access(f, os.X_OK) and not f.endswith('.d')), key=os.path.getmtime); fn = f'{ROOT}/../shadow_{tag}.txt'
    with open(fn, 'w') as f: f.write(f'{len(z)} {len(xs)} {WARM}\n' + ' '.join(ELEMS[k] for k in z) + '\n'); np.savetxt(f, np.concatenate(xs), fmt='%.10f')
    if os.path.exists(fn + '.f'): os.replace(fn + '.f', fn + '.old')                       # never read the forces of an earlier run
    r = subprocess.run([exe, 'shadow_on_path', '--ignored', '--nocapture'], capture_output=True, text=True, cwd=RUST, env=dict(os.environ, SHADOW_PATH=os.path.abspath(fn), SHADOW_CFG=cfg)); l = [q[q.index('SHADOW settled'):] for q in r.stdout.split('\n') if 'SHADOW settled' in q]
    if not l: return None, np.nan, (r.stderr.strip().split('\n') or ['?'])[-3:]
    w = l[0].split(); return np.loadtxt(fn + '.f').reshape(len(xs), -1, 3) * HA, float(w[6]), ' '.join(w[7:])


if __name__ == '__main__':
    name, kind, deltas = sys.argv[1], sys.argv[2], [float(v) for v in sys.argv[3].split(',')]; ng = int(sys.argv[4]) if len(sys.argv) > 4 else 12; ctx, q = context(); m = molecule(name)
    for d in deltas:
        t0 = time.time(); xs = path(m['x'], kind, d, WARM + ng); s = LMO(ctx, q, m, xs); ref = []
        for x in xs[WARM:]: s.restart(x); ref.append(s.exact()[0])
        F0 = np.mean([rms(F) for F in ref]); print(f'{name}, {s.N} atoms, {kind}, step {d} Å, rms force {F0:.2f} eV/Å, gap {s.sn.gap:.2f} eV: mean (worst) force error [eV/Å], relative, median time per geometry', flush=True); say = lambda lab, e, ms, note='': print(f'   {lab:34s} ' + (f'{np.mean(e):.5f} ({max(e):.4f})  {np.mean(e) / F0 * 100:6.3f} %  {ms:7.2f} ms' if np.isfinite(e).all() else '  failed') + f'  {note}', flush=True)
        for n, five in ((1, True), (2, True), (3, True), (5, True)) if kind == 'smooth' else ((1, False), (2, False), (3, False), (5, False)):
            s.five = five; t = time.time()
            while time.time() - t < 1.5: s.restart(xs[0]); [s.estep() for _ in range(6)]; q.finish()   # GPU clock up
            e, ms = [], []
            for k, x in enumerate(xs[1:], 1):
                q.finish(); t = time.perf_counter(); s.move(x); [s.estep() for _ in range(n)]; s.eval_forces(); F = s.F(); ms.append((time.perf_counter() - t) * 1e3)
                if k >= WARM: e.append(rms(F - ref[k - WARM]))
            say(f'localized, {n} step' + 's' * (n > 1) + (', five frames' if five else ''), e, np.median(ms[WARM - 1:]))
        for cfg, lab in ((('2 4 0', 'shadow, crystal code, 2 inner'), ('3 4 0', 'shadow, crystal code, 3 inner')) + ((('mol', 'shadow, molecule code'),) if s.N < 110 else ()) if kind == 'smooth' else (('3 4 1', 'shadow, no history, 1 step'), ('3 4 2', 'shadow, no history, 2 steps'), ('3 4 3', 'shadow, no history, 3 steps'))):
            F, ms, note = shadow(m['z'], xs, cfg, f'{name}_{kind}_{d}_{cfg.replace(" ", "_")}'); say(lab, [np.nan] if F is None else [rms(a - b) for a, b in zip(F[WARM:], ref)], ms, note)
        print(f'   {time.time() - t0:.0f} s', flush=True)
