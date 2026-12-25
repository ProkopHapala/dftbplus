"""Limits of the first step: learned model against ideal linear steps (each orbital alone / coupled / final charges), 20 cases.
Run: python3 first_step_limit.py"""
import sys, time; sys.path.insert(0, '.')
import numpy as np, torch, torch_dftb as D, lo_torch as L, stencil as S, floor_test as F
dev, f8 = 'cuda', torch.float64; base = L.Fitted14(S.TH, dev, f8); sk = D.SKTables(dev, f8); M = S.Stencil(base, 4., 16, 0, 1, 0, 0, 1, 1).to(dev).double(); M.load_state_dict(torch.load(f'{D.ROOT}/stencil_R4_L0_H1_P1_W16_S1_lossE.pt', map_location=dev)); res = {}; rel = {}; neg = {}; t0 = time.time(); n = []
cs = sorted([c for c in S.test_cases() if not c['big'] and c['kind'] in ('random', 'noise')], key=lambda c: c['C'].shape[1])
for c in cs:
    if time.time() - t0 > 150: break
    n.append(c['name'] + ':' + c['kind']); b = D.Batch(sk, c['z'], c['x']); mask = c['mask'].to(f8); occ = torch.ones(1, c['C'].shape[2], dtype=f8, device=dev); C0 = c['C']; row = {}
    with torch.no_grad():
        Cx, _ = b.exact(); dqx = b.dq.clone(); row['full diagonalization, start charges'] = F.diag(b, L.evaluate(b, C0, occ, exact=True)['dq'])
        kw = S.SOLVER[1]
        for lab, mod in (('learned', M), ('ideal, each orbital alone', F.CoupledNewton(base, False)), ('ideal, orbitals coupled', F.CoupledNewton(base, True))):
            Cs, _ = L.run(b, C0, mask, occ, mod, 3, exact=False, **kw); rel.setdefault(lab, []).append(getattr(mod, 'rel', 0)); neg.setdefault(lab, []).append(getattr(mod, 'note', '')); mod.note = ''
            for k in (1, 2, 3): row[f'{lab}, {k}'] = Cs[k]
        h = b.hscc; b.hscc = lambda dq: h(dqx); Cs, _ = L.run(b, C0, mask, occ, F.CoupledNewton(base, True), 2, exact=False, **kw); b.hscc = h
        for k in (1, 2): row[f'ideal, coupled, final charges, {k}'] = Cs[k]
    with torch.no_grad():
        for k, C in row.items():
            if not torch.isfinite(C).all(): res.setdefault(k, []).append([np.nan] * 3); continue
            st = L.evaluate(b, C, occ, exact=True); res.setdefault(k, []).append([max(float(st['E'][0] - c['E'][0]) / b.N * 1e3, 1e-4), 0, float(st['r'].abs().max())])
    for k, C in row.items():
        if np.isfinite(res[k][-1][0]): res[k][-1][1] = float((L.forces(sk, b.z, b.x, C, occ) - c['F']).pow(2).sum(-1).mean().sqrt())
print( len(n), 'cases', round(time.time() - t0), 's')

print(' '.join(n))
for k, v in res.items():
    v = np.array(v); ok = np.isfinite(v).all(1) & (v[:, 0] < 1e4); g = np.exp(np.log(v[ok] + 1e-12).mean(0)) if ok.any() else [np.nan] * 3; print(f'{k:40s} {g[0]:7.4f} / {g[1]:.4f}  |1-O| {g[2]:.4f}' + (f'   FAILED in {(~ok).sum()} of {len(ok)}' if not ok.all() else ''))

for k in rel: print(k, 'worst linear residual %.1e' % max(rel[k]), 'negative curvature in', sum(bool(x) for x in neg[k]))
