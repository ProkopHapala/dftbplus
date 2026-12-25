#!/usr/bin/env python3
"""Geometry relaxation with 1-2 electronic steps per geometry: do the errors build up? Orbitals are carried along (turned with their surroundings), never re-converged; supports stay those of the start. 'mixing': the history of the electronic steps is carried over the geometries too.
Every method follows its own forces (BFGS, 70 eV/Å^2, steps up to 0.1 Å). Reported: error at the geometry reached, and exact energy of the final geometry above the exactly relaxed one.
Run: python3 relax_test.py <model file> <config as in stencil.py> [geometry steps]"""
import re, sys, time
import numpy as np, torch
import torch_dftb as D, lo_torch as L, stencil as S
dev, f8 = 'cuda', torch.float64


class Repulsion:
    """Repulsive splines of the Slater-Koster files [eV, Å]."""
    def __init__(self):
        self.p = {}
        for i, a in enumerate(D.ELEMS):
            for j, b in enumerate(D.ELEMS):
                t = open(f'{D.SK_DIR}/{a}-{b}.skf').read().split('\n'); k = next(n for n, l in enumerate(t) if l.strip() == 'Spline'); n, rc = t[k + 1].split()[:2]; n = int(n); num = lambda l: [float(v) for v in re.split(r'[,\s]+', l.strip()) if v]
                rows = [num(l) for l in t[k + 3:k + 3 + n]]; self.p[i, j] = (num(t[k + 2]), np.array([r[0] for r in rows]), torch.tensor([r[2:6] + ([0., 0.] if len(r) < 8 else r[6:8]) for r in rows], dtype=f8, device=dev), float(rc))
    def __call__(self, z, x):
        N = len(z); i, j = np.triu_indices(N, 1); zi = z.cpu().numpy(); r = (x[i] - x[j]).norm(dim=-1) / D.BOHR; E = 0.0
        for a, b in {(zi[u], zi[v]) for u, v in zip(i, j)}:
            ex, x0, c, rc = self.p[a, b]; s = r[torch.tensor((zi[i] == a) & (zi[j] == b), device=dev)]; s = s[s < rc]
            if not len(s): continue
            k = np.searchsorted(x0, s.detach().cpu().numpy(), side='right') - 1; lo = torch.tensor(k < 0, device=dev); kk = torch.tensor(np.maximum(k, 0), device=dev); d = s - torch.tensor(x0, device=dev)[kk]; v = sum(c[kk, q] * d**q for q in range(6)); E = E + torch.where(lo, torch.exp(-ex[0] * s + ex[1]) + ex[2], v).sum()
        return E * D.HA


def relax(sk, rep, z, x0, C0, mask, occ, model, nel, steps, check=(), carry=False):
    """model None: exact. Returns final x and list of (step, own max force, energy error [meV/atom], force error)."""
    n = z.shape[1]; x, C = x0.clone(), C0; B = torch.eye(3 * n, dtype=f8, device=dev) / 70.0; fo = xo = None; log = []; hist = [[], []] if carry else None; I = torch.eye(3 * n, dtype=f8, device=dev)
    for it in range(steps + 1):
        b = D.Batch(sk, z, x)
        with torch.no_grad():
            if model is None: C, _ = b.exact()
            else:
                C = L.run(b, C, mask, occ, model, nel, exact=False, hist=hist, **S.SOLVER[1])[0][-1]
                if not torch.isfinite(C).all() or float(L.evaluate(b, C, occ)['r'].abs().max()) > 0.6: log.append((it, np.nan, np.nan, np.nan)); return None, log                # orbitals collapsed: a valid result, reported as FAILED
        y = x[0].detach().requires_grad_(True); Fr = -torch.autograd.grad(rep(z[0], y), y)[0]; F = L.forces(sk, z, x, C, occ)[0] + Fr; f = F.reshape(-1)
        if it in check: Cx, Ex = b.exact(); E = L.evaluate(b, C, occ, exact=True)['E']; log.append((it, float(F.norm(dim=1).max()), float(E - Ex) / n * 1e3, float((L.forces(sk, z, x, Cx, occ)[0] + Fr - F).pow(2).sum(1).mean().sqrt())))
        if it == steps or not torch.isfinite(f).all(): break
        if fo is not None:                                                                 # BFGS update of the inverse Hessian
            s, g = (x - xo).reshape(-1), fo - f; sg = s @ g
            if float(sg) > 1e-8: V = I - torch.outer(s, g) / sg; B = V @ B @ V.T + torch.outer(s, s) / sg
        d = (B @ f).reshape(1, n, 3); d = d * min(1.0, 0.1 / float(d.norm(dim=-1).max())); fo, xo = f, x; xn = x + d
        if model is not None:
            Q = L.local_rotation(x, xn, b.real, b.r)
            if hasattr(model, 'turn'): model.turn(b, C, occ, Q)                            # split step: remembers the residual left at this geometry
            C = L.rotate(C, Q); hist = [[L.rotate(q, Q) for q in h] for h in hist] if carry else None
        x = xn
    return x, log


if __name__ == '__main__':
    fn, cfg = sys.argv[1], dict(q.split('=') for q in sys.argv[2].split(',')); steps = int(sys.argv[3]) if len(sys.argv) > 3 else 40; g = lambda k, d=0: int(cfg.get(k, d)); sk = D.SKTables(dev, f8); base = L.Fitted14(S.TH, dev, f8); rep = Repulsion()
    M = S.Stencil(base, float(cfg.get('R', 4)), g('W', 32), g('L', 1), H=g('H'), P=g('P'), G=g('G'), F=g('F'), N=g('N', 1), B=g('B'), O=g('O')).to(dev).double(); M.load_state_dict(torch.load(f'{D.ROOT}/{fn}', map_location=dev)); mols = {m['name']: m for m in S.load_mols('test')}; rng = np.random.default_rng(11); check = [k for k in (0, 5, 10, 20, 40, 60) if k <= steps]; t0 = time.time()
    b1 = D.make_batch(sk, [mols['test_peptide']], dev, f8); y = b1.x[0].clone().requires_grad_(True); gr = torch.autograd.grad(rep(b1.z[0], y), y)[0]; e = torch.zeros_like(y); e[3, 1] = 1e-4; assert abs(float(rep(b1.z[0], y + e) - rep(b1.z[0], y - e)) / 2e-4 - float(gr[3, 1])) < 1e-4, 'repulsion gradient'
    for name in ('test_peptide', 'test_sugar', 'test_dye', 'test_cyanine_like', 'helicene'):
        m = mols.get(name) or D.load(name); b0 = D.make_batch(sk, [m], dev, f8, [L.deform(m['x'], 'random', 0.5, rng) + rng.normal(size=m['x'].shape) * 0.03]); Co, _ = b0.exact(); occ = torch.ones(1, Co.shape[2], dtype=f8, device=dev); C0 = L.localize(b0, Co, torch.tensor(m['lewis'], device=dev)[None], occ); mask = L.support(b0, C0, b0.hscc(b0.dq)[0], S.EPS, torch.tensor(m['home'], device=dev)[None]).repeat_interleave(4, 1).to(f8) * b0.ao[..., None]; C0 = C0 * mask
        full = lambda x: float(D.Batch(sk, b0.z, x).exact()[1]) + float(rep(b0.z[0], x[0])); xr, lg = relax(sk, rep, b0.z, b0.x, Co, mask, occ, None, 0, steps, check); Er = full(xr); print(f'{name}, {b0.N} atoms, start {(full(b0.x) - Er) / b0.N * 1e3:.1f} meV/atom above the relaxed energy; exact: largest force ' + ' '.join(f'{q[1]:.3f}' for q in lg), flush=True)
        for lab, mod, nel, carry in (('14 numbers, 1 step', base, 1, False), ('14 numbers, 1, mixing', base, 1, True), ('learned, 1 step', M, 1, False), ('learned, 1, mixing', M, 1, True), ('learned, 2 steps', M, 2, False), ('learned, 2, mixing', M, 2, True)):
            x, lg = relax(sk, rep, b0.z, b0.x, C0, mask, occ, mod, nel, steps, check, carry)
            if x is None: print(f'   {lab:22s} FAILED: orbitals collapsed at geometry {lg[-1][0]}; energy error before ' + ' '.join(f'{q[2]:.3f}' for q in lg[:-1]), flush=True); continue
            print(f'   {lab:22s} at geometry {"/".join(str(q[0]) for q in lg)}: energy error ' + ' '.join(f'{q[2]:.3f}' for q in lg) + ' | force error ' + ' '.join(f'{q[3]:.4f}' for q in lg) + f' | largest own force {lg[-1][1]:.3f} | final geometry {(full(x) - Er) / b0.N * 1e3:.3f} meV/atom above', flush=True)
    print(f'{time.time() - t0:.0f} s')
