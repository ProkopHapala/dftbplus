#!/usr/bin/env python3
"""Orbitals carried along a path with ONE screened learned step per geometry (E27-E29; second review §4-8).
md:   NVE molecular dynamics, 300 K, 0.5 fs. The TRUE energy (kinetic + exact DFTB) must stay constant; its change is the work of the force errors (artificial heating or cooling).
loop: a coordinate is driven forward and back to the same geometry; work of the force error over the closed path, for fixed and adaptive supports, scalar and bond-graph screening.
Extrapolation: C = C_n + beta (C_n - C_(n-1)), both turned into the new geometry; k0, k1, k2: always-stable predictor-corrector (Kolafa 2004) with damped correction omega = (k+2)/(2k+3); p: only the part that changes the density.  Adaptive supports: remove an atom below EPS/3 (2 C^2 k), add one above EPS from the residual outside the support (2 R M R).
Run: python3 dynamics.py md <molecule> <steps> [variant ...] | loop <molecule> <points>"""
import os, sys, time
import numpy as np, torch
import torch_dftb as D, lo_torch as L, stencil as S
from stability_test import load
from screen_test import Screen
from screen_cheap import MODEL
from relax_test import relax, Repulsion
dev, f8 = 'cuda', torch.float64; KW = S.SOLVER[1]; MASS = torch.tensor([1.008, 12.011, 14.007, 15.999], dtype=f8, device=dev); ACC = 9.64853e-3; KB = 8.617333e-5     # eV/Å/amu -> Å/fs^2


class Carry:
    """Electronic state carried along a path. nel steps per geometry (mixing inside a geometry only), beta extrapolation, adapt supports."""
    def __init__(self, sk, rep, z, x, C, mask, home, model, base, nel=1, beta=0.0, adapt=False, inv='carry', aspc=None, omega=1.0, phys=False, xl=False, gauge=0.0, order=None, align=False, depth=2, coef=None, check=False):
        self.sk, self.rep, self.z, self.x, self.C, self.mask, self.home, self.model, self.base, self.nel, self.beta, self.adapt = sk, rep, z, x, C, mask, home, model, base, nel, beta, adapt; self.b = D.Batch(sk, z, x); self.occ = torch.ones(1, C.shape[2], dtype=f8, device=dev); self.old = None; self.changes = 0; self.gauge = gauge; self.ref = C; self.align = align; self.depth = depth; self.check = check; self.xs = [x]; self.skipped = 0; self.coef = coef if coef is not None else (1.,) if order == 0 else (2., -1.) if order == 1 else (3., -3., 1.) if order == 2 else {None: (1 + beta, -beta), 0: (2., -1.), 1: (2.5, -2., 0.5), 2: (2.8, -2.8, 1.2, -0.2)}[aspc]; self.omega = omega if aspc is None else (aspc + 2) / (2 * aspc + 3); self.phys = phys; self.hist = []; self.xl = xl; self.aux = [C] * 6 if xl else None; self.kw = dict(KW, zexact=L.CarriedInverse() if inv == 'carry' else inv); self.lmin, self.lmax, self.defect = [], [], []
    def move(self, xn):
        Q = L.local_rotation(self.x, xn, self.b.real, self.b.r); self.hist = [L.rotate(h, Q) for h in [self.C] + self.hist][:len(self.coef)]; h = self.hist; C = h[0]; 
        if self.align and len(h) > 1:                                      # older orbitals expressed by the newest ones: P_old S C, P_old = C_old Z_old C_old^t (as in CP2K); mixing among occupied orbitals drops out of the extrapolation. S = overlap of the newest geometry reached; old orbitals are already turned into it
            S = self.b.S; new = self.C; al = lambda o: o @ (torch.linalg.inv(o.mT @ S @ o) @ (o.mT @ S @ new)); old = self.raw[:len(self.coef) - 1]; self.hist = h = [C] + [L.rotate(al(o), Q) for o in old]; self.raw = [C] + [L.rotate(o, Q) for o in old]
        elif self.align: self.raw = [C]
        good = len(h) >= len(self.coef)
        if self.check and good:                                            # the same weights applied to the POSITIONS must predict the new geometry at least twice as well as the last geometry does; otherwise the motion is not smooth and the history is not used
            good = float((xn - sum(c * p for c, p in zip(self.coef, self.xs))).norm()) < 0.5 * float((xn - self.xs[0]).norm()); self.skipped += not good
        self.xs = [xn] + self.xs[:len(self.coef) - 1]; C0 = C if not good else sum(c * q for c, q in zip(self.coef, h)); self.x = xn;
        if self.xl:                                                        # separate auxiliary orbitals, pulled towards the corrected ones (Niklasson, K = 5), as in the shadow MD of this project
            h = self.aux = [L.rotate(q, Q) for q in self.aux]; C0 = 2 * h[0] - h[1] + 1.82 * (C - h[0]) + 0.018 * (-6 * h[0] + 14 * h[1] - 8 * h[2] - 3 * h[3] + 4 * h[4] - h[5]); self.aux = [C0 * self.mask] + h[:5]
        b = self.b = D.Batch(self.sk, self.z, xn)
        with torch.no_grad():
            if hasattr(self.model, 'key'): self.model.key = None
            if self.phys and self.kw['zexact'].Z is not None: dC = C0 - C; C0 = C + dC - float(self.phys) * (C @ (self.kw['zexact'].Z @ (C.mT @ (b.S @ dC))))          # phys = 1: extrapolate only what changes the density; 0.1: weak damping of the mixing among occupied orbitals (third review)
            self.ref = L.rotate(self.ref, Q)
            if self.gauge:                                                 # orbitals tied to turned reference orbitals: occupied space unchanged, C -> C Z (Ct S ref), then cut to the supports. Without it nothing holds the mixing among occupied orbitals
                C0 = C0 * self.mask; SC = b.S @ C0; C0 = C0 + self.gauge * (C0 @ (torch.linalg.inv(C0.mT @ SC) @ (SC.mT @ self.ref)) - C0)
            C0 = C0 * self.mask; self.C = L.run(b, C0, self.mask, self.occ, self.model, self.nel, exact=False, depth=self.depth, **self.kw)[0][-1]
            if self.omega != 1: self.C = C0 + self.omega * (self.C - C0)
            if self.adapt: self.reselect()
        return self
    def reselect(self):
        b, C = self.b, self.C; st = L.evaluate(b, C, self.occ, exact=self.kw['zexact']); R = st['Res'] @ st['Z']; k = (torch.diagonal(st['H'], dim1=1, dim2=2)[..., None] - st['e'][:, None]).clamp(min=2.0); M0 = -self.base(b, C, dict(e=st['e'], Res=torch.ones_like(C)), self.mask); on = self.mask[:, ::4] > 0
        keep = b.atoms(2 * k * C**2) > S.EPS / 3; add = b.atoms(2 * M0 * R**2 * b.ao[..., None]) > S.EPS; new = torch.where(on, keep, add)
        for j in (0, 1): new.scatter_(1, self.home[:, None, :, j], True)
        self.changes += int((new != on).sum()); self.mask = new.repeat_interleave(4, 1).to(f8) * b.ao[..., None]; self.C = C * self.mask
    def alive(self):
        if not torch.isfinite(self.C).all(): return False
        O = self.C[0].T @ self.b.S[0] @ self.C[0]; w = torch.linalg.eigvalsh(O); I = torch.eye(len(O), dtype=f8, device=dev); r = I - O; self.lmin.append(float(w[0])); Z = self.kw['zexact'].Z[0] if callable(self.kw['zexact']) else None; self.lmax.append(float(w[-1])); self.defect.append(float(torch.linalg.matrix_norm(torch.linalg.matrix_power(r, 6) if Z is None else I - O @ Z, 2))); return self.lmin[-1] > 0.05 and float(w[-1]) < 2.5
    def forces(self): y = self.x[0].detach().requires_grad_(True); return L.forces(self.sk, self.z, self.x, self.C, self.occ)[0] - torch.autograd.grad(self.rep(self.z[0], y), y)[0]
    def exact(self, F=False):
        b = D.Batch(self.sk, self.z, self.x); Cx, Ex = b.exact(); E = float(Ex) + float(self.rep(self.z[0], self.x[0]))
        if not F: return E
        y = self.x[0].detach().requires_grad_(True); return E, L.forces(self.sk, self.z, self.x, Cx, self.occ)[0] - torch.autograd.grad(self.rep(self.z[0], y), y)[0]


def system(sk, name, x=None):
    m = {q['name']: q for q in S.load_mols('test')}.get(name) or D.load(name); b0 = D.make_batch(sk, [m], dev, f8, [m['x'] if x is None else x]); Co, _ = b0.exact(); occ = torch.ones(1, Co.shape[2], dtype=f8, device=dev); C0 = L.localize(b0, Co, torch.tensor(m['lewis'], device=dev)[None], occ); home = torch.tensor(m['home'], device=dev)[None]; mask = L.support(b0, C0, b0.hscc(b0.dq)[0], S.EPS, home).repeat_interleave(4, 1).to(f8) * b0.ao[..., None]; return m, b0, C0 * mask, mask, home, occ


def md(sk, rep, base, M, name, steps, sel):
    fn = f'{D.ROOT}/relaxed_{name}.npy'
    if not os.path.exists(fn): m, b0, C, mask, home, occ = system(sk, name); x, _ = relax(sk, rep, b0.z, b0.x, b0.exact()[0], mask, occ, None, 0, 25); np.save(fn, x[0].cpu().numpy())
    m, b0, C0, mask, home, occ = system(sk, name, np.load(fn)); ms = MASS[b0.z[0]][:, None]; g = torch.Generator(dev).manual_seed(4); v0 = torch.randn(b0.N, 3, dtype=f8, device=dev, generator=g) * (KB * 600 * ACC / ms).sqrt(); v0 = v0 - (ms * v0).sum(0) / ms.sum(); dt, nc = 0.5, max(steps // 8, 1)          # 600 K at a minimum: about 300 K after equipartition
    SC = Screen(M, 'scalar', 0.341); V = {**{f'k{k}{p}{a}': dict(model=SC, aspc=k, phys=bool(p), adapt=bool(a)) for k in (0, 1, 2) for p in ('', 'p') for a in ('', 'a')}, 'none': dict(model=M), 'b0': dict(model=Screen(M, 'scalar', 0.341)), 'old': dict(model=Screen(M, 'scalar', 0.341), inv='newton'), 'b0.25': dict(model=Screen(M, 'scalar', 0.341), beta=0.25), 'two': dict(model=Screen(M, 'scalar', 0.341), nel=2), 'b0.5': dict(model=Screen(M, 'scalar', 0.341), beta=0.5), 'b1': dict(model=Screen(M, 'scalar', 0.341), beta=1.0), 'b0a': dict(model=Screen(M, 'scalar', 0.341), adapt=True), 'b0.5a': dict(model=Screen(M, 'scalar', 0.341), beta=0.5, adapt=True), 'b1a': dict(model=Screen(M, 'scalar', 0.341), beta=1.0, adapt=True), 'ref': dict(model=Screen(M, 'scalar', 0.341), nel=5), 'refa': dict(model=Screen(M, 'scalar', 0.341), nel=5, adapt=True), '14': dict(model=Screen(base, 'scalar', 0.341)), '14b1': dict(model=Screen(base, 'scalar', 0.341), beta=1.0)}
    AL = dict(model=SC, align=True, inv=True); V.update({'xe1': dict(model=SC, order=1, inv=True), 'e0x': dict(model=SC, inv=True), 'e1al': dict(AL, order=1), 'e2al': dict(AL, order=2), 'b0.5al': dict(AL, beta=0.5), 'k0al': dict(AL, aspc=0), 'k1al': dict(AL, aspc=1), 'e1al2': dict(AL, order=1, nel=2, depth=0), 'e2al2': dict(AL, order=2, nel=2, depth=0), 'k1al2': dict(AL, aspc=1, nel=2, depth=0), **{f'{o}{n}g{w}': dict(model=SC, **a, gauge=w) for w in (1.0, 0.3) for n in ('',) for o, a in (('e0', dict(order=0)), ('e1', dict(order=1)), ('e2', dict(order=2)), ('xl', dict(xl=True)), ('b0.5', dict(beta=0.5)))}, 'xl': dict(model=SC, xl=True), 'xl2': dict(model=SC, xl=True, nel=2), 'xla': dict(model=SC, xl=True, adapt=True), '14xl': dict(model=Screen(base, 'scalar', 0.341), xl=True), '14b0': dict(model=Screen(base, 'scalar', 0.341)), '14k0': dict(model=Screen(base, 'scalar', 0.341), aspc=0), '14k1': dict(model=Screen(base, 'scalar', 0.341), aspc=1), 'b1p': dict(model=SC, beta=1.0, phys=True), 'b0.5p': dict(model=SC, beta=0.5, phys=True)})
    print(f'{name}, {b0.N} atoms, {steps} steps of {dt} fs; change of the true energy [meV/atom] at each eighth | force error [eV/Å] | range of the overlap eigenvalues, largest inverse defect', flush=True)
    for lab in sel:
        t0 = time.time(); q = Carry(sk, rep, b0.z, b0.x, C0, mask, home, base=base, **V[lab]); x, v, f = b0.x.clone(), v0.clone(), None; f = q.forces(); kin = lambda v: float(0.5 * (ms * v * v).sum() / ACC); E0 = q.exact() + kin(v); dE, fe, ok = [], [], True
        for it in range(1, steps + 1):
            v = v + 0.5 * dt * ACC * f / ms; x = x + dt * v[None]; q.move(x); ok = q.alive()
            if not ok: break
            f = q.forces(); v = v + 0.5 * dt * ACC * f / ms
            if it % nc == 0: E, Fx = q.exact(True); dE.append((E + kin(v) - E0) / b0.N * 1e3); fe.append(float((Fx - f).pow(2).sum(1).mean().sqrt()))
        print(f'  {lab:6s} ' + ' '.join(f'{e:+7.3f}' for e in dE) + ' | ' + ' '.join(f'{e:.4f}' for e in fe[::2]) + f' | {min(q.lmin):.2f}-{max(q.lmax):.2f}, {max(q.defect):.0e}' + (f' | {q.changes} support changes, {float((q.mask[:, ::4] > 0).sum(1).double().mean()):.1f} atoms per orbital' if q.adapt else '') + ('' if ok else f'  COLLAPSED at step {it}') + f'   ({time.time() - t0:.0f} s)', flush=True)


def path(name, m, z, x0):
    """Displacement field along the driven coordinate s in [0, 1]."""
    N = len(x0); r = np.linalg.norm(x0[:, None] - x0[None], axis=-1); A = (r < 1.75) & (r > 0.1); A[np.ix_(z == 0, z == 0)] = False; A[(r > 1.25) & ((z == 0)[:, None] | (z == 0)[None])] = False
    def comp(A, i): s = {i}; st = [i]; [(s.add(k), st.append(k)) for j in iter(lambda: st.pop() if st else None, None) for k in np.flatnonzero(A[j]) if k not in s]; return np.array(sorted(s))
    c = comp(A, 0)
    if len(c) < N: d = x0[[i for i in range(N) if i not in c]].mean(0) - x0[c].mean(0); o = np.array([i not in c for i in range(N)]); d /= np.linalg.norm(d); return 'separate the two molecules by 1.0 Å', lambda s: x0 + s * 1.0 * o[:, None] * d
    best = (N, None)
    for i, j in zip(*np.nonzero(np.triu(A))):
        if z[i] != 1 or z[j] != 1: continue
        B = A.copy(); B[i, j] = B[j, i] = False; k = comp(B, i)
        if j not in k and abs(len(k) - N / 2) < best[0]: best = (abs(len(k) - N / 2), (i, j, k))
    i, j, k = best[1]; a = (x0[j] - x0[i]) / np.linalg.norm(x0[j] - x0[i]); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    def f(s): t = s * np.pi / 4; R = np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K; y = x0.copy(); y[k] = (x0[k] - x0[i]) @ R.T + x0[i]; return y
    return f'twist by 45 degrees about the bond {i}-{j} ({r[i, j]:.2f} Å)', f


def loop(sk, rep, base, M, name, n):
    m, b0, C0, mask, home, occ = system(sk, name); lab, X = path(name, m, b0.z[0].cpu().numpy(), b0.x[0].cpu().numpy()); s = 0.5 * (1 - np.cos(np.pi * np.arange(2 * n + 1) / n)); xs = [torch.tensor(X(q), device=dev, dtype=f8)[None] for q in s]; t0 = time.time(); Fx = [Carry(sk, rep, b0.z, xs[k], C0, mask, home, M, base).exact(True)[1] for k in range(n + 1)]; Fx = Fx + Fx[-2::-1]; sc = Screen(M, 'scalar', 0.341)
    print(f'{name}: {lab} and back, 2 x {n} points, largest move per point {float(max((xs[k + 1] - xs[k]).norm(dim=-1).max() for k in range(n))):.3f} Å; references {time.time() - t0:.0f} s\n  work of the force error over the closed path [meV]; force error: mean, largest; largest jump of the force error between neighbouring points [eV/Å]')
    for lab, a in (('scalar, fixed supports', dict(model=sc)), ('scalar, fixed, ASPC k=0', dict(model=sc, aspc=0)), ('scalar, fixed, ASPC k=1', dict(model=sc, aspc=1)), ('scalar, adaptive, ASPC k=1', dict(model=sc, aspc=1, adapt=True)), ('bond graph, fixed supports', dict(model=Screen(M, 'bond', 0.2, it=2))), ('scalar, adaptive supports', dict(model=sc, adapt=True)), ('scalar, fixed, extrapolation 0.5', dict(model=sc, beta=0.5)), ('scalar, fixed, extrapolation 1', dict(model=sc, beta=1.0)), ('scalar, fixed, 5 steps', dict(model=sc, nel=5)), ('scalar, adaptive, 5 steps', dict(model=sc, nel=5, adapt=True))):
        q = Carry(sk, rep, b0.z, xs[0], C0, mask, home, base=base, **a); q.move(xs[0]); q.move(xs[0]); q.hist = []; d = [q.forces() - Fx[0]]
        for k in range(1, 2 * n + 1):
            q.move(xs[k])
            if not q.alive(): break
            d.append(q.forces() - Fx[k])
        if len(d) < 2 * n + 1: print(f'  {lab:34s} COLLAPSED at point {k}'); continue
        W = sum(float((0.5 * (d[k] + d[k + 1]) * (xs[k + 1] - xs[k])[0]).sum()) for k in range(2 * n)) * 1e3; e = [float(u.pow(2).sum(1).mean().sqrt()) for u in d]; print(f'  {lab:34s} {W:+8.3f} | {np.mean(e):.4f} {max(e):.4f} | {max(float((d[k + 1] - d[k]).pow(2).sum(1).mean().sqrt()) for k in range(2 * n)):.4f} | lowest overlap eigenvalue {min(q.lmin):.3f}' + (f', {q.changes} support changes' if q.adapt else ''), flush=True)
    print(f'  {time.time() - t0:.0f} s')


if __name__ == '__main__':
    sk = D.SKTables(dev, f8); rep = Repulsion(); base, M = load(*MODEL)
    if sys.argv[1] == 'md': md(sk, rep, base, M, sys.argv[2], int(sys.argv[3]), sys.argv[4:] or ['old', 'b0', 'b0.5', 'b1', 'ref'])
    else: loop(sk, rep, base, M, sys.argv[2], int(sys.argv[3]))
