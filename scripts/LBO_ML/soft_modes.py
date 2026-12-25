#!/usr/bin/env python3
"""How good are the carried-over orbitals and the learned steps after COLLECTIVE deformations (stretch, shear, bending, twist) compared with random noise?
Start: localized orbitals of the undeformed molecule, cut to their supports (eps 1e-4 eV), either as they are or turned with their local surroundings.
Printed: largest bond change; for the start and after 1, 2, 3, 5 steps: energy error [meV/atom] / rms force error [eV/Å].   Run: python3 soft_modes.py <system> ..."""
import sys
import numpy as np, torch
import torch_dftb as D, lo_torch as L
dev, dt = 'cuda', torch.float64; sk = D.SKTables(dev, dt); model = L.Fitted14(f'{D.ROOT}/theta_1e-04.npy', dev, dt); rng = np.random.default_rng(0); T = lambda a: torch.tensor(a, dtype=dt, device=dev)
for name in sys.argv[1:]:
    m = D.load(name); b0 = D.make_batch(sk, [m], dev, dt); no = int(b0.nocc[0]); occ = torch.ones(1, no, dtype=dt, device=dev); Co, E0 = b0.exact(); C0 = L.localize(b0, Co, T(m['lewis'])[None], occ); H = b0.hscc(b0.dq)[0]
    keep = L.support(b0, C0, H, 1e-4, torch.tensor(m['home'], device=dev)[None]); mask = keep.repeat_interleave(4, 1).to(dt) * b0.ao[..., None]; C0 = C0 * mask; n = b0.N; bond = (b0.r[0] < 1.9).cpu().numpy(); r0 = b0.r[0].cpu().numpy()
    print(f'{name}: {n} atoms, gap {float(b0.gap[0]):.2f} eV, length {np.ptp((m["x"]-m["x"].mean(0)) @ np.linalg.eigh(np.cov(m["x"].T))[1][:,2]):.0f} Å, truncation alone {float(L.evaluate(b0, C0, occ, True)["E"][0]-E0[0])/n*1e3:.2f} meV/atom')
    for kind, amp in [('noise', 0.1), ('stretch', 0.1), ('stretch', 0.3), ('shear', 0.1), ('shear', 0.3), ('bend_out', 0.3), ('bend_out', 1.0), ('bend_in', 0.3), ('twist', 0.3), ('twist', 1.0)]:
        x = L.deform(m['x'], kind, amp, rng); b = D.make_batch(sk, [m], dev, dt, [x]); Cx, Ex = b.exact(); Fx = L.forces(sk, b.z, b.x, Cx, occ); R = L.local_rotation(b0.x, b.x, b0.real, b0.r); bc = np.abs(b.r[0].cpu().numpy() - r0)[bond].max(); line = f'  {kind:8s} {amp:.1f} Å  bonds {bc:.3f} '
        for lab, C in (('as is', C0), ('turned', L.rotate(C0, R))):
            Cs, Es = L.run(b, C, mask, occ, model, 5)
            line += f'| {lab}: ' + '  '.join(f'{float(Es[k][0]-Ex[0])/n*1e3:6.2f}/{float((L.forces(sk, b.z, b.x, Cs[k], occ)-Fx).pow(2).sum(-1).mean().sqrt()):.3f}' for k in ((0, 1) if lab == 'as is' else (0, 1, 2, 3, 5)))
        print(line, '' if b.scf_residual < 1e-5 and float(b.gap[0]) > 0.05 else f'  (reference SCF residual {b.scf_residual:.0e}, gap {float(b.gap[0]):.2f})')
