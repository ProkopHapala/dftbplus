# Stage 1: smooth supports, fitted guess, first sparse GPU step (prototype, 2026-12-25)

**Result.** With one tolerance for all orbitals, 14 fitted numbers and sparse kernels, 3 steps replace about 20–30. At about 800 atoms a step is 4 times (ribbon) to 8 times (base-pair stack) faster than the same step with dense C in our fastest kernels. Below about 300 atoms a ribbon gains nothing.

GTX 1650, f32, mio-1-1, not yet part of the Rust engine.

## 1. Supports: no classes, no radii

Atom B belongs to orbital i if it contributes more than one tolerance ε:

```
loss_iB = 2 Σ_(μ in B) C_μi² (H_μμ - e_i)  >  ε
```

This is continuous for bent systems and for lone pairs between sp² and sp³. The orbital energy enters through the denominator.

A formula for the radius does not work. Share of the variation of the needed reach (ε = 1e-3 eV, 1047 orbitals, 10 systems) explained by a linear fit (`support_rule.py`):

| Descriptor | R² |
|---|---|
| orbital energy e | 0.33 |
| share of s functions s (0 = pure p, 0.25 = sp³) | 0.49 |
| e, s, e·s, s² | 0.55 |
| hard label π / not π | 0.57 |

Example: the in-plane lone pair of a C=O oxygen has s = 0.01–0.02 and a high energy, like a π orbital, but needs only 3–5 Å.

The supports come from the orbitals of the previous geometry. **Not done:** adding atoms from the residual outside the support, and hysteresis, during a relaxation.

## 2. Fitted guess, as a stand-in for a network

`dC_i = -M(e_i) Res_i`. The energy after the step is quadratic in the parameters of M, charge response included, so the fit is one linear solve and needs no reference solution. Trained on 7 systems (20–90 atoms), 2 displaced geometries each. Error in meV/atom, dense f64, truncated (ε = 1e-4 eV), atoms displaced by about 0.07 Å, **molecules not in the training set**:

| M | Numbers | ribbon, 94 atoms: start, 1, 2, 3 steps | helicene, 104 atoms |
|---|---|---|---|
| per element, s/p, linear in e_i | 14 | 54.8, 5.6, 1.9, 1.1 | 41.9, 4.3, 1.4, 0.9 |
| + Slater–Koster pairs to 3 Å | 286 | 54.8, 3.3, 1.2, 0.9 | 41.9, 2.3, 0.9, 0.7 |
| + Slater–Koster pairs to 5 Å | 490 | 54.8, 3.5, 1.3, 0.9 | 41.9, 2.3, 0.9, 0.7 |

- The GPU step uses the 14 numbers: they cost nothing to apply. The 3 Å table saves less than one step but needs the residual outside the support.
- What remains after a few steps is mostly truncation.
- M is not forced to be positive in the fit. The kernel clamps it at 0.01 / eV.

## 3. The step

```
r = 1 - CᵀSC      Z = 1 + r + r²      A = CᵀHC
C += mask · [ -M (HC - SC (1 + r) A) + ½ C r ]        then Anderson mixing with the last 2 steps
D = 2 C Z Cᵀ      W = 2 C (Z A Z) Cᵀ
```

- `2 - O` in place of Z cost 0.2–2 meV/atom, so it is not used.
- **Mixing is necessary.** Without it some charge modes flip sign at every step: base-pair stack, 4 steps, charge error 0.050 e without and 0.005 e with mixing. It needs dot products only and no host synchronization.
- **Orbital pairs may be dropped only with care.** If the tolerance is too loose, dropped pairs lose their Pauli repulsion, the energy falls below the exact one and then runs away. 1e-4 is safe for ε = 1e-4 eV; for ε = 1e-5 eV use 1e-5. A guard is still missing.

## 4. Accuracy

Orbitals from the GPU step, evaluated independently by the dense Rust engine (`omm_local_check`). ε = 1e-4 eV. Energy error [meV/atom] / rms force error [eV/Å]:

| System | Displacement per atom | start | 1 step | 3 steps | 5 steps | present solver |
|---|---|---|---|---|---|---|
| ribbon, 395 atoms | 0.01 Å | 2.1 / 0.33 | 0.57 / 0.054 | 0.35 / 0.023 | 0.34 / 0.022 | 23 steps |
| base-pair stack, 406 | 0.01 Å | 1.7 / 0.37 | 0.57 / 0.104 | 0.32 / 0.020 | 0.29 / 0.013 | 19 steps |
| ribbon, 395 | 0.05 Å | 30.9 / 1.72 | 3.7 / 0.28 | 0.71 / 0.108 | 0.46 / 0.057 | 30 steps |
| base-pair stack, 406 | 0.05 Å | 30.0 / 1.90 | 6.2 / 0.52 | 0.63 / 0.091 | 0.42 / 0.055 | 27 steps |
| bent ribbon, 159 | 0.05 Å | 35.5 / 1.83 | 4.3 / 0.32 | 0.75 / 0.111 | 0.42 / 0.043 | 33 steps |

The present solver converges further (within 0.03 meV/atom), so the step counts are not at equal accuracy. **Largest force errors are 3–6 times the rms** (0.07–0.10 eV/Å after 3 small steps). One step is not enough for forces.

## 5. Time

Milliseconds, shortest of 12 runs, 3 steps + D and W. "Dense" is the same sequence of products with the `sg_*` kernels, without the charge update, which favours dense.

| System | Atoms | Atoms per orbital | Sparse | Dense | Ratio |
|---|---|---|---|---|---|
| bent ribbon | 159 | 43 | 6.4 | 4.3 | 0.7 |
| ribbon | 187 | 30 | 6.4 | 6.3 | 1.0 |
| base-pair stack | 203 | 13 | 2.8 | 6.1 | 2.2 |
| ribbon | 395 | 32 | 10.2 | 17.6 | 1.7 |
| base-pair stack | 406 | 13 | 5.4 | 20.8 | 3.8 |
| ribbon | 788 | 33 | 21.6 | 89.5 | 4.1 |
| base-pair stack | 812 | 13 | 13.4 | 109.7 | 8.2 |

- Sparse time doubles with the size; dense grows about 5 times. No system above 812 atoms was run.
- Not included: H0/S assembly, forces from D and W, choice of supports, pattern building (host, only when supports change).
- The lookup tables (groups × atoms) grow as N²; 37 MB in total at 800 atoms.

## 6. Files

| File | Content |
|---|---|
| `rust_dftb/src/methods/sparse/omm_sparse.cl` | the kernels |
| `scripts/LBO_ML/sparse_step.py` | driver, timing, dense baseline |
| `scripts/LBO_ML/{learned_guess,truncated_guess}.py` | fits |
| `scripts/LBO_ML/{support_rule,converge_test}.py` | descriptors; truncation against oscillation |
| `scripts/LBO_ML/{dftb_data,make_big}.py` | matrices, test geometries |
| `scripts/omm_local_{export,export_big,check,small_step}.rhai` | export from the engine, independent check |
| `omm_local.rs::{export, check_orbitals}` | the Rust side of both |
