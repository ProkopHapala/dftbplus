# Localized-orbital solver: equations, layout, reuse

> The prototype ([`Stage1_Results.md`](Stage1_Results.md)) differs in three points: Z = 1 + r + r² instead of 2 - O, its own kernels with lookup tables instead of planned products, and a fitted M instead of region inverses.

Plan and stages: [`README.md`](README.md). Unless stated otherwise, sparse files are in `rust_dftb/src/methods/sparse/` and dense batched files in `rust_dftb/src/qmqm/`.

"Reuse" below means that the code was read and its interface fits. No kernel was run for this document.

## 1. Equations

C holds the m occupied orbitals (columns, n AOs). `H` is the SCC Hamiltonian from the charges of these same orbitals.

```
H' = H - σS          σ at or below the lowest virtual level, above the highest occupied one
O  = Cᵀ S C          A = Cᵀ H' C          r = 1 - O
E_band = 2 Tr[(2 - O) A] + 2σm
T  = H'C (2 - O) - S C A                  dE/dC = 4T
D  = 2 C (2 - O) Cᵀ
W  = 2 C [CᵀHC + 2σ r] Cᵀ                 energy-weighted density for forces
E_band = Tr(DH) + 2σ ||r||²
```

The gradient, D, W and the energy identity were checked against finite differences on random matrices.

This is the Kim–Mauri–Galli functional. It is already used in `omm.cl` (dense C) and in `md_shadow.rs::OccStep::{step_local, local_density}` (truncated C).

Why this one and not the `O⁻¹` form of `lmo_relax.py`:

- It needs no inverse of O, and stays a proper minimization when C is truncated.
- Orthogonality is restored by the minimization itself, which is the enforced invariant f32 needs.
- The price: the electron count is `2m - 2||r||²`, exact only at convergence with full support. **`||r||²` must be reported and bounded**, and the charges need a defined treatment of the missing electrons (Stage 1).
- `O⁻¹` stays in the CPU reference as an independent check.

**Pauli forces.** The off-diagonal parts of `H'C(2 - O)` and `SC·A` push orbital i away from orbital j. They are the orthogonality constraint; no separate penalty is needed. The penalty version in FireCore (`K(S_ij - δ_ij)`) needs a large stiffness and is not proposed.

**Convergence.** `err_i = 2 g_iᵀ M_i g_i` estimates the energy orbital i can still gain on its support, with g = T. It selects active orbitals and stops the iteration. The part of the residual outside the support is truncation error; iterating cannot remove it, only a larger support can.

**Localization.** Three tools, in order of preference:

1. *Hard support*, adapted by the residual: add a block if its estimated gain is above ε, drop it if its loss is below ε/10 (`Electrons.adapt_support`).
2. *Soft potential in the preconditioner only*: `W_i = λ(d/r_i)⁴` added to the region matrix. It keeps steps compact and does not change the converged answer.
3. *Soft potential in the energy*: biased. Use it only to prepare a start and switch it off at the end.

A smooth envelope alone gave no benefit in the toy model.

## 2. Data layout for sparse C

Store `X = Cᵀ` as BSR with 4×4 blocks: **block row = group of 4 orbitals, block column = atom**.

- The support of a group is its sorted atom list, the CSR row.
- A group shares one support. Group orbitals centred on the same atom or bond region, otherwise the union becomes large.
- H atoms waste 3 of 4 AO lanes, and incomplete groups waste orbital lanes. In the Si/H work the padded/physical orbital ratio was 1.38–1.61. Stage 0 did not count this; Stage 2 must.
- Padded orbital lanes must stay exactly zero, and must not count in traces of `1 - O`.

Masks:

| Mask | Meaning |
|---|---|
| `M_X` | support of each group |
| `M_HS` | atom pairs with nonzero H, S (exists) |
| `M_Y` | `M_X · M_HS`: where `HC`, `SC` are nonzero |
| `M_O` | group pairs (i, j) where the `M_Y` row of i meets the `M_X` row of j |

`build_product_mask` can build `M_Y` after one small change: its scratch array `marks` is sized by the number of rows, but here the columns are atoms, and there are more atoms than groups. It needs a separate column count; unchanged, it would panic with an index out of range.

## 3. One electronic step and its kernels

The two planned products do the following (`sparse_bsr4_purification.cl`):

```
bsr4_spgemm_plan_Bsym :  C_ij = Σ_k A_ik (B_jk)ᵀ     = A·Bᵀ for any B
bsr4_spgemm_plan      :  C_ij = Σ_k A_ik  B_kj       = A·B
```

The name `Bsym` describes its present use. Its plan builder intersects row i of A with row j of B, which is what a projection of one orbital on another needs.

In the table, `spgemm_plan*` is short for `bsr4_spgemm_plan*`.

| Step | Formula, with X = Cᵀ | Output | Sparse C | Dense C (present solver) |
|---|---|---|---|---|
| Apply H', S | `Y_H = X H'`, `Y_S = X S` | `M_Y` | `spgemm_plan_Bsym` twice | `sg_apply` or `omm_bsr4_hs_spmm` (H and S together) |
| Overlap, energy matrix | `O = Y_S Xᵀ`, `A = Y_H Xᵀ` | `M_O` | `spgemm_plan_Bsym` twice | `omm_gemm_at_b_64x64`, `sg_project` |
| Gradient with Pauli terms | `Tᵀ = (2 - O) Y_H - A Y_S` | `M_X` | `spgemm_plan` twice, then `axpby_dev` | `omm_grad_or_gemm_64x64` (gradient mode) |
| Preconditioner | `Zᵀ_g = Tᵀ_g P_g` | `M_X` | **new**, §4.2 | `sg_precond`, `omm_build_precond` |
| Line search | E along `X + αZ` | scalars | trace kernels + host f64 | `omm_quartic_coeffs_df64` + `solve_quartic_min` |
| Update | `X += αZ` | `M_X` | `axpby_dev` | `omm_axpy3`, `omm_cg_update_p` |
| Density | `D = 2 C·X̃`, `X̃ = (2 - O)X` on `M_Y` | `M_HS` | transpose, then `spgemm_plan_Bsym` | `omm_extract_dw_hs`, `sg_density` |
| Energy-weighted density | `W = 2 C [..] X` | `M_HS` | same as D | same kernels |

Truncating `X̃` to `M_Y` loses nothing for D on `M_HS`: if atom a is in the support of g and b is an H/S neighbour of a, then b is in the `M_Y` row of g.

The operand `C` in the last two rows has atoms as rows. It is the block transpose of X (§4.1).

Later optimizations, only if the profile asks for them:

- Fuse the H and S products, as `sg_apply` does. They share indices and the left operand.
- Update `Y_H`, `Y_S` by recurrence `Y += αY_Z` instead of a new product; recompute regularly to remove f32 drift.
- Take charges directly from `2 Σ_g C_ag [(2 - O)Y_S]_ga`, which needs only `M_X`.

### Changes to existing host code

- `gpu_sparse.rs::GpuBsrStructure::new` calls `diag_block_map`, which fails when a diagonal block is missing, and `transpose_block_map`, which assumes a square matrix. **Add a rectangular constructor** that skips both. Do not weaken the check in the existing one.
- `bsr4.rs::build_spgemm_plan` and `build_spgemm_plan_bsym` take the row count from `a.n_atom` and otherwise use only CSR rows. They should work unchanged for rectangular matrices; confirm with a small CPU test.
- The left row is cached in local memory: at most `max_left_blocks` (default 512) blocks. Supports and `M_Y` rows are far below this for the intended sizes.
- `axpby_dev` passes the current kernel arguments. The older one-shot wrapper `axpby` passes 6 of the 9 arguments `bsr4_axpby` now expects. This looks like the reported BSR4/TC2 test failure, but I did not run it. Do not use that wrapper.

## 4. What is missing

### 4.1 Block transpose copy

`C_ag = (X_ga)ᵀ`: one work-item group per output block, reading through a precomputed permutation. One small gather kernel.

### 4.2 Inverse for each orbital region (the main gap)

The earlier test showed that cutting a global preconditioner to the support overshoots. **It must be inverted inside each region.**

- Matrix: `Q_g = H - e_mid S + shift·SDS` on the support of g, plus the optional soft potential. `ShadowSolid::local_preconditioner` already builds this and solves it by Cholesky on the host in f64, with a loud error if it is not positive.
- Its regions are centred on atoms; here they are the group supports. Generalize the function, do not copy it.
- Storage: with 40 atoms per group, 160×160 floats, about 100 kB per group. That is about 12 MB for 120 groups.
- First version: factorize on the host, reuse for many geometry steps, apply on the GPU with one batched dense product per group. Only the apply kernel is new.
- A batched inverse on the GPU only if the profile shows that the rebuild matters. No Cholesky or small-inverse kernel exists in the `.cl` files. `gpu_block_jacobi.cl` and `gpu_eigen.cl` solve batched small eigenproblems and could serve for small regions.
- `lmo_relax.py::build_preconditioner` instead projects out occupied directions and drops nearly invariant modes (`p_cut = 0.97`). Compare both on the CPU in Stage 1 and keep one.

### 4.3 Support adaptation

Gain and loss per block from T and the diagonal blocks of H, evaluated on `M_Y`. Selection, masks and plans are built on the host. Allowed only between electronic solves.

### 4.4 Start orbitals

`md_shadow.rs::bond_hybrids` makes sp³ bond orbitals for H, C and Si, with one orbital per bond. It has no lone pairs and no π bonds. Port `lmo_relax.py::lewis_orbitals`, which has both. I ran it on six molecules from `data/xyz/`; the orbital count equals half the valence electrons in each:

| Molecule | Atoms | σ | π | Lone pairs | Total |
|---|---|---|---|---|---|
| guanine-cytosine | 29 | 30 | 7 | 12 | 49 |
| pentacene | 36 | 40 | 11 | 0 | 51 |
| PTCDA | 38 | 44 | 14 | 12 | 70 |
| hexan-dicarboxylic | 20 | 19 | 2 | 8 | 29 |
| diamin_and_diether_C10 | 62 | 64 | 0 | 6 | 70 |
| DiTriptyceno_helicene_3a | 104 | 120 | 31 | 0 | 151 |

This checks the count, not the quality of the start. **Mind the p order:** the GPU kernels use [py, pz, px], the Python prototype x, y, z.

### 4.5 Rotation with the atoms

`rotate_with_atoms` turns each orbital with the local rotation of its atoms (Kabsch). It is a host operation once per geometry step.

## 5. Reuse map: use as it is

### Matrices, charges and forces

| Need | Code |
|---|---|
| H0, S on pairs | `sparse_hs.cl`: `hs_diag`, `hs_assemble`; wrappers in `gpu_sparse.rs`, e.g. `hs_assemble_dev` |
| Slater–Koster tables | `sparse_forces.rs`: `pack_sk_gpu`, `SkGpuPack` |
| H with charges | `sg_hscc`, `bsr4_build_Hscc`, `omm_update_hscc_and_precond` |
| γ potential and force | `sparse_gamma.cl`: `gamma_matvec`, `gamma_force`; `gamma_v_dev`, `gamma_f_dev` |
| Charges | `sg_charges`, `omm_mulliken_hs` |
| Pulay and SCC forces | `hs_contract`, `force_gather`; need D and W **only on H/S pairs** |
| Repulsion | `rep_eval`; `methods/dftb/forces.rs`: `parse_all_repulsive`, `pack_repulsive_gpu` |
| Neighbour lists with skin | `shadow_solid.rs`: `pattern`, `make_lists`, `Lists` |
| Sums and traces | `reduce_dev`, `trace_hk_to_f64`, `frob_sq_to_f64` |

### Solver logic

| Need | Code |
|---|---|
| Minimization of E[C, q[C]] | `omm.rs`: `OmmDftbEngine::solve_scc_and_forces`, `orbital_steps` |
| Fixed-H solver | `omm.rs`: `OmmSolver`, `solve_fixed_h_dev` |
| Line search | `solve_quartic_min`; df64 sums in `omm_grad_dots_df64`. Exact at fixed H only: with charges the energy is no longer quartic |
| Aufbau check, σ | `ShadowSolid::lowest_virtual`, `Electrons.aufbau_check` |
| Persistent buffers, one-time kernel binding | `ShadowSolid::bind`, `step`, `settle`, `from_guess` |
| FIRE | `omm.rs::relax_fire` (host); `gpu_forces.cl`: `fire_reduce_batched`, `fire_apply_batched` (batches) |
| Batched small molecules | `gpu_shadow.cl`: `shadow_orbital_step`, `shadow_refresh`; `gpu_gemm.cl`: `gemm_regtile` |
| Runtime and profiling | `gpu_runtime.rs::GpuRuntime` |

`solve_scc_and_forces` already moved from charge mixing to direct minimization because mixing stalled in f32. Keep that. `relax_fire` uses fixed electronic tolerances; Stage 4 makes them depend on the force.

### CPU reference

| Need | Code |
|---|---|
| Reference SCC, energy, forces | `methods/dftb/dftb_cpu.rs`: `update_geometry`, `solve_scc`, `hamiltonian_at` |
| Energy and forces from given D, W | `eval_carried_density`, written for this kind of functional |
| Truncated orbitals | `rust_dftb/tests/md_shadow.rs`: `bond_orbitals`, `step_local`, `local_density`, `bond_orbital_decay` |

### Concept references, not to be linked

| File | What to take |
|---|---|
| `pyBall/OCL/cl/OMM.cl` (identical to FireCore `pyBall/FireballOCL/cl/OMM.cl`) | `apply_operator`, `project_orbitals`, `assemble_gradient`: the same three phases without atomics |
| FireCore `pyBall/FireballOCL/OMM_ocl.py` | `build_expanded_supports`, buffer setup |
| FireCore `tests/pyFireball/test_OMM_ocl.py`, `fortran/doc/py/OrderN_QM/OMM_pyOpenCL.md` | test pattern and known problems |
| FireCore `doc/py/OrderN_QM/OMM.py` | `jacobi_orthogonalize`, plain Python reference |
| FireCore `cpp/common/molecular/InteractionsGauss.h`, `eFF.h` | Pauli repulsion between Gaussian electrons (`addPauliGauss`); useful only if orbital centres become their own variables |

The `OMM.cl` kernels handle one scalar orbital per atom, search atom lists linearly, and are limited to 256 entries. Our planned products replace them.

## 6. Cost

For G groups, s support atoms per group and d H/S neighbours per atom, 4×4 block products per step:

```
apply      2 · G · s · d
project    2 · |M_O| · (mean overlap of an M_Y row with an M_X row)
gradient   2 · Σ_(g, atom in M_X) (number of coupled groups reaching that atom)
```

Apply falls as s/N against dense C. Project and gradient fall faster, because distant pairs vanish. But a planned block product is limited by memory bandwidth, while the dense product keeps its tiles in registers. **The break-even must therefore be measured, not derived from flops.**

Reference on GTX 1650, whole MD step, dense C, from the earlier report: Si279 5.7 ms, C247 7.4 ms, Si849 78 ms. Batched: guanine-cytosine 43 µs per molecule, formic dimer 4.6 µs.

## 7. Numerical checks

| Quantity | Check |
|---|---|
| Orthogonality | `‖1 - O‖` over physical orbitals, every step |
| Electron count | `Tr(DS)` against `2m - 2‖r‖²`, and the deficit against its bound |
| Descent | total energy must fall; below the f32 floor, stop and report the floor |
| Correct state | highest occupied below lowest virtual, at the start and at the end |
| Truncation | energy and forces against full support, reported apart from the convergence error |
| Forces | finite difference of the *truncated* energy at fixed support |

A support change shifts the energy slightly. FIRE must not read this as an uphill step: change supports only at defined points and restart the energy comparison there.

## Update 2026-12-25: the step as it stands now

The equations above describe the first version. Current step, tested in Python only (`scripts/LBO_ML`), evidence in [`LABBOOK.md`](LABBOOK.md):

```
C      = turned orbitals of the previous geometry
O      = CᵀSC,   Z ← Z (2 - O Z)                    Z carried from the previous geometry (E27)
Res    = (HC - SC Z CᵀHC) Z
X₀     = -M₁₄ Res                                   cheap prediction with the 14 numbers
δq₀    = 1.3 · charges moved by (1 - C Z CᵀS) X₀    mixing among orbitals moves no charge
δv     = α γ δq₀,   α = 0.341                       charge screening, no solve (E26); stable for g < 1/α
Res'   = Res + (1 - SC Z Cᵀ) ½ [v SC + S v C] Z     v = δv on each atom
C      ← C + mask · [ -M_net Res' + ½ C diag(1 - O) ]
```

- One application of the network, one product with γ (N², N = number of atoms), no operation of order N³ in this step.
- The Hessian is never built. M approximates its inverse at fixed charges; α accounts for the charge feedback.
- Supports: remove an atom below ε/3 with `2kC²`, add one above ε with `2 R M R` from the residual just outside (E29).
- Alternative screening: `(1 + χγ) δq = δq₀` with one conductance per bond and 2 conjugate-gradient iterations. The conductance could be learned (IDEAS S15).
- The 14-number charge prediction was tested at fixed geometry and in relaxations, not yet in MD.
- Not yet solved: artificial friction in MD (E28). Use about 5 steps per geometry for NVE.
- In the sparse kernels since E34 with the 14 numbers in place of M_net (`sparse_onestep.py`); the network is not ported. Use TWO Newton steps for Z before the forces and a pair tolerance of 3e-5.
- `Z δO Z ≈ δO` in the charge prediction saves two products without loss.

## Update 2026-12-25 (2): start, overlap limit, optimizer

- **Start:** 1.65, -0.08, -0.77, 0.04, 0.16 times the last five corrected orbitals, all turned into the new geometry (E35). Costs four more copies of C.
- **Safeguard:** the same weights applied to the atom positions must halve the prediction error of the last geometry; otherwise start from the last orbitals. One scalar per geometry.
- **Overlap limit:** in the last term, ½C diag(1-O) becomes ½C [diag(1-O) + 0.3 excess(1-O)], excess = the part of an OFF-DIAGONAL element beyond ±0.1. Costs one more product C × (pair matrix), can be fused into `os_residual`.
- **Optimizer:** L-BFGS instead of FIRE for relaxation (E36), with adaptive supports.
- All of it (except L-BFGS and adaptive supports) is in OpenCL: `lmo_cl.py`, `omm_learned.cl` (E37).
- **Two** Newton iterations for the inverse overlap at EVERY electronic step (E37).
- Orbital pairs are chosen by a bound from atom-block norms, never by the overlap itself.

