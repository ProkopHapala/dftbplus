# Localized molecular orbitals on the GPU: plan

Status (2026-12-25): **Stage 0 measured**, see [`Stage0_Results.md`](Stage0_Results.md). **Sparse GPU step with a fitted guess: prototype works**, 4–8 times faster than dense C at 800 atoms, see [`Stage1_Results.md`](Stage1_Results.md). It is not yet in the Rust engine.

Goal: relax the geometry of gapped molecules by minimizing the DFTB energy directly over occupied localized orbitals. No diagonalization and no separate SCC loop. A machine-learned step comes later.

- **[`Big_Picture.md`](Big_Picture.md): what does the work, where the time goes, why about 2x against shadow. Read before planning.**
- **[Report 2026-12-28](../../reports/2026-12-28_two_level_localized_orbitals.md): the method explained from the beginning, the two-level step, benchmarks on the RTX 3090.**
- **[`Performance_Plan.md`](Performance_Plan.md): measurement rules, where the device time goes, kernel design with term lists, batches, large systems; current work.**
- **[`LABBOOK.md`](LABBOOK.md): every experiment, hypothesis, result and withdrawn conclusion. Start here.**
- **[`Review_Brief_4.md`](Review_Brief_4.md): short summary for an outside reviewer (E35–E45), with questions and a reading list.**
- **[`Bounding_Volumes_Design.md`](Bounding_Volumes_Design.md): orbitals confined to spheres with a radius per orbital, used as broad phase for the lists; measurements, reflection, proposed storage and plan (2026-12-28). Section 0: big picture and state; section 8: products without written-out lists.**
- **[`Benchmark_Profile.md`](Benchmark_Profile.md): what a step and a list rebuild cost, kernel by purpose, at 3000 and 10 000 atoms; what the benchmark numbers include and where they mislead (2026-12-29).**
- **[`IDEAS.md`](IDEAS.md): ranked ideas for a better first step and a faster code.**
- This file: the decision, the stages, and what must hold before each next stage.
- **[`Plan_Kernels_and_Direct_C.md`](Plan_Kernels_and_Direct_C.md): current work plan** (fewer and fuller kernels; network returns orthogonal orbitals).
- **[`Transferable_LCAO_Design.md`](Transferable_LCAO_Design.md): future direction**, one learned kernel for many LCAO methods (DFTB sets, xTB, DFT).
- [`Solver_Design.md`](Solver_Design.md): equations, data layout, every existing kernel and function we reuse, and what is missing.
- **[`Training_Plan_RTX3090.md`](Training_Plan_RTX3090.md): what to train next on the RTX 3090 (silicon nanocrystals), with setup and commands.**
- [`Training_Plan_Nights.md`](Training_Plan_Nights.md): plan for several nights on the RTX 3090: Si, large hydrocarbons, ribbons, xTB; parallel runs.
- [`Rust_Engine_Design.md`](Rust_Engine_Design.md): plan and status of the Rust engine for the one-step method.
- [`Stage2_ML_Results.md`](Stage2_ML_Results.md): soft modes, turning the orbitals, first PyTorch training.
- [`Playground_Inventory.md`](Playground_Inventory.md): what we can use from NumericalMathPlayground.
- [`ML_Design.md`](ML_Design.md): the PyTorch part; §7 is the current architecture.

Sources: `doc/prokop/chats/LocalizedOrbitals_ML.md`, `scripts/LBO_ML/lmo_relax.py`, `scripts/LBO_ML/dm_relax.py`. The Python prototypes use an extended-Hückel toy Hamiltonian, so their numbers are not DFTB numbers.

## 1. Main conclusions

1. **Most of the solver exists.** H, S, γ, repulsion, forces, charges and geometry optimization can be used as they are. The energy functional with its orthogonality (Pauli) forces is already on the GPU for dense C in `omm.cl`.
2. **The sparse product exists too.** `bsr4_spgemm_plan_Bsym` computes `A·Bᵀ` for any B, not only a symmetric one. With orbitals stored as block rows, four per group, this kernel and `bsr4_spgemm_plan` cover all sparse-C products. They need a rectangular structure on the host side, not new product kernels. This follows from reading the code and still has to be tested (Stage 2).
3. **The real gaps are small:** a block transpose copy, an inverse for each orbital region, support adaptation, and a Lewis-structure start with π bonds and lone pairs.
4. **Truncation works if each orbital gets the reach it needs.** One energy tolerance decides, atom by atom, without σ/π labels.

## 2. Earlier result that limits this project

We already tested truncated bond orbitals, on the CPU in f64, with real DFTB matrices: `doc/prokop/reports/2026-12-23_shadow_md_carried_orbitals_gpu.md` §9.3.

| System | Cut | C kept | Force error |
|---|---|---|---|
| Si71 | 8 Å | 80 % | 0.3 % |
| Si71 | 6 Å | 45 % | 5.3 % |
| C71 | 5 Å | 74 % | 1.6 % |
| C71 | 4 Å | 47 % | 7.0 % |
| Si279 | 8 Å | 33 % | 1.4 % |

That report concluded that a GPU version is not worth it at about 1000 atoms, and estimated no gain below a few thousand. Four things differ now:

- We relax geometries instead of running energy-conserving MD, so the electrons may be converged loosely.
- The targets are organic molecules, often flat or chain-like, with larger gaps than Si.
- The support is chosen by the residual, not by a sphere. In the toy model (C12 polyene, about 28 AOs per orbital) this reduced the error from 6.4 to 0.46 meV/atom.
- A tail correction recovers part of the truncation error.

Stage 0 has now tested this with real DFTB matrices. Si still needs about 8 Å, but carbon σ bonds need only 5 Å. **The method therefore targets carbon-based systems first; Si is not a good first target.**

## 3. The method

- **Supports from one tolerance ε**: an atom stays in an orbital while it contributes more than ε to the energy. No σ/π split, which would be ambiguous in bent systems and for lone pairs.
- **All orbitals in one sparse format**, 4 per group. Frontier orbitals simply have larger supports.
- **A fitted guess** replaces most iterations. Today 14 numbers; later a network with the same interface.
- **Loose electrons:** converge only as far as the present forces need.

## 4. Stages

Each stage ends with a check and your approval. Tests run on the GPU in f32 and stay short: seconds per system.

### Stage 0: does truncation pay off? Done

Results in [`Stage0_Results.md`](Stage0_Results.md). Code: `omm_local.rs`, `omm_mask` in `omm.cl`, `scripts/omm_local_truncation.rhai`.

### Stage 1: smooth supports, fitted guess, sparse kernels. Prototype done

Results in [`Stage1_Results.md`](Stage1_Results.md). Python driver, final kernels.

### Stage 2: into the Rust engine

- `omm_sparse.cl` in `OmmDftbEngine`, forces from its D and W, supports updated along a relaxation (gain and loss, hysteresis).
- A guard that detects a lost orbital pair or a rising energy and reports `Failed`.
- Check: a short relaxation against the dense engine; total time per geometry step, not only the electronic part.

### Stage 3: electronic solver on the GPU

- Complete minimization of E[C, q[C]] at fixed geometry.
- Check: energy and forces against the masked version, the measured f32 floor, and a clear `Failed` when the gap closes or the state is wrong.

### Stage 4: geometry relaxation

- FIRE with the electronic tolerance tied to the current largest force; orbitals rotated with their atoms; converged orbitals frozen.
- Compare with the existing routes on the same molecules: `OmmDftbEngine::relax_fire`, and for batches `GpuDftb` with FIRE. Report time to the relaxed geometry, not time per iteration.
- **This is the point where the solver "works":** same minimum as the reference within the agreed tolerance, no hidden fallbacks, and faster on at least one target class.

### Stage 5: machine learning in PyTorch

- Brought forward: under way in Python since 2026-12-25. Details in [`ML_Design.md`](ML_Design.md).
- The learned part only proposes a preconditioner or a starting step. The physical solver always decides convergence, so a poor model costs time but not accuracy.

## 5. Rules that shape the design

- f32 in the bulk; f64 or df64 only for a few scalars such as the line search.
- Kernels gather and never scatter; no atomics; nothing is allocated or compiled inside the loop.
- No silent fallback. If the energy cannot be lowered, the solver returns `Failed` with numbers.
- Changing the support means rebuilding product plans on the host. This is allowed only between electronic solves, never inside one.
- Drive it through `dftb_engine` Rhai scripts, not a new binary or test per molecule.

## 6. Decided

- Extend `OmmSolver`/`OmmDftbEngine`. Hooks for a learned model are plain data: `write_c` (start), `set_support` (supports). A hook for the preconditioner comes with Stage 1.
- Primary target: large systems, tested on different kinds. Small molecules are not the goal.
- Tests on the GPU in f32, short; accuracy is refined afterwards.
- The learned model is developed in Python now, before the solver moves into the Rust engine (user decision; earlier plan: no ML before Stage 4).
- Test steps are collective deformations (stretch, shear, bending, twist) of 0.1 Å and more, not only random noise.
