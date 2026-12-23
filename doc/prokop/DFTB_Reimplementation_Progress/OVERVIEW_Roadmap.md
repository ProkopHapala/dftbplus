# rust_dftb — Master Roadmap & Status Checklist

**Last updated:** 2026-09-13
**Maintained by:** prokop / Devin
**Purpose:** Single source of truth for what is done (`[*]`) and what is not (`[ ]`)
across the whole `rust_dftb` reimplementation (DFTB, xTB, QM/QM multi-system, OpenCL GPU).

Legend: `[*]` done & verified · `[~]` implemented but unverified / partial · `[ ]` not done

> **Active parallel task plan:** `doc/prokop/tasts/GPU_MultiSystem/task_master.md`
> — 5 agents, 2 waves. **Wave 1: ACCEPTED** (Agent_1 GPU driver, Agent_2 CPU multi-frag,
> Agent_3 forces — all verified by coordinator). **Wave 2: ready to dispatch** (Agent_4 GPU
> SCC, Agent_5 scan/NEB — independent, launch simultaneously).
>
> **Architecture revised (2026-09-06):** see `GPU_MultiSystem_Design.md` — host-orchestrated
> device-resident SCC (no PCIe traffic), Brent-Luk parallel cyclic Jacobi, S^{-1/2} on GPU,
> f32 only, System vs Fragment distinction, homogeneous templates, H0/S separated from SCC
> inner loop. Decisions D1–D7 revised; D8–D17 added.

Each bullet names the **file / function / test** that implements or verifies it
(format: `file.rs::fn` or `tests/x.rs::test_fn`). `[ ]` items name the **target**
file/function where the work should land.

---

## 1. DFTB — CPU Hamiltonian & SCC

### 1.1 Non-SCC H0 / S assembly
- [*] SK file I/O & shell integral extraction — `methods/dftb/sk_data.rs::load_sk_folder`, `::eval_shell_integrals_into`, `::onsite`
- [*] Cubic B-spline interpolation on uniform grid (production; replaces Neville) — `methods/dftb/interpolation.rs::EqGridTable::eval_into`, `::eval_with_deriv_into`. Analytic V' from the same controls (`spline_resample.rs::bspline3_eval_v_d1_d2`). Left: phantom `c_{-1}=2c_0−c_1`. Right (stopgap): `N_PAD_END=4` blunt zero *samples* then refit (`fit_bspline_controls_zero_end`) — kills unphysical Neville `poly5_to_zero` (H–H 10.4 Bohr was −0.4 Ha). Hermite/Neville kept unused.
- [ ] **Extra-control BC fitter** (do not blunt-zero pad) — extra controls before/after the table must be *solved* so the valid-domain interpolant stays accurate and V,V'→0 at cutoff. See `doc/prokop/topical_audit/sk_interpolation.md`.
- [*] Neville 8-point retained as unused parity reference — `interpolation.rs::eval_eqgrid_new_into`, `EqGridTable::eval_neville_into` (not production)
- [*] `r_max` hard cutoff — now `(n_data + N_PAD_END)*dr`, not `n_grid*dr + DIST_FUDGE`. Fortran 1 Bohr fudge is intentionally not copied.
- [*] Diatomic rotation matrices, direction cosines — `methods/dftb/rotation.rs::Rotation::rotate_diatomic_block_into`, `DirectionCosines::from_vec`
- [*] Generic `build_non_scc()` (s,p,d) — `methods/dftb/hamiltonian.rs::HamiltonianBuilder::build_non_scc`, `fill_pairs`, `fill_onsite`
- [*] Hand-unrolled `build_non_scc_sp_only()` fast path — `methods/dftb/hamiltonian.rs::build_non_scc_sp_only`, `fill_pairs_sp_only`, `fill_onsite_sp_only`
- [*] Parity vs Fortran DFTB+ to `<1e-8` (H0, S) — `tests/parity_non_scc.rs::parity_h0_methane_example`, `parity_sp_only_vs_generic`; `tests/parity_universal.rs::parity_universal_from_env` (13 mols via `tests/run_parity.py`)

### 1.2 SCC (self-consistent charges)
- [*] `GammaTable::from_sk_data()` (auto-extract Hubbard U) — `methods/dftb/gamma.rs::GammaTable::from_sk_data`; `qmqm/gamma.rs::GammaTable::from_sk_data`
- [*] `HamiltonianBuilder::build_scc()` standalone API — `methods/dftb/hamiltonian.rs::HamiltonianBuilder::build_scc` (returns `SccResult`)
- [*] Full SCC loop: H_scc → diag → Mulliken → mixer → converge — `qmqm/solver.rs::MultiSystemSolver::solve_scc`; per-frag `qmqm/fragment.rs::Fragment::diagonalize`, `::compute_charges`, `::build_h_scc`
- [*] DIIS mixer with 5-iter simple-mixing warmup — `qmqm/mixer.rs::DiisMixer::mix`, `SimpleMixer::mix`
- [*] Cholesky factorization caching across SCC iters — `qmqm/fragment.rs::Fragment::diagonalize` (uses `cholesky_l` field)
- [*] Diagonal-only Mulliken charges (O(N²·n_occ)) — `qmqm/fragment.rs::Fragment::compute_charges`
- [*] SCC total energy matching DFTB+ "Total Electronic energy" — `methods/dftb/hamiltonian.rs::SccResult` (energy field), computed in `build_scc`
- [*] Parity on 13 molecules (H2O … PTCDA, 3–38 atoms) to `<1e-6` — `tests/parity_scc.rs::scc_convergence_from_xyz` (driven by `tests/run_scc_full.py`)
- [*] LAPACK `dsyevd` eigensolver (replaces nalgebra Jacobi, 29× faster) — `qmqm/fragment.rs::Fragment::diagonalize`; see `doc/prokop/topical_audit/eigensolver_performance.md`
- [*] Fermi smearing (kT>0) on `DftbCpu` — `methods/dftb/dftb_cpu.rs::set_smearing` (B2): f64 μ bisection, fractional Mulliken over all orbitals, fractional D/W, Mermin −TS in `build_result`; `GpuDftb::cpu_ref` inherits `plan.kT` — smeared GPU↔CPU parity verified at GC d=1.9 (|dE|=1.7e-6 Ha)
- [ ] **SCC warm start** (reuse previous charges → 4× fewer iterations) — target: `methods/dftb/hamiltonian.rs::build_scc_warm`; see `eigensolver_performance.md` §Optimization plan
- [ ] **LAPACK triangular solves** (replace nalgebra `solve_lower_triangular` with `dtrtrs`) — target: `qmqm/fragment.rs::diagonalize`; see `eigensolver_performance.md`

### 1.3 Forces  ← `Forces_Implementation_Notes.md`
- [*] Density matrix DM exposed in `SccResult` — `methods/dftb/hamiltonian.rs::SccResult`
- [*] Energy-weighted density matrix EDM — `methods/dftb/hamiltonian.rs::build_scc`
- [*] Analytic dH0/dx, dS/dx — `rotation.rs::rotate_block_with_derivs_into` + production `interpolation.rs::eval_with_deriv_into` (B-spline analytic V', not Hermite). H2O CPU F vs FD of energy rel `1.05e-5` (`tests/gpu_hbond_physics.rs::test_cpu_energy_gradient_h2o`).
- [*] Repulsive spline parsing from SK file — `methods/dftb/sk_data.rs::read_skf_all`
- [*] F_nonSCC = 2·(DM·dH0' − EDM·dS') — `methods/dftb/forces.rs::non_scc_forces`
- [*] F_rep = dE_rep/dr · r_hat — `methods/dftb/forces.rs::repulsive_forces`
- [*] `gamma_prime_full(r, U1, U2)` — `methods/dftb/gamma.rs`
- [*] F_SCC_dc (gamma + 1/R Coulomb) — `methods/dftb/forces.rs::scc_dc_forces`
- [*] F_SCC_shift (Pulay-like) — `methods/dftb/forces.rs::scc_shift_forces`
- [*] `tests/parity_forces.rs` + `tests/run_forces.py` — force parity vs Fortran
- [*] Non-SCC force parity vs Fortran — `tests/parity_forces.rs::non_scc_forces_from_xyz`
- [*] Full SCC force parity vs Fortran — `tests/parity_forces.rs::scc_forces_from_xyz`
- [*] Analytic force parity vs finite-difference baseline: max|F|=4.7305 exact match, energy 7 sig figs — `examples/hbond_ref.rs`

---

## 2. xTB (GFN1 / GFN2)  ← `xTB_reimplementation.md`

### 2.1 GFN1
- [*] Slater-type orbital → Gaussian expansion → Cartesian integrals — `methods/xtb/basis.rs::build_element_cgtos`, `methods/xtb/integrals.rs::overlap_cgto`, `build_overlap_matrix`
- [*] Non-SCC H0 / S — `methods/xtb/hamiltonian.rs::build_h0_s`, `compute_cn_gfn1`
- [*] Coulomb model (Klopman-Ohno `effective_coulomb`) — `methods/xtb/coulomb.rs::build_coulomb_matrix`, `build_shell_hubbard_matrix`
- [*] Mulliken shell charges — `methods/xtb/mulliken.rs::shell_charges`, `atomic_charges`, `reference_shell_occupations`
- [*] SCF potential (`add_vao_to_h1`) — `methods/xtb/scf.rs::build_scc_hamiltonian`, `build_scc_hamiltonian_with_thirdorder`
- [*] SCC loop (simple linear mixer) — `methods/xtb/scf.rs::run_scf`, `solve_gevp`
- [*] Parity vs `tblite` for H2, N2, HCOOH — `tests/xtb_parity.rs::test_h2_gfn1_parity`, `test_n2_gfn1_parity`, `test_hcooh_gfn1_parity`, `test_h2_scc_parity`, `test_n2_scc_parity`, `test_hcooh_scc_parity` (via `tests/tblite_helper.c`)
- [ ] Fermi smearing (kt > 0) — target: `methods/xtb/scf.rs::run_scf` (add Fermi occupation update)
- [ ] Repulsion energy — target: `methods/xtb/repulsion.rs` (new, mirror `xtb/repulsion.f90`)
- [ ] Halogen bonding — target: `methods/xtb/halogen.rs` (new)
- [ ] Dispersion (D3/D4 — explicitly deferred) — target: `methods/xtb/dispersion.rs` (new)
- [ ] Full element coverage (only H–O hardcoded) — target: `methods/xtb/params.rs`, `methods/xtb/basis.rs::build_element_cgtos`

### 2.2 GFN2  ← `INTEGRAL_DEBUG_NOTES.md`
- [*] Shell-resolved Coulomb — `methods/xtb/coulomb.rs::build_coulomb_matrix_gfn2`, `build_shell_hubbard_matrix_gfn2`
- [*] Multipole integrals (dipole/quadrupole) — `methods/xtb/multipole_integrals.rs::build_cgto_basis`; `methods/xtb/scf.rs::build_multipole_interaction_matrices_0d`, `compute_multipole_potentials`, `add_multipole_to_h1`
- [*] CN-dependent damping — `methods/xtb/hamiltonian.rs::compute_cn_gfn2`; `methods/xtb/scf.rs::compute_coordination_numbers`, `compute_multipole_radii`
- [~] Parity: H2 PASS; N2 eigenvalues 0.36% off; HCOOH ~0.03% off — `tests/xtb_parity.rs::test_h2_gfn2_parity`, `test_n2_gfn2_parity`, `test_hcooh_gfn2_parity`, `test_h2_gfn2_scc_hamiltonian_parity`, `test_n2_gfn2_scc_parity`, `test_hcooh_gfn2_scc_parity`, `test_n_dipole_integrals_parity`, `test_single_dipole_integral_h2`
- [ ] Resolve N2 H1 residual (1.1e-4 at (2,2)) — target: `methods/xtb/coulomb.rs::build_coulomb_matrix_gfn2` / `scf.rs::build_scc_hamiltonian_with_thirdorder_gfn2`
- [ ] Resolve HCOOH H1 residual (9.1e-4) — target: same as above
- [ ] Suspected: gamma-matrix / third-order / integral cutoff — debug in `methods/xtb/coulomb.rs::thirdorder_potential_gfn2`, `multipole_integrals.rs`

---

## 3. QM/QM Multi-System Solver (CPU)  ← `rust_QMQM.md`

### 3.1 Core infrastructure
- [*] `Fragment` / `FragmentTemplate` encapsulation — `qmqm/fragment.rs::Fragment`, `FragmentTemplate::new`, `Fragment::from_template`
- [*] `MultiSystemSolver` with flattened global charge vector — `qmqm/solver.rs::MultiSystemSolver::new`
- [*] Zero-allocation hot SCC loop — `qmqm/solver.rs::solve_scc` (pre-allocated `charges`, `v_ext`, `q_out`, `residual`)
- [*] `FragmentNeighborList` (cell-list, O(N) centroid neighbor finding) — `qmqm/neighbor.rs::FragmentNeighborList::build`, `::of_frag`
- [*] `compute_v_ext()` — inter-fragment gamma polarization — `qmqm/solver.rs::MultiSystemSolver::compute_v_ext`
- [*] `build_all_h_scc()` — intra-fragment shifts + H_scc — `qmqm/solver.rs::build_all_h_scc`; `qmqm/shifts.rs::compute_intra_shifts`, `compute_intra_shift_atom`; `qmqm/fragment.rs::Fragment::build_h_scc`
- [*] `gather_charges` / `scatter_charges` — `qmqm/solver.rs::gather_charges`, `scatter_charges`
- [*] Simple + DIIS mixers — `qmqm/mixer.rs::SimpleMixer`, `DiisMixer`

### 3.2 Multi-fragment validation  ⚠️ CRITICAL GAP
- [*] Single-fragment parity (frag == full-system) for H2, N2, HCOOH (non-SCC) — `tests/qmqm_integration.rs::fragment_h2_matches_full_system_non_scc`, `fragment_n2_matches_full_system_non_scc`, `fragment_hcooh_matches_full_system_non_scc`
- [*] Single-fragment fixed-charge SCC parity — `tests/qmqm_integration.rs::h2_fixed_charge_scc_parity`, `n2_fixed_charge_scc_parity`, `hcooh_fixed_charge_scc_parity`
- [*] Single-fragment diagonalization / neutral charges — `tests/qmqm_integration.rs::fragment_h2_diagonalization`, `fragment_h2_fixed_neutral_charges`
- [*] Gamma self-consistency — `tests/qmqm_integration.rs::gamma_self_consistency`
- [ ] **2+ fragment SCC convergence test** — every test uses `vec![frag]` (1 fragment); target: `tests/qmqm_integration.rs::two_fragment_scc_parity` (new)
- [ ] **Inter-fragment `compute_v_ext` exercised & verified** — `qmqm/solver.rs::compute_v_ext` is currently a dead path in tests; target: `tests/qmqm_integration.rs::two_fragment_polarization`
- [ ] Polarization convergence: two polar fragments mutually polarizing — target: `tests/qmqm_integration.rs::two_water_polarization`
- [ ] Charge conservation across fragments (sum dQ = 0) — target: `tests/qmqm_integration.rs::charge_conservation_multi_frag`
- [ ] Scaling test: 100s–1000s of identical fragments (templating) — target: `tests/qmqm_integration.rs::many_fragment_scaling`; uses `FragmentTemplate` cloning
- [ ] Energy decomposition: intra vs inter fragment — target: `qmqm/solver.rs` (expose energy split); `tests/qmqm_integration.rs::energy_decomposition`

---

## 4. OpenCL GPU — Diagonalization  ← `GPU_Diagonalization_Test_Plan.md`

### 4.1 Kernels (`gpu_matrix_ops.cl`) & API (`gpu_matrix.rs`)
- [*] `batched_gemm` (tiled, row-major, batched in 3rd dim) — `qmqm/gpu_matrix_ops.cl::batched_gemm`; `qmqm/gpu_matrix.rs::GpuMatrixContext::batched_gemm`
- [*] `local_jacobi_blocks` (serial cyclic Jacobi, single thread) — `qmqm/gpu_matrix_ops.cl::local_jacobi_blocks`; `GpuMatrixContext::local_jacobi_blocks`
- [*] `local_jacobi_blocks_parallel` (row-parallel rotations) — `qmqm/gpu_matrix_ops.cl::local_jacobi_blocks_parallel`; `GpuMatrixContext::local_jacobi_blocks_parallel`
- [*] `scale_density_guess`, `purify_mcweeny`, `purify_tc2_*` — `qmqm/gpu_matrix_ops.cl::scale_density_guess`, `purify_mcweeny`, `purify_tc2_step`, `purify_tc2_one_batch`; `GpuMatrixContext::scale_density_guess`, `purify_palser_manolopoulos`, `purify_trace_correcting`
- [*] `trace_reduce`, `idempotency_reduce` — `qmqm/gpu_matrix_ops.cl::trace_reduce`, `idempotency_reduce`; `GpuMatrixContext::trace`, `idempotency_error`
- [*] `GpuMatrixContext` (context, buffer mgmt, kernel compile) — `qmqm/gpu_matrix.rs::GpuMatrixContext::new`, `buffer_from_slice`, `zero_buffer`, `read_buffer`; `MatrixKernelConfig::render_source`
- [*] `lowdin_transform` (H' = X^T·H·X, two GEMMs) — `GpuMatrixContext::lowdin_transform`
- [*] Brent-Luk block-Jacobi schedule — `qmqm/gpu_matrix.rs::brent_luk_rounds`

### 4.2 Tests (`tests/gpu_diagonalization.rs`) — 8/8 PASS
- [*] GEMM correctness (4×4) — `tests/gpu_diagonalization.rs::test_gpu_gemm_correctness`
- [*] Jacobi synthetic 8×8 (serial + parallel) — `tests/gpu_diagonalization.rs::test_gpu_jacobi_synthetic`
- [*] Diagonalize S from H2 (2×2), N2 (8×8) → S^{-1/2} — `tests/gpu_diagonalization.rs::test_gpu_jacobi_overlap_h2`, `test_gpu_jacobi_overlap_n2`
- [*] Löwdin transform on GPU (N2) — `tests/gpu_diagonalization.rs::test_gpu_lowodin_transform`
- [*] Full HC=SCε pipeline (H2, N2) — `tests/gpu_diagonalization.rs::test_gpu_full_diagonalization_h2`, `test_gpu_full_diagonalization_n2` (helper `gpu_diagonalize`)
- [*] Batched Jacobi (3× 4×4 in one launch) — `tests/gpu_diagonalization.rs::test_gpu_batched_jacobi`

### 4.3 Current Jacobi optimization (2026-09-06, awaiting USER acceptance)
- [~] `gpu_eigen.cl`: disjoint 2×2 pair-block update, 4 → 2 barriers/round; two-pass reference retained with `JACOBI_BLOCK_UPDATE=0`. GTX 1650 event benchmark at equal accuracy: N28/batch100 4.261 → 2.647 ms (1.61×); no end-to-end speedup claimed.
- [~] Rotation normalization refinement addresses measured f32 orthogonality drift without changing tolerances; N64 reconstruction error 4.47e-4 → 4.01e-5. New `gpu_eigen.rs` parity/profile tests pass through N64; existing `gpu_eigenproblem` 10/10 and `gpu_scc` 3/3 pass. Numerical derivation, benchmark protocol and handoff: `../chats/GPU_Optimization.chat.md`.
- [ ] Remaining: production Jacobi residual/exhaustion reporting; NVIDIA `assemble_pairs` resource failure (reproduced before optimization), replica>=128 metadata OOB, persistent kernel/workspace lifetimes. H-bond full-pipeline acceptance is blocked by assembly, not established by the passing CPU-H/S SCC tests.

### 4.4 Gaps
- [ ] HCOOH test (N=14, mixed species) — target: `tests/gpu_diagonalization.rs::test_gpu_full_diagonalization_hcooh`
- [ ] Block-Jacobi driver for N>64 (only subproblem kernel exists) — target: `qmqm/gpu_matrix.rs` (new driver using `brent_luk_rounds` + `batched_gemm` to apply rotations)
- [ ] Purification path tested vs CPU density matrix — target: `tests/gpu_diagonalization.rs::test_gpu_purification_*` (uses `purify_palser_manolopoulos` / `purify_trace_correcting`)
- [ ] GPU-side S^{-1/2} reconstruction (currently host-side `compute_s_inv_half`) — target: `qmqm/gpu_matrix.rs` (batched GEMM V·Λ^{-1/2}·V^T)
- [ ] Batched op with different N per fragment (padding) — target: `qmqm/gpu_matrix.rs` (pad + mask)
- [ ] Parallel Jacobi on 16×16, 32×32 — target: `tests/gpu_diagonalization.rs::test_gpu_jacobi_*_16`, `_32`
- [ ] f64 precision path (currently f32 only) — target: `qmqm/gpu_matrix_ops.cl` (templated f64 kernels, requires `cl_khr_fp64`)

---

## 5. OpenCL GPU — Hamiltonian Assembly  ← `DFTB_Hassembly_OpenCL.md`, `OpenCL_DFTB_optimization.md`

### 5.1 Design & kernels
- [*] Design document — `doc/prokop/DFTB_Reimplementation_Progress/DFTB_Hassembly_OpenCL.md`
- [*] `dftb_hamiltonian.cl` kernels — `methods/dftb/dftb_hamiltonian.cl::assemble_pairs`, `onsite_and_va`, `onsite_diagonal`
- [*] Pair-bucket sorted launch (by species-pair + block type 1×1/1×4/4×4) — `qmqm/gpu_prep.rs::build_pair_buckets`, `GpuPairBucket`
- [*] `__local` SK table caching — `methods/dftb/dftb_hamiltonian.cl::assemble_pairs` (loads `GpuSkTable` into `__local`)
- [*] Cubic B-spline interpolation (GPU, same controls as CPU) — `dftb_hamiltonian.cl` / `gpu_forces.cl` `cubic_interp_params` + analytic `cubic_weights_d1`. Host pack: `gpu_prep.rs` uses `fit_bspline_controls_zero_end` (same stopgap as CPU). Mio tables: original grid + r=0 dummy + 4 pad ≤ `SK_GRID_MAX=512` (no 64-point resample on mio).
- [*] Heterogeneous fragment support (prefix-sum offsets) — `qmqm/gpu_prep.rs::GpuFragment` (atom_off, h_base), `GpuBatch::from_fragments`
- [*] f32 throughout — all kernels in `dftb_hamiltonian.cl` + `gpu_matrix_ops.cl`

### 5.2 Host prep
- [*] `gpu_prep.rs` — pack fragments/pairs/SK/gamma into flat arrays — `qmqm/gpu_prep.rs::GpuBatch::from_fragments`, `build_global_species`, `pack_sk_tables`, `build_gamma_neigh`
- [*] `GpuFragment`, `GpuPairEntry` structs (match OpenCL layout) — `qmqm/gpu_prep.rs::GpuFragment`, `GpuPairEntry`, `GpuPairBucket`, `GpuSkTable`, `GpuGammaNeigh`
- [~] SK table packing — `gpu_prep.rs::pack_sk_tables`. Mio: full grid + pad (no resample). Resample-to-`SK_RESAMPLE_N` only if `n_grid+1+N_PAD_END > SK_GRID_MAX`. Old “H/S parity 1e-2 from 64-point resample” is **not** the current mio H-bond path (AT max\|dH\| `8.6e-8`).
- [*] Pair bucketing by species-pair + block type — `qmqm/gpu_prep.rs::build_pair_buckets`, `determine_block_type`, `extract_shell_old_or_new`, `n_orb_from_ang`
- [*] `gpu_prep` wired into `qmqm/mod.rs` — `qmqm/mod.rs:17 pub mod gpu_prep;`

### 5.3 Runtime  ✅ DONE (Wave 1, Agent_1)
- [*] OpenCL driver module (device init, buffer upload, kernel enqueue) — `qmqm/gpu_driver.rs::GpuDriver::new`, `::gpu_assemble_batched`
- [*] Compile `dftb_hamiltonian.cl` at runtime — `qmqm/gpu_driver.rs::GpuDriver::new` (Program::build)
- [*] Smoke test: build batch → upload → `assemble_pairs` → read back H/S — `tests/gpu_hamiltonian.rs::test_gpu_assemble_pairs_smoke`
- [*] H/S parity vs CPU (dense H-bond, mio, padded B-spline) — `tests/gpu_hbond_physics.rs`: H2/H2O/formic/AT/GC max\|dH\| `~1e-8`–`8.6e-8`. Older `gpu_hamiltonian.rs` 1e-2 numbers were the 64-point resample gap.
- [*] Multi-replica batched H assembly test — `tests/gpu_hamiltonian.rs::test_gpu_multi_replica` (10× H2); `gpu_hbond_physics.rs` batch=200 H2 (replica cap)
- [ ] Performance benchmark vs CPU — target: `tests/gpu_hamiltonian.rs::bench_gpu_assemble` (or `examples/bench_gpu.rs`)
- [~] 5 kernel bug fixes in `dftb_hamiltonian.cl` (onsite overflow, SK cache OOB, float4 cast, write_symmetric_4x4, rotate_4x4); later: `vload2` for 1×4 (NVIDIA alignment)
- [ ] **Fix SK resampling precision** — only for tables that still hit the resample branch (`n_gpu > SK_GRID_MAX`). Mio H-bond does not.

### 5.4 Known optimization opportunities (from `OpenCL_DFTB_optimization.md`)
- [ ] Replace `if (du<0) du=-du` with `fabs()`; pre-sort pairs by same-U — `methods/dftb/dftb_hamiltonian.cl::gamma_full` (L78-91); host sort in `gpu_prep.rs::build_pair_buckets`
- [~] **f32 γ / γ' when Hubbard U's are close** (mio N–H ΔU≈0.011): `Ua≠Ub` is two large terms that cancel. Force kernel now does γ' in f64 (`gpu_forces.cl::gamma_prime_full_f32`); AT/GC gamma-force rel `4e-7`. On-device `dftb_hamiltonian.cl::gamma_full` VALUE is still f32 — same cancellation if γ is rebuilt on GPU.
- [ ] Remove dead range-check branches in `cubic_interp_params` (host guarantees validity) — `methods/dftb/dftb_hamiltonian.cl::cubic_interp_params` (L111, L117-118); use `clamp()`
- [ ] Remove dead `if (base < 0)` in `interp_sk_*_indexed` — `methods/dftb/dftb_hamiltonian.cl::interp_sk_*_indexed` (L128, L137, L152)
- [ ] Precompute onsite diagonal on host (skip uncoalesced diagonal writes) — `methods/dftb/dftb_hamiltonian.cl::onsite_and_va` (L305-308); or separate kernel
- [ ] Pre-load `fragments[]` into `__local` memory — `methods/dftb/dftb_hamiltonian.cl::assemble_pairs` (L373)
- [ ] Ensure pair sort groups by replica then atom_i for coalesced V_a reads — `qmqm/gpu_prep.rs::build_pair_buckets` (sort key)

---

## 6. OpenCL GPU — Full SCC Cycle  ❌ NOT STARTED

> **Design (revised 2026-09-06):** see `GPU_MultiSystem_Design.md` decisions D2 (host-orchestrated
> device-resident), D8 (Brent-Luk Jacobi), D9 (S^{-1/2} on GPU), D11 (device-resident SCC),
> D15 (gamma precompute), D16 (H0/S separated from SCC inner loop).
>
> **Architecture:** H0/S/Gamma/X computed once per geometry. SCC inner loop is a sequence of
> cheap kernels enqueued by host, no PCIe traffic. Active mask skips converged systems.

### 6.1 Generalized eigenproblem on GPU (Stage 2)
- [*] **Brent-Luk parallel cyclic Jacobi kernel** (D8) — N/2 independent rotations per round; `jacobi_cyclic_local_batched` for N≤64; **direct cyclic Jacobi `jacobi_cyclic_global_batched`** (`qmqm/gpu_tiled_jacobi.cl`) for N>64 — pads to even JN, JN−1 rounds × JN/2 pairs, global `A←JᵀAJ`+`V←VJ`, f64 only for scalar c/s, relative pair-skip, ‖A_off‖/‖A‖_F<ε exit (all-skip round = continue, not converged). Replaced the ~16k-barrier tiled/strip path: 87×87 eigensolve ~83ms→~1.5ms
- [ ] **S^{-1/2} via Jacobi** (D9) — jacobi(S) → U·Λ^{-1/2}·U^T, returns λ_min(S) for precision monitoring — target: `qmqm/gpu_matrix_ops.cl::build_inv_sqrt_from_eig` (new)
- [ ] **Full-local batched GEMM** for N≤64 (§4.3) — load both matrices into `__local` once — target: `qmqm/gpu_matrix_ops.cl::matmul_full_local_batched` (new); benchmark vs `batched_gemm`
- [ ] **N+1 leading dimension** to avoid power-of-two bank conflicts — target: `qmqm/gpu_matrix_ops.cl` (JLD = N+1)
- [ ] **Odd N padding** (N→N+1 with dummy state) for Brent-Luk — target: `qmqm/gpu_matrix_ops.cl`
- [ ] Eigenproblem pipeline: H0/S → jacobi(S) → X → H'0 = X·H0·X → jacobi(H'0) → ε, C — target: `qmqm/gpu_driver.rs::gpu_solve_gevp_batched` (new)
- [ ] Parity vs CPU for H2, N2, H2O, CH4 eigenvalues + MO coefficients — target: `tests/gpu_eigenproblem.rs::test_*` (new)
- [ ] Benchmark: Brent-Luk vs `local_jacobi_blocks_parallel` at N=8,16,32,48,64, batch=1,10,100,1000 — target: `tests/gpu_eigenproblem.rs::bench_jacobi_*` (new)

### 6.2 Device-resident SCC (Stage 3, D11)
- [*] **Gamma precompute kernel** (D15) — dense N_atom×N_atom matrix per system, once per geometry — host-built, uploaded; `tests/gpu_scc_kernels.rs::build_gamma_matrix`
- [*] **Gamma matvec kernel** — V_A = G·Δq, batched — `qmqm/gpu_matrix_ops.cl::gamma_matvec_batched`; parity <2.3e-9
- [*] **H_scc_update kernel** (§4.4) — H = H0 + 0.5·S·(V_i+V_j), elementwise — `qmqm/gpu_matrix_ops.cl::h_scc_update_batched`; parity <3e-8
- [*] **Mulliken charges kernel** — q = diag(D·S), batched — `qmqm/gpu_matrix_ops.cl::mulliken_charges_batched`; parity <4.8e-7
- [*] **Residual + simple mixer kernel** — RMS = ||q_new - q_old||, q_mixed = α·q_new + (1-α)·q_old — `qmqm/gpu_matrix_ops.cl::residual_and_mix_batched`; parity <1.5e-8
- [*] **Density / W kernel** — `2 Σ_k occ[k]·s_k·C_k C_kᵀ`; `s_k=1` → D, `s_k=ε_k` → W. Same kernel (`gpu_matrix_ops.cl::build_density_masked_batched`). `GpuSccPlan::build_edm`.
- [*] **Frobenius trace + dot kernels** — for energy computation Tr(D·H0) and Σ Δq·V — `qmqm/gpu_matrix_ops.cl::frobenius_trace_batched`, `dot_batched` (new, Wave 3)
- [*] **Active mask** (§2.2) — `active[sid]` device buffer; all per-replica SCC kernels (jacobi, dq→V→H_scc, extract, occ, density, renorm/snorm, rayleigh, mulliken, mix, commit) early-out on `active[sid]==0`; converged replicas keep their full frozen state — `qmqm/gpu_scc_plan.rs` (`set_active`/`activate_all`); `batched_gemm` intentionally ungated (shared kernel)
- [*] **SCC loop driver** — host enqueues kernel sequence per iteration, minimal readback (RMS + occ_mask only) — `qmqm/gpu_scc.rs::gpu_solve_scc_batched` (new, Wave 3)
- [*] **CPU-driven DIIS mixer** — `gpu_solve_scc_batched_diis`, `gpu_solve_scc_batched_diis_warmstart` — DIIS on CPU driving GPU charge vectors. 13 iters vs 60-192 for simple mix.
- [*] **Warm-start + best-effort mode** — `gpu_solve_scc_batched_diis_warmstart` accepts separate init_q; `best_effort` flag returns per-system RMS for unconverged points
- [*] **Per-system RMS diagnostics** — reports 10 worst systems on nonconvergence
- [ ] **SCC optimization** (D16) — precompute H'0 = X·H0·X once, then ~1 GEMM per SCC iter — target: `qmqm/gpu_scc.rs` (optional optimization, after basic SCC works)
- [*] End-to-end GPU SCC parity vs CPU SCC — `tests/gpu_scc.rs`: H2O |dE|<3e-7, N2 |dE|<1e-6, 10× H2O |dE|<1e-6; `tests/hbond_gpu_scc.rs`: formic dimer 1D scan (21 pts, 28 orbs) |dE|<2e-5, |dq|<6e-6; `tests/formic_scan_plots.rs`: 1D (41 pts) |dE|<3.6e-6, 2D (21×21) 147/441 converged (CPU also fails on asymmetric pts)
- [ ] Per-replica data save (H0, S, H_scc, C, ε, D, q, E as f32 binary) — target: `qmqm/gpu_scc.rs::save_replica_data`
- [*] **Scan plotting** — `scripts/plot_formic_scan.py` + `tests/formic_scan_plots.rs` — 1D energy/charge/parity + 2D contour plots under `debug/formic_dimer_scan/`

### 6.3 Runtime refactoring (Stage 3.5, D14)
- [*] **Shared GpuRuntime** — context, device, queues, capabilities, program cache — `qmqm/gpu_runtime.rs`
- [*] **Cache Kernel objects** — `GpuSccPlan` + `GpuDftb`. W on device (same density kernel). `set_coords` refills pairs in place (no `GpuBatch` rebuild). `eval(want_forces)` is one finalize. Drive via `dftb_engine` + `scripts/test_gpu_dftb_molecules.rhai` (AT/GC/azaindole/replicas). `tests/gpu_dftb.rs` is H2O smoke only.
- [ ] **Profiling-enabled queue** for benchmarks — target: `qmqm/gpu_runtime.rs`

### 6.4 GPU f32 accuracy — strategy (Astra 2026-09-10), **not a verdict**

> **2026-09-16 re-measurement (`dftb_engine --release`, RTX 3090, mio-1-1, `gpu_measure`):** the 09-10 "floor" is gone — the limiter was **not** arithmetic but missing occupied-subspace repair (`occ_repair`: C′/c column renorm + Rayleigh ρ_k weights for E_band/W) and the warm-basis eigensolve. Measured vs CPU f64 `cpu_ref` at tol=1e-6:
>
> | system | N | \|dE\| Ha | max\|ΔF\| Ha/B | max\|Δq\| | SCC |
> |---|---|---|---|---|---|
> | H2O | 6 | 4.8e-9 | 2.2e-6 | 4.4e-7 | 8 it |
> | azaindole dimer | 84 | 1.4e-6 | 5.7e-6 | 5.2e-6 | 16 it |
> | GC | 86 | 5.3e-7 | 4.8e-6 | 3.3e-6 | 16 it |
> | AT | 87 | 1.05e-6 | 4.6e-6 | 5.0e-6 | 24 it |
> | diazaphenalene dimer | 120 | 1.2e-6 | 1.5e-5 | 6.2e-6 | 16 it |
> | DiTetraceno-helicene | 246 | 1.26e-6 | 8.8e-6 | 8.9e-6 | 16 it |
>
> AT/GC **converge** now (no 25-iter stall). GC smeared kT=0.005: \|dE\|=1.58e-6. batch=8 identical replicas: bit-identical E. Formic z-scan \|ΔΔE\| ≤1.2e-6.
> **GC N–H···N proton-transfer scan** (19 rigid pts, d=1.0–1.9 Å, kT=0.002, `tests/gpu_hbond_physics.rs::test_gc_ptscan_pes_forces_vs_cpu`): PES **shape** error max \|ΔΔE\|=3.7e-6 Ha (**0.10 meV**), barrier err 0.068 meV on a 39.7 kcal/mol barrier; forces max\|ΔF\|=5.5e-6 Ha/Å, projected scan force err 2.1e-6. The absolute error varies 1.4e-7–3.5e-6 along the scan → mostly a smooth offset, not fully constant. Detail: `f32_floor_dense_hbond.md` §3.2.
> **20×20-scan throughput** (`tests/gpu_scc_bench.rs::test_gpu_scc_scan400_benchmark`, batch=400 distinct geometries, kT=0.002, tol=1e-6, vs sequential `DftbCpu`): azaindole 218 ms/solve → 1834 sys/s (22×); GC 434 ms → 923 sys/s (12×, 80 iters — slowest-replica bound); AT 253 ms → 1578 sys/s (21×); diazaphenalene 838 ms → 477 sys/s (11×); DTH (N=246) 7.7 s → 52 sys/s (8.5× — direct Jacobi O(N³)/replica dominates, **not** saturated). batch=1 GPU loses (0.5–0.9×): launch overhead. Full table: `reports/2026-09-16_dense_gpu_pes_forces_benchmark.md`.
> **Root cause found:** N≈85 batch-400 gain ≈ 82–92× = SM count → ~1 WG/SM, one-WG-per-replica direct Jacobi at CPU speed per matrix; warm launches do 0 sweeps yet `scc.jacobi` dominates (fused Fermi tail + prologue machinery); WG=512 tuned on batch=1. Optimization work order: `HBond_Relaxed_Scan_GPU.manifest..md` §16 (Fermi split, WG∝N, active_ids compaction, new `jacobi_block_1wg` side-by-side solver).
>
> **2026-09-22 — read before more dense-solver work.** The scan ratios in the paragraph above are the pre-resident-Jacobi baseline (~8–22× one CPU thread). Resident Jacobi later reached ~25× on GC and block Jacobi ~21× on DTH; that is still short of the **100×** bar, and Jacobi is round-latency-bound at ~5 % of peak. Standing order, the purification record, and which notes are still evidence: `tasts/HBond_Relaxed_Scan_GPU/Dense_Multi_Performance.md`. The bold commutator geometry step (~8–14× Jacobi, stable, not converged to the SCC density): `tasts/HBond_Relaxed_Scan_GPU/Bold_Step_Accuracy.md`.
> **Levers A/B on GC:** occ_repair off → \|dE\|=2.4e-3 (critical); JACOBI_PREC 0→1→2 → 5.3e-7/1.05e-6/1.6e-6 (f64 Jacobi does **not** help — eigensolver is not the residual limiter). SCC floor: GC reaches the bit-exact f32 fixed point (rms=0) at tol≤1e-8, H2O plateaus at ~1e-7; but \|q_D−q_cpu\| stays ~3–9e-6 — the converged fixed point itself is offset by f32 assembly (max\|ΔS\| up to 9.9e-6 at N=246) and the γ-spline, **not** by eigensolver noise. Scripts: `debug/diag_f32_*.rhai`.

> **Kickstart ≠ floor.** Package 1 made residuals and two cheap f64 islands honest. Package 2 then **measured**: AT `|dE|` is `δ_CH`, not frozen `δε_occ`. Löwdin Newton and f32 GEMM Kahan are in; Kahan does not cut `δ_CH`. Keep H/S/D/C/W **f32**. Do **not** all-f64 matrices. Do not re-enable f64 `batched_gemm`.
>
> **2026-09-11 GPT 5.6 dense review (`e965ae00`) — active order:** `δ_CH` is probably **Jacobi C′ orthonormality loss** (`||C'ᵀC'−I||~2e-6`), not a precision wall — decompose per-column before accepting any floor. Strip the broad FP64 out of O(N³) Jacobi (FP32-FMA + 4 accumulators); move `repair_lowdin_x` to GPU GEMMs; device-resident geometry; fix FIRE then GPU. Full work order + FP32 policy table: `tasts/HBond_Relaxed_Scan_GPU/HBond_Relaxed_Scan_GPU.manifest..md` **§0.7 + §12**.
> Detail + dense task boxes: `tasts/HBond_Relaxed_Scan_GPU/HBond_Relaxed_Scan_GPU.manifest..md` §0.6.
> Review: `reports/2026-09-10_gpu_accuracy_physics_performance_second_review.md` (§5 budget, §8 experiment order, §9 decision).
> Old “floor” map (treat as hypothesis, not law): `topical_audit/f32_floor_dense_hbond.md`. Sparse: other agent, `f32_floor_sparse.md`.

**What we are optimizing:** wall time to an **accepted physical accuracy** (meV barriers, consistent ΔE and F), not f32 FLOP/s and not a green smoke test.

#### 6.4.0 Do-not (precision policy)
- [*] Matrices stay f32 — do not convert H/S/D/C/W to f64
- [*] γ' force stays an f64 island until a stable equal-U rewrite exists — `gpu_forces.cl::gamma_prime_full_f32`
- [ ] f64 `batched_gemm` — tried, **reverted** (changed the nonlinear SCC, mixer blew up). Do not re-enable without **frozen-H** evidence that GEMM residual is the limiter
- [ ] All-f64 Jacobi / all-f64 GEMM as production default
- [ ] Treat AT `|dE|~2e-5` / charge rms `~1e-6` as a proven f32 law (that was SCC-then-compare-ε, stale `E_h0=q0·V`, and mixer L2 vs RMS mixed together)
- [ ] Kahan on `Tr(D·H0)` as a first guess (F2: the 7e-5 was C/ε, not the Frobenius sum)
- [ ] “Atomic Kahan” (independent atomics on sum+correction is not a coherent compensated update)

#### 6.4.1 Package 1 — contracts + cheap f64 islands `[kickstart, 2026-09-10 NVIDIA 3090]`
Honest numbers first. Cheap: energy is a few scalars; DIIS is ≤11×11. Drive `dftb_engine` + `scripts/test_gpu_dftb_molecules.rhai`.

- [*] f64 energy total (band sum already f64; do not cast to f32 before E_rep) — `GpuSccPlan::energy_from_state`, `GpuDftbEval.energy: Vec<f64>`
- [*] Finalize Mulliken `q_D`; print true RMS/`q_max` of `q_D−q_in` (do not call “converged” from mixer rms alone) — `GpuSccPlan::finalize`, `gpu_eval`
- [*] DIIS: n<2 → α-mix (not 1-vector undamped); RMS=`√(Σres²/n_atoms)`; Gram+GE in f64, scale B before the 1-constraint; small pivot / non-finite / `|Σc−1|>tol` → α-mix + print, never silent `c_i=0` — `gpu_matrix_ops.cl::diis_step_batched`
- [*] `set_coords` resets DIIS; `λ_min(S)≤1e-6` fails loud (no silent `rsqrt` clamp as success); missing Hubbard U fails; odd/charged `n_el` rejected
- [*] H2O DIIS history cap `min(10,n_atoms)` at `GpuSccPlan::new` (specialize `DIIS_MAX_HIST`; local scratch = workgroup, not `n_atoms`). H2O: hist=3, **6 iters** (was 19), one pivot fallback at n=3, `|dE_GPU−CPU|=4.0e-7`. AT hist still 10 (`n_atoms=30`) — stall unchanged
- [~] AT/GC still stall ~25 iters (mixer rms ~1.5e-6, finalize `q_rms` ~1e-6). Residual is now honest — **not solved**. Frozen-H shows this is **not** Jacobi arithmetic

Measured kickstart (f64 Ha): H2O −4.076143626124 (`q_rms` 1.18e-6); AT −44.626055076718 stall; GC −44.921077474952 stall; azaindole −38.090388506651.

#### 6.4.2 Package 2 — **measure** before arithmetic `[done 2026-09-10 NVIDIA 3090 --release]`
Hold the electronic map fixed. Drive `dftb_engine` + `scripts/test_gpu_dftb_measure.rhai` (`GpuDftb::measure`, `scc_mix`). Frozen `max|δε_occ|` ≪ AT `|dE|`.

- [*] **Frozen-H:** GPU-rounded `H_scc`/`S` on host Löwdin+GEVP vs GPU Jacobi — `GpuDftb::measure`
  - H2O N=6: `||HC−SCε||_max=2.78e-7`, `||CᵀSC−I||_max=3.50e-7`, `max|δε_occ|=2.09e-7`, `||P_gpu−P_round||_F=6.91e-7`, `λ_min(S)=0.421` `λ_max=1.773` cond=4.21
  - AT N=87: `||HC−SCε||_max` all=2.09e-6 occ=1.02e-6, `||CᵀSC−I||_max=5.04e-6`, `max|δε_occ|=1.35e-6`, `||P||_F=1.67e-5`, `λ_min=0.301` `λ_max=2.055` cond=6.82
- [*] Representation vs CPU f64 assembly (same geometry): H2O `max|ΔH0|=4.43e-8` `max|ΔS|=3.21e-8`; AT `max|ΔH0|=2.87e-7` `max|ΔS|=4.78e-7`. AT `|dE_GPU−CPU|=3.25e-5` is **~20×** frozen `δε_occ` — not the Jacobi-vs-host-ε floor
- [*] Mixer A/B on **unchanged** kernels (H2O, reset `q0` each time): mix=0 GPU DIIS **hist=3, 6 it** E=−4.076143193990 `q_rms=8.4e-7`; mix=1 simple 28 it `|ΔE|=2.8e-7`; mix=2 host f64 DIIS 17 it `|ΔE|=1.9e-7` `q_rms=3.53e-7`. AT mix=0 still stalls 25 it rms=1.68e-6 (hist=10)
- [*] Energy identities from the **same** arrays: H2O `δ_eig=1.5e-7` (`δ_CH=1.8e-7`, `δ_D=−3e-8`, `||D−2CCᵀ||_F=9e-8`). AT `δ_eig=4.62e-5` = **`δ_CH=4.56e-5` + `δ_D=5.9e-7`** — band vs `CᵀHC`, not a noisy `Tr(DH)` / density kernel. AT `rms(q_D−q_cpu)=6.1e-6` `max=1.2e-5`
- [*] H2O forces vs CPU on `GpuDftb` (full SCC→F): `max|F_gpu−F_cpu|=1.56e-6` at `max|F|=6.85e-2`. AT forces also match (`5.78e-6` at `8.49e-2`) despite energy `|dE|=3e-5`
- [*] Relative `ΔE` formic dimer (translate atoms 5–9 by z=0,0.2,0.4,0.6,0.8 Å): `|E_gpu−E_cpu|` 2–8e-6 Ha; `|ΔE_gpu−ΔE_cpu|` vs z=0: **0, 1.54e-5, 9.60e-6, 1.05e-5, 2.27e-6 Ha** before Newton. After Newton: max `|ΔΔE|=4.6e-6 Ha`
- [ ] Translation / origin: recenter replica in host f64 before f32 upload (absolute coords vs pair `r` can disagree far from origin)

**Verdict:** AT `δ_eig` is `E_band − 2Σ CᵀHC`, not `Tr(DH)` (`δ_D=6e-7`). GPU DIIS hist cap is in for H2O. Löwdin Newton and f32 GEMM Kahan are in (6.4.3). Next: AT stall, Jacobi `C'` residual, origin recenter. Forces stay ~1e-6 Ha/Å vs CPU. Do not require AT `|dE|<1e-5`.

#### 6.4.3 Package 3 — arithmetic, **only where 6.4.2 shows accumulation**
Candidate order (cheap → expensive). Benchmark occupancy/spills, not FLOP counts. One kernel at a time.

- [ ] f32 FMA + several independent accumulators, then a balanced combine (GEMM / SpGEMM / density)
- [*] Compensated combine of **tile/block partial sums** — f32 Kahan across K in `batched_gemm` (`gpu_matrix_ops.cl`). H2O/formic bit-identical vs Newton-only. AT `δ_CH` 4.71e-5→5.03e-5 (**not** the limiter). `|dE|` 3.36e-5→2.79e-5 is cancellation. No DIIS blowup. **Not** f64 GEMM (still reverted)
- [ ] Full compensated dots (Kahan / Ogita–Rump–Oishi) **only** in kernels/rows the frozen residual still flags — leftover is Jacobi `C'`, not GEMM
- [ ] f64 accumulation as a **reference** and a selective production option — not the global default
- [*] Metric repair **once per geometry** — `repair_lowdin_x`: `M=I+E` → `X←X(I−E/2)`, skip writeback if `e1≥e0` or `e0<1e-8`. AT `||XᵀSX−I||` 2.9e-6→2.0e-7; after SCC leftover metric is `||C'ᵀC'−I||~2e-6`. Formic `|ΔΔE|` 1.54e-5→4.6e-6
- [ ] Occupied-subspace repair (S-orthonormalize + tiny projected eigen) — **this is the remaining `δ_CH` candidate**; D/W must stay consistent with the repaired C. **Concrete spec: manifest §12 D1–D4** — decompose `δ_CH` first (per-column `cᵀSc`, `ρ_k=cᵀHc/cᵀSc`), then occupied-column renorm `C'←C'/‖C'‖`, then one polar step `C_o'←C_o'(3I−C_o'ᵀC_o')/2`; E/W via `H_o=C_oᵀH_sccC_o` if columns are mixed
- [ ] γ **value** (`dftb_hamiltonian.cl::gamma_full`): stable equal-U expansion + cached species-pair coeffs. Do not just widen the equal-U threshold. Dense SCC currently uploads host G — that does not certify on-device γ
- [ ] Force scatter: pair-owned contributions + atom-owned gather (or fused non-SCC+shift), not atomic Kahan

#### 6.4.4 Jacobi / overlap (already a large f64 island — profile first)
Tiled Jacobi (`gpu_tiled_jacobi.cl`) already does f64 inner sweeps, compound 2×2 updates, and strip products. Treating it as “f32 plus a scalar island” understates the cost (thousands of inner barriers at N=87).

**2026-09-11 review (manifest §12 D2):** the broad f64 is a throughput bug, not a safety net — ~1.29M double block-updates per pivot. Benchmark exactly 3 modes (pure FP32-FMA / FP64 scalar `c,s` only / current broad-FP64 reference) reporting event time + residual + orthogonality + AT ΔE. Strip dots → 4 independent FP32 FMA accumulators (not Kahan, not f64).

- [*] Surface Jacobi residual + stop reason (rel off-diag / stagnation / exhaustion). **DONE 2026-09-13 (R5):** `jacobi_diag` per-replica {off, off/‖A‖_F, stop, sweeps} + `report_jacobi*` host warnings; n≤256 capacity guard (accept 256/253, reject 260); NaN-safe pivot skip; `RUST_DFTB_JACOBI_SWEEPS` now reaches `MAX_CSWEEPS` on the production direct kernel; `test_direct_jacobi_eigen_quality` (via new public `gpu_eigen::direct_jacobi_batched`) — N=65..256 boundary/odd/capacity all stop=0, res ≤1e-5, orth ≤1.6e-7, eig parity within Weyl bound; clustered/repeated/zero-block/all-zero adversarial batch clean. Do not treat a **zeroed** off-diagonal as a solved eigenproblem
- [ ] Profile kernel time, outer sweeps, local/private, spills, batch util **before** cutting inner sweeps or demoting f64 strips
- [ ] Then: adaptive inner work vs current f64 reference; f32/FMA or compensated strips only with independent `||HC−SCε||`
- [ ] `||UᵀU−I||` and `||HC−SCε||` as standing diagnostics (old D10) — `gpu_eigen.rs` / script prints, not a new cargo test crate
- [~] `λ_min(S)` fail-loud on `GpuSccPlan::set_geometry` / `new` (≤1e-6). Still want the number printed, not only a crash
- [ ] `repair_lowdin_x` CPU f64 serial GEMMs per replica → 3 GPU f32 GEMMs (`M=XᵀSX`, `X←X(3I−M)/2`, no re-symmetrization); then X reuse across FIRE steps — manifest §12 D5–D6

#### 6.4.5 Engine honesty (not an f32 problem)
**Current dense review/work order:** `tasts/HBond_Relaxed_Scan_GPU/HBond_Relaxed_Scan_GPU.manifest..md` **§14** (hard architecture invariants I1–I14 + work order W1–W13; supersedes §13's completed items; §13 remains the state-contract record). Non-negotiables now also in `AGENTS.md`: no atomics (gather-only forces), zero hot-loop alloc/compile, no implicit fallbacks, minimal kernel launches, no per-iter host sync, device-resident Fermi/FIRE, energy piggybacked on forces. Sparse is out of scope.
- [*] Device FIRE x/v/F and distance constraint implemented; dt/alpha/n_pos remain host f64. **2026-09-13 (R3/R4):** kick–drift fixed (no more double acceleration; GC relax converged max|F|=8.08e-4 in 45 steps, F parity vs CPU 8.1e-6); one-step algebra verified (`test_gpu_dftb_fire_one_step_algebra`: Δx=0.49·F, max dev 1.4e-8 Å — old formula predicted 0.735·F); frozen DOFs excluded from all FIRE reductions; mobility-weighted constraint projection; input/finiteness validation + `test_gpu_dftb_constraint_and_frozen`. OPEN: full-loop allocations/readbacks (R6), per-step tangent-velocity test.
- [ ] `md_step` is not velocity-Verlet (missing half-kick) — rename or fix
- [*] `relax` returns **final** rms and explicit convergence/exhaustion/failure; `stalled` is reported, not ignored. **DONE 2026-09-13 (R2)** — returns (steps, final max|F|, final rms, converged); `dftb_engine` updated.
- [*] Per-system SCC mask + masked retry: re-solves only failed replicas; non-failed replicas keep state AND status. `test_gpu_dftb_masked_retry_isolation`: untouched replica's energy bitwise identical; exhausted SCC → honest Failed + parked. **DONE 2026-09-13 (R2).** Open: real failed→warm-start trigger test.
- [*] W now built under a dedicated `state_ok` mask via `k_edm` — early-converged replicas get fresh EDM; batched-vs-solo force parity max|ΔF| = 2.98e-8 (kT=0) / 8.94e-8 Ha/Å (kT=0.002), was 0.585. **DONE 2026-09-13 (R1)**, `test_gpu_dftb_edm_fresh_mixed_convergence`.
- [ ] Optional: fuse neighbor+G in one GPU kernel (same O(n²) distances; SK stays) — superseded by §12 D7 (device-resident geometry)

#### 6.4.6 Sparse (other agent — do not “fix f32” here by accident)
- [ ] `run_scc` is not an SCC loop; `purify_h` rebuilds Z every iter (geometry-independent work inside SCC)
- [ ] Host dense W from K; TC2 idempotency without trace
- [ ] Device NS: re-verify `||ZS−I||` on the exact `dftb_engine` path before raising precision
- [ ] Gate G / Hessian: stopping error vs arithmetic; G3 fixture is **not** tetrahedral
- [ ] SpGEMM compensation: many-block row accumulation first, not the 4-term 4×4 product

---

## 7. OpenCL GPU — Multi-System Parallelization  ⚠️ IN PROGRESS

> **Full design doc:** `GPU_MultiSystem_Design.md` (revised 2026-09-06, decisions D1–D17).
> **Architecture:** System = batch index, each kernel chooses its own parallelization.
> Host-orchestrated, device-resident SCC. Active mask for convergence divergence.
> f32 only. Homogeneous templates for scan/NEB.

### 7.1 Design decisions — RESOLVED (see `GPU_MultiSystem_Design.md` §9)
- [*] **D1:** ~~1 WG = 1 system~~ → System = batch index, each kernel chooses mapping ✓
- [*] **D2:** ~~host-driven vs mega-kernel~~ → Host-orchestrated, device-resident (no readback) ✓
- [*] **D3:** ~~purification O(N²)~~ → Corrected: O(N³); Jacobi primary, purification optional ✓
- [*] **D4:** Batched contiguous for homogeneous; pad for heterogeneous ✓
- [*] **D5:** Binary f32, save at every scan point ✓
- [*] **D6:** `inter_fragment_vext` kernel, defer until independent path works ✓
- [*] **D7:** ~~breaks at 50 atoms~~ → Corrected: 256-thread WG strides over 4950 pairs; real constraint is local memory for eigensolver ✓
- [*] **D8:** Brent-Luk parallel cyclic Jacobi — NEW ✓ (designed, not implemented)
- [*] **D9:** S^{-1/2} on GPU via Jacobi — NEW ✓ (designed, not implemented)
- [*] **D10:** f32 only, monitor precision — NEW ✓ (policy set)
- [*] **D11:** Device-resident SCC pipeline — NEW ✓ (designed, not implemented)
- [*] **D12:** System vs Fragment distinction — NEW ✓ (defined)
- [*] **D13:** Homogeneous template architecture — NEW ✓ (designed, not implemented)
- [*] **D14:** Runtime refactoring (shared GpuRuntime, cached kernels) — NEW ✓ (designed, not implemented)
- [*] **D15:** Gamma precompute as dense matrix — NEW ✓ (designed, not implemented)
- [*] **D16:** H0/S separated from SCC inner loop — NEW ✓ (designed, not implemented)
- [*] **D17:** Geometry preprocessing on GPU — NEW ✓ (designed, not implemented)

### 7.2 Independent replicas (scan / NEB / MD ensemble) — no inter-system coupling
- [*] Batched H-assembly: N replicas in one kernel launch — `qmqm/gpu_driver.rs::gpu_assemble_batched`; `tests/gpu_hamiltonian.rs::test_gpu_multi_replica` (10× H2)
- [ ] Batched diagonalization across replicas (Brent-Luk Jacobi, D8) — target: `qmqm/gpu_driver.rs::gpu_solve_gevp_batched`; test `tests/gpu_eigenproblem.rs::test_batched_diag_multi_replica`
- [ ] Batched independent SCC (device-resident, D11) — target: `qmqm/gpu_driver.rs::gpu_solve_scc_batched`; test `tests/gpu_scc.rs::test_gpu_scc_independent_h2o`
- [ ] Per-replica data save (H0, S, H_scc, C, ε, D, q, E as f32 binary) — target: `qmqm/gpu_driver.rs::save_replica_data`
- [ ] Rigid scan driver — target: `examples/scan.rs` (sweep coordinate → batched SCC → energy curve)
- [ ] NEB driver (spring forces + image update on host) — target: `examples/neb.rs`
- [ ] Scan test: H2 bond scan 0.5–3.0 Å, 20 points vs CPU — target: `tests/scan.rs::test_h2_bond_scan`
- [ ] Scaling benchmark: 100, 1000 replicas — target: `tests/gpu_multi.rs::bench_independent_replicas`

### 7.3 Scheduling benchmark (Stage 5)
- [ ] Compare: (A) giant batch, (B) microbatches 16/32/64/128, (C) per-system, (D) multi-queue, (E) microbatches on multiple queues — target: `tests/gpu_sched.rs` (new)
- [ ] Synthetic convergence distributions: uniform, mild spread, bad tail — target: `tests/gpu_sched.rs`
- [ ] Measure GPU event time, host wall time, systems/second — target: `tests/gpu_sched.rs`

### 7.4 QM/QM electrostatic coupling — inter-fragment polarization (Stage 8)
- 2026-12-23 (awaiting user confirmation): CPU prototype with propagated charges, no coupled SCC loop — `methods/dftb/dftb_cpu.rs::eval_carried_charges`, `v_ext`, `qmqm/xl_charges.rs`, `tests/md_shadow.rs::coupled_waters_shadow_md`. GPU: single-fragment shadow MD only; step without eigensolver in `qmqm/gpu_shadow.{cl,rs}` (carried orbitals, periodic frame refresh; coupling still missing on the GPU). Nanocrystals: full GPU MD step with occupied orbitals only, `methods/sparse/shadow_solid.{rs,cl}`, tested to 1 ps (Si279 5.7 ms/step, C247) and 225 fs (Si849 78 ms/step, GTX 1650).
- 2026-12-23 (awaiting user confirmation): the same on the GPU — `GpuDftb::couple_replicas` + `shadow_step`, `qmqm/gpu_couple.{cl,rs}`; two waters match f64, droplets of 512 (1 ps) and 4096 waters (30 fs). Lennard-Jones only between listed elements, no periodic images. Crystals start without diagonalization: `ShadowSolid::from_guess`. Report §9.
- [ ] `inter_fragment_vext` OpenCL kernel (D6) — target: `qmqm/gpu_matrix_ops.cl::inter_fragment_vext` (new)
- [ ] System/Fragment architecture (D12) — target: `qmqm/gpu_driver.rs` (System = convergence unit, Fragment = diagonalized block)
- [ ] GPU SCC with inter-fragment coupling — target: `qmqm/gpu_driver.rs::gpu_solve_scc_qmqm`
- [ ] Two-water polarization test on GPU — target: `tests/gpu_qmqm.rs::test_two_water_polarization` (compare vs CPU `MultiSystemSolver::solve_scc`)

### 7.5 Heterogeneous QM/QM (mixed fragment sizes, Stage 8)
- [ ] Grouped batched: group fragments by template (D13), one kernel per group — target: `qmqm/gpu_prep.rs::GpuBatch::grouped_from_fragments`
- [ ] Multi-command-queue overlap for inter-group parallelism — target: `qmqm/gpu_driver.rs`
- [ ] Scaling benchmark: 1000s of fragments — target: `tests/gpu_multi.rs::bench_1000_fragments`

---

## 7.5 Sparse BSR4 Purification + Frontier Orbitals  ← `topical_audit/sparse_tc2_purification.md`, `topical_audit/davidson_eigensolver.md`

### 7.5.1 BSR4 sparse matrices
- [*] BSR4 layout (4×4 atom blocks, CSR, symmetric storage) — `methods/sparse/bsr4.rs::Bsr4Matrix`
- [*] Geometric + full masks for sparsity — `methods/sparse/bsr4.rs::build_geometric_mask`, `build_full_mask`
- [*] Dense ↔ BSR4 conversion — `methods/sparse/bsr4.rs::from_dense`

### 7.5.2 GPU TC2 purification
- [*] Newton-Schulz `Z ≈ S⁻¹` — `methods/sparse/gpu_sparse.rs` (OpenCL)
- [*] Spectral bound estimation — `methods/sparse/gpu_sparse.rs`
- [*] TC2 purification loop with idempotency residual `R_I` — `methods/sparse/gpu_sparse.rs`, `sparse_bsr4_purification.cl`
- [*] Sparse Mulliken charges from `KS` diagonal blocks — `methods/sparse/gpu_sparse.rs::mulliken`
- [*] Convergence history export — `SparseResult.history`, Rhai `save_convergence`
- [*] Parity vs dense + DFTB+ on benzene/coronene/circumcoronene (max\|Δq\| < 6.5e-5 e) — `scripts/compare_rust_vs_dftbplus.py`
- [*] **Device-resident sparse workspace** (2025-09-22) — `GpuBsrStructure`, `GpuBsrMatrix`, `SparsePurifyWorkspace` with persistent device buffers, cached kernel handles, exactly 2 SpGEMMs per TC2 iteration (down from 5), 0 matrix host transfers per iteration, 1 scalar read for trace/branch. Bitwise-identical parity vs old host-roundtrip path verified. — `methods/sparse/gpu_sparse.rs`, `tests/gpu_sparse_bsr4.rs::test_tc2_dev_vs_host_parity`, `test_tc2_dev_resident_convergence`
- [*] **Jacobi stopping fix** (2025-09-22) — separated `PAIR_SKIP_TOL` (1e-12) from `JACOBI_TOL` (1e-7), added 3-sweep stagnation detection. Fixes the "20 sweeps but 12 are useless" problem. All 10 eigen + 3 SCC tests still pass. — `qmqm/gpu_eigen.cl`, `qmqm/gpu_eigen.rs`

### 7.5.3 Davidson partial eigensolver
- [*] Generalized Davidson `H C = S C ε` with S-orthonormalization — `methods/sparse/davidson.rs::davidson_generalized`
- [*] Diagonal preconditioner with regularization for near-degenerate states — `methods/sparse/davidson.rs`
- [*] Subspace restart when `m > max_subspace` — `methods/sparse/davidson.rs`
- [*] Unit test vs dense `SymmetricEigen` — `methods/sparse/davidson.rs::tests::test_davidson_vs_dense_small`
- [*] Rhai exposure `davidson_homo_lumo(name, n_target)` — `bin/dftb_engine.rs`
- [*] Validated on benzene (3 iters, match to 1e-10 Ha)
- [~] **Coronene/circumcoronene: does not converge** — diagonal preconditioner insufficient for dense near-degenerate frontier manifolds. Needs SSOR/ILU or shift-invert. See `topical_audit/davidson_eigensolver.md`

### 7.5.4 DFTB+ Fortran parity harness
- [*] `scripts/run_dftbplus_ref.py` — generates HSD, runs DFTB+, parses `detailed.out` + `band.out` (eV→Ha)
- [*] `scripts/plot_charges_homo_lumo.py` — spatial charge map + HOMO-LUMO levels
- [*] `scripts/compare_rust_vs_dftbplus.py` — numerical parity report
- [*] End-to-end on benzene/coronene/circumcoronene: dense charges match to machine precision, eigenvalues to ~2e-6 Ha

### 7.5.6 Wavefunction projection (real-space grid)
- [*] `SccResult.eigenvectors` field added (norb × norb MO coefficient matrix)
- [*] Rhai `save_eigenvectors(name, path)` — exports geometry + eigenvectors + eigenvalues to TSV
- [*] Rhai `save_hs_matrix(name, path)` — exports H_scc + S matrices for sparse iterative eigensolving
- [*] `scripts/plot_wavefunctions.py` — projects MOs onto 2D grid via pyBall OpenCL `GridProjector` + STO basis
- [*] `scripts/sparse_homo_lumo.py` — Chebyshev filter + Rayleigh-Ritz iterative eigensolver (from NumericalMathPlayground) for sparse HOMO/LUMO
- [*] `scripts/compare_homo_lumo_3way.py` — 3-way comparison: dense vs sparse(Cheb+Ritz) vs Fortran
- [*] Validated on benzene/coronene/circumcoronene (eigenvalues + wavefunction contour plots)
- [*] k-resolved Bloch slice `project_bloch_points` (DFTB+ AO order, phase `exp(−i 2π k·n)`). GPU vs float32 CPU spline ~1e-8; Bloch theorem at graphene K ~1e-7. Guide: `userguide/bloch_slice.md`.
- [ ] Numerical parity vs DFTB+ waveplot cube files (visual only so far)
- See `topical_audit/wavefunction_projection.md`

### 7.5.5 Open issues
- [ ] Davidson: stronger preconditioner for degenerate systems (SSOR/ILU or CheFSI)
- [ ] Davidson: wire to sparse BSR4 matvec operator (avoid densification)
- [ ] BSR4: variable block size or dense fallback for H atoms
- [ ] Fermi temperature alignment between Rust and DFTB+ (currently ~2e-6 Ha eigenvalue diff)

---

## 7.6 Sparse Nanocrystal Vibrations (Si/H)  ← `tasts/Sparse_Nanocrystal_Vibrations/`

> **Manifest:** `tasts/Sparse_Nanocrystal_Vibrations/Sparse_Nanocrystal_Vibrations.manifest.md`
> **Report:** `tasts/Sparse_Nanocrystal_Vibrations/Sparse_Nanocrystal_Vibrations.report.md`
> **Master task:** `tasts/Sparse_Nanocrystal_Vibrations/Sparse_Nanocrystal_Vibrations.tasks.md`
> **Topical audit:** `topical_audit/sparse_nanocrystal_vibrations.md`
> **GPT-5.6 review:** `tasts/Sparse_Nanocrystal_Vibrations/Sparse_Nanocrystal_Vibrations.chat.md` line 2064+ (22 issues + 10-step plan)

Experimental screened GPU Hessian response (complete masks, <=64 atoms): [plan and parity results](../tasts/Sparse_Nanocrystal_Vibrations/Hessian_Response.plan.md). No large-system speed claim.

**2026-12-13 — matrix-free paradigm shift:** contour-resolvent full-SCC Hessians (`methods/sparse/resolvent.{rs,cl}`) + OMM central/FIRE/MD engine (`methods/sparse/omm.{rs,cl}`) replace masked-SpGEMM purification with SpMM-only algebra on the exact `M_HS` pattern. Parity vs dense f64 FD verified (SiH₄ 0.023 / Si₁₀H₁₆ 0.009 / Si₃₅H₃₆ 0.066 cm⁻¹ RMS spectrum; smeared metals via Matsubara contour). 279-atom Si-NC: all 837 full-SCC columns in ~6 s (~7 ms/col); the earlier "vs ~82 min" was an estimate for finite differences, see next paragraph. Report with theory, unfiltered benchmarks and skepticism audit: [`reports/2026-12-13_matrix_free_resolvent_omm_gpu.md`](../reports/2026-12-13_matrix_free_resolvent_omm_gpu.md). Open: dense OMM orbital/overlap ceiling (~1,000–1,500 atoms), dense χ/Hessian storage, host eigensolve wall, no spatial truncation of response vectors yet, `OmmDftbEngine`↔`SparseDftb` consolidation.

**2026-12-22 — review, dense analytic Hessian, fail-loud fixes (awaiting user confirmation):** `methods/dftb/hessian_dense.rs` (f64 sum over states + coupled-perturbed SCC, T=0 and smeared) matches finite differences to 4e-8–2e-6 and gives the resolvent its first 279-atom reference (0.074 cm⁻¹ worst mode). It is as fast as the GPU resolvent at 279 atoms and faster below. `core/symmetry.rs` displaces only inequivalent atoms (22 of 279). OMM SCC, PCOCG poles, LUMO estimate and pole count now raise errors instead of returning unconverged numbers; smeared resolvent uses a smeared central state; SK onsite occupations are read from fixed columns (pbc Si had 2 electrons instead of 4); `DftbCpu` orbital→atom table no longer wraps above 256 atoms. Analysis and plan: [`reports/2026-12-22_sparse_gpu_review_and_plan.md`](../reports/2026-12-22_sparse_gpu_review_and_plan.md).

Goal: sparse GPU DFTB for vibrational calculations on 300–1000 atom Si/H
nanocrystals. f32 GPU arithmetic, analytic forces, finite-difference Hessians,
~5% frequency accuracy, no pathological imaginary modes. Everything
GPU-resident — no CPU bridges, no hybrid paths.

### 7.6.1 Status (revised after GPT-5.6 review, 2026-09-09)

GPT-5.6 reviewed commit `b269ab6` and found several "completed" items are not
actually wired into the production numerical path. See manifest §13 for the
full 22-issue checklist and `tasks.md` for the phased master task breakdown.

- [*] **P0** — Sparse perf stats + `sparse_firewall` feature — correct
- [~] **P1** — C² B-spline **evaluation** is production (`eval_into` / force V'). Remaining interpolator work is the **extra-control fitter** (blunt zero-sample pad), not Hermite. Spec: `topical_audit/sk_interpolation.md`. Not f32.
- [~] **P2** — Angular + radial V' from the same B-spline. Fitter still open (same as P1).
- [~] **P3** — D/W formula used in G3.3 (`D=2K`, `W=2KHK` → CPU forces). Still allocation-heavy; not GPU-resident.
- [~] **P4** — Plan infrastructure built; **not** the G3/F/G path (those use host-roundtrip NS/TC2).
- [ ] **Gate C** — False positive — 5-atom toy system, +2I doesn't create gap
- [*] **Gate D** — Nonsingular padded Si/H basis — correct
- [~] **G3.1 / G3.2 / G3.3** — investigating. **SparseDftb** NVIDIA 2026-09-10: G3.2 \|dE_el\|=3.5e-7; G3.3 max\|dF\|=5.3e-6; G3.4 rel **4.4e-3** at h=1e-3 (abs 6e-5, passes abs). Distorted SiH4. Not an f32 law. Awaiting USER confirmation.
- [ ] **Gate E** — False positive — FD-of-energy forces, symmetrized Hessian tautology
- [~] **Gate F / G** — investigating. **SparseDftb** FIRE 72 steps, E=−2.826054, Si–H 1.477 Å, \|F\|=9.3e-4. Gate G Hessian rel **0.116%**, η_asym 3.2e-4. Lab: manifest §0.7. Awaiting USER confirmation.

**Read first for the next LLM:** [`tasts/Sparse_Nanocrystal_Vibrations/Sparse_Performance.md`](../tasts/Sparse_Nanocrystal_Vibrations/Sparse_Performance.md) — the standing order (100× one CPU thread; preview Hessian vs quantitative DMM update). The geometry-step measurement is [`Warm_Geometry_DM.md`](../tasts/Sparse_Nanocrystal_Vibrations/Warm_Geometry_DM.md) §9. Report §15.16–§15.28 and the 2026-09-19 status below are the earlier measurements. Manifest §15.9 and `topical_audit/f32_floor_sparse.md` are the earlier correctness record, not the current work order. CLI: `userguide/sparse_dftb.md`. Do not mix with dense `f32_floor_dense_hbond.md`.

**2026-09-23 — Hessian columns vs DFTB+.** Frozen density + H/S-only blocks on the relaxed 330-atom carbon particle (3ob, C₁₉₆H₁₃₄): 0 imaginary modes, lowest +9.6 cm⁻¹, 134 C–H stretches at 2842–2845, 0.6 s for 990 columns. The FIRE electronic step (two commutators at η = 8, one McWeeny) matches a converged DFTB+ SCC Hessian on the cages: Si₁₀H₁₆ stretches 2098–2163 vs DFTB+ 2101–2158; adamantane C–H 2923–3011 vs 2906–2992. Frozen stretches are soft (Si–H ~65 cm⁻¹, C–H ~140–190 cm⁻¹). Skin in the jobs is 0.2 Å. Carbon pack `3ob-3-1`; Si–H pack `pbc-0-3`. Guide: `userguide/sparse_vibrations.md` §0. Audit: `topical_audit/sparse_nanocrystal_vibrations.md`.

**2026-09-22 — R10 FIRE with a reused density:** `BoldXtrDmm` on Si₁₉₆H₁₃₄, 0.1 Å random kick on every atom, RTX 3090. Energy −311.014 → −314.102 Ha, Si–H healed 1.271 → 1.489 Å, `Tr(KS)` stayed on 459, warm step ~180 ms (cold SCC 1.9 s). `max|F|` saturates near **2×10⁻⁴** (best 1.80×10⁻⁴, then 40 steps with no new low); 10⁻³ is not the floor. Setup (geometric masks) is 6 s at 330 atoms and 27 s at 864 atoms — once per process, worse than linear — while the warm step scales as the atom count (R14: 483 ms, 2.7× R10 at 2.6× atoms). No R14 relaxation trajectory. Trajectory: `debug/sparse_relax/si_R10_traj.xyz`. Detail: `Warm_Geometry_DM.md` §9.

**2026-09 S1 status (manifest §15.2 — implemented, tests green, awaiting USER acceptance):** stale-product fix in `tc2_purify_p` (Q=P² now formed after the trace guard's rescale; post-rescale trace measured, not assigned); K-TC2 re-measures `Tr(KS)` after rescale; `purify_hscc_p/trs` return recovered-K diagnostics (R_I(K), Tr(KS) of the state feeding q/E); `set_coords` uses Euclidean |ΔR| vs skin/2 and invalidates the accepted state (as do `set_q` and failed `scc`); `mulliken_checked` enforces Σq = 2·Tr(KS) to a worst-case f32 bound. New tests: `test_p_tc2_guard_and_recovery_contract`, `test_k_tc2_guard_fires`, `test_s1_state_invalidation_contract`, `test_s1_skin_euclidean_diagonal`. Battery: sparse lib 10/10, gate_g3 7/7, gpu_dftb 2/2, gate_f 1/1, gate_g 1/1, gpu_sparse_bsr4 23/23, sparse_dftb 1/1; `gate_e_determinism` intentionally red (S3). Next: S2 (error budget + trustworthy short purifier).

**2026-09-14 — pbc parity ROOT-CAUSED (report §2026-09-14):** the 2 Ha R14/pbc gap is the purification floor, not an engine bug — E_scc/E_rep/Δq all match DFTB+; only Tr(K·H0) is off, and dE ∝ R_I² across the mask sweep (deg95→+1972, deg386→+151 mHa). **Two hard findings:** (1) the pbc DM is NOT radially more local than matsci — wide-Z doesn't rescue narrow-K, and the "13× speedup" at deg-95 was bought with 2 Ha error; (2) the f32 purifier floor is **~52 μHa/atom, linear in N** — R10 at a *complete* mask (deg 330/330) still misses DFTB+ by 17 mHa; ACC8, guard-off, and host-f64 post-polish (McWeeny diverges — the K fixed point is defective in the subspace, not just noisy) all fail to move it. `cut_bohr` bug fixed (unrelated SKF tables inflated pbc's "full" mask 6.5→7.6 Å — the deg 52→95 "jump" was an artifact). New priorities in manifest §15.10b: compensated f32 accumulation (A1) + LNV variational refinement (A2). Diagnostics: `tests/sparse_f64check.rs`, `tests/sparse_topk.rs` (env `RUST_DFTB_SK_DIR`/`TOPK_R_*`), `RUST_DFTB_EMIN/EMAX` bounds override (breaks on dummy lanes — loose bounds are load-bearing).

### 7.6.2 Current plan (Phases A–E, see `tasks.md`)

**2026-09-16 status:** `SparseDftb` is the production loop; end-to-end FD
Hessians run via `sparse_vibrations` (`userguide/sparse_vibrations.md`).
Per-eval tier ladder measured on R10 (330 Si, h=0.02 Å, column error vs cold
fixq): **clamped frozen-orbital (`VIB_FROZEN`, explicit K₀/W₀/q₀ snapshot,
0 device products) 5.5 ms @ 6.3%** → `VIB_LITE` 1-Newton+DMM2 **64 ms @
3.1%** → 1-Newton+DMM4 **105 ms @ 1.0%** → cold fixq ~345 ms. DMM step
`δK=−η(X+Xᵀ−2Y)`, `X=(Z·H)·K`, `Y=(K·S)·X` — 3 SpGEMMs/step. Key findings:
Z accuracy is the tier discriminator (1 Newton update unlocks <6%);
certification stripped from the timed path (~40% was residual checks);
metric transport and single-step linear response refuted. Report:
`reports/2026-09-16_sparse_dmm_warm_density_hessian.md`. Next:
batch-parallel ±h columns (the remaining 10×).

**2026-09-19 status (report §15.24–§15.27, manifest §F):** all per-eval
pair physics GPU-resident (SK assembly, K/W contract, repulsive, tiled
γ/γ′ — no dense matrices, no atomics); residency audit eliminated
~155 MB/eval of PCIe (K/Z/W device snapshots, lazy H/S mirrors);
**F1 multi-replica frozen batch done** — `gid(1)` replica axis on the 5
eval kernels, `RUST_DFTB_VIB_BATCH`, bitwise-equal vs sequential
(`test_sparse_frozen_batch_parity`). Measured R18 (1648 atoms):
10.8 → 1.6 ms/eval (residency) → **0.27 ms/eval at B=16** (~40× vs
post-port, ~720× vs CPU ~194 ms); full 4944-col frozen Hessian evals
~2.7 s. Wall is now ~72% the dense 4944² host eigensolve — next lever is
eigensolve replacement or F2 column-local subranges, not more column
batching. **F5a DMM-lite batch done (report §15.28)** — the same replica
axis through the whole lite recipe (assemble→H_scc→B=Z·H→n_dmm×3
SpGEMMs→W→contract) on ~310 MB/replica value slabs; `forces_dmm_batch`,
`VIB_BATCH>1`+`VIB_LITE` batched (non-lite fails loud), bitwise vs
sequential (`test_sparse_dmm_batch_parity`). Measured lite-DMM4: R10
107.8→~53 ms/eval (~2×), R18 257→~208 ms/eval (~1.24× — memory-bound
SpGEMMs, ~2 FLOP/B on scattered B-reads, not latency-bound). Cold fixq batching (F5b) still deferred: needs
variable-convergence scheduling (scheduler chat doc blueprint) or a
calibrated fixed-M TC2 recipe.

- **Phase A** — Foundation: canonical C² spline (A1), TC2 fix 2 SpGEMMs/iter (A2), plan integration (A3) — done
- **Phase B** — Sparse SCC solver, GPU-resident, self-consistent — done (`SparseDftb` production owner, `sparse_dftb.rs`)
- **Phase C** — Sparse analytic forces — done, GPU-resident (`sparse_forces.rs`: masked-SpGEMM D/W + device pair contraction)
- **Phase D** — Correctness gates: C/E still false (D1/D2); F/G investigating (FD-Hessian forces validated); H produced (cube65 ~5–15% stiff vs DFTB+)
- **Must-build (overrides Gate I):** `SparseDftb` — done. Drive via `dftb_engine` + `scripts/test_sparse_dftb_sih4.rhai` (`userguide/sparse_dftb.md`). `tests/sparse_dftb.rs` is SiH4 smoke only.
- **Phase E** — Performance: real counters (E1), cell-list masks (E2), degree buckets (E3), packed plans (E4), lane benchmark (E5), symmetrization policy (E6), scaling Gate I (E7), production Gate J (E8). Landed: two-phase TC2+FF32 purify (§15.15), DMM warm update (E.1).

---

## 7.7 Constrained DFT (CDFT) — Dense_Multi_CDFT  ✅ M1–M6 done 2026-09-15

> **Spec:** `tasts/HBond_Relaxed_Scan_GPU/Dense_Multi_CDFT.spec.md`
> **Design:** `tasts/HBond_Relaxed_Scan_GPU/Dense_Multi_CDFT.chat.md`
> **Topical audit:** `topical_audit/cdft_constraints.md`
> **User guide:** `userguide/cdft.md` · **Test:** `tests/gpu_cdft.rs`

Fragment Mulliken-charge constraints on the dense `GpuDftb` solver for
charge-localized diabatic states (PCET/ET surfaces). The constraint
`Q_F = Σ_{A∈F} Δq_A` enters `h_scc` as `½λ_F·S·(w_μ+w_ν)` — a pure
on-site shift — so it is one extra kernel launch per h_scc rebuild plus a
host-side f64 λ-secant loop. Per-replica targets → diabatic ladder in one
batch. Constrained-surface forces come free via the shifted h_scc.

- [*] `gpu_cdft.cl::cdft_hscc_shift_batched` + `gpu_cdft.rs::GpuCdft` (M1/M2)
- [*] `plan.cdft` hook in `enq_dq_v_hscc` — `None` = zero cost (M3)
- [*] `GpuDftb::{set_cdft, clear_cdft, cdft_scc, cdft_qfrag, cdft_energies}` (M4)
- [*] Rhai `gpu_cdft*` bindings (M5)
- [*] `tests/gpu_cdft.rs` — H2O {O} −0.20 e: λ=0.334 Ha, E=E₀+0.131 Ha;
      batch=8 ladder all converged; clear restores E₀ to 3e-9 (M6)
- [*] **real-system demo** `scripts/scan2d_pyridone_cdft.rhai` — 20×20 PT
      grid × 3 maps (neutral, Q₁=±1 e), 385/400 & 371/400 converged; CT⁻
      pulls the proton onto the oxidized monomer's O (PCET coupling).
      Energy fix: shift couples to Q_gross → subtract λ·(Q_F+Q0_F).
      Convergence machinery: target ramp + damped secant + basin reset +
      best-λ restore (audit `topical_audit/cdft_constraints.md`).
- [ ] Spin-polarized DFTB (needed for odd-electron D⁺A⁻ states)
- [ ] ΔSCF occupation constraints (occ_w machinery exists; needs state tracking)
- [ ] CDFT-CI coupling between diabatic states (needs state overlaps)
- [ ] PBC/k-point CDFT (lands with `gpu_pbc_plan.rs`)

---

## 8. I/O, Tooling & Test Infrastructure

### 8.1 I/O
- [*] `io.rs` — XYZ parsing, species/coords, output formats — `io.rs::parse_xyz`, `parse_species`, `parse_coords`, `parse_f64_list`, `load_sk_for_species`, `DftbOutput`, `OutputFormat`; matrix compare `max_abs_diff`, `compare_matrices`, `compare_vecs`, `permute_sp_per_atom`

### 8.2 Test drivers
- [*] `tests/run_parity.py` — XYZ → Fortran → Rust non-SCC comparison
- [*] `tests/run_scc_full.py` — XYZ → Fortran SCC → Rust SCC comparison
- [*] `tests/tblite_helper.c` + binary — xTB reference extraction (linked against `tblite`)
- [*] `tests/test_utils.py` — shared Python helpers

### 8.3 Gaps
- [ ] CI / automated test runner (GitHub Actions or justfile) — target: `.github/workflows/test.yml` or `justfile`
- [ ] Single-command "build helper + run all tests" Makefile/justfile — target: `Makefile` or `justfile` (build `tblite_helper`, set `RUST_DFTB_SK_DIR`, run `cargo test`)
- [*] `tests/run_forces.py` (forces driver) — `tests/run_forces.py::main` (parse "Total Forces" from `detailed.out`, 4-column format)
- [ ] GPU H-assembly test driver — target: `tests/run_gpu_parity.py` (new) or extend `run_parity.py`

---

## 9. Build & Repo Health

- [*] `cargo build` succeeds (lib, 71 warnings — mostly snake_case naming) — `rust_dftb/Cargo.toml`
- [*] `Cargo.toml` profiles tuned (debug=1, strip debuginfo) per boc footprint plan — `rust_dftb/Cargo.toml [profile.dev]`, `[profile.release]`
- [*] `ocl = "0.19"` dependency present — `rust_dftb/Cargo.toml`
- [ ] Reduce warning count (17 auto-fixable via `cargo fix`) — target: `cargo fix --lib -p rust_dftb`
- [ ] Document required env vars (`RUST_DFTB_SK_DIR`, `RUST_DFTB_REF_H`, `RUST_DFTB_REF_S`, `RUST_DFTB_SCC_XYZ`, `RUST_DFTB_FORCES_XYZ`) in one place — target: `rust_dftb/README.md` or `doc/prokop/DFTB_Reimplementation_Progress/OVERVIEW_Roadmap.md` §8

---

## 10. Quick Status at a Glance

| Area | Done | Verdict |
|------|------|---------|
| DFTB CPU non-SCC | ✅ | Complete, parity verified — `tests/parity_non_scc.rs`, `tests/parity_universal.rs` |
| DFTB CPU SCC | ✅ | Complete, 13-molecule parity — `tests/parity_scc.rs` |
| DFTB CPU forces | ✅ | Complete, H2O non-SCC+SCC parity < 7e-8 — `methods/dftb/forces.rs`, `tests/parity_forces.rs` |
| xTB GFN1 | ✅ | Complete, parity on 3 mols — `tests/xtb_parity.rs::test_*_gfn1_*` |
| xTB GFN2 | ⚠️ | ~0.1% residual on N2/HCOOH — `tests/xtb_parity.rs::test_*_gfn2_*` |
| QM/QM CPU solver | ✅ | 2-fragment validated, 13/13 tests pass — `tests/qmqm_integration.rs` |
| GPU diagonalization | ✅ | 8/8 tests pass — `tests/gpu_diagonalization.rs` (pre-existing N2 failures flagged) |
| GPU H-assembly | ⚠️ | 4/4 tests pass (H2, N2); **s-p rotation sign bug** for H-O/H-C pairs (formic dimer |dH0|=0.66) — `qmqm/gpu_driver.rs`, `tests/gpu_hamiltonian.rs` |
| GPU generalized eigensolver | ✅ | 10/10 tests pass — Brent-Luk Jacobi + S^{-1/2} — `qmqm/gpu_eigen.rs`, `tests/gpu_eigenproblem.rs` |
| GPU SCC component kernels | ✅ | 10/10 tests pass — GEMM, gamma, H_scc, Mulliken, mixer — `qmqm/gpu_matrix.rs`, `tests/gpu_scc_kernels.rs` |
| GPU SCC cycle | ✅ | Device-resident SCC + DIIS. Production object `GpuDftb` (`eval`, W on GPU). Package 2: AT `|dE|` is `δ_CH` not frozen `δε`. Newton + f32 GEMM Kahan in. AT/GC stall ~25 iters. Not `|dE|<1e-5`. |
| GPU multi-system (independent) | ✅ | Batched SCC for N≤64, homogeneous templates, warm-start, best-effort — `qmqm/gpu_scc.rs::gpu_solve_scc_batched_diis_warmstart` |
| GPU multi-system (QM/QM coupling) | ❌ | Not started — Stage 8 of revised plan |
| Scan / NEB driver | ✅ | CPU scan: 2/2 tests pass; GPU scan: 1D+2D formic dimer with plots — `examples/scan.rs`, `tests/scan.rs`, `tests/formic_scan_plots.rs`, `scripts/plot_formic_scan.py` |
| Sparse TC2 purification | ✅ | Benzene/coronene/circumcoronene parity < 6.5e-5 e — `methods/sparse/gpu_sparse.rs` |
| Sparse nanocrystal vibrations | ⚠️ | GPT-5.6 review: P1/P2/Gate C/Gate E unmarked (not wired into production); Phase B (sparse SCC) in progress — `tasts/Sparse_Nanocrystal_Vibrations/` |
| Davidson partial eigensolver | ⚠️ | Benzene OK; coronene/circumcoronene do not converge (diagonal preconditioner) — `methods/sparse/davidson.rs` |
| DFTB+ parity harness | ✅ | `scripts/run_dftbplus_ref.py` + `compare_rust_vs_dftbplus.py` |
| Test infra / CI | ⚠️ | Drivers exist, no CI |

**Overall "multi-system DFTB in OpenCL": ~75% complete.**
CPU foundation complete (non-SCC + SCC + forces + QM/QM 2-frag). GPU H-assembly
runtime working. Missing: Brent-Luk Jacobi, S^{-1/2}, device-resident SCC, scan/NEB.
Architecture revised per GPT 5.6 review: host-orchestrated device-resident, f32,
homogeneous templates, H0/S separated from SCC inner loop.
Full plan: `GPU_MultiSystem_Design.md`.

---

## 11. Recommended Next Steps (priority order)

> **GPU accuracy (2026-09-10):** Package 1 kickstart `[*]`. Package 2 **measure** `[*]`.
> Löwdin Newton `[*]`. f32 GEMM Kahan `[*]` (does not cut AT `δ_CH`). Frozen-H Jacobi
> is not the AT `|dE|` limiter (`max|δε_occ|~1e-6` vs `|dE|~3e-5`). Next: AT stall;
> Jacobi `C'` / occupied-subspace; origin recenter. Dense boxes:
> `tasts/HBond_Relaxed_Scan_GPU/HBond_Relaxed_Scan_GPU.manifest..md` §0.6.
> Interpolator fitter is a **method** problem (`sk_interpolation.md`), not f32.
> Analytic force kernels exist; production loop is `GpuDftb` + `dftb_engine`.

> **Architecture revised (2026-09-06):** host-orchestrated device-resident SCC,
> Brent-Luk Jacobi, S^{-1/2} on GPU, f32 only, homogeneous templates.
> See `GPU_MultiSystem_Design.md` for the full revised staged plan (D1–D17).

1. **GPU accuracy after Package 2** — AT `δ_eig` is `δ_CH` (band vs `CᵀHC`); density and `X` are fine after Newton. f32 GEMM Kahan does not cut `δ_CH`. Left: AT stall, Jacobi `C'` / occupied-subspace, origin recenter `[ ]`. Interpolator-fitter and FIRE formula are separate.
2. **SK extra-control BC fitter** — replace blunt zero-sample pad. Extra
   controls before/after the table must be *solved* (valid-domain accuracy +
   V,V'→0 at cutoff), not hardcoded zeros. Do not restore Neville/`DIST_FUDGE`.
   — `doc/prokop/topical_audit/sk_interpolation.md`, `interpolation.rs`,
   `spline_resample.rs`
   (Old “64-point resample H/S ~1e-2” is **not** the current mio H-bond path;
   AT max|dH| is `8.6e-8`. Resample branch only if `n_grid+1+N_PAD_END > SK_GRID_MAX`.)
3. ~~Brent-Luk / S⁻¹ᐟ² / full-local GEMM / device-resident SCC / Wave 2~~ — done. Do not re-open.
4. **Runtime refactoring leftovers** (D14) — profiling queue, active mask. Kernels/buffers already cached on `GpuDftb`.
   — `qmqm/gpu_runtime.rs`
5. **Scheduling benchmark** (Stage 5) — giant batch vs microbatch vs multi-queue.
   — `tests/gpu_sched.rs`
6. **GPU QM/QM inter-fragment coupling** (D6, D12) — `inter_fragment_vext` kernel.
   — Stage 8 of `GPU_MultiSystem_Design.md`
7. **CI + justfile** — stop relying on manual env-var setup.
8. **GFN2 residual debug** — deep, uncertain; defer unless xTB needed.
9. **2D scan convergence** — 67% of 2D points don't converge (CPU also fails).
    Try: Broyden mixing, level shifting, smaller alpha, strip propagation.
    — `qmqm/gpu_scc.rs`, `tests/formic_scan_plots.rs`
10. **Performance** — Jacobi is already the dominant kernel (50–65% in the old formic bench). Profile **tiled** Jacobi f64 inner work before more GEMM tricks. Throughput claims must be `--release` NVIDIA through `GpuDftb`, not `cargo test`.
