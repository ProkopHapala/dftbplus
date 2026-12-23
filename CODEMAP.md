# CODEMAP — Repo Navigation Router

Big-picture map of this repo: what lives where, what we implemented, where the
references are. Start here when you need to find something.

## What this repo is

A fork of **DFTB+** (Fortran, upstream) plus a from-scratch **Rust reimplementation**
(`rust_dftb/`) of the semi-empirical LCAO solvers (DFTB, xTB) and a multi-system
QM/QM fragment solver with OpenCL GPU offload. Python utilities (`pyBall/`,
`tools/`) wrap/extend both.

## Top-level layout

- `src/dftbp/` — **Fortran reference** (upstream DFTB+). Subdirs: `dftb/`, `xtb/`,
  `math/`, `geometry/`, `io/`, `md/`, `elecsolvers/`, `poisson/`, `solvation/`,
  `transport/`, `timedep/`, `reks/`, `mixer/`, `api/`, … Use this as the
  ground-truth reference for parity tests.
- `rust_dftb/` — **our Rust reimplementation** (see below).
- `external/` — vendored upstream deps (submodules): `tblite/`, `dftd4/`,
  `s-dftd3/`, `mctc-lib/`, `multicharge/`, `slakos/`, `gbsa/`, `mbd/`, `libnegf/`,
  `mpifx/`, `scalapackfx/`, `fortuno/`, `fypp/`, …
- `app/` — Fortran executables (`dftb+`, `dftbcore`, `waveplot`, `modes`,
  `phonons`, `transporttools`, `misc`).
- `tools/` — upstream Python tooling: `dptools/`, `pythonapi/`, `misc/`.
- `pyBall/` — Prokop's Python layer (`AtomicSystem.py`, `DFTBcore.py`, `OCL/`,
  `WavePlot/`, …).
- `data/` — shared molecular inputs: `data/xyz/` (XYZ geometries), `data/mol/`
  (mol2).
- `tests/` — upstream-style test reference data: `tests/dftb/*_ref/`,
  `tests/grid/`, `tests/pbc_fortran/` (Fortran reference for
  `rust_dftb/tests/gpu_pbc_fortran.rs`). Inputs + reference outputs only —
  **no debug dumps**.
- `scripts/` — **reusable kept scripts** (Python/Bash) shared across tasks.
  Outputs go to `debug/`, never here. Key scripts:
  - `run_dftbplus_ref.py` — runs the Fortran DFTB+ binary on an XYZ, parses
    `detailed.out` + `band.out` → TSV charges/eigenvalues.
  - `plot_charges_homo_lumo.py` — spatial charge map + HOMO-LUMO energy levels
    (Rust dense vs sparse vs DFTB+ ref).
  - `plot_wavefunctions.py` — projects Rust DFTB MOs onto a 2D grid using the
    pyBall OpenCL `GridProjector` (STO basis from `wfc.mio-1-1.hsd`). Produces
    contour plots of HOMO, LUMO, and nearby orbitals.
  - `compare_homo_lumo_3way.py` — 3-way HOMO/LUMO comparison: Rust dense vs
    Rust sparse (Chebyshev+Ritz) vs DFTB+ Fortran (eigenvalues + wavefunction
    contour plots side-by-side).
  - `sparse_homo_lumo.py` — finds HOMO/LUMO via Chebyshev filter + Rayleigh-Ritz
    iterative eigensolver (from NumericalMathPlayground). Reads H,S matrices
    exported by Rust, transforms to standard form via sparse Cholesky L⁻¹HL⁻ᵀ,
    finds few eigenvalues near the gap without full diagonalization. Uses dense
    BLAS triangular solves for N<2000, spectral range rescaling for large N,
    adaptive Chebyshev parameters (nvec/deg/iters scale with system size).
  - `ribbon_scaling_test.py` — systematic scaling benchmark on H-passivated
    zigzag carbon ribbons (L=4..64, N=76..1156). Produces timing table, nnz
    counts, parity, and 4-panel scaling plot.
  - `compare_rust_vs_dftbplus.py` — numerical parity report (charges, eigenvalues,
    gaps).
  - `plot_formic_scan.py` — plots 1D/2D proton-transfer scan data from
    `debug/formic_dimer_scan/*.tsv`. Produces energy PES, Mulliken
    charge, parity, and 2D contour plots (handles NaN for unconverged points).
  - `geometry_engine.py`, `plot_hbond.py`, `run_formic_dimer_*.sh`.
  - `omm_resolvent_demo.rhai` — end-to-end matrix-free GPU demo: build Si
    nanocrystals (71/279 atoms) → OMM SCC → FIRE relaxation → full-SCC
    resolvent vibrations (zero-T + smeared) → NVE MD. Run with
    `dftb_engine --script scripts/omm_resolvent_demo.rhai` (report
    `doc/prokop/reports/2026-12-13_matrix_free_resolvent_omm_gpu.md`).
- `debug/` — **all debug artifacts** (PNGs, scratch CSVs, SCC dumps, one-off
  plots). Organized as `debug/<topic>/`. **Never commit anything here.**
  Current: `plot_ptscan_conv.py`/`plot_ptscan_pes.py` (GC PT-scan CPU DIIS
  convergence + GPU-vs-CPU PES/force overlays → `ptscan_conv.png`,
  `ptscan_pes.png`), `ptscan_conv.log`, `diag_f32_*.rhai` (f32 lever A/B
  probes).
- `doc/` — documentation (see below).
- `utils/`, `sys/`, `cmake/` — build/system helpers.

## `rust_dftb/` — the Rust crate

- `build.rs` — links system OpenBLAS (`-lopenblas`) for LAPACK eigensolver
  (`dsyevd` in `fragment.rs`). Required since `lapack` crate only provides FFI
  declarations, not the library itself.
- `src/core/` — method-agnostic primitives: `error.rs`, `neighbor.rs`,
  `charges.rs`, `eigh.rs` (dsyevd), `blas.rs` (dgemm/dsyrk FFI),
  `symmetry.rs` (point group of a cluster, expansion of response columns).
- `src/geometry/` — nanostructure builder (graphene flakes/sheets/zigzag/armchair,
  PAHs, edge passivation with VSEPR sp² geometry, `build_diamond_sphere` —
  H-passivated diamond-cubic Si/C nanocrystal spheres with tetrahedral
  surface pruning; Rhai-exposed for resolvent/OMM benchmarks).
- `src/methods/` — Hamiltonian methods + `traits.rs` (`H0Builder`, `CoulombModel`).
  - `dftb/` — DFTB SK-tables: `sk_data.rs`, `interpolation.rs`, `rotation.rs`,
    `hamiltonian.rs`, `gamma.rs`, `forces.rs`, `spline_resample.rs`,
    `hessian_dense.rs` (dense analytic SCC Hessian, f64; tests
    `tests/hessian_analytic.rs`),
    `dftb_hamiltonian.cl` (OpenCL).
  - `xtb/` — xTB analytical: `basis.rs`, `hamiltonian.rs`, `integrals.rs`,
    `coulomb.rs`, `mulliken.rs`, `scf.rs`, `params_gfn2.rs`,
    `multipole_integrals.rs`.
  - `sparse/` — BSR4 sparse + GPU sparse purification + partial eigensolver:
    `bsr4.rs`, `gpu_sparse.rs`, `sparse_bsr4_purification.cl`,
    `davidson.rs` (generalized Davidson for `H C = S C ε`, frontier orbitals),
    `sparse_forces.rs` (P3: sparse D=2K, W=2KHK via masked SpGEMM),
    `sparse_system.rs` (GPU BSR workspace: TC2/FF32 purify, `dmm_descend`
    warm-density commutator update, `linear_response` stripped first-order
    tier, `snapshot_p0_x0` central-metric snapshots, projector diagnostics,
    `GpuFrozenBatch` + `forces_frozen_batch_dev` — multi-replica frozen
    force batch, one persistent workspace, `gid(1)` replica axis;
    `GpuDmmBufs` + `forces_dmm_batch_dev` — same axis through the full
    lite recipe (assemble→H_scc→B=Z·H→n_dmm×3 SpGEMMs→W→contract),
    replica strides on all solve kernels, ~310 MB/replica at R18),
    `sparse_hs.cl` (`hs_contract`/`rep_eval`/`force_gather` — device
    SK assembly + analytic K/W pair contraction + repulsive + gather),
    `sparse_gamma.cl` (tiled `gamma_matvec`/`gamma_force` — local-memory
    n-body γ/γ′, no dense γ matrix),
    **`sparse_dftb.rs`** (production owner: `SparseDftb::new` / `set_coords` /
    `scc` / `forces` / `fire_step` / `md_step` / `relax` — compile once,
    persistent buffers; `GpuCentralState` device-resident K/Z/K₀/W₀
    snapshots, lazy H/S mirrors; FD Hessians via `sparse_vibrations`,
    frozen multi-replica via `forces_frozen_batch(x0, evals, h)` and
    lite-DMM via `forces_dmm_batch(x0, evals, h, n_ns, n_dmm, eta)` —
    `RUST_DFTB_VIB_BATCH` (frozen or `VIB_LITE` only, else fails loud),
    bitwise vs sequential; mode knobs
    `RUST_DFTB_VIB_*` — see `userguide/sparse_vibrations.md` §0: frozen
    density vs the bold FIRE electronic step, H/S-only blocks, 0.2 Å
    skin; 2026-09-23 DFTB+ parity on adamantane and Si₁₀H₁₆, C330
    spectrum with no imaginary mode). Drive with
    **`dftb_engine --script rust_dftb/scripts/test_sparse_dftb_sih4.rhai`**
    (userguide `sparse_dftb.md`). Smoke: `tests/sparse_dftb.rs`. Report:
    `doc/prokop/reports/2026-09-16_sparse_dmm_warm_density_hessian.md`.
    `response.rs` + `response.cl` (`TangentResponse` — experimental opt-in
    complete-mask occupied–virtual tangent-response Hessian, ≤64 atoms,
    projected heavy-ball; small-cage DFTB+ parity 0.095/0.350 cm⁻¹ RMS but
    ~600 SpGEMMs/column — superseded in practice by the matrix-free
    resolvent below; plan/status
    `tasts/Sparse_Nanocrystal_Vibrations/Hessian_Response.plan.md`),
    **`resolvent.rs` + `resolvent.cl`** (matrix-free contour-resolvent
    linear response `G(z)=(zS−H)⁻¹` on exact `M_HS` SpMM only — zero `S⁻¹`,
    zero `M_K` fill-in, zero mask floor; Möbius zero-T + `fermi_contour_poles`
    Matsubara finite-T quadrature, `P_BATCH=4` multi-pole PCOCG, exact
    full-SCC Schur-complement screening with dense `N×N` susceptibility χ,
    `compute_full_scc_resolvent_hessian`),
    **`omm.rs` + `omm.cl`** (matrix-free Kim–Mauri–Galli OMM central
    engine `OmmDftbEngine` — device-resident SCC/FIRE/NVE-MD with zero
    loop allocations, Dekker-df64/f32/f64 selectable reductions, dense
    `Norb×Nocc` orbitals (NOT O(N) — overlap GEMM ceiling ~1,000–1,500
    atoms), linear charge extrapolation, handoff to resolvent Hessian;
    gapped systems only, non-convergence is an error).
    **NB: `OmmDftbEngine` is a parallel engine to `SparseDftb` (duplicates
    SK assembly/γ/forces/repulsive wiring) — consolidation is an open
    architectural decision.** End-to-end report (theory, unfiltered
    benchmarks, skepticism audit):
    `doc/prokop/reports/2026-12-13_matrix_free_resolvent_omm_gpu.md`, review
    and plan `doc/prokop/reports/2026-12-22_sparse_gpu_review_and_plan.md`;
    tests `tests/gpu_resolvent.rs`; CLI demo `scripts/omm_resolvent_demo.rhai`
    (`build_diamond_sphere`, `omm_new/scc/relax_fire/md_nve/vibrations{,_smeared,_dense}`).
- `src/qmqm/` — multi-fragment QM/QM solver + GPU runtime: `fragment.rs`,
  `solver.rs`, `mixer.rs`, `xl_charges.rs` (propagated charges for MD, `tests/md_shadow.rs`), `gpu_shadow.{cl,rs}`, `gpu_couple.{cl,rs}` (replicas of a batch as one cluster: all-pairs electrostatics + LJ), `gpu_shadow_common.cl`, `gpu_shadow_large.cl` (MD step without eigensolver: many molecules / one large system; for nanocrystals use `methods/sparse/shadow_solid.{rs,cl}`), `shifts.rs`, `gamma.rs`, `charges.rs`,
  `gpu_driver.rs`, `gpu_runtime.rs`, `gpu_matrix.rs`, `gpu_prep.rs`,
  `gpu_eigen.rs` + `gpu_eigen.cl`/`gpu_tiled_jacobi.cl`/`gpu_block_jacobi.cl`
  (batched Jacobi eigensolvers + `eigsolver_kind` dispatch —
  `RUST_DFTB_EIGSOLVER`={auto,direct,block,resident,resident_av}; measured
  digest `doc/prokop/tasts/HBond_Relaxed_Scan_GPU/Measured_Facts_Jacobi_Sweeps.md`,
  report `doc/prokop/reports/2026-09-17_resident_jacobi_eigensolver.md`),
  `gpu_purify.rs` + `gpu_purify.cl` (batched dense TC2 density-matrix
  purification — alternative eigensolve path, one WG/system. Kernels:
  `tc2_init_batched` Palser–Gershgorin init, `tc2_step_batched` fused
  step = D² GEMM + ‖D²−D‖ + trace + device branch + `done[]` freeze, one
  launch/iter, zero syncs; `pur_reduce{,_min,_max}` workgroup reduces
  (non-PoT-lsz fold — fixed). Wrapper `purify_tc2_batched`; knobs
  `RUST_DFTB_PURIFY_{GEMM,WG,TILE,TK}` (GEMM=2 regtile-sq default, =0
  row·row ref, =1 tiled broken). **8.46 ms/solve n=86/b400 cold — beats
  Jacobi warm 9.7 ms**; design+status
  `doc/prokop/tasts/HBond_Relaxed_Scan_GPU/Alternative_Dense_Multi_Eigensolve.md`,
  tests `tests/gpu_purify.rs`),
  `gpu_gemm.rs` + `gpu_gemm.cl` (standalone batched-GEMM variant sweep —
  kernels `gemm_1elem`, `gemm_regtile` (register-tiled + WG-split +
  symmetric-square `/sq` mode), `gemm_fulla`; `GemmVariant` enum +
  `gemm_kernel` builder; the purify GEMM interior was tuned here —
  6.2–7.8 TFLOPS ≈ 17–22 % peak, tests `tests/gpu_gemm.rs`),
  `gpu_matrix_ops.cl`, `gpu_scc.rs` (legacy one-shot SCC;
  do not use for production), `gpu_scc_plan.rs` (persistent SCC inner loop),
  `gpu_dftb.rs` (**production run loop** — `GpuDftb::new` / `set_coords` / `scc` /
  **`eval(want_forces)`** / `fire_step` / `md_step`; compile once, reuse buffers),
  `gpu_forces.rs`/`.cl` (analytic GPU forces; H2O vs CPU rel ~3e-5),
  `gpu_cdft.rs`/`.cl` (**CDFT fragment-charge constraints** — `set_cdft` /
  `cdft_scc` / `cdft_energies`; λ-shift kernel hooked inside
  `enq_dq_v_hscc`; spec `tasts/HBond_Relaxed_Scan_GPU/Dense_Multi_CDFT.spec.md`,
  audit `topical_audit/cdft_constraints.md`, guide `userguide/cdft.md`,
  test `tests/gpu_cdft.rs`),
  `gpu_hermitian.rs` + `gpu_pbc_plan.rs` + `gpu_pbc.rs`/`.cl` +
  `pbc_cell.rs` (complex-Hermitian PBC/k-point path — `GpuPbc` driver:
  SK image pairs, Ewald γ, Bloch fold, batched `n_rep` SCC; Fortran
  parity `rust_dftb/tests/gpu_pbc_fortran.rs` + repo-root
  `tests/pbc_fortran/` reference data),
  `methods/dftb/forces.rs::repulsive_energy_pbc` (image-cell E_rep for
  `pbc_eval`).
  Drive it with **`dftb_engine --script rust_dftb/scripts/*.rhai`** (see
  `scripts/test_gpu_dftb_molecules.rhai`). Do **not** add a new cargo test /
  `src/bin` / `examples/` target per molecule. `tests/gpu_dftb.rs` is H2O smoke
  only. Diagnostics still in `rust_dftb/tests/gpu_hbond_physics.rs` (throwaway
  runtimes — not the product; also hosts `test_gc_ptscan_pes_forces_vs_cpu`,
  the production-path GC proton-transfer **PES-shape + forces parity vs CPU
  f64**, and `tests/gpu_scc_bench.rs::test_gpu_scc_scan400_benchmark`, the
  multi-system 20×20-scan throughput bench — report
  `reports/2026-09-16_dense_gpu_pes_forces_benchmark.md`). SK interpolator:
  `doc/prokop/topical_audit/sk_interpolation.md`. f32 floor vs bugs (dense):
  `doc/prokop/topical_audit/f32_floor_dense_hbond.md`. Sparse floor vs pipeline:
  `doc/prokop/topical_audit/f32_floor_sparse.md`.
- `src/bin/` — executables: **`dftb_engine.rs`** (the user CLI; Rhai scripts are
  the tests), `graphene_build.rs`. Do not add a binary per scenario.
- `examples/` — leftover demos (`hbond_ref.rs`, `scan.rs`, …). New runs go through
  `dftb_engine`, not a new example.
- `tests/` — Rust integration tests: `parity_*.rs` (vs Fortran), physics bisects
  (`gpu_hbond_physics.rs`). **Do not grow this list for new molecules.**
- `scripts/` — **Rhai test/user scripts** (e.g. `test_gpu_dftb_molecules.rhai`,
  `test_sparse_dftb_sih4.rhai`, `test_graphene_sparse.rhai`). Run:
  `cargo run --release --bin dftb_engine -- --script scripts/<file>.rhai --sk-dir …`.
  Scan demos: `scan2d_pyridone.rhai` (neutral 20×20 PT grid),
  `scan2d_pyridone_cdft.rhai` (**CDFT worked example** — same grid × 3 states:
  neutral + Q₁=±1 e CT diabatics, → `plot_scan2d_cdft.py` →
  `debug/pyridone_2d_scan_cdft.png`; guide `doc/prokop/userguide/cdft.md`),
  `scan2d_qxhq_pbc.rhai` (**periodic PT scan** on the QX/HQ chain via
  `pbc_new`/`pbc_set_coords`/`pbc_scc`/`pbc_eval`/`pbc_energy_i`; cell
  built by `make_qxhq_chain.py`, one junction crosses the cell
  boundary; → `plot_scan2d_pbc.py` → `debug/qxhq_pbc_Emap.png`; guide
  `doc/prokop/userguide/hbond_pbc_scans.md`, audit
  `doc/prokop/topical_audit/gpu_pbc_hbond_scans.md`).
- `tools/` — crate-local Python tools: `sk_compress/` (SK table compression),
  `make_diatomic_hsd.py`, `run_dftbcore_dump.py`.

## `doc/` — documentation

- `doc/dftb+/`, `doc/dptools/`, `doc/waveplot/`, `doc/api/` — upstream docs.
- `doc/prokop/` — **our work**:
  - `DFTB_Reimplementation_Progress/` — design notes & status: `OVERVIEW_Roadmap.md`
    (master status checklist), `GPU_MultiSystem_Design.md`, `DFTB_Hassembly_OpenCL.md`,
    `Forces_Implementation_Notes.md`, `xTB_reimplementation.md`, …
  - `AGENTS/guidelines/` — repo-specific efficiency and coding guidelines,
    derived from code reviews. `efficiency.md` has 12 rules + 6 general
    principles (three-tier data lifetime, no allocation in hot loops, no
    strings/HashMaps in hot paths, verify before claiming, benchmark in
    release mode, exploit math structure, precompute polynomials, analytic
    derivatives, check units, warm starts). Referenced from `AGENTS.md`.
  - `tasts/<task>/` — **task specs only** (Markdown). e.g.
    `tasts/GPU_MultiSystem/` → `task_master.md` + `agent*.md`. No scripts/artifacts
    here; specs may *reference* `debug/...` paths.
    `tasts/Sparse_Nanocrystal_Vibrations/` → `*.manifest.md` (source of truth),
    `*.chat.md` (design discussion), `*.report.md` (implementation report).
  - `chats/` — design chat logs (`MultiSystemOpenCL.chat.md`, …).
  - `reports/` — written session reports (e.g.
    `2025-09-05_scc_charges_davidson_parity.md`,
    `2025-09-05_hbond_optimization_lapack.md`,
    `2025-09-06_gpu_hs_assembly_bugfix.md`,
    `2025-09-06_scan_plots_and_gamma_fix.md`,
    `2025-09-06_gpu_scc_benchmarks.md`).
  - `userguide/` — **user-facing CLI docs.** Start with
    `userguide/dftb_engine.md` (one binary, `.rhai` scripts, dense `gpu_*`) and
    `userguide/sparse_dftb.md` (same binary, sparse `sparse_*`). Not agent notes.
    Dense GPU: `gpu_scc_pipeline.md`, `sk_interpolation.md`,
    `f32_floor_dense_hbond.md` (bugs vs arithmetic floor). Also
    `davidson_eigensolver.md`, `eigensolver_performance.md`,
    `sparse_tc2_purification.md`, `dftbplus_parity_harness.md`,
    `scc_mulliken_charges.md`, `cdft_constraints.md` (CDFT fragment
    constraints on `GpuDftb`). Task specs under `tasts/`: e.g.
    `tasts/HBond_Relaxed_Scan_GPU/` (`*.manifest..md` work orders,
    `*.labbook.md` verified numbers, `Dense_Multi_CDFT.spec.md`,
    `Dense_Multi_PBC.arch_notes.md`, `Dense_Multi_GPU_Optimization.tasks.md`
    optimization roadmap, `Measured_Facts_Jacobi_Sweeps.md` eigensolver
    measurement digest, `Slot_Pool_Scheduler.design.md` active-slot
    scheduler design).

## Folder & artifact policy (concise)

- **`debug/`** — all debug output goes here as `debug/<topic>/`. **Gitignored —
  never committed** (all artifacts are regenerable).
- **`rust_dftb/` crate sanity** — the crate holds source, Cargo tests (`.rs` +
  small code helpers), and crate tooling only. **No `debug/`, `work/`, scan dumps,
  or other generated artifacts inside the crate.** Test reference data →
  top-level `tests/`; diagnostics/artifacts → top-level `debug/`.
- **`scripts/`** — reusable kept scripts. Write outputs to `debug/`, never into
  `scripts/` or task folders.
- **`doc/prokop/tasts/<task>/`** — Markdown specs only. No `scripts/`/`artifacts/`
  subfolders.
- **`tests/`** — reference data + inputs only. Debug dumps → `debug/scc/`.
  Regeneration scratch lives in a gitignored `work/` subdir (e.g.
  `tests/pbc_fortran/work/`).
- Before every commit: review `git status`; no large/regenerable files (`.png`,
  `.csv`, `.xyz`, `.log`) staged unless intended.
