# rust_dftb/src/methods/sparse/

BSR4 sparse matrices, GPU sparse density-matrix purification (TC2), and a partial
generalized eigensolver (Davidson) for frontier orbitals. All GPU kernels are
single-precision f32; CPU reference is f64.

- **bsr4.rs** — BSR4 sparse matrix layout: atom-block CSR with 4×4 blocks
  (s+p basis, 4 orbitals/atom). Symmetric matrices store both (i,j) and (j,i)
  blocks. Requires all atoms to have 4 orbitals — rejects H.
- **gpu_sparse.rs** — GPU driver for sparse purification: Newton-Schulz
  `Z≈S⁻¹`, spectral bound estimation, TC2 purification loop, `KS` product,
  Mulliken charges from `KS` diagonal blocks. Returns `SparseResult` with
  idempotency residual `R_I`, Hamiltonian residual `R_H`, `Tr(KS)`, Mulliken
  charges, and TC2 convergence history.
- **davidson.rs** — generalized Davidson eigensolver for `H C = S C ε`.
  S-orthonormalization (modified Gram-Schmidt under the S metric), Rayleigh-Ritz
  projection, diagonal preconditioner with regularization for near-degenerate
  states, subspace restart. Selects `n_target` occupied + `n_target` virtual
  eigenvalues around the Fermi gap. Unit test vs dense `SymmetricEigen`.
  **Limitation:** the diagonal preconditioner is insufficient for systems with
  dense near-degenerate frontier manifolds (e.g. coronene) — see
  `doc/prokop/topical_audit/davidson_eigensolver.md`.
- **sparse_bsr4_purification.cl** — OpenCL kernels: BSR4 matmul, TC2 purification
  steps, trace, residual norms. Gather-only operations, workgroup size ~32.
- **response.rs / response.cl** — `TangentResponse`: experimental opt-in
  occupied–virtual tangent-response Hessian on **complete masks only, ≤64
  atoms**. Sylvester-like iteration with projected heavy-ball, fixed-q and
  screened (linear SCC feedback) variants. Small-cage DFTB+ parity excellent
  (0.095/0.350 cm⁻¹ RMS on SiH₄/Si₁₀H₁₆) but ~9 SpGEMMs/iter × 64–72 iters per
  column — correctness reference, not the performance path. Plan/status:
  `doc/prokop/tasts/Sparse_Nanocrystal_Vibrations/Hessian_Response.plan.md`.
- **resolvent.rs / resolvent.cl** — matrix-free contour-resolvent linear
  response: `K`, `W`, `δK`, `δW` as quadrature sums of `G(z)=(zS−H)⁻¹`
  applied to tall-skinny vector blocks on the **exact physical `M_HS`
  sparsity** — zero `S⁻¹`, zero `M_K` fill-in, zero truncation floor.
  Möbius-stretched zero-T contour + `fermi_contour_poles` finite-T Matsubara
  keyhole contour (smeared metals/zero-gap), tile-aligned `P_BATCH=4`
  multi-pole PCOCG in pure f32, fused contraction kernels, exact full-SCC
  Schur-complement screening via the dense `N×N` static charge susceptibility
  χ (solved once in f64 for all 3N columns). `compute_full_scc_resolvent_hessian`
  is the entry point; it errors on unconverged poles and on too few poles for the
  gap, and displaces only symmetry-inequivalent atoms (`core/symmetry.rs`). The
  explicit terms and the Schur solve are shared with the dense f64 Hessian
  `methods/dftb/hessian_dense.rs`, which is the reference and is faster below
  roughly 500 atoms. Caveats: response vectors are **not** spatially truncated
  (per-column cost grows with N; masking pays only above ~1,000–3,000 atoms); χ and
  the output Hessian are dense host matrices. Tests: `rust_dftb/tests/gpu_resolvent.rs`,
  `rust_dftb/tests/hessian_analytic.rs`.
- **omm.rs / omm.cl** — matrix-free Kim–Mauri–Galli orbital-minimization
  engine `OmmDftbEngine` for central SCC, FIRE relaxation and NVE MD:
  device-resident quartic line-search CG with zero loop allocations and zero
  program rebuilds, GPU `H_scc`+preconditioner assembly, `W` extraction only
  at convergence, linear extrapolation of converged charges as initial guess
  (not XL-BOMD), dynamic shift `σ = ε_max + 0.35 Ha`. Integer occupations: needs
  a gap, and returns `SccNotConverged` otherwise. Reduction precision selectable
  `ReductionPrec::{F32, Df64, F64}` — Dekker double-float df64 is up to 2.4× faster
  than native f64 on a GTX 1650 (`quartic` kernel) with the same energy to 1e-6 Ha. Reusable
  register-blocked 64×64 symmetric overlap GEMM (~1.1–1.3 TFLOPS eff.).
  **Not O(N):** dense orbitals `C (Norb×Nocc)` and `Nocc²` overlaps — dense
  ceiling at ~1,000–1,500 atoms. **NB: parallel engine to `SparseDftb`** —
  duplicates SK assembly/γ/forces wiring; consolidation is an open decision.
  CLI: `scripts/omm_resolvent_demo.rhai`; report:
  `doc/prokop/reports/2026-12-13_matrix_free_resolvent_omm_gpu.md`.
- **shadow_solid.rs / shadow_solid.cl** — shadow MD of gapped nanocrystals: carried charges and occupied orbitals, no
  eigensolver, no SCC loop. Sparse H, S, K, W and a fixed short-range preconditioner; dense orbitals (cubic). Si279 5.7 ms,
  Si849 78 ms per MD step on a GTX 1650. Start with one diagonalization (`new`) or without (`from_guess`, bond orbitals). Needs a gap, and atoms that stay near their
  sites. Tests: `tests/md_shadow.rs` (`gpu_solid_*`); report `2026-12-23_shadow_md_carried_orbitals_gpu.md` §7.
- **sparse_dftb.rs** — `SparseDftb` production owner for the masked-SpGEMM
  purification family (TC2/DMM/frozen Hessian ladders). See the topical audit
  for how it relates to the matrix-free resolvent/OMM family.
- **mod.rs** — module exports.
