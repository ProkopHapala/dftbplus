---
type: TopicalAudit
title: Sparse Nanocrystal Vibrations (Si/H)
tags: [topic, sparse, bsr4, vibrations, hessian, forces, gpu, nanocrystal, si, h]
---

# Sparse Nanocrystal Vibrations (Si/H)

**Standing order (2026-09-22):**
[`tasts/Sparse_Nanocrystal_Vibrations/Sparse_Performance.md`](../tasts/Sparse_Nanocrystal_Vibrations/Sparse_Performance.md)
**§0**. The clock is the warm electronic solve: reuse `H,S,D` on the
next FIRE/L-BFGS step, and measure it with a few finite-difference
elements. A full Hessian and its diagonalization are not the job.
The relaxation that uses that solve is
[`Warm_Geometry_DM.md`](../tasts/Sparse_Nanocrystal_Vibrations/Warm_Geometry_DM.md)
**§9** (R10, 2026-09-22: energy −311 → −314 Ha, ~180 ms/step, force
still moving below 10⁻³).

**2026-12-13 — Matrix-free paradigm shift: contour-resolvent Hessians + OMM
central engine.** Full report with theory, unfiltered benchmarks and a
skepticism audit:
[`reports/2026-12-13_matrix_free_resolvent_omm_gpu.md`](../reports/2026-12-13_matrix_free_resolvent_omm_gpu.md).
New modules `methods/sparse/resolvent.{rs,cl}` and `methods/sparse/omm.{rs,cl}`,
tests `tests/gpu_resolvent.rs`, CLI demo `scripts/omm_resolvent_demo.rhai`.

The masked-SpGEMM family below (TC2/DMM/`TangentResponse`) forms matrix-matrix
products (`Z=S⁻¹`, `K`, `KS`) whose sparsity degenerates (`deg_K` 380–900 vs
`deg_HS` 28–133): DRAM-bound at ~1.8 FLOP/B, mask-truncation noise floor
(~52 μHa/atom), failure on `pbc-0-3` (not from ill-conditioning: cond(S) ≈ 4–5
there). The new family never
forms any matrix-matrix product: `K, W, δK, δW` are Cauchy-contour quadrature
sums of `G(z)=(zS−H)⁻¹` applied to tall-skinny vector blocks on the **exact
physical `M_HS` pattern** (SpMM only). A single-atom displacement is rank ≤ 2m
(m=1 H, m=4 Si/C) so 3 Cartesian Hessian columns cost only 4m complex vector
solves per pole (Möbius zero-T contour; `fermi_contour_poles` Matsubara
keyhole contour for smeared metals/zero-gap). Full-SCC screening is exact via
the dense `N×N` static charge susceptibility χ — zero displaced SCC loops.

Verified parity (this machine, `--release`, GTX 1650, reproduced
2026-12-13): full-SCC spectrum vs dense f64 `DftbCpu` FD reference —
SiH₄ 0.023 cm⁻¹ RMS, Si₁₀H₁₆ 0.009 cm⁻¹ RMS, 71-atom Si₃₅H₃₆ 0.066 cm⁻¹ RMS,
quasi-metallic 0.030 eV-gap graphene ribbon 0.186 cm⁻¹ RMS (smeared f64
central state). `DftbCpu` is this project's own solver, not DFTB+.
End-to-end timings: Si₃₅H₃₆ 0.254 s, 279-atom Si-NC (837 columns) ~6.0 s
(~7.1 ms/col). OMM central/FIRE/MD matches dense step-for-step at 5–13×
speedups vs 1-thread `DftbCpu`.

**Corrected 2026-12-22.** The earlier "273×" and "82 min" compared the
analytic GPU Hessian with CPU finite differences (the 82 min was an
estimate). Against the dense *analytic* f64 Hessian
(`methods/dftb/hessian_dense.rs`): 0.03–0.05 s at 71 atoms, 1.9 s (16
threads) / 6.6 s (1 core) at 279 atoms. So the resolvent wins on the Hessian
step only above roughly 500 atoms, where O(N²) beats O(N⁴). It agrees with
that f64 reference to 0.063 / 0.074 cm⁻¹ (worst mode) at 71 / 279 atoms.
Displacing only symmetry-inequivalent atoms brings 279 atoms to 0.65 s on
either route. Details and plan:
[`reports/2026-12-22_sparse_gpu_review_and_plan.md`](../reports/2026-12-22_sparse_gpu_review_and_plan.md).

**Honest scaling caveats (details in report §5 — read before trusting):**
"matrix-free" is not O(N): dense orbitals `Norb×Nocc` + `Nocc²` overlaps in
OMM (dense ceiling ~1,000–1,500 atoms); dense `N×N` χ + f64 Schur solve;
dense `(3N)²` host Hessian + `O((3N)³)` eigensolve wall; resolvent response
vectors are not spatially truncated (per-column cost ∝ N, so a full
Hessian is O(N²)); measured decay says masking gains ≤ ~1.3× at 279–465 atoms
and pays only above ~1,000–3,000. The OMM needs a gap: metals now stop with
an error instead of returning unconverged numbers. `OmmDftbEngine` is
a **parallel engine** to `SparseDftb` (duplicates SK/γ/force wiring) —
consolidation is an open architectural decision.

**2026-09-23 — DFTB+ parity of the two Hessian columns.** User guide:
[`userguide/sparse_vibrations.md`](../userguide/sparse_vibrations.md) §0.
Skin in the jobs is 0.2 Å (one FIRE step of 0.1 Å). H/S radius is the
table decay (`sparse_hs_decay`); `r_K` is chosen separately (pbc silicon
leaks at 12 Å, holds at 14–16 Å). Carbon vibrations use `3ob-3-1`; Si–H
vibrations use `pbc-0-3` (matsci’s Γ optical phonon is ~1250 cm⁻¹).

Frozen density (`VIB_FROZEN`) plus H/S-only blocks (`VIB_HSONLY`) on the
relaxed 330-atom carbon particle (C₁₉₆H₁₃₄, E = −385.974 Ha, max|F| =
3.2×10⁻⁵): **0 imaginary modes**, lowest +9.6 cm⁻¹, 134 C–H stretches at
2842–2845 cm⁻¹, 0.6 s for 990 columns. The FIRE-step column (bold: two
commutators at η = 8, one McWeeny) was compared with a converged DFTB+
SCC Hessian on adamantane and Si₁₀H₁₆ at the DFTB+ minimum. Si–H
stretches: DFTB+ 2101–2158, FIRE step 2098–2163, frozen 2040–2097.
C–H: DFTB+ 2906–2992, FIRE step 2923–3011, frozen 2768–2803. Sorted
modes 7…78 differ by rms 40 cm⁻¹ (Si₁₀H₁₆) and 42 cm⁻¹ (adamantane).
Negatives are a few cm⁻¹ on the rigid-body slots, on our side and on
DFTB+. The FIRE-step column was not run for all 990 carbon columns.

## Summary

Sparse GPU DFTB for Si/H nanocrystal vibrations (300–1000 atoms): BSR4,
f32 TC2, analytic forces, FD Hessians. **Physics gates G3/F/G run on NVIDIA
with a CPU H0/S + host-NS + CPU force bridge.** Production owner `SparseDftb`
is coded; drive it with `dftb_engine` + `scripts/test_sparse_dftb_sih4.rhai`
(userguide `sparse_dftb.md`). Floor vs bugs: `f32_floor_sparse.md`.

**Manifest (source of truth):**
`tasts/Sparse_Nanocrystal_Vibrations/Sparse_Nanocrystal_Vibrations.manifest.md` **§0**
**Bugs vs floor vs pipeline:** `topical_audit/f32_floor_sparse.md`
**Interpolator fitter:** `topical_audit/sk_interpolation.md`
**Master task:**
`tasts/Sparse_Nanocrystal_Vibrations/Sparse_Nanocrystal_Vibrations.tasks.md`
**Implementation report:**
`tasts/Sparse_Nanocrystal_Vibrations/Sparse_Nanocrystal_Vibrations.report.md`
**GPT-5.6 review:**
`tasts/Sparse_Nanocrystal_Vibrations/Sparse_Nanocrystal_Vibrations.chat.md` line 2064+

## Status (revised 2026-09-16 — read `f32_floor_sparse.md` + manifest §0)

`SparseDftb` is now the persistent production loop (`sparse_dftb.rs`):
`set_coords`/`scc`/`forces`/`fire_step`/`relax`/`sparse_vibrations` all run
through one engine with frozen topology and prebuilt SpGEMM plans. End-to-end
FD Hessians were produced (si10h16, cube_Si65, R10). The per-eval mode ladder
is now a measured hierarchy (R10, h=0.02 Å, Hessian-column error vs cold
fixq): **clamped frozen-orbital** (`VIB_FROZEN=1` — explicit `K₀,W₀,q₀`
snapshot, ZERO device products) **5.5 ms @ 6.3%** → `VIB_LITE` 1-Newton +
DMM2 **64 ms @ 3.1%** → 1-Newton + DMM4 **105 ms @ 1.0%** → cold fixq ~345 ms.
The gated/certified variants (`VIB_DMUPD=1`) cost ~40% more in per-eval
residual checks — validation runs only. See
`reports/2026-09-16_sparse_dmm_warm_density_hessian.md` and
`topical_audit/hessian_eval_bottleneck.md`. Cube_Si65 absolute frequencies
remain ~5–15% stiff vs DFTB+ (energy-parity gap under investigation).

Device NS (N4) status per `f32_floor_sparse.md`; the force-validated gates
(R_H stationarity, dummy-lane occupation) fail loudly rather than falling back.

GPT-5.6 (commit `b269ab6`) found 22 issues; several are now stale (B-spline
eval is production; sparse SCC exists in `scc.rs`). The remaining split is
bugs / fitter / floor / missing pipeline — do not mix them.

**2026-09-19 — GPU-resident pair physics + multi-replica frozen batch
(report §15.24–§15.27, manifest §F):** the entire per-eval pair stage is
on device now — tiled γ matvec/γ′ force (n-body local-memory tiles), GPU
H/S SK assembly + analytic K/W contraction (`hs_contract`), repulsive
splines, per-atom force gather — gather-only, no atomics, no dense
matrices, explicit `RUST_DFTB_SPARSE_CPU=1` reference preserved. The
residency audit then eliminated ~155 MB/eval of PCIe traffic
(`GpuCentralState` device snapshots for K/Z/K₀/W₀; lazy H/S mirrors).
Frozen eval: 10.8 → 1.6 ms at R18 (1648 atoms). **F1 batch:** `gid(1)`
replica axis on the 5 eval kernels + `RUST_DFTB_VIB_BATCH` — each slot is
a *full independent 1648-atom eval* sharing read-only topology/SK/K₀/W₀,
bitwise-identical to sequential. Measured: B=8 → 0.31, **B=16 → 0.27
ms/eval (~5.9×)**, B=32 saturated; ~720× vs single-thread CPU (~194 ms).
Full 4944-column frozen Hessian: ~2.7 s of evals inside a ~139 s wall
dominated (~72%) by the dense host eigensolve — the next lever is
eigensolve replacement or F2 column-local subranges. **F5a DMM-lite
batch (done, report §15.28):** the same `gid(1)` axis extended through
the whole lite recipe (assemble → H_scc → B=Z·H → n_dmm×3 SpGEMMs → W →
contract) on ~310 MB/replica of value slabs; `forces_dmm_batch`,
`VIB_BATCH>1`+`VIB_LITE` → batched, non-lite fails loud. Bitwise vs
sequential (`test_sparse_dmm_batch_parity`, max|dF|=0). Measured: R10
107.8→~53 ms/eval (~2×), R18 257→~208 ms/eval (~1.24×) — memory-bound
(scattered 64 B B-reads, ~2 FLOP/B), not latency-bound; the gain is
removed host overhead, not parallel headroom. Cold fixq batching (F5b) additionally needs either
variable-convergence scheduling (active masks, compact job IDs — the
`Sparse_MultiSystem_Scheduler.chat.md` blueprint) or a calibrated
fixed-M TC2 recipe — same plumbing, more live matrices per replica.

## Implementations

| Component | Location | Status | Notes |
|-----------|----------|--------|-------|
| Sparse firewall | `methods/sparse/bsr4.rs`, `gpu_sparse.rs` | [*] P0 PASS | `sparse_firewall` feature |
| CPU/GPU B-spline eval | `interpolation.rs`, force V' | [*] eval | Extra-control **fitter** still stopgap zeros |
| Sparse D=2K, W=2KHK | `sparse_forces.rs` + CPU `compute_forces_from_dw` | [~] G3.3 | Allocation-heavy; not GPU-resident |
| Sparse SCC (real mix loop) | `scc.rs::run_sparse_scc` + `SparseDftb::scc` | [~] G3.2 / production owner | G3 still allocating. `SparseDftb` is the persistent loop |
| Geometry optimization | `tests/gate_f_geom_opt.rs` | [~] | FIRE 1.477 Å on NVIDIA; not marked done |
| Hessian parity | `tests/gate_g_hessian.rs` | [~] | Unsymmetrized FD-of-F; 0.11% vs dense; not marked done |
| Vibrational spectra | `sparse_vibrations` rhai → FD Hessian | [~] measured 2026-09-23 | C330 frozen: 0 imaginary, C–H at 2845. FIRE-step vs DFTB+ on adamantane and Si₁₀H₁₆: stretch bands agree, modes 7…78 rms ~40 cm⁻¹. Frozen stretches soft (C–H ~160, Si–H ~65). Guide §0. Cube65 ~5–15% stiff is the older ladder |
| Production `SparseDftb` lifetime | `sparse_dftb.rs` | [*] production | Persistent engine; central-state snapshot per column |
| FD-Hessian warm update | `sparse_system.rs::dmm_descend` / `linear_response`, `forces_frozen` | [*] validated | tier ladder: clamped 5.5 ms/6.3%, lite 64 ms/3.1%, 105 ms/1.0% |
| GPU pair physics (frozen eval) | `sparse_hs.cl::hs_contract`, `sparse_gamma.cl`, `rep_eval`, `force_gather` | [*] production | all-pairs device path, gather-only; CPU explicit ref; parity 1.2e-6 |
| Frozen multi-replica batch | `GpuFrozenBatch` + `forces_frozen_batch`, `VIB_BATCH` | [*] measured | gid(1) replica axis; bitwise vs sequential; B=16 → 0.27 ms/eval @R18 |
| DMM-lite multi-replica batch | `GpuDmmBufs` + `forces_dmm_batch`, `VIB_BATCH`+`VIB_LITE` | [*] measured | replica strides through assemble/HSCC/SpGEMM/W chain; bitwise vs sequential; B=16 → 53 ms/eval @R10, 208 ms/eval @R18 (memory-bound — scattered B-reads ~2 FLOP/B) |
| Tangent-response Hessian (masked SpGEMM) | `response.rs`/`response.cl` `TangentResponse` | experimental, correctness reference | complete masks ≤64 atoms; SiH₄/Si₁₀H₁₆ DFTB+ parity 0.095/0.350 cm⁻¹ RMS but ~600 SpGEMMs/col — see `tasts/Sparse_Nanocrystal_Vibrations/Hessian_Response.plan.md` |
| **Contour-resolvent response Hessian** | `resolvent.rs`/`resolvent.cl`, `compute_full_scc_resolvent_hessian` | [*] parity-verified 2026-12-13 | matrix-free SpMM on exact `M_HS`; zero-T Möbius + finite-T Matsubara contours; exact full-SCC Schur screening (dense χ); 0.009–0.19 cm⁻¹ RMS vs dense FD; ~7 ms/col @279 atoms |
| **Dense analytic Hessian (f64, CPU)** | `methods/dftb/hessian_dense.rs`, `core/symmetry.rs`, Rhai `omm_vibrations_dense` | [*] parity-tested 2026-12-22 | sum over states + coupled-perturbed SCC, T=0 and Fermi smearing; 4e-8–2e-6 rel. err vs FD; reference for the resolvent; O(N⁴) |
| **OMM central engine (SCC/FIRE/MD)** | `omm.rs`/`omm.cl` `OmmDftbEngine` | [*] parity-verified 2026-12-13 | matrix-free Kim–Mauri–Galli OMM, device-resident zero-alloc loops, f32/df64/f64 reductions; dense orbitals — NOT O(N) beyond ~1,000–1,500 atoms; parallel engine to `SparseDftb` (consolidation open) |

## Gate Status

| Gate | Description | Status |
|------|-------------|--------|
| B | Analytic force vs finite difference | [~] G3.3/G3.4 — analytic F vs dense 3.7e-6; energy-FD rel 4e-3 at h=1e-3 is floor |
| C | Locality sweep R_K × R_Z | [ ] false positive — redo on real Si/H (task D1) |
| D | Nonsingular padded Si/H basis | [*] PASS |
| E | Determinism, arithmetic sensitivity, Hessian h plateau | [ ] false positive — redo with analytic forces (task D2) |
| F | Geometry optimization | [~] investigating — FIRE 1.477 Å; not done |
| G | Same-geometry Hessian parity | [~] investigating — 0.11% vs dense; FD columns validated 0.3% ΔF vs cold fixq |
| H | Spectra at each method's own minimum | [~] 2026-09-23 cages are at the DFTB+ minimum, not each method's own. FIRE-step stretches match; frozen is soft. C330 frozen spectrum has no imaginary mode. Cube65 ~5–15% stiff is the older ladder |
| I | Scaling and whole-program profile | [~] frozen + lite-DMM columns batched (B=16 → 0.27 / 208 ms/eval @R18); wall now ~72% dense host eigensolve — eigensolve replacement or F2 column-local next |

## Remaining split (do not treat GPT-5.6 2026-09-09 list as current)

Stale: Hermite-as-production, “no sparse SCC”, Gate F 0.93 Å as the only F.
Current: `f32_floor_sparse.md` ID table. Still true from that review: Gate C/E
false positives; device NS N4; no persistent production owner; D/W not GPU-resident.

## Current plan (Phases A–E, see `tasks.md`)

- **Phase A** — Foundation: canonical C² spline (A1), TC2 fix (A2), plan
  integration (A3) — done
- **Phase B** — Sparse SCC solver, GPU-resident, self-consistent — done
  (`SparseDftb` production owner)
- **Phase C** — GPU-resident sparse analytic forces — done (sparse D/W
  contraction + pair-force kernel on device)
- **Phase D** — Correctness gates: redo C (D1), E (D2), then F (D3), G (D4),
  H (D5) — in progress (see gate table)
- **Phase E** — Performance: real counters, cell-list, degree buckets, packed
  plans, lane benchmark, symmetrization policy, scaling, production —
  **current focus**: stripped warm tiers landed (Phase E.1 — clamped
  5.5 ms / lite 64–105 ms per eval); next is batch-parallel ±h columns —
  the remaining order-of-magnitude lever

## Cross-References

- **Sparse TC2 purification:** `topical_audit/sparse_tc2_purification.md`
- **SK interpolation:** `topical_audit/sk_interpolation.md` (extra-control fitter)
- **Sparse floor vs bugs vs pipeline:** `topical_audit/f32_floor_sparse.md`
- **GPU SCC pipeline:** `topical_audit/gpu_scc_pipeline.md`
- **SCC Mulliken charges:** `topical_audit/scc_mulliken_charges.md`
- **Roadmap:** `DFTB_Reimplementation_Progress/OVERVIEW_Roadmap.md` §7.6
- **Manifest:** `tasts/Sparse_Nanocrystal_Vibrations/Sparse_Nanocrystal_Vibrations.manifest.md` (§13 checklist)
- **Master task:** `tasts/Sparse_Nanocrystal_Vibrations/Sparse_Nanocrystal_Vibrations.tasks.md`
- **Report:** `tasts/Sparse_Nanocrystal_Vibrations/Sparse_Nanocrystal_Vibrations.report.md`
- **GPT-5.6 review:** `tasts/Sparse_Nanocrystal_Vibrations/Sparse_Nanocrystal_Vibrations.chat.md` line 2064+ (DMM discussion ~10605+, Tier-1 rebuttal ~11600+)
- **FD-Hessian bottleneck:** `topical_audit/hessian_eval_bottleneck.md`
- **DMM warm-update report:** `reports/2026-09-16_sparse_dmm_warm_density_hessian.md`
