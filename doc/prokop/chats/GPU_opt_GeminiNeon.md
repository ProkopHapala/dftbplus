# USER

plese review this repo, there are substantial speed imporvements to DFTB+ on GPU, review what we have, we have some sparse solvers for vibrations hessian byt purification and some dense (I kinda forgot we tried several things) can you telel what is the status ?

---
---

# DEVIN

I've read the roadmap, CODEMAP, and the key reports. Here's the status review.

# Repo Status Review — GPU DFTB+ Speed Work

## Big picture

Two parallel GPU tracks exist, both on OpenCL/f32, both production-wired into `dftb_engine` + Rhai scripts:

1. **Dense multi-system** (`qmqm/gpu_*`) — batched many-replica SCC for scans/NEB, target molecules N≈6–250 orbitals
2. **Sparse BSR4 purification** (`methods/sparse/*`) — single large systems (300–1700 atoms), target vibrational Hessians

---

## Dense track — status: working, verified, but short of the 100× bar

**Production pipeline is complete and correct:**
- Device-resident SCC loop (zero PCIe in inner loop), CPU-driven DIIS, warm-start, active-mask for converged replicas, device FIRE, masked retry — all in `GpuDftb` (`eval`/`fire_step`/`md_step`)
- Accuracy vs CPU f64 is a non-issue now: GC proton-transfer PES **shape error 0.10 meV** on a 39.7 kcal/mol barrier, forces ~5e-6 Ha/Å. The old "f32 floor" hypothesis was refuted — the limiter was missing occupied-subspace repair, not arithmetic.

**Three eigensolvers were indeed tried** (you remembered correctly):

| solver | status | numbers |
|---|---|---|
| streaming direct cyclic Jacobi (`jacobi_cyclic_global_batched`) | baseline, superseded for n≤128 | bandwidth-bound streaming A/V every round, ~85% DRAM peak |
| **resident Jacobi** (`jacobi_resident_batched`, 2026-09-17/18) | **production default for n≤127** | A resident in `__local` (packed-triangular, 14.6 KB at n=86), rotations logged and replayed against V once per sweep. **2.0–2.3×** over direct at equal accuracy; end-to-end GC scan400: 4.01→2.19 ms/iter (**1.84×**), cumulative ~8× vs original baseline |
| **block Jacobi** (`block_jacobi_1wg`) | production for n>128 (DTH n=246) | DTH 6358→1745 ms ≈ 3.6× |
| **dense batched TC2 purification** (`gpu_purify.rs`, fused step kernel, 1 launch/iter, zero syncs) | implemented, tested, **not the production default** | **8.46 ms/solve at n=86/batch400 cold — beats Jacobi warm (9.7 ms)**; GEMM interior tuned to 6.2–7.8 TFLOPS (~17–22% peak) |

**Throughput (batch-400 scan, vs 1 CPU thread):** azaindole 22×, GC ~25× (post-resident), AT ~21×, DTH ~21×. Batch=1 GPU *loses* (0.5–0.9×) — launch overhead.

**Open/honest caveats:**
- The standing order is **100×** one CPU thread; current ~20–25×. Jacobi is round-latency-bound at ~5% of peak — that's why the TC2 purification path (GEMM-shaped, compute-bound) was built as the alternative, but it was never flipped to default.
- The "bold commutator step" (~8–14× Jacobi) exists but is explicitly **not converged** to the SCC density — experimental.
- `res-AV` variant untested (needs >48 KB local memory device); n>128 block kernel is bandwidth-bound the same way direct was — strip-residency is the named next lever.
- f32 fixed-point offset (~3–9e-6 in q) from f32 assembly + γ-spline — measured, accepted, not a bug.

## Sparse track (purification + vibration Hessians) — status: production, very fast, validated against DFTB+

This is further along than the roadmap's "⚠️" summary suggests. What exists in `SparseDftb`:

**Core machinery (all done, device-resident):**
- BSR4 format (4×4 atom blocks), GPU TC2 purification with exactly 2 SpGEMMs/iter, Newton–Schulz Z≈S⁻¹, sparse Mulliken, analytic forces (`D=2K`, `W=2KHK` via masked SpGEMM), tiled γ/γ′ kernels — no dense matrices, no atomics, no host roundtrips. Parity vs DFTB+ on benzene/coronene/circumcoronene < 6.5e-5 e.
- DFTB+ parity on real Hessians (2026-09-23): adamantane C–H stretches 2923–3011 vs DFTB+ 2906–2992 cm⁻¹; Si₁₀H₁₆ 2098–2163 vs 2101–2158; C₃₃₀ spectrum with **zero imaginary modes**, 990 columns in **0.6 s**.

**The FD-Hessian tier ladder** (the thing you tried several variants of — measured on R10, 330 Si, per displaced column):

| tier | products | ms/eval | column error |
|---|---:|---:|---:|
| clamped frozen (K₀,W₀,q₀) | 0 | 5.5 | 6.3% |
| 1 Newton-Z + DMM2-lite | 11 | 64 | 3.1% |
| 1 Newton-Z + DMM4-lite | 17 | 105 | 1.0% |
| cold fixed-q reference | ~50 | 345 | ref |

The **DMM warm-density commutator update** (`δK=−η(X+Xᵀ−2Y)`, 3 SpGEMMs/step) is the winner idea; several alternatives were measured and **refuted**: metric transport (99% error), single-step linear response, McWeeny/TC2 post-polish (H-blind, drifts the subspace). Key discriminator: accuracy of Z — one Newton correction unlocks the <6% tiers.

**Multi-replica batching (the big recent win, 2026-09-19):**
- Frozen batch: R18 (1648 atoms) **10.8 → 0.27 ms/eval at batch 16** — ~40× vs post-port, **~720× vs CPU**; full 4944-column Hessian in ~2.7 s, bitwise-identical to sequential.
- Lite-DMM batch: R10 107.8→~53 ms/eval (~2×); R18 only ~1.24× — SpGEMMs memory-bound (~2 FLOP/B on scattered reads).
- New wall: **~72% of time is now the dense 4944² host eigensolve** of the Hessian itself — next lever is eigensolve replacement, not more column batching.

**Known hard problem:** the f32 purifier floor is **~52 μHa/atom, linear in N** — even a complete mask at R10 misses DFTB+ by 17 mHa; McWeeny host-f64 polish diverges (the K fixed point is defective in-subspace). Named fixes not yet done: compensated f32 accumulation (A1) + LNV variational refinement (A2). Also: setup cost (geometric masks) scales worse than linear (6 s @ 330 atoms, 27 s @ 864).

## Other tracks (quick)

- **CDFT** (fragment charge constraints on dense GPU): done, validated, pyridone PCET demo.
- **PBC/k-point** path exists with Fortran parity.
- **CPU DFTB**: complete (H0/S, SCC, forces, all parity-verified).
- **xTB**: GFN1 done; GFN2 ~0.03–0.36% residual, debug deferred.
- **Davidson sparse eigensolver**: works on benzene, **fails on coronene/circumcoronene** (diagonal preconditioner too weak for near-degenerate frontier).
- **QM/QM inter-fragment coupling on GPU**: not started.
- No CI; several roadmap checkboxes are stale relative to the September reports.

## Bottom line

- **Sparse vibrations is the most complete success**: production-quality, DFTB+-parity Hessians at ~720× CPU for the force evaluations, with a clear measured tier ladder (accuracy vs cost) and the remaining bottleneck identified (host Hessian diagonalization + purifier noise floor linear in N).
- **Dense multi-system works and is accurate** (~20–25× per solve in batch), but the 100× goal is blocked by Jacobi latency; the batched TC2 purification alternative is built, tested, and already faster cold — the unmade decision is whether to make purification the production solve path.
- Both tracks have honest, measurement-driven docs; the roadmap file itself lags the reports (last updated 2026-09-13, while key results are 09-16 to 09-23).

Want me to dig deeper into either track — e.g., what it would take to flip dense to purification, or the sparse purifier noise-floor fix (A1/A2)?



---
---

# USER

OK, I remember there was some concpetual problem with the sparse purifier, that the purification preserved some subpace of occupied/unoccupied states, so we needed to introduce something else we have trying like 5 different strategies but most of them were very inaccurate or slow, I do not remember if we found ssatisfactroy solutuion. The importaint thing was if we can reuse somehow precalculated denmap, hamiltonian or somthing when we slightly change geometry so hamiltonian change, somehting like warm-starting linear response for estimating vibration spectra res finite-differenced in hessian calculations. Can you find more about that ?

---
---

# DEVIN

Yes — this is all documented, and the story is now clear. The conceptual problem you remember is real, it was measured precisely, and the answer that emerged is **not purification at all** but a complementary pair of operations. Here's the full picture:

## The conceptual problem (measured, not hypothetical)

TC2/McWeeny — any polynomial in K — **preserves the eigenvectors of the seed**. It can only push occupations toward 0/1 and restore idempotency; it converges to the occupied projector *of the seed's eigenbasis*, not of the new H. When geometry changes, H rotates its occupied subspace, and purification physically cannot follow that rotation. Worse: a wrong-subspace projector is a **self-consistent fixed point** of the purify map — trace and idempotency look perfect, so you can't detect it without the commutator certificate `R_H = ‖H(KS) − (KS)H‖` (implemented as `rh_stationarity`). <ref_file file="/home/prokophapala/git/dftbplus/doc/prokop/tasts/HBond_Relaxed_Scan_GPU/Alternative_Dense_Multi_Eigensolve.md" />

The complementarity, stated explicitly in the design notes: **purification changes occupations and preserves eigenvectors; the double-commutator (DMM) flow `dD/dt = −[D,[D,H]]` rotates eigenvectors and preserves occupations** (it minimizes `Tr(KH)` on the Grassmannian, `dE/dt = −‖[D,H]‖² ≤ 0`). Neither alone is a warm solver; you need both.

## The graveyard — everything tried and measured dead

| strategy | measured failure |
|---|---|
| reuse K_old as seed, purify | hard no-op fixed point — never responds to ΔH |
| β-blend with new Palser seed | residual floor ~1e-2, 379/400 replicas never converge |
| δK0 shift `K + (K0_new − K0_center)` | converges to **spurious fixed point**: charges off 0.23 e, comm=0.238 — it's the first-order change of the *initializer*, not of the occupied projector |
| XL extrapolation `2K₁−K₂` **inside the SCC loop** | diverges — the charge iteration is decelerating, extrapolation doubles per-iter error |
| metric transport `K←2K−K·S₁·K` alone | 99% force-column error — worse than doing nothing |
| single-step linear response (4 products) | 6.7% error ≈ frozen, costs 6× more — refuted |
| McWeeny/TC2 polish *after* DMM | H-blind, drifts the subspace — R_H 4.2e-5 → 7.5e-5; off by default |
| purifying a kernel whose trace already leaked | locks whatever wrong subspace the leak landed in |
| cross-geometry orbital transport `S_new⁻¹S_cross C_old` | wrong ansatz for atom-centered basis (commutator 0.7 vs 0.001) |
| learned constraint force Λ / LNV | warm start broken, thousands of iterations — "do not port it" |
| scaling K by Nocc/Tr to fix the trace | moves E_band by tenths of a Hartree; energy/forces no longer a pair |

## What actually works — two distinct use cases, two answers

The key realization: **`2K₁−K₀` across a geometry step (AO basis, along a continued displacement) is a good predictor, even though the same formula inside one SCC loop diverges.** And the right corrector is the commutator, not purification.

**1. FD Hessian columns (your vibration use case) — solved, in production.** This is the tier ladder from the DMM report: freeze or warm-update the *converged central density* K₀ at displaced geometries. The recipe that survives: carry frozen charges, one Newton update of Z=S⁻¹ (critical — Z accuracy is *the* tier discriminator), then 2–4 raw DMM steps `δK = −η(X+Xᵀ−2Y)` with `X=(ZH)K`, no retraction, no certification in the timed path. Result: **5.5 ms @ 6.3% error fully frozen → 64 ms @ 3.1% → 105 ms @ 1.0%, vs 345 ms cold**. Batched across ±h columns this gave the ~720× vs CPU on R18. So yes — precalculated K₀/W₀/q₀/Z reuse across small geometry changes **is** the production solution for Hessians. <ref_file file="/home/prokophapala/git/dftbplus/doc/prokop/reports/2026-09-16_sparse_dmm_warm_density_hessian.md" />

**2. FIRE geometry relaxation — solved by the "bold" recipe, but note the honesty caveats.** The strictly-certified trust-region variants (V1–V4) mostly *failed* the gate on SiH₄ (only 0.01 Å steps passed; 0.02+ Å didn't converge in 4 commutator steps). What shipped instead is `GeomStep::BoldXtrDmm` (B3): carry q_old, one Newton Z update, rebuild `H_scc(R_new, q_old)`, keep `2K₁−K₀` only if it doesn't raise R_H, **two commutator steps at η=8, one McWeeny, keep the kernel — no rescaling, no cold restart**, charge mixing α=0.2–0.5. Measured: SiH₄ 47 steps all downhill, final E within 5e-5 Ha of cold SCC, Tr(KS)=4.000000 exactly; R10 (330 Si) relaxation −311.0→−314.1 Ha over ~540 steps, Tr(KS) pinned at 459, warm step ~35–176 ms vs cold 1.9 s; R14 (864 atoms) step cost scales linearly with atoms. <ref_file file="/home/prokophapala/git/dftbplus/doc/prokop/tasts/Sparse_Nanocrystal_Vibrations/Warm_Geometry_DM.md" />

## Honest open issues

- **Force saturation at ~2×10⁻⁴ Ha/Å** on R10 — the relaxation stalls there (best 1.8e-4, then 40 steps no improvement). Not diagnosed as floor vs bug; 10⁻³ was initially claimed as the floor and was wrong.
- The profiling showed **74% of device time was the certificate** (`Tr(KS)`/`R_H` checks at 26 ms × 5/step), not the update — production now samples R_H only every 8 steps. So the "bold" path is fast partly because it's under-certified.
- The R10/R14 mask floor `R_H ≈ 2×10⁻³` means the strict gate had to be loosened to 1e-2 — the certificate can't distinguish "good warm step" from "wrong subspace" as sharply on truncated masks as on complete ones.
- The underlying **f32 purifier noise floor (~52 μHa/atom, linear in N)** is still open — the planned fixes (compensated accumulation, LNV variational refinement) are not done.
- On the **dense** side, the same fix was designed (§7.6.4 translation to the Löwdin-basis purifier: DMM rotation + occasional purification + R_H certificate) but dense production still runs Jacobi — the purification+commutator hybrid was never flipped to default there.

**Bottom line:** your memory is correct — purification alone was conceptually doomed for warm-starting because it can't rotate the occupied subspace, and ~5+ warm-seed strategies all failed measurably. The satisfactory solution found is the **complementary pair**: commutator (DMM) steps for subspace rotation + one McWeeny for occupation repair, seeded by `2K₁−K₀` extrapolation and frozen charges, with the R_H commutator as the only trustworthy certificate. For FD Hessians specifically this is production-validated against DFTB+; for relaxation it works but saturates at ~2e-4 Ha/Å force and is currently under-certified for speed.



---
---

# Gemini 4 Neon

I audited all 15 OpenCL kernel files (~13.5k LOC), their Rust drivers (sparse_system.rs, bsr4.rs, gpu_sparse.rs, gpu_scc_plan.rs, gpu_dftb.rs), and the recent
  performance mandates. Below is the technical status and the highest-leverage GPU/OpenCL and physics/numerical optimization opportunities — focused primarily on the
  purification / warm-density paths.
  ──────
  1. Current OpenCL Hygiene Audit (Atomics, f64, Shared Memory)

  The sparse kernels are remarkably clean (0 global atomics, 0 double arithmetic). The dense side still has specific policy/hardware leftovers:

   Area                             │ Finding                              │ Location                                  │ Impact / Fix
  ──────────────────────────────────┼──────────────────────────────────────┼───────────────────────────────────────────┼──────────────────────────────────────────────
   Global CAS Atomics               │ force_gamma_deriv_batched and        │ rust_dftb/src/qmqm/gpu_forces.cl:283-293, │ Replace with the tiled per-atom __local
                                    │ force_repulsive_batched still use    │ rust_dftb/src/qmqm/gpu_forces.cl:985-1151 │ gather pattern already proven in
                                    │ software atomic_cmpxchg spin-loops   │                                           │ rust_dftb/src/methods/sparse/sparse_gamma.cl
                                    │ (atomic_add_f32) + an O(N) serial    │                                           │ :128-170 (zero atomics, coalesced reads).
                                    │ loop to decode pair_id → (i,j)       │                                           │
   Residual f64 (double)            │ gpu_forces.cl still compiles #pragma │ rust_dftb/src/qmqm/gpu_forces.cl:810-843, │ Delete dead fp64 code in gpu_forces.cl;
                                    │ OPENCL EXTENSION cl_khr_fp64 + dead  │ rust_dftb/src/qmqm/gpu_tiled_jacobi.cl:60 │ switch Fermi tail in jacobi_resident_batched
                                    │ gamma_prime_full_f32 (superseded by  │ 6-607,                                    │ to f32 (or float-float) — freeing dred saves
                                    │ D8 f32 spline).                      │ rust_dftb/src/qmqm/gpu_tiled_jacobi.cl:11 │ 2–4 KB __local/WG right at the 48 KB SM cap.
                                    │ jacobi_resident_batched allocates    │ 18-1175                                   │
                                    │ __local double dred[WG] + software   │                                           │
                                    │ exp(double) in the Fermi tail;       │                                           │
                                    │ tiled_jacobi_batched runs a double   │                                           │
                                    │ strip matmul.                        │                                           │
   f32 Cancellation Bug in Sparse γ │ sparse_gamma.cl evaluates analytic   │ rust_dftb/src/methods/sparse/sparse_gamma │ Port the dense path's f32 species-pair cubic
                                    │ gamma_sub / gamma_sub_prime (dt2_cu  │ .cl:32-84                                 │ spline gamma_spline_pair
                                    │ = (t1²-t2²)³) in plain f32 — the     │                                           │ (rust_dftb/src/qmqm/gpu_forces.cl:886-908),
                                    │ exact formula that gave 3% force     │                                           │ cached in __local. Eliminates both
                                    │ error on N–H in dense (mio ΔU ≈      │                                           │ catastrophic cancellation on heteroatoms and
                                    │ 0.011).                              │                                           │ exp() calls in the O(N²) loop.
  ──────
  2. Sparse BSR4 Purifier Path — GPU & OpenCL Optimization Opportunities

  On R18 (1648 atoms), bsr4_spgemm_plan_Bsym / bsr4_spgemm_plan (rust_dftb/src/methods/sparse/sparse_bsr4_purification.cl:435-799) is hard DRAM-bandwidth bound at
  ~1.78 FLOP/B (vs RTX 3090 ridge ~38 FLOP/B). Every 128-FLOP 4 × 4 block FMA reads plan_a_idx (4 B) + plan_b_idx (4 B) + scattered B_jk (64 B) = 72 B, with zero
  reuse of B_jk across teams or replicas.

  2.1 Raise Arithmetic Intensity (the #1 kernel bottleneck — 3×–8× ceiling)
  1. Multi-row panel SpGEMM / Spatial Super-blocking (Reuse every fetched B block 4×):
      • Currently, 1 WG owns 1 atom row i, and 8 teams compute 8 different columns C_{i,j₀} … C_{i,j₇} — each team fetches a different random B block.
      • Because atoms are spatially localized in 3D, sorting atoms along a Morton/Hilbert curve makes 4 adjacent atoms {i₀, i₁, i₂, i₃} share ~85–95% of their
      M_K/M_{HS} neighbors.
      • Panel kernel: 1 WG owns R = 4 spatially adjacent rows (or pack into BSR16 = 4-atom superblocks). Stage A's 4 rows in __local (in k-slabs, see §2.2), and for
      each (j, k) fetch B_jk once (via float4) into registers/local and multiply against all 4 rows A_{i_0..i_3, k}.
      • Payoff: B global traffic drops ~4×, plan metadata drops ~4×, arithmetic intensity climbs from ~1.8 → ~7–10 FLOP/B (up to ~16–20 FLOP/B with full BSR16).
  2. Multi-replica Plan & Operand Sharing (for forces_dmm_batch_dev):
      • Currently, rep = get_group_id(1) spawns completely separate WGs per replica (rust_dftb/src/methods/sparse/sparse_bsr4_purification.cl:457-460), so B replicas
      re-read the entire plan_a_idx/plan_b_idx arrays B times (which is why batching saturated at 1.24× at R18).
      • Having one WG loop over 2–4 replicas in registers (reading plan once and sharing sa == 0 / sb == 0 operands like central Z or K₀) cuts plan + shared-operand
      bandwidth by 2–4×.

  2.2 Shared Memory Occupancy, Vectorization & Microarchitecture

  3. Eliminate the Static MAX_LEFT_BLOCKS Occupancy Cliff:
      • rust_dftb/src/methods/sparse/sparse_bsr4_purification.cl:472 statically allocates __local float lA[MAX_LEFT_BLOCKS*16] for every SpGEMM. At MAX_LEFT_BLOCKS =
      512 (default in rust_dftb/src/methods/sparse/gpu_sparse.rs:237), that is 32 KiB/WG → 1 WG/SM (128 threads/SM = 8.3% occupancy) — far too few warps to hide ~400-
      cycle scattered DRAM latency!
      • Even for H/S products where deg_hs ≈ 30 (1.9 KiB needed), the kernel reserves 24–32 KiB.
      • Fix: (a) Pass lA as a dynamic __local float* arg sized per-product to actual_max_deg(A); (b) Better yet, slab-tile lA in chunks of 64 blocks (4 KiB) with plan
      terms grouped by ia-slab — lifts occupancy to 8–12 WGs/SM AND removes the hard TRUNC_PRODUCTS degree cap noted in Sparse_Performance.md §5.
  4. Pack (plan_a_idx, plan_b_idx) into a Single uint & Use float4 (LDG.128 / LDS.128):
      • In rust_dftb/src/methods/sparse/bsr4.rs:757-760, plan_a_idx is u32 even though ia < 512 (10 bits) and nblock < 4M (22 bits). Packing (ia << 22) | bb into one
      uint halves plan size & bandwidth (8 B → 4 B/term) and removes 1 global load per inner-loop step.
      • In rust_dftb/src/methods/sparse/sparse_bsr4_purification.cl:605-608, Ab[4*r+0..3] and Bjk[4*c+0..3] are 16-byte aligned contiguous float4s, yet are issued as
      4 scalar loads each. Replacing with ((__local const float4*)lA)[ia*4 + r] and ((__global const float4*)B)[bb*4 + c] cuts load instructions 4×.
      • Remove if (ia >= na) { bad = true; break; } (rust_dftb/src/methods/sparse/sparse_bsr4_purification.cl:596) from the innermost FMA loop! The plan is static —
      validate ia < na once at upload on host so the compiler can software-pipeline the loop.
  5. Warp Divergence & Non-Coalesced Plan Reads:
      • With TEAM = 16, two teams share one 32-thread NVIDIA warp, working on different output blocks cb and cb+1 with different t1 - t0 lengths. Sorting C_col blocks
      within a row by descending term count (or using 16-thread cooperative prefetch of B with 2 rows/warp) reduces warp tail divergence.

  2.3 Fuse the 5-Kernel Elementwise Tail of Sparse DMM / NS / McWeeny

  6. Fuse DMM & Newton–Schulz Updates:
      • Look at each DMM step in rust_dftb/src/methods/sparse/sparse_system.rs:1685-1736 and rust_dftb/src/methods/sparse/sparse_system.rs:4289-4320: after the 3
      SpGEMMs, it launches 5 separate kernels (axpby copy X→knew → symmetrize knew → axpby 2knew-2Y → axpby K+step·knew → symmetrize K), touching the entire M_K
      matrix ~10 times (~320 MB/replica/step at R18!).
      • Fuse all 5 into one pair-owner kernel bsr4_dmm_update (using transpose_block[b] for b <= bt, exact 1-to-1 ownership): read K, X, Y at b and bt once, compute
      symmetric G_ij = X_ij + X_jiᵀ - (Y_ij + Y_jiᵀ), write K[b] and K[bt]. Drops knew buffer too.
      • Same for Newton–Schulz (rust_dftb/src/methods/sparse/sparse_system.rs:1593-1624: 3 kernels → 1, drops znew buffer, saving ~32 MB/replica at R18) and mcweeny +
      symmetrize (rust_dftb/src/methods/sparse/sparse_system.rs:4076-4087: 2 → 1).
  7. Half-Triangle SpGEMM for Symmetric Outputs:
      • Q = T·K, QZ = T_zs·Z, Y = T·X, W = B·K compute both (i,j) and (j,i) then average in bsr4_symmetrize. Computing only j >= i and writing both C[cb] and
      C[transpose_block[cb]] halves SpGEMM work (caveat: verify truncation symmetry when M_T ≠ M_K; exact when M_T = M_K or on full masks).
  8. Cache SK Tables in __local / __constant in sparse_hs.cl:
      • rust_dftb/src/methods/sparse/sparse_hs.cl:244-245 streams sk_ctrl from global memory on every pair eval (~32–48 scattered global loads/pair), unlike dense
      dftb_hamiltonian.cl which stages SK tables into __local.

  ──────
  3. Dense Purifier Path — GPU & OpenCL Optimization Opportunities

  Dense gemm_sq_iter_tri already hits 9–11 TFLOPS (~25–30% peak, 0.047 ms/square) at n = 86, yet the production purifier path still runs far below that:
  1. Wire Resident gemm_sq_iter_tri into gpu_purify.cl (Single-Launch Multi-Step Purifier):
      • rust_dftb/src/qmqm/gpu_purify.cl:199-470 (tc2_step_batched) still launches 1 kernel per TC2 iteration, ping-ponging Din ↔ Dout through DRAM and running two
      separate pur_reduce calls (~32 barriers/iter) instead of the merged 2-level gemm_red2_2lvl (~4 barriers) already built in rust_dftb/src/qmqm/gpu_gemm.cl:88-110.
      • For n ≤ 104 (GC n = 86 needs 88² × 4 = 30.9 KB < 48 KB), keep D resident in __local across an entire chunk of iterations using upper-triangle SYRK
      (gemm_sq_iter_tri). Eliminates DRAM traffic, launch bubbles (~27 μs/launch), and halves FLOPs.
  2. Fix the 22–32-Way Shared-Memory Bank Conflict in gpu_gemm.cl & 8-Way Conflict in As_t:
      • In rust_dftb/src/qmqm/gpu_gemm.cl:522 (Ls[(gj0 + c) * GEMM_LN + gi0 + r], GEMM_LN = 88) and rust_dftb/src/qmqm/gpu_gemm.cl:748: adjacent threads have gj0 = tx
      * 4, so stride = 4 × 88 = 352 ≡ 0 (mod 32)! Every single tx in the warp hits the exact same shared-memory bank (22–32-way conflict!) on both the er read and
      write-back.
      • Similarly, staging As_t[kk * 88 + m] (rust_dftb/src/qmqm/gpu_purify.cl:330) has stride 88 ≡ 24 (mod 32) → 8-way bank conflict, and initial Ls load
      (rust_dftb/src/qmqm/gpu_gemm.cl:432) reads Ag[m * n + k] strided by n (uncoalesced global read).
      • Fix: Pad LS_STRIDE = GEMM_LN + 4 (= 92, keeps 16-byte alignment for vload4 and cuts 22-way → 2-way) or apply a 2-op XOR bank-swizzle ((row ^ (col >> 2))) for
      0-way bank conflicts with full LDS.128 vector loads, and transpose the initial global load loop so k is contiguous across lid.
  3. Kill the 7 Single-Thread Control Kernels + Fuse Resident DMM + McWeeny:
      • The bold trust-region path (rust_dftb/src/qmqm/gpu_purify.cl:1113-1262) launches bold_seed, bold_arm_flag, bold_pend, bold_kcopy, dmm_update_veta,
      bold_trust_flag, bold_trace — several of which execute if (get_global_id(0) != 0) return; (1 active thread!) — paying a ~20–30 μs GPU launch/drain bubble per
      kernel plus DRAM roundtrips of T, Y, K², K³.
      • For n ≤ 88, K (30.9 KB) + a TK=8 k-slab of H' (2.8 KB) = 33.7 KB < 48 KB. One fused resident kernel can run T=H'K, Y=KT, K←K−sG, R_H trust check, and 3K²−2K³
      in a single launch with zero DRAM intermediates.
      • Also fuse orth_dv_ct_batched (rust_dftb/src/qmqm/gpu_matrix_ops.cl:2552-2577) directly into the As_t load of gemm_regtile_masked, and replace the O(n_{atoms}
      · n) scan in mulliken_kc_batched (rust_dftb/src/qmqm/gpu_matrix_ops.cl:2629-2634) with orb_rng (already used in force_gather_pairs).
  ──────
  4. Physics & Numerical Algorithms for Slightly Perturbed Hamiltonians (MD / Geometry Opt / FD Hessians)

  This is where the biggest order-of-magnitude gains live — especially because the repo has already proven experimentally why naive purification warm-starts fail and
  where steepest-descent DMM stalls.
  4.1 Why Steepest-Descent DMM Hits a Wall (κ = Δε / Δ_gap)

  For a perturbation δH', the exact first-order occupied–virtual response satisfies the Sylvester/Lyapunov equation:
  $$(\varepsilon_a - \varepsilon_i)\,\delta P_{ai} + \delta H'{ai} = 0 \implies \delta P{ai} = -\frac{\delta H'{ai}}{\varepsilon_a - \varepsilon_i}$$
  A single fixed-η DMM steepest-descent step scales mode (a, i) by 1 - s(εₐ - εᵢ). Stability caps s < 2/Δε, so the HOMO–LUMO mode decays only at rate (κ - 1)/(κ + 1)
  where κ = Δε/Δ{gap} ≈ 15–50. That explains both why linear1 failed (one scalar s cannot invert a 30 × spread in (εₐ - εᵢ)) and why R10 needed 4–6 steps (1.7×/step)
  while formic/GC blew up at η = 8.

  4.2 High-Impact Algorithmic Upgrades

  A. FD Hessians: Exploit Single-Atom Locality + Solve Directly for δK (Eliminates f32 Cancellation AND O(N) Waste!)
  When displacing one atom α by h in a 330–1648 atom nanocrystal:
  1. δH and δS are nonzero only on the ~25–40 blocks incident to atom α (< 0.5% of the matrix at R18!), yet forces_dmm_batch_dev currently runs full-crystal
  hs_assemble, O(N²) gamma_v/gamma_force, full-crystal Newton–Schulz Z, and 15 full-crystal SpGEMMs!
  2. Exact First-Order / Localized Z = S⁻¹ Update (~100× cheaper than full Newton):
      • Since δS is supported only on row α and column α (rank ≤ 8 orbitals!), δZ = -Z₀(δS)Z₀ only multiplies the single block-row/column of Z₀ touching atom α's ~30
      neighbors:
    δZᵢⱼ = -   ∑     ⎛Z     δS   Z     + Z     δS   Z    ⎞
            k∈N_S(α) ⎝ 0,iα   αk  0,kj    0,ik   kα  0,αj⎠

  • Cost is O(deg_Z²) instead of O(N · deg_Z²) — ~100×–500× less work than 1 full-crystal Newton iteration (and an exact rank-8 Woodbury solve gives S⁻¹ to machine
  precision!).

  3. Solve for δK Directly (Linearized Response / Localized Patch DMPT) — Fixes f32 Cancellation:
      • Critical f32 pathology: At h = 0.02 Å, ‖δK‖/‖K₀‖ ∼ 10⁻³. Computing K(±h) = K₀ ± δK in f32 (24-bit mantissa) immediately loses ~10 bits of δK to cancellation
      against K₀, and SpGEMM noise O(deg · ε_{f32}) ∼ 10⁻⁵ on K₀ becomes ~1% error on δK!
      • Instead, formulate the perturbation directly in δK (with analytic ∂H/∂R_α, ∂S/∂R_α — or finite δH, δS):
          • Option 1 — Localized Patch DMM / Sylvester CG for δK: By Kohn's nearsightedness principle, δKᵢⱼ decays exponentially away from atom α. Solve the
          linearized tangent-space Sylvester equation

    (I - P₀) (δB) K₀ + sym + [H₀, δK]       = 0
                                     metric

       restricted to the **local active subgraph** within r_{resp} ≈ r_K of atom α (~15% of atoms at R18 → **O(1) per column, O(N) total Hessian** instead of O(N²)!).
  All 24 bits of f32 precision go purely into δK. Using **analytic ∂H/∂R_α, ∂S/∂R_α** also cuts `±h` in half (2×) and removes FD step-size error completely.
     - **Option 2 — Niklasson Density Matrix Perturbation Theory (DMPT, PRL 2004):** Differentiate the central geometry's TC2 polynomial chain (Xₙ₊₁ = Xₙ² ⟹ δXₙ₊₁ =
  XₙδXₙ + δXₙXₙ) starting from δX₀ on the local patch around atom α. Gives the **exact** derivative ∂K/∂R_α matching cold TC2 with zero η tuning and zero f32
  cancellation against K₀ (note: requires storing or recomputing the ~20–25 central Xₙ matrices, or running only on the local patch).
  4. O(N) Incremental ΔV and ΔFᵧ for Single-Atom Moves:
      • In sparse_gamma.cl, moving atom α only changes column/row α of γ: $\Delta V_i = [\gamma(r'{i\alpha}) - \gamma(r{i\alpha})]\Delta q_\alpha$ is O(N) instead of
      O(N²) (~1648× fewer pair evals at R18).
  B. Faster Subspace Rotation (MD / FIRE / Hessians): Break the O(κ) Barrier
  5. Chebyshev Step-Size Schedule {s₁, …, sₘ} on DMM (Zero Extra FLOPs / Memory / Syncs!):
      • Replace m identical steps s = η/Δε with the m Chebyshev roots on [Δ_{min}, Δε]:
                           2
    sₖ = ──────────────────────────────────────
                                    ⎛(2k - 1)π⎞
         Δε + Δ    + ⎛Δε - Δ   ⎞ cos⎜─────────⎟
               min   ⎝      min⎠    ⎝   2m    ⎠
  • Contracts error as O(√κ) instead of O(κ): 2 Chebyshev steps match ~4–6 fixed-η steps, completely deterministic (smooth forces, no step-size jitter), zero extra
  SpGEMMs, zero extra buffers. (Pair large and small sₖ in alternating order so intermediate overshoot stays inside the McWeeny basin; needs only a rough lower-bound
  estimate Δ_{min} ∼ Δ_{gap}.)

  6. Barzilai–Borwein (BB) / Grassmannian CG:
      • For tight/certified solves (or when Δ_{gap} is unknown), BB step sₖ = ⟨ΔK, ΔG⟩/⟨ΔG, ΔG⟩ automatically adapts to the actual excited eigenmodes of ΔH (often
      much better conditioned than full Δε/Δ_{gap}) at the cost of one cheap Frobenius inner product (no extra SpGEMM).
  7. 2nd-Order BCH / Exponential Rotation Instead of Raw Tangents + H-Blind McWeeny:
      • Raw K ← K - sG leaves the idempotent manifold at O(s²), forcing either tiny s or H-blind McWeeny retractions (which measured worse R_H and column error on
      truncated masks).
      • Parametrizing K(Δ) = e^ΔKe^{-Δ} ≈ K + [Δ, K] + 1/2 [Δ, [Δ, K]] with skew-symmetric Δ = -s[K, H] (or non-orthogonal metric equivalent) preserves both
      idempotency and Tr(KS) = N_{occ} to O(s³) while staying coupled to H. Notice [Δ, K] = -sG is already computed — the 2nd-order correction keeps the trajectory
      on-manifold without H-blind drift.


  C. Fixing the SCC–DMM Coupling & Non-SCC Force Bias (Why Dense BoldXtrDmm Walked Off Jacobi SCC!)

  8. Why N=8 DMM Steps Made Formic/GC Worse (Bold_Step_Accuracy.md):
      • Converging K on a frozen stale H_{scc}(q_{old}) computes the unscreened charge response δq₀, which in polar molecules overshoots the screened SCC response
      δq_{SCC} = (I - χ₀γ)⁻¹δq₀ by 2–5 ×! That's why N=8 gave 48% force error on formic acid while N=1 gave 8.5%.
      • Two principled fixes:
          • Direct minimization of E_{SCC}[K]: Since ∂E_{SCC}/∂K = 2H_{scc}(q(K)) and rebuilding H_{scc} costs only 1.4% of an iteration (0.03 ms dense), update q(K)
          and H_{scc} inside every DMM/CG step (with a small charge damping or Krylov/DIIS preconditioner). Every step then descends the true self-consistent energy
          surface E_{SCC}[K], not a stale frozen-q surface.
          • Niklasson XL-BOMD / Shadow Harris–Foulkes Functional (Best for MD & FIRE): Propagate auxiliary charges n(t) (just an N_{atom}-vector!) via dissipative
          Verlet, solve K[n] once per geometry step (using warm Chebyshev-DMM), and evaluate the shadow energy & force:



    E      [n] = 2 Tr(K[n] H₀) + 1/2 (2q[n] - n)ᵀγ n + E
     shadow                                             rep

       Its error is **quadratic** O(‖q - n‖²) instead of linear O(‖q - n‖), and its analytic force (using q_{eff} = 2q - n in the double-counting term) is **exact**
  for E_{shadow} — eliminating the first-order Pulay/non-SCC force bias that caused `BoldXtrDmm` to saturate at 2 × 10⁻⁴ Ha/Å on R10 and 2–11% error on formic/GC!

  D. Finite-Temperature All-GEMM Purification (Unblocking Dense GC/AT Production Scans)

  9. Recursive Fermi Operator Expansion (RFOE / SP2-Fermi) Instead of Plain Chebyshev-FOE:
      • Dense TC2 failed on 207/400 GC replicas solely because TC2 is T = 0 while production runs k_BT = 0.002 Ha (βΔε ≈ 1500). Plain Chebyshev-FOE scales linearly as
      O(βΔε) ∼ 1000 matmuls — way too slow.
      • RFOE (Niklasson 2003, PRB 68, 233104) uses the exact doubling identity fᵦ(H) = [1 + (e^{β(H-μ)/2ᵐ})^{2ᵐ}]⁻¹:


                  β
    X₀ = 1/2 I - ──── (H' - μI),     Xₖ₊₁ = Xₖ²(Xₖ² + (I - Xₖ)²)⁻¹
                 2ᵐ⁺²

  • Scaling is logarithmic: at βΔε = 1500, m = 9 steps suffice!
  • The denominator Mₖ = Xₖ² + (I - Xₖ)² = I - 2Xₖ(I - Xₖ) has eigenvalues strictly in [0.5, 1.0] (κ ≤ 2!!), so its inverse converges to f32 precision in 2
  Newton–Schulz iterations (or 3-term Horner on Y = 2X(I - X) ∈ [0, 0.5]), all using the fast resident symmetric-square SYRK kernel (0.047 ms/sq).
  • Warm-start μ from the previous SCC iteration and update μ via Newton's step Δμ = (Tr(Xₘ) - N_{occ})/(β Tr(Xₘ(I - Xₘ))) (available in 1 trace!). This is ~100%
  GEMM/SYRK, f32-stable, resident in __local, and solves the finite-T blocker.
  ──────
  5. Recommended Priority Order

   Priority │ Track                 │ Change                                         │ Expected Gain                              │ Risk / Effort
  ──────────┼───────────────────────┼────────────────────────────────────────────────┼────────────────────────────────────────────┼───────────────────────────────────
   1        │ Sparse (Algo)         │ Chebyshev 2–3 step η-schedule in dmm_descend / │ 1.5–2× fewer SpGEMMs at equal force error  │ Trivial (pass array of sₖ, zero
            │                       │ forces_dmm_batch_dev                           │ (105 → ~55–65 ms on R10)                   │ kernel changes)
   2        │ Sparse (OCL)          │ Fuse 5-kernel DMM tail + 3-kernel NS tail;     │ ~1.5–2.5× SpGEMM/step speedup + higher SM  │ Low–Medium (localized to
            │                       │ float4 loads + packed uint plan + remove       │ occupancy + lower VRAM                     │ sparse_bsr4_purification.cl &
            │                       │ inner-loop ia >= na + dynamic __local slabbing │                                            │ bsr4.rs)
   3        │ Sparse (OCL)          │ 4-row spatially sorted panel SpGEMM (reuse     │ ~3–4× on bandwidth-saturated SpGEMM        │ Medium (new plan layout + kernel)
            │                       │ each B_jk 4× across Morton-ordered rows)       │ (breaks the 2 FLOP/B wall)                 │
   4        │ Sparse (Phys)         │ Localized δZ = -Z₀(δS)Z₀ + linearized patch δK │ 10–30× at R18 (O(N) vs O(N²) Hessian) +    │ Medium–High (new local-patch
            │                       │ for FD/analytic Hessians (+ O(N) ΔV/ΔFᵧ)       │ removes f32 cancellation against K₀        │ Hessian mode)
   5        │ Dense (OCL)           │ Fix Ls 22-way bank conflict + wire resident    │ 2–4× on dense purify/bold steps            │ Medium (primitives already proven
            │                       │ gemm_sq_iter_tri + fused DMM/McWeeny into      │                                            │ in gpu_gemm.cl)
            │                       │ gpu_purify.cl (kill 7 single-thread control    │                                            │
            │                       │ kernels)                                       │                                            │
   6        │ Dense + Sparse (Phys) │ Shadow XL-BOMD functional (for MD/FIRE) + RFOE │ Fixes non-SCC force bias (relaxation floor │ Medium–High (validates directly
            │                       │ finite-T purification (for GC/AT scans)        │ / 1-step MD) & unblocks finite-T dense     │ against existing Jacobi/DFTB+
            │                       │                                                │ purify                                     │ parity tests)

  If you'd like to start implementing any of these, #1 (Chebyshev DMM schedule) + #2 (fused DMM/NS update + float4 + packed plan + dynamic __local) on the sparse
  path, or #5 (bank-conflict fix + resident SYRK fusion) on the dense path, are clean, self-contained wins we can benchmark right away on si10h16 / bounded R10 or GC.





---
---

# Astra 6.3

I reviewed Gemini's proposal against the actual Rust/OpenCL implementation, the experimental reports, and the latest commits. **There are some very good ideas here, but also several incorrect mathematical claims, overly optimistic performance estimates, and one potentially serious correctness issue in our existing Hessian calculation.**

My main conclusion is that we should prioritize **changing the mathematical formulation of the vibration calculation**, rather than investing most of our time in making the existing SpGEMM kernels faster.

The fundamental opportunity is that we are repeatedly solving nearly identical electronic problems, when what we actually want is the **derivative of one electronic solution**.

I also noticed that somebody is already modifying `gpu_sparse.rs`, `sparse_system.rs`, `sparse_bsr4_purification.cl` and `gpu_gemm.cl` in the current working tree. Some of Gemini's proposed optimizations are already present in those uncommitted changes. I have not modified anything.

# 1. Critical findings before optimizing

## 1.1 Possible serious bug: Hessian columns contaminate each other

This is the most important thing I found during this review.

The finite-difference Hessian driver explicitly intends to restore identical electronic conditions before every displacement:

```rust
eng.restore_central_state();
eng.set_coords(&work);
eng.scc(80, scc_tol);
```

<ref_snippet file="/home/prokophapala/git/dftbplus/rust_dftb/src/bin/dftb_engine.rs" lines="2358-2393" />

However, `restore_central_state()` restores:

- The central density kernel `K`.
- The central inverse overlap `Z`.
- The central charges `q`.
- DIIS state, by resetting it.

It does **not** restore the extrapolation history `k_hist0`, `k_hist1`, or the number of historical kernels.

<ref_snippet file="/home/prokophapala/git/dftbplus/rust_dftb/src/methods/sparse/sparse_dftb.rs" lines="2930-2966" />

Meanwhile, every successful `scc()` call commits its density into that history:

<ref_snippet file="/home/prokophapala/git/dftbplus/rust_dftb/src/methods/sparse/sparse_dftb.rs" lines="1606-1617" />

And the `BoldXtrDmm` geometry step extrapolates from that history, **overwriting the restored central density**:

<ref_snippet file="/home/prokophapala/git/dftbplus/rust_dftb/src/methods/sparse/sparse_system.rs" lines="4081-4112" />

<ref_snippet file="/home/prokophapala/git/dftbplus/rust_dftb/src/methods/sparse/sparse_dftb.rs" lines="2173-2198" />

Consider the sequence:

| Evaluation | Intended seed | Potential actual extrapolated seed |
|---|---|---|
| Central | Cold TC2 | Cold TC2 |
| Atom 1, x, +h | K₀ | K₀ |
| Atom 1, x, −h | K₀ | 2K(+h)−K₀ |
| Atom 1, y, +h | K₀ | 2K(−h)−K(+h) |
| Atom 1, y, −h | K₀ | History from unrelated directions |

The extrapolation is physically meaningful for MD and sometimes FIRE, where successive configurations follow a trajectory.

**It is not meaningful for independent Hessian displacements.**

The sampled stationarity check makes this even more concerning, because it does not examine every extrapolation.

This could introduce:

- Dependence of the Hessian on atom ordering.
- Dependence on whether +h or −h is evaluated first.
- Artificial Hessian asymmetry.
- Errors hidden by the final Hessian symmetrization.
- Artificial coupling between unrelated vibrational coordinates.

This is a source-level finding; I have not yet measured its numerical impact. It affects the ordinary bold SCC displacement path, not necessarily the separate frozen and fixed-charge batched DMM paths.

**My recommendation:** For Hessian calculations, use `BoldDmm`, without history extrapolation, starting from the same central K₀ for every displacement. Preserve extrapolation for actual geometry trajectories.

Before anything else, evaluate a few Hessian columns in three different orders and compare the raw, unsymmetrized results.

---

## 1.2 We have not actually established that the quantitative sparse Hessian problem is solved

I need to correct my earlier assessment.

The project's own performance document explicitly says:

> The seedless 1-Newton+DMM4 recipe has a 1.0% force-column measurement on R10 and no published frequency table.

<ref_snippet file="/home/prokophapala/git/dftbplus/doc/prokop/tasts/Sparse_Nanocrystal_Vibrations/Sparse_Performance.md" lines="417-426" />

There are three distinct levels of evidence:

| Method | What has actually been established |
|---|---|
| Frozen density | Extremely fast, but substantial systematic frequency errors |
| DMM4-lite | Approximately 1% error on sampled R10 columns against cold fixed-q |
| Bold electronic step | Encouraging frequency agreement on small cages, subject to the history issue above |

The famous **720× speedup is for frozen-density force evaluations**, not the quantitative electronic-response calculation.

The newer vibration guide also explicitly states that `VIB_HSONLY` discards long-range electrostatic Hessian blocks.

<ref_snippet file="/home/prokophapala/git/dftbplus/doc/prokop/userguide/sparse_vibrations.md" lines="22-43" />

Consequently, neither the accuracy nor the performance of a fully quantitative 1,000–2,000 atom SCC Hessian has been established yet.

That is the real remaining target.

# 2. Review of Gemini's proposed optimizations

My assessment:

| Proposal | Verdict | Priority |
|---|---|---|
| Multi-row panel SpGEMM | Excellent structural optimization | High |
| Spatial ordering of atoms | Good, particularly in conjunction with panels | High |
| Chebyshev DMM step schedule | Worth testing, but mathematical caveats | High |
| Localized δZ update | Excellent, can be improved further | Very high |
| Direct δK response | Best idea in the document | Very high |
| Incremental γ and force calculation | Correct idea for fixed charges, incomplete for SCC | High |
| Fused DMM/NS updates | Good, already being implemented | High |
| Packed plan indices | Useful memory saving, limited standalone speedup | Medium |
| Dynamic local-memory sizing | Sensible | Medium |
| Half-triangle SpGEMM | Dangerous on truncated intermediates | Conditional |
| Dense resident TC2 | Good engineering, but does not solve warm-start physics | Medium |
| BCH rotation | Wrong sign as written; questionable cost/benefit | Low |
| XL-BOMD shadow functional | Valuable, but dense experiments already exist | High for MD |
| Recursive finite-T FOE | Interesting research direction, incorrect cost estimate | Low initially |

## 2.1 Chebyshev acceleration — good idea, but not quite as simple as claimed

Gemini correctly identifies the conditioning problem.

For a fixed Hamiltonian in an orthogonal representation, the first-order occupied–virtual response is governed by the excitation energies:

\[
\omega_{ai}=\varepsilon_a-\varepsilon_i.
\]

A gradient step reduces the error in each component according to

\[
e_{ai}^{(k+1)}
=
(1-s_k\omega_{ai})e_{ai}^{(k)}.
\]

A fixed step is therefore very inefficient when excitation energies have a broad distribution.

The proposed Chebyshev schedule is mathematically appropriate **for a linear, positive-definite operator with a known spectral interval**.

However, our actual situation involves:

- Nonorthogonal atomic orbitals.
- Approximate, truncated \(S^{-1}\).
- Sparse products with intermediate truncation.
- A density which is not exactly idempotent.
- Potentially changing SCC charges.
- Unknown effective lower spectral bound.

The effective operator is not necessarily the simple positive-definite operator assumed by the argument.

Moreover, the predicted improvement is exaggerated.

For example, take \(\kappa=30\). The theoretical worst-case contraction for optimal fixed-step Richardson iteration and Chebyshev iteration is:

| Steps | Fixed optimal step | Chebyshev |
|---:|---:|---:|
| 1 | 0.935 | 0.935 |
| 2 | 0.875 | 0.778 |
| 3 | 0.819 | 0.599 |
| 4 | 0.766 | 0.436 |
| 6 | 0.670 | 0.216 |

Two Chebyshev steps being approximately equivalent to four fixed steps is plausible in this example. It is not a guarantee for the actual force response.

There is another detail: our successful sparse steps use

\[
s=\frac{8}{\varepsilon_{\max}-\varepsilon_{\min}},
\]

which already suggests that our cached spectral interval is a considerably conservative estimate of the dynamically relevant spectrum.

Blindly using the entire Gershgorin interval for Chebyshev might actually make the first experimental version slower.

**I would test Chebyshev, but I would not make it the main algorithmic bet.**

## 2.2 Half-triangle SpGEMM — not generally valid

Gemini proposes calculating only half of several products and mirroring the result.

<ref_snippet file="/home/prokophapala/git/dftbplus/doc/prokop/chats/GPU_opt_GeminiNeon.md" lines="233-236" />

The problem is that algebraic symmetry and computational symmetry are different things.

For example:

\[
Y=(KS)(ZHK).
\]

With exact matrices and \(SZ=I\):

\[
Y=KHK,
\]

which is symmetric.

But in our implementation:

\[
Y=\mathcal M_K\left[
\mathcal M_T(KS)\,
\mathcal M_X(ZHK)
\right],
\]

where \(\mathcal M\) denotes sparse truncation.

This is not necessarily symmetric, even if the final mask is symmetric. A common mask for intermediates is insufficient by itself.

Similarly:

\[
W=2ZHK
\]

is symmetric only when the generalized electronic stationarity condition is satisfied.

We are deliberately working with **incompletely converged densities**, so the antisymmetric component is not necessarily negligible.

Computing half and mirroring would replace

\[
\frac{Y+Y^T}{2}
\]

by an arbitrary selection of one of the two directions. That can introduce atom-order-dependent errors.

The repo has already hit a closely related problem with asymmetric right operands producing incorrect products.

**I would only use triangular evaluation for products proven symmetric under the actual implemented sparse contraction, not merely under exact matrix algebra.**

## 2.3 The GPU memory optimizations have exaggerated speedup estimates

The underlying observation about SpGEMM is correct:

\[
I_{\mathrm{current}}
\approx
\frac{128}{64+8}
=
1.78\ \mathrm{FLOP/byte}.
\]

But packing two plan indices from 8 bytes to 4 bytes gives, under that same traffic model:

\[
\frac{72}{68}=1.059.
\]

That is approximately **6% maximum bandwidth improvement from index packing alone**, assuming the right operand really comes from DRAM on every access.

It can still be worthwhile because plan memory is large and cache residency may improve.

Similarly, `float4` reduces the number of explicit load instructions but does not necessarily reduce the amount of data transferred. The compiler may also already vectorize some accesses.

The most promising optimization is the one that genuinely changes the reuse factor:

**Reuse one fetched B block across several output block rows.**

That is qualitatively different from merely optimizing how we load it.

Also, the occupancy claim in the proposal confuses the OpenCL per-workgroup local memory limit with the total shared memory available per SM. They are not generally the same. Actual occupancy must include register pressure, shared-memory configuration and device-specific allocation granularity.

## 2.4 Dense bank-conflict analysis needs correction

The current working tree already contains:

```c
#define GEMM_LSTRIDE (GEMM_LN + 4)
```

<ref_snippet file="/home/prokophapala/git/dftbplus/rust_dftb/src/qmqm/gpu_gemm.cl" lines="44-49" />

However, the proposed justification is incomplete.

For a scalar access stride of 368 floats:

\[
368\bmod32=16.
\]

That visits only two banks for a sequence of distinct addresses. It does **not** automatically imply a two-way bank conflict. Depending on lane mapping, it could be an eleven- or sixteen-way conflict.

Vectorized instructions further complicate the analysis because NVIDIA splits warp-wide accesses into transactions.

Also, in the actual initial load loop, `k` is already contiguous across consecutive `lid` values, contrary to Gemini's claim:

<ref_snippet file="/home/prokophapala/git/dftbplus/rust_dftb/src/qmqm/gpu_gemm.cl" lines="432-438" />

I would benchmark several physical layouts, including padding by 1, 2 and 4, and XOR-swizzled layouts, before assuming the conflict is eliminated.

## 2.5 Recursive finite-temperature FOE — several mathematical errors

The recursive identity is valid:

\[
X_{n+1}
=
X_n^2
\left[X_n^2+(I-X_n)^2\right]^{-1}.
\]

And yes, when \(0\le X\le I\), the denominator has eigenvalues in \([0.5,1]\).

But Gemini's claim that this implies an inverse accurate to f32 in two Newton–Schulz steps is incorrect.

Starting with \(Z_0=I\), the worst-case residual is initially 0.5.

Newton–Schulz squares that residual:

| Iteration | Worst-case residual |
|---:|---:|
| 0 | 0.5 |
| 1 | 0.25 |
| 2 | 0.0625 |
| 3 | 0.003906 |
| 4 | 1.53×10⁻⁵ |
| 5 | 2.33×10⁻¹⁰ |

Two iterations leave up to **6.25% residual**, not f32 precision.

A better-scaled initial inverse helps, but the proposed cost accounting still does not hold.

There are two more problems:

- The proposed chemical-potential Newton correction has the wrong sign if added directly to μ. Excess electrons require decreasing μ.
- Nine recursion levels describe the temperature-doubling count, not the total number of matrix multiplications or the error of the initial linear approximation.

This is still an interesting approach, but I would not prioritize it above the existing warm Jacobi and shadow-potential work.

## 2.6 BCH rotation has a sign error

The proposal uses

\[
\Delta=-s[K,H]
\]

and

\[
K_{\mathrm{new}}=e^\Delta K e^{-\Delta}.
\]

For the standard convention \([A,B]=AB-BA\), the first-order term is

\[
[\Delta,K]=+s[K,[K,H]],
\]

which is the **uphill** direction for the stated minimization.

The descent generator instead uses

\[
\Delta=+s[K,H].
\]

The general idea of structure-preserving rotation is valid, but it also requires additional matrix products, and truncating the BCH series does not guarantee the exact invariants of the exponential.

I would rather address the linear-response problem directly.

# 3. My main proposal: differentiate the electronic problem directly

This is where I think we can obtain much larger gains.

We currently do something like:

```text
Central geometry
    ↓
Converged K₀, Z₀, q₀
    ↓
For each atom and direction:
    R₀ + h → update electronic state → calculate F+
    R₀ − h → update electronic state → calculate F−
    Hessian column = −(F+ − F−)/(2h)
```

But the quantity we actually need is:

\[
\Phi_{\alpha\beta}
=
-\frac{\partial F_\alpha}{\partial R_\beta}.
\]

We don't fundamentally need two new electronic states.

We need the derivative of the original one.

There are three levels of implementation I would investigate, in increasing sophistication.

---

# 4. Idea A — An almost free improvement: share the ±h electronic response

**This is the first new algorithm I would implement.**

For sufficiently small displacement:

\[
K(+h)=K_0+hK'+h^2K''/2+\cdots
\]

\[
K(-h)=K_0-hK'+h^2K''/2+\cdots
\]

and similarly for other electronic quantities.

We can exploit this by evolving the **odd part of the electronic response** rather than two almost identical full densities.

Define

\[
\delta K=\frac{K(+h)-K(-h)}{2}.
\]

Then

\[
K_\pm \approx K_0\pm\delta K.
\]

The same applies to \(\delta H,\delta S,\delta Z,\delta q,\delta W\).

### The useful algebraic identity

For any matrix product:

\[
A_\pm=A_0\pm\delta A,\qquad
B_\pm=B_0\pm\delta B
\]

we have

\[
\frac{A_+B_+-A_-B_-}{2}
=
A_0\delta B+\delta A B_0.
\]

The quadratic perturbation cancels exactly.

This is simply forward differentiation of the existing matrix computation.

The important point is that the central products can be retained and reused across **every Hessian column**.

For example, precompute once:

\[
\begin{aligned}
Z_0&=S_0^{-1}\\
B_0&=Z_0H_0\\
P_0&=K_0S_0\\
X_0&=B_0K_0
\end{aligned}
\]

where \(H_0\) here denotes the central SCC Hamiltonian.

For each displacement direction, the update becomes:

\[
\delta Z=-Z_0\delta S Z_0
\]

\[
\delta B=\delta Z H_0+Z_0\delta H
\]

\[
\delta P=\delta K S_0+K_0\delta S
\]

\[
\delta X=B_0\delta K+\delta B K_0
\]

\[
\delta Y=P_0\delta X+\delta P X_0
\]

\[
\delta G=\delta X+\delta X^T-2\operatorname{sym}(\delta Y).
\]

Then apply the appropriate linearized update.

This is a much more complete response than the existing `linear_response()` implementation, which uses the central inverse overlap and a single response step.

<ref_snippet file="/home/prokophapala/git/dftbplus/rust_dftb/src/methods/sparse/sparse_system.rs" lines="4311-4322" />

The earlier failed `linear1` experiment therefore **does not refute this approach**.

It omitted the metric response, did not solve the full tangent problem, and did not iterate the electronic response to convergence.

### Important caveat

If implemented naively, differentiating each product creates two products instead of one, potentially eliminating much of the speed advantage.

The benefit comes from combining differentiation with:

- Low-rank perturbations.
- Spatial localization.
- Reuse of central matrix products.
- Avoiding full-density restoration.
- Computing one response rather than two displaced SCC solutions.

That brings us to the next idea.

# 5. Idea B — Exploit the exact low rank of a single displaced atom

This is probably the strongest immediate improvement over Gemini's local-δZ proposal.

Suppose we move atom \(a\), with \(m\) orbitals.

For the sp basis:

- Hydrogen: \(m=1\).
- Carbon, nitrogen, oxygen, silicon: \(m=4\).

The change in the overlap matrix has the structure

\[
\delta S=EU^T+UE^T,
\]

where \(E\) selects the orbitals of atom \(a\), and \(U\) contains the changed interactions with its neighbors.

Both matrices are only \(N_{\mathrm{orb}}\times m\).

Therefore:

\[
\operatorname{rank}(\delta S)\le2m.
\]

For silicon, rank at most 8.

For hydrogen, rank at most 2.

The same applies to the bare SK Hamiltonian perturbation \(\delta H_{\mathrm{SK}}\).

It does **not** apply automatically to the full SCC Hamiltonian perturbation, because the electrostatic potential changes at other atoms too. That distinction is important.

## 5.1 Never explicitly construct δZ

Gemini proposes calculating

\[
\delta Z=-Z_0\delta S Z_0.
\]

But substitute the low-rank representation:

\[
\delta Z=
-(Z_0E)(Z_0U)^T
-(Z_0U)(Z_0E)^T.
\]

Define

\[
A=Z_0E,\qquad B=Z_0U.
\]

Then:

\[
\boxed{\delta Z=-AB^T-BA^T}
\]

`A` is essentially a gather of the central inverse-overlap columns.

`B` is a sparse matrix multiplied by only one to four right-hand sides.

**There is no reason to materialize the entire δZ matrix.**

Whenever we need \(\delta Z C\), evaluate:

\[
\delta Z C=-A(B^TC)-B(A^TC).
\]

This replaces a large sparse matrix-matrix product by skinny matrix products.

For example:

```text
Current:
    ZS        full SpGEMM
    ZSZ       full SpGEMM
    ZH        full SpGEMM

Proposed:
    Gather Z[:, atom]
    Multiply Z by m sparse vectors
    Apply rank-2m correction where needed
```

This should be especially attractive for vibrations of hydrogen-passivated nanocrystals.

On the R10 system, 134 out of 330 atoms are hydrogen. Their displacement-induced overlap corrections have rank at most two.

## 5.2 Even better: eliminate δZ from the stationary response equations

Let

\[
B=S^{-1}H.
\]

Then

\[
\begin{aligned}
\delta B
&=\delta Z H+Z\delta H\\
&=-Z\delta S ZH+Z\delta H\\
&=\boxed{Z(\delta H-\delta S B)}.
\end{aligned}
\]

This is exactly the combination that matters for the generalized eigenproblem.

We should not independently calculate the complete changes in \(Z\) and \(H\) only to multiply them together afterwards.

Compute the effective perturbation

\[
\boxed{V_{\mathrm{eff}}=\delta H-\delta S B_0}
\]

and apply the cached central inverse overlap to it.

This is a much cleaner starting point for a response solver.

There is a numerical qualification: with a truncated approximate \(Z_0\), the identity describes the intended inverse response, not necessarily the exact derivative of the existing masked Newton iteration. Those should be compared explicitly.

# 6. Idea C — Solve a linear response equation instead of doing nonlinear DMM

This is what I would ultimately aim for.

We already know the central electronic state.

At zero temperature, in a nonorthogonal basis, its density kernel satisfies:

### Idempotency

\[
KSK=K.
\]

### Electron count

\[
\operatorname{Tr}(KS)=N_{\mathrm{occ}}.
\]

### Stationarity

\[
HKS=SKH.
\]

These three equations are the actual physical conditions we want to differentiate.

Their first-order derivatives are:

\[
\boxed{
\delta KSK+K\delta SK+KS\delta K=\delta K
}
\]

\[
\boxed{
\operatorname{Tr}(\delta KS+K\delta S)=0
}
\]

and

\[
\boxed{
\begin{aligned}
&H\delta KS-S\delta KH\\
&=SK\delta H-\delta HKS\\
&\quad+\delta SKH-HK\delta S.
\end{aligned}
}
\]

This is a **linear problem in \(\delta K\)** for fixed \(\delta H\).

The central H, S and K are identical for every displacement.

That means:

> We have one large electronic response operator with approximately 3N different right-hand sides.

That is fundamentally different from having 6N independent nonlinear electronic structure calculations.

## 6.1 Separate the known metric contribution

The differentiated idempotency equation gives us additional structure.

Introduce the mixed projector

\[
P=KS,\qquad Q=I-P.
\]

Then a valid first-order density response can be parameterized as

\[
\boxed{
\delta K=-K\delta SK+QXP^T+PX^TQ^T
}
\]

for a suitable response variable \(X\).

The first term handles the occupied-space metric correction.

The remaining terms rotate between occupied and virtual spaces.

This is the key conceptual improvement:

**Do not ask purification to restore the constraint after every update. Build the constraint into the response variable itself.**

For an exact central projector, this representation satisfies the linearized idempotency and electron-count conditions automatically.

For sparse truncated matrices, the residuals still need to be measured and controlled.

Notice that the previously failed metric transport

\[
K\leftarrow2K-KS_{\mathrm{new}}K
\]

is precisely the first contribution considered alone.

It failed because it supplied the metric correction but not the occupied–virtual rotation.

That does not mean the metric correction is wrong. It means it is incomplete.

## 6.2 Use CG or Chebyshev on this linear operator

Now Gemini's Chebyshev idea becomes much more natural.

Rather than accelerating a nonlinear DMM iteration on approximately idempotent matrices, apply a Krylov or polynomial solver to the linearized response operator.

In the ideal orthogonal occupied–virtual basis, the operator is

\[
\mathcal L(X)=H_{vv}X-XH_{oo}.
\]

Its eigenvalues are exactly the occupied–virtual excitation energies.

This is the operator whose conditioning Gemini analyzed.

Methods worth investigating:

| Method | Advantage | Disadvantage |
|---|---|---|
| Fixed-step Richardson | Simplest reference | Slow convergence |
| Chebyshev semi-iteration | No per-step reductions | Requires spectral bounds |
| Preconditioned CG | Adaptive convergence | Requires self-adjoint positive-definite representation |
| Block CG | Reuses data across several directions | Additional small dense algebra |
| MINRES/GMRES | Handles more general operators | Higher memory and reduction costs |

For GPU execution, I particularly like fixed-degree Chebyshev first, with an independently measured spectral interval.

For a quantitative solver, I would investigate a metric-aware preconditioned CG formulation, but only after verifying that the implemented masked operator retains the necessary symmetry.

# 7. Idea D — Reuse the SCC response itself

This is another important opportunity that Gemini touches only indirectly.

A density response solver for fixed charges is only part of the calculation.

In SCC-DFTB, the charge-induced potential is

\[
V=\gamma\Delta q.
\]

Therefore,

\[
\delta V=
\delta\gamma\,\Delta q_0+
\gamma\,\delta q.
\]

The second term is the electronic screening response.

If we define the independent-particle charge susceptibility

\[
\chi=\frac{\partial q}{\partial V},
\]

then the self-consistent charge derivative can be expressed as

\[
\delta q
=
b_\alpha+\chi\gamma\delta q,
\]

where \(b_\alpha\) contains the response to the nuclear displacement, including the explicit geometry dependence of the overlap and electrostatic potential.

Hence

\[
\boxed{
(I-\chi\gamma)\delta q=b_\alpha.
}
\]

The matrix

\[
J=I-\chi\gamma
\]

is the same for all nuclear displacement directions at the central geometry.

**We can potentially construct or approximate it once, then reuse it for the entire Hessian.**

This is particularly attractive because the charge space is only \(N_{\mathrm{atom}}\), rather than \(N_{\mathrm{orb}}^2\).

For the 1,648-atom system:

| Matrix | Approximate f32 memory |
|---|---:|
| Dense charge-response matrix, 1648² | 10.9 MB |
| 3N × N displacement-charge response | 32.6 MB |
| Full 3N × 3N Hessian | 97.8 MB |

These are small by the standards of the existing GPU workspace.

The expensive part is constructing a sufficiently accurate susceptibility, not storing it.

Possible approaches:

1. Exact independent-particle response on small reference systems.
2. Sparse/local approximation of χ in gapped nanocrystals.
3. Matrix-free application of χ inside a Krylov solve.
4. Approximate charge Jacobian learned from the central SCC history as a preconditioner, not as a replacement for physical response.

This is also connected to work already present in the latest dense shadow-potential experiments.

The repository already contains a benchmark explicitly measuring the cost of shadow calculations when the charge Jacobian is known:

<ref_snippet file="/home/prokophapala/git/dftbplus/rust_dftb/tests/gpu_scc_bench.rs" lines="1258-1337" />

I would investigate whether parts of that approach can be shared.

---

# 8. Idea E — Separate short-range electronic response from long-range electrostatics

I would not simply assume that all Hessian blocks beyond the H/S cutoff vanish.

That may work for mechanical preview spectra, but it is not generally physically justified for polar nanocrystals.

A better decomposition is:

\[
\boxed{
\Phi=
\Phi_{\mathrm{explicit}}
+
\Phi_{\mathrm{orbital}}
+
\Phi_{\mathrm{screening}}.
}
\]

Where:

| Contribution | Expected structure |
|---|---|
| SK/repulsive explicit derivatives | Short-range sparse |
| Density and orbital response in a gapped material | Approximately localized |
| SCC electrostatic coupling | Long-range, structured |

The expensive local electronic response could be calculated on patches.

The long-range electrostatics should remain present, evaluated through an independent representation rather than being discarded by `VIB_HSONLY`.

Gemini's incremental γ formula is useful for the frozen-charge component, but incomplete:

For \(i\ne a\),

\[
\delta V_i=
\delta\gamma_{ia}\Delta q_a.
\]

For the displaced atom:

\[
\delta V_a=
\sum_{j\ne a}\delta\gamma_{aj}\Delta q_j.
\]

And once the charges respond, we must additionally include

\[
\gamma\delta q.
\]

The explicit geometry contribution costs only O(N) for one displaced atom. The induced charge component is a separate operation.

This decomposition would let us exploit electronic nearsightedness without accidentally deleting physical long-range coupling.

# 9. Idea F — Graph coloring of localized Hessian perturbations

This is another substantially different optimization that I do not see developed in Gemini's proposal.

Suppose we establish experimentally that the short-range part of the Hessian is effectively localized within a response radius \(r_{\mathrm{resp}}\).

Then two sufficiently separated atoms can be displaced **simultaneously**.

For example:

```text
Current:

    Displace atom 1   → response around atom 1
    Displace atom 2   → response around atom 2
    Displace atom 3   → response around atom 3
    ...
    Displace atom N

Colored:

    Displace atoms 1, 47, 93, 157, ... simultaneously
        → extract their disjoint response regions

    Displace atoms 2, 48, 94, 158, ... simultaneously
        → extract their disjoint response regions
```

Construct a graph where two atoms conflict if their retained response regions overlap.

Color that graph.

If the graph has \(C\) colors, the displacement calculation becomes approximately

\[
6C
\]

force evaluations instead of

\[
6N.
\]

For a sufficiently large, homogeneous, short-range system, \(C\) depends primarily on the neighborhood size rather than total atom count.

This is the standard sparse-Jacobian compression idea applied to vibrational force constants.

### Why this could be very valuable for our implementation

It can reuse the existing whole-crystal GPU kernels.

We would not initially need:

- A new localized SpGEMM plan.
- Separate workspaces for each displaced atom.
- A new sparse linear-response solver.
- A different matrix format.

The downside is that the response radius may be large compared to the nanocrystal. At R10, coloring might provide almost no compression. At larger system sizes it becomes increasingly attractive.

The long-range electrostatic component must be handled separately, and the neglected electronic-response tails must be measured.

**I would measure the response locality first, then calculate the attainable coloring factor before implementing any colored solver.**

# 10. GPU architecture: what I would actually optimize

## 10.1 Spatially blocked SpGEMM

This is the best low-level suggestion in Gemini's document.

But I would avoid immediately converting everything to BSR16.

We have many hydrogen atoms, which already suffer from padding in BSR4.

For R10:

\[
N_{\mathrm{orb}}=196\cdot4+134=918,
\]

while the padded BSR4 representation corresponds to

\[
330\cdot4=1320
\]

orbital lanes.

The total orbital capacity is therefore approximately 44% larger than the true basis size.

For different pair types:

| Pair type | Useful elements in a 4×4 block |
|---|---:|
| Si–Si | 16/16 |
| Si–H | 4/16 |
| H–Si | 4/16 |
| H–H | 1/16 |

Larger indiscriminately padded blocks risk increasing waste further.

Instead, I would try:

1. Morton ordering of atoms, preserving a physical-to-storage index map.
2. Grouping spatially neighboring output rows into panels of 2 or 4.
3. Constructing shared lists of `(k,j)` terms.
4. Loading B once.
5. Feeding multiple independent accumulators for A rows.
6. Retaining output ownership to avoid atomics.

Before building the kernel, we can answer most of the feasibility questions using only the existing symbolic plans:

- What fraction of B blocks are common to two neighboring output rows?
- What fraction is common to four?
- How much additional empty work does the union of the plans introduce?
- How much metadata can be eliminated?
- Are the benefits different for `KS`, `ZH`, `BK`, and `TX`?

The 85–95% reuse claim in Gemini's proposal is a hypothesis, not a measured property of our masks.

## 10.2 Fuse the existing force and update tails

This is sensible engineering.

I verified that the current working tree already contains the fused kernels:

<ref_snippet file="/home/prokophapala/git/dftbplus/rust_dftb/src/methods/sparse/sparse_bsr4_purification.cl" lines="1546-1628" />

And the batched Newton–Schulz driver is already using the new update:

<ref_snippet file="/home/prokophapala/git/dftbplus/rust_dftb/src/methods/sparse/sparse_system.rs" lines="1568-1606" />

The next question is whether the fused kernel actually improves the complete electronic update, not simply whether it reduces launch count.

The current formulation uses one work item per 4×4 block pair. That is clean ownership, but it may create register pressure and less favorable memory access than a cooperative block update. It deserves a direct measurement.

## 10.3 Fix the actual sparse γ numerical problem

I agree with Gemini here.

The sparse analytic γ implementation still contains expressions with denominators proportional to

\[
(\tau_1^2-\tau_2^2)^3.
\]

<ref_snippet file="/home/prokophapala/git/dftbplus/rust_dftb/src/methods/sparse/sparse_gamma.cl" lines="30-74" />

That is a real cancellation risk for similar Hubbard parameters. Whether it currently dominates the silicon vibration error is not established.

I would use the same stable representation for both dense and sparse calculations, preferably a shared species-pair spline or a numerically stable near-equal-parameter expansion.

For Hessians, it is particularly important that the representation provides mutually consistent:

\[
\gamma(r),\qquad \gamma'(r),\qquad \gamma''(r).
\]

Not three unrelated approximations.

# 11. Dense solver — I would change the priority here too

The latest two commits are significant:

- `cbfe6aba` — shadow-potential experiments.
- `31446fbd` — reduced-sweep Jacobi relaxation experiments.

These were missed in my initial overview.

On the dense side, I would prioritize comparison against the existing **warm orbital basis + few Jacobi sweeps + charge-response correction** before investing heavily in a new finite-temperature purifier.

The reason is that the previous eigenvectors contain much more information than the density matrix alone.

With an old orbital basis \(C_0\), the new Hamiltonian is

\[
\widetilde H=C_0^TH_{\mathrm{new}}C_0.
\]

At a nearby geometry, it is nearly diagonal.

Instead of re-diagonalizing the entire matrix to high accuracy, the first-order occupied–virtual rotation can be approximated by

\[
\theta_{ai}
\simeq
-\frac{\widetilde H_{ai}}
{\varepsilon_a-\varepsilon_i},
\]

after accounting for the changed overlap metric.

This is effectively a **spectrally preconditioned DMM step**.

Unlike the sparse case, the dense solver already has the eigenvalues and eigenvectors needed to do this.

At zero temperature, rotations entirely inside the occupied and virtual subspaces do not affect the density. We could avoid spending equal effort diagonalizing those blocks when only energy and forces are requested.

At finite temperature, the corresponding density response is given by the divided difference of the Fermi function:

\[
\delta D_{ij}
=
\frac{f_i-f_j}{\varepsilon_i-\varepsilon_j}
\delta H'_{ij},
\]

with the appropriate diagonal limit, chemical-potential response, and spin convention.

This also handles near-degeneracies more naturally than a naive occupied–virtual denominator.

That is the dense equivalent of the sparse response formulation, except that on dense systems we have much easier access to an effective preconditioner.

# 12. What I would implement, in order

I would organize the next work around six experiments.

| Priority | Experiment | Effort | What it decides |
|---|---|---|---|
| **P0** | Hessian history independence | Small | Whether existing bold spectra are trustworthy |
| **P1** | Establish reliable frequency and column baselines | Small | What accuracy has actually been achieved |
| **P2** | Measure response locality and low-rank structure | Small–medium | Whether patches and coloring are worthwhile |
| **P3** | Low-rank δS/δH response with cached Z, B, P, X | Medium | How much full-crystal electronic work can be removed |
| **P4** | Linearized metric-aware δK solver | Medium–large | Whether we can replace nonlinear displaced solves |
| **P5** | Reusable SCC susceptibility and screening | Large | Whether the method remains quantitative on polar systems |

In parallel with these conceptual experiments, the existing fused-update and SpGEMM panel work makes sense as a general-purpose improvement.

## P0 — The immediate correctness test

On SiH₄ and Si₁₀H₁₆, compare:

- `BoldXtrDmm` with existing history.
- `BoldDmm` from the central state.
- Cold fixed-charge reference.
- Full converged SCC reference.

For each method measure:

- Ascending versus descending column order.
- +h first versus −h first.
- Repetition of an identical column.
- Raw Hessian asymmetry before symmetrization.
- Translational and rotational residuals.
- Frequency errors against DFTB+.

A deterministic independent-column method should not care which displacement was evaluated previously.

## P2 — The most useful diagnostic for deciding architecture

For one interior silicon atom, one surface silicon atom and one hydrogen atom, measure the spatial distribution of:

\[
\delta H,\quad
\delta S,\quad
\delta K,\quad
\delta W,\quad
\delta q,\quad
\delta F.
\]

For example, plot the fraction of squared response outside radius \(r\):

\[
E_{\mathrm{tail}}(r)=
\sqrt{
\frac{\sum_{\mathrm{outside}(r)}|\delta K_{ij}|^2}
{\sum_{ij}|\delta K_{ij}|^2}
}.
\]

Do this separately for fixed-q and full SCC.

This one experiment will tell us whether:

- A 5 Å response patch is enough.
- We need 10–15 Å.
- The response remains essentially global.
- Long-range errors are primarily electronic or electrostatic.
- Sparse Hessian coloring is useful.

Without those measurements, choosing patch radii and promising 10–30× acceleration would be guessing.

# 13. Expected potential

I would distinguish between relatively safe engineering opportunities and speculative algorithmic opportunities.

| Optimization | Plausible benefit | Confidence |
|---|---|---|
| Fused sparse update tails | Modest end-to-end improvement | High |
| Packed plan indices | Lower memory footprint, modest speedup | High |
| Multi-row B reuse | Potentially substantial SpGEMM improvement | Medium |
| Chebyshev response | Fewer iterations | Medium |
| Low-rank overlap response | Large reduction in metric-update work | High mathematically |
| Direct differentiated response | Avoids two nonlinear displacement solutions | High mathematically, implementation untested |
| Localized response patches | Potential order-of-magnitude improvement at large N | Depends on measured locality |
| SCC response reuse | Potentially eliminates repeated charge iterations | Medium |
| Graph-colored Hessian | Potentially changes asymptotic scaling | Depends strongly on response locality |

These benefits are not independent and should not be multiplied together as if they were guaranteed.

---

# My overall recommendation

**Gemini's proposal is a good GPU engineering plan, but I would substantially revise its numerical physics plan.**

The key shift I would make is:

| Current approach | Proposed approach |
|---|---|
| Repeated nonlinear electronic solves | One central solution and many linear responses |
| Recalculate inverse overlap | Apply low-rank metric corrections |
| Evolve the full density matrix | Evolve the density derivative |
| Recover idempotency by purification | Enforce linearized idempotency by construction |
| Repeat SCC charge convergence | Reuse the central screening operator |
| Independent ±h calculations | Shared odd electronic response |
| Full crystal for every displacement | Local electronic response plus separate electrostatics |
| Optimize cost of SpGEMM | First minimize the number and spatial extent of SpGEMMs |

For MD and FIRE, I would retain and improve the warm nonlinear solver, because they really do require a sequence of new electronic states.

**For vibrations, I would build a dedicated response solver.** The Hessian problem has much more exploitable mathematical structure than the general geometry optimization problem. We should not constrain ourselves to solving it with exactly the same electronic update algorithm.

The most interesting research direction, in my opinion, is a **sparse, nonorthogonal, density-matrix perturbation solver with low-rank nuclear perturbations, a reusable electronic response operator, and explicitly separated SCC screening**.

That is where I think we have a realistic chance of obtaining another order of magnitude of acceleration without sacrificing the physics.