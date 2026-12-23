# Shadow MD with carried orbitals: a GPU step without eigensolver and without SCC

2026-12-23. Status: implemented and tested as listed, **awaiting user confirmation**.
Details and tables of rejected variants: [`Bold_Step_Accuracy.md`](../tasts/HBond_Relaxed_Scan_GPU/Bold_Step_Accuracy.md), sections dated 2026-12-23.

## 1. The point

A GPU wins only if the algorithm is a fixed sequence of matrix products: no barrier-separated rotation rounds (Jacobi, ~5 % of
an RTX 3090's peak), no convergence test, no host decision inside the step. Two loops stood in the way, and both are gone:

| loop | replaced by |
|---|---|
| SCC iterations (10-35 per step) | charges `n` propagated in time (XL-BOMD); energy and forces from the shadow functional, exact derivative at `n` |
| eigensolver iterations | orbitals `G` propagated by the same equation; ONE Newton pass turns the guess into orbitals of the new H, S |

The key lesson: **a variable that is carried in time by a time-reversible, weakly damped equation needs one correction per
step, not a converged solve.** Errors stay bounded because the correction is always applied to a guess that never depends
on how well the previous solve converged.

## 2. One step

1. Host: velocity Verlet, propagate `n` (`qmqm/xl_charges.rs`), upload positions and `n`.
2. `assemble` (H0, S, gamma), then `H = H0 + S(V_i+V_j)/2` at `n`.
3. `shadow_orbital_step` (`qmqm/gpu_shadow.cl`), one launch, one work-group per molecule:
   - `G = 2h0 - h1 + 1.82 (U - h0) + 0.018 (-6h0 + 14h1 - 8h2 - 3h3 + 4h4 - h5)`
   - `A = Gt H G`, `R = 1 - Gt S G`; occupied-virtual rotation `X` with 2 inner corrections
   - `U = G (1 + R/2 + K + second order)`; then D, W, charges, `2 Tr(Ct H C)`
4. Forces; every kernel is queued before the first read.

Rules found by trial:
- **No rotation inside the occupied or the virtual block.** It has no physical effect but couples to the carried dynamics and diverges in 5-50 steps.
- The frame then ages (A is no longer nearly diagonal inside the blocks). Every 20 steps rotate the WHOLE history by one block-diagonal matrix that reduces the off-diagonal elements of A (§6).
- Bold (two commutator steps) is not usable for MD: +24 to +54 meV/atom/ps.

## 3. Results (GTX 1650, f32, whole step with forces and host transfer; 300 K, 0.5 fs)

| time per molecule | GC (86 orbitals), batch 128 | formic dimer (28), batch 512 |
|---|---:|---:|
| **carried orbitals** | **43 us** | **4.6 us** |
| same step with Jacobi | 297 us | 20.6 us |
| warm SCC (GC stopped at its 40-iteration limit) | 731 us | 128 us |
| one core of i5-12500H, same shadow method, f64 | ~1500 us | ~170 us |

- D, W, charges, band energy of the kernel vs f64: 1e-6. Forces vs converged f64 SCC: 0.2-0.25 %.
- Worst-replica drift, carried / Jacobi: GC 1.5 / 1.4 (30 fs), formic 2.0 / 1.1 meV/atom/ps (100 fs). Short windows.
- RTX 3090: **not measured**. 12x the peak and ~7x the bandwidth of the GTX 1650.
- The CPU reference is not tuned; a careful CPU code may be 2-3x faster.

Reproduce: `cargo test --release --test md_shadow gpu_md_gc_products -- --ignored --nocapture`.

## 4. Ideas for further improvement

| # | idea | expected | state |
|---|---|---|---|
| 1 | Frame refresh on the GPU | needed for long runs | **done**, §6 |
| 2 | Heavier hydrogens and a 1 fs step | 2x simulated time | CPU test: good for Si, not yet for formic, §6 |
| 3 | Kernel at ~10 % of peak: fewer global fetches, more work-groups per compute unit | ~2x on 57 % of the step | open |
| 4 | Assembly + H (26 %) and forces (16 %): coordinates and charges propagated on the device, no uploads or reads per step | up to 1.5x, more on fast GPUs where transfers dominate | open |
| 5 | Coupled molecules: potential of the carried charges of the others; one extra all-pairs kernel, no loop | new capability | CPU prototype for two waters (`coupled_waters_shadow_md`) |
| 6 | History of orbitals as f16 differences | less traffic (4 of ~40 matrix transfers) | open, small |
| 7 | Small gaps: fractional occupations in the same frame, or a flagged eigensolver step | robustness | open |
| 8 | Large systems, §5 | largest potential | **done**: full MD step, §7 |

## 5. Large nanocrystals (Si, diamond, ~1000 atoms)

What carries over from the small-molecule result:

1. **Carried charges.** The sparse OMM spends its time in an SCC loop with an orbital CG inside. Both loops can go.
2. **Carried orbitals, one pass.** H-terminated Si and diamond have a clean gap, the case the method needs.
3. **No rotation inside the occupied block** means that orbitals that start localized stay localized: the gauge a sparse
   method needs is exactly the one the dynamics demands.
4. H and S are sparse (5-10 % for Si, more for small diamond), so `HG` and `SG`, two of the five products, become almost free.

Two routes:
- **A. Dense orbitals, sparse H and S.** Same algorithm as above on one large matrix, cubic but at 40 % or more of peak.
  ~3000 orbitals: about 4.5 products of 2n^3 = 2.4e11 flop. Memory ~0.5 GB.
- **B. Localized occupied orbitals, no virtual ones** (existing `methods/sparse/omm.rs` data structures): linear scaling, but it needs a
  preconditioner instead of orbital energies, and truncation adds an error. Pays off only beyond the size where A stops fitting.

## 6. Improvements tried after the first commit

**Frame refresh without eigensolver** (`shadow_refresh`). Q = 1 + K + K K/2 with K = m de/(de^2 + eta^2), eta = 0.1 Ha, inside the two blocks,
then two Newton-Schulz passes; ~12 products every 20 steps.
- Without refresh: formic 512 x 100 fs drifts 12.5 meV/atom/ps, single trajectories fail after ~220 fs.
- Without the Newton-Schulz passes one of 64 trajectories failed after ~630 fs. Smaller eta (50 mHa and below) fails.
- History of 6 matrices instead of 4: worst drift of 512 molecules 1.5 instead of 2-3 (Jacobi: 1.1). No measurable extra time.
- **64 formic dimers x 750 fs on the GPU: all stable, worst drift 1.0 meV/atom/ps, force error 0.29 %.**

**Time step 1 fs, hydrogen mass 4** (CPU). Si71: drift 0.06 meV/atom/ps, as good as 0.5 fs. Formic: force error 1.6 % and drift
-0.5 to -2 with carried orbitals (0.0 with the eigensolver): not good enough yet.

**Nanocrystals, CPU f32, 30 fs, 0.5 fs step** (drift meV/atom/ps, force error):

| | eigensolver | carried orbitals |
|---|---|---|
| Si71 (gap 4.4 eV) | +0.28, 0.70 % | +0.23, 0.69 % |
| C71 (gap 11 eV) | +0.30, 0.84 % | +0.10, 0.87 % |

**One large matrix on the GPU** (`gpu_shadow_large.cl`, `ShadowOrbitalsLarge`): one work-group per 88x88 tile, dense H and S, GTX 1650, f32.
Orbital step only (D, W, populations, band energy); one step checked against f64:

| | orbitals | GPU | one core, f64 dsyevd | error of D |
|---|---:|---:|---:|---:|
| Si279 | 768 | 10-16 ms | 200-240 ms | 1.5e-6 |
| Si849 | 2568 | 300 ms | 12-13 s | 4e-6 |

For comparison, the sparse OMM needed 130-190 ms for a whole Si279 step (SCC, orbitals, forces).
Superseded for solids by §7, which needs no virtual orbitals and no refresh.
Reproduce: `cargo test --release --test md_shadow gpu_large -- --ignored --nocapture --test-threads 1`.

## 7. Nanocrystals: full MD step with occupied orbitals only (`methods/sparse/shadow_solid.{rs,cl}`)

*First version; timings, weights and the "Next" list are superseded by §8. The method and the sparsity table still hold.*

**Method.** Neither route of §5 as written, but a mix: dense occupied orbitals, everything else sparse. The virtual space enters only through

    P = sum_v u_v u_v^T / (e_v - e_mid),   e_mid = middle of the occupied band,

made ONCE from the start geometry and cut to near atom pairs. One MD step: guess G from the history; `C -= w_k P (H C - S C L)` with
fixed Chebyshev weights w_k and multipliers L fixed for the step; Loewdin orthonormalization; K and W on the pair pattern; forces.
No virtual orbitals, no orbital energies, no frame, hence no refresh. Dense work ~4.5 N^3 multiply-add pairs instead of ~14 N^3.
Assembly, gamma, repulsion and force contraction are the existing kernels of `sparse_hs.cl` / `sparse_gamma.cl`.

**How sparsity is best used** (CPU trials `md_occupied_only*`, decay `bond_orbital_decay`):

| object | sparse? | evidence |
|---|---|---|
| H, S | yes: 12 % of blocks at 279 Si atoms, 5 % at 849 | exact |
| K, W | yes, on the pattern of H | exact: forces and charges need nothing else |
| P | yes: 4 A for Si, 2.6 A for diamond | same drift and forces as the full P. It only steers convergence, so cutting it costs no accuracy |
| orbitals C, bond-localized | **no** | cut-offs of 5-8 A (Si71) and 3-6 A (C71) all fail within 100 fs |

- The orbitals do decay (worst orbital, weight outside 8 A: 5e-4 in Si279, 4e-6 in C247), but C71 cut at 6 A failed as well, although little
  weight is lost there. So tail size alone does not explain the failure; the cause was not investigated.
- Inner steps: Si needs 4 (3 fails after ~200 fs), diamond 3 (2 held for 400 fs).

**Charges need a real kernel in large crystals.** With the scalar kernel 0.3 the 849-atom run failed (rms(q-n) > 0.1 e). The largest eigenvalue
lambda of the charge response grows with size: 3.3 / 5.1 / 6.3 for 71 / 279 / 849 Si atoms (model values); a scalar c is unstable near 1.82 c lambda = 4,
i.e. lambda ~ 7. `charge_kernel` uses a bond-flow model, K = (1 + b L gamma)^-1, L = Laplacian of the bond graph, one constant b per bond type,
fitted to two probe calculations. The model reproduces the probes only to 6-23 %, which is enough; the 849-atom run is then stable.

**Results** (GTX 1650, f32, 300 K, 0.5 fs; whole MD step with forces and transfer):

| | orbitals | GPU per MD step | one diagonalization, one core f64 | run | drift, meV/atom/ps | force error at the end |
|---|---:|---:|---:|---|---:|---:|
| Si71 | 176 | 1.5-4 ms | 5 ms | 100 fs | -0.08 | 0.04 % |
| C71 | 176 | 1.2 ms | 4 ms | 100 fs | +0.04 | 0.10 % |
| Si279 | 768 | 7.5 ms (*) | 210-270 ms | 1 ps | +0.01 | 0.04 % |
| C247 | 688 | 10 ms | 150 ms | 1 ps | +0.02 | 0.06 % |
| Si279, 1 fs step, H mass 4 | 768 | (*) | | 1 ps | -0.00 | 0.04 % |
| C247, 1 fs step, H mass 4 | 688 | 11 ms | | 1 ps | -0.01 | 0.08 % |
| Si849 | 2568 | 138 ms | 11-13 s | 30 fs | +0.18 (short window) | not measured |

(*) 7.3-7.6 ms in four 100 fs runs; the 1 ps runs averaged 9.3 and 14.7 ms. The GPU also drives the desktop; the cause was not isolated.

- One step against f64 at the same positions and charges: energy 7e-4 meV/atom, forces 4e-6 Ha/A, charges 3e-6 e or better, up to 849 atoms.
- The sparse OMM needed 130-190 ms per Si279 step. A CPU step needs at least one diagonalization, so the ratio to one core is at least
  ~28x at 279 and ~80x at 849 atoms on this small GPU. The CPU could use the new algorithm as well; that was not timed.
- Start: one CPU diagonalization, then self-consistency on the GPU in 12-13 orbital steps (1.9 s for Si849) and the charge kernel (2.4 s).
- RTX 3090: not measured.

**Where the time goes at 849 atoms:** dense products 75 % (`HC - SC L` 32, projections 17, `C M, C L` 15, corrections 12), sparse H, S, P products
17 %, K and W 4 %, assembly and forces 3 %. The sparse parts are no longer the bottleneck.

**Limits.** P is tied to the start geometry: vibrations are fine (1 ps tested), melting or bond breaking is not. A gap is required.
The step stops with an error when the orbital residual exceeds 0.1. Cost is still cubic (N n_occ^2).

**Next.** (1) L of bond-localized orbitals
is short-ranged; using a cut L only in inner steps 2-4 affects convergence, not the result, and could remove part of the largest item. (2) Why cutting C fails;
solving that is the way to linear scaling. (3) P without the CPU diagonalization, which dominates the start above ~1000 atoms.

Reproduce: `cargo test --release --test md_shadow gpu_solid -- --ignored --nocapture --test-threads 1`.

## 8. Nanocrystals, second round: fewer dense products

GTX 1650, f32, whole MD step with forces, 300 K. Inner steps / full residuals: Si 3 / 2, diamond 2 / 2.

| | §7 | now | run | drift, meV/atom/ps | force error at the end |
|---|---:|---:|---|---:|---:|
| Si279 | 7.5 ms | **5.7 ms** | 1 ps | +0.01 | 0.04 % |
| C247 | 10 ms | **7.4 ms** | 1 ps | +0.00 | 0.06 % |
| Si849 | 138 ms | **78 ms** (76-80) | 225 fs | -0.02 | not measured |
| Si279, 1 fs step, H mass 4 | | 5.7 ms | 1 ps | -0.01 | 0.05 % |
| C247, 1 fs step, H mass 4 | | 7.4 ms | 1 ps | -0.03 | 0.09 % |

One step against f64, up to 849 atoms: energy 1.5e-3 meV/atom, forces 4e-6 Ha/A, charges 3e-6 e. One diagonalization of Si849 on one CPU core
takes 11-14 s, i.e. at least 140 of these steps. Short runs (15-100 fs) show drifts up to 0.6 meV/atom/ps from the start transient; longer runs of
the same systems do not.

**What changed**
1. *Residual updated instead of recomputed.* After C -= X: T -= H X - S X L. X is a small correction, so late steps may use diag(L), a column scaling.
   The full L is needed in the first TWO residuals. Dense products with L: 4 -> 2.
2. *Chebyshev weights per orbital*, from the spectrum of P(H - e_i S), instead of one interval for the whole band. The cut of P lowers the lower end
   of the spectrum (Si279: 0.39 -> 0.28, test `precond_spectrum`); the weights include this (`LOWER`).
3. *Products with R (small) use diag(A)*: two more dense kernels become elementwise.
4. *Orbital frame tied to the start orbitals* every 100 steps. Rotations inside the occupied block cost no energy, so nothing damps them; they
   accumulate and L stops being nearly diagonal.
5. *12 x 12 register blocks, one product per launch*: one dense product at 849 atoms 10.8 -> 7.1 ms, ~1.2 TFLOP/s, ~40 % of peak (before ~26 %).
   Two products per launch need more than 255 registers per thread and are 3x slower.

**What failed, and what it teaches**

| variant | result |
|---|---|
| one full residual | Si71 and C247 run; **Si279 fails after ~200 fs** (4 inner steps: later). Not cured by better weights, cured by the second full residual |
| L carried in time instead of computed | Si71 fails after ~60 fs |
| no frame, one full residual | fails after 0.4-1.2 ps (Si71, C71) |
| newest orbitals turned to the frame every 4-25 steps | acts as a kick, fails within 50 steps; the whole history must be turned together |

- **Stability depends on size and gap and shows up late.** A setting tested on 71 atoms for 400 fs says little about 279 atoms. The residual is the early
  warning: flat near 1e-4 in good runs, growing e-fold in ~40 steps in bad ones, long before energy or forces look wrong.
- **Rigid rotation of the crystal must be removed** from the start velocities: P and the frame belong to the start orientation. In C71 off-diagonal L
  grew linearly to 0.025 Ha in 1.4 ps with rotation and stayed at 0.005 Ha without.

**Where the time goes now** (849 atoms): dense products 59 %, sparse products 25 %, K and W 8 %, assembly, forces and the rest 8 %.

**Next**
1. RTX 3090 measurement. Small crystals will not fill it: the projection of Si279 has only 10 active tiles and is ~3x less efficient than the other
   products already on 14 compute units. Splitting the sum over k into separate work-groups would fix that.
2. Several crystals or replicas in one launch, for the same reason.
3. Start without the CPU diagonalization, which dominates short runs above ~1000 atoms.
4. Why cutting the localized orbitals fails. The free rotation found here is a candidate (localized orbitals were cut without any frame); not tested.

## 9. Coupled molecules, start without diagonalization, localized orbitals

### 9.1 Coupled molecules on the GPU

Replicas of a batch become molecules of one cluster (`GpuDftb::couple_replicas`). Each stays its own small quantum system; its H contains the
potential of the carried charges of all others. No SCC over the cluster. Every atom gathers from all others, no cut-off, no neighbour list.

| droplet, GTX 1650, 0.5 fs | ms/step | us per molecule | run | drift, meV/atom/ps |
|---|---:|---:|---|---:|
| 512 waters | 1.1-1.2 | 2.1-2.3 | 1 ps | -0.19 |
| 4096 waters | 11.6 | 2.8 | 30 fs | too short (start transient) |

Two waters against f64 at charges that are not self-consistent: dE 2.4e-3 meV, forces 2.6e-6 Ha/A, charges 5e-7 e.

- **Against one CPU core: roughly 15x for water, not 100x.** Water has 6 orbitals: one f64 step takes 8 us per molecule on the CPU, and a vectorized
  direct sum of the potential of 12288 atoms 52 ms. (Estimate for 4096 waters: 33 ms + potential 52 ms + forces assumed 1-2x that.) A CPU code with
  a cut-off or multipoles would be faster still.
- 70 % of the step at 4096 waters is the pair sum, 46 G pairs/s. It grows as N^2; larger clusters need a hierarchical far field.
- Two things mattered for its speed: 8 partners loaded at once (latency), and the gamma table used only where gamma differs from 1/r
  (`GammaSpline::coulomb_from`; the table itself reaches 21 A).
- Not included: exchange repulsion and dispersion between molecules beyond the listed Lennard-Jones pairs (tested with TIP3P O-O only), charge transfer,
  periodic images. The cause of the -0.19 drift was not investigated.

### 9.2 Start of a crystal without diagonalization

`ShadowSolid::from_guess`: one hybrid orbital per bond -> eigenproblem in that space (half the size, matrices from sparse products) -> 13-14 orbital steps
with P rebuilt three times. Row i of P comes from the inverse of H - e_mid S + shift S D S in a 6 A region around atom i (~110 orbitals), so
the regions are independent.

| Si849 | with diagonalization | without |
|---|---:|---:|
| matrices on the CPU, preparation, diagonalization | 26.3 s | 0.04 s |
| start of the engine + self-consistent charges | 2.2 s | 4.8 s |
| **total** | **28.5 s** | **4.8 s** |

One run each on a machine in use; one CPU core, except up to 4 threads for the regions. No gain at 279 atoms. Same energy to 1e-4 meV/atom (CPU f64
prototype); MD of 1 ps for Si279 and C247 as good as with the old start (drift +0.01 / +0.02, force error 0.04 / 0.06 %). Those runs came before
the last change, which only made the estimate of the lowest virtual level exact (now -0.0851 Ha for Si279, equal to the diagonalization); 100 fs runs were
repeated after it. The method needs one two-electron bond per occupied orbital: no lone pairs or pi systems without another guess.

### 9.3 Localized orbitals (towards linear scaling): works, but is not accurate enough

f64 CPU prototype (`md_localized_*`). Each bond orbital is zero outside a sphere. Earlier attempts failed because of three separate defects; all are needed:
1. an energy functional that is variational under the cut, without orthonormalization (Kim-Mauri-Galli, 2 - O instead of the inverse overlap);
2. a preconditioner inverted inside each sphere; cutting the global one overshoots and diverges;
3. a weak pull of the orbitals to their start (10 % per step). Without it the energy drifts at -1 (Si71) and -3 (C71) meV/atom/ps.

| | radius | C kept | force error | drift, meV/atom/ps |
|---|---:|---:|---:|---:|
| Si71 | 8 A | 80 % | 0.3 % | +0.01 (400 fs) |
| Si71 | 6 A | 45 % | 5.3 % | +0.00 (400 fs) |
| C71 | 5 A | 74 % | 1.6 % | -0.00 (400 fs) |
| C71 | 4 A | 47 % | 7.0 % | +0.02 (400 fs) |
| Si279 | 8 A | 33 % | 1.4 % | -0.24 (60 fs) |

So the free rotation was a real cause of the earlier failure, but not the only one. The dynamics is stable; the accuracy is the limit: ~1 % force error needs ~8 A
in Si, about 110 atoms per orbital, so nothing is gained below a few thousand atoms (estimate). Not worth a GPU version for ~1000 atoms.

**Next:** larger molecules in the coupled cluster (more quantum work per pair); a hierarchical far field; RTX 3090 measurement.
