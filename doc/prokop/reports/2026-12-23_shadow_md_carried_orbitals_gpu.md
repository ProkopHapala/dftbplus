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
   - `G = 2h0 - h1 + 1.69 (U - h0) + 0.15 (-2h0 + 3h1 - h3)`
   - `A = Gt H G`, `R = 1 - Gt S G`; occupied-virtual rotation `X` with 2 inner corrections
   - `U = G (1 + R/2 + K + second order)`; then D, W, charges, `2 Tr(Ct H C)`
4. Forces; every kernel is queued before the first read.

Rules found by trial:
- **No rotation inside the occupied or the virtual block.** It has no physical effect but couples to the carried dynamics and diverges in 5-50 steps.
- The frame then ages (A is no longer nearly diagonal inside the blocks). Every ~25-50 steps diagonalize the two blocks and rotate the WHOLE history by the same matrix.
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
| 1 | Frame refresh on the GPU | needed for long runs | see §6 |
| 2 | Heavier hydrogens and a 1 fs step | 2x simulated time | see §6 |
| 3 | Kernel at ~10 % of peak: fewer global fetches, more work-groups per compute unit | ~2x on 57 % of the step | see §6 |
| 4 | Assembly + H (26 %) and forces (16 %): coordinates and charges propagated on the device, no uploads or reads per step | up to 1.5x, more on fast GPUs where transfers dominate | open |
| 5 | Coupled molecules: potential of the carried charges of the others; one extra all-pairs kernel, no loop | new capability | CPU prototype for two waters (`coupled_waters_shadow_md`) |
| 6 | History of orbitals as f16 differences | less traffic (4 of ~40 matrix transfers) | open, small |
| 7 | Small gaps: fractional occupations in the same frame, or a flagged eigensolver step | robustness | open |
| 8 | Large systems, §5 | largest potential | see §6 |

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
