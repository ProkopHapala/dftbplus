# Sparse GPU solver: review, dense analytic Hessian, plan

2026-12-22/23. Follows up [the resolvent/OMM report](2026-12-13_matrix_free_resolvent_omm_gpu.md). Status: implemented and tested as listed in §4, **awaiting user confirmation**.
Machine: i5-12500H, GTX 1650, MKL via `LD_PRELOAD`. The GPU was shared, so treat timings as ±2×.

## 1. What the review found

- **The speed does not come from density-matrix decay.** The contour resolvent and the OMM use sparse H and S, but dense orbitals and dense response. Decay in Si is about 2× per 2 Å, so truncation pays only for large systems.
- **The large speedup factors compared different algorithms** (analytic GPU Hessian against finite-difference CPU Hessian). Like for like, for the Hessian step only:

| Hessian step | Si71 | Si279 |
|---|---|---|
| dense f64 CPU, all atoms | 33 ms | 1.9–2.5 s |
| dense f64 CPU, symmetry | – | 0.65–0.70 s (22 atoms) |
| GPU resolvent, all atoms | 250–336 ms | 6.2–6.5 s |
| GPU resolvent, symmetry | 58–70 ms (8 atoms) | 0.65–0.69 s (22 atoms) |

- Dense also needs a CPU ground state (3.7–3.9 s at 279 atoms), so the total at 279 atoms with symmetry was about 4.5 s dense and 1.3 s GPU.
- Dense scales as N⁴, the resolvent as about N². Extrapolated crossover without symmetry: about 500 atoms (not measured).
- GPU against dense f64: 4e-5 relative, ≤0.08 cm⁻¹ at 71 and 279 atoms.

## 2. Why an analytic Hessian is possible

**Which derivatives.** H and S are differentiated with respect to atomic positions. The electronic response needs only FIRST derivatives of H and S. The second derivatives H'', S'', V_rep'' appear once, contracted with the FIXED density D and energy-weighted density W. They come from a central difference (1e-4 Å) of the analytic pair force, without any new electronic solution.

**Spline accuracy.** Finite differences of SCC forces differentiate the same splines, with a larger step, so they are worse, not safer. The third derivative of the splines jumps at knots, so the FD error is linear in the step. Disilane, relative difference from the analytic Hessian:

| FD step (Å) | 8e-3 | 4e-3 | 2e-3 | 1e-3 | 5e-4 |
|---|---|---|---|---|---|
| difference | 9.9e-5 | 5.8e-5 | 2.0e-5 | 6.1e-6 | 2.2e-6 |

**SCC.** The iterations are never differentiated. The converged condition q = q_out[V(q), R] is (implicit function theorem; coupled-perturbed SCC, as in CPHF/DFPT). This gives one linear system of size N_atom: (I − χγ) dQ = M + χG. Leaving the screening out costs 2e-1 (formamide), 4e-2 (disilane), 3e-2 (ribbon).

**Hellmann–Feynman** (with the Pulay term from S) removes the density response from the GRADIENT. The Hessian still needs the first-order response, but not the second-order one (2n+1 theorem).

**Formula** (T=0 and Fermi smearing at fixed μ), pairs p≤q, weight w=½ on the diagonal:
`F2[X,Y] = Σ w [4 φ_pq B^X B^Y − 4 f_q (S^X G^Y + G^X S^Y)]`, `φ=(f_p−f_q)/(ε_p−ε_q)`, `B=H−ε_p S`, `G=H−½(ε_p+ε_q)S`.

**Limits:** a well-converged SCC, a gap or finite temperature, and smooth cutoffs.

## 3. What was changed

- `methods/dftb/hessian_dense.rs`: dense analytic f64 Hessian; Rhai `omm_vibrations_dense(name, kT, out)`.
- `core/symmetry.rs`: exact point-group reduction; only inequivalent atoms are displaced, in both Hessian routes.
- Unconverged SCC, unconverged poles, too few poles for the gap: errors with values. They used to return success.
- Smeared resolvent: density, potentials and μ all come from one smeared f64 state.
- SK onsite line read by fixed columns (Si had a wrong electron count).
- `dftb_cpu.rs`: orbital→atom map was `u8` and wrapped above 256 atoms, giving wrong potentials.
- **OMM self-consistency.** Making "unconverged" an error exposed that Broyden mixing often never converged. A charge change of 1e-4 e moves the orbital gradient by less than its tolerance, so orbitals ignore it or overreact. Tighter orbital tolerance does not help: stalls at 1e-5–1e-4 e remain at gradients of 6e-8. Now Broyden runs only to 3e-3 e; then E[C, q[C]] is minimized directly, H following the charges at every orbital step, with the Hartree term in the step length. "Converged" = the orbital gradient of the total energy is below tolerance.

| OMM | Broyden only | with direct minimization |
|---|---|---|
| Si71 cold SCC | 18 charge iterations | 5 |
| Si71 MD | failed within 30 steps | 800 steps at 300 K + 200 at 900 K |
| Si279 cold SCC | 39, or failed at 40 | 6 |
| C247 cold SCC | failed at 40 in one variant, 11 in another | 5 |

Charges against dense f64: Si71 3e-5 e rms; zigzag ribbon with a 0.28 eV gap 7e-6 e (513 orbital steps).
Cost: each direct step rebuilds H and the charges. Wall time per step was not compared on a free GPU.

## 4. Checks

- Dense vs FD (step 5e-4 Å): formamide 3.5e-8, disilane 2.2e-6, smeared ribbon 5.3e-7, Si71 columns 2.1e-6; the Si279 column passes the 1e-5 limit.
- Symmetry-reduced vs full: 4.5e-16.
- All 10 `gpu_resolvent` tests pass. `hessian_analytic`: all passed; the 279-atom cases are now `#[ignore]`.
- Full suite before/after the first round of edits: the only regressions were OMM non-convergence, addressed above. 23 tests fail before and after: 14 with an OpenCL kernel-argument mismatch in the BSR4/TC2 code (9 required, 6 given), plus `gpu_purify` (3), `gate_f`, `gate_g3_3`, `locality_sweep`, `gpu_tiled_jacobi`, `spline_resample` and a timing test in `eigh`. The full suite was not repeated after the OMM change.

## 5. Speedup ideas, with measured limits

| Idea | Evidence | Verdict |
|---|---|---|
| Triangular solves in `DftbCpu` via LAPACK | back-transform 1.5 s + solves 0.95 s of the 3.7 s at 279 atoms are single-thread | cheap, first |
| Drop padded orbitals (H stored as 4) | padded/physical 1.38–1.61 | up to ~1.4–1.6× in orbital work |
| One Mulliken evaluation per direct step | a second one is done when the step is off by >20 % | small, easy |
| Dense Hessian on GPU (SYRK) | estimate ~0.9 s at 279, unmeasured | good for 200–1000 atoms |
| Better contour (elliptic) | 6 poles: error 1.8e-6 (3.1 eV) to 1.4e-3 (0.1 eV) | ~2× fewer poles; overlap terms need care |
| Deflation of frontier orbitals | 1.04–1.31× fewer iterations | not worth it |
| Deflation of all occupied | 2.6–3.6× fewer iterations, 1.5–8× projection cost | not worth it |
| Masking inactive rows | active fraction 0.76–0.82 at 279–465 atoms | ≤1.3×; useful above ~1000 atoms |
| Graph colouring of displacements | needs decay of the response | thousands of atoms only |

## 6. Plan

1. User confirms §3.
2. LAPACK triangular solves in `DftbCpu`; drop padded orbitals.
3. Fix or retire the BSR4/TC2 kernels with the argument mismatch.
4. Parity of the resolvent Hessian with DFTB+ itself, on one small system.
5. Elliptic contour; GPU SYRK Hessian for 200–1000 atoms.
6. Masking and colouring, only if systems above ~1000 atoms are the goal.

**Test policy:** check correctness on ≤71 atoms; one short timing at 279 when speed is the question. No full MD loops or full FD Hessians. The GPU is shared.
