# Localized orbitals versus Shadow, 25 December 2026

The current target is elapsed time to a geometry with a verified maximum force. For that target I would keep the charge correction at the current geometry, test a five-frame predictor without retraining, and optimize the sparse products before committing to a GPU network architecture. For smooth dynamics a cheaper variant with carried charges deserves a separate investigation.

I used [E26–E34](../tasts/Localized_Orbitals/LABBOOK.md#e26-cheaper-charge-screening), the [Shadow report, sections 7–9](2026-12-23_shadow_md_carried_orbitals_gpu.md), the actual ShadowSolid sequence and the saved localized-orbital matrices and model. All new molecular probes below used dense PyTorch on one CPU thread in f64. The GPU timings are the project's earlier measurements. No GPU was visible here.

## What makes Shadow accurate?

[ShadowSolid](../../../rust_dftb/src/methods/sparse/shadow_solid.rs) carries a charge state n and constructs one H[n] for the geometry. Its [six-frame history](../../../rust_dftb/src/qmqm/gpu_shadow_common.cl) stores auxiliary guesses. The next guess also uses the last corrected state. The solver applies a spatially truncated virtual-space preconditioner with orbital-specific Chebyshev weights. Two full residuals proved important for Si279, and all history matrices participate in periodic frame alignment. The force contraction uses the shadow functional, including the term quadratic in the mismatch between output and carried charges. A test of orbital extrapolation alone leaves the other differences in place.

The ShadowSolid percentage in [gpu_solid](../../../rust_dftb/tests/md_shadow.rs) is a relative force norm on the final geometry for selected small enough systems. E33 samples six geometries from a trajectory advanced with eight electronic steps, extrapolates those high-quality histories and uses an exact inverse in the comparison. Its 0.0005 eV/Å is a useful target. It does not measure accumulated errors. E34 times only part of each solver. Its dense timing harness uses S in the preconditioner slot and discards the correction. Its sparse f32 energy comparison uses the 14 numbers. Neither is an equal-accuracy force benchmark.

## Predictor design and tests

In the locally rotated frame, let the predictor be a linear combination of corrected orbitals, newest first. For a real mode with one-correction error factor λ the history error roots obey

    z^p = λ Σ_j w_j z^(p-1-j),  j = 0 ... p-1.

For (2, −1) the strict stability interval is −1/3 < λ < 1. For (3, −3, 1) it is **−1/7 < λ < 1/2**. The second boundary follows from a complex conjugate pair crossing the unit circle. Equivalently, (1−λ)z³ = −λ(z−1)³. Even a positive mode of 0.6 is unstable under the quadratic predictor. Moving the most negative eigenvalue to −0.2 would still be insufficient. A double correction squares the eigenvalue only in the same fixed linearization without mixing.

I selected weights by minimizing the mean of |(Σ w_j exp(i(j+1)ω)−1)/ω|² for 20 frequencies from 0.01 to 0.36 rad/step, plus 1e-4 times the sum of squared weights, with unit sum. I constrained maximum root moduli at λ = (−.91, −.8, −.4, .4, .65, .82, .92, .97, .99) to (.94, .90, .85, .85, .90, .93, .963, .98, .994) before rounding. These are exploratory choices. The scalar analysis misses changing modes, non-normal growth, gauge freedom, inverse errors and support changes.

    G = 1.65 C_n − 0.08 C_(n−1) − 0.77 C_(n−2) + 0.04 C_(n−3) + 0.16 C_(n−4)

Transport all histories with the same successive local rotations. Use only the newest until five are available. The weights deliberately sacrifice exact prediction of constant velocity. For λ=1, the constant solution remains but is no longer a repeated root. A simpler predictor (1.5, 0, −0.5) survived a 60-frame replay but collapsed at frame 80 in a longer cyanine replay. The eight-frame weights (1.76, −.12, −1.02, .13, .38, −.08, −.07, .02) reached 0.080% on cyanine but failed on dye at step 59.

### Independent trajectories, one learned step per geometry

I used [Carry](../../../scripts/LBO_ML/dynamics.py) with fixed masks, carried inverse, local rotations, no orbital alignment, the L=0 W=32 O=8 model roll_800_J0_c0.2.pt, and [the E32 cheap predictor](../../../scripts/LBO_ML/fire_test.py) with 1.3 × M14 and α = 0.341. Forces in the screened runs use the exact orbital overlap inverse as in Carry.forces. I used the saved relaxed coordinates, CPU generator seed 4, velocity initialization at 600 K with translation removed as in dynamics.py, and 240 velocity-Verlet steps at 0.5 fs. Each method followed its own forces from the same initial conditions. Every 20 steps I compared against self-consistent DFTB at the reached geometry. Errors are arithmetic means of 12 per-frame RMS errors and relative norms. ΔE is the change in kinetic plus reference energy over 120 fs.

| System | Orbital start and charge treatment | RMS eV/Å | Mean relative | Worst sampled | ΔE meV/atom |
|---|---|---:|---:|---:|---:|
| Cyanine | Last, screened | .00762 | .552% | 1.124% | −5.51 |
| Cyanine | Five, screened | .00140 | .100% | .179% | −1.10 |
| Cyanine | Five, carried charge | .00186 | .132% | .181% | −.59 |
| Cyanine | Five, carried charge and linearized matrices | .00187 | .132% | .185% | −.59 |
| Dye | Last, screened | .00977 | .563% | .825% | −6.25 |
| Dye | Five, screened | .00178 | .101% | .130% | −1.23 |
| Dye | Five, carried charge | .00192 | .110% | .169% | −.81 |
| Dye | Five, carried charge and linearized matrices | .00193 | .110% | .171% | −.81 |

**Longer runs qualify the result.** With five frames and screening, sampling every 60 steps over 600 steps, cyanine reached .03534 eV/Å at step 540 and dye .01036 at 360. Neither run tripped the overlap guard. On cyanine, subtracting 10% of the occupied projection of the predictor increment before masking, using the carried Z and new S, gave a largest error sampled every 30 steps of .00373 eV/Å. Reducing the whole prediction increment by 10% instead gave .00455. These probes change the trajectory. Replay the same geometries before attributing the spikes to orbital mixing. Check the support boundary residual, local rotation neighbour changes, the B threshold, the overlap spectrum and physical density errors together. Energy losses remain large for NVE.

### FIRE is the decisive comparison

Same starts as E32 (seed 23), standard FIRE, own maximum force threshold .02 eV/Å, cap 150. Entries show geometry count and true maximum force at the endpoint in eV/Å.

| Scheme | Cyanine | Dye |
|---|---:|---:|
| Last, screened | 89 / .018385 | 126 / .020058 |
| Five, screened | 89 / .018055 | 126 / .019942 |
| Five, carried n, exact final Z and rebuilt K | 114 / .013851 | cap / .024292 |
| Five, carried n, linearized matrices | 124 / .020032 | cap / .023577 |

The five-frame screened predictor reduced final RMS force error from .000473 to .000306 and .000866 to .000169. It saved no FIRE steps. Check the actual force before accepting convergence. The same geometry count can hide different endpoint quality.

## What can be removed from a geometry step?

I tried a hybrid using the same five weights for mixed charge history and orbital history. Start n from the actual initial net populations. Evaluate one H[n] and one learned correction at frozen n, using n and γn as model inputs. Feed n + η(q_out − n) into charge history. For the table η = .65, chosen after exploratory trials. Smaller η was sometimes worse. Cyanine failed at steps 43, 53 and 110 for .25, .35 and .45. This is a simplified carried-charge experiment, distinct from the actual XL charge dynamics. With net populations q the energy used for fixed-n force differentiation is

    E = Tr(D H0) + (q − n/2)ᵀ γ n + E_rep.

The cheaper variant avoids reapplying H and S to the corrected orbitals for the electronic matrices. At the predicted G form O = GᵀSG, Z ≈ O⁻¹ by one carried Newton update, A = GᵀH[n]G, K = ZAZ and the gradient R = (HG − SGZA)Z. Given the actual masked change X, including norm restoration, set

    C = G + X,    J = Z (SG)ᵀ X
    Z_new ≈ Z − JZ − (JZ)ᵀ
    K_new ≈ K − JK − (JK)ᵀ
    D = 2 C Z_new Cᵀ,     W = 2 C K_new Cᵀ.

Carry Z_new to the next geometry. Contract on the force pattern with the fixed-n shadow terms. The probe used dense differentiation to evaluate these contractions. No wall-time saving was measured. For exact initial Z the omitted first-order term in K is Z Xᵀ R + Rᵀ X Z. It is small for a good predictor when the supported residual is small. A control freezing K entirely gave .01255 eV/Å and +10.93 meV/atom on cyanine. The transformation of K matters.

The linearization lost up to .0057 e and .0078 e in total population during FIRE. Retain the full final evaluation for large changes. Exact final matrices alone did not rescue FIRE. I would test the charge prediction separately, with the original same-geometry screening as the control.

## Arithmetic on the saved sparse patterns

I reconstructed the masks in [sparse_step.py](../../../scripts/LBO_ML/sparse_step.py) using start_01, geometry 1, home atoms retained, ε = 1e-4 eV and pair tolerance 3e-5. I counted successful block products in [sparse_onestep.py](../../../scripts/LBO_ML/sparse_onestep.py), including padding, with 128 FLOPs per 4×4 block multiply-add. This excludes scalar work, lookups, rotations, network, electrostatics, assembly, final force contraction and plan construction. Values are counts, not hardware counters.

| System | E34 GFLOP | Of which orbital products | Carried n, full final matrices, two final Newton steps | Carried n, linearized | E34 ms from LABBOOK |
|---|---:|---:|---:|---:|---:|
| Ribbon 187 | .511 | .155 | .323 | .249 | 4.7 |
| Ribbon 788 | 2.639 | .841 | 1.669 | 1.289 | 22.3 |
| Stack 812 | 1.166 | .426 | .789 | .587 | 11.9 |

For reproduction let X,Y,P be 0/1 group-by-atom support, expanded support and group-pair patterns, and A the atom adjacency. Let ⟨,⟩ be an elementwise dot, p = ⟨P,PP⟩, a = ⟨Y,XA⟩, b = ⟨P,XYᵀ⟩, c = ⟨triu(P),XYᵀ⟩ and d = ⟨A,XᵀY⟩. Counts in block multiply-adds are 12p+6a+5c+12b+2d for E34, 10p+4a+4c+4b+2d with carried n and full final evaluation, 7p+2a+2c+5b+2d with linearization. This assumes the same output patterns. The accuracy of dropping intermediate blocks must be checked independently.

E34 implies about 109, 118 and 98 effective GFLOP/s of block arithmetic. The earlier estimate of 1% of peak used a different operator, mask and FLOP convention. A product with no reuse reads two 64-byte blocks for 128 FLOPs before indices and output. A 96×96 dense tile reuses its inputs across many outputs. The sparse code needs reuse even if it executes many fewer FLOPs.

| Snapshot | Group size | Stored C / physical kept coefficients | Orbital product arithmetic / scalar pattern | Orbital products plus contractions on X,Y in GFLOP |
|---|---:|---:|---:|---:|
| Ribbon 788 | 2 | 1.24 | 1.51 | 1.277 |
| | 4 | 1.48 | 2.03 | 1.701 |
| | 8 | 1.85 | 3.04 | 2.506 |
| Stack 812 | 2 | 1.36 | 2.08 | .431 |
| | 4 | 1.63 | 3.60 | .698 |
| | 8 | 1.98 | 5.72 | 1.067 |

The scalar comparison uses the same individual pair test before group union. Two-wide logical masks reduce work but increase indices. An explicit two-index list per contributing product would cost 26 MB for the ribbon at width 2 versus 4.4 MB at 4. Group changes also change the variational space. Preserve the individual masks in a fair comparison.

At 187 atoms, beating the 2.7 ms dense proxy requires at least a 1.74× improvement over 4.7 ms even before adding ML. Removing all orbital-matrix products at the reported 30–40% share would give only 1.43–1.67×. At 788 atoms a 5× advantage over the proxy would require a time below 9.96 ms. This explains why a faster multiply alone cannot do it. Target the repeated evaluations and the cross-products with orbital coefficients as well. These are engineering budgets against E34, not times for actual Shadow.

## Next experiments

1. Replay identical smooth and FIRE paths with real ShadowSolid, cheap screened five-frame LMO, and the 14-number control. Compare full per-frame relative and absolute force norms and worst atom. Then run independent FIRE with exact endpoint checks. Include starts, frame maintenance, support rebuilds and force contraction. Shadow's preconditioner depends on the initial geometry. Report failures and refresh costs on large rotations and strains.
2. Keep the four-column physical operations as a control. Compare two-column logical occupancy packed into wider workgroups. Sort by centre and support similarity and precompute compact intersections for each output tile. One workgroup gathers a panel of P and reuses it across several neighbouring outputs. Rebuild only affected plans on support changes. In the current H/S loop 44% of candidate lookups hit on the ribbon and 21% on the stack. Benchmark compressed masks against a full index list. Reuse shared rows before increasing support unions.
3. E34 makes 12 orbital-matrix multiplies, six in inverse updates and six in ZAZ. Compute only one triangle of the final symmetric results and mirror, keeping nonsymmetric intermediate products complete. Validate the projected products against full intermediates. Distinct Z and A patterns are worth measuring. E34 already found an unphysical energy at the looser pair tolerance.
4. Distill the expensive provisional charge calculation into a local model of signed bond charge flows. Feed it rotated differences of H0 and S, local strain, lagged density blocks and previous charge mismatch. Predict the potential increment required by the existing screened update. Compare γ-weighted charge error and worst growing modes against the E26 teacher. Use antisymmetric flows and a graph wide enough for interfragment transfer. Retain γ for the long-range coupling. This could remove the preliminary residual, projection, SX and repeated H application without asking FIRE to tolerate delayed charges.
5. To improve the network, train on short histories of its own predictions with varying FIRE steps and resets. Include small perturbations in the measured local overshoot modes. Penalize growth of the complete history in the occupied projector and inverse defect, with a separate guard on orbital conditioning. Keep energy and force loss together. Compare with a cheap geometry-dependent linear response to the difference between the real local strain and the five-frame predicted strain. This vanishes for well-predicted motion.

All numerical probes here used one checkpoint and one initialization per molecule on development systems. No independent GPU comparison, production implementation, or claim of long-time stability follows from these checks.
