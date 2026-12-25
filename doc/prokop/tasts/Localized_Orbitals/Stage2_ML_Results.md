# Stage 2: soft modes and the first learned step in PyTorch (2026-12-25)

**Result.** After turning each orbital with its local surroundings, stretch, shear, bending and twist of 0.3–1 Å leave little for the electrons to do. A model of about 2,600 numbers, trained for one minute on small molecules, then halves the force error of the first step on larger molecules it has not seen.

Dense f64 tests in Python. ε = 1e-4 eV, errors are energy [meV/atom] / rms force [eV/Å] against exact self-consistent solutions of the deformed geometry.

## 1. Turning the orbitals

Largest atomic displacement given; 14-number model of Stage 1; before any electronic step, then after one:

| Deformation | Bond change | Carried as they are | Turned | Turned, 1 step |
|---|---|---|---|---|
| ribbon, bent out of plane, 1 Å | 0.025 Å | 104 / 0.97 | 1.1 / 0.12 | 0.62 / 0.028 |
| ribbon, twisted, 1 Å | 0.045 | 201 / 1.58 | 2.2 / 0.21 | 0.77 / 0.048 |
| helicene, twisted, 1 Å | 0.089 | 139 / 1.25 | 3.5 / 0.26 | 0.83 / 0.038 |
| base-pair stack, sheared, 0.3 Å | 0.006 | 14 / 0.60 | 0.56 / 0.035 | 0.46 / 0.019 |
| ribbon, stretched, 0.3 Å | 0.040 | 2.3 / 0.29 | 2.3 / 0.29 | 0.76 / 0.075 |
| ribbon, random noise, 0.1 Å | 0.096 | 22 / 1.41 | 21 / 1.41 | 2.8 / 0.25 |

- **The bond change decides, not the displacement.** This favours a local operator.
- Truncation alone costs 0.2–0.7 meV/atom. *Doubtful since §8: measured with the old step, which does not reach the minimum inside the supports.*
- Around a straight chain the rotation about its axis is undetermined, and noise then turned π orbitals at random (start error 80 eV in polyyne). A weak preference for no rotation (`W_STAY`) fixes it.
- **Not handled:** shearing polyacetylene by 0.3 Å closes the gap. Excluded from the tests below.
- The GPU kernels do not turn the orbitals yet.

## 2. Model

`dC = -M Res`, linear in the residual, only invariant inputs, so rotations are exact.

- `n`: a small network scales M for each (atom, orbital) from the element, s and p weight of the orbital there, orbital energy, s share, charge, potential and coordination.
- `p`: Slater–Koster table for neighbours up to 3.2 Å, applied to the residual inside the support only.
- `q`: answer to the charges that the step itself moves.
- All corrections start at zero: the untrained model is the 14-number model.

## 3. Training

- **Data on the fly.** A pool of 75 converged states (25 molecules of 6–40 atoms, 3 geometries each) stays on the GPU: 8 MB, prepared in 7 s. Every batch draws new smooth deformations (largest bond change 0.005–0.08 Å) plus up to 0.03 Å noise.
- **No reference in the loss.** Loss = total energy after 1, 2 and 3 steps. The energy is variational: lower is better.
- **Cost for 24 molecules:** new geometries with H0, S, γ and turned orbitals 4.4 ms; an exact self-consistent reference 383 ms; one training iteration 94 ms.
- The PyTorch DFTB (`torch_dftb.py`) agrees with the Rust engine: H0 within 5e-4 eV, charges within 1.2e-4 e.

## 4. Accuracy on unseen, larger systems

Ribbon (94 atoms), base-pair stack (203), helicene (104), polyacetylene with N (90); noise, shear, bending, twist, random smooth deformation. Geometric mean over 19 cases, 60 s of training, model `npq`:

| | start | 1 step | 2 steps | 3 steps |
|---|---|---|---|---|
| 14 numbers | 4.33 / 0.388 | 1.10 / 0.094 | 0.66 / 0.066 | 0.54 / 0.039 |
| learned | 4.33 / 0.388 | 0.60 / 0.042 | 0.44 / 0.031 | 0.36 / 0.022 |

Which parts matter (25 s each, 8 harder cases, force error after 1 / 3 steps): 14 numbers 0.153 / 0.064, `n` 0.118 / 0.052, `p` 0.190 / 0.044, `q` 0.154 / 0.066, **`np` 0.075 / 0.030**, `npq` 0.071 / 0.028. Network and table help each other; the charge part adds little and is off by default.

A 150 s run (before the fix for straight chains) was no better than 60 s. More time will not help this model; more variety or a larger model might.

## 5. Open

- One seed, one split. The base-pair stack is built from guanine and cytosine, which are in the training set as single molecules.
- Tests start from converged orbitals. In a relaxation, errors of earlier steps carry over; not tested.
- Supports stay fixed during a step.
- The table needs one more sparse product per step on the GPU; its cost is not measured.

## 6. Files

`scripts/LBO_ML/`: `torch_dftb.py` (batched DFTB), `lo_torch.py` (step, rotation, supports, deformations), `soft_modes.py` (section 1), `train_guess.py` (sections 2–4). `scripts/omm_local_export_small.rhai` exports one base molecule.

## 7. Scans of the local kernel (`stencil.py`, 2026-12-25)

300 states of about 150 HCNO molecules (`molecules.py`), 400 batches of 32. Rms force error [eV/Å], 10 unseen molecules / 4 larger systems, geometric means over 40 cases. Reference, 14 numbers: 0.173 / 0.131 after 1 step, 0.105 / 0.099 after 2. Loss E+R+O unless stated.

**Loss** (4 Å, L=1, mean of 2 seeds; molecules only):

| Loss | 1 step | 2 steps | max abs(1 - CtSC) after 1 step |
|---|---|---|---|
| E | 0.078 | 0.051 | 0.053 |
| E+R | 0.080 | 0.050 | 0.045 |
| E+O | 0.085 | 0.050 | 0.030 |
| E+R+O | 0.089 | 0.049 | 0.030 |

**Range** (width 32, one seed):

| Range | L=0, 1 step | L=0, 2 steps | L=1, 1 step | L=1, 2 steps |
|---|---|---|---|---|
| none | 0.140 / 0.116 | 0.084 / 0.084 | 0.138 / 0.104 | 0.080 / 0.076 |
| 2 Å | 0.112 / 0.099 | 0.055 / 0.058 | 0.098 / 0.080 | 0.052 / 0.051 |
| 3 Å | 0.098 / 0.088 | 0.052 / 0.053 | 0.091 / 0.076 | 0.051 / 0.050 |
| 4 Å | 0.089 / 0.081 | 0.048 / 0.050 | 0.088 / 0.071 | 0.049 / 0.047 |
| 6 Å | 0.090 / 0.082 | 0.048 / 0.050 | 0.090 / 0.070 | 0.049 / 0.046 |
| 8 Å | 0.093 / 0.083 | 0.049 / 0.050 | 0.086 / 0.069 | 0.049 / 0.046 |

- A second seed (L=0) gives 0.090 / 0.083 at 4 Å and 0.091 / 0.081 at 6 Å: no gain beyond 4 Å.
- Reading the residual outside the support too is worse: 0.112, 0.106, 0.108 on the molecules at 4, 6, 8 Å.
- Training molecules average 12 atoms, so 6 and 8 Å are less well tested.

**Width** (4 Å, L=0, 1 step): 8: 0.100 / 0.093; 16: 0.093 / 0.088; 32: 0.089 / 0.081; 64: 0.089 / 0.080; 128: 0.087 / 0.078 (764, 2412, 8396, 31116, 119564 parameters). Three times longer training at width 32: 0.088 / 0.078.

**Elements** (4 Å, L=0): shared network 0.089 / 0.081, one table per element pair 0.123 / 0.106 (2 seeds agree). The network also sees charge and potential, so this is not a pure test of element treatment.

**Cost**, dense f32 PyTorch, helicene (104 atoms), L=0, width 32: 0.6 ms per geometry + 0.5 ms per step; 14-number step 1.0 ms; one f64 diagonalization 24 ms. No sparse version yet.

## 8. The error floor (2026-12-25)

**Cause: the solver step, not the network.** The old step (sections 1–7) pushes the orbitals to orthogonality, `½C(1-CᵀSC)`. Truncated orbitals cannot be orthogonal and have the lowest energy at once, so the step converged to the wrong point.

20 cases (10 molecules; noise and random), energy [meV/atom] / rms force [eV/Å], largest element of 1-CᵀSC; same trained model, not retrained:

| | Error | Overlap |
|---|---|---|
| old step, 3 / 30 steps | 0.31 / 0.029, 0.16 / 0.006 (1 failure) | 0.016, 0.008 |
| corrected step, 3 / 30 steps | 0.16 / 0.016, 0.07 / 0.002 | 0.041, 0.046 |
| energy minimum inside the same supports (L-BFGS) | 0.010 / 0.0005 | 0.11 |

**Corrected step** (`S=1`): restore only the norm; residual `Res·Z`, the energy gradient; `Z = Z₂(2-OZ₂)` with `Z₂ = 1+r+r²`, `O = CᵀSC`, `r = 1-O`. This gives the same numbers as the exact inverse. Dropping the push without the better Z fails (11 of 20 cases). `omm_sparse.cl` still has the old step.

**After retraining** (width 16, all 40 cases, 10 molecules | 4 larger systems):

| Step, loss | 1 step | 2 steps | 3 steps |
|---|---|---|---|
| old, E+R+O | 0.093 \| 0.085 | 0.050 \| 0.051 | 0.025 \| 0.029 |
| corrected, E | 0.097 \| 0.094 | 0.041 \| 0.043 | 0.013 \| 0.020 |
| corrected, E+R | 0.103 \| 0.099 | 0.042 \| 0.045 | 0.014 \| 0.021 |
| corrected, E+R+O | 0.139 \| 0.127 | 0.057 \| 0.059 | 0.020 \| 0.029 |

- The orthogonality loss now does harm. R changes little.
- Extra inputs (H⁰ and S values, π character, atom shape), width 64, 6 Å and L=1 change the errors by a few per cent, up to 9 % on the first step.

**Limit of the first step** (`first_step_limit.py`, same 20 cases). Ideal linear steps, solved by conjugate gradients, not by a network:

| First step | Error |
|---|---|
| learned | 0.90 / 0.111 |
| ideal, each orbital from its own residual | 0.64 / 0.083 |
| ideal, orbitals coupled | 0.46 / 0.052 |
| full diagonalization, start charges | 0.26 / 0.039 |
| ideal, coupled, final charges known | 0.09 / 0.017 |

*Corrected by §9: the formula itself can reach the solution; the network does not find the right numbers.* The present kernel updates each orbital alone and does not anticipate the change of charges. Both limit it; the charges matter only once the coupling is included. The ideal steps are approximate: the linear solve did not converge in every case, and repeated ideal steps get worse, so only the first is used here.

## 9. Can one step be exact, and does supervision help? (2026-12-25)

**In principle yes** (`capacity_test.py`). 24 small molecules, ONE step, network outputs replaced by free numbers fitted to each molecule; energy [meV/atom] / rms force [eV/Å]:

| One step | Error |
|---|---|
| trained network (section 8) | 0.118 / 0.045 |
| full diagonalization, start charges | 0.036 / 0.014 |
| any change inside the supports | 0.0001 / 0.0002 |
| diagonal factors only | 0.028 / 0.013 |
| present formula, 4 Å | 0.003 / 0.002 |
| present formula, any range | 0.003 / 0.002 |
| present formula + free B_ij | 0.0001 / 0.0001 |

Free numbers can be tuned to the answer, so this shows that a solution exists, not that it can be predicted. `B_ij` is not needed and is not pursued.

**The network cannot memorize these 24 molecules** (width 32, 700 iterations): present 0.021 eV/Å, seeing the residual (`F=1`) 0.020, two passes (`N=2`) 0.009, both 0.009.

`N=2`: after the first correction the residual is updated with charges frozen (one more H X and S X), then corrected again.

**Unseen systems**, trained for one step (`K=1`), width 32, one seed; force error, 10 molecules \| 4 larger systems:

| Loss, model | 1 step | 2 steps | 3 steps |
|---|---|---|---|
| E | 0.067 \| 0.062 | 0.036 \| 0.036 | 0.013 \| 0.018 |
| E, fixed set of 1600 samples | 0.066 \| 0.061 | 0.036 \| 0.035 | 0.013 \| 0.018 |
| density matrix error (supervised) | 0.060 \| 0.052 | 0.035 \| 0.034 | 0.012 \| 0.017 |
| E + density | 0.061 \| 0.054 | 0.035 \| 0.034 | 0.012 \| 0.018 |
| E + density + charges | 0.086 \| 0.080 | 0.045 \| 0.046 | 0.015 \| 0.022 |
| E, F=1 | 0.069 \| 0.063 | 0.036 \| 0.035 | 0.013 \| 0.018 |
| E, N=2 | 0.039 \| 0.045 | 0.019 \| 0.024 | 0.008 \| 0.014 |
| E + density, F=1, N=2 | 0.039 \| 0.040 | 0.019 \| 0.021 | 0.008 \| 0.012 |

- Training for one step instead of three lowers the first-step error by about a third (0.097 \| 0.094 before, at width 16) and does not harm later steps. It is now the default.
- Density supervision lowers the first-step force error by 10–16 %; the energy error does not improve. The references cost 13 s for 1600 samples. The charge term harms.
- **Two passes are not yet a gain per unit of work:** one step with two passes (0.039 \| 0.045) is no better than two plain steps (0.036 \| 0.036). They pay only if the parts skipped in the second pass (charges, potential, new H) are expensive. Not measured.

## 10. H and S, orbital coupling, all wavelengths (2026-12-25)

Width 32, 4 Å, L=0, 500 batches, trained for one step on the energy unless stated. Force error [eV/Å], 10 molecules \| 4 larger systems. One seed unless stated; runs repeat exactly.

| Model | 1 step | 2 steps | 3 steps |
|---|---|---|---|
| plain | 0.068 \| 0.063 | 0.036 \| 0.036 | 0.013 \| 0.019 |
| + H⁰, S, π inputs | 0.067 \| 0.062 | 0.036 \| 0.036 | 0.013 \| 0.018 |
| + B_ij | 0.057 \| 0.059 | 0.025 \| 0.030 | 0.011 \| 0.016 |
| + B_ij, inputs | 0.055 \| 0.057 | 0.025 \| 0.029 | 0.011 \| 0.016 |
| same, atom-orbital network of width 8 | 0.053 \| 0.056 | 0.024 \| 0.029 | 0.010 \| 0.016 |
| + B_ij, inputs, E + density loss | 0.049 \| 0.049 | 0.024 \| 0.027 | 0.010 \| 0.015 |
| two passes, inputs (no B_ij) | 0.039 \| 0.045 | 0.019 \| 0.024 | 0.008 \| 0.014 |

**The residual in the loss harms.** E+R against E: 0.073 \| 0.067 against 0.067 \| 0.062 (one pass), 0.051 \| 0.058 against 0.039 \| 0.045 (two passes; the first without the extra inputs). The default is now E.

**Why H and S as inputs add little.** H⁰ and S of a pair are fixed functions of the two elements and the distance, which the network already has, and they enter exactly through the residual.
- They speed up learning: after 80 batches the first-step error is 8–10 % lower (2 seeds); after 500 batches 2 % (both with the E+R loss).
- They can replace the distance: H, S without r gives 0.077 \| 0.072 against 0.075 \| 0.070 (E+R loss).
- They matter as OPERATORS. The second pass applies H and S to the first correction: 0.051 \| 0.058 against 0.075 \| 0.070. Without the coupling between orbitals it gives only 0.072 \| 0.066. So the gain comes from H and S together with the orbital coupling (E+R loss).

**B_ij** = A_ij φ₁ + r_ij φ₂, φ = small network of |A_ij|, |r_ij|, e_i, e_j; odd in the sign of each orbital. Only pairs with |A_ij| > 0.1 eV: 9–13 partners per orbital, independent of system size. With > 1 eV (2–3 partners) about half of the gain or less remains. A_ij is already computed by the step.

**All wavelengths** (`A=1`: smooth part, waves of 2.5–12 Å, noise up to 0.06 Å per coordinate). Tested on training molecules with new deformations of this kind (start error 1.30 eV/Å): trained on the old set 0.089, on the new set 0.091 after 1 step; with B_ij 0.064 and 0.068. No gain, no harm: the step is linear in the residual, so the size and shape of the deformation matter little to it. About 0.6 % of the batches have a non-finite gradient (not diagnosed).

## 11. Cost by counting operations (`op_count.py`)

Counted from the stored sparsity patterns, supports ε = 1e-4 eV, pair tolerance 1e-4. n basis functions, m occupied orbitals, s = basis functions per orbital, z = per row of H, d = per row of D, p = overlapping orbitals per orbital.

| Method | Operations per geometry | Growth |
|---|---|---|
| SCF + diagonalization | 8 cycles × ~9n³ | N³ |
| SCF + dense purification | 8 × 25 × 2n³ | N³ |
| SCF + sparse purification | 8 × 25 × 2nd² | N |
| LMO step | ~8msz (HC, SC) + 4·(m·p/2)·s̄ (CᵀHC, CᵀSC) + 8mp·p̄ (orbital products) + 4mp·s̄ | N (+ 2N² for γ·q) |

s̄, p̄: shared basis functions and shared partners of a pair, smaller than s and p. Assumed, not measured: 8 SCF cycles, 25 products per purification, 25 steps of a plain LMO minimizer (Stage 1: 19–33).

| Gflop per geometry | ribbon 187 | ribbon 395 | ribbon 788 | stack 203 | stack 406 | stack 812 |
|---|---|---|---|---|---|---|
| s / z / p | 115/136/58 | 122/140/62 | 125/142/65 | 43/172/52 | 43/181/53 | 43/185/54 |
| SCF + diagonalization | 18 | 179 | 1437 | 18 | 142 | 1133 |
| SCF + dense purification | 92 | 893 | 7177 | 87 | 698 | 5585 |
| SCF + sparse purification, D cut at 1e-3 | 26 | 67 | 147 | 3.5 | 7.3 | 15 |
| LMO, plain, 25 steps | 0.97 | 2.27 | 4.77 | 0.47 | 0.99 | 2.03 |
| LMO, 14 numbers, 3 steps | 0.14 | 0.32 | 0.67 | 0.06 | 0.13 | 0.27 |
| LMO, learned, 2 steps, width 8 | 0.14 | 0.31 | 0.65 | 0.07 | 0.14 | 0.29 |
| LMO, learned, 1 step, width 8 | 0.08 | 0.19 | 0.40 | 0.05 | 0.09 | 0.19 |

- **These methods are not at equal accuracy.** Diagonalization is exact; learned LMO with 2 steps has 0.02–0.03 eV/Å.
- **The learned model saves about 7× against a plain minimizer, but little against the 14 numbers.** Two learned steps with B_ij (0.024 \| 0.029) are better than three with 14 numbers (0.035 \| 0.043) at the same operation count.
- **Networks are not free.** The atom-orbital network of width 32 costs as many operations as the whole LMO step (194 against 186 Mflop, ribbon 788). Width 8 is as accurate. The pair network runs once: 44 Mflop.
- **B_ij costs 1–2 % of a step** (3.3 of 186 Mflop, 10 partners). A second pass repeats HX and SX, about half a step.
- One final D and W costs about 0.4–0.6 of a step.
- **Dense small molecules**, n ≈ 2m: one LMO step ≈ 4.8n³, two steps + D, W ≈ 11n³, against ≈ 78n³ for 8 diagonalizations: about 7×.
- **Operations are not time.** Our sparse kernels reach 20–32 Gflop/s on the GTX 1650 (peak about 3000 in f32), so there is much room for tuning. Measured before: 3 steps + D, W 21.6 ms for the ribbon of 788 atoms.
- 3D systems were not counted: supports, p and especially d grow, sparse purification suffers most (d²).

## 12. Why the error did not go down: there is no floor (2026-12-25)

**Memorizing 24 molecules**, one step, trained on these only (`capacity_test.py`, modes `why` and `control`), kernel with B_ij; force error [eV/Å]. "Tags": random vectors that name every atom and orbital, useless for prediction, but they remove every conflict between equal inputs.

| Network | no tags | atom + orbital tags |
|---|---|---|
| 1 molecule, width 32 | 0.0030 | 0.0001 |
| 24 molecules, width 32, 700 iterations | 0.0148 (atom tags only: 0.0091) | 0.0078 |
| 24, width 32, 2100 iterations | 0.0108 | |
| 24, width 96, 2100 iterations | 0.0087 | **0.0009** |
| 24, width 32, L=1, 700 iterations | 0.0107 | |
| 24, width 96, L=1, 2100 iterations | **0.0042** | |

- **Main cause: conflicting inputs.** With L=0 an atom is only element, charge and potential. Places that look equal need different corrections, and the network learns their mean. Size and time cannot repair this.
- Size and training time are the second cause and pay off only with distinct inputs. The flat scans of width and L in §7–8 were made with small, briefly trained networks; "L=0 is as good as L=1" holds only there.

**Training and unseen molecules have the same error** (0.048 and 0.047, `train_roll.py`): the model underfits; more kinds of molecules are not the first need.

**One step per geometry is unstable** (`relax_test.py`, `stability_test.py`).
- Relaxation with 2 steps per geometry: errors shrink; final geometries of the finished runs (peptide, sugar; dye with 14 numbers) within 0.02 meV/atom of the exact ones. With 1 step errors can grow: dye 12 meV/atom too high with 14 numbers, collapse with the learned model.
- The same happens at a FIXED geometry when the step is repeated without mixing: conjugated systems blow up, sooner with the learned model. With mixing everything is stable. The push to orthogonality does not help.
- 10 unmixed steps, failures of 40 cases: 14 numbers 3, learned 16, learned on its own states (`J=4`) 1.

**Training on its own states:** start = 0–4 own unmixed steps, then one trained step. With the loss relative to the state before the step, stability is won but the first step gets worse (0.047 to 0.109 eV/Å).

### 12.1 Better inputs on unseen molecules; accuracy against stability

`train_roll.py`, 800 batches, float64, energy + density loss, all wavelengths, one seed; force error [eV/Å] after one step; failures = repeated 10 times without mixing:

| Model | training molecules | 10 unseen | 4 larger | failures of 40 |
|---|---|---|---|---|
| 14 numbers | 0.206 | 0.174 | 0.129 | 3 |
| L=0, width 32, fresh starts (60 reference batches) | 0.048 | 0.047 | 0.051 | 16 |
| **L=1, width 64, fresh starts** (40) | **0.039** | **0.040** | **0.041** | 17 |
| L=0, width 32, own states, loss relative to the start (40) | 0.079 | 0.078 | 0.083 | 6 |
| L=1, width 64, own states, loss relative to the start (40) | 0.076 | 0.074 | 0.080 | 5 |
| L=0, width 32, own states, loss relative to the state before (60) | 0.105 | 0.109 | 0.103 | 1 |

- Distinct inputs plus size help on unseen molecules too, and there is still no gap to the training molecules.
- One fixed step is either accurate or stable when repeated. Mixing removes the conflict.

### 12.2 Relaxation, 20 geometry steps (L=0, width 32, fresh starts)

Peptide, sugar, dye, cyanine-like, helicene (26–104 atoms). Exact energy of the final geometry above the exactly relaxed one [meV/atom]:

| Electronic steps per geometry | 14 numbers | learned |
|---|---|---|
| 1 | up to 3.2, never collapsed | 2 of 5 collapsed |
| 1, mixing history carried over geometries | up to 1.4 | up to 0.8, none collapsed |
| **2, mixing within the geometry only** | (3 molecules, §12) within 0.02 | **within 0.007, all 5** |
| 2, mixing history carried | not run | up to 1.1 |

- **Use 2 steps per geometry with fresh mixing.** The force error falls from 0.006–0.020 at geometry 5 to 0.001–0.006 at geometry 20: errors do not build up.
- A carried history prevents the collapse but does harm early, when the geometry still changes much (force errors up to 0.9 eV/Å at geometry 5).
- Supports stayed fixed. All starts were converged orbitals of the distorted geometry.

