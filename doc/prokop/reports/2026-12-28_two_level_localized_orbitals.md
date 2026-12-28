# Localized orbitals with a learned step: how the method works, and what a second, short set of orbitals brings

Date 2026-12-28. Code: `scripts/LBO_ML/`. Lab notes: [`LABBOOK.md`](../tasts/Localized_Orbitals/LABBOOK.md), E53-E62. Facts for planning: [`Big_Picture.md`](../tasts/Localized_Orbitals/Big_Picture.md).

Part A explains the method from the beginning. Part B holds the benchmarks. Part C says how to repeat them.

## Summary

- **The method.** Each geometry gets one correction of the localized orbitals instead of a diagonalization and an SCC loop. Sparse matrix algebra computes how wrong the orbitals are; a small trained network turns this into a correction.
- **The new idea.** Carry two valid sets of orbitals: short ones (Q, about 13 atoms each) and long ones (C, about 20-50 atoms). Q makes a cheap first step, C takes over the change and refines it.
- **It improves accuracy.** With gaps above 1 eV the force error falls by 30-70 % on large steps (0.1 Å). On small steps (0.02 Å) it falls by 25-60 % on six of seven systems; on the seventh (406 atoms) it does not improve.
- **It does not make a geometry faster.** One geometry takes 1.35-1.55 times as long as with a single step. Half the matrix operations did not mean half the time, because many small kernel launches do not fill the GPU.
- **Two full steps are the strong competitor.** For compact molecules they take the same time as the two-level step and are more accurate. The two-level step is faster only for wide orbitals (ribbons): 11 % at 378 atoms with a gap of 1 eV.
- **Recommendation.** Smooth paths: single step. Large steps on compact molecules: two full steps. Large steps on wide gapped systems: two-level step. To gain speed, first merge kernels and launches; only then does sparser algebra pay.

---

# Part A. The method

## 1. The problem

DFTB needs the occupied orbitals `C` for given atomic positions. They must be orthonormal, `CᵀSC = 1`, and span the lowest states of `H`. The usual way is to diagonalize `H`, compute new charges, build a new `H`, and repeat until the charges stop changing (SCC loop). The cost grows as N³.

Two facts allow something cheaper:

1. **Only the space matters, not the single orbitals.** Any rotation among the occupied orbitals gives the same density, energy and forces. We may therefore choose *localized* orbitals: bonds and lone pairs. If the molecule has a gap, their tails decay quickly and can be cut.
2. **Consecutive geometries are similar.** During relaxation or dynamics the previous orbitals are almost right. We need a small correction, not a new solution.

## 2. One geometry, step by step

| | Step | Who does it |
|---|---|---|
| 1 | Build `H0`, `S` and the Coulomb matrix `γ` for the new positions | tables, algebra |
| 2 | Predict `C` and the charges from the last five geometries | five fixed weights: 1.65, -0.08, -0.77, 0.04, 0.16 |
| 3 | Pull `C` weakly (1 %) towards the start orbitals, turned with the molecule | algebra |
| 4 | Restore orthogonality once: `C ← C + ½ C (1 - CᵀSC)` | algebra |
| 5 | Compute the residual `Res = H C - S C (CᵀHC)`, with a first-order correction for the overlap error | algebra |
| 6 | Turn the residual into a change of `C` | **trained network** |
| 7 | Compute density, charges, energy and forces | algebra |

The start orbitals come from the Lewis structure: one orbital per bond or lone pair.

**What the residual says.** `Res` is zero exactly when the orbitals span an invariant space of `H`. It is computed from the actual `H` and `S`, so it is a correct measure of the error for *any* Hamiltonian, also one the network has never seen.

**What the network does.** The ideal correction is roughly `-(H - ε S)⁻¹ Res`. That inverse is expensive. The network is a cheap local replacement: it looks at the blocks of `H`, `S`, `C` and `Res` on nearby atoms and proposes the change. It does not need to know what the orbitals look like; signs, nodes and phases are already in `C`, `H` and `S`.

**Who does the real work?** Both. Force error on unseen molecules, one step per geometry:

| Correction | large steps [eV/Å] | small steps [eV/Å] |
|---|---|---|
| none | 0.42 | 0.58 |
| residual times one number | 0.28 | 0.055 |
| 14 fitted numbers | 0.079 | 0.013 |
| trained network | 0.022 | 0.0035 |
| many steps (limit of the cut orbitals) | 0.0014 | 0.0014 |

## 3. Where sparsity comes from

- **Support.** Each orbital may be nonzero only on a fixed list of atoms. A tolerance `eps` decides which; `eps = 1e-5` gives about 20-50 atoms per orbital.
- **Pairs.** `CᵀSC` and `CᵀHC` are computed only for orbitals that overlap or couple noticeably.
- **Orthogonalization does not fill in.** Step 4 has no inverse and no Cholesky factorization. It updates `C` only on atoms already in its support. The price: exact orthogonality is impossible inside a fixed support. A small overlap error remains, and density and energy are corrected for it to first order.

## 4. The limit was the single step

Longer training (3x) and a wider network (4x) gained at most 3 % (E56). A second full step per geometry cut the large-step error by 46 % without any new training (E60). So the question became: can the second step be made cheap?

## 5. Two sets of orbitals

**First attempt: split one orbital.** Write `C = K + T`, where `K` is the part of `C` on a small core of atoms and `T` the tail, and skip tail-tail products. This works in some products only (E59), and `K` alone is not a valid orbital because it is not normalized.

**Better: carry two valid solutions.** Q is a complete set of orthonormal orbitals that lives on short supports. C is a complete set on long supports. Both describe the same molecule, each as well as its support allows, and both are passed on to the next geometry.

What is then `T = C - Q`? Not simply a tail. Both orbitals are normalized. Expanding `CᵀSC = 1` with `QᵀSQ = 1` gives `QᵀST + TᵀSQ = 0` to first order. So `T` is orthogonal to its own Q: any charge it adds in the tail it must take from the core. `T` therefore has negative and positive parts *inside* the core too. This is why the two sets are carried independently instead of adding a tail to a fixed core.

**One geometry with two levels:**

1. Predict Q, C and the charges from their own histories.
2. Q makes a complete step in its short support: `Q_pred → Q_new`.
3. Pass on the *change*, not the orbital: `C ← C + g₁ (Q_new - Q_pred)` on the core atoms, and the same for the charges with `g₃`. The trained values are `g₁ ≈ 0.88`, `g₃ ≈ 0.96`.
4. C makes its own complete step.
5. Forces are computed once, from C.

Why the change? Q has a systematic error because its support is short. In the difference this error cancels almost completely, and only the response to the movement of the atoms remains. A term `g₂ (Q - C)` that pulls C towards Q was trained as well (`g₂ ≈ 0.1`) and had to be switched off: it brings the systematic error back (section 9).

This is the idea of multigrid methods: a coarse level removes most of the error cheaply, the fine level corrects the rest.

**Core sizes tested**, by the `eps` of Q: `1e-3` (about 13 atoms), `3e-3` (11), `1e-2` (8).

**Variants to save work:** *lean 1*: Q uses the predicted charges of C, so `H` is built once. *Lean 2*: Q and C also share one network and its pair part.

## 6. Training

- The network unrolls several geometries and minimizes the error of density and forces against exact diagonalization. Each variant was trained for 3 minutes, starting from the single-step network. Training saturates within minutes.
- Training set: small molecules with DFTB (mio), small and large steps. All tests use other molecules.
- **Transfer to methods never trained on** (PyTorch tests, core `1e-3`). 3ob: force error 0.0095 eV/Å on large steps (single step 0.0263). GFN2: energy error 0.061 meV/atom (0.131). One sign convention and one shift of the energy zero per method are needed.
- **PBE (pyscf) does not follow well:** energy error 0.24 against 0.27 meV/atom on large steps, 0.23 against 0.16 on small ones.

---

# Part B. Benchmarks

## 7. How it was measured

- **Machine:** RTX 3090, which also draws the desktop. OpenCL, single precision, mio-1-1.
- **Paths:** *small*: smooth motion, at most 0.02 Å per geometry. *Large*: independent random moves of 0.1 Å. All methods get the same paths.
- **Force error:** rms difference to an f64 diagonalization of the same `H0` and `S`, evaluated with the same force kernels. It contains the error of the electrons only, not the error of DFTB or of f32 force kernels. 48 geometries, 4 of them checked; long runs 208 geometries, 8 checked.
- **Time:** wall clock for a whole geometry, from positions to forces read back on the CPU. Methods take turns in every round. Values are medians over 5 rounds (3 at about 800 atoms). Quartiles are mostly within 2 %, and a complete repeat for four systems agreed within about 2 %.
- **Systems:** a peptide (49 atoms), stacks of guanine-cytosine pairs (29 atoms per pair; compact orbitals), hydrogenated graphene ribbons (wide orbitals).

| Name in the tables | Meaning |
|---|---|
| single | engine standard, one step; after a jump it adds a charge prediction step (65 instead of 46 launches) |
| two full | two complete steps with C |
| two-level | Q with core `1e-3`, then C |

## 8. Accuracy

Mean force error [eV/Å], gapped systems:

| System | atoms | small: single | two full | two-level | large: single | two full | two-level |
|---|---|---|---|---|---|---|---|
| peptide (3 paths) | 49 | 0.0023 | 0.0006 | 0.0009 | 0.074 | 0.015 | 0.022 |
| 4 base pairs (3 paths) | 116 | 0.0056 | 0.0024 | 0.0033 | 0.102 | 0.033 | 0.055 |
| 7 base pairs | 203 | 0.0051 | 0.0020 | 0.0031 | 0.093 | 0.035 | 0.058 |
| 14 base pairs | 406 | 0.0046 | 0.0054 | 0.0052 | 0.091 | 0.032 | 0.052 |
| ribbon 6x12 | 186 | 0.0043 | 0.0026 | 0.0029 | 0.052 | 0.033 | 0.035 |
| ribbon 4x24 | 282 | 0.0027 | 0.0011 | 0.0014 | 0.045 | 0.024 | 0.025 |
| ribbon 6x24 | 378 | 0.0031 | 0.0018 | 0.0022 | 0.054 | 0.032 | 0.034 |

- **Energy, large steps** [meV/atom]: single 4-15, two-level 0.9-2.6, two full 0.25-0.7.
- **On ribbons** the two-level step almost reaches two full steps. On stacks it stays clearly behind on large steps.
- **14 base pairs, small steps:** neither second step helps. The overlap error is larger there (0.009-0.017 against 0.003). The reason was not examined.
- **Shorter long orbitals** (`eps = 1e-4` for C) raise the small-step error to 0.004-0.027. These networks were trained for `1e-5`.
- **Stability:** 208 geometries of the peptide, 4 base pairs and ribbon 6x12, small and large steps, for single, two full, two-level (cores `1e-3`, `3e-3`) and lean 2: no failure, and no growth of the average error against the short runs.

## 9. Outside the range: ribbons almost without a gap

Ribbons 8 atoms wide have gaps of 0.1-0.3 eV. Localized orbitals need a gap, so failures are expected. They were still useful:

- With the settings of the training, the two-level step had errors of 0.03 eV/Å on ribbon 8x12 (single step 0.011), and both two-step methods ended in NaN on 8x24.
- **Two changes** came out of this and are now the default: shorter steps on weak tails (factor 0.35, already standard in the single-step engine), and no pull of C towards Q (`g₂ = 0`). On ribbon 8x12 the error fell from 0.031 to 0.012.
- Ribbon 8x24 (474 atoms, 0.10 eV) is still not solved, small steps: single 0.012, two full 0.007, two-level 0.21 with a worst value of 0.75, core `1e-2` fails.
- The two settings were chosen on 7 base pairs and the 8-wide ribbons. The narrower ribbons, the peptide, 4 base pairs and the long runs were not used for the choice.

**Use the two-level step only for systems with a clear gap** (tested above 1 eV).

## 10. Time per geometry

Small steps [ms]:

| System | atoms | gap [eV] | single | two full | two-level | two-level / single |
|---|---|---|---|---|---|---|
| base pair | 29 | 3.0 | 0.95 | 1.39 | 1.37 | 1.45 |
| 4 base pairs | 116 | 1.7 | 1.41 | 2.07 | 2.18 | 1.55 |
| 7 base pairs | 203 | 1.4 | 1.58 | 2.42 | 2.41 | 1.52 |
| 28 base pairs | 812 | 1.3 | 2.78 | 4.30 | 4.08 | 1.47 |
| ribbon 6x12 | 186 | 1.3 | 2.14 | 3.39 | 3.27 | 1.53 |
| ribbon 6x24 | 378 | 1.0 | 3.05 | 4.65 | 4.13 | 1.35 |
| ribbon 8x24 | 474 | 0.10 | 6.35 | 10.25 | 7.94 | 1.25 |
| ribbon 8x40 | 794 | 0.03 | 13.41 | 21.79 | 15.36 | 1.15 |

The last two rows show how the *time* scales with wide orbitals. Their accuracy is not acceptable (8x24) or was not measured (8x40).

Large steps [ms]. Here the standard single step also pays for its charge prediction:

| System | single | single without charge prediction | two full | two-level |
|---|---|---|---|---|
| 7 base pairs | 2.02 | 1.56 | 2.38 | 2.41 |
| ribbon 8x12 | 4.08 | 2.98 | 4.50 | 4.13 |

**A saving found on the way.** With the trained network the charge prediction hardly helps: over all gapped systems the large-step force error changes by at most 10 % without it, and on the peptide it even drops from 0.074 to 0.059. Leaving it out saves 23-27 % of the time on large steps.

**Smaller cores and lean variants** save little: at 203 atoms every core size takes 2.38-2.42 ms, lean 1 takes 2.25 ms and lean 2 takes 2.03 ms. The lean variants also lose the accuracy (section 15).

## 11. Why half the operations are not half the time

At 7 base pairs, Q has 1167 blocks against 2162 for C. Yet its step costs about as much as a full one:

- **Launches, not operations.** The two-level step needs 80 launches, a full second step 76, a single step 46. For compact orbitals each launch is short and does not fill the GPU.
- **The list of pairs hardly shrinks:** 2674 pairs of orbital groups for Q against 2844 for C. Shortening it by hand (tolerance `3e-3`) removes 24 % of the pairs of Q, but less than 1 % of the time.
- **Wide orbitals are different.** On ribbon 8x40 Q has 36 % of the pairs and 25 % of the blocks of C. There the coarse step adds only 15 %, a full second step 62 %.

Earlier estimates of 25-35 % saved by dropping tail-tail products counted operations in PyTorch. They must not be read as time in the engine.

## 12. Comparison with the shadow code

Rust shadow code, crystal version, small steps. Preset `2 4 0` or `3 4 0` (inner steps, preconditioner range, option); no tuning per system. Time: median of 12 geometries, range over three runs. It includes everything from positions to forces.

| System | shadow `2 4 0`: ms | error | shadow `3 4 0`: ms | error | single: ms | error |
|---|---|---|---|---|---|---|
| 4 base pairs, 116 | 1.16-1.59 | 0.0079 | 1.54-1.60 | 0.0075 | 1.41 | 0.0052 |
| 7 base pairs, 203 | stopped | - | 1.79-2.15 | 0.0092 | 1.58 | 0.0051 |
| ribbon 6x12, 186 | 1.62-2.14 | 0.0077 | **1.92-1.99** | **0.0016** | 2.14 | 0.0043 |
| ribbon 6x24, 378 | 3.46-4.30 | 0.0067 | 3.95-4.78 | 0.0041 | **3.05** | **0.0031** |
| 14 base pairs, 406 | stopped | - | stopped | - | not timed | 0.0046 |

- "Stopped": the code itself reports that the orbitals left the ground state and refuses to go on. More inner steps or smaller geometry steps might cure this; not tried.
- **Up to about 200 atoms neither wins clearly.** On ribbon 6x12 shadow is better in both time and error. At 378 atoms the single step is 1.1-1.6 times faster and more accurate.
- The shadow errors come from a slightly longer path (32 geometries, checks after 20), so compare them roughly.
- For many small molecules at once shadow in batches remains far ahead (0.042 ms per base pair, E44, GTX 1650).

## 13. What to conclude

1. The hierarchical idea is right as *numerics*: short orbitals carry most of the correction, and the learned step transfers it well.
2. It is not yet a gain in *speed*. For compact molecules use two full steps if one step is not accurate enough.
3. **The GPU is not filled.** Fewer and fuller launches come first. Q and C do the same operations on different lists; running both levels of independent work in the same launch, or many molecules in one batch, attacks the real cost.
4. The pair list of Q must shrink with its support, otherwise the core only saves blocks.
5. The two-level step may allow *larger geometry steps* in a relaxation. This could save more than any time per geometry. **Not tested yet.**

## 14. Limits of this study

- One training per variant. The second seed (E61) changed only the order of the samples.
- Trainings had equal *time*, not equal iterations, and shared the GPU with other work (156 to 1032 iterations). Section 15 shows that this matters little.
- Three paths only for two systems; one path for the others; 4 checked geometries per path.
- Only H, C, N, O with mio in the engine. 3ob, GFN2 and PBE were tested in PyTorch only.
- No full relaxation or MD with the two-level step.

## 15. Other variants, and trainings that were cut short

Three variants got only 156-269 iterations in their 3 minutes, because benchmarks used the GPU at the same time. They were trained again (444-766 iterations). Force error [eV/Å] in OpenCL, retrained networks:

| Variant | 4 pairs small | 4 pairs large | 7 pairs small | 7 pairs large | ribbon 6x12 small | ribbon 6x12 large |
|---|---|---|---|---|---|---|
| single step, for comparison | 0.0052 | 0.107 | 0.0051 | 0.093 | 0.0043 | 0.052 |
| two-level, core `1e-3`, for comparison | 0.0033 | 0.053 | 0.0031 | 0.058 | 0.0029 | 0.035 |
| core `1e-2` | 0.0048 | 0.059 | 0.0056 | 0.061 | 0.0090 | 0.042 |
| lean 1, core `1e-3` | **failed** | 0.116 | **failed** | 0.104 | 0.0029 | 0.039 |
| lean 2, core `3e-3` | 0.0057 | 0.120 | 0.0064 | 0.107 | 0.0042 | 0.048 |

- **More iterations change little:** at most 20 % in the force error, and no conclusion changes. The runs that failed before failed again, except 7 pairs with large steps.
- **The lean variants are not worth it.** On stacks they are no better than the single step, which is faster; lean 1 with core `1e-3` even fails there. Q needs its own charges.
- **The core of 8 atoms** (`1e-2`) loses the advantage on small steps and saves almost no time.
- The PyTorch test on small molecules showed no failure for any of these variants. Stability must be checked in the engine on larger systems.

---

# Part C. How to repeat it

In `scripts/LBO_ML`, with the trained weights `two_<name>.pt` in `debug/omm_local/npy/` (not in git):

```bash
# training, 3 minutes: two-level with the settings of the engine; then the PyTorch test on unseen molecules
python3 train_two.py train eng_core1e-3 mio mode=two sep=1 gate=1 tt=0 pull=0.01 core=1e-3 min=3
python3 train_two.py test mio eng_core1e-3

# accuracy in OpenCL against f64 diagonalization
python3 bench_two.py acc stack4,ribbon6x12 small std:one,full2:full2,two:eng_core1e-3 checks=4 seed=3
python3 bench_two.py acc stack4,ribbon6x12 large std:one,full2:full2,two:eng_core1e-3 geometries=200 checks=8

# time; the GPU must be idle
python3 bench_two.py time stack7,ribbon6x24 small std:one,full2:full2,two:eng_core1e-3 rounds=5

# shadow code: SHADOW_EXE = compiled Rust test md_shadow, RUST_DFTB_SLAKOS_ROOT = folder with mio/mio-1-1
python3 bench_two.py shadow stack4,ribbon6x24 "2 4 0;3 4 0"
```

| File | Content |
|---|---|
| `lmo_cl.py` | single-step OpenCL engine |
| `lmo_two.py` | two-level engine: two single-step objects that share geometry, `H0`, `S`, `γ`, plus two small kernels |
| `train_two.py` | training and PyTorch test |
| `bench_two.py` | all benchmarks of part B |
| `core_tail_test.py` | dense tests of what may be dropped (E59, E60) |

Raw output: `debug/omm_local/npy/bench_*.log` (not in git).
