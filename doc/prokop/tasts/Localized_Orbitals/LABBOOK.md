# LABBOOK: machine-learned step for localized molecular orbitals (ML-LMO)

What we asked, what we expected, what we did, what came out, and what we got wrong. Newest entries last. Ideas for the future are in [`IDEAS.md`](IDEAS.md). The idea started in the chat `/home/prokophapala/git/dftbplus/doc/prokop/chats/LocalizedOrbitals_ML.md`; all files with full paths are in §8.

**Where we stand (2026-12-26, after E49).**

- **Method.** Orbitals and charges are extrapolated from five geometries and turned with the atoms, then ONE learned step. No diagonalization, no inverse of the overlap, 2 merged products with H and S plus one with S. Everything runs in sparse f32 OpenCL (`LMO2` in `lmo_cl.py`); PyTorch is only needed for training.
- **Against the shadow code** (E39, E44; smooth path, 0.02 Å per geometry): faster and more accurate at 203 atoms (3.0 ms, 0.0050 eV/Å against 4.8 ms, 0.0086) and at 788 atoms (27 ms, 0.0047 against 65 ms, 0.0163). For small molecules shadow is faster, and it can run many molecules at once, which we cannot.
- **Stable** (E45, E46). A weak pull to the turned start orbitals and a shorter learned step on orbital tails: 7 of 7 systems stable for 1000 geometries, 26 of 26 deformations of 1 Å. New helicene paths still failed through the charges (small gap); the charge factor now lowers itself when charges oscillate (E48). All are ON by default in `LMO2`.
- **Relaxation works** (E47): one electronic step per geometry needs as many geometries as exact electrons and finds the same minimum, tested up to 104 atoms and moves of 1.3 Å. Lists and supports follow the atoms (E48): 203 atoms converged after moves of 4.8 Å, 788 atoms in 39 geometries (1 s).
- **Starts from scratch** (E49): Lewis orbitals and 10 steps instead of a diagonalization, tested up to 812 atoms; relaxations from there need as many geometries.
- **Network in use:** `roll_800_J0_c0.2.pt`. Retraining along paths gave no better accuracy (E45).
- **Not solved:** lists and supports are built on the CPU, 80 % of the time of a cold start. One step after a jump of 0.1 Å leaves 0.04-0.07 eV/Å. Not yet in the Rust engine.
- **Next:** train the network also on cold starts; lists and supports on the GPU; a cheaper jump step; an analytic preconditioner as a fair test of what the network is worth. Later: one network for many LCAO methods, [`Transferable_LCAO_Design.md`](Transferable_LCAO_Design.md).

Rules for new entries: add, do not rewrite. If a result is overturned, mark the old entry and link the new one. Give script, configuration and number of seeds.

## 1. Setting

### Method

```
O = CᵀSC    r = 1 - O    Z ≈ O⁻¹    A = CᵀHC    Res = (HC - SC Z A) Z
C ← C + mask · [ step(Res) + ½ C diag(r) ]      then Anderson mixing over the last 2 steps
14 numbers:  step_i = -M(e_i) Res_i ,  M = t₀ + t₁ (e_i + 8)/8  per element and s/p
learned:     step_i = -[ diagonal(a,i) + SK blocks(a,b; e_i) ] · mask (Res_i + Σ_j Res_j B_ji)
```

- Supports: atom B belongs to orbital i if `2 Σ_(μ in B) C_μi² (H_μμ - e_i) > ε`, ε = 1e-4 eV.
- At a new geometry each orbital is turned with the local surroundings of its atoms.
- Slater–Koster set mio-1-1, elements H, C, N, O. GPU: GTX 1650, 4 GB.

### Words and measures

| Term | Meaning |
|---|---|
| step | one evaluation of H, the charges and Res, and one update of C |
| force error | rms over atoms of the force difference to the exact self-consistent solution at the same geometry [eV/Å] |
| "a \| b" | 10 unseen molecules \| 4 unseen larger systems (90–203 atoms), geometric means |
| start | converged orbitals of the undistorted geometry, turned; no electronic step yet |
| L=0 / L=1 | atom described without / with one sum over neighbours within 4 Å |
| W, O | width of the networks / of the atom-orbital network |

Test set since E11: 40 cases = 10 molecules and 4 larger systems, each with noise 0.1 Å, shear 0.3 Å and random smooth deformation 0.5 Å (largest atomic displacement), without two cases whose gap nearly closes. Numbers from E05–E10 use other test sets and cannot be compared with later ones.

## 2. Overview

| No. | Question | Answer | Status |
|---|---|---|---|
| E01 | How far must orbitals reach? | σ about 5 Å, π much further | holds; labels replaced by E02 |
| E02 | Can the reach be chosen without σ/π labels? | yes, by one energy tolerance; no formula in energy and character works | holds |
| E03 | Can a few fitted numbers replace most iterations? | 14 numbers: 3 steps instead of about 20–30, at looser convergence | holds |
| E04 | Is a sparse GPU step faster than a dense one? | 4–8× at 800 atoms, nothing gained below about 300 for a ribbon | holds, for the old step |
| E05 | Do soft modes differ from noise? | yes, if orbitals are turned with their surroundings | holds |
| E06 | Can a network be trained without reference data? | yes, energy loss, data made on the fly, 1 minute | holds |
| E07 | Which terms belong into the loss? | energy, plus density if references exist | answer changed twice |
| E08 | How far must the network see? | 4 Å | holds for small networks |
| E09 | Table per element pair or shared network? | shared network | holds |
| E10 | Do H, S, π character, shape help as inputs? | little; H, S speed up learning | holds for small networks |
| E11 | Where does the error floor of the solver come from? | from forcing orthogonality | holds |
| E12 | What limits the first step? | coupling of orbitals, then charges | partly replaced by E13, E17 |
| E13 | Can one step be exact in principle? | yes, 0.002 eV/Å with free numbers | true only for one perturbation at a time, see E22 |
| E14 | Does supervision help? | density: 10–16 % on the first step; charges: harm | holds, 1 seed |
| E15 | Do orbital coupling and a second pass help? | both; coupling costs 1–2 % of a step | holds |
| E16 | What does it cost? | 100–2000× fewer operations than SCF with diagonalization at 190–790 atoms | count, not time |
| E17 | Why can the network not memorize? | equal inputs that need different outputs; then size and time | holds |
| E18 | Does it survive a relaxation? | 2 steps per geometry yes, 1 step no | 5 molecules |
| E19 | Does training on its own errors give stability? | yes, but the first step gets worse | conflict solved by E24 |
| E20 | Which modes make repeated steps unstable? | charge oscillations; not the overlap of orbitals | holds, 5 systems |
| E21 | Does it help to let the network act only on what the moved atoms changed? | yes, one step per geometry survives if the rest is damped | holds, but E24 is simpler |
| E22 | Can ONE operator serve many perturbations? | leaves 2–4 % of the energy error; the network leaves 3–5 % | 2 molecules |
| E23 | Is coupling through the occupied Hamiltonian enough? | 4–8 % better first step than a refit of the 14 numbers | holds |
| E24 | Does charge screening inside the step give stability? | yes, with one number per bond; one step per geometry works | holds, 5 systems |
| E25 | Does the network beat a few fitted numbers when both are screened? | yes: one learned step is better than two fitted ones | 1 seed, 11 molecules |
| E26 | Can the screening be made cheap? | one constant, no solve, network applied once | holds, 14 systems |
| E27 | Does one step survive MD? | only if the inverse overlap is carried along | 4 molecules, 60–120 fs |
| E28 | Is there artificial friction? | yes, too large for NVE | open problem |
| E29 | Do extrapolation and adaptive supports work? | supports yes; extrapolation is unstable or gains little | open |
| E30 | How much better could forces be? | up to 1.8× | 1 molecule |
| E31 | Is the bond picture of the charge response physics? | yes, 79–95 %; less local at small gaps | holds |
| E32 | Is one step per geometry enough for FIRE? | yes; the 14 numbers need 0–25 % more geometries | 5 molecules |
| E33 | What keeps us from the accuracy of shadow? | mainly the start (no history), then overshooting local modes; not the truncation | 2 molecules |
| E34 | Does the one-step method run in sparse kernels? | yes with the 14 numbers, 2–5× faster than one dense step at 800 atoms | network not ported |
| E35 | Does a five-frame start reach the accuracy of shadow? | yes, 0.07–0.18 %; needs a limit on orbital overlaps | 3 molecules, ≤ 0.3 ps |
| E36 | Does a better optimizer need fewer geometries? | L-BFGS 20–55 % fewer than FIRE; works with the network, fails with the 14 numbers | 4 molecules, one start |
| E37 | Does the complete method run in OpenCL? | yes, equal to PyTorch; network costs 1–9 % of the time | assembly and forces included |
| E38 | How does the force error depend on the geometry step? | proportional; each electronic step divides it by about 3 | replaces comparisons of optimizers |
| E39 | Is it better than the real shadow code? | equal time at 200 atoms, 2× faster and 3× more accurate at 800; slower on small molecules | shadow code fails on some conjugated systems |
| E40 | Where does the error floor come from? | the supports; 10× smaller cut-off gives 8× lower floor for 20–30 % more time | use eps 1e-5 for large systems |
| E41 | Why did the molecule shadow code blow up, and where does the time go? | rotation too large for its clean-up, corrected; 71 % of the shadow step at 788 atoms is dense O(N³) | localization gives the speed, the network the accuracy |
| E42 | Can we drop the inverse overlap? | yes: push instead of inverse, 20–25 % faster for ≥200 atoms, more stable on long paths | old version fails on long paths; retrain without inverse |
| E43 | How much do many launches cost? | gaps are 13 % at 29 atoms, 4 % at 203; the network kernels are not parallel enough | see `Plan_Kernels_and_Direct_C.md` |
| E44 | Can we do with 2 merged products, like the shadow code? | yes, with extrapolated charges: 25 % faster again, 2.4× faster than shadow at 788 atoms | base pairs 203 fail after 400 geometries: the learned step amplifies a mode |
| E45 | Train along paths; why do long runs fail? | weak pull to the turned start orbitals: 7 of 7 systems stable for 1000 geometries | retraining does not improve the accuracy; dye and base pairs still fail 0.5-1 Å from the start |
| E46 | Can the step be bounded at the ends of the supports, and what helps after jumps? | yes: shorter step on tails (fourth review), 26 of 26 deformations of 1 Å survive; predicted charges after jumps, as good as exact ones | constants of the review unchanged |
| E47 | Does a real relaxation work with one electronic step? | yes: as many geometries as exact electrons, same minimum, atoms moved up to 1.3 Å | lists and supports not rebuilt yet (done in E48) |
| E48 | Can lists and supports follow the atoms? | yes: 203 atoms converge in 536 geometries (moves of 4.8 Å), 788 atoms in 39 | found and cured a charge instability at small gaps |
| E49 | Can we start without diagonalization? | yes: Lewis orbitals + 10 steps, 158 of 158 valid molecules, 812 atoms in 1.3 s (diagonalization 24-28 s) | the network was not trained for this |
| E54 | Does one kernel serve mio, 3ob and GFN2? | yes; trained on mio + GFN2 it is as good on 3ob, never seen, as the kernel trained on it | one seed; forces for DFTB only |
| E55 | Can the error of small supports be corrected? | yes: one correction in a 3 Å shell, not carried on: energy error 4.5× smaller, force error 30 % smaller | not trained yet (done in E57), cost not measured |
| E56 | More training or a bigger model? | neither: 3x longer, 4x wider gain nothing or 3 %; a quarter of the data costs about 10 % | one step is the suspected limit, not tested |
| E57 | Does training for the tails help? Long mixed training? | tails: yes, energy error 28 %, force error 19 % smaller on small steps; longer mixed training: no clear gain | large steps improve less; DFT large steps fail on the worst paths |
| E58 | Does the learned step work inside pyscf? | yes, 7 of 7 molecules relax with PBE (width 32), one full SCF each; not better than shadow | needs up to 2.4x more geometries; width 64 failed on formaldehyde |
| E59 | Can products between two orbital tails be dropped? | yes in the overlap and CᵀHC, if the carried tails are pulled more strongly to the start orbitals; not in the projection SC A | saves 25-35 % of these products; the force needs the full overlap; engine not timed |
| E60 | Carry a short AND a long orbital, both valid? | yes: the short one as a coarse first step cuts the large-step force error by 30 % at equal products, without training | small steps get 25-55 % worse; twice as many kernel launches, not timed |
| E61 | Does training for the two levels help? | yes, 3 min each: large-step force error 2.4x below the trained single step at equal products, small steps equal; also on 3ob and GFN2, never trained on | PBE gets worse on small steps; not timed |
| E62 | Is the two-level step faster in the OpenCL engine? | no: 1.35-1.55x the time of a single step. Force error 30-70 % lower on large steps; two full steps are equally fast and better for compact molecules | gaps below 0.3 eV not usable; no relaxation tested |
| E63 | Does the Rust engine reach 10 000 atoms, and was the Python harness hiding the cost? | yes: 10 234 atoms in 44 ms per geometry, 2.6 GB GPU memory; no: device times agree | stacks end in NaN after a Lewis start with substitute weights; shadow only about 3x slower at 762 atoms |
| E64 | Are the orbital-pair kernels slow because of lookups and too few threads? | partly; with term lists built once, more threads and aligned loads the pair kernels are 3 - 4.7x faster, a whole geometry 1.7 - 2.3x, forces equal to 1e-5 | on large ribbons block loads are the limit; only up to 812 atoms, Python harness |
| E65 | Can the network, Coulomb and small kernels be made parallel too? | yes: with them one geometry is 3.1 - 4.7x faster than the old flow (203 atoms 1.22 -> 0.26 ms, 762 atoms 3.55 -> 1.14 ms device time), 28 launches instead of 46 | Python harness, up to 812 atoms; pair products now dominate and are limited by memory loads |
| E66 | Does the gain of the term lists hold in the Rust engine at 10 000 atoms? | yes: 40.9 -> 17.9 ms at 10 234 atoms, 1.7 - 2.3x at all sizes; 33x faster than shadow at 2042 atoms; a rebuild 808 -> 200 - 270 ms | Coulomb is 30 % at 10 000 atoms; pair kernels are near the memory bandwidth; forces depend on the grouping at 0.01 eV/Å |
| E67 | Do the network, Coulomb and other new kernels hold in Rust at 10 000 atoms? | yes: 11.7 ms at 10 234 atoms (old 39.9), 7.95 ms on the stack of 10 005; 45x faster than shadow at 2042 atoms; no O(N²) memory left | 85 % of the time is orbital products near the memory bandwidth; a rebuild costs 14 geometries and is not in these timings |
| E68 | Can a rebuild of lists and supports cost about one geometry? | yes at 10 000 atoms: 156 -> 16.5 ms (1.3 geometries), all lists made on the GPU, equal to the host lists; 11 - 19 % of a geometry on paths with 0.04 Å steps | small systems: floor of 4 ms; cold start still on the host |
| E69 | Can slaved tails or spherical supports make short orbitals accurate? (static, no training, interim) | tail with feedback on the core removes 64 - 92 % of the short core's force error at convergence; hard spheres are 3.4 - 5x worse than amplitude supports of equal size on the ribbon, the loss is in the long groups | with one step per geometry the gain is smaller and paths fail: needs training; several rows missing |
| E71 | Do spheres work when frontier orbitals get a larger radius than deep ones? (static) | yes on the ribbon: two guessed radii 2.9x better than one; own radius per orbital equals today's supports at equal cost | stack: energy does not predict width and spheres hold 3 - 5x too many atoms; no dynamics yet |
| E70 | Does a rebuild through spatial cells beat the dense GPU route? (interim) | not yet: equal within the spread at 10 234 atoms; checked at 762 atoms only | default stays the dense route |

## 3. Entries

### E01. How far must localized orbitals reach?
- **Question.** An earlier test on silicon needed 8 Å and discouraged us. Is carbon better?
- **Hypothesis.** σ bonds decay fast; π orbitals near the Fermi level do not.
- **Test.** Dense C with a 0/1 mask; polyacetylene, polyyne, two ribbons, helicene, Si71, Si279. `omm_local_truncation.rhai`.
- **Result.** σ and lone pairs cut at 5 Å, π not cut: 0.13–0.37 meV/atom, largest force error 0.005–0.011 eV/Å. Cutting π fails even at 12–16 Å when the gap is small. Si again needs about 8 Å.
- **Failed.** A radius growing linearly with orbital energy: force errors 0.03–0.65 eV/Å.
- **Lesson.** Target carbon-based systems. Details: [`Stage0_Results.md`](Stage0_Results.md).

### E02. Supports without σ/π labels
- **Reason.** A binary label is ambiguous in bent molecules and for lone pairs between sp² and sp³ (objection of the user).
- **Hypothesis.** The reach follows from orbital energy and s/p character.
- **Result: wrong.** Energy, s share and their products explain 55 % of the variation, a hard label 57 %. Counter-example: the in-plane lone pair of C=O looks like a π orbital by both measures but needs only 3–5 Å.
- **What works.** Decide atom by atom from the energy that the atom contributes.
- **Lesson.** Measure what you need directly instead of predicting it from descriptors.

### E03. Fourteen fitted numbers
- **Idea.** The energy after a step is quadratic in the coefficients of M, so one linear solve gives the best M.
- **Result.** 14 numbers fitted on 7 systems transfer to larger ones: 54.8 → 5.6 → 1.9 → 1.1 meV/atom (ribbon, 0.07 Å noise). A Slater–Koster table to 3 Å saves less than one step; 5 Å is no better than 3 Å.
- **Failures on the way.** Without mixing, charges flip sign at every step (error 0.050 against 0.005 e). Orbital pairs dropped too loosely lose their Pauli repulsion: the energy falls below the exact one and runs away.
- **Lesson.** The 14 numbers are the baseline that every network must beat. Details: [`Stage1_Results.md`](Stage1_Results.md).

### E04. Sparse GPU step
- **Result.** 3 steps + D and W: 21.6 against 89.5 ms (ribbon, 788 atoms), 13.4 against 109.7 ms (base-pair stack, 812). Equal at 187 atoms, slower for a bent ribbon of 159.
- **Limits.** Without H⁰/S assembly, forces and choice of supports. Contains the OLD step (see E11), no turning of the orbitals, no network.

### E05. Soft modes and turning the orbitals
- **Reason.** Random displacements of 0.01 Å are neither large enough nor typical (user). Real motion is stretch, shear, bending, twist.
- **Hypothesis.** If each orbital turns with its surroundings, only bond changes matter, not displacements.
- **Result: right.** Ribbon bent by 1 Å: 104 meV/atom carried as is, 1.1 turned. Twisted by 1 Å: 201 → 2.2. Noise of 0.1 Å: 22 → 21, so noise is the hard case. `soft_modes.py`.
- **Failure.** The rotation about the axis of a straight chain is undetermined. In polyyne π orbitals were turned at random, start error 80 eV, and this also gave non-finite gradients in training. A weak preference for no rotation fixed it.
- **Open.** Shearing polyacetylene by 0.3 Å closes the gap; the method cannot handle that.
- **Lesson.** The problem becomes local, which is what makes a local network reasonable.

### E06. First network, no reference data
- **Idea.** The energy is variational, so "lower is better" is a sufficient loss. Keep converged small molecules on the GPU and deform them on the fly.
- **Result.** 2,655 parameters, 60 s: force error after one step 0.094 → 0.042 on unseen larger systems. New data cost 4.4 ms per 24 molecules, exact references 383 ms.
- **Ablation.** Network alone 0.118, pair table alone 0.190, both 0.075 (14 numbers 0.153). They only work together.
- **Wrong conclusion then.** "More training time will not help." See E17.

### E07. What belongs into the loss
- **Proposal (user).** Not only the energy: also orthogonality, the Schrödinger residual and the electron count.
- **Results in order.**
  1. With the old step, the orthogonality term halved the violation (0.053 → 0.030) at 8 % worse first-step forces. We adopted all terms.
  2. With the corrected step (E11), the orthogonality term made the first step 43 % worse (0.097 → 0.139). Dropped.
  3. The residual term looked neutral with three-step training and small networks. With one-step training it costs 8 %, and about 30 % with two passes. Dropped.
- **Why.** Truncated orbitals of lowest energy do overlap (up to 0.11), so asking for orthogonality contradicts the energy. The electron count is exact in the training energy.
- **Lesson.** The residual term stayed the silent default for one round and made two rounds look inconsistent. State the loss in every table.

### E08. Range and width
- **Expectation (user).** The kernel should reach further than H and S, less far than the density matrix.
- **Result.** Saturates at 4 Å, 13–18 neighbours; 6 and 8 Å add nothing, also in a second seed. Even free numbers without limit of range gain nothing (E13). Letting the kernel read the residual outside the support made it worse (0.112 against 0.089).
- **Probable reason.** H and S are applied in every step, so the residual already carries information from further away.
- **Width.** 8 → 128: 0.100 → 0.087. **Misread at that time** as "size does not matter"; see E17.

### E09. Elements
- **Question (user).** One kernel per combination of elements?
- **Decision.** As in MACE: a learned vector per element, one network for all pairs, growth linear in the number of elements. No deep message passing: DFTB is cheap and the network must cost less than the steps it saves.
- **Result.** Shared network 0.089, separate table per element pair 0.123 (2 seeds). The network also sees charge and potential, so this is not a pure test of the element treatment.
- Background and literature: [`ML_Design.md`](ML_Design.md) §7.

### E10. More inputs
- **Hypothesis (user).** H_ij, S_ij and an explicit π character must help.
- **Result.** At width 16–32 and L=0 the differences are of the size of the seed scatter. H and S lower the error by 8–10 % after 80 batches and by 2 % after 500. They can replace the distance.
- **Explanation.** H⁰ and S of a pair are functions of the two elements and the distance; the network has the same information. As OPERATORS they help much: a second pass, which applies H and S to the first correction, gave 0.075 → 0.051, but only 0.072 without the coupling of orbitals.
- **Caveat.** Tested before the bottleneck of E17 was known.
- **Limit of this conclusion (user, 2026-12-25).** It holds for ONE Slater–Koster set only. For several methods the same geometry has different H and S, and they become necessary. The later model contains them (`H=1`) but also element, distance and absolute energies, so it is still tied to mio-1-1. See [`Transferable_LCAO_Design.md`](Transferable_LCAO_Design.md).

### E11. The error floor of the solver
- **Observation.** Neither width, range nor inputs lowered the error (user: suspicious, look for a fundamental reason).
- **Test.** Compare with ideal calculations on the same start (`floor_test.py`): the energy minimum inside the same supports, found by L-BFGS.
- **Result.** Minimum 0.010 meV/atom / 0.0005 eV/Å; our step after 30 iterations 0.16 / 0.006. **Truncation was not the limit; the step converged to the wrong point**, because it forced truncated orbitals to be orthogonal.
- **Correction.** Restore only the norm, use the true gradient `Res Z`, and a better inverse: one Newton step from 1 + r + r². Same numbers as with the exact inverse. Dropping the push without the better inverse fails (11 of 20 cases).
- **Effect.** After retraining, force error after 3 steps 0.025 | 0.029 → 0.013 | 0.020.
- **Lesson.** Before enlarging a model, check what the best possible answer of the surrounding algorithm is. All truncation errors quoted in E05 and E06 are too large.

### E12. What limits the first step
- **Test.** Ideal linear steps solved by conjugate gradients (`first_step_limit.py`), 20 cases.

| First step | Force error |
|---|---|
| learned | 0.111 |
| ideal, each orbital alone | 0.083 |
| ideal, orbitals coupled | 0.052 |
| full diagonalization, start charges | 0.039 |
| ideal, coupled, final charges known | 0.017 |

- **Wrong turns.** From 3 molecules we first blamed the charges; 20 cases showed that knowing the final charges does not help the learned step. The first version of the "ideal" step was not ideal, because it blocked the overlap of orbitals.
- **Caveat.** The linear solves did not all converge. Trust the order, not the digits.
- **Reading.** Coupling first; charges matter once coupling is included.

### E13. Can one step be exact?
- **Requirement (user).** The network must be able, in principle, to reach the exact solution in one step.
- **Test.** Replace the outputs of the network by free numbers, fitted per molecule (`capacity_test.py`, 24 molecules).

| One step | Force error |
|---|---|
| trained network | 0.045 |
| full diagonalization, start charges | 0.014 |
| diagonal factors only | 0.013 |
| Slater–Koster blocks, 4 Å (our form) | 0.002 |
| general 4×4 blocks, 4 Å | 0.0003 |
| our form + free B_ij | 0.0001 |
| any change inside the supports | 0.0002 |

- **Lesson.** The form is not the obstacle (we had claimed that it was). Free numbers can be tuned to each answer, so this shows existence, not predictability.

### E14. One-step training and supervision
- **Finding.** Our loss had weighted step 3 sixteen times more than step 1. Training for one step: 0.097 | 0.094 (width 16) → 0.067 | 0.062 (width 32).
- **Supervision.** The exact ENERGY adds nothing, because it only subtracts a constant. The exact DENSITY lowers the first-step force error by 10–16 %, not the energy error. A charge term makes it worse (0.086 | 0.080). 1,600 references cost 13 s.
- **Did not help.** Showing the network the size and sign of the residual.

### E15. Coupling between orbitals, second pass, all wavelengths
- **B_ij** from A_ij, overlap and orbital energies, only for |A_ij| > 0.1 eV, 9–13 partners per orbital: 2 steps 0.036 | 0.036 → 0.025 | 0.030.
- **Second pass** at frozen charges: first step 0.039 | 0.045, but it repeats H·X and S·X. One step with two passes is no better than two plain steps.
- **All wavelengths** in training (waves of 2.5–12 Å, noise to 0.06 Å per coordinate): no gain, no harm (0.089 and 0.091 on such deformations). Expected, since the step is nearly linear in the residual.
- **Bookkeeping error.** One comparison was invalid because a short run had overwritten the model file of a long one. Repeated.

### E16. Cost
- **Method.** Operations counted from stored sparsity patterns (`op_count.py`). Assumed: 8 SCF cycles, 25 products per purification, 25 steps of a plain minimizer.

| Gflop per geometry | ribbon 187 | ribbon 788 | stack 812 |
|---|---|---|---|
| SCF + diagonalization | 18 | 1437 | 1133 |
| SCF + sparse purification (D cut at 1e-3) | 26 | 147 | 15 |
| LMO, plain, 25 steps | 0.97 | 4.8 | 2.0 |
| LMO, 14 numbers, 3 steps | 0.14 | 0.67 | 0.27 |
| LMO, learned, 2 steps, O=8 | 0.14 | 0.65 | 0.29 |

- **Not at equal accuracy.** Diagonalization is exact.
- **Sobering.** Most of the gain comes from localization and a good preconditioner. The network adds accuracy at the same cost, not yet speed.
- **Surprise.** The atom-orbital network of width 32 costs as much as the whole LMO step. Width 8 is as accurate at L=0.
- The sparse kernels reach 20–32 Gflop/s, about 1 % of the peak of the card.

### E17. Why the network could not memorize
- **Objection (user).** A network that cannot overfit a small set contradicts what is known about machine learning.
- **Hypotheses.** (a) equal inputs that need different outputs, (b) poor optimization, (c) too small, (d) restricted form (excluded by E13).
- **Test.** Give every atom and orbital a random name tag. Useless for prediction, but it removes every conflict (a).

| 24 molecules, one step | no tags | tags |
|---|---|---|
| width 32, 700 iterations | 0.0148 | 0.0078 |
| width 32, 2100 | 0.0108 | not run |
| width 96, 2100 | 0.0087 | **0.0009** |
| width 96, 2100, L=1 | **0.0042** | not run |

One molecule alone, width 32: 0.003 without and 0.0001 with tags.

- **Answer.** There is no floor. (a) is the main cause, (b) and (c) come second and pay off only with distinct inputs.
- **On unseen molecules.** L=0, W=32: 0.047 | 0.051. L=1, W=64, O=32: 0.040 | 0.041. Training molecules 0.048 and 0.039: **no gap between training and unseen, so the model underfits.** Both fresh starts, 1 seed, 60 and 40 reference batches.
- **Lesson.** Scans of size and range with too few inputs show nothing. Always report the training error next to the test error, and overfit a small set first.

### E18. Relaxation and stability
- **Test.** 20 BFGS steps, five molecules (26–104 atoms), orbitals never re-converged (`relax_test.py`).

| Electronic steps per geometry | Collapsed | Final energy above exact [meV/atom] |
|---|---|---|
| 1, 14 numbers | 0 of 5 | up to 3.2 |
| 1, learned | 2 of 5 | – |
| 1, learned, mixing history carried over geometries | 0 of 5 | up to 0.8 |
| 2, learned | 0 of 5 | within 0.007 |
| 2, 14 numbers (3 molecules, 30 geometry steps) | 0 of 3 | within 0.02 |

- **Cause.** Not the moving atoms: at a FIXED geometry, repeated steps without mixing blow up in conjugated systems, and the learned step sooner than the 14 numbers (`stability_test.py`). A weak push to orthogonality does not help.
- **Carried history** gives force errors up to 0.9 eV/Å early in the relaxation.
- **Lesson.** Accuracy after one step from a good start says nothing about repeated use. We tested relaxation too late.

### E19. Training on its own errors
- **Idea.** Start each training step from states after 0–4 own steps without mixing (`train_roll.py`).

| Training | first step, 10 unseen | failures of 40 after 10 unmixed steps |
|---|---|---|
| fresh starts | 0.047 | 16 |
| own states, loss relative to the state before the step | 0.109 | 1 |
| own states, loss relative to the start | 0.078 | 6 |
| same, L=1, W=64 | 0.074 | 5 |
| 14 numbers | 0.174 | 3 |

- **Reading.** One fixed step is either accurate or stable when repeated. Untested guess: the unstable modes are charge oscillations.

### E20. Which modes are unstable?
- **Origin.** Entries E20–E24 test proposals of a [second opinion](../../chats/LocalizedOrbitals_ML_SecondOpinion_Astra.md) (Astra 6.3, 2026-12-25). It named three possible causes: charge oscillations, too large corrections of real excitations, and mixing among overlapping occupied orbitals (Shi, Karaguesian, Khaliullin, [arXiv:2004.05901](https://arxiv.org/abs/2004.05901)).
- **Test.** Largest eigenvalues of the linearized step without mixing, `T = dC_next/dC`, by Arnoldi (`modes_test.py`). Growth means |T| > 1. Repeated with frozen charges and with the exact inverse overlap.

| State after 3 learned steps | 14 numbers | learned | learned, charges frozen |
|---|---|---|---|
| peptide | 1.00 | -1.08 | 1.01 |
| sugar | 1.00 | 1.00 | 1.00 |
| cyanine | 1.00 | -1.26 | 1.00 |
| dye | -1.22 | -1.66 | 1.01 |
| helicene | -1.64 | -2.21 | 1.00 |

- **Result.** Every clearly unstable mode moves charge (2–3 e per unit of orbital change), spreads over 11–42 atoms and disappears with frozen charges. The exact inverse changes nothing. Values of +1.00 are mixings among occupied orbitals that do not change the density.
- **Where the other mechanism appears.** At the full energy minimum inside the supports, orbitals overlap more (lowest eigenvalue of CᵀSC 0.25–0.7 instead of 0.87–0.95). There our approximate inverse gives strong growth (up to -30 in helicene). Many repeated steps drift in this direction, so watch the lowest eigenvalue in long runs.
- **Not measured.** Transient growth of a non-symmetric T, asked for in the review.

### E21. Separate the response to moving atoms from the correction of old errors
- **Idea (review §1).** `ΔC = -M_safe Res - (M_learned - M_safe)(Res - Res_old)`, with Res_old the residual left at the previous geometry, turned with the atoms. At a fixed geometry the learned part vanishes. No new training: the networks are linear in the residual.
- **Test.** 20 geometry steps, ONE electronic step each, M_safe = 14 numbers (`split_test.py`). Force error at the last geometry [eV/Å]:

| | peptide | sugar | dye | cyanine | helicene |
|---|---|---|---|---|---|
| learned | 0.085 | 0.006 | collapsed | 0.197 | collapsed |
| split | 0.022 | 0.007 | 0.265 | 0.003 | 0.566 |
| split, safe part × 0.7 | 0.005 | 0.007 | 0.007 | 0.004 | 0.009 |
| 14 numbers, 2 steps | 0.007 | 0.006 | 0.005 | 0.002 | 0.008 |
| learned, 2 steps | 0.002 | 0.005 | 0.002 | 0.001 | 0.006 |

- **Result.** Right in principle, but it needs damping, because the 14 numbers are themselves unstable (E20). With damping, one step does about what two steps of the 14 numbers do. Final geometries within 0.02 meV/atom.
- **Limit.** The damping 0.7 is only just enough for helicene (largest stable value 2/2.64 = 0.76).

### E22. One operator for many perturbations
- **Objection (review §2).** In E13 the free numbers were tuned to ONE residual. Almost any vector can be mapped to any other that way, so E13 says little about the operator.
- **Test.** One set of free numbers per molecule, fitted to 96 perturbations and tested on 32 others (`operator_test.py`). Classes: moved atoms, random changes of the orbitals, errors of the network's own steps. Share of the energy error left after one step (the force error goes roughly with its square root):

| | cyanine: atoms | electrons | own errors | dye: atoms | electrons | own errors |
|---|---|---|---|---|---|---|
| 14 numbers | 0.152 | 0.135 | 0.48 | 0.155 | 0.125 | 0.69 |
| **network, not fitted to the molecule** | **0.033** | 0.044 | 0.66 | **0.048** | 0.044 | 0.98 |
| SK blocks 4 Å + B, fitted on atoms | 0.020 | 0.155 | 0.68 | 0.037 | 0.125 | 0.93 |
| SK blocks 4 Å + B, fitted on all | 0.035 | 0.033 | 0.30 | 0.058 | 0.031 | 0.40 |
| 4×4 blocks 4 Å + B, fitted on atoms | 0.018 | 0.160 | 0.65 | 0.036 | 0.144 | 0.94 |
| 4×4 blocks, all pairs + B, fitted on atoms | 0.018 | 0.197 | 0.68 | 0.037 | 0.240 | 0.98 |

- **Result.** (1) The network is already close to the best that this form can do without charge screening: in the force error about a factor 1.15–1.35. (2) More range or general blocks do not help. (3) Moved atoms and own errors need different operators; one operator for all is a compromise. This confirms the reasoning of the review.
- **Consequence.** The 0.002 eV/Å of E13 is NOT a target for a network. Larger networks can gain little for this form of step.
- **Limits.** Two molecules, 400 iterations; three times longer fitting changed 0.020 to 0.019 and 0.0175 to 0.0165 (cyanine).

### E23. Coupling through the occupied Hamiltonian
- **Idea (review §4).** Replace the orbital energy in the 14 numbers by the matrix `A' = CᵀHC Z`, then add powers of it (several channels `M_k R B_k`).
- **Result** (`few_numbers.py`, first step, unseen | larger): original 14 numbers 0.174 | 0.129; same form refitted with the present loss 0.152 | 0.143; with A' 0.139 | 0.137; A'² and A'³ add nothing.
- **Useful.** The refit fails in 0 of 40 cases (before 3). It is the fairer baseline for relaxations.
- **Conclusion.** The analytic coupling does not explain the gain of the learned kernel (0.047).

### E24. Charge screening inside the step
- **Idea (review §7, our B2).** The step predicts the charges δq₀ it would move, computes how the potential reacts, and corrects its residual: `δq = (1 + χγ)⁻¹ δq₀`, `Res → Res + dRes[γ δq]`. χ is the charge response of the kernel. Mixing among occupied orbitals is projected out of δq₀, as the review warned.
- **χ is very local.** 91–95 % of its off-diagonal part is between bonded atoms. A bond model with ONE number, `χ = c × (Laplacian of the bond graph)`, explains 84–88 % and conserves charge.
- **Fixed geometry** (`screen_test.py`, `screen_strength.py`; 32 cases, network trained WITHOUT screening):

| Learned step | force error, steps 1, 2, 3 | failures in 10 unmixed steps |
|---|---|---|
| no screening | 0.046, 0.023, 0.0104 | 11 |
| bond model, c = 0.0765 (fitted to χ) | 0.055, 0.022, 0.0084 | 0 |
| bond model, c = 0.2 | 0.050, 0.019, 0.0072 | 0 |
| bond model, c = 0.35 | 0.047, 0.019, 0.0074 | 0 |
| exact χ | 0.052, 0.019, 0.0070 | 0 |

- **Relaxation, ONE step per geometry, 40 geometries, c = 0.2:** force error 0.0018 (dye), 0.0006 (cyanine), 0.0046 eV/Å (helicene). Without screening two of these three collapse and the third drifts.
- **Failure and explanation.** With the fitted c = 0.0765 helicene collapsed at 40 geometries and the cyanine got stuck. For a charge mode with true strength g = χγ and assumed strength h, one step multiplies the error by `T = 1 - (1+g)(1+h-g)/(1+h)`. Exact h gives 0; h < g - 1 gives growth; very large h gives -g, as without screening. So **c has a window**. The formula predicts +1.52 for helicene at the small c, +1.49 was measured.
- **Window in 14 systems** (`screen_window.py`): g = 0.65–2.33, largest in the ribbon and helicene. At c = 0.2 all have |T| ≤ 0.55. The window closes as g grows, so long conjugated systems need a check or a better χ.
- **Cost.** Two sparse products with S and one solve of N×N per geometry or an iteration with γ; not yet counted.
- **Lesson.** The conflict of E19 (accurate or stable) came from a missing piece of physics, not from learning.

### E25. Training with screening, and the network against a few numbers
- **Training** (`train_roll.py`, 800 iterations, fresh starts, 1 seed), force error on unseen | larger systems:

| Network | step 1 | step 2 | step 3 | failures of 40 |
|---|---|---|---|---|
| L=0, W=32, no screening (E19) | 0.047 | – | – | 16 |
| L=0, W=32, c = 0.2 | 0.038 \| 0.043 | 0.0157 \| 0.021 | 0.0063 \| 0.0101 | 0 |
| L=1, W=64, c = 0.2 | 0.034 \| 0.039 | 0.0144 \| 0.020 | 0.0062 \| 0.0102 | 0 |

- **Relaxation with ONE step per geometry**, 11 molecules, 20 geometries (`ladder_test.py`). Geometric mean of the force error [eV/Å]:

| Method | geometry 1 | 3 | 5 | 10 | 20 | worst at 20 |
|---|---|---|---|---|---|---|
| 14 numbers | 0.203 | 0.084 | 0.062 | 0.026 | 0.030 | 0.57 |
| 14 refitted | 0.165 | 0.066 | 0.045 | 0.019 | 0.011 | 0.090 |
| 14 refitted + screening | 0.168 | 0.066 | 0.046 | 0.019 | 0.0084 | 0.014 |
| 14 coupled (E23) + screening | 0.163 | 0.060 | 0.041 | 0.017 | 0.0077 | 0.014 |
| 14 refitted + screening, TWO steps | 0.123 | 0.037 | 0.023 | 0.011 | 0.0050 | 0.009 |
| learned L=0 + screening | 0.052 | 0.019 | 0.011 | 0.0057 | 0.0036 | 0.007 |
| learned L=1 + screening | 0.044 | 0.017 | 0.010 | 0.0052 | 0.0034 | 0.007 |

- **Result.** One learned step is better than two steps with fitted numbers, by about a factor 2 during the first ten geometries. No learned relaxation collapsed. This is the first test in which the network, and not localization or screening, makes the difference.
- **Long chains** (`chain_test.py`). The charge strength g saturates: 1.42 for polyenes with strong and 1.66 with weak bond alternation (72 carbons, gap 1.6 and 0.6 eV). One number per bond should therefore hold for long chains; at c = 0.2 all |T| ≤ 0.76.
- **Limits.** One seed, one start per molecule, 20 geometries, fixed supports, the test set used all along. The cost of the screening is not counted, and no times were measured in sparse kernels.

### E26. Cheaper charge screening
- **Origin.** E26–E31 test a [second review](../../chats/LocalizedOrbitals_ML_SecondOpinion_Astra_2.md). Before it, the direct N×N solve of E24 (N = atoms) had already been replaced by 2 conjugate-gradient iterations with equal results.
- **Idea (review §1).** `δv = α γ δq₀`: one constant, no bond graph, no solve. Charge factor of one step: `T(g) = α g² - (1-α) g`. Best α for g up to 2.33 is 0.341, with |T| ≤ 0.32. From the same formula, the step is stable for `g < 1/α`.
- **Idea (review §2).** Predict δq₀ with the 14 numbers, so that the network is applied only once.
- **Result** (`screen_cheap.py`, L=0 network trained with bond screening):

| Screening | force error, steps 1, 2, 3 | relaxation, geometry 1 / 5 / 20 | failures |
|---|---|---|---|
| bond 0.2, direct solve | 0.0377, 0.0159, 0.0066 | 0.052 / 0.0110 / 0.0036 | 0 |
| bond 0.2, 2 iterations | 0.0378, 0.0158, 0.0066 | 0.052 / 0.0110 / 0.0036 | 0 |
| scalar 0.25 | 0.0386, 0.0166, 0.0070 | 0.056 / 0.0112 / 0.0035 | 0 |
| **scalar 0.341** | 0.0366, 0.0154, 0.0065 | 0.052 / 0.0108 / 0.0034 | 0 |
| scalar 0.4 | 0.0362, 0.0152, 0.0064 | 0.051 / 0.0109 / 0.0034 | 0 |
| scalar 0.341, charges from 14 numbers × 1.3 | 0.0367, 0.0150, 0.0065 | 0.053 / 0.0107 / 0.0035 | 0 |

- **Complex eigenvalues (review §3.2).** None found in 14 systems. With α = 0.341: |T| ≤ 0.40, and a charge error never grows, not even over one step (norm ≤ 0.83). The bond model can grow for one step (1.36 in polyacetylene).
- **Fair baseline (review §10.1).** Refitting the few numbers WITH screening changes little: first step 0.153 (14 numbers) and 0.137 (coupled) against 0.152 and 0.139 before. The network has 0.037.
- **Conclusion.** Scalar screening is the new default. It also removes the sharp 1.9 Å bond criterion.

### E27. Molecular dynamics: collapse and its cause
- **Test.** NVE, 0.5 fs, about 300 K, ONE step per geometry (`dynamics.py md`). The TRUE energy (kinetic + exact DFTB) is followed.
- **Failure.** The cyanine collapsed after 37 steps, although relaxations had been stable.
- **Cause.** All variants were driven along the same trajectory. Exact inverse overlap: survives. Exact χ, no turning, no B: still collapse. The overlap eigenvalues reach 0.60–1.43 during normal vibrations, and there our inverse `1 + r + r²` plus one Newton step is not good enough. E20 had seen this instability but called it irrelevant in practice; that was wrong for dynamics.
- **Cure (review §4.1).** Carry the inverse: `Z ← Z(2 - OZ)`, one Newton step per evaluation. Same result as the exact inverse, inverse defect ≤ 4e-4, and cheaper than before. No collapse in four molecules (120–240 steps).
- **A push to orthogonality** (weight 0.1) also prevents the collapse, but the energy error grows from 0.05–0.08 to 0.1–0.24 meV/atom.

### E28. Artificial friction
- **Hypothesis (review §8).** The orbitals lag behind the atoms, so the force error opposes the motion and removes energy.
- **Result: confirmed.** Change of the true energy:

| | cyanine, 120 fs | dye, 80 fs | peptide, 60 fs | helicene, 60 fs |
|---|---|---|---|---|
| 1 step | -8.0 | -2.2 | -0.8 | -1.4 |
| 2 steps | -4.3 | -0.9 | -0.4 | – |
| 5 steps | -0.2 | +0.1 | – | – |

in meV/atom; the kinetic energy at 300 K is 39 meV/atom. **One step per geometry is not yet usable for NVE dynamics.**
- **Closed paths** (`dynamics.py loop`), work of the force error: polyene twisted by 45° and back -33 meV with 1 step, -3.5 with 5; formic acid dimer pulled apart by 1 Å and back -3.0 and -0.3.
- **Scalar and bond screening** give the same work, so the bond criterion did no harm here.

### E29. Extrapolation and adaptive supports
- **Extrapolation (review §7),** `C = C_n + β (C_n - C_(n-1))`. On smooth closed paths β = 0.5 reduces the lost work by about 40 %. β = 1 collapses. In MD β = 0.5 collapses and β = 0.25 survived 60 steps.
- **Our own idea failed.** Always-stable predictor-corrector schemes (ASPC, Kolafa) with full extrapolation and a damped correction should allow every mode with λ > -1. They collapse too, or increase the loss.
- **Probable cause, not proven.** Mixing among occupied orbitals has λ = 1, and extrapolation turns it into steady drift. Extrapolating only the density-changing part `(1 - PS)` removes the collapse for β = 0.5, but reduces the loss only from 8.0 to 7.3 meV/atom.
- **Adaptive supports (review §5).** Remove an atom below ε/3 (`2kC²`), add one above ε from the residual outside (`2 R M R`). They work: 43 changes in 80 fs (dye), 107 in 60 fs (peptide), size stays at 14–16 atoms. The loss grows by 10–30 % in MD, and from -3.0 to -10.8 meV in the dimer path. With 5 steps the effect of changing supports is small (-0.3 → -0.7).

### E30. Limit of one operator, measured in forces
- **Objection (review §9).** E22 inferred force errors from energies.
- **Test.** One common operator, fitted to the cyanine alone, with scalar screening, for three objectives (`operator_force.py`, 200 iterations, 1 molecule):

| | energy left | density left | force error [eV/Å] |
|---|---|---|---|
| 14 numbers | 0.150 | 0.191 | 0.116 |
| network | 0.024 | 0.034 | 0.026 |
| SK blocks + B, fitted to energy | 0.017 | 0.016 | 0.019 |
| SK blocks + B, fitted to forces | 0.465 | 0.295 | 0.016 |
| 4×4 blocks + B, fitted to energy | 0.016 | 0.015 | 0.018 |
| 4×4 blocks + B, fitted to forces | 0.351 | 0.244 | 0.014 |

- **Result.** The review was right: there is more room in the forces (up to 1.8×) than E22 suggested. But a fit to forces alone ruins the energy and density, so it must be mixed with them. The density error has the largest gap to the network (a factor 2).

### E31. Is the bond picture of the charge response physics?
- **Question (review §3.1).** Is χ local only because our kernel is?
- **Test.** Exact response of the charges at fixed Hamiltonian from perturbation theory, checked against a finite difference (`chi_exact.py`).
- **Result: it is physics.** One number per bond explains 79–95 % of the exact response in 13 systems. The kernel's response differs from the exact one by 4–10 %. The fitted number is about 0.05 e/eV per bond in saturated and 0.10 in conjugated molecules.
- **But.** The exact response is less local in conjugated systems (63 % within a bond at a gap of 0.7 eV), and the charge strength does NOT saturate as in E25: 2.0, 2.6, 3.0, 3.4 for polyenes of 6, 12, 24, 48 carbons with weak alternation. The saturation in E25 came from the kernel.
- **Consequence.** Scalar screening with α = 0.341 is stable up to g = 2.9. A better kernel, or a smaller gap, needs a smaller α: 0.25 is stable up to g = 4.

### E32. The real use: FIRE with ONE electronic step per geometry
- **Goal clarified by the user.** The purpose is geometry relaxation. MD stands for damped MD and FIRE. Energy conservation is welcome but not required, so the friction of E28 is not an obstacle.
- **Test** (`fire_test.py`). Scalar screening, charges predicted with the 14 numbers, carried inverse: the step of `Solver_Design.md` as written there. Start 0.5 Å from the reference geometry. Number of geometries until the largest own force is below the limit; "fast" = time steps twice as long and moves up to 0.25 Å.

| Molecule, limit [eV/Å] | exact electrons | learned, 1 step | learned, 2 steps | 14 numbers, 1 step |
|---|---|---|---|---|
| cyanine, 0.02 | 95 | 89 | 95 | 96 |
| dye, 0.02 | 111 | 126 | 126 | 143 |
| peptide, 0.05 | 96 | 104 | 96 | 109 |
| helicene, 0.05 | 84 | 84 | 84 | 91 |
| cyanine, 0.02, fast | 86 | 85 | 86 | 84 |
| dye, 0.02, fast | 132 | 132 | 132 | >150 |
| peptide, 0.05, fast | 92 | 92 | 92 | 115 |

- **Result.** One learned step is enough: no collapse, about as many geometries as with exact electrons, and the TRUE largest force at the end agrees with the own force within 0.003 eV/Å. The sugar did not reach the limit within 120 geometries with any method, including the exact one.
- **Sobering.** The 14 numbers also work with one step and need only 0–25 % more geometries. FIRE moves atoms little per step, so the large advantage of the network in E25 mostly disappears.
- **Limits.** 5 molecules, one start each, one seed. No times in sparse kernels.

### E33. Why is one learned step less accurate than a shadow step?
- **Question (user).** The shadow method reaches force errors of 0.04–0.25 %. Why does the learned step not?
- **Test** (`error_sources.py`). The same geometries of a 300 K trajectory (0.5 fs), always started from CONVERGED earlier states, exact inverse overlap. Force error [eV/Å], cyanine (rms force 1.83):

| Correction | start: last orbitals turned | extrapolated from 2 geometries | from 3 geometries |
|---|---|---|---|
| none | 0.119 | 0.0169 | 0.0031 |
| 14 numbers | 0.028 | 0.0029 | 0.0007 |
| learned | 0.010 | 0.0013 | 0.0005 |
| ideal local step, fixed charges | 0.0073 | 0.0013 | 0.0003 |
| ideal local step with screening | 0.0016 | 0.0004 | 0.0002 |
| converged inside the supports | 0.0002 | 0.0002 | 0.0002 |

- **Answer.**
  1. *Not the truncation*: the supports allow 0.0002 eV/Å, about 0.01 % of the force.
  2. *Mainly the start.* Shadow extrapolates from several geometries, we use only the last one. That costs a factor 7–40, more than any improvement of the network could bring.
  3. *Then the correction.* The learned step leaves about 9 % of the start error, an ideal screened one 1.3 %.
  4. *Approximate inverse overlap*: with the old inverse the learned step made a good start worse (0.0031 → 0.0065).
  - With both a good start and the learned step the error would be 0.03 %, as good as shadow.
- **Obstacle: feedback.** In a real run the extrapolated start contains our own earlier errors. Full linear extrapolation needs all eigenvalues of the step above -1/3 (review 2, §7). Measured lowest values: -0.59 (cyanine), -0.80 (dye). These modes are local (1–8 atoms) and move no charge: the step overshoots there.
- **MD of the cyanine, loss of true energy in 120 fs [meV/atom]:** 1 step -8.0; 1 step with extrapolation: collapse; auxiliary orbitals as in shadow (XL-BOMD): collapse after 16 steps; older orbitals expressed by the newest (as in CP2K) with half extrapolation -7.1, with full extrapolation collapse after 53 steps; the same with TWO corrections (eigenvalues become squares, hence positive) **-2.5, stable**.
- **Failed.** Tying the orbitals to turned reference orbitals: cutting the tails costs more than it gains. The first runs also had an error (the carried inverse did not follow the change of orbitals).
- **Not explained.** Even when stable, the error in a run (0.003–0.008 eV/Å) is larger than the 0.0013 of a single extrapolated step.
- **Way out.** Train the step such that it does not overshoot (all eigenvalues above about -0.2) and include extrapolated starts in training. One molecule for MD, two for the table.

### E34. The one-step method in sparse OpenCL kernels
- **Done.** Turned start excluded, everything else of the step of `Solver_Design.md` with the 14 numbers: true gradient, carried inverse, charge prediction, scalar screening. pyOpenCL driver `sparse_onestep.py`, new kernels at the end of `omm_sparse.cl`, f32.
- **Correct.** Ribbon with 187 atoms, 5 steps: 3.94, 1.109, 0.506, 0.311, 0.235 meV/atom, reference in f64 3.86, 1.109, 0.508, 0.313, 0.236.
- **Time per geometry** (step + density matrices; without assembly and force contraction, GTX 1650):

| System | sparse, 1 step [ms] | dense, 1 step with the kernels of the shadow method [ms] | ratio |
|---|---|---|---|
| ribbon, 187 atoms | 4.7 | 2.7 | 0.6 |
| ribbon, 788 atoms | 22.3 | 49.8 | 2.2 |
| base pairs, 812 atoms | 11.9 | 58.4 | 4.9 |

- **Caution.** The dense number is ONE residual, preconditioner and density. The real shadow step for crystals uses 2–3 inner steps, so it is slower than this; it was not run on these systems. Accuracy is not equal either (E33).
- **Failures on the way.** (1) One Newton step for Z before the forces is too little after a large change: 32 instead of 3.9 meV/atom. Two are enough. (2) The pair tolerance 1e-4 lets the energy fall below the exact one after 5 steps (-0.31); 3e-5 does not.
- **Where the time goes.** Products of orbital-orbital matrices (about 10 per geometry) 30–40 %, H and S times C 15–25 %.
- **Not in the kernels yet.** The learned operator, turning, change of supports, assembly, forces.

### E35. Five-frame start (third review, T1, T2, T10)
- **Idea (review).** Start = 1.65, -0.08, -0.77, 0.04, 0.16 times the last five corrected orbitals, turned. Stable for error factors -0.92 < λ < 1 (recomputed here); our lowest is -0.80.
- **Test** (`history_test.py md`). NVE, 0.5 fs, one electronic step per geometry, fixed supports. Mean force error against converged DFTB:

| Molecule, steps | last orbitals | five frames | five frames + overlap limit | 14 numbers, last | 14 numbers, five + limit |
|---|---|---|---|---|---|
| cyanine, 240 | 0.0120 (0.72 %) | 0.0026 (0.16 %), collapse at 139 | - | 0.0355 (2.3 %) | - |
| cyanine, 600 | - | - | 0.0030 (0.18 %) | - | - |
| cyanine, other velocities, 480 | - | 0.0013 (0.08 %) | 0.0013 (0.08 %) | - | 0.0063 (0.41 %) |
| dye, 240 | 0.0069 (0.37 %) | 0.0016 (0.08 %) | - | 0.0308 (1.8 %) | - |
| dye, 360 | - | - | 0.0014 (0.07 %) | - | 0.0061 (0.31 %) |
| peptide, 300 | 0.0056 (0.38 %) | 0.0017 (0.12 %) | 0.0018 (0.12 %) | - | 0.0068 (0.46 %) |

- **Result.** The error falls 3–4.5×, into the range reported for shadow (0.04–0.25 %, other systems). Loss of energy falls 3–5× too.
- **Collapse, and why.** Mixing among the occupied orbitals has the error factor 1: nothing pulls it back, and the five weights amplify its drift by 1/0.14 ≈ 7. The overlap eigenvalues spread to 0.29–2.70 before the collapse. The 10 % projection of the review did not prevent it on our trajectory (collapse at step 231).
- **Cure: overlap limit.** Only the part of an orbital overlap above 0.1 is pushed back (weight 0.3). 600 steps without collapse. Limit 0.15 is too loose (collapse at 420). A uniform pull costs more accuracy: weight 0.01 gives 0.0039 instead of 0.0026, 0.003 is too weak (collapse at 146).
- **14 numbers.** Five frames help them as well (2.3 → 0.4 %), but they stay 4–5× behind the network.
- **Limits.** 3 molecules, 1–2 sets of velocities, up to 0.3 ps, f64.

### E36. A better geometry optimizer (T11)
- **Reason.** Five frames saved no FIRE step (cyanine 89 = 89, dye 126 = 126). FIRE limits the number of geometries.
- **Test** (`history_test.py lbfgs`). L-BFGS without line search, moves up to 0.1 Å, one electronic step per geometry, same starts as E32:

| Molecule, limit [eV/Å] | FIRE, exact (E32) | FIRE, learned (E32) | L-BFGS, exact | L-BFGS, learned, last | L-BFGS, learned, five + limit + safeguard |
|---|---|---|---|---|---|
| cyanine, 0.02 | 95 | 89 | 52 | 45 | 45 |
| dye, 0.02 | 111 | 126 | 102 | 102 | 101 |
| peptide, 0.05 | 96 | 104 | 62 | 63 | 64 |
| helicene, 0.05 | 84 | 84 | 40 | 39 | 39 |

- **Result.** 20–55 % fewer geometries than FIRE, as many as with exact electrons.
- **Here the network pays.** With the 14 numbers L-BFGS fails: cyanine, dye, peptide and helicene (0.02) do not reach the limit in 150 geometries, the forces of the first three grow to 0.6–3.8 eV/Å. This changes the sobering conclusion of E32, which holds for FIRE only.
- **Five frames save no geometries here either.** They only lower the force error at the end, mostly 2–4×.
- **Safeguard.** Without it five frames collapsed for helicene at geometry 10: L-BFGS jumps. The same five weights are applied to the atom positions; unless they predict the new geometry twice as well as the last geometry does, the history is not used. Skipped 3 of 39 (helicene) to 38 of 101 (dye) times.
- **Sugar needs adaptive supports.** With fixed supports its own force was 0.033, the true one 0.10. With adaptive supports 0.032 and 0.032. No method reached 0.02 in 150 geometries, exact electrons neither.
- **Limits.** One start per molecule. No line search or restart was tried for the 14 numbers.

### E37. The complete method in OpenCL
- **Done.** `lmo_cl.py` + `omm_learned.cl` (new), `omm_sparse.cl`, and the existing `sparse_hs.cl` (assembly, forces). f32, no PyTorch. Per geometry: turning, five-frame start with safeguard, H0, S, gamma, learned step with screening and overlap limit, density, forces.
- **Check against PyTorch f64** (`lmo_cl.py check`): cyanine and peptide, H0 ≤ 6.5e-4 eV (other interpolation of the tables), S ≤ 7e-5, gamma 2e-6 eV, forces with exact electrons 6e-5 eV/Å. Electronic force error after one learned step 0.0726 against 0.0711 (cyanine), 0.0309 against 0.0304 (peptide).
- **Time of a WHOLE geometry** [ms], GTX 1650, including H, S and forces, with 1 Newton iteration more per step than E34:

| System | learned, 1 step | 2 steps | 3 steps | 5 steps | 14 numbers, 1 step |
|---|---|---|---|---|---|
| ribbon, 187 atoms | 6.3 | 10.3 | 14.0 | 21.9 | 5.9 |
| base pairs, 203 | 4.1 | 6.3 | 8.6 | 13.2 | 3.7 |
| ribbon, 788 | 31.9 | 52.1 | 71.9 | 111.0 | 30.5 |
| base pairs, 812 | 16.3 | 25.5 | 35.7 | 53.8 | 16.2 |

- **The network is almost free**: 1–9 % of the time. About a third of the time goes into products of orbital-orbital matrices (`os_multiply`).
- **Errors found on the way.**
  1. `sparse_gamma.cl` (shared with the Rust engine) is wrong by up to 0.04 eV for H–N pairs: f32 cancellation when two Hubbard U are nearly equal. `omm_learned.cl` uses tables instead. Fixed later with the user's approval: series in (U1−U2)² for |U1−U2| < 0.1 Ha, H–N error 0.056 → 1e-6 eV, 25 Rust tests of the kernel pass.
  2. The pair tolerance of E34 dropped σ–π pairs of flat molecules, whose overlap is zero only by symmetry. Now a bound from the norms of the atom blocks (tolerance 3e-4).
  3. One Newton iteration for the inverse overlap at the second and later steps of a geometry makes the learned step fail after jumps ≥ 0.1 Å. Two are enough, four change nothing.

### E38. Force error against the geometry step, without any optimizer
- **Reason (user).** The optimizer is a separate problem. For the electrons only the length of the geometry step matters.
- **Test** (`step_size.py`). Given paths, the same for all methods. Step = largest atomic displacement per geometry, averaged over the path. Smooth: one curve sampled more and more coarsely. Rough: random jumps, history useless. Reference: exact electrons through the same force kernels. Each method carries its own orbitals.
- **Mean force error [eV/Å], random jumps, learned step, last orbitals:**

| Step [Å] | Molecule | 1 el. step | 2 | 3 | 5 | 14 numbers, 1 | 14 numbers, 5 |
|---|---|---|---|---|---|---|---|
| 0.03 | cyanine | 0.019 | 0.0068 | 0.0015 | 0.0004 | 0.128 | 0.0058 |
| 0.03 | dye | 0.019 | 0.0076 | 0.0021 | 0.0005 | 0.130 | 0.0052 |
| 0.03 | peptide | 0.010 | 0.0035 | 0.0010 | 0.0008 | 0.157 | 0.0028 |
| 0.1 | cyanine | 0.059 | 0.022 | 0.0053 | 0.0008 | 0.371 | 0.014 |
| 0.1 | dye | 0.073 | 0.027 | 0.0076 | 0.0018 | 0.398 | 0.017 |
| 0.1 | peptide | 0.038 | 0.012 | 0.0016 | 0.0008 | 0.492 | 0.0086 |
| 0.1 | ribbon 187 | 0.078 | 0.034 | 0.012 | 0.0050 | 0.227 | 0.018 |
| 0.1 | base pairs 203 | 0.068 | 0.022 | 0.0051 | 0.0035 | 0.700 | 0.025 |
| 0.2 | cyanine | 0.167 | 0.063 | 0.016 | 0.0023 | 0.675 | 0.031 |
| 0.2 | dye | 0.226 | 0.081 | 0.022 | 0.0049 | 0.728 | 0.036 |
| 0.2 | peptide | 0.129 | 0.040 | 0.0067 | 0.0012 | 0.899 | 0.021 |

- **Mean force error [eV/Å], smooth path, learned step:**

| Step [Å] | Molecule | last, 1 el. step | five frames, 1 | five frames, 2 | 14 numbers, five frames, 1 |
|---|---|---|---|---|---|
| 0.01 | cyanine | 0.0077 | 0.0012 | 0.0004 | 0.0096 |
| 0.01 | dye | 0.0112 | 0.0022 | 0.0011 | 0.0124 |
| 0.01 | peptide | 0.0028 | 0.0011 | 0.0009 | 0.0047 |
| 0.03 | cyanine | 0.026 | 0.0074 | 0.0019 | 0.091 |
| 0.03 | dye | 0.036 | 0.0147 | 0.0049 | 0.076 |
| 0.03 | peptide | 0.0095 | 0.0030 | 0.0014 | 0.022 |
| 0.03 | ribbon 187 | 0.031 | 0.0095 | 0.0054 | 0.050 |
| 0.03 | base pairs 203 | 0.020 | 0.0066 | 0.0042 | 0.053 |

- **Results.**
  1. With one electronic step the error is roughly proportional to the geometry step: about 0.4–0.8 eV/Å per Å up to 0.1 Å, somewhat more at 0.2 Å.
  2. Each further learned step divides the error by about 3 (2–8).
  3. At the same time per geometry the network is 3–15× more accurate than the 14 numbers (random jumps).
  4. Five frames gain a factor 2.5–6 for smooth steps up to 0.03 Å. At 0.06 Å the safeguard switched them off: this path is no longer smooth at that step.
  5. Large systems stop at 0.002–0.005 eV/Å, small molecules at 0.0002–0.001: probably the fixed supports. Not tested.
- **Electronic steps needed for a mean error of about 0.01 eV/Å:** 1 for 0.01 Å, 1–2 for 0.03 Å, 2–3 for 0.06–0.1 Å, 4–5 for 0.2 Å.
- **Limits.** One path per case, 12 geometries (6 for 200 atoms), fixed supports.

### E39. The real shadow code on the same paths
- **Test** (`shadow_compare.py`, Rust test `shadow_on_path` in `tests/md_shadow.rs`). Same geometries, same GPU, same exact reference. Whole geometry: electrons, H, S, forces, reading the forces. Smooth paths, one shadow step per geometry with extrapolated charges and orbitals; 20 geometries of warm-up, then 12 measured (6 for 104 and 203 atoms, 3 for about 800). Crystal code = `ShadowSolid` (P range 4 Å), molecule code = `GpuDftb::shadow_step` (dense, batch of 1).
- **Step 0.02 Å, mean force error [eV/Å] and time** (GPU clock warmed up):

| System | localized, 1 el. step | localized, 2 | shadow, best that ran |
|---|---|---|---|
| guanine-cytosine, 29 | 0.0045, 1.0 ms | 0.0040, 1.5 ms | 0.0092, 0.6 ms (molecule code) |
| alkane, 62 | 0.0005, 1.2 ms | 0.0003, 1.8 ms | 0.0010, 0.8 ms |
| helicene, 104 | 0.0030, 2.8 ms | 0.0012, 4.4 ms | 0.0016, 1.6 ms |
| base pairs, 203 | 0.0044, 4.1 ms | 0.0026, 6.4 ms | 0.0086, 4.8 ms |
| ribbon, 788 | 0.0050, 34 ms | 0.0027, 54 ms | 0.0163, 65 ms |
| base pairs, 812 | 0.0050, 16 ms | 0.0037, 25 ms | failed at geometry 17 |

- **Other steps, small molecules, molecule code against one localized step [eV/Å]:** 0.01 Å: quinacridone 0.0027 / 0.0018, dye 0.0055 / 0.0031, polyene 0.0008 / 0.0010. 0.03 Å: 0.0122 / 0.0069, 0.0137 / 0.0090, 0.0049 / 0.0073. 0.05 Å: 0.042 / 0.030, 0.063 / 0.041, 0.016 / 0.033.
- **Results.** (1) Up to about 100 atoms the shadow step is 1.5–2× faster; the localized step is usually up to 2–3× more accurate, but not for helicene and polyene. (2) At 203 atoms the times are equal. (3) At 800 atoms the localized step is 2× faster and 3× more accurate (ribbon). (4) Random jumps, guanine-cytosine 0.1 Å: localized 0.071 / 0.023 / 0.0044 for 1 / 2 / 3 steps, shadow without history 0.42 / 0.067 / 0.020.
- **Failures of the shadow codes.** Crystal code: dye at all steps, quinacridone at 0.01 Å, 812 atoms; the error grows about 3× per geometry even without history, more inner steps do not help. It was made for crystals. Molecule code: its orbital refresh every 20 steps blows up for quinacridone and the dye at 0.01 Å; switched off here (`RUST_DFTB_SHADOW_REFRESH=100000`). Corrected in E41.
- **Weak points of ours.** Polyene, 0.03 Å: 3 steps are worse (0.013) than 1 (0.007). Base pairs 812: 5 steps are worse (0.0089) than 3 (0.0033). Not explained.
- **Limits.** One path per case. The molecule code is made for batches of many replicas; with a batch of 1 its cost per molecule is not at its best.

### E40. Origin of the accuracy floor; fewer orbital-orbital products
- **Test** (`products_test.py`). Floor: 30 learned steps at one fixed geometry, against exact electrons, for other support cut-offs `eps` and pair tolerances `tol`.

| System | eps 1e-4 (used so far) | 1e-5 | 1e-6 | atoms per orbital |
|---|---|---|---|---|
| cyanine, 26 | 0.00009 | 0.00006 | 0.00002 | 12, 14, 17 |
| helicene, 104 | 0.00124 | 0.00015 | 0.00003 | 23, 35, 48 |
| base pairs, 203 | 0.00276 | 0.00033 | 0.00004 | 13, 18, 27 |

- **The floor of the large systems comes from the supports.** The pair tolerance (3e-4 or 3e-5) changes nothing. f32 is not the limit down to 4e-5 eV/Å.
- **Larger supports with one or two electronic steps, smooth path** (mean error [eV/Å], time):

| System, step | eps 1e-4, 1 step | 1e-5, 1 step | 1e-4, 2 steps | 1e-5, 2 steps |
|---|---|---|---|---|
| base pairs 203, 0.01 Å | 0.0033, 4.3 ms | 0.0015, 5.1 ms | 0.0027, 6.4 ms | 0.0008, 7.9 ms |
| base pairs 203, 0.02 Å | 0.0051, 4.3 ms | 0.0032, 5.2 ms | 0.0034, 6.4 ms | 0.0018, 8.0 ms |
| ribbon 187, 0.02 Å | 0.0087, 6.5 ms | 0.0042, 8.6 ms | 0.0055, 10.5 ms | 0.0015, 14.1 ms |
| helicene 104, 0.02 Å | 0.0040, 3.0 ms | 0.0038, 3.6 ms | 0.0017, 4.5 ms | 0.0009, 5.5 ms |

  For the base pairs and the ribbon, larger supports with ONE step are more accurate than small supports with TWO, and cheaper. Not for helicene.
- **Products.** One geometry with one step uses 14: 4 inverse at the start, 4 residuals, 6 before the forces. One Newton iteration instead of two before the forces: 5–10 % faster, no loss on smooth paths, up to 30 % more error after jumps of 0.1–0.2 Å (peptide 0.128 → 0.165). First-order formula in the first residual, or one iteration at the start as well: errors grow, together up to 3× on cyanine. **Defaults not changed**; `nzf = 1` is safe when the five-frame history is used.
- **Limits.** One path per case, 6–12 geometries; eps 1e-5 not run at 800 atoms.

### E41. Refresh of the molecule shadow code corrected; where both methods spend their time
- **Bug.** `shadow_refresh` (`gpu_shadow.cl`) rotates the orbital history by Q = 1 + K + K²/2 and cleans Q with Newton-Schulz passes, which converge only for |K| < 1.68. Measured |K|: quinacridone 2.22 and dye 2.25 (blew up at once), polyene 1.69 (failed 5 geometries later), guanine-cytosine up to 1.49 (passed), alkane 0.92.
- **Correction.** |K| is bounded by the largest row sum of |KᵀK| and shortened to at most 1; three passes instead of two. The four failing runs now pass 62 geometries (three refreshes). `gpu_md_gc_products`, `gpu_md_formic_products`, `gpu_md_formic_long`, `gpu_droplet_512`, `gpu_droplet_512_long` pass. Not tested: long MD of the conjugated molecules.
- **Shadow, crystal code, 2 inner steps, one geometry:**

| | 203 atoms | 788 atoms |
|---|---|---|
| total | 5.3 ms with profiling (4.4 without) | 64 ms |
| dense O(N³) products: CᵀHC and CᵀSC; HC - SC L; C M and C L | 45 % | 71 % |

- **Localized, 1 learned step:** guanine-cytosine 1.0 ms, 78 kernel launches, 99 % of the orbital pairs present, so nothing is sparse. 203 atoms: 4.1 ms, `os_multiply` 29 %. 788 atoms: 32 ms, `os_multiply` 34 %, `os_apply` 12 %.
- **Batches.** The molecule shadow code runs 128 guanine-cytosine pairs in 5.4 ms (0.042 ms each) and 512 formic dimers in 2.3 ms. Our code has no batches: 1 ms for one pair. For many small molecules the shadow method wins by far.
- **Meaning.** The gain at 800 atoms comes from LOCALIZATION, which removes the O(N³) products. The network makes the single local step accurate (3–15× against 14 numbers); it is not what makes the method fast.

### E42. No inverse overlap: orbitals only push each other apart (user's proposal)
- **Method** (`LMO.pauli = 3`, `pre = 1`, `push = (1, 0)`). R = 1 - O. Z = O⁻¹ is replaced by 1 + R; Z A Z by A + R A + A R (one product), in the first residual (charge prediction) by A + R∘(e_i + e_j) (no product). Overlap is removed by a push C += ½ C R in every step, and once more right after the atoms move. 14 orbital-orbital products become 2, 78 launches become 64.
- **What does not work.** (1) Z A Z ≈ A, the functional Tr[(2 - O) A] of Mauri/Galli and Ordejón: NaN. (2) The formula without any product in all residuals: with overlaps of 0.004 its error (0.026) is as large as the residual (0.029); overlaps grow 3–6× per step. (3) Without the push after the move: fails after jumps of 0.1 Å, for the dye also at 0.02 Å with one step.
- **Still weak:** jumps of 0.2 Å with 2–3 electronic steps blow up; dye 0.1 Å with 3 steps 0.051 instead of 0.014. The full push costs accuracy with small supports (ribbon 788, eps 1e-4: 0.017 instead of 0.005), not with eps 1e-5.
- **Stability, smooth path 0.02 Å, one step, 400 geometries, force error at geometry 399 [eV/Å]:**

| | no inverse | inverse, old push (0.3 beyond 0.1) |
|---|---|---|
| dye | 0.0040 | NaN before 200 |
| guanine-cytosine | 0.0050 | 0.0059 |
| peptide | 0.0020 | NaN before 200 |
| alkane | 0.0011 | NaN before 399 |
| base pairs 203, eps 1e-5 | 0.0510 (0.0037 at 300, so it may be starting to fail) | NaN before 100 |

  **The version of E35–E40 is therefore not reliable with one step on long paths**; its tables hold for 12–32 geometries.
- **Against the shadow code (E39 paths, 0.02 Å, one step):**

| System | shadow, best | no inverse |
|---|---|---|
| guanine-cytosine 29 | 0.0092, 0.61 ms | 0.0073, 0.92 ms |
| alkane 62 | 0.0010, 0.78 ms | 0.0025, 1.09 ms |
| helicene 104 | 0.0016, 1.57 ms | 0.0026, 3.1 ms (eps 1e-5) |
| base pairs 203 | 0.0086, 4.8 ms | 0.0036, 4.2 ms (eps 1e-5) |
| ribbon 788 | 0.0163, 65 ms | 0.0048, 36 ms (1e-5); 0.0171, 25 ms (1e-4) |
| base pairs 812 | failed | 0.0072, 12.4 ms (1e-4) |

- The network was trained WITH the inverse. Retraining without it was not tried.

### E44. Two merged products with extrapolated charges; which density formula?
- **Question (user).** Why 7 products with H or S when the shadow code needs 3 (H and S together)? Because the shadow code knows its charges before it touches the orbitals. We computed the charges from C, so S C had to come first, and H C was repeated for the charge prediction and again for the forces.
- **Method** (`LMO2`). Charges extrapolated with the five weights of the orbitals; the history takes q* = n + 0.6 (q - n). H C and S C in one kernel (`ol_apply2`), A and R in one (`ol_project2`). No charge prediction. For the forces a change dv of the potential enters exactly through S C: CᵀH'C = CᵀHC + sym(Cᵀ dv S C) (`ol_project_shift`), no second H C. One extra S C for the push after the move. 2 merged products + 1 with S only; 45 launches instead of 64.
- **Smooth path 0.02 Å, one step** (E39 paths; shadow from E39):

| System | shadow, best | E42 | E44 |
|---|---|---|---|
| guanine-cytosine 29 | 0.0092, 0.61 ms | 0.0073, 0.92 ms | 0.0088, 0.73 ms |
| helicene 104 (1e-5) | 0.0016, 1.57 ms | 0.0026, 3.05 ms | 0.0026, 2.22 ms |
| base pairs 203 (1e-5) | 0.0086, 4.8 ms | 0.0036, 4.06 ms | 0.0050, 2.97 ms |
| ribbon 788 (1e-5) | 0.0163, 65 ms | 0.0048, 35.9 ms | 0.0047, 27.4 ms |
| base pairs 812 (1e-4) | failed | 0.0072, 12.3 ms | 0.0079, 9.3 ms |

- **What does not work:** without the push after the move (39 launches): NaN for the dye and the base pairs; taking q fully into the history (factor 1.0): NaN.
- **Random jumps, one step:** worse than E42, since charges cannot be extrapolated: dye 0.1 Å 0.091 / 0.060, base pairs 0.1 Å 0.158 / 0.068. Peptide 0.2 Å with two steps fails in both.
- **Long paths, one step:** dye, guanine-cytosine, peptide, alkane, cyanine: 400 geometries without growth (dye 700). **Base pairs 203: overlap grows about 1.4× per geometry from about 380 on, NaN at 406**; E42 also had 0.051 at 399. Remedies tried: two steps always (NaN at 258), second step triggered by overlap 0.005 or 0.01 (NaN at 367, 406), no history while overlap > 0.005 (stable for 700, error 0.025). More steps make it worse, so the learned step itself amplifies this mode. The overlap is a warning about 20 geometries ahead.
- **Density for slightly overlapping orbitals** (`density_order.py`, f64, orbitals right after a jump), largest charge error [e]:

| | dye 0.02 Å | dye 0.1 Å | dye 0.2 Å | base pairs 0.1 Å |
|---|---|---|---|---|
| norm of R | 0.018 | 0.045 | 0.084 | 0.037 |
| C Cᵀ | 3.8e-3 | 1.9e-2 | 3.6e-2 | 1.7e-2 |
| push C, then C Cᵀ | 3.4e-4 | 2.3e-3 | 7.7e-3 | 2.0e-3 |
| C (2 - O) Cᵀ | 4.5e-4 | 3.1e-3 | 1.0e-2 | 2.7e-3 |
| C (1 + R + R²) Cᵀ | 5e-7 | 4e-5 | 3e-4 | 2e-5 |
| push C, then (2 - O) | 6e-8 | 2.5e-6 | 3e-5 | 1.4e-6 |

  C (1 + R/2)² Cᵀ = C (1 + R + R²/4) Cᵀ, exact is 1 + R + R² + ...: errors ¾ R² (push) and R² (2 - O). **Same order, push slightly better** (the user was right to doubt). 2 - O is cheaper, since it needs no new S C. Both together: error of fourth order; this is what E42 and E44 do.

### E45. Training along paths; why long runs fail
- **Setup** (`train_path.py`). The complete flow of E44 in PyTorch f32, checked against OpenCL (`check`: charges differ by at most 6e-4 e over 20 geometries). Every batch carries its orbitals, history and charges along a path of 40 geometries; gradients through the last 4. Exact references once, kept in `debug/omm_local/npy/paths_*.pt`. Start: the old network. 3-8 minutes per training.
- **Floor:** supports alone give density errors (root, per atom) of 0.0005-0.0007 (1e-4) and 0.0001 (1e-5); the old network has 0.0008 and 0.0004. At 1e-4 little is left to learn.
- **What grows** (`growth_mode.py`: complete map linearized with the atoms at rest). Charges have no part in it. Two mechanisms:
  1. *Overshoot at far tails.* One orbital on one atom where its weight is 1e-5 or less: the step multiplies the error by about -1.1. The five-frame history makes 1.5 per geometry of it (-0.9: 0.92, stable; -1.0: 1.29). The old training molecules have 12 atoms on average and the supports cover nearly all of them, so the network hardly ever saw the end of a support.
  2. *Slow drift inside the occupied space* (1.004-1.011 per geometry). Orbitals mix among themselves until their tails reach the ends of the supports.
- **Remedy for 2: weak pull to the start orbitals turned with the atoms**, C += 0.01 (Cref - C) (`ol_pull`, `LMO.pull`), no product with H or S. 0.1 is too strong (error 3x), 0.03 worse than 0.01 for the base pairs.
- **Trainings.** A: loss only. G: + penalty on overshoot (largest |dX|/|U| per orbital by power iteration, checked by finite differences, 3e-4). H: + stacked pairs. L: + molecules of 30-50 atoms. Mp: as L with the pull in the flow and a weaker penalty.

Mean force error [eV/Å] of 9 geometries, eps 1e-5, 0.02 Å per geometry, ONE electronic step, molecules never trained on (`net_test.py`):

| | dye | G-C | peptide | cyanine | alkane | helicene 104 | base pairs 203 |
|---|---|---|---|---|---|---|---|
| old, no pull, 400 (helicene 200, base pairs 440) | fails 230 | 0.0056 | 0.0056 | 0.0036 | 0.0007 | 0.0027 | fails 410 |
| L, no pull, 400 (base pairs 700) | 0.0071 | 0.0061 | 0.0043 | 0.0072 | 0.0007 | fails 105 | fails 250 |
| **old + pull, 1000** | 0.0043 | 0.0064 | 0.0055 | 0.0031 | 0.0006 | 0.0059 | 0.0050 |
| A + pull, 1000 | 0.0111 | 0.0061 | 0.0048 | 0.0027 | 0.0008 | fails 40 | fails 20 |
| L + pull, 1000 | 0.0057 | 0.0066 | 0.0046 | 0.0052 | 0.0008 | fails 530 | 0.0056 |
| **Mp + pull, 1000** | 0.0056 | 0.0060 | 0.0043 | 0.0043 | 0.0008 | 0.0031 | 0.0050 |

- **The pull is the gain, not the training.** Mp and the old network are equally accurate on average (geometric mean ratio 0.99).
- **Steady deformation, 1 Å away from the start in 400 geometries** (`away`, harsh: bonds up to 10-20 % shorter; gaps stay open). Old + pull: dye fails at 160, G-C at 360, base pairs at 340; peptide, cyanine, helicene fine. Mp + pull: dye fails at 270, base pairs at 350; G-C (0.0074) and helicene (0.0034) fine; peptide and cyanine not run. Slightly more robust.
- **Random jumps of 0.1 Å (dye):** Mp 0.110, old 0.084. Worse.
- **Rejected:** shorter step everywhere (0.9: twice the error and still failures; 0.8: 3-5x); damping of steps that reverse (`damp`, off): shortens correct steps, failures stay.
- **Open:** renewal of the start orbitals when the atoms are far from the start; accuracy at jumps.

### E46. Shorter step on orbital tails, predicted charges after jumps (fourth review)
- **Origin.** [Fourth review](Review_4_Astra.md) (2026-12-26). Its tests ran on a CPU in PyTorch; here everything is repeated in OpenCL, with its two constants unchanged.
- **Tails** (`ol_apply`, `LMO.tail = 0.35`). The learned step of an orbital on an atom is multiplied by `1 - 0.35 * 1e-4 / (1e-4 + t)`, t = sum of C² of the orbital on that atom. The pushes keep full strength. This acts on mechanism 1 of E45: at t = 1e-5 a factor -1.1 becomes about -0.43. No new product, no measurable time.
- **Steady deformation of 1 Å in 400 geometries** (`net_test.py ... away`, eps 1e-5), runs that survive:

| | dye | G-C | peptide | cyanine | alkane | helicene | base pairs 203 | total |
|---|---|---|---|---|---|---|---|---|
| pull only (E45) | 3/4 | 2/4 | 4/4 | 4/4 | 4/4 | 3/3 | 1/3 | 21/26 |
| tails only | 2/4 | 4/4 | 4/4 | 4/4 | 2/4 | - | - | 16/20 |
| **pull + tails** | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 3/3 | 3/3 | **26/26** |

  (E48: other helicene paths still fail, through the charges.) Both are needed: they act on different mechanisms. Mean errors: base pairs 0.0049-0.0055 (pull only 0.0080-0.0147), helicene 0.0036 instead of 0.0177 in the direction that was bad before, but 0.0030-0.0032 instead of 0.0025-0.0027 (20 % worse) in the two others; dye 0.0039-0.0066. The small molecules change by at most 15 % either way.
- **Smooth path, 1000 geometries:** 7 of 7 stable. Helicene 0.0028 instead of 0.0059, others equal within 0.0002.
- **Cost in accuracy:** ribbon 788, 24 geometries from the start: 0.0060 (neither), 0.0070 (pull), 0.0067 (tails), 0.0077 (both).
- **Jumps** (`LMO2.jump`). If the five frames do not predict the new positions, the last charges are a bad guess. Then the step of E42 is used: charges from the orbitals, change predicted by the 14 numbers. One step after random jumps of 0.1 Å, mean error, eps 1e-5:

| | dye | G-C | peptide | base pairs 203 | helicene |
|---|---|---|---|---|---|
| last charges | 0.090 | 0.182 | 0.112 | 0.135 | 0.050 |
| **predicted charges** | 0.066 | 0.071 | 0.036 | 0.062 | 0.050 |
| exact charges (review, PyTorch) | 0.066 | 0.071 | 0.037 | - | - |

  **The existing prediction is as good as exact charges**, so a learned charge predictor has nothing left to gain here. What remains is the error of the orbitals.
- **Single jumps in a smooth path** (`net_test.py ... jumps`, 0.1 Å; base pairs 0.05 Å): error at the jump 1.5-3× smaller for dye, G-C, peptide, cyanine and base pairs, unchanged for helicene; after 8 geometries back at 0.005-0.009.
- **Not adopted:** averaging the history after jumps (review: 22-26 % better). Our rough path scatters around ONE geometry, so the average is a good guess by construction. A relaxation does not return.
- **Time** (`two_products.py`, 0.02 Å smooth): 203 atoms 3.01 ms (E44: 2.96), 788 atoms 27.4 (27.2). At a jump 203 atoms need 4.2 ms.

### E47. Real relaxations with one electronic step
- **Test** (`relax_cl.py`). L-BFGS without line search on our own forces, moves up to 0.1 Å, eps 1e-5. Start: collective deformation 0.3 Å + noise 0.03 Å. The path is not known in advance: neighbour lists get a skin of 1.6 Å, and the run stops if two atoms come closer by more than that. Supports fixed. Final force checked with exact electrons.

| Molecule, start | limit [eV/Å] | geometries, exact electrons | one step | true final force | largest move [Å] |
|---|---|---|---|---|---|
| cyanine, 1 | 0.02 | 26 | 28 | 0.017 | 0.12 |
| dye, 1 / 2 | 0.03 | 92 / 103 | 89 / 102 | 0.029 / 0.029 | 0.98 / 0.99 |
| guanine-cytosine, 1 / 2 | 0.03 | 34 / 44 | 33 / 44 | 0.023 / 0.028 | 0.15 / 0.22 |
| peptide, 1 / 2 | 0.03 | 117 / 117 | 115 / 116 | 0.026 / 0.025 | 1.26 / 1.30 |
| alkane, 1 / 2 | 0.03 | 113 / 34 | 107 / 34 | 0.027 / 0.028 | 1.18 / 0.25 |
| helicene 104, 1 / 2 | 0.03 | not run | 29 / 45 | 0.027 / 0.028 | 0.15 / 0.23 |

- **One step per geometry needs as many geometries as exact electrons and finds the same minimum**, also when atoms move by 1.3 Å. Total energies differ by at most 0.002 eV. For these molecules pull only (E45) converges as well.
- **Base pairs 203: not converged, and not because of our electrons.** Exact electrons and one step give the same curve over 80 geometries (-8557.600 and -8557.604 eV, force stays at 0.05-0.08): the pairs slide slowly. Pull only fails to follow (own force 0.20 instead of 0.08 after 40 geometries). A run of up to 600 geometries stopped at the skin of 2.5 Å.
- **Replay of the recorded path**, mean force error in the first | second | last third [eV/Å], time per geometry:

| System, largest move | one step | shadow, best |
|---|---|---|
| guanine-cytosine, 0.1 Å | 0.0103, 0.0020, 0.0013; 0.92 ms | 0.108, 0.022, 0.0072; 0.61 ms |
| guanine-cytosine, 0.02 Å | 0.0058, 0.0020, 0.0011; 1.20 ms | 0.028, 0.010, 0.0033; 0.61 ms |
| alkane, 0.02 Å | 0.0007, 0.0002, 0.0002; 1.05 ms | 0.0023, 0.0003, 0.0002; 0.76 ms |
| helicene, 0.02 Å | 0.0049, 0.0014, 0.0012; 2.5 ms | 0.0035, 0.0014, 0.0006; 1.5 ms |
| base pairs 203, 0.1 Å | 0.0071, 0.0026, 0.0026; 4.0 ms | 0.187, 0.034, 0.030; 4.4 ms |
| base pairs 203, 0.02 Å | 0.0052, 0.0027, 0.0031; 4.0 ms | 0.045, 0.010, 0.0091; 4.4 ms |

- **Reading it fairly.** The shadow code extrapolates charges for smooth motion and has no branch for jumps; L-BFGS jumps. With moves of 0.02 Å the difference shrinks, as expected. The crystal code was made for crystals. On the cyanine the molecule code lost its state at the first move of 0.1 Å; helicene is too large for it (302 > 256 orbitals).
- **The skin costs time:** 203 atoms 4.0 ms instead of 3.0. So with a skin of 1.6 Å we are about as fast as shadow there. Smaller skin with rebuilding of lists and supports is the next engineering step.
- **Limits.** 1-2 starts per molecule, starts from exact orbitals (not timed), fixed supports, times scatter by up to 30 % for small molecules (GPU clock). No relaxation at 788 atoms: the exact reference takes too long.

### E48. Lists and supports rebuilt on the way; charges that become unstable at small gaps
- **Question.** Relaxations had to know in advance how close atoms would come (skin 1.6-2.5 Å), and supports were fixed. Can both follow the atoms?
- **Cutoff.** The Slater-Koster tables of mio-1-1 end at 5.33 Å, our lists used 6.6 Å. With 5.35 Å all printed digits of the checks are identical and an atom of the 203-atom stack has 39 neighbours in the lists. A skin of 1.2 Å would thus have been free.
- **Rebuild** (`LMO2.rebuild`, called by `move`). When a pair that is not in the lists comes within its cutoff: new lists; an atom enters the support of an orbital if `c = Res / (H_mm - e)` would lower the energy by more than eps, and starts with c; it leaves below eps / 4. Orbitals, history, charges and the reference of the pull are carried over. Groups of four orbitals stay. Runs on the host (numpy), 13-19 ms at 203 atoms, about 0.6 s at 788 atoms (measured with 16 threads, not repeated with 8).
- **Test on known paths** (`rebuild_test.py`: deformation up to 1.5-2 Å and back, 0.02 Å per geometry): 2-5 rebuilds. Error equal to or smaller than with lists that know the whole path (helicene, seed 2, middle of the path 0.0117 instead of 0.0189; base pairs 203 0.0007 instead of 0.0009), because supports grow where needed.
- **A failure that E46 had missed.** Helicene, 1 Å: error 0.14-0.18 eV/Å on 2 of 3 new paths, NaN on some faster ones; the same with old lists. The CHARGES run away first (error 0.0005, 0.004, 0.06, 0.3 e) while the gap falls from 2.6 to 1.4 eV. Slower motion does not help; without five frames or with 2 steps the run is stable. Reason: the history takes n + 0.6 (q - n), too much when a small gap makes the charge response strong.
- **No constant is right.** 0.1-0.5 cure helicene at equal accuracy. But 0.35 makes vibrating paths 1.3-2x worse and one cyanine run fails, as with 0.45.
- **Solution** (`LMO2.adapt = 0.1`). c = correlation of (q - n) at two successive geometries; factor <- factor (1 + 0.1 c), between 0.2 and 0.6. Alternating sign lowers it. Helicene, 3 of 3 paths: worst error 0.0076. All others as before (6 smooth paths of 1000 geometries, 8 deformations); there the factor stays at 0.52-0.60.
- **Failed:** letting the factor rise to 0.7 or 0.8. Peptide 10-25 % better, but base pairs 203 0.0066 or 0.0120 instead of 0.0050.
- **Relaxations** (`relax_cl.py`, skin 0.4 Å):

| System | geometries | true final force | largest move | rebuilds |
|---|---|---|---|---|
| dye / peptide / alkane / guanine-cytosine | 88 / 115 / 107 / 33 (as in E47) | 0.025-0.028 | 0.97 / 1.25 / 1.18 / 0.15 Å | 3 / 3 / 3 / 0 |
| **base pairs 203**, limit 0.03 | **536, converged** | 0.0295 | **4.8 Å** | 15 (0.23 s in total) |
| **ribbon 788**, limit 0.05 | **39, converged** | 0.041 | 0.35 Å | 0 |

- **Time.** Base pairs 203: 3.0 ms per smooth geometry, 4.5 ms per jump; a third of the first 150 geometries are jumps, 3.9 ms on average. Shadow 4.5 ms on the first 40 geometries of the path, error 0.187, 0.032, 0.029 against ours 0.0071, 0.0024, 0.0023. Ribbon 788: 25.7 ms, about 1 s for the relaxation without the start.
- **Limits.** No comparison with exact electrons for the two large relaxations except the final force. Start orbitals still from a diagonalization, not timed. 1 start each. Rebuild is not yet on the GPU. The rule for the charge factor reads charges back to the host.

### E49. Start from scratch: Lewis orbitals, no diagonalization
- **Question.** So far every run started from exact orbitals of a full diagonalization. Can the method start from a cheap guess?
- **Guess.** Lewis orbitals (bond, pi bond, lone pair; each on 1-2 atoms), only normalized. They overlap strongly (eigenvalues 0.9-4.8), but every occupied direction is covered to 0.78-0.98 in molecules and 0.5 in ribbons (one Kekulé structure).
- **Method** (`LMO2(start='lewis')`, `cold_start`). 6 pushes make the orbitals orthogonal. Then 10 steps at the fixed geometry; before steps 1, 2, 3, 5, 8 the supports grow from the residual (rebuild of E48); 3 pushes before every step; steps 1-3 with the 14 numbers, then the network, once the largest residual block is below 1.5 eV. At the end supports are cut to eps and orbitals are regrouped.
- **Force error after every step** [eV/Å], start geometry of `relax_cl.py`, seed 1, eps 1e-5 (`start_test.py`):

| System | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| base pairs 203, 14 numbers | 2.94 | 2.35 | 1.40 | 0.67 | 0.30 | 0.059 | 0.023 | 0.011 | 0.007 | 0.003 |
| base pairs 203, network | 2.94 | 2.35 | 1.40 | 0.27 | 0.075 | 0.016 | 0.006 | 0.002 | 0.001 | 0.000 |
| base pairs 812, 14 numbers | 3.24 | 2.91 | 2.22 | 2.62 | 1.19 | 0.46 | 0.12 | 0.062 | 0.031 | 0.012 |
| base pairs 812, network | 3.24 | 2.91 | 2.22 | 0.64 | 0.20 | 0.053 | 0.018 | 0.004 | 0.001 | 0.000 |
| ribbon 788, 14 numbers | 5.36 | 3.87 | 2.64 | 1.24 | 0.87 | 0.48 | 0.22 | 0.17 | 0.13 | 0.045 |
| ribbon 788, network | 5.39 | 3.90 | 2.66 | 1.12 | 0.52 | 0.12 | 0.056 | 0.034 | 0.023 | 0.014 |
- **Time.** Our self-consistent diagonalization runs on the CPU (LAPACK, 8 threads, f64, tolerance 1e-7 e), so this is not a comparison with the best diagonalization:

| | 203 | 406 | 788 (ribbon) | 812 |
|---|---|---|---|---|
| diagonalization until self-consistent [s] | 1.8-2.0 | 5.5 | 28 | 24-28 |
| cold start, 10 steps [s] | 0.15-0.24 | 0.51 | 1.3-1.5 | 1.2-1.3 |
| of it lists and supports on the host (numpy) | 0.13 | 0.37 | 1.05 | 1.0 |
| everything, with construction of the object | 0.39 | 0.82 | 2.1 | 2.0 |

- **All 159 molecules of the training file**, deformed by 0.3 and 0.6 Å: 158 converge, median error 0.0002-0.0003, largest 0.0029 at 0.3 Å; at 0.6 Å one above 0.01 (c1nnco1, 0.071: its Lewis structure misses one occupied direction, coverage 0.01). CO2 has an EMPTY Lewis orbital in our file; this now stops with an error. The network knows these molecules, but only from starts near the solution.
- **Relaxation from the Lewis start** (`START=lewis relax_cl.py`), geometries against the start from exact orbitals: guanine-cytosine 33, 44 (33, 44); helicene 29, 45 (29, 45); alkane 100, 34 (107, 34); cyanine 19, 28 (24, 25); dye 84, 102 (88, 100); peptide 115, 116 (115, 116); **ribbon 788: 39 (39), 1.5 s start + about 0.8 s relaxation**. All true final forces at or below the limit. Base pairs 203: 269 (536) geometries, but it stopped 0.7 eV higher: on this flat surface the force limit is met at several places, an earlier version of the start needed 561 and ended 0.03 eV from the run with exact start.
- **Failures on the way.** (1) Charges computed before the first pushes: garbage, everything explodes. (2) Charges not updated while supports grow: the error stays at 0.5-1.3. (3) One push per step: ribbons lose orthogonality and explode; three cure it. (4) Network from step 3 with one push: base pairs and ribbons fail. (5) Charges from before the last step when the network takes over: harmless up to 406 atoms, 812 fail.
- **What the network is worth here.** It reaches 0.01 typically one to four steps earlier than the 14 numbers; both converge. It has never seen such starts in training.
- **Limits.** Lewis orbitals need a bond structure (from OpenBabel or our own rules): neutral closed-shell molecules only. The construction in Python still uses dense matrices, so the scaling is not yet linear.

### E50. Network trained on cold starts; first part of the Rust port

Question: can a network of the same size, with the same inputs and outputs, work from the first step of a cold start? The network of E49 was trained near the solution and is only usable from about step 4.

Training: `train_cold.py`, the flow of the cold start (pushes, growing supports, charges, mixing) in PyTorch, 175 molecules deformed by up to 0.5 Å, loss = density and charge error after every step, gradients through 3 steps, 3 minutes. Samples that get worse go on from a step with the 14 numbers. The PyTorch flow follows OpenCL (`train_cold.py check`), but not digit by digit: force errors differ by up to a factor 2 in steps 4 - 8.

Force error [eV/Å], start displaced by 0.3 Å, OpenCL. E49 network from step 4 / cold-start weights from step 1:

| System | after 3 steps | after 5 steps | after 6 steps |
|---|---|---|---|
| test_dye | 1.115 / 0.056 | 0.058 / 0.004 | 0.009 / 0.002 |
| helicene | 1.031 / 0.066 | 0.042 / 0.011 | 0.008 / 0.006 |
| GC_stack7 (203 atoms) | 1.394 / 0.070 | 0.074 / 0.004 | 0.017 / 0.002 |
| GC_stack28 (812) | 2.214 / 0.134 | 0.198 / 0.007 | 0.065 / 0.002 |
| ribbon6_800 (788) | 2.614 / 0.675 | 0.494 / 0.105 | 0.121 / 0.056 |
| ribbon8_N | 2.378 / 0.595 | 0.484 / 0.176 | 0.207 / 0.134 |

- All molecules of `molecules.npz` (most of them are training molecules), 6 steps: 0.3 Å median 0.0005, 90 % below 0.0018, largest 0.050; c1nnco1 fails (known wrong Lewis structure; it converged in E49). 0.6 Å: median 0.001, 90 % below 0.0053, two above 0.05 (c1nnco1 0.31, c1ccc2cccc2cc1 0.098). CO2 is excluded as before.
- One network for cold starts AND paths (40 % of the batches are paths) is worse at cold starts: used from step 1 it fails for 5 of 24 samples of unseen molecules, the specialist for none. On paths it is about as good as the present network. Therefore two sets of weights with the same kernels: cold start, then the present network.
- Stop: at least 5 steps, then when the largest residual block is below 0.02 eV. Gives 6 steps for the stacks and 7 for the 788-atom ribbon.
- Time of the complete cold start, 10 steps (E49) / with stop: 0.22 / 0.18 s (203 atoms), 1.41 / 1.07 s (788), 1.17 / 1.04 s (812). The gain is small because 55 - 72 % is spent on lists and supports in numpy.
- Use: `LMO_COLD=cold_only.pt`; without it the flow of E49. Weights in `debug/omm_local/npy/`, not in git.

Rust: `Rust_Engine_Design.md` (plan) and `lmo_topology.rs` (lists, supports, index arrays; no tables atom x atom in the host work). All 28 index arrays are identical to numpy for test_dye, helicene, GC_stack7, ribbon6_187, ribbon6_800. Time at 788 atoms: lists 2.3 - 2.6 ms, supports 7 - 13 ms with 4 - 8 threads; numpy 121 ms for the same rebuild (this includes its uploads). Not ported yet: weights, buffers, kernels, cold start, geometries.

Commands: `train_cold.py 3.2 only mix=0 P=60`; `train_cold.py check test_dye`; `export_lmo.py <molecule>`, then in `rust_dftb`: `LMO_EXPORT=<dir>[,<dir>] cargo test --release --lib lmo_topology -- --include-ignored --nocapture`.

### E51. The method as a Rust engine

`lmo_engine.rs` (engine), `lmo_topology.rs` (lists, supports), `core/lbfgs.rs`, program `lmo_relax` (xyz in, relaxed xyz out). Same kernels as Python plus five small ones: new supports are decided on the host from one float8 per block, orbitals and history stay on the device.

Relaxations from Lewis orbitals, start displaced by 0.3 Å, one electronic step per geometry, L-BFGS; true force = f64 diagonalization at the final geometry:

| System | atoms | cold start | geometries | relaxation | largest force, engine | true |
|---|---|---|---|---|---|---|
| test_dye | 36 | 11 ms | 89 | 120 ms | 0.0268 | 0.0270 |
| helicene | 104 | 34 ms | 29 | 120 ms | 0.0271 | 0.0271 |
| ribbon6_800 | 788 | 279 ms | 39 | 888 ms | 0.0394 | 0.0420 |

Limits 0.03, 0.03 and 0.05 eV/Å. Not in the times: tables, program and buffers, about 0.1 s (1.3 - 1.6 s the first time the kernels are compiled for a new number of neighbours; the driver keeps them afterwards).

Rust against `lmo_cl.py`, same paths, same weights:

- Mean force error on the path: helicene 0.0095 / 0.0097, GC_stack7 0.0056 / 0.0056, ribbon6_187 0.0079 / 0.0080 eV/Å (Rust / Python). At 788 - 812 atoms the forces differ by 0.0009 - 0.0012 on average.
- Cold start: 43 / 105 ms (104 atoms), 61 / 174 (203), 229 / 1004 (812), 326 / 1077 (788), measured with the first growth schedule; engine construction with it 0.2 - 0.5 s against 0.2 - 1.9 s.
- Geometry with new lists: 6.6 - 8.3 ms against 18 - 22 ms (104 - 203 atoms).
- Smooth and jump geometries: the kernels are the same, so is the time within the scatter of the GPU clock (up to 30 %). The host needs 0.15 ms per geometry (45 launches, 63 with a jump step), one write, one synchronization; nothing is created unless lists are rebuilt (asserted in the test).

Found on the way:

- Growth of supports in step 1 of the cold start: `lmo_cl.py` never did it, because H is still zero there and the residual vanishes. Done properly it makes the stacks worse: 14561 instead of 10757 blocks at 812 atoms, 17.4 instead of 12.2 ms per smooth geometry, same accuracy. The raw Lewis residual spreads the orbitals and they stay spread. Default in Rust: growth in steps 2, 3, 5, 8.
- `regroup()` in `lmo_cl.py` read orbital energies from A in the order of the old pairs; corrected (it only entered the energy denominators of the trimming).
- `isfinite` is removed by `-cl-fast-relaxed-math`; the cold start tests the bits instead.
- Work-groups of 64, 32, 16 make no difference, 8 is slower.
- CO2 fails with an error in step 2 of the cold start (degenerate Lewis pi orbitals, as in Python). Sulfur and open shells are refused.

Not tested in Rust: long paths (1000 geometries), all molecules of `molecules.npz`, relaxation of the 203-atom stack (536 geometries in E48), comparison with the shadow code on the same paths.

Commands: `export_lmo.py params`; `export_lmo.py path <molecule>`; `SK_DIR=<mio-1-1> LMO_EXPORT=<dir> cargo test --release --lib follows_a_path -- --include-ignored --nocapture` (`LMO_PROFILE=<geometry>`: time of every launch); `lmo_relax in.xyz lmo_params.bin <mio-1-1> out=out.xyz ftol=0.03`.

### E52. Pilot: hydrogenated silicon nanocrystals with defects

Question: does the learned step work for Si/H in principle? PyTorch only (`gen_sih.mjs`, `train_sih.py`), tables pbc-0-3 (s, p on Si). Same network and flow; own weights, Si in the slot of C, silicon lengths (bonds 2.8 Å, bond tensor 3.6 Å, pair network 5.5 Å).

Crystals: 78, 20 - 139 atoms, gaps 2.0 - 6.0 eV. From the FireCore generator: spheres, facets, rings of 5 and 7 (SiH2 removed / inserted), dimers, silyl. Made here: vacancy with 4 H, vacancy with two new Si-Si bonds, bond switch (rings of 5 and 7 inside). Training 51 crystals up to 86 atoms, 4 minutes; test 8 held-out small ones and crystals above 95 atoms (none in the training). Start of each path: exact localized orbitals, 23 geometries.

Electronic force error [eV/Å], one step per geometry, charge factor 0.4, mean over the geometries shown by `test`, range over the paths:

| | six numbers | network |
|---|---|---|
| small, smooth steps 0.01 - 0.04 Å | 0.001 - 0.004 | 0.001 - 0.003 |
| 97 - 121 atoms, smooth steps 0.015 - 0.035 Å (5 paths) | 0.002 - 0.007 | 0.001 - 0.004 |
| 118 atoms, rough steps 0.1 Å (1 path) | 0.017 - 0.022 | 0.013 - 0.014 |

- **Charge factor.** With the fixed 0.6 of `train_path.py` the charges of crystals above 95 atoms diverge slowly (network: errors up to 0.44 after 23 geometries; six numbers: starts to grow), small crystals do not. 0.4 is stable, 0.25 and 0.15 are less accurate. The step at fixed charges was not the cause (overshoot 1.4 in small and large crystals). Probably the strong screening of silicon; larger crystals may need still less. `LMO2` and the Rust engine lower the factor themselves (0.2 - 0.6), not tried here.
- **Supports are the weak point.** Large crystals (124 atoms on average):

| threshold | atoms per orbital | force error, network, smooth |
|---|---|---|
| 1e-5 | 60 | 0.001 - 0.004 |
| 1e-4 | 30 | 0.007 - 0.013 |
| 1e-3 | 14 | 0.024 - 0.036 |

  The network was trained at 1e-5 only. With shorter supports the truncation dominates and the network gains little; on the rough path it is then worse than the six numbers.
- Gain of the network over the six numbers is about 1.5 x. 4 minutes of training were not better than 1.5 minutes.
- Overshoot of the final network on large crystals is up to 1.92; above about 1.7 the five-frame history can become unstable (E45). 23 geometries went well, long paths are not tested. The penalty in the training sees only small crystals.

Not tested: cold start from bond orbitals, relaxations, OpenCL / Rust (kernels contain the lengths of carbon), speed, crystals above 139 atoms, dangling bonds (open shell).

### E53. Is a night of training worth it? Short tests for Si on the RTX 3090

**Answer: no, not with the present loss and data.** At 30 atoms per orbital the training is finished after about 500 iterations (40 s).

- **Pilot repeated** (PyTorch 2.10, new computer): 78 crystals, force errors as in E52. Rough path 0.011 - 0.013 (network), 0.022 - 0.029 (six numbers, charge factor 0.4).
- **Limits** (`floors` in `train_sih.py`). *cut*: exact localized orbitals cut to the support. *rest*: the same after 40 steps at fixed geometry without pull. Not strict bounds: errors can cancel, and the resting point depends a little on the numbers used (0.0105 with `six`, 0.0113 with `q_six`).
- **Training at eps 1e-4** (30 of 124 atoms per orbital in large crystals). `q_short` 1500 iterations, `q_long` 5000, `q_rough` 5000 with 8 more batches of rough paths (10 of 20 instead of 2 of 12), `q_six` six numbers on the same data as `q_rough`. `pilot` and `six` were trained at 1e-5.

Force error [eV/Å], crystals of 97 - 139 atoms, eps 1e-4, geometric mean / worst:

| | smooth, 5 paths | rough, 6 new paths (0.05 - 0.11 Å) |
|---|---|---|
| cut | 0.0154 / 0.0243 | 0.0084 / 0.0128 |
| rest | 0.0113 / 0.0164 | 0.0076 / 0.0103 |
| six numbers, trained at 1e-5 | 0.0111 / 0.0169 | 0.0177 / 0.0283 |
| six numbers, `q_six` | 0.0129 / 0.0188 | 0.0237 / 0.0368 |
| **network, trained at 1e-5 (`pilot`)** | **0.0091 / 0.0132** | **0.0152 / 0.0229** |
| `q_short` | 0.0101 / 0.0157 | 0.0163 / 0.0236 |
| `q_long` | 0.0101 / 0.0159 | 0.0186 / 0.0271 |
| `q_rough` | 0.0112 / 0.0179 | 0.0224 / 0.0340 |

- Smooth steps: at the limit of the supports. Only other supports or a correction for the cut tails can help.
- Rough steps: twice the limit, but training at 1e-4 makes the forces WORSE, longer training and more rough data even more so. The density error in the loss does not change (0.0089, 0.0089, 0.0091).
- Probable reason (not tested): the loss compares with the exact density, which the short supports cannot reach. The constant part from the cut tails hides the error of the step, and the training trades forces for density. To test: compare with the resting state inside the same supports, or add forces to the loss (S14 in `IDEAS.md`).
- Speed: one training 73 ms per iteration (GTX 1650: 68), two at once 77 ms each. The time goes into Python and launches, not into the GPU. Two parallel runs therefore give almost twice the work; about 1.5 GB of main memory each. Three or more not tried.
- Limits: one seed, one width, 6 rough and 5 smooth test paths, another program was using the GPU during part of the work.

Commands (`SK_DIR` = pbc-0-3): `train_sih.py cut 1e-4`; `train_sih.py rough 1e-4`; `REFS=refs_1e-04.pt train_sih.py train 0 q_long it=5000` (`q_short` it=1500); `REFS=refs_1e-04_r.pt train_sih.py train 0 q_rough it=5000`, `... train 0 q_six base=1 a=0.01 it=1500`; `REFS=refs_1e-04.pt PARTS="small big rough" train_sih.py test q_six six pilot q_short q_long q_rough`.

### E54. One kernel for mio, 3ob and GFN2 (2026-12-27, RTX 3090)
- **Setup** (`molecules_rich.py`, `train_multi.py`). 445 training molecules (3-83 atoms), 44 unseen test molecules (26-122 atoms). One sign convention (3ob has s of C, N, O with the opposite sign), one energy zero per method (GFN2 +4.49 eV). GFN2 at fixed converged H. Loss: density + energy + force (the kernel trained on mio only: density + force). One seed each.
- **Large steps, eps 1e-5, unseen molecules, geometric mean:**

| Kernel, trained on | mio force [eV/Å] | 3ob force | GFN2 energy [meV/atom] |
|---|---|---|---|
| 14 numbers, all three | 0.100 | 0.084 | 0.25 |
| mio | **0.022** | 0.035 | 0.14 |
| GFN2 | 0.143, 3 paths failed | 0.101 | **0.067** |
| mio + GFN2 (3ob NOT seen) | 0.030 | **0.027** | 0.083 |
| mio + 3ob + GFN2 | 0.041 | **0.025** | 0.095 |
| mio + 3ob + GFN2, no element, no distance | 0.057 | 0.047 | 0.18 |
| many steps at a fixed geometry | 0.0014 | 0.0013 | 0.033 |

- **Results.** (1) Transfer to the unseen 3ob works after training on mio + GFN2; 3ob is close to mio. (2) Training on GFN2 only does not transfer to mio. (3) H and S without element and distance are clearly worse. (4) The force in the loss halves the force error on large steps (0.040 -> 0.022, mio). (5) Large steps are 15-30x above the limit; saturation experiment in the night 2026-12-27.
- Commands: `train_multi.py train b_mix mio,gfn2 it=4000 E=1 F=1`; `train b_all mio,3ob,gfn2 it=6000 E=1 F=1`; `free=1` for the kernel without element and distance; `train_multi.py test mio b_all b_mix ...`.

### E55. Small supports completed by one correction outside (2026-12-27)
- **Question (user).** Can the error of short orbitals be compensated, and can they be related to the true ones? **Yes:** the residual is also known on atoms OUTSIDE the support; to first order the missing tail is - M Res there.
- **Method** (`tails` in `train_multi.py`). After the normal step one correction in the shell of atoms within 3 Å of the support (1.66x more blocks) and one push, used for density, energy and forces only. The carried orbitals stay short: no fill-in.
- **mio, eps 1e-4, unseen molecules, energy [meV/atom] / force [eV/Å]:**

| | small steps, one step | large steps, one step | converged in the small support |
|---|---|---|---|
| short orbitals | 0.316 / 0.0100 | 0.475 / 0.0274 | 0.265 / 0.0070 |
| + shell of 3 Å, 14 numbers | 0.075 / 0.0069 | 0.199 / 0.0244 | 0.059 / 0.0049 |
| + all atoms, 14 numbers | 0.057 / 0.0067 | 0.172 / 0.0242 | 0.043 / 0.0047 |

- The kernel was not trained for this; the 14 numbers do as well. For large steps the error of the step dominates, not the support.
- **Not measured:** the time in the OpenCL engine; density and projections grow with the shell. Training with `tail=1` in the night 2026-12-27.

### E56. Saturation: more training or a bigger model? (night 2026-12-27/28)
- **Setup.** mio only, loss density + force, no tails in training. 16 unseen paths per column; the last column uses 42 training paths (every 4th batch). Force error [eV/Å], geometric mean, one step per geometry:

| Width, iterations | large steps, 1e-5 | small steps, 1e-5 | large steps, 1e-4 | TRAINING paths, large, 1e-4 |
|---|---|---|---|---|
| 32, 800 | 0.0271 | 0.0038 | 0.0342 | 0.0258 |
| 32, 2500 | 0.0219 | 0.0035 | 0.0287 | 0.0215 |
| 32, 2500, second seed | 0.0222 | 0.0035 | 0.0292 | - |
| 32, 8000 | 0.0251 | 0.0032 | 0.0309 | 0.0246 |
| 64, 2500 | 0.0224 | 0.0037 | 0.0294 | 0.0221 |
| 64, 8000 | 0.0243 | 0.0037 | 0.0310 | 0.0235 |
| 128, 2500 | 0.0212 | 0.0034 | 0.0279 | 0.0210 |
| 32, 2500, quarter of the data | 0.0240 | 0.0036 | 0.0309 | 0.0232 |
| converged in the support | 0.0010 | 0.0010 | 0.0060 | 0.0035 |

- **Saturated after about 2500 iterations at width 32.** Longer training does not help large steps even on the training paths, so it is not overfitting. Four times the width gains 3 %. Large steps stay about 20x above the limit.
- **Probable reason (not tested):** what ONE local linear step on one residual can do. Test: two steps, or a kernel with neighbour information.
- Limits: one seed, except the second row pair; the two seeds differ by 1 %.

### E57. Training for the tails, long mixed training, DFT (night 2026-12-27/28)
- **Tails in the loss** (`tail=1`, mio, evaluated with the shell of 3 Å), energy [meV/atom] / force [eV/Å]:

| Trained | small, 1e-4 | large, 1e-4 | small, 1e-5 | large, 1e-5 |
|---|---|---|---|---|
| without tails, 2500 it | 0.072 / 0.0072 | 0.198 / 0.0259 | 0.0098 / 0.0029 | 0.099 / 0.0210 |
| with tails, 2500 it | 0.052 / 0.0064 | 0.167 / 0.0244 | 0.0071 / 0.0026 | 0.091 / 0.0206 |
| with tails, 8000 it | 0.052 / 0.0058 | 0.172 / 0.0241 | 0.0070 / 0.0023 | 0.097 / 0.0206 |

- Without completion at eps 1e-4 the first network has 0.315 / 0.0099 on small steps: short orbitals + trained tails remove 6x of the energy error and 40 % of the force error.
- **One kernel for mio, 3ob, GFN2** (loss density + energy + force), with tails, large steps, eps 1e-5:

| | mio force | 3ob force | GFN2 energy |
|---|---|---|---|
| `b_all`, width 32, 6000 it, trained without tails | 0.041 | 0.025 | 0.055 |
| `n_all_tail`, width 32, 12000 it | 0.039 | 0.021 | 0.047 |
| `n_all_tail_64`, width 64, 16000 it | 0.022 | 0.032 | 0.050 |

- The wider network is better on mio and worse on 3ob: the balance between methods moves, no clear gain. One seed each. On small steps the three are close (mio force 0.0026-0.0029).
- **DFT, never trained on** (6 small molecules, fixed H, energy [meV/atom], eps 1e-5, `b_all` without tails, geometric mean / worst): PBE small steps 0.080 / 1.1, large 0.28 / 3.5; GPAW 0.090 / 1.3 and 0.30 / 3.7. Converged: PBE 0.034 / 0.55 and 0.014 / 0.025. The 12000 iterations did not help here (PBE large 0.30).
- **wB97X is not a valid test yet:** the many-step reference itself fails on some paths (worst 15-70 meV/atom) and one path of `n_all_tail` diverged. Cause not known.
- `rest` and `rest+tail` are computed with the FIRST network of the command; their values differ between tests for that reason. Compare a network only with a limit from the same network.

### E58. The learned step inside pyscf (2026-12-28)
- **Method** (`lmo_pyscf.py`). `ShadowScanner` of `~/git/pyscf`; the diagonalization is replaced by one learned step. PBE, gth-szv with ccECP, atoms displaced by 0.05 Å, BFGS to 0.03 eV/Å, at most 60 steps. The kernel never saw DFT. Geometries / Fock builds / exact largest force at the end:

| | converged SCF | shadow | learned, width 32 | learned, width 64 |
|---|---|---|---|---|
| water | 9 / 50 / 0.015 | 10 / 21 / 0.021 | 17 / 28 / 0.038 | 34 / 51 / 0.041 |
| methane | 11 / 58 / 0.026 | 12 / 20 / 0.024 | 13 / 21 / 0.023 | 13 / 21 / 0.025 |
| methanol | 17 / 101 / 0.016 | 18 / 29 / 0.019 | 43 / 57 / 0.028 | 22 / 34 / 0.040 |
| formaldehyde | 12 / 80 / 0.030 | 14 / 48 / 0.027 | 16 / 28 / 0.088 | 61 / 80 / 0.222, not converged |
| ethanol | 20 / 122 / 0.028 | 25 / 36 / 0.022 | 24 / 35 / 0.027 | - |
| formamide | 19 / 137 / 0.017 | 22 / 35 / 0.021 | 23 / 36 / 0.021 | - |
| benzene | 21 / 140 / 0.014 | 21 / 35 / 0.013 | 21 / 34 / 0.022 | - |

- **Works without any retraining,** same minimum within about 0.4 meV (width 32). On the three larger molecules it equals shadow; water, methanol and formaldehyde are worse. Small molecules with lone pairs are the weak point (reason not examined).
- No gain in time, as expected: the Fock matrix and forces dominate.
- GPAW: only the place for the step is known (`gpaw/OpenCL/orbital_step.py`, `iterate1`), nothing written.
- Commands: `lmo_pyscf.py n_all_tail pbe O C CO C=O`; `... pbe CCO NC=O c1ccccc1`; `n_all_tail_64` for the last column.

### E59. Core + tail orbitals: dropping tail-tail products (2026-12-28)
- **Idea (user).** C = K + T: a short core and a tail; leave out the products tail x tail. How to carry two cutoffs to the next geometry? **Here: ONE carried orbital, core and tail are only regions of it.**
- **Method** (`core_tail_test.py`, dense masked algebra, NO new training). Full support eps 1e-5 (26 atoms), core from a larger eps. The overlap of a tail with itself is kept (cheap). 16 paths per row, 26-122 atoms.
- **What may be dropped** (16 geometries, core 1e-3 = 13 atoms, small steps, force error, full method 0.0037):

| tail x tail dropped in | force [eV/Å] | |
|---|---|---|
| CᵀSC and CᵀHC | 0.0039 | fine |
| also C R and HC R, that is all of the orthogonalization | 0.0039 | fine: second order, R is small |
| also SC A (projection) | all 16 failed | first order: A between neighbours is several eV |

- **Short tests mislead.** Over 150 geometries (path walked back and forth) the same method fails on 10 of 16 small-step paths; the full method never. Overlaps between tails are not seen and grow. Mostly from CᵀSC AND CᵀHC, each alone also fails. A complete step every 2nd geometry still fails on 3.
- **Cure: stronger pull of the TAILS to the turned start orbitals** (core keeps 0.01). 150 geometries, all orthogonalization without tail-tail, force error [eV/Å] / failures:

| Core, products left | pull | mio small | mio large | 3ob small | 3ob large |
|---|---|---|---|---|---|
| full support, 1.00 | 0.01 | 0.0035 / 0 | 0.0220 / 0 | 0.0035 / 0 | 0.0228 / 0 |
| 13 atoms, 0.75 | 0.10 | 0.0039 / 0 | 0.0220 / 0 | 0.0040 / 0 | 0.0229 / 0 |
| 11 atoms, 0.65 | 0.30 | 0.0048 / 0 | 0.0220 / 0 | 0.0051 / 0 | 0.0230 / 0 |
| 8 atoms, 0.52 | 0.30 | 0.0073 / 2 | 0.0235 / 0 | - | - |
| short orbitals only (13 atoms), 0.27 | 0.01 | 0.0453 / 0 | 0.0563 / 0 | - | - |

- A second network (`a_F`) gives the same (0.0035 / 0 with pull 0.10). Carrying only the core and making the tail new each time is worse: 0.028 at core 1e-3.
- **Limit of the gain:** a core with the share f of the atoms leaves 1 - (1 - f)² of the products: f = 0.5 leaves 0.75, f = 0.3 leaves 0.51.
- **Forces need more:** the force uses the first-order inverse overlap. Without tail-tail there it is 0.015 instead of 0.006 (core 1e-3, small steps). So the last overlap must be complete, or corrected by a small kernel.
- Limits: failed paths are not in the averages; the paths return to the start every 30 geometries, so the strong pull is not tested far from it; no ribbon; no engine time.
- Commands: `core_tail_test.py t_tail_8000 mio 1e-3 full,push,pull10,pull30 long=150`; logs `core_tail_*.log`.

### E60. Two carried orbitals: short Q as a coarse step for long C (2026-12-28)
- **Idea (user).** Carry the short and the long orbital independently; both are valid, normalized solutions within their constraints. (In E59 K was only the part of C inside the core, NOT a normalized orbital. With a normalized Q, T = C - Q is also nonzero inside the core and orthogonal to Q to first order.)
- **Method** (`core_tail_test.py`, variants `two_...`, no training). Per geometry: (1) complete step of Q inside the core; (2) the change of Q and of its charges against their extrapolation is added to C; (3) step of C with tail-tail dropped as in E59, tails pulled to the turned start orbitals (0.10). Both use the same network.
- **150 geometries, energy [meV/atom] / force [eV/Å], no failed paths in this table:**

| | products | mio large | mio small | 3ob large | 3ob small |
|---|---|---|---|---|---|
| one full step | 1.00 | 0.146 / 0.0220 | 0.038 / 0.0035 | 0.141 / 0.0228 | 0.037 / 0.0035 |
| Q + C, core 13 atoms | 1.02 | 0.066 / 0.0156 | 0.053 / 0.0044 | 0.062 / 0.0149 | 0.052 / 0.0044 |
| Q + C, core 11 atoms | 0.84 | 0.068 / 0.0157 | 0.059 / 0.0055 | 0.064 / 0.0152 | 0.060 / 0.0055 |
| two full steps | 2.00 | 0.041 / 0.0119 | 0.025 / 0.0036 | - | - |

- **The limit of E56 was the single step:** training and width gave at most 3 %, a second step gives 46 %, the cheap coarse step 30 %.
- Overlap error on large steps halves (0.0087 -> 0.0041); the force with the first-order inverse improves 0.071 -> 0.026.
- **Not good:** small steps get worse, extrapolation is already better there than the short orbital. Core of 8 atoms: up to 14 of 16 paths fail. T = C - Q used inside the products (`h`): fails, reason not examined.
- Q alone does not hold the tails: without a pull on the tails 8 of 16 small-step paths still fail.
- **Not counted in `products`:** H Q, S Q, charges and the network for Q; about twice as many kernel launches. The GPU is not filled, so the time may well rise. To be timed.
- **For training:** the network was made for one step. Next: one kernel for the step of Q, one for C that sees the change of Q and the difference C - Q and decides how much of the coarse change to take (should cure the small steps).
- Commands: `core_tail_test.py t_tail_8000 mio 1e-3,3e-3 full,full2,two_dts10 long=150`; logs `core_tail_two*.log`.

### E61. Training the two-level step, 3 minutes per variant (2026-12-28)
- **Setup** (`train_two.py`). All start from `t_tail_8000`, mio, eps 1e-5, loss density + force, 3 min each (530-1030 iterations), two runs at a time. Gate: decides how much of the change of Q (and of C - Q) goes into C; 1 = three numbers, 2 = small network. Tested on unseen molecules over 150 geometries. Force error [eV/Å] / failed paths of 16:

| Variant | products | large | small | ribbons large | ribbons small |
|---|---|---|---|---|---|
| one step (control) | 1.00 | 0.0218 / 0 | 0.0030 / 0 | 0.0327 | 0.0035 |
| two full steps (control) | 2.00 | 0.0089 / 0 | 0.0028 / 0 | 0.0178 | 0.0045 |
| Q + C, core 11 atoms, one shared kernel | 0.84 | 0.0132 / 0 | 0.0042 / 1 | 0.0257 | 0.0077 |
| own kernel for Q | 0.84 | 0.0103 / 0 | 0.0033 / 2 | 0.0181 | 0.0062 |
| + gate 1 | 0.84 | 0.0107 / 0 | 0.0037 / 1 | 0.0180 | 0.0065 |
| + gate 2 | 0.84 | 0.0102 / 0 | 0.0037 / 0 | 0.0172 | 0.0060 |
| + gate 2, second seed | 0.84 | 0.0103 / 0 | 0.0038 / 0 | 0.0175 | 0.0061 |
| **+ gate 2, core 13 atoms** | 1.02 | **0.0091 / 0** | **0.0030 / 0** | **0.0159** | 0.0036 |
| + gate 2, core 8 atoms | 0.62 | 0.0145 / 0 | 0.0068 / 0 | 0.0247 | 0.0087 |
| + gate 2, mio + GFN2 | 0.84 | 0.0115 / 0 | 0.0038 / 0 | 0.0195 | 0.0057 |

- **It is the second level, not the extra training:** the single step with the same 3 min stays at 0.0218. The two-level step reaches two full steps at half the products.
- Separate kernels matter (0.0132 -> 0.0103). The gate does not change the average; without the small network 1-2 paths fail (few paths, weak evidence).
- The core of 8 atoms failed on up to 14 of 16 paths without training (E60), on none after it.
- **Transfer, never trained on** (core 13 atoms, trained on mio only; large / small): 3ob force 0.0095 / 0.0030 (one step 0.0263 / 0.0033); GFN2 energy 0.061 / 0.046 meV/atom (0.131 / 0.045). mio + GFN2 kernel: GFN2 0.053 / 0.038.
- **PBE does not follow** (6 small molecules): large 0.24 against 0.27, small 0.23 against 0.16 meV/atom; the mio + GFN2 kernel is worse, 0.37 / 0.43 with one failure. But the single step fails on 2 of 6. Two full steps 0.13 / 0.14.
- Limits: ribbons only up to 122 atoms, 5 paths per row; the second seed changes only the order of the samples, not the start weights; time in the engine unknown (`products` = orbital-orbital operations only).
- Commands: `train_two.py train <name> mio mode=two sep=1 gate=2 core=1e-3 min=3`; `train_two.py test mio <names>`; queue `debug/omm_local/night/two_lane.sh`; logs `two_*.log`.

### E62. The two-level step in OpenCL: accuracy, time, shadow (2026-12-28)
- **All tables, method and limits:** [report](../../reports/2026-12-28_two_level_localized_orbitals.md). Code `lmo_two.py`, `bench_two.py`. Only the main points here.
- **Expected** from E61: accuracy of two full steps at about the time of one step. **Found:** 1.35-1.55x the time of one step for gaps of 1 eV and more. The half number of blocks does not help, because launches (80 against 46) and the pair list (hardly shorter for Q) set the time.
- **Against two full steps:** same time for stacks, and two full steps are more accurate there (large steps, 203 atoms: 0.035 against 0.058 eV/Å). On ribbon 6x24 the two-level step is 11 % faster at nearly equal error.
- **Two settings of the training were wrong for the engine:** the pull of C towards Q (`g2` = 0.1) is a steady error, now 0; tails need the shorter step (0.35). Found on ribbon 8x12 and 8x24, which have gaps of only 0.1-0.3 eV.
- **The charge prediction after jumps hardly helps the trained network** (at most 10 % in force error, worse without it only on some systems) and costs 23-27 % of the time on large steps.
- **Lean variants (Q uses the charges and H of C) do not work:** on stacks no better than a single step; lean 1 with core `1e-3` fails on small steps, also after a second training. The PyTorch test on small molecules did not show this.
- **Withdrawn:** the 25-35 % saving from dropping tail-tail products (E59) counts operations in PyTorch, not time in the engine.
- **Shadow on the same GPU and paths:** about equal up to 200 atoms (better on ribbon 6x12), slower at 378; stops with an error on 406 atoms (untuned presets).

### E63. Rust engine up to 10 000 atoms; device time separated from the harness (2026-12-28)
- **Tables and rules:** [`Performance_Plan.md`](Performance_Plan.md) sections 1, 2 and 6. Tools: `scripts/LBO_ML/kernel_profile.py`, `rust_dftb/src/bin/lmo_bench.rs` (built in a copy of HEAD; the working tree does not compile).
- **Launch overhead is small:** empty kernel 3.1 µs; 46 launches under 0.2 ms. Python adds 0.2 - 0.5 ms per geometry. A statement that small systems are limited by the number of launches is withdrawn.
- **Size:** ribbon 6xL 762 -> 10 234 atoms: 2.9 -> 44 ms per geometry; stack 812 -> 10 005 atoms: 2.4 -> 29 ms. Setup 6.4 s at 10 000 atoms.
- **Not linear at the top:** the three projection kernels grow as N^1.5 - N^1.7 with linear work (position tables); Coulomb as N².
- **Shadow, free GPU, same ribbon paths:** slower than the single step by 1.6x at 378 atoms, 4.0x at 762, 9.6x at 1530, 14.7x at 2042 (111 ms against 7.6 ms). Above that shadow does not fit: 6.4 GB of host memory at 2042 atoms, about 25 GB at 4000. Extrapolated with N^2.3: about 36x at 4000, 73x at 8000. Plots: `scripts/LBO_ML/plot_scaling.py`.
- **Not good:** after a Lewis start stacks end in NaN after 20 - 230 geometries; `cold_only.pt` and `roll_800_J0_c0.2.pt` are missing on this machine, the cold start used the 14 numbers with a shortened step. Forces of Rust and Python differ by 0.002 - 0.005 eV/Å rms; against exact Rust is up to 2x worse on the ribbon (different start orbitals and supports).

### E64. Term lists built once, aligned loads, parallel reduction (2026-12-28)
- **Tables and findings:** [`Performance_Plan.md`](Performance_Plan.md) section 4. Code: `scripts/LBO_ML/lmo_terms.py` (`equal`, `accuracy`, `time`), `rust_dftb/src/methods/sparse/omm_terms.cl`. Existing kernels and engines are unchanged.
- **Expected:** several times on the pair kernels, because they wait for memory. **Found:** 3 - 4.7x on them, 1.7 - 2.3x per geometry (203 atoms 1.22 -> 0.64 ms, ribbon 762 atoms 3.56 -> 1.63 ms device time).
- **Not expected:** a quarter of the gain is only the aligned access (`vload4` on `float*` = four scalar loads). On large ribbons the limit is loading blocks, not threads.
- **Checks:** forces new - old 1.2e-5 eV/Å rms (203 atoms), 2.2e-5 (378); error against diagonalization unchanged (0.004983 and 0.002886 eV/Å). Repeated independently: 378 atoms 2.63 -> 1.07 ms.
- **Not tested:** soft push (PUSH != 1), jump steps and second steps (still old kernels), anything above 812 atoms.
- Timings of all agents were disturbed at times by GPU jobs of another session; affected rounds are dropped by `lmo_terms.py time`.

### E65. Network, Coulomb and small kernels (2026-12-28)
- **Tables:** [`Performance_Plan.md`](Performance_Plan.md) section 4, second round. Code: `scripts/LBO_ML/lmo_net.py` (`equal`, `accuracy`, `time`), `rust_dftb/src/methods/sparse/omm_net.cl`.
- **Found:** `ol_atoms` 130 -> 7 - 10 µs (one merged matrix, 32 work-items per atom); Coulomb loops 280 -> 25 µs at 812 atoms without the stored matrix gamma; 46 -> 28 launches. Whole geometry: 29 atoms 0.62 -> 0.16 ms, 203: 1.22 -> 0.26, 378: 2.48 -> 0.65, 762: 3.55 -> 1.14, 812 (stack): 2.20 -> 0.62.
- **Checks, repeated independently:** forces new - old 4.6e-5 eV/Å rms at 203 atoms; error against diagonalization at 378 atoms 0.002889 against 0.002886.
- **Did not help:** a fused shift kernel on ribbons, tiles of atoms in local memory for Coulomb (1.3 - 1.7 ms at 10 000 atoms), products with the stored gamma above 1000 atoms.
- **Open:** jump step, rebuild, further steps and cold start still use the old kernels; not in Rust yet; nothing complete above 812 atoms.

### E66. Term lists in the Rust engine, up to 10 234 atoms (2026-12-28)
- **Tables:** [`Performance_Plan.md`](Performance_Plan.md) section 6, "Term lists in the Rust engine". Code: `rust_dftb/src/methods/sparse/lmo_lists.rs`, `omm_lists.cl`, changes in `lmo_engine.rs`, `lmo_topology.rs`, `omm_terms.cl`, `bin/lmo_bench.rs` (`flow=old|aligned|terms`; default old). Built and run only in a clean copy of HEAD, because the working tree does not compile.
- **Expected:** the gain of E64 shrinks at 10 000 atoms because nothing fits in the cache. **Found:** it does not shrink: wall per geometry 40.9 -> 17.9 ms at 10 234 atoms (ribbon), 25.8 -> 14.4 ms at 10 005 (stack); 1.7 - 2.3x at all sizes. Projections 14.7 -> 2.7 ms.
- **Against shadow** (measured sizes): 7.2x at 762 atoms, 19x at 1530, 33x at 2042.
- **Rebuild** at 10 234 atoms: 808 -> 200 - 270 ms inside a path; lists built from sparse rows, terms counted and written on the GPU; no dense position table left in this flow.
- **Coulomb** (four old N² loops) is now the largest part at 10 000 atoms: 5.8 of 19.3 ms.
- **Pair kernels** gather about 8 GB of blocks per geometry in about 11 ms, close to the memory bandwidth of the card (my estimate from the term counts).
- **Finding to follow up:** from 2042 atoms on, the cold start of the two flows chooses a few different groups, and forces near them differ by up to 0.009 eV/Å (ribbons) and 0.048 (stack of 10 005). The kernels agree to 1e-5 where the groups agree.
- **Check of mine:** 3066 atoms repeated three times while a browser used 21 - 26 % of the GPU: old 10.4 - 10.5 ms, term lists 6.0 - 6.2 ms (the agent: 10.2 and 5.0). The gain depends on what else uses the card.
- Pictures redrawn: `debug/omm_local/plots/scaling_total.png`, `scaling_terms_parts.png`, `scaling_setup.png`.

### E67. All new kernels in the Rust engine (2026-12-28)
- **Tables:** [`Performance_Plan.md`](Performance_Plan.md) section 6, "All new kernels in the Rust engine". Code: `Flow::Net` in `lmo_engine.rs`, `omm_net.cl`, `lmo_bench flow=net` (also `save=`, `start=` to give two flows the same state after the cold start).
- **Expected** (my estimate in E66): about 13 ms at 10 234 atoms. **Found:** 11.7 ms (old 39.9, term lists 18.0); stack of 10 005 atoms 7.95 ms (old 27). Gain against old 2.4 - 3.4x, against shadow 10x at 762 atoms, 27x at 1530, 45x at 2042.
- **Coulomb** 5.4 -> 0.62 ms at 10 234 atoms; the matrix gamma is not stored any more.
- **Forces** equal to the term-list flow to 5e-5 eV/Å rms at every size when the supports are the same. This settles the question of E66: the larger differences there came from the grouping.
- **Check of mine** (busier desktop): 10 234 atoms 44.3 / 20.5 / 13.4 ms, 3066 atoms 10.5 / 6.0 / 4.3 ms. Slower by 12 - 19 % in all flows, same ratios.
- **Seen now:** a rebuild (160 ms at 10 234 atoms) equals 14 geometries, and the timed paths contain none. On a trajectory with a rebuild every 10 - 20 geometries it would cost as much as everything else.
- Pictures: `debug/omm_local/plots/scaling_total.png`, `scaling_net_parts.png`, `scaling_setup.png`.

### E68. Rebuilds of all lists on the GPU (2026-12-28)
- **Details:** [`Performance_Plan.md`](Performance_Plan.md) section 6, "Rebuilds on the GPU". Code: `rust_dftb/src/methods/sparse/lmo_rebuild.rs`, `omm_rebuild.cl`; `lmo_bench rebuild=gpu|host rebuild_stats=1 check=1`.
- **Expected:** little changes between rebuilds, so patch the lists. **Found:** about 1 % of the entries change but in nearly every row, so everything is made anew on the GPU instead.
- **Result:** one rebuild at 10 234 atoms 156 -> 16.5 ms (1.3 geometries). On a path with 0.04 Å steps (a rebuild every 10 - 14 geometries) the amortized cost falls from about 100 % to 11 % of a geometry (stack 10 005: 18 - 19 %).
- **Check of mine:** 10 234 atoms, geometry with a rebuild 30.3 ms (GPU) against 188.7 ms (host); at 3066 atoms six rebuilds equal to the host rebuild in all 34 arrays and 19 - 21 million terms.
- **Open:** cold start on the host; small systems keep a floor of about 4 ms per rebuild; stack 10 005 rests on 2 rebuilds (NaN at geometry 26, known problem).

### E69. Short orbitals with slaved tails, and spherical supports: static test without training (2026-12-28, interim)
- **Question:** can a tail that is recomputed from the boundary residual at every geometry (IDEAS M8) give back the accuracy lost by a short core? Are spherical supports (M11) as good as supports chosen by amplitude? Code `scripts/LBO_ML/slaved_tail_test.py` (`static`, `path`, `terms`, `table`), logs `debug/omm_local/tails/`. No training. Force errors in eV/Å against exact diagonalization.
- **A tail used only for density and forces gives little:** 9 - 24 % of the short core's force error with the local solve, 18 - 38 % with today's network (`t_tail_8000`).
- **The tail must act back on the core** (core residual gets H T - S T A). Converged, with today's network, core eps 1e-3: stack 203 atoms 0.0615 -> 0.0048, ribbon 6x24 0.149 -> 0.050, ribbon 6x12 0.166 -> 0.059 (64 - 92 % of the error gone). Long support for comparison: 0.0013 and 0.0032. Cost proxy (terms of the lists, long support = 1): core 0.35 - 0.53, with tail and feedback 0.60 - 0.89.
- **One learned step per geometry, 150 geometries (paths of E60), not trained for this:** core 1e-3 (13 atoms), network tail + feedback: 0.0270 large / 0.0149 small steps, 2 of 16 small-step paths fail; without tail 0.0564 / 0.0453. Long single step 0.0220 / 0.0035. No short core reaches the long step on small steps.
- **Hard spheres are clearly worse than amplitude supports on the ribbon at equal size** (force error of the optimum inside the support): sphere 5 Å (26 atoms per group) 0.560 against amplitude 3e-3 (25 atoms) 0.153; sphere 6 Å (34) 0.343 against 1e-3 (31) 0.067; sphere 7 Å (44) 0.231. With tail and feedback 0.183 against 0.063 at 25 atoms.
- **The loss sits in the long groups:** energy error per orbital, 6 Å sphere: long groups (aspect over 3 or reach over 15 Å, 168 orbitals) 17.5 meV, compact ones (441) 0.20 meV; amplitude 1e-3: 1.39 and 1.41. Compact groups are BETTER off in spheres. Suggests a hybrid: spheres for compact groups, shaped supports for the few long ones. Not tested.
- Orbitals stay centred in the spheres on average; the worst ones put 13 - 34 % of their weight in the outer 1 Å at 4 - 6 Å.
- **Not expected:** the raw local equation for the tail is indefinite (the occupied space must be shifted up; 5 eV used); the network beats the local solve, so the local solve is not a ceiling; two shells add nothing.
- **Possible cause of the long groups in the engine, to check:** `group()` applied to 5 Å spheres left scattered groups with orbitals up to 45 Å from the group centre.
- **Missing:** spheres on the stack, several rows and sets, stage 1 for part of the paths; converged rows used at most 80 iterations.
- **For training (proposal):** one kernel gives the tail on the shell AND the core update that sees H T - S T A; loss on forces and charges of Q + T against exact over several consecutive geometries; cores 1e-3 and 1e-4, ribbons included.

### E70. Rebuild through spatial cells (2026-12-28, interim)
- **Why:** the GPU rebuild of E68 searches atom neighbours over all pairs and keeps sets as dense bit matrices (user: use spatial partitioning as in the grid projector, `pyBall/OCL/Grid.py` `build_tasks_gpu`).
- **State:** `rebuild=gpu_cells` in `lmo_bench` (`lmo_cells.rs`, `omm_cells.cl`); cells of 3.38 Å built on the host, searches through the cells around each owner, sets as bits over the group's own neighbourhood, prefix sums on the GPU (3 host waits instead of 20). The default stays the dense route of E68.
- **Checked only at 762 atoms** (lists equal to the host's). **No gain shown yet:** 762 atoms 3.5 -> 3.2 ms; at 10 234 atoms 16 - 23 ms for both, the spread is larger than the difference. Neighbour search 46 -> 6 µs and transposed tables 327 -> 57 µs at 762 atoms, but pairs of groups 282 -> 529 µs.
- **Upper limit of what cells can give at 10 234 atoms:** the dense steps are about 2.3 ms of 16.5; writing the terms 2.9, tolerance test of pairs 2.8, boundary residual 1.9.

### E71. Spheres with a radius per orbital class (2026-12-28, static, no training)
- **Question (user):** the sphere rows of E69 used one radius for all orbitals. Frontier orbitals need a larger radius than deep sigma orbitals, as today's rule already gives. Does that remove the loss? Design note: [`Bounding_Volumes_Design.md`](Bounding_Volumes_Design.md).
- **Method:** `slaved_tail_test.py static <system> c<frontier>@<deep>@<e cut> b,fn+_L`; classes by orbital energy e = cᵀHc cut in the largest gap (ribbon -9.5 eV, stack -10 eV); sphere around the weight centroid of each orbital; groups never mix classes. Row b = optimum inside the support, no network. Log `debug/omm_local/tails/classes.log`, `radii_static.log`.
- **Ribbon 6x24, force error b / with tail and feedback, cost core / with tail:** 8 Å + 4 Å: 0.119 / 0.058 at 0.33 / 0.52; 9 + 4.5: 0.086 / 0.045 at 0.40 / 0.57; 10 + 5: 0.073 / 0.035 at 0.49 / 0.62. One radius 6 Å: 0.343 / 0.137 at 0.35 / 0.57. Today's rule 3e-3: 0.153 / 0.063 at 0.26 / 0.50; 1e-3: 0.067 / 0.030 at 0.35 / 0.60.
- **Own radius for every orbital** (bounding sphere of today's rule): at 3e-3 0.090 / 0.042 at cost 0.31 / 0.51; at 1e-3 0.037 / 0.019 at 0.45 / 0.64. **As good as today's supports at equal cost.**
- **So one radius for all was the cause of the loss in E69.** On the ribbon the 140 orbitals above the gap are exactly the pi orbitals and the widest ones (43 atoms against 14 at 1e-3).
- **Stack 203 atoms: the energy rule fails** (33 of 119 frontier orbitals among the widest; all orbitals 9 - 13 atoms), and every sphere holds 3 - 5x more atoms than the orbital uses (neighbouring molecules): cost 1.4 - 3.1 against 0.50 - 0.55 for today's rule, with force errors 0.0004 - 0.015 against 0.039 - 0.069. A sphere as the stored support is the wrong shape there; as a bound for the search it is fine.
- **Si nanocrystal 136 atoms:** energies within 0.6 eV, radii 6.4 - 6.8 Å: one radius is natural. Errors not measured.
- **Checked by me:** the rows of the ribbon and the stack against the log.
- **Open:** dynamics; training for confined orbitals; radius rule from the orbital's spread instead of its energy; restriction to the own molecule on stacks.

### Correction: relation to the earlier shadow method
- The [report of 2026-12-23](../../reports/2026-12-23_shadow_md_carried_orbitals_gpu.md) already had ONE correction per geometry without SCC, and already used a bond-flow charge kernel `(1 + b L γ)⁻¹`. The bond model of E24 is therefore not new in this project.
- It also measured the charge strength in silicon: 3.3, 5.1, 6.3 for 71, 279, 849 atoms. Our scalar α = 0.341 is stable only up to 2.9. **For large 3D systems use a smaller α (< 1/g) or the bond model.** Carbon molecules of up to 203 atoms stay below 2.9.

## 4. Conclusions we had to withdraw

| We said | Overturned by | Real reason |
|---|---|---|
| Truncation limits the accuracy | E11 | the step converged to a wrong point |
| Charges limit the first step | E12 | read from 3 molecules only |
| The form of the kernel cannot reach the solution | E13 | free numbers can |
| The network fails because it does not see the residual | E14 | showing it changes nothing |
| L=0 is as good as L=1; size does not matter | E17 | networks too small, trained too briefly, inputs in conflict |
| There is an error floor | E17 | there is none for memorizing single perturbations; for one common operator there is one (E22) |
| One step can reach 0.002 eV/Å (as a target for the network) | E22 | the numbers were tuned to each perturbation |
| One fixed step is either accurate or stable | E24 | the charge response was missing |
| The overlap instability does not matter in practice (E20) | E27 | it kills dynamics |
| The charge strength saturates with chain length (E25) | E31 | true for our kernel only, not for the exact response |
| Relaxations show that one step per geometry is enough | E27, E28 | dynamics is much harder |
| Longer training does not help | E17 | true only for that small model |
| Orthogonality and residual belong into the loss | E07 | they contradict the energy of truncated orbitals |
| The inverse overlap is needed | E42 | a push between overlapping orbitals is enough, and long runs are more stable |
| C (2 - O) Cᵀ is more accurate than the push | E44 | same order, the push is slightly better |
| H and S are redundant inputs (E10) | user, 2026-12-25 | true for one parameter set only |
| The start orbitals must be renewed far from the start (plan after E45) | fourth review, E46 | the step overshoots on orbital tails; a shorter step there is enough up to 1.3 Å |
| Pull and tail damping make every deformation of 1 Å stable (E46) | E48 | the directions tested kept a large gap; at a small gap the charges ran away |
| Long runs fail because the network is badly trained | E45 | mostly slow mixing among the occupied orbitals; a weak pull stops it, retraining does not |

**Pattern.** Most errors came from comparing variants with each other instead of with an ideal limit. The tests that moved us forward were the minimum inside the supports, free numbers, and name tags.

## 5. Practical lessons

- Start with three checks: best possible answer, overfit a small set, repeat the step many times.
- One changed setting per comparison; write the loss and the number of batches into the name of the model file.
- A single bad sample can spoil a batch: 2 of 9,600 made the BASELINE diverge, and each one gave a non-finite gradient.
- Generated molecules: two π bonds of a triple bond or of CO₂ came out with the same direction. Check that the start spans the occupied space.
- Float32 is fine for training from fresh starts; small errors near convergence were trained in float64.
- Training molecules must be larger than the supports, otherwise the network never sees the end of an orbital (E45).
- Find out what grows before trying remedies: the linearized map (`growth_mode.py`) took half a minute; damping and shorter steps, tried on a guess, were useless (E45).
- Check a new diagnostic against finite differences before training on it (E45: the first overshoot measure was wrong by a factor 10).
- A constant tuned on the failing case can break others: the charge factor 0.35 cured helicene and killed a cyanine run (E48). Test every new default on ALL systems.
- numpy with one thread per logical core can wait 100-200 ms for a busy core; 8 threads are set in `lmo_cl.py` (E48).
- PyTorch processes grew to 4.3 GB of main memory. One at a time, with the guard in `torch_dftb.py` (stops below 2.5 GB free).

## 6. For a paper

### Claims and evidence

| Claim | Evidence | Still missing |
|---|---|---|
| Orbitals turned with their surroundings leave only local strain to correct | E05 | more systems; compare with other extrapolations |
| One tolerance replaces σ/π classes | E02 | supports updated along a trajectory |
| Truncated orbitals must be allowed to overlap | E11 | large systems, small gaps |
| Training without references on small molecules transfers to larger ones | E06, E17 | several seeds, independent test set |
| One learned step with charge screening is enough for relaxation | E24, E25 | larger systems, more molecules, supports that change, MD |
| Input conflicts, not size, limited the network | E17 | same test on the full training set |
| Large savings in operations | E16 | measured times at equal accuracy: E39, E44 |
| One step without inverse overlap beats shadow above about 200 atoms | E42, E44 | relaxations, more large systems, long shadow runs |
| Drift of localized orbitals limits long runs; a weak pull stops it | E45 | far from the start |

### Threats to validity

- **The test set was used for every design choice.** Final numbers need new molecules that nobody has looked at.
- Mostly one seed. Seed scatter where measured: up to about 9 % on the first step.
- The base-pair stack consists of molecules that are in the training set.
- Fixed supports, one Slater–Koster set, neutral closed-shell molecules with a gap.
- The learned model is compared with our own 14 numbers, not with an established code at equal accuracy.
- Wall-clock times (E37-E44) come from one GPU (GTX 1650).
- All paths of E44 and E45 are given curves, not relaxations.

## 7. Files and reproduction

Run from `scripts/LBO_ML`. Data and models go to `debug/omm_local/npy/` (not committed, can be regenerated).

| Entry | Command |
|---|---|
| E01 | `dftb_engine --script scripts/omm_local_truncation.rhai --sk-dir <mio-1-1>` (from the repository root) |
| E02, E03 | `support_rule.py`, `learned_guess.py`, `truncated_guess.py`, `converge_test.py` |
| E04 | `sparse_step.py ribbon6_800 1e-4 1e-4` |
| E05 | `soft_modes.py <system>` |
| E06 | `train_guess.py 60 24 npq` |
| E07–E10, E14, E15 | `molecules.py`, then `stencil.py 500 R=4,L=0,W=32,B=1,loss=E` (options in its header) |
| E11, E12 | `floor_test.py`, `first_step_limit.py` |
| E13, E17 | `capacity_test.py 300`, `capacity_test.py 700 why`, `capacity_test.py 700 control` |
| E16 | `op_count.py` |
| E18 | `relax_test.py roll_800_J0.pt R=4,L=0,W=32,B=1,H=1,P=1,O=8 20`, `stability_test.py <model> <config>` |
| E19 | `train_roll.py 800 J=0 J=4,M=0 J=4` |
| E20 | `modes_test.py roll_800_J0.pt R=4,L=0,W=32,B=1,H=1,P=1,O=8 [practical]` (same model and options in E21, E24) |
| E21 | `split_test.py <model> <config> 20 [screen]` |
| E22 | `operator_test.py 400 test_cyanine_like`, `operator_test.py 400 test_dye` |
| E23 | `few_numbers.py 200 e A eo A2 A3` |
| E24 | `screen_test.py`, `screen_strength.py ... 0.0765 0.12 0.2 0.35`, `screen_window.py` |
| E25 | `train_roll.py 800 J=0,c=0.2 J=0,c=0.2,L=1,W=64`, `ladder_test.py 20 0.2 <model:config> ...`, `chain_test.py <model> <config>` |
| E26 | `screen_cheap.py eig`, `screen_cheap.py tab 0`, `screen_cheap.py tab 1`, `few_numbers.py 200 e:0.341 A:0.341` |
| E27–E29 | `dynamics.py md <molecule> <steps> old b0 b0.5 k0 b0a two ref ...`, `dynamics.py loop formic_dimer 40`, `dynamics.py loop test_polyene 40` (before the carried inverse: variant `old`) |
| E30 | `operator_force.py 200 test_cyanine_like` |
| E31 | `chi_exact.py` |
| E32 | `fire_test.py 0.02 150 test_cyanine_like test_dye [big]` |
| E33 | `error_sources.py test_cyanine_like`, `dynamics.py md test_cyanine_like 240 e0x xe1 b0.5al e1al e1al2 xl` |
| E34 | `sparse_onestep.py ribbon6_800 1e-4 3e-5` |
| E35 | `history_test.py md test_cyanine_like 600 20 five five/d0.1 14five/d0.1` (`SEED=5` for other velocities) |
| E36 | `history_test.py lbfgs 0.02 150 test_cyanine_like exact last five/d0.1+s five/d0.1+s+a 14last` |
| E37 | `lmo_cl.py check test_cyanine_like test_peptide`, `lmo_cl.py time ribbon6_800` |
| E38 | `step_size.py test_dye rough 0.03,0.1,0.2 12`, `step_size.py ribbon6_187 smooth 0.03 6` |
| E39 | `cargo test --release --test md_shadow --no-run`, then `OCL_DEFAULT_PLATFORM_IDX=1 shadow_compare.py ribbon6_800 smooth 0.02 3` |
| E40 | `products_test.py floor GC_stack7`, `EPS=1e-5 products_test.py products GC_stack7 smooth 0.02 6` |
| E45 | `train_path.py 6 Mp lim=1.7 g=5 rep=2 a=5e-4`, `net_test.py GC_stack7 1e-5 smooth 0.02 1000 roll_800_J0_c0.2.pt@p0.01 path_Mp.pt@p0.01`, `growth_mode.py test_dye 1e-5 roll_800_J0_c0.2.pt 10,100,215`, `pull_time.py GC_stack7` |
| E46 | `net_test.py test_dye 1e-5 away 0.02 400 roll_800_J0_c0.2.pt@p0.01 roll_800_J0_c0.2.pt@p0.01t0.35j` (`SEED`, `DIR`), kinds `jumps` (`JUMP=0.05`), `rough`; `two_products.py GC_stack7 smooth 0.02 6 1e-5 "E42;two,shove;E46"` |
| E47 | `relax_cl.py test_dye 0.03 200 1 exact`, `STEP=0.02 relax_cl.py GC_stack7 0.03 40 1 replay` |
| E48 | `AMPL=1.0 NREF=8 rebuild_test.py helicene 2 0.4` (`ADAPT=0` shows the failure, `CF=0.35` a constant), `ONLY=E48 relax_cl.py GC_stack7 0.03 700 1`, `ONLY=E48 relax_cl.py ribbon6_800 0.05 150 1`, `net_test.py ... @p0.01t0.35c0.6a0.1u0.6j` |
| E49 | `start_test.py GC_stack28 1 10`, `START=lewis ONLY=E48 relax_cl.py ribbon6_800 0.05 150 1` |
| E44 | `two_products.py GC_stack7 smooth 0.02 6 1e-5 "E42;two,shove"`, `long_test.py GC_stack7 1e-5`, `density_order.py` |
| E43 | `kernel_sequence.py` (time of every launch at 29 and 203 atoms) |
| E42 | `pauli_test.py test_dye rough 0.1`, `pauli_vs_shadow.py GC_stack7 smooth 0.02 6 1e-4 1e-5` |

Defaults changed during the work: the loss of `stencil.py` was ERO, then ER, now E; steps in the loss 3, now 1; solver step S=0, now S=1. To repeat old numbers, give them explicitly.

Full tables: [`Stage0_Results.md`](Stage0_Results.md), [`Stage1_Results.md`](Stage1_Results.md), [`Stage2_ML_Results.md`](Stage2_ML_Results.md).

## 8. All relevant files, full paths

**Origin: first chat and prototypes**

- `/home/prokophapala/git/dftbplus/doc/prokop/chats/LocalizedOrbitals_ML.md`: the initial chat with the idea
- `/home/prokophapala/git/dftbplus/doc/prokop/chats/LocalizedOrbitals_ML_SecondOpinion_Astra.md`: second opinion (Astra 6.3)
- `/home/prokophapala/git/dftbplus/doc/prokop/chats/LocalizedOrbitals_ML_SecondOpinion_Astra_2.md`: second review, on E20–E25
- `/home/prokophapala/git/dftbplus/doc/prokop/tasts/Localized_Orbitals/Review_4_Astra.md`: fourth review, on E35–E45
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/lmo_relax.py`: first prototype, localized orbitals (toy Hamiltonian)
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/dm_relax.py`: first prototype, density matrix with learned Slater–Koster table
- `/home/prokophapala/git/dftbplus/doc/prokop/reports/2026-12-23_shadow_md_carried_orbitals_gpu.md`: earlier report, §9.3: truncated bond orbitals in Si and C

**Earlier chats in NumericalMathPlayground**

- `/home/prokophapala/git/NumericalMathPlayground/topics/LinearScalingQM/DensityMatrix/OrderN_Electronic_Structure_Solver_Gemini.chat.md`: order-N solvers, σ/π idea
- `/home/prokophapala/git/NumericalMathPlayground/topics/LinearScalingQM/OMM/OMM_VB.chat.md`: orbital minimization, collapse of the 2−O form
- `/home/prokophapala/git/NumericalMathPlayground/topics/LinearScalingQM/OMM/OMM_testing.progress.md`: tests of penalty and projection
- `/home/prokophapala/git/NumericalMathPlayground/topics/LinarElasticity/low_rank_perturbation.md`: two-level preconditioner (idea B5)
- `/home/prokophapala/git/NumericalMathPlayground/topics/LinarElasticity/BlockJacobiGPU.md`: local blocks with halo

**Documents of this project**

- `/home/prokophapala/git/dftbplus/doc/prokop/tasts/Localized_Orbitals/LABBOOK.md`: experiments, results, withdrawn conclusions
- `/home/prokophapala/git/dftbplus/doc/prokop/tasts/Localized_Orbitals/IDEAS.md`: ranked ideas
- `/home/prokophapala/git/dftbplus/doc/prokop/tasts/Localized_Orbitals/README.md`: plan and decisions
- `/home/prokophapala/git/dftbplus/doc/prokop/tasts/Localized_Orbitals/Solver_Design.md`: equations, data layout, reused kernels
- `/home/prokophapala/git/dftbplus/doc/prokop/tasts/Localized_Orbitals/ML_Design.md`: architecture, elements, equivariance, literature (§7)
- `/home/prokophapala/git/dftbplus/doc/prokop/tasts/Localized_Orbitals/Plan_Kernels_and_Direct_C.md`: work plan, kernels and training
- `/home/prokophapala/git/dftbplus/doc/prokop/tasts/Localized_Orbitals/Transferable_LCAO_Design.md`: one kernel for many LCAO methods (future)
- `/home/prokophapala/git/dftbplus/doc/prokop/tasts/Localized_Orbitals/Stage0_Results.md`: reach of the orbitals
- `/home/prokophapala/git/dftbplus/doc/prokop/tasts/Localized_Orbitals/Stage1_Results.md`: supports, 14 numbers, sparse GPU step
- `/home/prokophapala/git/dftbplus/doc/prokop/tasts/Localized_Orbitals/Stage2_ML_Results.md`: all ML tables
- `/home/prokophapala/git/dftbplus/doc/prokop/tasts/Localized_Orbitals/Playground_Inventory.md`: what NumericalMathPlayground offers

**Python: method and training**

- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/torch_dftb.py`: batched DFTB in PyTorch
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/lo_torch.py`: electronic step, turning, supports, deformations
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/stencil.py`: the learned kernel, test set, scans
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/train_roll.py`: newest training, on own states
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/train_guess.py`: first training, pool of deformed molecules
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/molecules.py`: training and test molecules
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/learned_guess.py`: fit of the first models
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/truncated_guess.py`: fit of the 14 numbers

**Python: tests**

- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/capacity_test.py`: free numbers, memorization, name tags
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/floor_test.py`: ideal limits of the solver
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/first_step_limit.py`: ideal first steps
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/relax_test.py`: geometry relaxation
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/stability_test.py`: repeated steps
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/soft_modes.py`: collective deformations
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/support_rule.py`: what determines the reach
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/converge_test.py`: truncation against oscillation
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/sparse_step.py`: timing of the sparse GPU step
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/op_count.py`: operation count
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/modes_test.py`: unstable modes
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/split_test.py`: split step, relaxation
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/operator_test.py`: one operator for many perturbations
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/few_numbers.py`: coupling through the occupied Hamiltonian
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/screen_test.py`: charge screening
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/screen_strength.py`: strength of the screening
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/screen_window.py`: window of the strength
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/ladder_test.py`: fitted numbers against networks in relaxations
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/chain_test.py`: charge strength against chain length
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/screen_cheap.py`: cheap screening
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/dynamics.py`: MD, closed paths, extrapolation, adaptive supports
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/operator_force.py`: limit of one operator for energy, density, forces
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/chi_exact.py`: exact charge response
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/dftb_data.py`: reading exported matrices
- `/home/prokophapala/git/dftbplus/scripts/LBO_ML/make_big.py`: large test geometries

**Rust, OpenCL and engine scripts**

- `/home/prokophapala/git/dftbplus/rust_dftb/src/methods/sparse/omm_sparse.cl`: sparse kernels (old step)
- `/home/prokophapala/git/dftbplus/rust_dftb/src/methods/sparse/omm.cl`: dense kernels
- `/home/prokophapala/git/dftbplus/rust_dftb/src/methods/sparse/omm.rs`: dense solver
- `/home/prokophapala/git/dftbplus/rust_dftb/src/methods/sparse/omm_local.rs`: Lewis orbitals, truncation, export
- `/home/prokophapala/git/dftbplus/scripts/omm_local_truncation.rhai`: Stage 0
- `/home/prokophapala/git/dftbplus/scripts/omm_local_export.rhai`: export of matrices
- `/home/prokophapala/git/dftbplus/scripts/omm_local_export_big.rhai`: export, large systems
- `/home/prokophapala/git/dftbplus/scripts/omm_local_export_small.rhai`: export, small molecules
- `/home/prokophapala/git/dftbplus/scripts/omm_local_check.rhai`: independent check of orbitals
- `/home/prokophapala/git/dftbplus/scripts/omm_local_small_step.rhai`: steps needed by the present solver

Generated data and trained models (not committed): `/home/prokophapala/git/dftbplus/debug/omm_local/npy/`
