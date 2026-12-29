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
| E69 | Can slaved tails make short orbitals accurate, with and without training? | core 1e-4 with tail nearly equals the long step (0.0225 / 0.0039 against 0.0220 / 0.0035 eV/Å) at 0.83 of its cost on ribbons, 0.99 on the stack; most failures traced to one term of the clean-up; few false candidates with bounding boxes (1.0 - 1.6x) | training improves the engine density by up to 40 % but does not make up for a smaller support: core u1e-3 (cost 0.60) stays 2 - 6x worse on small steps; not in the engine yet |
| E78 | Can atoms cross the surface of the sphere without a jump? | yes: atoms enter at R and leave 0.5 Å later (`fill_margin=0.5`): error with a rebuild every 10 geometries back to the value without rebuilds (0.0062 -> 0.0049), largest weight dropped 1.6e-3 -> 1e-5 or no block at all; no measurable price | the radial confinement is not needed: alone it helps little, with the margin nothing, at 1 eV it harms; radius 0.9 is 10 - 20 % cheaper, radius classes cost 30 - 50 % more terms |
| E77 | Are atom lists that are full inside their sphere, chosen by positions alone, stable where sparse frozen ones run away? | yes, if the pairs of groups are taken by geometry too (or tolerance 3e-6 instead of 3e-4): all 7 stack paths survive without `gain` (6 of them kill sparse frozen lists), largest gain outside 1e-4 eV; with the usual pair tolerance NaN after 5 - 13 geometries | error 0.0028 against 0.0038 on the ribbon, equal on stacks; device time 1.2 - 1.4x on ribbons, 1.7 - 2.8x on stacks; spheres of 0.8 x the radius are worse than sparse lists |
| E76 | Does a confinement potential at the edge keep frozen atom lists stable? (network not retrained) | no: at 0.03 - 10 eV, radial or as boundary layer, no setting stops the runaway on all stacks, strong ones fail earlier; the wanted atoms are mostly holes inside the sphere (12 of 14), not beyond its edge | nearly free on the ribbon for the radial shape up to 1 eV (0.0037 - 0.0043 against 0.0038), expensive as boundary layer; `gain=1e-3` stays the cure |
| E75 | Can the supports be settled after the cold start? | yes: two rounds of four steps and a rebuild at the first geometry bring the ribbon from 0.0065 to 0.0038 eV/Å (exact start in its own supports 0.0035), 0.0145 to 0.0121 at 0.04 Å steps; 0.02 - 0.2 s once | the stack does not change; does not replace `gain`; option `settle`, off, recommended 2 |
| E74 | Why do single groups run away on the stacks? | their supports are too old: they change only when atoms have moved by the skin, and slow paths go 25 geometries without that. New supports as soon as an orbital would gain > 1e-3 eV outside (`gain=1e-3`) stop it: all stacks with intact bonds run to the end, up to 300 geometries | off by default; a second failure remains on paths that squeeze bonds to 0.2 - 0.6 of their length (`.x4`, L2.5, L3, 345.L2), where the gap closes |
| E73 | Can a rebuild renew only the contacts and keep the atoms of the orbitals? | not on a fixed schedule: on the stack one skipped renewal is enough for a single group to run away, on ribbons every 2nd time works, every 4th gives NaN at 10 234 atoms | a rebuild gets 13 - 27 % cheaper, a geometry only about 2 %; option `members`, off |
| E72 | Can the groups be made compact (partners share atoms and lie within d)? | yes, d = 8 Å: no atom farther than 35 Å from its group's home (before up to 2685 Å), same blocks and pairs, same forces within the error of the step | rebuild 1 - 15 % cheaper; option `near`, off until confirmed; recommended as default |
| E71 | Do spheres work when frontier orbitals get a larger radius than deep ones? (static) | yes on the ribbon: two guessed radii 2.9x better than one; own radius per orbital equals today's supports at equal cost | stack: energy does not predict width and spheres hold 3 - 5x too many atoms; no dynamics yet |
| E70 | Does a rebuild through spatial cells beat the dense GPU route? | yes, by 10 - 30 %: 3.5 -> 2.5 ms at 762 atoms, 16.0 -> 13.8 at 10 234; lists and forces identical | now the default; the search for touching groups alone takes 0.1 ms, writing out the block products and the numeric tests take the rest |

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

### E69. Short orbitals with slaved tails, and spherical supports: static test, then training (2026-12-28)

**Part 1: static test and untrained network**
- **Question:** can a tail that is recomputed from the boundary residual at every geometry (IDEAS M8) give back the accuracy lost by a short core? Are spherical supports (M11) as good as supports chosen by amplitude? Code `scripts/LBO_ML/slaved_tail_test.py` (`static`, `path`, `terms`, `table`), logs `debug/omm_local/tails/`. No training. Force errors in eV/Å against exact diagonalization.
- **A tail used only for density and forces gives little:** 9 - 24 % of the short core's force error with the local solve, 18 - 38 % with today's network (`t_tail_8000`).
- **The tail must act back on the core** (core residual gets H T - S T A). Converged, with today's network, core eps 1e-3: stack 203 atoms 0.0615 -> 0.0048, ribbon 6x24 0.149 -> 0.050, ribbon 6x12 0.166 -> 0.059 (64 - 92 % of the error gone). Long support for comparison: 0.0013 and 0.0032. Cost proxy (terms of the lists, long support = 1): core 0.35 - 0.53, with tail and feedback 0.60 - 0.89.
- **One learned step per geometry, 150 geometries (paths of E60), not trained for this:** core 1e-3 (13 atoms), network tail + feedback: 0.0270 large / 0.0149 small steps, 2 of 16 small-step paths fail; without tail 0.0564 / 0.0453. Long single step 0.0220 / 0.0035. No short core reached the long step on small steps here; the failures are explained in part 2.
- **Hard spheres WITH ONE RADIUS FOR ALL ORBITALS are clearly worse than amplitude supports on the ribbon at equal size. The single radius was the cause, not the sphere: see E71.** (Force error of the optimum inside the support, no network used): sphere 5 Å (26 atoms per group) 0.560 against amplitude 3e-3 (25 atoms) 0.153; sphere 6 Å (34) 0.343 against 1e-3 (31) 0.067; sphere 7 Å (44) 0.231. With tail and feedback 0.183 against 0.063 at 25 atoms.
- **The loss sits in the long groups:** energy error per orbital, 6 Å sphere: long groups (aspect over 3 or reach over 15 Å, 168 orbitals) 17.5 meV, compact ones (441) 0.20 meV; amplitude 1e-3: 1.39 and 1.41. Compact groups are BETTER off in spheres. A hybrid (spheres for compact groups, shaped supports for the few long ones) was tested afterwards: it restores the accuracy of amplitude supports but gains nothing over them.
- Orbitals stay centred in the spheres on average; the worst ones put 13 - 34 % of their weight in the outer 1 Å at 4 - 6 Å.
- **Not expected:** the raw local equation for the tail is indefinite (the occupied space must be shifted up; 5 eV used); the network beats the local solve, so the local solve is not a ceiling; two shells add nothing.
- **Possible cause of the long groups in the engine, to check:** `group()` applied to 5 Å spheres left scattered groups with orbitals up to 45 Å from the group centre.
- **Missing:** several rows and sets, stage 1 for part of the paths; converged rows used at most 80 iterations.

**Part 2: trained kernels, 150 geometries** (`scripts/LBO_ML/train_tail.py`, logs `tt_*.log` in `debug/omm_local/tails/`)
- **Setup:** one kernel for the tail on the shell, one for the core update that sees H T - S T A, both started from `t_tail_8000`; loss on density, charges and forces over 4 consecutive geometries; each run at most 7.5 min. Test on the 16 + 16 paths of E60 and two ribbon paths of each kind. Force errors in eV/Å, `ex` with the exact inverse overlap, `eng` with the engine's density X (2 - O) Xᵀ.
- **Why short cores failed on small steps:** the clean-up before the step aims at a core overlap of 1 - dO, where dO is the overlap made by the tail. This term makes the orbitals grow slowly over 50 - 200 geometries. The stability probe (one electronic step) does not see it, and training makes it worse: on 139 small-step paths of the training set, 300 geometries, 8 fail untrained and 28 trained (core 1e-4). It is not a matter of delay: dO made anew at the same geometry fails as well.
- **Remedy: leave dO out of the clean-up (`do=0`).** No path of the tests fails any more, for all supports, trained or not (before: up to 6 of 16). `ex` gets worse by at most 0.003, on most sets it is equal or better; `eng` gets worse by up to 45 % on small steps. A stronger pull to the start orbitals (0.03 instead of 0.01) helps only some cores.
- **Results with `do=0`,** ex (eng), large | small steps; ribbon 6x24 ex, large | small; cost proxy ribbon 6x24 / stack 203 (long support = 1). `u`: the four orbitals of a group share the union of their atoms, at no extra cost because the lists are made per group anyway:

| core | atoms / orbital | untrained | trained | ribbon untrained | ribbon trained | cost |
|---|---|---|---|---|---|---|
| long, one step (reference) | long | 0.0220 (0.0713) / 0.0035 (0.0059) | - | 0.0608 / 0.0046 | - | 1 / 1 |
| u1e-4 | 23.2 | 0.0222 (0.0714) / 0.0042 (0.0073) | 0.0225 (0.0471) / 0.0039 (0.0067) | 0.0619 / 0.0091 | 0.0647 / 0.0079 | 0.83 / 0.99 |
| 1e-4 | 19.2 | 0.0225 (0.0725) / 0.0050 (0.0114) | 0.0241 (0.0468) / 0.0044 (0.0089) | 0.0635 / 0.0127 | 0.0675 / 0.0113 | 0.83 / 0.96 |
| u1e-3 | 17.7 | 0.0253 (0.0782) / 0.0105 (0.0231) | 0.0266 (0.0541) / 0.0081 (0.0169) | 0.0726 / 0.0329 | 0.0810 / 0.0274 | 0.60 / 0.92 |
| 1e-3 | 13.4 | 0.0283 (0.0857) / 0.0147 (0.0354) | 0.0302 (0.0592) / 0.0121 (0.0268) | 0.0893 / 0.0527 | 0.0897 / 0.0469 | 0.60 / 0.89 |
| 3e-3 | 10.9 | 0.0384 (0.1146) / 0.0303 (0.0739) | 0.0353 (0.0745) / 0.0246 (0.0537) | 0.1529 / 0.1075 | 0.1504 / 0.1038 | 0.50 / 0.91 |
| spheres, own radii (a3e-3 + 0.3 Å), all atoms stored | 21.5 | 0.0268 (0.0769) / 0.0099 (0.0203) | 0.0235 (0.0454) / 0.0090 (0.0163) | 0.0862 / 0.0436 | 0.0807 / 0.0407 | 0.52 / 1.23 |

- **What training gives:** the engine density gets 31 - 41 % better on large steps and 8 - 27 % on small ones; `ex` changes by -23 to +7 %. **It does not make up for a smaller support:** the amplitude rows keep the order of their support, trained or not. u1e-4 and u1e-3 were trained with `do=0`, the others with the term and tested without it.
- **Curves saturate after 500 - 1500 iterations** (2 - 7 min), gains on held-out paths 10 - 31 % (one run of core 1e-4 with a harder stability limit: none). Stopping used 18 held-out TRAINING paths, not the test paths.
- **The remedy was found on two of the test paths** (small-step ribbons), so failures were counted again on 137 other small-step paths of 300 geometries (training paths, forth and back; the trained kernels know their first 46 - 150 geometries). With the term: core 1e-4 untrained 8, trained 26; with it and pull 0.03: 0 and 0, but u1e-4 trained 3. **Without the term:** u1e-4 untrained 0; trained cores 4 of 822 (six kernels; three of the four on the path `mix65`). Without the term and with pull 0.03: 0 of 274 (two u1e-4 kernels); this costs accuracy on ribbons with small steps (core 1e-4: 0.0083 -> 0.0106 on 6x12, 0.0113 -> 0.0130 on 6x24).
- **Second seed of u1e-4 trained with `do=0`:** 0.0230 (0.0473) / 0.0039 (0.0067), ribbon 6x24 0.0671 / 0.0079, no failures: the same within 4 %.
- **Not done:** the kernel in the Rust engine; exact forces beyond 150 geometries; the smoothness of the energy when an atom enters or leaves a support. The cost numbers are counts of list terms, not times.

**Part 3: bounding volumes as broad phase, and how long an atom list lives** (`broad`, `member` in `slaved_tail_test.py`; exact orbitals, eps 1e-3 | 1e-4)
- **Few false candidates.** Candidates per pair of groups that really shares atoms, spheres: ribbon 6x24 1.19 | 1.12, stack 203 atoms 1.97 | 1.96; boxes along the axes 1.06 | 1.04 and 1.00 | 1.01; boxes on randomly turned systems 1.13 | 1.09 and 1.56 | 1.57. Boxes beat spheres on flat and stacked systems; part of the gain comes from the alignment. Spheres in radius classes add 5 - 10 %.
- With the engine's own supports, ribbon of 3066 atoms: spheres 1.28, boxes 1.19 (turned 1.23). One scattered group has a radius of 551 Å and touches all 1245 groups: such groups must be avoided (E70 found the same). A grouping that joins the closest pairs first keeps the largest radius at 17.5 Å instead of 58.5 Å (ribbon 6x24).
- Si nanocrystals (136 atoms, 11 - 13 Å): every group touches every other one; too small to test a broad phase.
- **Atom lists change little (exact orbitals, static count; NOT a proof that the engine may keep them).** In the engine one skipped renewal was enough for a group to run away on the stack (E73, E74: supports too old). The numbers here say only that few atoms change and that the average loss is small; the few orbitals that lose much decide the stability. On paths of 150 geometries 0.02 - 0.23 atoms per orbital enter or leave per geometry at 1e-3 (0.14 - 0.56 at 1e-4) with small steps; most of them hover at the threshold: leaving only below eps/3 reduces this to 0.002 - 0.05 (0.08 - 0.17). A list fixed at the start raises the weight lost outside it by up to 25 % within 150 geometries at 1e-3, by 11 - 83 % at 1e-4.
- **Contacts change even less:** 0 - 0.6 % of the pairs per geometry on small steps, up to 3.4 % on large ones; with fixed atom lists at most 0.9 %. A candidate list with a margin of 1 Å never had to be renewed in 149 geometries. The paths end at most 1 Å from the start.

### E70. Rebuild through spatial cells (2026-12-28)
- **Why:** the GPU rebuild of E68 searches atom neighbours over all pairs and keeps sets as dense bit matrices (user: use spatial partitioning as in the grid projector, `pyBall/OCL/Grid.py` `build_tasks_gpu`).
- **State:** `rebuild=gpu_cells` in `lmo_bench` (`lmo_cells.rs`, `omm_cells.cl`); cells of 3.38 Å built on the host, searches through the cells around each owner, sets as bits over the group's own neighbourhood, prefix sums on the GPU (3 host waits instead of about 20). **Now the default**; the dense route of E68 is `rebuild=gpu`, the host `rebuild=host`.
- **Result:** one rebuild 3.5 -> 2.5 ms (762 atoms), 5.7 -> 4.7 (3066), 16.0 -> 13.8 (10 234), stacks 5.6 -> 5.0 (3248) and 14.7 -> 12.8 (10 005). Tables by kernel and by class: Performance_Plan.md section 6.
- **Correct:** lists equal to the host's at every rebuild on five systems up to 10 234 atoms in the flows `net` and `terms`; forces bit-identical to the binary from before, supports identical.
- **Surprise: a few groups span the whole molecule.** The grouping puts leftover orbitals from anywhere into one group: 57 of 4157 groups at 10 234 atoms have orbitals more than 50 Å apart, the worst 2689 Å. One such group made every search look everywhere (the pair search took 4.4 ms). They are now listed apart and tested by every search. Any bounding volume (E71, Bounding_Volumes_Design.md) needs a grouping that forbids this.
- **The geometry is cheap, the numbers and the written-out products are not:** at 10 234 atoms the search for touching groups takes 0.10 ms (boxes) or 0.12 ms (boxes and spheres); the whole rebuild 12.7 ms of device time: geometry 1.7, numeric tests 5.3, writing out the products 5.4, transfers 0.2. One pass over a term list costs 0.4 ms.
- **Numeric supports change more than geometric ones:** 3 - 6 % of the blocks enter or leave at a rebuild (in 56 - 78 % of the groups; 10 234 atoms, three rebuilds); a sphere of 10 Å around the home atom, with about as many blocks, would change 1.1 - 1.8 %.
- **Runs do not compress the term lists:** only F, P (6.2 terms per run), N (2.6) and H (3.0, stacks) have runs; K, X, U, D, R have none (1.00). As (start, start, length) the lists take 373 MB instead of 373 at 10 234 atoms. Storing blocks in the order of space makes runs shorter (4.8), not longer.
- **Padding of groups:** single orbitals would need 73 % of the blocks on ribbons, 65 % on stacks.
- **Did not help:** exact candidates from a hash table of the atom rows (4.3 against 3.6 ms), two launches of the pair search below 1000 groups.
- **Check of mine (GPU shared with another training, 38 - 100 % busy):** repository files equal to the built copy; `check=1` at 3066 atoms with the default route: 6 of 6 rebuilds equal to a full host rebuild; the default route is the cell route. Geometry with a rebuild at 10 234 atoms, alternating: dense 34.9 and 60.1 ms, cells 34.7 and 28.6 ms (geometry alone 13.5 - 17.3 ms). **So "not slower" is confirmed; the gain of 14 % is smaller than the spread of my runs and not confirmed by me.**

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

### E72. Compact groups (2026-12-28)
- **Why:** E70 found groups of orbitals up to 2689 Å apart. No bounding sphere works with them.
- **Rule** (`near=d` in `lmo_bench`, `LmoConfig::near`, `lmo_topology.rs::group_near`): an orbital joins a group only if it shares atoms with it and its centre (weight c²) is within d of the first orbital's centre. Otherwise the group stays incomplete. Default 0 = the old grouping, forces bit-identical to the binary of E70 (762, 3066, 3248, 10 234 atoms).
- **Result, d = 8 Å:** largest sphere radius 1979 -> 32.5 Å (ribbon 10 234), 794 -> 9.8 Å (stack 10 005). Blocks of C and pairs within ±1 %. Incomplete groups: 2.9 - 4.2 %. d = 6 Å costs 0.4 - 4 % more pairs, d = 4 Å 4 - 14 % more.
- **Rebuild (device):** 4.29 -> 4.12 ms (3066), 12.3 -> 11.6 (10 234), 4.50 -> 4.00 (stack 3248), 12.1 -> 10.2 (stack 10 005); 762 unchanged. Geometry: terms within 1 %; no difference in time could be resolved under load.
- **Forces, d = 8 against the old grouping:** median rms 0.0005 - 0.0014 eV/Å, largest atom 0.014 - 0.136. For scale, 6 more electronic steps change the forces by rms 0.005 - 0.013, at most 0.02 - 0.43. Energy within 0.02 meV/atom. There is no exact reference in `lmo_bench`, these are differences only. **Against exact forces** (table in E74): the error changes by at most 0.0003 eV/Å where the run is healthy (378 and 406 atoms, steps of 0.02 and 0.04 Å), so `near=8` costs no accuracy.
- **Preferring partners of similar length** (`alike` = 1, 3): no gain, more incomplete groups and pairs; one run ended with a residual of 0.53 eV (stack 10 005, d = 6, `alike` = 1; 0.20 without).
- **Empty lanes are safe:** the empty columns stay exactly 0 in every run and geometry; `check=1` passes on all five systems.
- **Spheres:** with compact groups they touch in 1.48x (ribbons) and 3.0x (stacks) as many pairs as the tolerance test keeps (old grouping 2.2x and 4.5x at 10 000 atoms). Radii rounded up to 4 / 6 / 8 / 11 / 16 / 22 / 32 Å: 1.75x and 3.4x. 4 - 11 Å alone is not enough for ribbons: a quarter of the groups (pi orbitals) has radii of 16 - 32 Å.

### E73. Contacts without membership (2026-12-28)
- **Question:** a rebuild that keeps the atoms of every group and renews only neighbours, blocks of H C, pairs and terms (`members=k`: atoms chosen anew at every k-th rebuild, 0 = never), with the tolerance test or with all pairs that share an atom (`all_pairs=1`).
- **Gain is small.** Device time of a rebuild: 2.28 -> 1.98 ms (762), 4.29 -> 3.23 (3066), 12.3 -> 9.5 (10 234). There is one rebuild in 10 - 16 geometries, so this is about 2 % of the total time.
- **All pairs is a loss:** 1.4x (ribbons) and 2.1x (stacks) as many pairs, 14 % and about 50 % more terms, geometry 10 - 27 % and 31 - 69 % slower. The forces do not change (rms ≤ 0.0001): the tolerance test drops nothing that matters while the atoms are renewed at every rebuild.
- **Accuracy, change of forces against renewal at every rebuild** (ribbons, median rms): every 2nd 0.002, every 4th 0.004 - 0.009, never 0.004 - 0.007 eV/Å, similar to the error of the step. At the second rebuild interval already 0.008 - 0.011.
- **But it is not stable.** Never renewed, 10 234 atoms: NaN at geometry 39 (also with every 4th). Stack 3248: the largest gain outside the supports doubles per geometry after the first skipped renewal, 0.006 -> 0.35 eV in 7 geometries, energy off by 0.73 meV/atom.
- **The runaway is local:** one group at a time. On the ribbon it needs a dropped pair: the same run with all pairs has no runaway (10 234 atoms: 0.001 instead of 9 eV; 3066: 0.002 instead of 0.2). On the stack it happens with all pairs too.
- **The known NaN of the stacks with 0.08 Å steps** (geometry 11 and 12) are neither the pair test nor the grouping: same geometry with `all_pairs=1` and with `near=8`. There too one group runs away, 0.002 -> 0.18 -> 10 eV in the last geometries.
- **New diagnostic** `quality=1`: per geometry energy, residual inside, largest gain outside the supports and its group.

### E74. Why single groups run away (2026-12-28)
"Gain" = largest energy an orbital would win on one atom outside its support, the quantity that a rebuild tests against `eps`. There are two different failures.

**First failure: supports too old.** Smallest case: 14 base pairs (406 atoms), steps of 0.04 Å, seed 1, NaN at geometry 56.
- **Anatomy.** One pi orbital near the gap (-6 eV) grows onto the next molecule; the three other orbitals of its group stay healthy. Gain 7.5e-4 eV at geometry 13, 0.14 at 26, 2 at 35. The overlap errors follow: largest one 0.01 when the growth starts, 0.4 at geometry 37. The NaN comes at the end, when this orbital meets one that is not in its pair list (overlap 1e-4 -> 0.4).
- **Slow motion is the bad case.** Supports are renewed only when atoms have moved by the skin. `stack112.long` (steps of 0.02 Å) has no rebuild before its NaN at 26, the faster `.x2` has one and passes.

| Change, 14 base pairs | Result |
|---|---|
| none | NaN at 56 |
| new supports every 1, 5, 10 or 20 geometries | healthy to the end (108), gain ≤ 0.004 eV |
| new pairs and neighbours every geometry, old supports | no NaN, but the same runaway (gain 2 eV): the pairs cause only the last stage |
| all pairs | runaway later (0.9 eV) |
| new supports once, at geometry 1 / 5 / 10 | healthy / healthy but growing / NaN at 70. On 28 pairs and on 3248 atoms once is never enough |
| three pushes instead of one | healthy here, not on 28 pairs (gain 42 eV) |
| learned step x 0.8 / 0.6, stronger pull | later NaN (78 / 101 / 75) |
| fixed charge factor 0.3 | no NaN, runaway stays (0.9 eV) |
| `eps` 1e-6 (larger supports) / 1e-4 | NaN at 55 / healthy: size is not the point |
| atoms stopped at geometry 15 | still grows, 9 % per step; energy RISES by 16 meV/atom, so it is an unstable iteration, not a lower state |

- **Cure, option `gain` (off):** every `gain_every` = 2 geometries after a rebuild the gain is measured; above the limit the supports are renewed before the next geometry. No clamping, no reset.

| Path | Without: geometries, largest gain [eV] | `gain=1e-3` |
|---|---|---|
| 14 / 28 base pairs, 0.04 Å | NaN at 56 / 98 | 298 / 298 of 298, 0.002 / 0.003 |
| 56 / 112 base pairs, 0.04 / 0.03 Å | NaN at 26 / 26 | 198 / 198 of 198, 0.001 / 0.002 |
| 3248 `.long` | NaN at 26 | 64 of 64, 0.003 |
| 10 005 `.long` | NaN at 27 | 64 of 64, 0.002 |
| 7 / 14 base pairs, 0.02 Å | 200 / 300, but 0.74 / 0.18 | 200 / 300, 0.002 / 0.001; energy 0.8 meV/atom lower |
| 10 234 ribbon, `members=0` | NaN at 39 | 68 of 68, 0.001 |
| 3248 `.x2`, `members=0` | 20 of 20, 0.35 | 20 of 20, 0.005 |
| 3248 / 10 005 `.x4` | NaN at 11 / 12 | NaN at 12 / 12 |

- **Limit and interval.** 3e-4 to 1e-2 eV all work on 14 pairs. The gain can grow 2.5x per geometry: with a look every 5 geometries it reaches 0.03 eV before the renewal, with every 2nd 0.003.
- **Cost.** One look: 0.5 ms of device time (3000 atoms), 2 ms (10 234) and one synchronization, so about 6 % of a geometry with a look at every 2nd. Wall times were taken under full load of the GPU and do not resolve this. Extra rebuilds: 3 - 11 in 200 - 300 geometries.
- **Ribbons:** forces with the option are byte-identical at 762 and 3066 atoms, it never triggers there. On the stack 3248 `.x2` forces change by 0.003 - 0.010 eV/Å rms; exact forces for smaller systems see below.

**Second failure: squeezed molecules.** On `.x4`, L2.5, L3 (3248) and 345.L2 the residual INSIDE the supports doubles per geometry while the gain is still small. New supports and all pairs at every geometry do not help.
- These paths squeeze bonds: around the failure the shortest bond of the system has 0.2 - 0.4 (`.x4`) and 0.54 (345.L2) of its first length, on L3 0.42 a little later; on `.long` 0.8. L2.5 not measured, it lies between L2 and L3.
- The gap closes there (exact diagonalization of the four molecules around the failure): `.x4` 1.7 -> 0.02 eV at geometry 6, 345.L2 1.1 -> 0.06 at geometry 12; on `.long` it stays above 1.3 eV. In both cases this is before the residual grows.
- Likely, not proven: after the gap has closed the carried orbitals sit in the wrong states. A small gap alone is not enough: 3248 L2 also has molecules with 0.03 eV and survives. **These paths should not be used as stability tests.**

**Open:** why exactly the iteration is unstable for an orbital with old supports. A shorter step slows it down but does not stop it, so it is not the overshoot of E45 alone. Not tested: longer runs than 300 geometries, real molecular dynamics, the learned step alone (with the network set to zero every run fails at 21, which says nothing).

**Check of mine:** 14 base pairs (406 atoms), `frames=299 step=0.04 seed=1 flow=net extra=0 energy=0 quality=1`: without the option NaN at geometry 56 (gain 5e8 eV at geometry 55, 1 rebuild); with `gain=1e-3` all 307 geometries (with warm-up), largest gain 0.0020 eV, last residual 0.15 eV, 7 rebuilds. `check=1` at 3066 atoms with defaults: 6 of 6. Repository files equal to the built copy. Not checked by me: the larger stacks, the cost of the test. **Forces against exact ones, my own run** (`exact_forces.py ref` and `cmp`, own reference file, same path, rms / largest in eV/Å): defaults 0.0137 / 0.059 at geometry 20, 0.106 / 1.16 at geometry 35, NaN at 56; `gain=1e-3` 0.0127 / 0.043 at 20, 0.0137 / 0.063 at 35, 0.0123 / 0.049 at 150. Equal to the agent's table.

**Force errors against exact forces** (`scripts/LBO_ML/exact_forces.py`, added later the same day). Reference: self-consistent DFTB by diagonalization in f64 on the CPU at the same positions. The engine makes one step per geometry. Rms error in eV/Å, mean over 6 geometries along each path:

| Option | Stack 406, 0.02 Å | Stack 406, 0.04 Å | Ribbon 378, 0.02 Å | Ribbon 378, 0.04 Å |
|---|---|---|---|---|
| defaults | NaN at 57 | NaN at 56 | 0.0065 | 0.0145 |
| `near=8` | NaN at 49 | NaN at 66 | 0.0065 | 0.0145 |
| `gain=1e-3` | 0.0050 | 0.0152 | 0.0065 | 0.0145 |
| both | 0.0050 | 0.0152 | 0.0065 | 0.0145 |
| `gain=3e-3` | - | 0.0155 | - | 0.0145 |
| `gain=3e-4` | 0.0049 | 0.0151 | 0.0065 | 0.0134 |
| `gain=1e-4` | - | 0.0151 | - | 0.0128 |
| one renewal after the start (`once=1`), `near=8`, `gain=1e-3` | - | 0.0152 | 0.0053 | 0.0133 |
| new supports every geometry | 0.0049 | 0.0151 | 0.0046 | 0.0124 |

- **Before the NaN the defaults are already wrong:** stack, 0.04 Å: 0.014 at geometry 20, 0.106 (largest atom 1.16) at 35, where the run still looks normal. With `gain=1e-3`: 0.013 and 0.014 (0.06).
- **The error comes from the length of the step,** not from these options: 0.005 at 0.02 Å and 0.015 at 0.04 Å on the stack. It does not grow along the path up to geometry 290.
- **The limit hardly matters on the stack,** but the number of extra rebuilds does: 2 / 3 / 11 / 54 in 299 geometries for 3e-3 / 1e-3 / 3e-4 / 1e-4; 6 against 10 in 64 geometries for 1e-3 / 3e-4 at 10 005 atoms.
- **Check of the reference:** forces against differences of the energy within 4e-5, against the older Python reference (GPU) within 0.0002 eV/Å. The known 0.0029 (378 atoms, 0.02 Å) is reproduced by the Python engine.
- **The Rust engine is worse there, 0.0065: it is the cold start, not the step.** Python starts from exact orbitals, Rust from Lewis orbitals. Rust with exact start orbitals: 0.0058 in the supports of its cold start, 0.0035 in supports chosen for the exact orbitals. So the cold start leaves the wrong atoms in the supports, and on a ribbon `gain=1e-3` does not see it (gain stays below the limit). One renewal after the start removes a part. **The accuracy given for the Python engine must not be quoted for Rust with a Lewis start.**
- **Cost of one look, device time, under load:** 0.12 ms at 406 atoms, 0.57 ms at 3066, that is 26 % and 14 % of a geometry; half of that per geometry with a look at every 2nd. The 6 % above holds only for large systems.

### E75. Supports settled after the cold start (2026-12-28)
- **Caveat first: there is no network for the cold start on this machine.** The parameter files used (`params_one_s0.5.bin` for ribbons, `s0.35` for stacks) hold the trained network for paths, but in the part for the cold start all output layers are zero. What remains are the 14 numbers with a step shortened to 0.5 (0.35). The trained weights (`cold_only.pt`) are missing. With them the cold start may be better and settling may gain less.
- **Option `settle=k`** (`LmoConfig::settle`, `settle_steps` = s, default 4; off): after the cold start up to k rounds of s electronic steps at the first geometry with the network for paths, each followed by a normal rebuild. It stops when the gain outside is below the limit and the rebuild changed less than 0.5 % of the blocks. Then the path starts with an empty history.

Mean rms force error against exact forces, 6 geometries per path [eV/Å]; stack with `gain=1e-3`:

| Rounds x steps | Ribbon 378, 0.02 Å | Ribbon 378, 0.04 Å | Stack 406, 0.02 Å | Stack 406, 0.04 Å | Blocks, ribbon | Blocks, stack |
|---|---|---|---|---|---|---|
| off | 0.0065 | 0.0145 | 0.0050 | 0.0152 | 9683 | 4953 |
| 1 x 1 | 0.0049 | 0.0129 | 0.0052 | 0.0152 | 9919 | 5637 |
| 1 x 4 | 0.0042 | 0.0124 | 0.0052 | 0.0152 | 9978 | 5524 |
| 2 x 2 | 0.0040 | 0.0123 | 0.0052 | 0.0152 | 10022 | 5540 |
| **2 x 4** | **0.0038** | **0.0121** | 0.0052 | 0.0152 | 10038 | 5394 |
| 2 x 8 | 0.0038 | 0.0122 | 0.0050 | 0.0152 | 9981 | 5334 |
| 4 x 2 | 0.0038 | 0.0122 | 0.0052 | 0.0152 | 10033 | 5472 |
| 4 x 4 (3 used on the 0.02 Å ribbon, 4 on the stack) | 0.0037 | 0.0121 | 0.0052 | 0.0152 | 10030 | 5379 |
| 4 x 8 (3 used on the 0.02 Å ribbon, 4 on the stack) | 0.0037 | 0.0121 | 0.0050 | 0.0152 | 9969 | 5325 |
| exact start orbitals, their own supports | 0.0035 | - | - | 0.0152 | 10011 | 4866 |

- **Ribbon:** nine tenths of the way to the exact start. The atoms missing against the supports of the exact orbitals fall from 4.5 to 2.0 % of the blocks. More does not help: 3 rounds of 30 steps stay at 0.0037. With the exact start plus settling: 0.0035. The Python engine has 0.0029; the difference that is left is not explained.
- **Stack:** its supports were right from the start (1.2 % missing), so there is nothing to gain; exact start orbitals give the same error. The changes of 0.0002 at 0.02 Å are of no use either way. Settling adds 8 - 9 % blocks that the exact choice does not have. The error there is that of the single step.
- **Does not replace `gain`.** Settled (`settle=4`) but without `gain`, all five stacks tried still end in NaN: geometry 287 and 218 (406 atoms, 0.04 and 0.02 Å), 62 (812), 39 (3248), 28 (10 005).
- **Large systems, 4 steps per round** (device time per geometry, four runs each in turn, GPU at 87 - 99 % load by other work, so medians within 10 - 30 % say nothing):

| Atoms | Blocks before / after 2 / after 4 rounds | Setup added, 2 / 4 rounds | Kernels per geometry, best of 4: off / 2 / 4 |
|---|---|---|---|
| 3066 ribbon | 82 432 / 86 068 / 86 066 | 55 - 75 / 92 - 142 ms | 4.3 / 4.2 / 4.3 ms |
| 10 234 ribbon | 274 799 / 287 010 / 287 065 | 137 - 183 / 380 - 603 ms | 16.1 / 14.4 / 18.2 ms |
| 10 005 stack | 145 224 / 152 461 / 151 789 | 118 - 338 / 231 - 474 ms | 9.3 / 9.1 / 10.8 ms |

- All four rounds are used at these sizes with `settle=4`. The blocks grow by 4 - 5 %; a slower geometry could not be resolved, a few percent must be expected.
- **All options together** (`near=8 gain=1e-3 settle=2`): 0.0038 and 0.0122 on the ribbon, 0.0152 on the stack (0.04 Å), as without `near`.
- **Checks:** defaults byte-identical at 762, 3066 and 3248 atoms; `check=1` at 3066: 6 of 6 with defaults, 8 of 8 with `settle=2`.
- **Check of mine, on another path** (ribbon 378, `frames=150 step=0.02 seed=1`, own exact reference; rms / largest in eV/Å at geometries 20, 80, 140): off 0.0075 / 0.021, 0.0076 / 0.021, 0.0119 / 0.029 (mean 0.0090); `settle=2 settle_steps=4` 0.0052 / 0.013, 0.0052 / 0.015, 0.0079 / 0.019 (mean 0.0061), blocks 9611 -> 9941, 10.9 ms. **The gain is confirmed (a third of the error here, 42 % on the agent's path); the absolute error depends on the path**, so 0.0038 is not a general number.

### E76. Confinement at the edge of frozen atom lists, without retraining (2026-12-28)
- **Question:** does a potential that makes the weight vanish at the edge of an orbital's atom list stop the runaway of E73/E74, so that the list can stay?
- **Term:** E = 2 λ Σ f |C|² (two electrons per orbital, λ = potential per electron), λ f C added to the residual of every step; f per block, fixed as long as the atom list stays. Options of `lmo_bench`, off by default: `confine` = λ; `width` = w (radial: f = ((d - R0) / (R - R0))², R0 = R - w) or `border` = reach (boundary layer: f = 1 on atoms with a neighbour outside the list within the reach; `second` = 0.25 on the next layer). Not in the reported energy. No force term for f moving with the atoms: rms at most 0.001 - 0.01 eV/Å for λ = 0.03 - 0.3, radial.
- **Two extra variants,** because the plain term also hits the orbitals' own atoms (one orbital has 55 - 100 % of its weight on penalized atoms): `spare=1` no penalty on home atoms, `own=1` the term also enters the orbital energies A_gg (without it the residual shrinks such an orbital). Neither changes the outcome.
- **Boundary layer with the reach of H (5.35 Å), as proposed, is no boundary:** f > 0 on 99.9 % of the blocks, NaN at the start. Used instead: 1.7 Å (bonded neighbours; 28 % of the blocks) and 3 Å (54 %).
- **Setup:** `settle=2 near=8 members=0`, `gain` off. On the 406 and 812 atom paths no atom moves by the skin, so there the default lists are frozen as well.

**1. Is the runaway stopped?** Geometry of the NaN of 298 (- = none; in brackets largest gain outside the lists if it stayed finite) at 0.04 Å steps:

| | 406 atoms | 812, seed 2 | seed 1 | seed 3 | seed 4 | seed 5 | 3248 (63 geom.) | 10 005 (63 geom.) |
|---|---|---|---|---|---|---|---|---|
| no confinement | - (0.5) | 184 | 241 | 80 | - (0.004) | 54 | 19 | 25 |
| **`gain=1e-3`** | **- (0.002)** | **- (0.003)** | **- (0.002)** | **- (0.002)** | **- (0.003)** | **- (0.002)** | **- (0.002)** | **- (0.004)** |
| radial 1.5 Å, 0.3 eV | - (0.7) | 145 | 243 | 76 | - (0.004) | 52 (gain infinite) | 17 (spare, own) | 23 (spare, own) |
| radial 1.5 Å, 1 eV | 284 | 115 | 160 | 74 | 138 | 52 | | |
| radial 3 Å, 0.3 eV | 283 | - (0.07) | 220 | 71 | - (0.007) | 53 | 18 | 24 |
| border 1.7 Å, 0.1 eV | - (0.07) | 112 | 146 | 71 | - (0.02) | 54 | | |
| border 3 Å, 0.03 eV | - (0.2) | - (0.15) | - (0.15) | 74 | - (0.004) | 56 | 18 | 24 |

- **No.** Radial from 3 eV on and boundary layer from 1 eV on fail on both stacks tested, nearly always earlier than without the term. Single survivors at weak λ keep a gain of 0.07 - 0.7 eV, far above the healthy 0.002 - 0.004. The best one (border 3 Å, 0.03 eV) does not help at 3248 and 10 005 atoms.
- **Why:** on seed 2 the wanted atoms (14 different pairs of group and atom) lie 1.3 Å (median) from an atom of the list, 12 of 14 inside its sphere, 9 of 14 on another molecule on which the list already has atoms in 7 cases. The list has **holes**; the orbital does not push over the outer edge. The gain at geometry 20 is the same 0.007 eV for every radial λ up to 1 eV.
- **It is also the iteration:** with the atoms stopped at geometry 20, 60 or 100, λ = 1 eV still diverges and no confinement does not. With atoms stopped at 60 and a quarter of the learned step both converge to the same gain of 2e-4 eV. A quarter of the step along the path is no cure (NaN at 81).

**2. What does it cost?** Mean rms force error against exact, 6 geometries [eV/Å]; ribbon 378 at 0.02 Å, `settle=2`, reference 0.0038 (energy +0.06 meV/atom):

| λ [eV] | radial 1.5 Å | radial 3 Å | border 1.7 Å | border 1.7 Å, second layer 0.25 | border 3 Å |
|---|---|---|---|---|---|
| 0.03 | 0.0037 | 0.0037 | 0.0091 | 0.0088 | 0.0064 |
| 0.1 | 0.0037 | 0.0037 | 0.0243 | 0.0227 | 0.0183 |
| 0.3 | 0.0037 | 0.0038 | 0.0557 | 0.0482 | 0.0621 |
| 1 | 0.0038 | 0.0043 | 0.129 | 0.123 | 0.249 |
| 3 | 0.0039 | 0.0060 | NaN | NaN | NaN |

Stack of 406 at 0.02 Å (survives without the term; the runs listed here survive too, border 1.7 Å with second layer at 0.3 eV and border 3 Å from 0.1 eV on do not; reference and `gain=1e-3` 0.0052): radial 1.5 Å 0.0053 / 0.0053 / 0.0055 for 0.03 / 0.1 / 0.3 eV, radial 3 Å 0.0053 / 0.0055 / 0.0071, border 1.7 Å 0.0072 / 0.0151 / 0.0346.

**3. Radial or boundary layer?** Radial: nearly free up to 0.3 eV. On the ribbon the boundary layer costs 2 - 16 times the error up to 0.3 eV, because it hits atoms near the centre (2 % of the weight on the ribbon, against 2e-5 for radial 1.5 Å). Neither prevents the runaway.

- **Conclusion:** the experiment does not support "confine and freeze the list" with lists chosen by numbers. It does not refute a retrained network, nor lists that are full inside their sphere, where the wanted holes would not exist (**not tested**; costs more blocks, E71).
- **Rebuilds saved:** none, no setting qualified. `gain=1e-3` made 5 extra rebuilds in 63 geometries at 3248 and at 10 005 atoms, 2 - 6 in 298 at 406 - 812.
- **Checks:** defaults byte-identical at 762, 3066 and 3248 atoms; `check=1` at 3066: 6 of 6 with defaults, 8 of 8 with confinement.

### E77. Atom lists that are full inside their sphere, chosen by geometry alone (2026-12-28)
- **Question:** E76 found that the orbitals want atoms in holes inside the sphere of their list. Is a list without holes stable when it is not adapted to the orbitals?
- **Option** `fill=<factor>` (0 = off): after the cold start and `settle` the sphere of a group has its centre at the mean of the home atoms (it moves with them) and the radius factor x (distance of the farthest atom of the numeric list). The list is every atom inside, renewed from positions at every rebuild; new blocks start at zero; no residual, no `gain`. `fill_near=1`: only atoms of bonded fragments that the numeric list touched. The radius is fixed at the start and still comes from the numeric list. No radius classes were tried.
- **All runs** `settle=2 near=8`, one path per case, substitute weights, GPU shared with another program.

**0. The pairs of groups must follow the geometry too.** With the usual tolerance test of the pairs (3e-4) full lists die at geometry 5 - 13 (406 and 812 atoms): the orbitals grow on the new atoms into pairs that are not in the list, so their overlap is not corrected. With all pairs that share an atom (`all_pairs=1`) or `pair_tol=3e-6` they are stable; 3e-5 fails at 6. Control: sparse frozen lists with `all_pairs=1` still run away (812 atoms seed 2: NaN at 294 instead of 184; 406 atoms: gain 0.5 eV). Both parts are needed.

**1. Stability at 0.04 Å: geometry of the failure (largest gain outside the lists, eV); "-" = survives (298 geometries; 63 at 3248 and 10 005).** No rebuild was needed on these paths, so the full lists were frozen as well.

| path | sparse, frozen | sparse + `gain=1e-3` | full 1.0, all pairs | full 1.0, fragments, all pairs | full 0.8, all pairs |
|---|---|---|---|---|---|
| 406 seed 1 | - (0.5) | - (2e-3) | - (8e-5) | - (8e-5) | - (2e-2) |
| 812 seed 1 | 241 | - | - (1.1e-4) | - (1.1e-4) | - (0.25) |
| 812 seed 2 | 184 | - (3e-3) | - (7e-5) | - (7e-5) | - (0.11) |
| 812 seed 3 | 80 | - | - (1.6e-4) | - (1.6e-4) | - (2e-2) |
| 812 seed 5 | 54 | - | - (1.2e-4) | - (1.2e-4) | - (0.25) |
| 3248 | 19 | - (2e-3) | - (7e-5) | - (7e-5) | NaN at the start |
| 10 005 | 25 | - (4e-3) | - (1.0e-4) | - (1.0e-4) | not run |

Fragments with `pair_tol=3e-6` instead of all pairs: the same gains at 3248 and 10 005. With a forced rebuild every 10 geometries 812 seed 2 survives as well (gain up to 1e-2 after a rebuild).

**2. Force error against exact [eV/Å], mean rms of 6 geometries**

| case | sparse frozen | sparse + gain | full 1.0 | full 1.0, fragments, 3e-6 | full 0.8 | full 1.0 + confinement 0.3 eV |
|---|---|---|---|---|---|---|
| stack 406, 0.04 Å | 0.0169 | 0.0152 | 0.0152 | 0.0151 | 0.0196 | 0.0152 |
| stack 406, 0.02 Å | 0.0052 | 0.0052 | 0.0049 | 0.0049 | 0.0104 | not run |
| ribbon 378, 0.02 Å | 0.0038 | 0.0038 | 0.0028 | 0.0028 | 0.0057 | 0.0028 |

- Mean energy error, full against sparse + gain: 0.018 / 0.050 meV per atom (stack, 0.02 Å), 0.023 / 0.061 (ribbon).
- **Weak point:** the surface is sharp. With a rebuild every 10 geometries the stack at 0.02 Å goes from 0.0049 to 0.0062 (largest component 0.036 -> 0.099), sparse + gain stays at 0.0050. Radial confinement (1.5 Å) helps a little: 0.0059 at 0.1 eV, 0.0057 at 0.3 eV. Without rebuilds it changes nothing (tested at 406 and 812). A margin between entering and leaving was not tested.

**3. Price** (device time of the kernels per smooth geometry; two runs each, one at 10 234)

| system | lists | blocks of C | of H C | pairs | terms | GPU buffers [MB] | device [ms] |
|---|---|---|---|---|---|---|---|
| stack 406 | sparse + gain | 5468 | 20 204 | 6511 | 1.24 M | 55 | 0.50 |
| | full | 12 100 | 26 169 | 16 271 | 3.90 M | 106 | 1.11 |
| | full, fragments, 3e-6 | 10 592 | 22 728 | 9846 | 2.52 M | 84 | 0.87 |
| ribbon 3066 | sparse + gain | 91 198 | 165 711 | 83 843 | 21.4 M | 858 | 4.2 - 4.3 |
| | full | 114 977 | 164 952 | 117 024 | 30.4 M | 933 | 5.8 |
| | full, fragments, 3e-6 | 114 958 | 165 136 | 101 410 | 29.0 M | 932 | 5.6 |
| stack 3248 | sparse + gain | 45 670 | 174 709 | 54 648 | 10.7 M | 485 | 2.8 |
| | full | 105 313 | 230 978 | 150 006 | 37.1 M | 927 | 7.8 - 7.9 |
| | full, fragments, 3e-6 | 91 040 | 198 231 | 86 347 | 23.1 M | 714 | 4.7 - 5.3 |
| ribbon 10 234 | sparse + gain | 304 083 | 554 303 | 281 745 | 71.4 M | 2870 | 14.7 |
| | full | 383 426 | 552 183 | 394 077 | 101.2 M | 3123 | 19.5 |
| | full, fragments, 3e-6 | 384 557 | 553 188 | 340 295 | 97.0 M | 3118 | 18.1 |

Stack of 10 005 (counts only): 35.8 M terms sparse, 127.4 M full, 74.2 M with fragments and 3e-6; buffers 1669 / 3097 / 2285 MB. On a ribbon the restriction to fragments has no effect (one fragment); its gain there is that of the pair tolerance.

**4. Rebuild** (device busy, ms): 406: 2.2 sparse, 2.4 full; 3066: 4.2 -> 3.7; 3248: 4.0 -> 4.9; 10 234: 11.7 -> 11.2. The choice of atoms itself falls from 2.2 ms (residual on the blocks of H C and weights) to 0.1 ms at 10 234, but the longer lists cost it back (matching 2.6 -> 3.8 ms). Need on the paths: only when atoms leave the skin, 0 on the stacks, 3 in 40 on the ribbons (2 - 3 with sparse lists); sparse lists need 2 - 6 more on the stacks for `gain`.

- **Judgement:** ribbons: full spheres are a reasonable choice, 1.2 - 1.4x the time for a quarter less error and no look at the gain. Stacks: sparse lists + `gain` stay the better engine, the same error at 0.35 - 0.6 of the device time. Full lists by fragments are the robust fallback there.
- **Checks:** the lists against the positions, atom by atom, at the start of every run and with `check=1` after every rebuild (812 atoms, 20 rebuilds equal to the host's lists; 11 of 11 at 3066); defaults byte-identical at 762, 3066, 3248 and `settle` at 378; `check=1` with defaults 6 of 6.
- **Check of mine (E77):** 812 atoms seed 2, 0.04 Å, `settle=2 near=8 fill=1 all_pairs=1`, no `gain`: all 307 geometries, largest gain outside 7.4e-5 eV (frozen sparse lists fail at 184). Ribbon 378, my own path and reference (`frames=150 step=0.02 seed=1`), rms at geometries 20 / 80 / 140: no settle 0.0075 / 0.0076 / 0.0119, settle 0.0052 / 0.0052 / 0.0079, full spheres 0.0037 / 0.0038 / 0.0052 eV/Å; blocks of C 9941 -> 12 640, pairs 4377 -> 5998. `check=1` at 3066 with defaults: 6 of 6. Not checked by me: times, the large stacks, the forced rebuilds.

### E78. A margin between entering and leaving the sphere (2026-12-28)
- **Question:** E77 lost accuracy when atoms cross the sharp surface at a rebuild. Does a margin or the radial confinement make that smooth?
- **Options:** `fill_margin=m`: an atom enters at R and leaves beyond R + m. `fill_class=1`: R rounded up to 4 / 6 / 8 / 11 / 16 / 22 / 32 Å. `drops=1`: weight of the blocks that leave. The confinement needed one change for full lists: f was not limited beyond R (it rose above 1), now it is 1 there. f is still renewed only at a rebuild.
- **Paths:** stack 406 at 0.02, 0.04 and 0.08 Å with a rebuild forced every 10 geometries; ribbon 378 at 0.04 Å, 169 geometries. The synthetic motion oscillates and never leaves the skin of 0.4 Å, so the ribbon ran with `skin=0.15` (10 natural rebuilds). Because atoms on these paths come back, one more path: stack 406 at 0.03 Å with every second base pair sliding by 1.5 Å (3 natural rebuilds, atoms leave for good). All `settle=2 near=8 all_pairs=1`, factor 1.0 unless noted.
- **Jump:** the plain change between neighbouring geometries is dominated by the motion (stack 0.02 Å: median 160 meV and 1.9 eV/Å with or without a rebuild) and shows nothing. So the table gives the change of (run minus a run without rebuilds; on the sliding path minus one with 1.2 x the radius and margin 2 Å).

**1. Error, and jump at rebuilds against ordinary neighbours** (rms / largest force error, eV/Å; dE of the whole system in meV and largest dF in eV/Å, median / largest)

| path | lists | rms | largest | largest weight dropped | dE at rebuilds | dE ordinary | dF at rebuilds |
|---|---|---|---|---|---|---|---|
| stack 0.02 Å | full, no rebuild | 0.0049 | 0.036 | - | - | - | - |
| | sparse + gain | 0.0050 | 0.034 | 1.8e-6 | 0.9 / 1.9 | 0.14 / 2.5 | 0.008 / 0.039 |
| | full, no margin | 0.0062 | 0.099 | 1.6e-3 | 4.6 / 35 | 0.36 / 24 | 0.010 / 0.099 |
| | margin 0.5 | 0.0049 | 0.036 | none leaves | 0.7 / 1.3 | 0.12 / 1.1 | 0.006 / 0.010 |
| stack 0.04 Å | sparse + gain | 0.0152 | 0.125 | 1.6e-6 | 4.8 / 21 | 0.55 / 9.4 | 0.013 / 0.092 |
| | full, no margin | 0.0154 | 0.128 | 1.5e-3 | 11 / 59 | 0.79 / 43 | 0.019 / 0.086 |
| | margin 0.5 | 0.0152 | 0.128 | none leaves | 4.9 / 10.5 | 0.39 / 8.8 | 0.012 / 0.020 |
| stack 0.08 Å | sparse + gain | 0.0855 | 0.605 | 1.5e-6 | 25 / 72 | 12 / 109 | 0.055 / 0.128 |
| | full, no margin | 0.0856 | 0.595 | 1.9e-3 | 10 / 60 | 11 / 100 | 0.042 / 0.132 |
| | margin 0.5 | 0.0855 | 0.595 | none leaves | 11 / 49 | 11 / 99 | 0.039 / 0.070 |
| ribbon 0.04 Å | sparse + gain | 0.0141 | 0.055 | 1.6e-6 | 6.2 / 25 | 5.2 / 29 | 0.012 / 0.029 |
| | full, no margin | 0.0140 | 0.057 | 3.4e-5 | 2.8 / 7.5 | 1.9 / 18 | 0.0014 / 0.0035 |
| | margin 0.5 | 0.0141 | 0.056 | none leaves | 0.4 / 13 | 1.5 / 21 | 0.0013 / 0.0074 |
| sliding stack | sparse + gain | 0.0071 | 0.050 | 1.5e-6 | 0.5 / 6.5 | 0.41 / 7.0 | 0.018 / 0.068 |
| | full, no margin | 0.0074 | 0.072 | 1.6e-3 | 22 / 34 | 0.15 / 25 | 0.028 / 0.075 |
| | margin 0.5 | 0.0070 | 0.053 | 1.1e-5 (167 blocks) | 0.25 / 0.39 | 0.12 / 0.55 | 0.0007 / 0.0007 |
| | margin 1 | 0.0070 | 0.053 | 3.8e-6 (5 blocks) | 0.13 / 0.25 | 0.11 / 0.50 | 0.0007 / 0.0007 |

Margins of 1 and 2 Å are identical to 0.5 on the four oscillating paths. At 0.08 Å the step itself is the error (0.086), the lists do not matter.

**2. Confinement (w = 1.5 Å): rms error** without margin / with margin 1 Å

| path | 0 | 0.1 eV | 0.3 eV | 1 eV |
|---|---|---|---|---|
| stack 0.02 Å | 0.0062 / 0.0049 | 0.0059 / 0.0050 | 0.0057 / 0.0050 | 0.0129 / 0.0099 |
| stack 0.04 Å | 0.0154 / 0.0152 | 0.0154 / 0.0152 | 0.0154 / 0.0153 | 0.0220 / 0.0180 |
| stack 0.08 Å | 0.0856 / 0.0855 | 0.0855 / 0.0855 | 0.0855 / 0.0855 | 0.0855 / 0.0857 |
| ribbon 0.04 Å | 0.0140 / 0.0141 | 0.0140 / 0.0141 | 0.0140 / 0.0140 | 0.0140 / 0.0140 |
| sliding stack | 0.0074 / 0.0070 | 0.0073 / 0.0070 | 0.0072 / 0.0071 | 0.0219 / 0.0175 |

It does not empty the atoms that leave (sliding stack, margin 1 Å: 3.8e-6 without, 7.5e-7 / 7.0e-6 / 9.0e-3 at 0.1 / 0.3 / 1 eV). The network was not trained with it.

**3. Radius: factor and classes** (margin 0.5 Å; rebuild every 10 on the stack, none on the ribbon)

| | ribbon 378, 0.02 Å: blocks of C | terms | error | stack 406, 0.02 Å: blocks of C | terms | error | error at 0.04 Å |
|---|---|---|---|---|---|---|---|
| own radius | 13 324 | 3.28 M | 0.0028 | 12 828 | 4.30 M | 0.0049 | 0.0152 |
| classes | 15 659 | 4.25 M | 0.0025 | 16 831 | 6.41 M | 0.0049 | 0.0152 |
| 0.9 | 12 010 | 2.79 M | 0.0034 | 10 618 | 3.31 M | 0.0050 | 0.0153 |
| 0.9, classes | 14 127 | 3.59 M | 0.0026 | 14 137 | 4.94 M | 0.0049 | 0.0152 |

With factor 0.9 the margin keeps atoms of the numeric list that lie between 0.9 R and 0.9 R + 0.5 Å from the start. Factors 1.0 and 0.9 with margin 0.5 survive 812 atoms seeds 1, 2, 3, 5 with a rebuild every 10 geometries (gain at most 2e-4 and 3e-3) and the 3248 path; also with fragments and `pair_tol=3e-6` (factor 1.0 not run at 3248 in this form). Factor 0.8 without margin died there (E77).

**4. Price** (kernels per smooth geometry, ms; range of 2 - 3 runs where repeated, shared GPU)

| lists | 406 | ribbon 3066 | stack 3248 | ribbon 10 234 |
|---|---|---|---|---|
| sparse + gain | 0.50 | 4.6 | 2.9 - 3.4 | 14.3 - 15.0 |
| full 1.0, no margin | 1.12 | 5.9 | 7.7 - 7.9 | 19.6 |
| full 1.0, margin 0.5 | 1.11 | 5.9 | 7.7 - 7.9 (*) | 20.0 - 20.8 |
| full 0.9, margin 0.5 | 0.98 | 5.1 | 6.4 - 6.5 | 16.9 (one run 21.6 under load) |
| full 0.9, margin 0.5, fragments, 3e-6 | 0.84 | 5.0 | 4.4 - 4.9 | 15.7 - 17.9 |

(*) Two of six runs took 14.3 ms: `nt_first_order` and `ot_rows2` 3x slower with the same work. Three runs back to back with margin 0 were equal to those with 0.5. Cause unknown.

- **Recommended for full spheres:** margin 0.5 Å, no confinement, own radii. Ribbons factor 1.0 where accuracy counts, 0.9 for speed (0.0034, still below the 0.0038 of sparse lists, 1.1 - 1.2x their time). Stacks factor 0.9 with `fill_near=1 pair_tol=3e-6` (1.4 - 1.7x). Sparse lists + `gain` stay faster on stacks at the same error.
- **Found on the way:** the test "inside the sphere" was made with f32 coordinates; at 10 234 atoms (coordinates above 2000 Å, spacing 2.4e-4 Å) it lost one atom 1.7e-4 Å inside the surface, and the check against positions stopped the run. The difference is taken in f64 now; forces of stack 406 bit-identical. That check now also sees extra atoms more than 1 Å outside, which it skipped in E77.
- **Not tested:** a margin on a path where many atoms leave with rebuilds at every few geometries; radii renewed on long paths.
- **Checks:** defaults byte-identical at 762, 3066, 3248, `settle` at 378; `check=1` at 3066: 6 of 6 with defaults, 11 of 11 with `fill=1 fill_margin=0.5`; 812 atoms with factor 0.9: 11 of 11.
- **Check of mine (E78), own path and reference** (stack 406, `frames=299 step=0.02 seed=1 settle=2 near=8 fill=1 all_pairs=1 every=10`, 35 rebuilds; rms / largest in eV/Å): at geometries 148 - 153 without margin 0.0038 / 0.015, 0.0038 / 0.016, **0.0047 / 0.032, 0.0045 / 0.026**, 0.0041 / 0.019, 0.0041 / 0.018; with `fill_margin=0.5` 0.0038 / 0.015, 0.0039 / 0.016, 0.0039 / 0.018, 0.0040 / 0.018, 0.0040 / 0.018, 0.0041 / 0.018. At geometries 48 - 53 both runs agree within 0.0001. **So the margin removes the jump at a rebuild, as reported, but on my path the jump is small and rare:** mean over 12 geometries 0.0039 against 0.0038, not 0.0062 against 0.0049. `check=1` at 3066 with defaults: 6 of 6; files equal to the built copy.

### E79. Lists at realistic step sizes; what the bounding volumes are for (2026-12-29)
- **Why (user):** the goal of the bounding volumes is to make the lists orders of magnitude cheaper in memory and build time, not to improve the products. Rebuilds happen whenever atoms leave the margin, so they matter at steps above 0.1 Å. E69 - E78 judged the design by product time and by force errors at 0.02 - 0.04 Å. Big picture: [`Bounding_Volumes_Design.md`](Bounding_Volumes_Design.md) section 0.
- **Runs (mine, free GPU, wall time):** `lmo_bench`, flow `net`, `near=8 settle=2`, 69 geometries, `seed=1`, largest atomic step 0.02 / 0.05 / 0.1 / 0.2 Å; sparse lists with `gain=1e-3` against sphere lists `fill=1 all_pairs=1 fill_margin=0.5`. Exact forces with `exact_forces.py` at geometries 20, 40, 60. Logs in the scratch directory `steps/`, not kept.
- **A rebuild costs 1 to 8 steps:** extra wall time of a geometry with new lists 2.3 ms at 378 atoms (step 0.8 - 1.5 ms), 2.3 - 5.8 at 406 (0.5 - 1.3), 4.2 - 8.2 at 3066 (4.4 - 7.1), 4.8 - 8.5 at 3248 (3.2 - 4.9). The values cluster near 4.5 and 8.4 ms at 3000 atoms; the cause of the two levels is not known.
- **Rebuilds in 69 geometries, sparse lists, at 0.02 / 0.05 / 0.1 / 0.2 Å:** ribbon 3066: 0 / 0 / 8 / 15; stack 3248: 6 / 8 / 15 / 21; ribbon 378: 0 / 0 / 3 / 1; stack 406: 1 / 2 / 4 / 7. Share of the wall time: ribbon 3066 5 - 10 % and 18 % at 0.1 and 0.2 Å; stack 3248 18 / 19 / 25 / 22 %; stack 406 7 / 12 / 12 / 22 %.
- **All of these rebuilds were asked for by the gain test, none by the margin:** the generated paths oscillate and no atom moves 0.4 Å from the last build. A drifting path would add rebuilds every 2 - 4 steps at 0.1 - 0.2 Å. Not measured: there is no such path.
- **Sphere lists: no rebuild on any path at any step.** Step time: ribbon 3066 6.2 ms (smooth) and 9.5 - 9.6 (large steps) against 4.4 and 7.1; stack 3248 12.7 ms (factor 0.9: 10.8) against 4.9; ribbon 378 equal within 10 %; stack 406 1.1 - 2.1 against 0.5 - 1.3. Total of 61 geometries, sparse with rebuilds / spheres: ribbon 3066 269 / 377 ms at 0.05 Å, 463 - 485 / 582 at 0.1, 529 / 585 at 0.2; stack 3248 at 0.1 Å 402 / 777; stack 406 at 0.2 Å 103 / 128.
- **Force error against exact [eV/Å rms, mean of 3 geometries], sparse / spheres:** ribbon 378: 0.0052 / 0.0036, 0.0187 / 0.0183, 0.077 / 0.077, 0.091 / 0.091; stack 406: 0.0042 / 0.0038, 0.0221 / 0.0223, 0.121 / 0.122, 0.201 / 0.203. Largest component at 0.1 Å: ribbon 0.26 - 0.34, stack 0.5 - 2.1. **From 0.05 Å on the list type does not matter; the error is that of the learned step.**
- **Reading:** the sphere engine of E77/E78 removes the numeric rebuilds but still writes out every product, so a rebuild costs as much and the memory is larger. Products through a reindex table and a rebuild that writes no products (design note, plan steps 2 and 3) were not built. They are the test of the design.
- **Defect found:** `fill_near=1` (lists restricted to bonded fragments) stops in the engine's own check of the lists before the first geometry in the present build, at 406 and 3248 atoms, with and without margin ("0 atoms inside the spheres are missing, 5502 outside are listed"; the first atom named lies inside the radius). The times of that variant in E77 and E78 are from earlier builds and could not be repeated. Not investigated.
- **Limits:** one path per case, 3 reference geometries each; substitute cold-start weights; each batch of exact references took 77 - 89 s.

### E80. The projection without written-out products: per step and per rebuild (2026-12-29)
- **Question:** the projection P_gh = Σ_a C_g[a]ᵀ (HC)_h[a] (and CᵀSC) reads a list with every product written out, 8 bytes each. Is it as fast with a compact index, and how long does the GPU take to build that index at a rebuild? Specification: [`Bounding_Volumes_Design.md`](Bounding_Volumes_Design.md) section 8, milestone 1. No other product was tried and the engine does not use any of it.
- **Compared:** *V1* one lookup table per row (32 atoms per word and a running count); *V2* the same with 2 or 4 neighbouring groups sharing one table; *V3* (user's design) per pair the shared atoms as positions inside the two rows, 1 + 1 byte; *V4* per pair one bit mask over each row, the k-th set bits belong together. Baseline: the engine's kernels with their live arguments.
- **Method:** `lmo_bench … flow=net near=8 settle=2 frames=20 step=0.05 seed=1 lab=1` with `RUST_DFTB_PROF=evt`, sparse lists (`gain=1e-3`) and spheres (`fill=1 all_pairs=1 fill_margin=0.5`). Device time from events, 30 launches of each variant in random order, median. **Times are A and R together, two launches; a geometry has five such launches.** Every variant agrees with the engine within 1.8e-6 (A relative to its largest element, R absolute). `lmo_lab.rs`, `omm_stream.cl`, `lmo_lab_build.rs`, `omm_build.cl`; logs `debug/omm_local/lab/*.d.txt` (tables) and `*.e.txt` (control). \* = another program was on the GPU; repeated runs with and without agree within about 3 %.

**Per step**, best variant of each kind, µs (ratio to the engine):

| system, atoms | lists | engine | V1 | V2 | V3 | V4 | index MB engine / V1 / V2 / V3 / V4 |
|---|---|---|---|---|---|---|---|
| ribbon 762 | sparse | 72 | 62 (0.87) | 53 (0.74) | 50 (0.70) | 54 (0.76) | 4.9 / 0.4 / 0.3 / 1.4 / 0.7 |
| ribbon 762 | spheres | 98 | 92 (0.94) | 80 (0.81) | 70 (0.71) | 76 (0.77) | 6.7 / 0.6 / 0.4 / 1.9 / 1.0 |
| ribbon 3066 \* | sparse | 241 | 227 (0.94) | 201 (0.83) | 186 (0.77) | 190 (0.79) | 19.9 / 2.4 / 1.3 / 6.0 / 3.1 |
| ribbon 3066 \* | spheres | 358 | 348 (0.97) | 308 (0.86) | 268 (0.75) | 282 (0.79) | 29.7 / 3.4 / 1.7 / 9.1 / 4.8 |
| ribbon 10 234 | sparse | 742 | 724 (0.98) | 591 (0.80) | 569 (0.77) | 588 (0.79) | 65.5 / 14.7 / 6.0 / 20.4 / 10.3 |
| ribbon 10 234 \* | spheres | 1144 | 1081 (0.95) | 947 (0.83) | 845 (0.74) | 887 (0.78) | 98.7 / 16.8 / 7.2 / 29.9 / 16.0 |
| stack 812 | sparse | 43 | 35 (0.81) | 30 (0.69) | 29 (0.67) | 30 (0.69) | 2.4 / 0.3 / 0.2 / 0.7 / 0.5 |
| stack 812 | spheres | 119 | 102 (0.86) | 88 (0.74) | 90 (0.76) | 92 (0.78) | 8.6 / 0.3 / 0.7 / 2.6 / 1.4 |
| stack 3248 \* | sparse | 135 | 108 (0.80) | 89 (0.66) | 91 (0.67) | 94 (0.70) | 8.6 / 0.5 / 0.8 / 2.8 / 1.8 |
| stack 3248 \* | spheres | 414 | 370 (0.89) | 304 (0.74) | 314 (0.76) | 312 (0.75) | 35.4 / 3.4 / 1.9 / 10.7 / 5.6 |
| stack 10 005 | sparse | 394 | 316 (0.80) | 253 (0.64) | 262 (0.66) | 264 (0.67) | 29.3 / 4.0 / 2.5 / 9.3 / 5.8 |
| stack 10 005 \* | spheres | 1368 | 1218 (0.89) | 954 (0.70) | 1014 (0.74) | 996 (0.73) | 118.7 / 11.5 / 6.0 / 35.6 / 18.6 |

- **Gates met:** V1 at most 1.2x the engine (0.80 - 0.98), V2 faster than V1, at every size. The best of many variants per kind (work divisions, ways of lookup) is shown, which flatters each a little.
- **Most of the gain is the order of reading, not the smaller index.** V3 and V4 give each lane every n-th product, so that neighbouring lanes load neighbouring blocks at the same moment; the engine gives each lane a run of consecutive products. A control with the engine's own 8-byte terms in the new order reaches 0.83 / 0.80 (ribbon 3066, sparse / spheres), 0.72 / 0.80 (stack 3248), 0.81 and 0.74 (ribbon 10 234 and stack 10 005, sparse). The compact index adds 0.03 - 0.07. With runs of products V3 has only 0.86 - 0.98 on ribbons.
- **Less memory traffic helps less than expected:** V2 with four groups reads 202 instead of 532 MB per launch (estimate, ribbon 10 234 sparse), 2.6 times less, and is 20 % faster; V3 reads 8 % less and is 23 % faster.
- **Lost:** C as the cached row (slower than H C by about 20 %), hash table and binary search (1.1 - 1.4), loading blocks without partner (except stacks with sparse lists), one work-item per pair, tiles where a lane multiplies all members. Streamed blocks without partner: 32 - 49 % on ribbons, 4 % (sparse) and 33 - 36 % (spheres) on stacks. Union of the rows of 2 / 4 groups: 1.05 - 1.07 / 1.15 - 1.18 times one row.

**Per rebuild**, everything built on the GPU, no host access between the launches, device time in µs, fastest way of each:

| system, atoms | lists | engine: this list alone / with the list of all pairs | V1 | V3 | V4 | index MB engine / V1 / V3 / V4 |
|---|---|---|---|---|---|---|
| ribbon 762 | sparse | 163 / 188 | 89 | 136 | 120 | 5.1 / 0.5 / 3.4 / 0.9 |
| ribbon 762 | spheres | 197 / 223 | 89 | 148 | 135 | 6.8 / 0.7 / 5.9 / 1.4 |
| ribbon 3066 \* | sparse | 212 / 322 | 106 | 178 | 146 | 20.6 / 2.8 / 15.7 / 4.9 |
| ribbon 3066 \* | spheres | 295 / 455 | 111 | 225 | 176 | 30.4 / 3.9 / 28.7 / 7.4 |
| ribbon 10 234 | sparse | 539 / 895 | 172 | 358 | 259 | 67.9 / 15.8 / 48.6 / 22.8 |
| ribbon 10 234 \* | spheres | 775 / 1349 | 199 | 526 | 364 | 101.2 / 19.8 / 102.1 / 31.5 |
| stack 812 | sparse | 116 / 132 | 96 | 121 | 103 | 2.6 / 0.3 / 1.2 / 0.5 |
| stack 812 | spheres | 148 / 180 | 92 | 133 | 116 | 8.9 / 0.8 / 6.4 / 1.6 |
| stack 3248 \* | sparse | 131 / 183 | 103 | 132 | 114 | 9.4 / 1.1 / 4.9 / 2.2 |
| stack 3248 \* | spheres | 283 / 484 | 108 | 200 | 141 | 36.4 / 3.3 / 26.8 / 6.8 |
| stack 10 005 | sparse | 274 / 417 | 131 | 202 | 154 | 31.7 / 3.4 / 16.7 / 7.4 |
| stack 10 005 \* | spheres | 785 / 1465 | 156 | 424 | 264 | 122.0 / 10.9 / 91.1 / 26.0 |

- **V1 is the cheapest to build, V4 is next at half or less of the engine's time for large systems.** The build data equal those made on the host, entry by entry, and the products run with them: V3 0.68 - 0.86, V4 0.70 - 0.98, V1 0.90 - 1.07 of the engine.
- **V3, place of a pair's list:** a fixed bound (length of the row of C) is faster than counting and summing (178 against 251 µs at 3066 sparse, 526 against 838 at 10 234 spheres) and takes 2 - 3 times the memory (15.7 against 7.0 MB, 102 against 40).
- **What limits small systems:** 45 - 57 µs of every build, the engine's too, is the serial packing of pairs into work-groups, 1024 pairs at a time.
- **Not a saving yet:** the engine finds the products once for all pairs, for the shift product, and the projection reuses them for about 14 - 53 µs (its two copies and its division, without its share of the packing). V4 for the projection alone would make a rebuild slower. The saving comes only when the shift product and the other users of that list go too.
- **Engine numbers are a replay** of `ce_rank`, `ce_join`, `ce_pack`, `ce_fill`, `rb_same` with the live tables; the sums the host makes in between are not in them, nor is `ce_windows`, which serves three tables at once.
- **Not done:** the interleaved order in the engine; the control at 10 000 atoms with spheres; a GPU build for V2 (its tile copy of the blocks is made on the host, untimed, and the H C kernel would have to write it); wall time of a geometry. Default forces at 3066 identical to those before; `check=1` 6 of 6.

- **Check of mine (E80), GPU shared with a training:** lab rerun once at 762 and once at 3066 atoms (ribbon, sparse), 2 s and 5 s. Per step at 3066 [µs]: engine 239, V3 185 (0.77), V4 188 (0.79), engine's own terms in the new lane order 197 (0.82), V2 m = 4 201 (0.84), V1 231 (0.97). Builds at 3066: engine 211 (325 with the all-pairs list), V1 106, V4 145, V3 176. At 762: engine 71, V3 49, V4 53, control 53, V2 54, V1 64; builds 159 / 88 / 119 / 134. All within 3 % of the agent's table; the event clock steps by 1 µs, so at 762 atoms differences below 4 % mean nothing. GPU-built structures equal to the host's (13.5 million numbers at 3066); the new kernels contain no atomics; files equal to the build copy. Not repeated by me: 10 000 atoms, stacks, spheres, identity of the default forces.
- **Reading (Claude).** (1) No design is slower than today's kernel; the gate is met. (2) Most of the gain per step is the order in which the lanes of a warp take the products, and the engine's own lists get it too (0.82): the index format adds 0.03 - 0.05 (V3, V4) or costs 0.15 (V1). (3) My expectation that the bytes fetched are the limit is not confirmed for this product: tiles fetch 2.6 times less and are no faster than V3 and V4. (4) Per rebuild the index of this one product gets 1.5 (V3), 2 (V4) or 3 - 4 (V1) times cheaper, not orders of magnitude: 45 - 57 µs of every build is the packing into work-groups, and at 10 234 atoms the lists are 4.5 of 10.8 ms of a rebuild ([`Benchmark_Profile.md`](Benchmark_Profile.md)).

### E81. The index designs inside the engine, for the projections and the shift product (2026-12-29)
- **Question:** E80 timed kernels alone. Do the designs pay in a whole step and a whole rebuild of the engine?
- **Built (agent):** `lmo_bench index=terms|order|masks|table|pairs`, default `terms` = unchanged. `order` = today's term lists with the lanes of a warp interleaved; `masks`, `table`, `pairs` = designs C, B, A of the design note (section 8.6). Converted: the overlap and coupling projections (with C and with the pushed orbitals), the shift product, the contraction of the jump step; about a fifth of a step. With `masks`, `table`, `pairs` the term lists of these products are not built; the index is built on the GPU from sizes the rebuild reads anyway. Code `lmo_index.rs`, `omm_index.cl`. Other flows and `rebuild=gpu`, `lists=host` stop with an error under these settings.
- **Kernels, ribbon 3066 atoms, least device time [µs], `terms` -> `masks` (agent; the rows marked * repeated by me):** all converted kernels 825 -> 674 (sparse, -18 %), 1279 -> 1030 (spheres, -19 %); `order` 651 and 981. Overlap projection x3 * 360 -> 288; H C and S C * 357 -> 356; residual * 328 -> 325; all unconverted kernels together 3299 -> 3303 and 3856 -> 3887. Whole step 4123 -> 3977 (-3.5 %) and 5134 -> 4918 (-4.2 %).
- **Whole step, wall [ms], 10 % quantile of the geometries without a test of the lists, three interleaved rounds.** Agent, best rounds: `terms` 3.73, `order` 3.57, `masks` 3.56, `table` 3.59, `pairs` 3.52 (sparse); 5.33 / 5.02 / 5.07 / 5.15 / 5.00 (spheres). Mine (sparse), rounds 1 / 2 / 3: `terms` 4.57 / 4.18 / 3.75, `order` 4.34 / 4.29 / 3.55, `masks` 4.48 / 3.57 / 3.60, `table` 4.66 / 3.60 / 4.24, `pairs` 4.02 / 4.12 / 3.70. **The rounds scatter by 20 %, the expected gain is 4 %: wall time on this desktop cannot rank the settings.** The best rounds agree with the kernel times.
- **Forced rebuild, 3066 atoms (agent):** device 3.87 -> 3.75 (`masks`), 3.67 (`table`), 3.76 (`pairs`) with sparse lists; 3.71 -> 3.54 / 3.42 / 3.57 with spheres. Wall 4.3 -> 4.1 - 4.2 and 4.1 -> 3.8 - 4.0. Index data 81 -> 17 (`masks`), 10 (`table`), 62 MB (`pairs`) of about 800 MB.
- **A false alarm of mine, and what it showed.** In my first profile H C and S C took 614 instead of 358 µs with `order` and `masks`, and I reported a regression. It is not one: at a nearly fixed time after the start of a geometry (about 3 ms) the GPU is taken away for about 0.25 ms in some runs, and the loss is booked on whichever kernel runs then (`nt_apply` with `terms`, H C with the faster settings). Repeated: of two runs per setting one had it and one not, with the same binary; the least time per kernel is the same in all. The compiled code of the old kernels is identical with and without the new file (agent). Who takes the GPU is not proven; no other compute program was listed, only the browser's graphics process.
- **So compare by the least time per kernel and by a low quantile of the wall time, in interleaved rounds.** `lmo_bench` now prints both (second line (b), "least" in (c)). The test of the atom lists costs 0.5 - 0.7 ms in every second geometry with sparse lists (4.5 against 5.2 ms): medians over both kinds jump.
- **Checks of mine:** default forces at 3066 atoms byte-identical to yesterday's binary (default flow, and flow `net` with sparse lists); `check=1` at 762 atoms with each setting: every rebuild and every index equal to the host's; forces of each setting against `terms`, 39 geometries with a rebuild every 7, same start file: rms 1.0e-5 - 1.5e-5 eV/Å, largest component 3e-4 - 1.6e-3 (forces up to 17.6 eV/Å); no atomics in the new kernels; files equal to the build copy; the merged tree compiles.
- **Reading:** the designs work in the engine, but for this fifth of a step the gain is 4 % per step and 3 - 8 % per rebuild. The gain per step is the lane order, which `order` gets alone. A cheaper rebuild needs the lists of the other products (0.5 - 0.7 ms at 3066 atoms), the list of the residual (0.3 - 0.4), the pair search (0.3 - 0.7) and the waits for the host.
- **Not done:** 10 000 atoms and stacks in the engine; the other products; rebuilds on a path with spheres.

### E82. The sphere contract in the whole engine: lists by geometry alone, no term lists, rebuild without idle device (2026-12-29)
- **Question:** if every kernel relies on the spheres, and nothing in a rebuild is decided by energies or tolerances, how much cheaper is a rebuild, and does the whole path get faster than with today's numeric lists?
- **Answer: the rebuild yes, the path no.** A rebuild takes 1.1 (stacks) to 1.9 times (largest ribbon) less device time than `numeric` (3066 atoms: 3.92 -> 2.44 ms, wall 4.4 -> 2.6). **But the step under `spheres` is slower than under `numeric`: device time x 1.2 in ribbons and x 2.4 - 2.7 in stacks**, because the spheres hold 1.33 - 1.36 (ribbons) and 2.2 - 2.35 times (stacks) as many blocks of C. That costs more than the cheaper and rarer rebuilds save: over 61 geometries of 0.1 or 0.2 Å ribbons of 3000 atoms and more are 1 - 6 % slower, stacks 1.8 - 2 times. `numeric` stays the default.
- **Built (agent).** Switch `support=numeric|spheres` (`LmoConfig::support`), `numeric` unchanged and still available for comparison.
  - (a) `lmo_spheres.rs`, `omm_spheres.cl`: centre = mean of the home atoms, one radius per group, fixed when the path starts from the supports of the numeric cold start; an atom enters inside the radius and leaves 0.5 Å beyond it; two groups form a pair when their spheres overlap. New lists when an unlisted atom gets deep into a sphere or an atom pair outside the lists comes within a cutoff; tested on the device in every geometry, one move ahead. Contradicting options stop with an error.
  - (b) `lmo_masks.rs`, `omm_masks.cl`: every product finds its blocks through two bit masks per output (design C of E80/E81); no term list is made (`index=masks`, default with spheres; `index=terms` keeps the lists).
  - (c) `lmo_resident.rs`: the host still needs four sets of sizes, but each read is queued without waiting and the device gets other work meanwhile; uploads do not wait; the pairs to watch stay on the device. `waits=1` = the old order, same lists.
- **Where the time of the host went (3066 atoms, one rebuild 3.3 ms before (c)):** three reads 2.1 ms, mostly waiting for work that is needed anyway; sorting the cells 0.07; uploads 0.2 - 0.3; launches and arguments 0.7. After (c), three interleaved rounds, best quartile: 3.3 - 4.0 -> 2.7 - 3.0 ms. The host sort of the cells and the four waits stay: at most 0.25 ms is left there.

**Full set (agent).** Rows N = `numeric`, T = `spheres index=terms`, M = `spheres` (masks). Three interleaved rounds, best round shown. Device = sum of the least time of every kernel; wall = 10 % quantile (steps) or best quartile (rebuilds). `*`: another compute program was on the GPU in all rounds of this number. Smooth = 0.02 Å, jump = 0.1 Å.

| System | | smooth, device | smooth, wall | jump, device | jump, wall | forced rebuild, device | wall | blocks of C / N |
|---|---|---|---|---|---|---|---|---|
| ribbon 762 | N | 1.04* | 1.14* (1.32* with gain test) | 1.69* | 1.76* | 2.22* | 2.9* | 1 |
| | T | 1.34 | 1.43* | 2.11* | 2.23* | 1.90 | 2.5* | 1.33 |
| | M | 1.25 | 1.35 | 1.98 | 2.16 | 1.57 | 1.7 | 1.33 |
| stack 812 | N | 0.74 | 0.81 (0.95) | 1.22 | 1.28 | 2.20 | 2.5 | 1 |
| | T | 1.93 | 2.02 | 3.06 | 3.17 | 2.32 | 2.6 | 2.35 |
| | M | 1.81 | 1.91 | 2.90 | 2.97 | 2.00 | 2.1 | 2.35 |
| ribbon 3066 | N | 3.59 | 3.75 (4.31) | 6.06 | 6.30 | 3.92 | 4.4 | 1 |
| | T | 4.89 | 5.18 | 7.94 | 8.31 | 3.38 | 3.9 | 1.36 |
| | M | 4.44 | 4.65 | 7.25 | 7.44 | 2.44 | 2.6 | 1.36 |
| stack 3248 | N | 2.43 | 2.55 (3.07) | 4.06 | 4.22 | 3.78 | 4.4 | 1 |
| | T | 6.89 | 7.12 | 11.06 | 11.39 | 4.61 | 5.4 | 2.29 |
| | M | 6.23 | 6.44 | 10.18 | 10.57 | 3.31 | 3.6 | 2.29 |
| ribbon 10 234 | N | 11.75 | 12.22 (14.17) | 20.47 | 21.28 | 10.35 | 11.6 | 1 |
| | T | 16.30 | 16.81 | 27.05 | 28.17 | 9.01 | 10.1 | 1.36 |
| | M | 14.52 | 14.92 | 23.80 | 26.51 | 5.59 | 6.0 | 1.36 |
| stack 10 005 | N | 7.62 | 7.94 (10.12) | 13.11 | 13.43 | 9.98 | 10.9 | 1 |
| | T | 23.66 | 26.57 | 38.01 | 39.08 | 13.30 | 15.1 | 2.23 |
| | M | 20.47 | 20.95 | 34.44 | 34.48 | 7.97 | 8.6 | 2.23 |

`numeric` tests its supports in every second geometry (value in brackets); this test is not in its device sum.

| 61 geometries | rebuilds 0.1 Å, N / T / M | total [ms] | rebuilds 0.2 Å | total [ms] | index data [MB] | all buffers [MB] |
|---|---|---|---|---|---|---|
| ribbon 762 | 4 / 0 / 0 | 185* / 145* / 152 | 5 / 0 / 0 | 142* / 149* / 159* | 19 / 20 / 5 | 183 / 202 / 140 |
| stack 812 | 5 / 0 / 0 | 101 / 208 / 188 | 4 / 3 / 3 | 101 / 220 / 201 | 6 / 20 / 5 | 110 / 228 / 160 |
| ribbon 3066 | 6 / 0 / 0 | 481 / 547 / 485 | 12 / 7 / 7 | 508 / 676 / 528 | 81 / 85 / 20 | 791 / 865 / 571 |
| stack 3248 | 12 / 0 / 0 | 344 / 757 / 703 | 18 / 6 / 6 | 397 / 807 / 726 | 22 / 83 / 21 | 467 / 939 / 646 |
| ribbon 10 234 | 9 / 0 / 0 | 1615 / 1894 / 1710 | 21 / 23 / 23 | 1758 / 2117 / 1827 | 269 / 281 / 67 | 2621 / 2874 / 1898 |
| stack 10 005 | 20 / 0 / 0 | 1205 / 2652 / 2315 | 29 / 23 / 23 | 1365 / 2984 / 2579 | 90 / 280 / 77 | 1610 / 3025 / 2025 |

- **Reading.**
  - Masks against term lists, same spheres: step 5 - 14 % faster, rebuild 14 - 40 % cheaper, a quarter of the index data. That part of the design works.
  - Spheres against numeric lists: the spheres are too full. One radius per group must reach the farthest atom of the longest orbital, and everything inside is stored. In ribbons the quarter with the largest spheres has radii of 11 - 29 Å, the median is 8.7. In stacks all spheres are small (median 6.7 - 7.0 Å) but still hold more than twice the blocks; probably atoms of the neighbouring molecules that carry no weight (not checked atom by atom).
  - At 0.1 Å the spheres need no rebuild at all, the numeric lists 4 - 20. At 0.2 Å and 10 000 atoms both need 21 - 29: one atom pair anywhere is enough to ask for new lists, so the number grows with the system.
  - Gain needs tighter spheres (tested separately, not part of this entry), or a path on which almost every geometry needs new lists.
- **Limit of the residual with masks:** a unit may have 1024 products. Largest found: 80 - 86 in ribbons, 108 - 127 in stacks, almost independent of size (762 - 10 234 atoms). A larger unit stops with an error.
- **Known cost:** the residual reads its masks 0.1 ms slower than its term list (3066 atoms, 513 against 414 µs, same spheres). Accepted, so that no term list is left.
- **Checks (agent):**
  - `numeric`: forces byte-identical to the binary before the milestone at 3066 atoms, default flow and sparse `net`.
  - `check=1` (atoms and pairs by the plain definition on the host, all lists, every mask) at every rebuild: 378, 406, 812, 3066 atoms. Not run at 3248 and 10 000 atoms.
  - Old against new order of the rebuild: forces byte-identical, 3066 atoms at 0.2 Å, and 406 atoms with a forced late repair.
  - Masks against term lists: forces rms 4e-6 (378 atoms), 1.1e-5 (406), 8e-6 eV/Å (3066).
  - Error against exact forces unchanged: 378 atoms 0.018 / 0.077 / 0.091, 406 atoms 0.022 / 0.122 / 0.203 eV/Å rms at 0.05 / 0.1 / 0.2 Å. Not measured for larger systems.
  - No geometry of the full set was computed with lists that were too short; 270 runs, none failed.
- **Coordinator repeated** for parts (a) and (b): byte-identity, contract, masks and rebuild checks at 762 and 406 atoms, and the device times of a rebuild.
- **Open, in the 2.46 ms device time of a rebuild at 3066 atoms (nothing started):**
  1. atoms that turn together, 195 µs (490 at 10 005): second neighbours through bonds, counted and written; it does not depend on the spheres and changes only when a distance crosses 1.9 Å, so it could be kept;
  2. neighbour lists in one pass, 119 µs for both;
  3. fusing the 12 prefix sums, 139 µs;
  4. a fixed division among work-groups instead of packing by the number of products, 124 µs.
- **Not explained:** single rebuilds of 9 - 15 ms on a path, with the old and the new order.
- **Limits:** generated, oscillating paths; the radii come from a numeric cold start; other programs used the GPU at times (marked), and wall times of the same run differ by up to 50 % between rounds.
- **Repeat:** `lmo_bench <system> params_one_s0.5.bin` (stacks `s0.35`) `<mio-1-1> seed=1 energy=0 extra=0` with N `flow=net near=8 settle=2 gain=1e-3`, T `support=spheres index=terms`, M `support=spheres`; `step=0.02 frames=60 renew=20`, `step=0.1` and `0.2 frames=60`; device times with `RUST_DFTB_PROF=evt` (`frames=30 renew=10`, jump steps `step=0.1 jumps=1`). Logs in `debug/omm_local/lab/m3/full/`, not committed.

- **Checks of mine after part (c) and the full set (Claude):** forces of the default and of `numeric` byte-identical to the binary of 2026-12-28 on the final code (3066 atoms); old and new order of the rebuild give byte-identical forces on a 0.2 Å path (3066 atoms); contract and masks pass at every rebuild on the 406-atom stack. One spot check at 10 234 atoms (ribbon), with another job on the GPU: rebuild 13.5 (`numeric`) against 5.9 ms (`spheres`), step by least kernel times 13.0 against 16.0 ms; the agent's table has 10.35 / 5.59 and 11.75 (+ the look at the gain) / 14.52. The rest of the full-set table is the agent's.

### E83. A sphere per orbital inside the bound of its group; the fragment as a limit of the sphere (2026-12-29, static, Python)
- **Question (user):** the orbitals of a group sit on neighbouring sites, not on one centre. Keep a bound for the group (the "fragment") and give each orbital its own centre and sphere inside. Does that give a tighter support at the same accuracy?
- **Why it matters:** E82: the step with spheres is slower because the spheres hold 1.33 - 1.36 (ribbons) and 2.2 - 2.35 (stacks) times the blocks of the numeric lists.
- **Method (agent):** `scripts/LBO_ML/orbital_spheres_test.py` (`geo`, `acc`), on the harness of E69. One geometry per system: ribbon 378 atoms, stack of 7 guanine-cytosine pairs (203 atoms), silicon crystal 136 atoms for geometry only. Groups by a port of the engine's compact grouping. Force error = rms against exact forces with the best orbitals inside the support, no network (150 iterations ribbon, 300 stack; a few percent mean nothing). Cost = blocks per group relative to the numeric list at 1e-3.
- **Result, cost / force error [eV/Å]:**

| rule | ribbon | stack |
|---|---|---|
| numeric list 1e-3 (baseline) | 1.00 / 0.062 | 1.00 / 0.031 |
| group sphere, engine's rule | 1.46 / 0.034 | 2.07 / 0.015 |
| own sphere per orbital, united over the group | 1.44 / 0.036 | 2.44 / 0.006 |
| group, smallest sphere around the listed atoms | 1.36 / 0.040 | 1.36 / 0.021 |
| numeric list with the blocks of the group sphere | 1.46 / 0.016 | 2.07 / 0.0005 |
| group sphere shrunk to the blocks of the baseline | 1.00 / 0.149 | 1.00 / 0.48 |
| own spheres shrunk to the blocks of the baseline | 1.00 / 0.116 | 1.00 / 0.25 |
| group sphere, atoms of the hydrogen-bonded pair only | - | 1.24 / 0.015 |
| group sphere, atoms of the own molecule only | - | 1.09 / 0.57 |

- **Answer: no for own spheres, yes for the fragment.** Own spheres save no blocks: the centres are shifted by 1.2 Å (median), but the group radius exceeds the largest own radius by 0.8 Å (ribbon) or nothing (stack). They would pay only with sparsity inside a block (atoms per orbital 32.5 against 43.8 on the ribbon). Limiting the sphere to the hydrogen-bonded pair takes the stack from 2.07 to 1.24 at the same error; the single molecule as fragment breaks it (lone pairs cut from the N-H across the hydrogen bond).
- **A sphere is a worse support per block than the numeric list** (2 - 15x in force error at equal blocks); at equal error it needs about 1.2 (ribbon) and 1.9 (stack) times the blocks (agent's interpolation). Shrinking the radius by a quantile of the weight or a factor cuts near atoms that matter.
- **Where the excess comes from:** far atoms of a few long orbitals and shape on the ribbon (radius by the farthest atom: median 5.4, 90 % 12.7 Å); neighbouring layers in the stack; shape in silicon (2.86 times the blocks; a box turned to the axes of the group 1.98). Grouping by nearest centres makes the ribbon worse and silicon better.
- **Engine today (my runs, stacks of 406 / 812 atoms):** the option `fill_near` keeps every fragment that the numeric list of the group touches: 12 640 -> 10 696 and 25 906 -> 22 188 blocks (2.35 -> 2.0 times the numeric lists), step 1.12 -> 0.94 and 1.99 -> 1.51 ms. Too loose: the numeric lists touch the layers above and below. The engine's fragments on these stacks are the hydrogen-bonded pairs (14 fragments of 29 atoms), by the bond threshold, not by an explicit rule.
- **Checked by me:** the rows of the table against the stored results (`debug/omm_local/spheres_py/acc.jsonl`). Not measured: dynamics, the network, time per step, other sizes, force errors in silicon, the turned box.
- **Next:** `support=spheres` with the atoms limited to the fragments of the group's home atoms, measured on the stacks.

### E84. Spheres limited to the fragment of the group, in the engine (2026-12-29; code done and checked, timing cut short)
- **Question:** E82 left the spheres 2.4 - 2.7 times slower per step than the numeric lists on stacks, with 2.2 - 2.35 times the blocks. Does the fragment limit of E83 remove that at the same force error?
- **Built:** `support=spheres fragment=own` (default `none`). A group takes an atom only if it is inside the sphere AND in a fragment that holds one of the group's home atoms. Fragments: covalent bonds (1.25 x the sum of the radii) and hydrogen bonds, H closer than `hbond` = 2.3 Å to N or O; number and sizes are printed. The trigger and the host contract (`check=1`) know the limit; pairs of groups are still "spheres overlap".
- **Fragments on the stacks:** the hydrogen-bonded pairs (14 of 29 atoms at 406 atoms). The old rule (all atoms closer than 1.9 Å) gave the same only because the hydrogen bonds are 1.73, 1.88 and 1.90 Å long.
- **Force error against exact forces, 406 atoms, steps 0.05 / 0.1 / 0.2 Å [eV/Å]:** numeric 0.022 / 0.121 / 0.201, spheres 0.022 / 0.122 / 0.203, `fragment=own` 0.022 / 0.122 / 0.203. Control with covalent bonds only (`hbond=0`), 0.1 Å: 0.65, broken as in E83.
- **Cost.** Device = sum of the least kernel times. Path = 61 geometries, wall, best run of this session. The GPU was shared with other jobs in most runs at 406 - 3248 atoms, so wall times there are upper bounds; at 10 005 atoms nearly all runs were alone.

| atoms | lists | blocks of C (x numeric) | smooth / jump step, device [ms] | rebuild, device [ms] | path 0.1 / 0.2 Å [ms] | buffers [MB] |
|---|---|---|---|---|---|---|
| 406 | numeric | 1 | 0.43 / 0.71 | - | - | - |
| | spheres | 2.35 | 1.04 / 1.66 | - | - | - |
| | own | 0.84 | 0.63 / 0.97 | - | - | - |
| 812 | numeric | 1 | 0.74 / 1.23 | 2.21 | 462 / 116 (alone, E82: 101 / 101) | 110 |
| | spheres | 2.35 | 1.82 / 2.90 | 2.01 | 236 / 206 (alone, E82: 188 / 201) | 160 |
| | own | 0.85 | 1.02 / 1.55 | 1.63 | 125 / 160 | 110 |
| 3248 | numeric | 1 | 2.44 / 4.04 | 3.79 | 353 / 435 (E82: 344 / 397) | 467 |
| | spheres | 2.29 | 6.20 / 10.13 | 3.31 | 726 / 767 (E82: 703 / 726) | 646 |
| | own | 0.79 | 3.10 / 4.70 | 2.35 | 312 / 341 | 438 |
| 10 005 | numeric | 1 | 7.64 / 14.50 | 9.93 | 1333 / 1529 (E82: 1205 / 1365) | 1610 |
| | spheres | 2.23 | 21.06 / 37.06 | 8.27 | 2379 / 2652 (E82: 2315 / 2579) | 2025 |
| | own | 0.75 | 9.69 / 15.62 | 4.99 | 1083 / 1230 | 1505 |

- **Answer:** the limit makes the spheres about twice as fast on stacks at the same force error. Against the numeric lists the single step is still slower (smooth 1.27 - 1.47 times, jump 1.08 - 1.37 times), but whole paths are 9 - 14 % shorter than the E82 numeric times at 3248 atoms and 10 % at 10 005, because rebuilds are fewer (0 / 6 against 12 / 18 at 3248) and cheaper. At 812 atoms no gain is shown.
- **What is left (kernel times, 3248 atoms, smooth step):** `ot_rows2`, `mk_first_order`, `ot_rows` take 1.66 of 3.10 ms. The pairs of groups did not shrink with the atoms: 140 968 against 54 124 numeric. By the contract only 40 % of them have atoms within reach of H (6629 of 15 749 at 406 atoms, where numeric has 6505). **Untested idea:** keep only those pairs, still a rule by geometry alone.
- **Checked:** contract and masks against the host at every rebuild (406 and 812 atoms); forces of `numeric` and of plain spheres byte-identical to before (3066 and 406 atoms; after the last build, which only added comments, repeated at 406 only); ribbon of 3066 atoms (one fragment): `own` byte-identical to `none`.
- **Limits:** the fragments are frozen at the start of the path. A hydrogen bond that opens changes nothing, molecules that come together later do not join and their orbitals cannot spread over both.
- **Unfinished:** at 10 005 atoms one or two rounds instead of three, a few jump-step values from one run (session ended). Force error only at 406 atoms. No path with an opening hydrogen bond.

- **Check of mine (E84, Claude):** final code builds, repository equal to the build copy; forces of the default and of `numeric` byte-identical to the binary of 2026-12-28 (3066 atoms); stack of 812 atoms with `fragment=own`: contract, masks and rebuild equal to the host at every rebuild, blocks of C 25 906 -> 9358 (numeric lists 11 030), step by least kernel times 1.93 -> 1.09 ms. The other numbers of E84 are the agent's.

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
