# IDEAS: a better first step and a faster code (ML-LMO)

Brainstorm of 2026-12-25, meant for discussion with a second opinion. **Speculative.** Probabilities and gains are judgement, not measurement; where a measurement supports an idea it is cited as E01–E19 from [`LABBOOK.md`](LABBOOK.md). The initial chat is `/home/prokophapala/git/dftbplus/doc/prokop/chats/LocalizedOrbitals_ML.md`; all files with full paths are in §11.

## 1. The problem in one page

We minimize the DFTB energy over localized occupied orbitals C, each restricted to a fixed set of atoms (30 for a ribbon, 13 for a base-pair stack). At a new geometry:

1. Turn each orbital with the surroundings of its atoms.
2. Compute the residual `Res = (HC - SC Z CᵀHC) Z`, `Z ≈ (CᵀSC)⁻¹`, with the current charges.
3. Update `C ← C - M·(Res + Res·B)`, restore the norms. Repeat 2–3, with Anderson mixing.

M is local: a diagonal part per atom and orbital, plus Slater–Koster blocks for atoms within 4 Å. B couples about 10 orbitals. Small networks predict the numbers in M and B from the element, charge, potential, distance, H⁰, S, orbital energy and π character. No deep message passing, because DFTB itself is cheap.

**Facts to respect**

| Fact | Source |
|---|---|
| First-step force error, unseen molecules: 14 fitted numbers 0.174, best network 0.040 eV/Å | E17 |
| Unstable modes are charge oscillations; one constant removes them, without a solve | E20, E24, E26 |
| MD needs a carried inverse overlap, and then still loses energy by friction | E27, E28 |
| One common operator per molecule is only 1.15–1.35 times better in the force than the network | E22 |
| Full diagonalization with the start charges: 0.039 on 20 related, harder cases, where a learned step had 0.111 | E12 |
| 0.002 with free numbers holds only for one perturbation at a time | E13, E22 |
| Training error equals the error on unseen molecules: the model underfits | E17 |
| Main bottleneck: places with equal inputs that need different outputs | E17 |
| Two steps per geometry relax correctly; one step can collapse | E18 |
| An accurate step is unstable when repeated without mixing, a stable one is less accurate | E19 |
| 14 numbers with 3 steps cost as many operations as the network with 2 steps | E16 |
| Sparse kernels run at about 1 % of the peak of the GPU | E16 |

**So three different goals:** (A) a more accurate first step, (B) a step that is safe to use once per geometry, (C) less time per step. For the total time C may matter most, B saves up to a factor of 2, and A makes B possible.

## 2. Ranking

**Goal (user, 2026-12-25): fast geometry relaxation with ONE electronic step per geometry. Energy conservation is secondary.** This lowers S11, S12 and S13 (friction, shadow dynamics, extrapolation) and raises S16 and C1 (time per step). E32 shows that one step already suffices with FIRE, and that the 14 numbers need only 0–25 % more geometries. So the open question is the time per step, not the accuracy. The table below was made before this and is not re-scored.

Revised on 2026-12-25 after the [second opinion](../../chats/LocalizedOrbitals_ML_SecondOpinion_Astra.md) and the tests E20–E24. New ideas have the letter S.

**Already tested**

| Idea | Outcome |
|---|---|
| D1 Which modes are unstable? | charge oscillations (E20) |
| S1 Learned part acts only on what the moved atoms changed (review §1) | works with damping; S4 is simpler and better (E21) |
| S2 One operator for many perturbations (review §2) | the network is close to the limit of this form (E22) |
| S3 Coupling through the occupied Hamiltonian, several channels (review §4) | small gain, extra channels none (E23) |
| S4 = B2 Charge screening inside the step (review §7) | **one step per geometry becomes stable, one number per bond** (E24) |
| S5 Train with the screening switched on | **best model so far; one learned step beats two fitted ones** (E25) |
| S6 Screening for long conjugated systems | our kernel saturates, the exact response does not; α must stay below 1/g (E25, E31) |
| Scalar screening, cheap charge predictor (review 2, §1–2) | **no solve, no bond graph, network applied once** (E26) |
| Carried inverse overlap (review 2, §4.1) | **cures the collapse in MD** (E27) |
| S9 MD, closed paths, adaptive supports | stable, but artificial friction (E28, E29) |
| A5 Extrapolation, also always-stable schemes | unstable or little gain in this form (E29) |
| S10 Limit of one operator, in forces | up to 1.8× better than the network (E30) |

**Open.** P = probability that it works as hoped. Impact and effort: 1 small, 5 large. Score = P × impact / effort. All are judgement.

| Rank | Idea | Goal | P | Impact | Effort | Score | Why here |
|---|---|---|---|---|---|---|---|
| 1 | [S11](#s11) Train against friction | B | 0.6 | 5 | 1.5 | 2.00 | friction is now THE obstacle for MD |
| 2 | [S7](#s7) Response of controlled pairs | A | 0.9 | 3 | 1.5 | 1.80 | shows which input is missing; figure for a paper |
| 3 | [S14](#s14) Density and force terms in the loss, scalar screening in training | A | 0.6 | 3 | 1 | 1.80 | E30 shows room of 1.8× |
| 4 | [S8](#s8) Baseline ladder, model with 50–200 numbers, new test set | – | 1.0 | 4 | 2.5 | 1.60 | needed for any claim; reserve the molecules now |
| 5 | [S13](#s13) Extrapolate in a fixed gauge | A, B | 0.45 | 5 | 1.5 | 1.50 | E29 failed probably because of the gauge |
| 6 | [A1](#a1)+[A6](#a6) Density tensors of the previous geometry as input | A | 0.5 | 4 | 1.5 | 1.33 | E31: conjugation changes the response by a factor 2 |
| 7 | [S16](#s16) Port to the sparse kernels and count the cost | C | 0.8 | 5 | 3 | 1.33 | step is now simple enough |
| 8 | [C1](#c1) Faster sparse products | C | 0.75 | 5 | 3 | 1.25 |  |
| 9 | [S12](#s12) Forces that belong to an energy (shadow dynamics) | B | 0.6 | 5 | 2.5 | 1.20 | removes the drift instead of reducing the error |
| 10 | [C2](#c2) Dense batches of small molecules | C | 0.8 | 4 | 3 | 1.07 |  |
| 11 | [S15](#s15) Learn the bond conductance with the same kernel | B | 0.5 | 2 | 1 | 1.00 | only if the scalar fails at small gaps |
| 12 | [A2](#a2) Larger network, longer training | A | 0.5 | 2 | 1 | 1.00 |  |
| 13 | [C3](#c3) Fewer geometry steps | C | 0.7 | 4 | 3 | 0.93 |  |
| 14 | [S17](#s17) Keep the orbitals compact and independent | B | 0.4 | 3 | 2.5 | 0.48 | if long MD still drifts |
| 15 | [B5](#b5) Two-level step | A, B | 0.35 | 4 | 4 | 0.35 | small gaps |

Lower: A3, A4, B1, B3, C4, C5 (text below). Dropped: A7, A8, A9 and B4, because E22 and E24 remove most of their purpose. Their text stays below.

**Not optional, outside the ranking:** port the corrected step (E11), the turning of orbitals, B and the network to `omm_sparse.cl`. Without this no real time can be measured.

## 3. First: cheap tests that decide the rest

### D1
**Where is the remaining error, and which modes are unstable?** We never looked. All numbers so far are averages over molecules.
- Split the density error after one step by type of orbital (σ, π, lone pair), element, bond order and distance from the distortion. If it sits in π systems, longer range or a global part is needed. If in polar bonds, charges. If everywhere, inputs and training.
- Repeat unmixed steps with the charges FROZEN at their exact values. If the collapse disappears, the unstable modes are charge oscillations and B2 is the right cure. If not, B2 drops far down.
- Find the strongest growing mode by power iteration on the linearized step, and look at its charge content and wavelength.
- Learning curve: 500, 2,000, 8,000 batches for L=0 and L=1.

### S5
**Train with the screening switched on.** The network of E24 was trained without it and had to imitate the charge response. With screening it only has to learn the response at fixed charges, which is more local and the same in every molecule. Also repeat the limit of E22 with screening: that is the new target.

### S6
**Screening for long conjugated systems.** For a charge mode of strength g the assumed strength must stay between about g - 1 and g(g+1)/(g-1) - 1. First compute g for polyacetylene and ribbons of growing length: does it saturate? If not:
- a coefficient per type of bond, larger for conjugated ones (π character of the bond order from A1);
- or the kernel's own χ applied iteratively (two or three products with S instead of a model);
- or one extra scalar: choose the size of the correction such that the charges moved agree with the potential used.

*Done in E24 and E25: g saturates in polyenes. Still open for wide ribbons and small gaps.*

### S7
**Response of controlled pairs** (review §6, §9). Same local distortion, different surroundings: isolated and conjugated double bond of the same length, C=O in different fields, middle bond of polyenes of growing length, same fragment with a distant donor or acceptor. In polyacetylene vary gap and length separately and measure how fast the exact density response decays. This separates missing inputs from limits of a local kernel, and is better evidence than the name tags of E17.

### S9
**Harder and longer tests.** Supports updated along the trajectory, 100–200 geometries, MD at 300–600 K with a check of the energy drift, wide ribbons, charged and zwitterionic molecules. Watch the lowest eigenvalue of CᵀSC (E20): the overlap of orbitals can grow slowly without being noticed.

### S10
**Limit of one operator with screening.** Repeat E22 with the charge response included. If the limit is close to the network again, stop improving the network and improve the start (A5) or the inputs (A1).

### S8
**Baseline ladder** (review §10). Same supports, turning, mixing and training for all:

1. SCC with warm start and good extrapolation (Grassmann: Askarpour, Nottoli, Stamm, J. Chem. Theory Comput. 21, 1643 (2025); cited from a reference list, not read)
2. localized orbitals with a conventional preconditioner
3. refitted 14 numbers (E23)
4. 14 numbers + screening
5. learned kernel + screening

Main figure: wall-clock time to a relaxed geometry against the largest force there, computed with converged electrons. New molecules, 3 seeds, failures counted, near-zero gaps as a separate class.

### S11
**Train against friction** (review 2, §8). Arrive at the same geometry from two opposite sides, X₀ - δX and X₀ + δX. The exact answer is the same, so any difference F₊ - F₋ depends on history and acts like friction. Penalize `[(F₊ - F₋)·δX]²` next to the energy and density loss. No reference is needed. First measure how much of the loss in E28 this explains, and in which orbitals.

### S12
**Forces that belong to an energy.** One step per geometry can conserve energy if the forces are exact derivatives of SOME approximate energy, as in our earlier shadow MD of carried orbitals ([report](../../reports/2026-12-23_shadow_md_carried_orbitals_gpu.md)). The carried orbitals become extra degrees of freedom with time-reversible motion, and the learned step serves as the preconditioner of their restoring force. This attacks the drift itself. It is the option we know best, and probably the best one for NVE.

### S13
**Extrapolate in a fixed gauge.** The orbitals can mix among themselves without changing the density, and extrapolation amplifies that mixing (E29). Before extrapolating, express the older orbitals in the gauge of the newest: `C'_(n-1) = C_(n-1) Z_(n-1) (C_(n-1)ᵀ S C_n)`, within the supports. Or extrapolate the density and project, as in Grassmann extrapolation. First measure the eigenvalues of the whole step including extrapolation, to test the explanation.

### S14
**Loss.** Add the force error (one more gradient, no reference beyond the exact forces) to energy and density, not instead of them: forces alone ruin the energy (E30). Train with the scalar screening and the 14-number charge predictor that will be used.

### S15
**Learn the bond conductance with the same kernel** (idea of the user). One more output of the pair network, `c_ab`, symmetric and positive, used only as flow between two atoms, so that charge is conserved and the equation stays solvable (2 iterations, no N³). E31 supports it: the exact value is about 0.05 e/eV in saturated and 0.10 in conjugated bonds. But the scalar needs none of this and is as accurate, so this is a reserve for small gaps and charged molecules. A cheaper variant: let α depend on the gap or on the largest g. New network output, needs approval by the user.

### S16
**Port and count.** One step now needs: H and S times C, one Newton step for Z, the 14-number charge prediction (S times X), one product with γ (N², N = atoms), S times (v C), and ONE application of the network. Count it as in E16, then measure times.

### S17
**Keep the orbitals compact and independent** (review 2, §4.2). Mix orbitals with common supports from time to time, to keep the smallest overlap eigenvalue away from zero. A pure change of representation does not alter the energy.

## 4. A more accurate step

### A1
**Density matrix of the previous geometry as input.** The network cannot tell a conjugated bond from an isolated one of the same length. D tells it: bond orders are the classical chemical descriptor. Five numbers per pair (ssσ … ppπ of D_ab), perhaps five of W_ab, and per atom the valence.
- *Why it should work:* it attacks the measured bottleneck (E17), with electronic information that reflects surroundings beyond 4 Å.
- *Cost:* almost nothing. D on the pattern of H is computed at the end of every geometry anyway.
- *Risk:* the inputs then depend on the quality of earlier steps, which could feed errors back. Train with slightly wrong D.
- *Test:* memorize 24 molecules, compare with 0.0087 (L=0) and 0.0042 (L=1) at width 96.

### A2
**Neighbour sum L=1, wider, trained longer.** Measured: 0.047 → 0.040 on unseen molecules. All training so far took 1–4 minutes and had not converged.
- Keep the atom-orbital network at width 8 if possible, because it is evaluated in every step.
- *Risk:* diminishing returns; one neighbour sum does not separate all places (0.0042 against 0.0009 with name tags).

### A3
**Train the pair of steps we really use.** We use two steps with mixing but train a single one. Use two networks, or one with a step number as input: the first makes the large correction, the second cleans up. Loss after the second step, gradients through both.
- *Analogy:* Chebyshev iteration uses different step lengths in turn and beats any fixed one. This may also dissolve the conflict of E19, which holds for ONE fixed step.
- *Risk:* training over three steps with shared weights did not improve the third step (E14), though the networks were small.

### A4
**Adapt the last layer to the molecule at hand.** One molecule alone can be memorized to 0.003 by a small network (E17). A relaxation or MD visits hundreds of geometries of one molecule. Collect residuals and final updates during the first geometries and correct the last linear layer by ridge regression.
- *Impact:* possibly the largest of all for MD, because generality is no longer needed.
- *Risk:* noise from unconverged steps; needs a safeguard that returns to the general model.

### A5
**Extrapolate orbitals from earlier geometries.** Standard in ab initio MD. In the turned frame, write the new geometry as a combination of the last 3–5 by least squares on local descriptors, and combine the orbitals with the same coefficients. Locally, per atom, this is unusual and fits our data layout.
- *Difference to the failed test in E18:* there we carried old RESIDUALS over to a new geometry; here we carry final orbitals.
- *Risk:* early relaxation steps are large and erratic. Better suited for MD.

### A6
*Review §5:* build the on-site p block from the density itself, `M_pp = α 1 + β Q`, Q the traceless part of the p block of D. The network predicts only α and β. E22 warns that general 4×4 blocks gained little, so the gain must come from better inputs.

**Blocks that are not limited to the bond axis.** General 4×4 blocks reach 0.0003 where Slater–Koster blocks reach 0.002 (E13). Build equivariant blocks from the sums of neighbour directions `Σ f u` and `Σ f u uᵀ`: first for the block of an atom with itself, which today is only a separate factor for s and p, then for pairs.
- *Gain:* σ and π directions on one atom could get different responses, without any label.
- *Cost:* one 4×4 product per atom and orbital, cheap.

### A7
**Solve the last layer by least squares.** The update is linear in the outputs of the pair network. For a given set of features the best last layer follows from one linear solve, as for our 14 numbers. Alternate with gradient steps for the features (variable projection).
- *Target:* the exact change of the orbitals. It must be made unique first: project the exact density onto the start orbitals and restore the norms.
- *Impact:* tells reliably whether features or optimization limit us, and may cut training from minutes to seconds.

### A8
**Orbital-dependent pair blocks.** Pair blocks depend on the orbital only linearly through its energy. Use a sum of 3–4 blocks weighted by coefficients that depend on the orbital (s share, π character, reach).
- *Evidence is weak:* tags on orbitals helped less (0.0091 → 0.0078) than tags on atoms (0.0148 → 0.0091).

### A9
**Angles and higher body order.** Products of neighbour sums as in ACE, or a second round of sums. The systematic way to distinct inputs, but dearer and less physical than A1. Try after A1 and A2.

## 5. A step that is safe once per geometry

### B1
**Number of steps chosen by the residual.** The first evaluation gives the residual at no extra cost. Use two steps when it is large (early relaxation), one when it is small. Failures appeared after many single steps, so every few geometries take two.
- *Gain:* up to 2× late in a relaxation. *Needs:* a calibrated relation between residual and force error.

### B2
**Charge response inside the step.** An update changes the charges, `δq_a = 4 Σ_i C_ai (S ΔC)_ai`, these change the potential `δv = γ δq`, and that changes the residual. Include it: compute ΔC, δq, δv, then correct ΔC with a local response per atom. This is the idea behind Kerker or dielectric preconditioning.
- *Evidence for:* with the final charges known, an ideal step improves from 0.052 to 0.017 (E12).
- *Evidence against:* a first crude version gained little (E06), and the final charges did not help the learned step (E12). Decide after D1.
- *Cost:* one product with γ and one small sparse product.

### B3
**Exact step length from the energy.** Along a given direction the energy is known from a few scalar products, so the best length follows directly, and the energy can never rise. Extend to a plane of two directions, new and previous.
- *Cost:* H·ΔC, about half a step, unless it is reused as the HC of the next evaluation (see C5).

### B4
**Penalty on the spectral radius.** Estimate the growth of the worst mode by power iteration during training and penalize values above 1. More direct than training on own states (E19), but may cost first-step accuracy in the same way.

### B5
**Two-level step with a small global space.** Local blocks cannot correct long waves of charge or frontier states. Add a small dense space (charge waves, orbitals next to the gap), solved exactly. Likely needed for small gaps and long conjugated chains, probably not for ordinary molecules.

## 6. Less time per step

### C1
**Faster sparse products.** At 1 % of peak, tuning may win more than any network. Likely reasons: 4×4 blocks (H atoms use 1 of 4 rows), index lookups per block, small kernels with launch overhead.
- Merge atoms into tiles of 12–16 functions (CH, CH₂, ring fragments) and orbitals into groups of 8–16 with a common support, so that products become small dense multiplications.
- Separate treatment of H atoms. Fused kernels for HC and SC, which share all indices.
- First measure the real limit (memory bandwidth or arithmetic) for each kernel. The bandwidth limit may be far below the peak, so 100× is not realistic; 3–10× is a guess.

### C2
**Dense batches of small molecules.** For small molecules truncation gains nothing, but two dense steps need about 11n³ operations against about 78n³ for eight diagonalizations, and they are plain matrix products that a GPU does well in f32. Fits the existing QM/QM engine.

### C3
**Fewer geometry steps.** The relaxation tests took 20–30 geometry steps with a plain start Hessian. A model Hessian from bonds and angles as preconditioner speeds up everything, whatever the electronic solver.

### C4
**Loose supports first, tight ones last.** The first step corrects large errors and does not need ε = 1e-4 eV. With 1e-3 it could work on far fewer atoms per orbital.
- *Risk:* two sets of index lists; the energy inside smaller supports is a different one.

### C5
**Do not recompute.** Update HC and SC by H·ΔC and S·ΔC instead of a new product, and use the change of charges for the rest. Or skip the last evaluation and correct the forces to first order with the known residual.
- *Risk:* rounding errors accumulate in f32; refresh regularly.

### Smaller items
- Networks as tables: tabulate the pair network over the distance for the current atoms, once per geometry.
- Atom-orbital network once per geometry instead of once per step.
- Start the inverse Z from that of the previous geometry; one Newton step may suffice.
- Store symmetric orbital matrices once.
- Charges with a long-range method instead of N² above some thousand atoms.

## 7. Wilder ideas

- **Learn the correction of the forces, not of the orbitals.** After one step, the remaining force error may be predictable from the residual. The result is no longer variational, so energy and forces need a consistent definition.
- **Predict the final density error as an uncertainty.** A network that says "this atom is wrong" could trigger local extra steps on a few orbitals only.
- **Local extra steps.** Most atoms hardly move late in a relaxation. Update only orbitals whose residual is large.
- **Optimize atoms and electrons together.** One quasi-Newton method for both, with the learned M as the electronic part of the preconditioner.
- **Meta-learning:** train the network such that a few ridge updates (A4) adapt it best.
- **Learn supports:** let the network say which atoms an orbital will need at the next geometry.
- **Same kernel for other Hamiltonians.** M approximates an inverse of H - eS. Does a model trained on mio-1-1 work with 3ob or xTB after changing only the inputs H⁰ and S? This would make H and S as inputs essential, unlike in E10. **Now worked out (user's proposal, goal: pre-train on DFTB, fine-tune on hybrid DFT): [`Transferable_LCAO_Design.md`](Transferable_LCAO_Design.md).**

## 8. Tried without success; do not repeat without a new reason

| Idea | Outcome |
|---|---|
| Range beyond 4 Å | no gain, also with free numbers (E08, E13) |
| Reading the residual outside the support | worse (E08) |
| Orthogonality, residual or charges in the loss | worse (E07, E14) |
| Size and sign of the residual as input | no change (E14) |
| Second pass at frozen charges | no better than a second step (E15) |
| Mixing history carried over geometries | large early errors (E18) |
| Separate table per element pair | worse (E09) |
| Reach from orbital energy and character | explains about half (E02) |

Those marked E07–E10 were tested with small L=0 networks. With distinct inputs some may deserve a second look, first of all H and S as inputs.

## 8a. Third review (Astra, 2026-12-25): brainstorming

Verbatim: `doc/prokop/chats/LocalizedOrbitals_ML_SecondOpinion_Astra_3.md`. Its analysis: `doc/prokop/reports/2026-12-25_localized_vs_shadow.md`. Its tests ran on a CPU in f64, one start per molecule, two molecules. Status "claimed" = not yet repeated by us.

| No. | Idea | New? | Our opinion before testing | Status |
|---|---|---|---|---|
| T1 | Five-frame start: 1.65, -0.08, -0.77, 0.04, 0.16 times the last five CORRECTED orbitals, turned | yes | Best idea. Stable for error factors -0.92 < λ < 1 (we recomputed it); our lowest λ is -0.80. No training, only four more copies of C | **confirmed (E35)**: 3–4.5× smaller; collapses without a limit on overlaps |
| T2 | Weak projection (10 %) of the increment on the occupied space, against late error spikes | yes | plausible, one run only | **not enough (E35)**; replaced by the overlap limit 0.1 |
| T3 | Carry the charges as shadow does, build H once | partly (shadow) | for MD; worse in FIRE by its own test | claimed |
| T4 | D and W from first-order changes of Z and K = ZAZ, no second S C, H C | yes | algebra is right; needs a check of the electron number and a fallback the driver calls explicitly | claimed |
| T5 | Network predicts the moved charge as flows between bonded atoms | extends S15 | saves about a third of the step; needs a new network output, so approval first | idea |
| T6 | Network corrects the start by the motion that the history did not foresee | yes | attractive for FIRE; new input and output, approval first | idea |
| T7 | Evaluate the network only where it matters | extends C-ideas | first measure where the gain sits | idea |
| T8 | Groups of 2 orbitals with masks, larger work tiles, prepared intersections | extends C1 | good; groups of 4 cost 2.0× (ribbon) to 3.6× (stack) in orbital products | counted, not timed |
| T9 | Real shadow code on the same paths | our step 3 | needed | open |

**It corrects us.** The target "all eigenvalues above -0.2" (S18, E33) was wrong for three-point extrapolation, which needs -1/7 < λ < 1/2. Changing the weights is cheaper than retraining.

**Our own additions**
- **T10. Five frames with the 14 numbers.** *Tested (E35): 0.3–0.5 %, network 4–5× better. Port the network.* A good start leaves less for the network to do. If the 14 numbers are then enough, the network need not be ported for smooth paths. This decides the next weeks, so it comes first.
- **T11. A better geometry optimizer.** *Tested (E36): L-BFGS needs 20–55 % fewer geometries and works with the network, not with the 14 numbers. The accuracy of five frames saved nothing here.* Five frames saved no FIRE step (89 = 89, 126 = 126), so FIRE itself limits the count, not the electrons. A quasi-Newton or preconditioned optimizer needs fewer geometries but accurate forces. This is where the accuracy could pay.
- **T12. Other weights.** *Partly (E36): the history is dropped when it predicts the positions badly.* The five weights were fitted for MD at 0.5 fs. FIRE changes its time step and stops suddenly; the history should perhaps be dropped after a reset.

## 8b. Fourth review (Astra, 2026-12-26)

Verbatim: [`Review_4_Astra.md`](Review_4_Astra.md). Formulas checked by us: energy shift of the residual 2c SC R², electron deficit 2 Tr R², stability limit -0.93.

| No. | Idea | Our opinion | Status |
|---|---|---|---|
| F1 | Shorter learned step on orbital tails | best idea, explains E45 | **confirmed, default (E46)** |
| F2 | Average the history after jumps | artefact of our rough path | not adopted |
| F3 | Learn the charge change after jumps | the 14 numbers of E42 already reach the limit of exact charges | **not needed (E46)** |
| F4 | Learn the ORBITAL change from the unpredicted strain | this is what is left after F3; new input and output, approval first | idea |
| F5 | Projected pull: only the part of the start orbitals inside the occupied space | not needed so far; useful if the pull costs accuracy (ribbon 788) | idea |
| F6 | Predict the push after the move, saves one S C | risky: without the push runs fail | idea |
| F7 | Outer shell corrected only every 2nd-4th geometry | good for eps 1e-5; may excite alternating modes | idea |
| F8 | One kernel for C (1 + R) and C K | safe, belongs to A2 of the plan | open |
| F9 | Centre H and A before the approximations | small on smooth paths; needed for the transferable network | open |
| F10 | Analytic block preconditioner instead of the network | the fair test of what ML is worth | open |
| F11 | Causal comparison with shadow: lists, supports, start included | lists and supports done (E48), start missing | partly |
| G1 | Charge factor per orbital group or atom instead of one number | peptide gains 10-25 % with a larger factor, base pairs lose: one number cannot serve both (E48) | idea |
| G2 | Cheaper step after jumps (now 4.5 instead of 3.0 ms, a third of a relaxation) | direct gain for the real use | idea |
| G3 | Start orbitals without diagonalization: Lewis orbitals + a few learned steps | needed for any claim about large systems | **done (E49)** |
| G4 | Train the network on cold starts (Lewis orbitals, growing supports), so that it can be used from step 1 | now it starts at step 4, before that 14 numbers; error after step 3 is 1-2.6 eV/Å | idea, first choice |
| G5 | Start a relaxation before the start has converged (5-6 steps) | the first geometries need no accurate forces | idea |
| G6 | Several Kekulé structures or Hückel for the pi orbitals of ribbons | one structure covers only 0.5 of the worst direction | idea |
| G7 | Lists, supports and orbital pairs on the GPU | 80 % of the cold start | open |

## 8c. Fewer or sparser matrix products with cheap kernels (2026-12-28)

After E54-E58. **Only M1 is tested (E59); gains are arithmetic from the time table in [`Big_Picture.md`](Big_Picture.md).** Notation: A = CᵀHC, R = 1 - CᵀSC. Orbital-orbital work is 40 % of a geometry for stacks, 76 % for the ribbon. Making it 4x cheaper gives at most 1.4x and 2.3x in total.

| No. | Idea | What the kernel does | Risk | First test, no training |
|---|---|---|---|---|
| M1 | **Core step, then tail step** (user): very short orbitals first, larger cutoff second | two small kernels, one per range; the second gets the first correction as input | the full residual on the large support costs as much as today; keep only core-core and core-tail terms, drop tail-tail | drop tail-tail terms, measure the force |
| M2 | **Cheap A**: exact for near pairs only, far pairs extrapolated from old geometries or predicted | one number per orbital pair | forces need A in first order (energy-weighted density) | far pairs of A from extrapolation, in the step only; then also in the force |
| M3 | No push: overlap error handled by the kernel, or push on near pairs only | sees R of near pairs, returns the orthogonalizing update | slow accumulation over many geometries | push on the 13-27 % of pairs that carry 68-85 % of the squared error |
| M4 | Thin tails: one amplitude per atom instead of s, px, py, pz | predicts the direction of the tail from C, H, S | bent ribbons, sigma-pi mixing | project tails on one direction per atom |
| M5 | Core every geometry, tail every 2nd-4th (F7) | predicts the change of the tail in between | alternating modes | freeze and rotate the tails |
| M6 | No tail orbitals: predict their effect on the density of neighbouring atoms | correction of the density blocks | leaves the residual, so transfer may be lost; energy and force must stay consistent | none; needs training |
| M7 | Shorter orbitals by giving up orthogonality or by another choice inside the occupied space | chooses the mixing | needs an inverse overlap; pi orbitals of ribbons stay long | range of non-orthogonal orbitals at equal force error |

- **M1 tested (E59):** tail-tail can go from the overlap, CᵀHC and the whole orthogonalization, not from SC A. Needs a stronger pull on the tails for long runs. Left for kernels: tail-tail part of SC A, and the overlap correction for the force.
- **Rule for tests:** always 150 geometries or more; 16 hid the failure.
- **Why M2 may work:** an error dA enters the residual as SC dA, inside the occupied space, where changes do not alter the density to first order. Exact for the full preconditioner; the local kernel and the supports break it partly.
- **M8, slaved tails (2026-12-28, not tested; ceiling test running, `scripts/LBO_ML/slaved_tail_test.py`).** Carry only the short orbital Q. On the shell just outside the core the tail follows from the boundary residual, which the engine computes anyway (H Q, S Q on the neighbours): `H_bb T_b - S_bb T_b A_gg = -r_b` (Löwdin partitioning; a local Green's function, the same kind of object as the trained M). T is recomputed from Q at every geometry: not carried, not extrapolated, no T-T products, no second set of orbitals to propagate. Used for density, charges, forces, and optionally fed back into the core residual as a self-energy (H T - S T A inside the core). Why it could beat E60 - E62: there the long orbital was still carried and all its products were kept. What a kernel would learn: the tail block from the boundary residual and local H, S, A, with the loss on forces and charges against exact. Risk: first order is too weak where tails are heavy (pi orbitals of ribbons, small gaps).
- **M8 and M11, first numbers (E69, static, no training):** the tail helps only if it acts back on the core (64 - 92 % of the error of a short core gone at convergence); hard spheres lose 3.4 - 5x against amplitude supports of equal size on the ribbon, all of it in the long groups, while compact groups are better off in spheres. Next: hybrid supports, and a kernel trained for core update + tail together.
- **Correction to the sphere test of E69 (user, 2026-12-28):** the existing rule already gives every orbital its own extent, `keep = 2 C² max(H_aa - e, 2 eV) > eps` per orbital and atom (estimated energy lost by dropping the atom; `lmo_cl.py`, `ol_levels`, `ol_weigh`), so frontier / pi orbitals are wide and deep ones short. The sphere rows used ONE radius for all groups and so dropped this; the long groups that lost are the pi orbitals (a quarter of the orbitals on the ribbon). A geometric rule must keep a radius per orbital or per class. Test added: spheres with a radius per orbital, and a two-class version by orbital energy.
- **Result of that test (E71) and the design that follows:** with a radius per orbital, spheres equal today's supports at equal cost on the ribbon. The volumes are to be used as the broad phase of the lists, see [`Bounding_Volumes_Design.md`](Bounding_Volumes_Design.md).
- **M8 after training (night of 2026-12-28, E69 part 3): slaved tails do not pay as a way to speed up.** A core of eps 1e-4 with a learned tail and feedback nearly matches the long single step (0.0225 / 0.0039 against 0.0220 / 0.0035 eV/Å, large / small steps, 16 paths, 150 geometries, no failures) but its count of list terms is 0.83 of the long support on the ribbon and 0.99 on the stack. Smaller cores lose accuracy that training does not give back (1e-3: 0.030 / 0.012 at cost 0.60 / 0.89). Training mainly improves the cheap engine density (31 - 41 % on large steps). The term count overcounts the tail residual, so the true saving may be somewhat larger; not measured in time.
- **M9, loss against the exact answer with the core fixed small:** the step for Q is trained on forces and charges of the exact solution, not on the best short orbital, so it may bias Q to compensate. E61 did this for a core of 8 atoms: 0.0145 against 0.0091 eV/Å, so alone it is not enough.
- **M10, footprint by orbital type:** bond and lone-pair orbitals are short, pi orbitals long. Count which groups hold the terms before choosing one core size for all.
- **M11, orbitals confined to spheres (user, 2026-12-28; static test added to `slaved_tail_test.py`, not run yet).** Each group has a centre that moves (home atom, bond centre or weight centroid) and a radial confinement that keeps it inside Rcut. Supports become purely geometric: all atoms within Rcut of the centre. Then (1) fewer overlaps ("stones on a heap, not straws in a haystack"), (2) pairs found by bounding spheres, (3) a rebuild needs no residual pass and no numeric choice of atoms: only cells.
  - **Measured on the 3066-atom ribbon** (`debug`-only script, supports dumped by `lmo_bench supports=`): today 66 atoms per group and 69 partners; a quarter of the groups are straws (aspect ratio 3.7 - 5.5, reaching 18 - 25 Å), the median is a blob of 8.6 Å. Compact discs of the SAME sizes: main products (sum over atoms of coverage²) only 6 % fewer, pair-pair products (sum of partners²) 40 % fewer. Discs of radius 7 / 6 / 5 / 4 Å: 48 / 40 / 31 / 20 atoms per group, main products 2.0 / 2.9 / 4.8 / 9.5x fewer, pair-pair 3.3 / 4.5 / 6.8 / 11x fewer.
  - **So the gain is in the size, which the confinement makes possible to fix; the shape alone gives little for the main products.** What accuracy a sphere of 5 - 6 Å reaches is the open question (pi orbitals of ribbons, small gaps); M8 (slaved tails) is the natural partner for what the sphere cuts off.
  - **Form to try:** penalty `λ Σ_a w_ga f(|x_a - c_g|)` in the functional, w = weight of group g on atom a (the block norms exist already), f = 0 inside R0 and rising to the hard list cutoff Rcut; it also fixes the gauge, in place of the pull towards the start orbitals. Forces stay the derivative of the penalized functional. The network must be trained for it.
  - Known from linear-scaling DFT (localization regions in SIESTA's order-N functional, ONETEP, CONQUEST): works for gapped systems, the radius needed grows as the gap falls; strict orthogonality costs compactness.
- **Rule for training:** saturation comes after about 2500 iterations (6 min). Plan a night as a stack of short tests: stop when the test error is flat, two seeds only for the best, long runs never without a falling curve.

## 8d. Fragment box with a sphere per orbital inside (user, 2026-12-29; not tested)
- **Idea (user):** localized orbitals sit on neighbouring sites (atoms, bonds, like Wannier functions), so the orbitals of one group do not share a centre. Keep a bound for the group (the "fragment" of fragment-orbital methods: all its orbitals lie inside), and give each orbital its own centre and sphere inside it.
- **What the engine has (read in the code, `balls`, `fill_start`):** one sphere per group of 4 orbitals; centre = mean position of the group's home atoms; radius = distance of the farthest atom of the numeric list (times `fill`). So the group sphere already is the fragment bound. Inside it the coefficients are free; orthogonality keeps the four orbitals apart, nothing pulls them to the centre.
- **Why it may matter: the bound is loose.** Blocks of C in the sphere lists against the numeric lists: 383 625 / 283 067 = 1.36 (ribbon, 10 234 atoms), 104 438 / 45 703 = 2.3 (stack, 3248 atoms). Radius median 8.7 Å, largest 31.8 Å (ribbon); 6.7 and 10.1 Å (stack). This excess is why a step with sphere lists is slower (E79).
- **Three possible causes, not separated yet:** (a) one far atom sets the radius; (b) four orbitals with shifted centres share one sphere: with an offset d and an own radius r the group needs r + d, i.e. ((r + d)/r)² more atoms in a sheet and ³ in a crystal (Claude's estimate for d = 1 Å, r = 6 - 9 Å: 25 - 35 % in a sheet, 40 - 60 % in a crystal); (c) the true support is not round (along the ribbon; in the stack the sphere reaches into neighbouring molecules where the numeric lists have nothing).
- **How it fits the layout:** the group bound stays the broad phase and decides lists, pairs and storage (4x4 blocks per group and atom). A sphere per orbital is then a narrow-phase rule inside the blocks: which of the 4 rows of a block may be non-zero. In the present kernels that saves no time (a block is multiplied whole); it would pay only if it lets the group bound shrink, or as a cleaner confinement.
- **Cheap test first (diagnostic on the host, no new kernel):** for each orbital the centre of its weight and the radius that holds its numeric atoms; compare the atoms in the four own spheres with the atoms in the group sphere, and with a radius set by a quantile instead of the farthest atom. That separates (a), (b), (c). Then decide between: radius by quantile, regrouping so that d is small (`members`), an oriented box for elongated orbitals, or own spheres.

- **Tested the same day (static, Python, `scripts/LBO_ML/orbital_spheres_test.py`; agent's runs, table checked by Claude against the stored results; one geometry per system, best orbitals inside the support, no network).** Blocks per group relative to the numeric list at 1e-3 / force error [eV/Å]:

| rule | ribbon 378 atoms | stack 203 atoms |
|---|---|---|
| numeric list 1e-3 (baseline) | 1.00 / 0.062 | 1.00 / 0.031 |
| group sphere, engine's rule | 1.46 / 0.034 | 2.07 / 0.015 |
| own sphere per orbital, united over the group | 1.44 / 0.036 | 2.44 / 0.006 |
| numeric list with as many blocks as the group sphere | 1.46 / 0.016 | 2.07 / 0.0005 |
| group sphere shrunk to the blocks of the numeric list | 1.00 / 0.149 | 1.00 / 0.48 |
| own spheres shrunk to the blocks of the numeric list | 1.00 / 0.116 | 1.00 / 0.25 |
| group sphere, only atoms of the hydrogen-bonded pair of molecules | - | 1.24 / 0.015 |
| group sphere, only atoms of the own molecule | - | 1.09 / 0.57 (broken) |

- **Own spheres per orbital do not save blocks** (1.44 against 1.46 on the ribbon at the same error). The centres are shifted (1.2 Å median; 3.2 Å in a silicon crystal), but the group radius exceeds the largest own radius by only 0.8 Å (ribbon) and nothing (stack). Cause (b) is 2 - 3 % on the ribbon; Claude's estimate of 25 - 35 % above was wrong. Own spheres would pay only if the kernels used sparsity inside a block (atoms per orbital: 32.5 against 43.8).
- **A sphere is a worse support than the numeric list per block**, by a factor 2 - 15 in the force error at equal blocks. At equal error the group sphere needs about 1.2 (ribbon) and 1.9 (stack) times the blocks (agent's interpolation). Shrinking the radius (quantile of the weight, scaling) does not work: it cuts near atoms that matter.
- **The fragment as a limit of the sphere works for the stack:** restricted to the hydrogen-bonded pair of molecules the blocks fall from 2.07 to 1.24 at the same error. The single covalent molecule as fragment breaks it (lone pairs are cut from the N-H across the hydrogen bond). This is the user's fragment idea, applied to the bound.
- **Ribbon: no fix found.** The excess is far atoms of long orbitals and shape; a box turned to the axes of the group has 1.16 times the blocks (force error not tested). Grouping by nearest centres makes the ribbon worse (it mixes wide and short orbitals) and helps silicon.
- **Not measured:** dynamics, the network, time per step, other sizes, force errors in silicon.
- **Next in the engine (not done):** `support=spheres` with the atoms limited to a fragment list (the engine has `fill_near`: molecules that the numeric list of the group touches; check what it does on hydrogen-bonded pairs), measured on the stacks.

## 9. Proposed order

Done: network and complete method in OpenCL (E37), error against geometry step (E38). **Current work plan: [`Plan_Kernels_and_Direct_C.md`](Plan_Kernels_and_Direct_C.md).** Rule from the user: benchmark forces against the geometry step, not optimizers.

1. Done (E39): direct comparison with the shadow code.
2. **Fewer orbital-orbital products**: simple savings give only 5–10 % (E40). T4 (D and W without a second application of H, S) still open. The inverse overlap is no longer needed (E42). **Next: train the network without the inverse**, so that it learns the update of C including the push.
3. Done (E40): the floor comes from the supports. Next: eps 1e-5 at 800 atoms, adaptive supports in OpenCL.
4. **T5**: network predicts the moved charge. The network itself is almost free, the exact algebra is not. Needs approval of the new output.
5. S8: new molecules, 3 seeds.

S18 (training for eigenvalues above -0.2) is no longer needed for the accuracy: the five-frame start does it without training.

**When to stop with ML** (proposal of the review). Keep the network if it saves 20–30 % of the total relaxation time at equal accuracy and reliability, or reaches an accuracy that the cheaper models cannot. Saving one step is not enough, since a learned step costs more (E16).

## 10. Questions for the second opinion

Answered in the [review](../../chats/LocalizedOrbitals_ML_SecondOpinion_Astra.md): 1 (§9), 2 (§1), 3 (§5), 4 (§3), 5 and 6 (§10).

1. Is there a theoretical limit for a LOCAL one-step update of localized orbitals with charge self-consistency, for a given gap?
2. Is E19 a real conflict, or an artefact of a single fixed linear step?
3. Would you give bond orders (A1) or geometry only (A2, A9) to the network, given the risk of feeding errors back?
4. Is there a known, better parametrization than "M times residual", for example a unitary rotation between occupied and empty local orbitals, which would keep orthogonality by construction? How would it go with truncation?
5. Which established method is the fair competitor for relaxation of 100–1000 atoms: extrapolated SCF, purification, or orbital transformation as in CP2K?
6. What would convince a referee that the network, and not localization, earns its place?
7. What have we overlooked?

## 11. All relevant files, full paths

**Origin: first chat and prototypes**

- `/home/prokophapala/git/dftbplus/doc/prokop/chats/LocalizedOrbitals_ML.md`: the initial chat with the idea
- `/home/prokophapala/git/dftbplus/doc/prokop/chats/LocalizedOrbitals_ML_SecondOpinion_Astra.md`: second opinion (Astra 6.3)
- `/home/prokophapala/git/dftbplus/doc/prokop/chats/LocalizedOrbitals_ML_SecondOpinion_Astra_2.md`: second review, on E20–E25
- `/home/prokophapala/git/dftbplus/doc/prokop/chats/LocalizedOrbitals_ML_SecondOpinion_Astra_3.md`: third review, on E33–E34
- `/home/prokophapala/git/dftbplus/doc/prokop/reports/2026-12-25_localized_vs_shadow.md`: its analysis and numbers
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
