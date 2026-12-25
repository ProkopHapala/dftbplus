# One learned kernel for many LCAO methods: design for later

Written 2026-12-25, after E45. **Design only: nothing here is implemented or tested.** Statements about our own results cite the labbook entry; everything else is reasoning and is marked as an expectation where it matters. New network inputs need the user's approval (§9).

## 1. The idea (user)

- We train on DFTB with ONE parameter set. The network can then learn the map from geometry and elements to H, S and the Slater–Koster tables of that set, instead of learning how to solve the orbital equations.
- We called H_ij and S_ij redundant inputs. That is only true for one parameter set.
- Goal: a kernel for ANY method with localized basis functions (other DFTB sets, xTB, DFT with other functionals and basis sets). Pre-train on cheap DFTB, then fine-tune on expensive hybrid or range-separated DFT, e.g. ωB97X in pyscf.
- Training on several methods may be hard at first and then suddenly generalize ("grokking").
- Open question: drop geometry and element descriptors, or keep them?

## 2. Short answer

1. **The argument is right.** With one parameter set, (element, element, distance) determines H⁰ and S of a pair. With several methods the same geometry has several H and S, so geometry is no longer sufficient and H, S become necessary.
2. **H⁰ and S are in the present network already**, but they do not make it transferable (§3).
3. **Split the problem.** At fixed H the orbital step is linear algebra of H, S and C. No functional appears in it. Only the response of H to the density depends on the functional. The first part should transfer, the second should be small and fine-tuned (§4).
4. **Build in the exact symmetries** (energy zero, energy unit, rotation, choice of basis on the atom) instead of hoping that they are learned (§5).
5. **Keep geometry, but demote it.** It is needed for turning and for smooth cutoffs. Element and distance should not be default inputs of the operator; test them as an optional correction that is randomly switched off in training (§6).
6. **Use a continuous family of Hamiltonians, not two or three sets.** With three sets the network can recognize the set and remember three tables (§7).

## 3. What ties the present network to mio-1-1

Parameter set: **mio-1-1**, elements H, C, N, O, for training and for all accuracy tests in Python and OpenCL (`SK_DIR` in `torch_dftb.py` and `lmo_cl.py`). Only some Rust tests use matsci-0-3.

The model in use (`roll_800_J0_c0.2.pt`, `H=1`) already receives, for each pair within 4 Å, the ss, sp, ps, ppσ, ppπ values of H⁰ and S. E10 found a gain of 8–10 % after short training and 2 % after longer training, and that they can replace the distance.

| Part | Where | Why it does not transfer |
|---|---|---|
| 14 numbers per element and s/p, t₀ + t₁(e+8)/8 | `Fitted14`, base of the step | fitted to mio; the learned part only corrects them |
| element vector | `emb` | the network can store "C–N in mio" here |
| distance functions | `rbf` | same shortcut together with the element |
| absolute orbital energy (e+8)/8 | orbital network, energy channel, `bnet` | another method shifts all energies by eV |
| fixed units: H⁰/10 eV, v/4, M in 1/eV | inputs and output | another energy scale gives a wrong step length |
| H⁰, not the H of the present density | `sk_values` | DFT has no natural H⁰ |
| Mulliken charge and γ potential | atom input | depend on the basis; γ exists only in DFTB |
| one s and three p per atom, 4×4 blocks | whole code | xTB and DFT have more functions and d |
| five Slater–Koster numbers per pair | `sk_values`, `sk_blocks` | DFT blocks contain three-centre terms and do not have this form |
| 4 Å range, supports with ε in eV | `R`, `EPS` | larger basis sets and small gaps reach further |

**So the network never had to use H and S: every other input gives the same answer.** Adding H and S again is not enough. The shortcuts must become useless in training.

Already independent of the method: turning the orbitals, the five-frame start (E35), the push for orthogonality (E42), the density C(1+R)Cᵀ (E44) and the weak pull to the start orbitals (E45).

## 4. What the network must learn, without any functional

### 4.1 Part 1: the step at fixed H

With D = C Z Cᵀ, A = CᵀHC and the residual Res = (HC - SC Z A) Z, the correction X solves, to first order and at fixed H:

```
(H + σ S D S) X - S X A = -Res          σ larger than the width of the occupied band
```

The term σ S D S lifts the occupied space, so the operator is positive and has an inverse. The component of X inside the occupied space does not change the density. For a single orbital with energy e this is

```
X ≈ -(H - e S + σ S D S)⁻¹ Res
```

**Consequences**

- The exact operator is a function of H, S and D only. Element, distance, functional and basis set enter through these matrices.
- H and S alone are not enough. H - eS has negative eigenvalues (the occupied orbitals), and a local inverse of it can have the wrong sign or length. The occupied projector is missing. **D (or S D S) near the pair is therefore a natural additional input**, and possibly a better one than the element.
- S D S = (SC) Z (SC)ᵀ. S C is known in every step, so its blocks cost about one more density build. The blocks of the previous geometry, turned with the atoms, may be enough and are cheaper.
- For systems with a gap, D and the inverse decay with distance, faster for larger gaps. A local kernel is justified; its range must be measured for each class of basis set.

### 4.2 Part 2: the response of H to the density

δH = K_Hxc[δD]. This does depend on the method:

- DFTB: γ and atomic charges, a few numbers. One constant is enough for screening (E24, E31).
- GGA: Hartree plus local kernel.
- Hybrids: additional exact exchange, non-local, acts on the off-diagonal blocks of D. Charges do not describe it.

In the present flow (E44) H is built once from **extrapolated** charges and the network never corrects for the response. The DFT analogue is an extrapolated density matrix. Then part 2 may need no network at all, only the mixing factor (0.6 in E44).

**Decision for the first version:** the network does part 1. Part 2 stays outside, with one or two scalars per method.

## 5. Symmetries that can be exact

| Change | H, S, e become | Step operator M must become | How to build it in |
|---|---|---|---|
| zero of energy | H + cS, S, e + c | the same M | use only H - e_ref S and e - e_ref, e_ref from the system (e.g. centre of the gap or e_i); never absolute energies |
| unit of energy | λH, S, λe | M/λ | divide by a local energy Δ_a, output M = m/Δ_a with m dimensionless |
| rotation | blocks rotate | blocks rotate | scalars times matrices, as now |
| basis on one atom, φ → φT_a | TᵀHT, TᵀST, C → T⁻¹C | T⁻¹ M T⁻ᵀ | transform to a standard basis on each atom first, or use only products that transform this way |
| sign and mixing of orbitals | C → CU | density unchanged | as now: coupling through A |

The first two rows are cheap and remove a large part of the difference between methods. **They are worth doing even without any DFT.**

H and M transform oppositely (H like a covariant, M like an inverse). M_ab = number × H_ab is therefore not consistent for a non-orthogonal basis. The simplest consistent choice is to orthogonalize the functions on each atom (on-site S_aa = 1; this is already true in DFTB) and keep the overlap between atoms explicit.

### Proposed form: matrices as features, scalars learned

For a pair (a,b), with K = H - e_ref S + σ S D S and G_a = (K_aa)⁻¹ (at most a few functions per atom, cheap):

```
M_ab = c0 δ_ab G_a  +  c1 G_a S_ab G_b Δ  +  c2 G_a K_ab G_b  +  c3 Σ_c G_a K_ac G_c K_cb G_b  + ...
c_k  = small network( dimensionless invariants of the two atoms, the pair and the orbital )
```

- With c0 = 1, c2 = -1, c3 = 1 this is the series of the local inverse. The network corrects a sensible formula and starts from it. It replaces the 14 numbers.
- Rotation is exact, and the size of the blocks is free: s, sp, spd, or several shells per atom, with the same network.
- Invariants: traces, norms and determinants of the dimensionless blocks, S_ab and K_ab along the bond, weight of the orbital on the atom, (e_i - e_ref)/Δ.
- The c3 term contains a sum over common neighbours. It is one local product, computed once per geometry. Try without it first.
- Two energy channels as now, in the dimensionless energy.

**Expected weakness:** the plain series diverges when neighbouring blocks are strongly coupled, which is the case for covalent bonds. The coefficients must counteract this, and the limit on overshoot from E45 (error factor above about -0.9) has to be part of the training.

### Smaller first variant

Keep the present network and replace only the inputs and the units: e_ref instead of absolute energies, local energy unit, no element, no distance, optional S D S values. Same kernels, s and p only. This answers the main question (§8, X2) without new architecture.

## 6. Keep geometry and element type?

| Descriptor | Proposal | Reason |
|---|---|---|
| directions, positions | keep | turning the orbitals, rotation of blocks |
| distance in the cutoff function | keep | forces along a path need a smooth end of the range |
| distance as input | optional, switched off at random | shortcut to the tables; may help where H and S are small but not negligible |
| element vector | optional, switched off at random | same; also useless for a new element |
| physical atom values (s–p splitting, U, number of valence electrons) | instead of the element | numbers that exist in every method and are computable for a new one |
| charge, potential | as difference already contained in H | use the full H; no separate Mulliken charge |

**Random switching off (descriptor dropout):** in, say, half of the batches element and distance are replaced by zero. The network must then work from H and S alone and may use the rest as a correction. It also yields both numbers, with and without, from one training.

**Expectation:** the version with H, S and D only is somewhat worse on mio and clearly better on an unseen method. If it is not better on an unseen method, the idea is wrong or the symmetries of §5 are incomplete.

## 7. Training data: from free to expensive

| Level | Hamiltonians | Cost | Purpose |
|---|---|---|---|
| 0a | mio with smooth random changes of its tables | as now | continuous family; the network cannot recognize a set |
| 0b | other sets for H, C, N, O: 3ob-3-1, matsci-0-3 (both on disk) | as now | real differences; one set always held out |
| 1 | GFN1/GFN2-xTB (tblite is in this repository) | low | other functions per atom, other form of H |
| 2 | DFT, minimal basis, PBE | medium | three-centre terms, real density response |
| 3 | DFT, double-zeta, PBE and B3LYP | higher | basis size, exact exchange |
| 4 | ωB97X or another range-separated hybrid | highest | target; fine-tuning only |

- **Level 0a matters most.** Changes: on-site energies ±2 eV, hopping scaled by 0.7–1.3 with smooth dependence on distance, S scaled and stretched, common shift and common factor (for testing the symmetries). Reject cases where S is not positive or the gap closes.
- 3ob is made for third-order DFTB. At fixed H this does not matter: it is simply another valid pair (H, S).
- LC-DFTB (range-separated DFTB) would be a cheap step towards ωB97X. To check: which set and whether our tables can be used.

### Only matrices need to be stored

Part 1 needs, per geometry, H, S and the occupied orbitals. **No functional has to be differentiated and pyscf is not part of the training loop.** One sample = short sequence of nearby geometries, each with converged H, S, C_occ. The start orbitals are those of the neighbouring geometry, turned. Loss: density error at fixed H, as in E45, plus the limit on overshoot. The energy at fixed H can serve instead, without any reference orbitals.

Fine-tuning would start from a few hundred DFT geometries of 10–30 atoms (a guess). The point of X6 is to measure how many are needed.

### Lessons from E45 for the data

- Molecules must be larger than the supports. In molecules of 12 atoms the network never sees the end of a support, and exactly there it later fails. Include stacks and 30–50 atoms.
- The start orbitals must span the occupied space, and the p functions turn together with the molecule.
- Judge by long paths, not only by the error of one step.

### pyscf: practical points to check first

- Order and normalization of p and d functions differ from ours (ours: s, p_y, p_z, p_x).
- Basis functions on one atom are not orthogonal; core electrons are present. Use effective core potentials or freeze the core, otherwise 1s energies destroy every energy scale.
- Localized occupied orbitals: Lewis start as now, or Foster–Boys / Pipek–Mezey from pyscf.
- Avoid diffuse functions at first: nearly dependent S and long tails.
- Large basis sets: either let the blocks grow (§5), or project to a minimal set of atomic orbitals adapted to the molecule (intrinsic atomic orbitals), use the learned step there and a diagonal step for the rest. The second keeps 4×4 blocks and the present GPU kernels.

## 8. Experiments, in this order

Each has a stop rule. All at fixed H first; forces and paths afterwards.

| No. | Experiment | Question | Go on if |
|---|---|---|---|
| X0 | present network, unchanged, with 3ob and matsci (`SK_DIR`) | how bad is it really? Baseline | always |
| X1 | X0 with shifted (H + cS) and scaled (λH) mio | does it violate the symmetries as expected? | always |
| X2 | small variant (§5), trained on mio only: (a) as now, (b) symmetric units, (c) b without element and distance, (d) c with S D S | what does each step cost on mio and gain on 3ob? | (c) or (d) beats (a) on 3ob |
| X3 | best of X2 trained on level 0a, tested on 3ob and matsci | does the random family generalize to real sets? | at most 1.5× worse than a network trained on that set |
| X4 | matrix features (§5) against X3, same number of parameters | is the general form as good? | needed before xTB and DFT |
| X5 | X4 on xTB, then PBE in a minimal basis, without retraining | first transfer to another kind of method | better than the untrained series |
| X6 | fine-tuning on ωB97X with 10, 30, 100, 300 geometries, against training from zero with the same data | **is pre-training worth it?** Main figure of a paper | pre-trained needs at least 3× fewer DFT geometries |
| X7 | paths with one Fock build per geometry | is it useful? | see below |

**X0 and X1 need no training and no new code beyond a script. Start there.**

Rules: hold out whole METHODS, not only molecules. Three groups are reported: known molecule/new method, new molecule/known method, both new. The present test molecules have been used for every design choice, so final numbers need new ones. Use at least two seeds; earlier scatter was up to 9 %.

Comparisons that must be beaten: (1) local block inverse of K without any learning, (2) network trained only on the target method, (3) for DFT: the usual start from the previous density plus DIIS.

### Metric for DFT is different

In DFTB the network must cost less than a few sparse products. **In hybrid DFT building the Fock matrix dominates by far, so the relevant number is Fock builds per geometry**, and the network may be larger. The scheme of E44 fits well: extrapolate the density, build H once, one learned step, forces with the first-order correction for the changed density. Whether that force is accurate enough with exact exchange is open; without the correction a second Fock build is needed.

Possible advantage: hybrids have larger gaps than PBE. The operator should then be shorter-ranged and the orbital step easier (expectation).

## 9. Grokking: what to expect

Grokking was described for small algorithmic tasks: a network first memorizes the training examples, and much later, usually with weight decay, finds the general rule.

- **For it:** our target is such a rule, an approximate inverse of known matrices.
- **Against it:** our network has fewer than 10,000 parameters. It probably cannot memorize a continuous family, so there may be no memorizing phase and no sudden jump, just a slow decrease or a plateau.
- **A plateau can also mean a wrong form** (missing input, broken symmetry). From outside both look the same. E17 is the warning: the "floor" there came from inputs in conflict, not from too little training.

**Test:** follow the error on training methods and on held-out methods in ONE long run with weight decay, at two widths. Before that, overfit a small mixed set (two methods, few molecules). If this fails, more training time is pointless and the inputs or the form must change.

**Recommendation:** do not rely on grokking. Every symmetry built in is one thing less to discover.

## 10. Risks

| Risk | Sign | Answer |
|---|---|---|
| the network recognizes the method and remembers it | good on known, bad on held-out methods | level 0a, descriptor dropout |
| general kernel worse than the special one for DFTB | X2, X3 | acceptable if below the error of the supports (E40, E45); otherwise keep a special DFTB network |
| one operator for all perturbations is limited anyway | E22, E30 | measure the best possible operator for the new method first |
| overshoot at far tails | long paths fail | limit in training, pull to the start orbitals, long-path test |
| S D S as input is noisy or feeds back errors | instability after some geometries | use the turned one of the start geometry |
| large, nearly dependent basis | huge M, bad conditioning | projection to a minimal set |
| cost on the GPU for DFTB | time per geometry | S D S from the previous geometry, no c3 term |

## 11. Decisions for the user

1. New inputs: S D S near the pair; energies relative to e_ref; physical atom values instead of the element vector.
2. Remove element and distance as default inputs, keep them with random switching off for the comparison.
3. Which comes first: transferability (X0–X3), or finishing the one-step relaxation for DFTB (renewal of the start orbitals, E45)? **Recommendation: X0 and X1 are small and can be done at any time; finish the relaxation before X2.** It shows whether one step per geometry works in the application at all, and that is the basis for every other method.

## 12. Related documents

- [`LABBOOK.md`](LABBOOK.md): E10 (H and S as inputs), E17 (conflicting inputs), E22 and E30 (limits of one operator), E24 and E31 (charge response), E42, E44, E45
- [`ML_Design.md`](ML_Design.md) §7: present architecture and literature; DeePTB and SLEM learn H, S or D, whereas we learn the step that solves for the orbitals
- [`IDEAS.md`](IDEAS.md) §7: first note of this idea
