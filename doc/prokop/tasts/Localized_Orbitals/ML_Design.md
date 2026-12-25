# Learned electronic step (PyTorch)

> First training done, see [`Stage2_ML_Results.md`](Stage2_ML_Results.md). It uses data made on the fly instead of exported relaxations, and the energy after several steps as the loss (stage c below, directly).

*Superseded:* the earlier rule "no ML before Stage 4" was dropped; the model is developed in Python first.

**Current architecture: §7** (strictly local kernel, elements, equivariance, literature). Sections 2–3 describe the earlier plan and remain as background.

## 1. What is learned

Learn the preconditioner first: the operator M that turns a residual into a step. Do not learn the orbitals or the energy.

- M only proposes a direction. The solver still minimizes the DFTB energy, so a poor model costs iterations, not accuracy.
- Localized orbitals can rotate among themselves without changing the energy, so orbital coefficients are ambiguous training targets. The density is not.

**Learn on the density, apply to the orbitals.** The same M serves both:

```
density   δP = -(1 - PS) M K + transpose      K = (1 - SP) H P
orbitals  δC = -(1 - PS) M Res                 Res = HC - SC O⁻¹ CᵀHC
```

## 2. Form of the model

M is a table like Slater–Koster: for each element pair at most five radial functions (ssσ, spσ, psσ, ppσ, ppπ), plus two on-site values per element (s, p).

- It is rotationally equivariant by construction, with few parameters.
- **It can reuse our kernels.** A table in the `SkGpuPack` layout can be assembled on atom pairs by `hs_assemble` and applied by `sg_precond` (dense C) or a planned product (sparse C). To check: `hs_assemble` fills two matrices, H and S, and applies the taper; one output would be unused.
- **M must be positive**, otherwise the step can go uphill. Use `M = L·Lᵀ`. With a symmetric L this is two products with the same sparse matrix.
- In the toy model an unconstrained M removed about 98 % of the error for alkanes and 90 % for polyenes, but did poorly for formamide, where it was not positive and 70 % of the steps fell back.

Possible extensions, one at a time and only if needed: dependence on orbital energy (a few Laplace terms), dependence on the local environment.

A truncated C has the region problem from `Solver_Design.md` §4.2: a global M cut to the support overshoots. Learn the region matrix, or test whether `L·Lᵀ` with L cut to the support is good enough.

## 3. Training

1. **Data from the solver.** Export geometry, elements, S, H, P, K and the converged change of P from real relaxations. Split by molecule, not by geometry.
2. **Stage a, linear fit.** The step is linear in the parameters of M, so the first model is a least-squares problem (`dm_relax.py`: `LearnedSK.add_data`, `fit`).
3. **Stage b, energy as the loss.** To second order the energy after a step is quadratic in the parameters, `dE(θ) = -4b·θ + 2θᵀAθ`. This needs no converged reference.
4. **Stage c, several steps.** Train through a few solver steps in PyTorch, with `M = L·Lᵀ`.

## 4. Interface

The Rust crate has no Python binding today, and none is needed to begin:

- Rust to Python: `.npy` files written by a `dftb_engine` script, stored under `debug/`, never committed.
- Python to Rust: one table file with radial functions per element pair, loaded like a Slater–Koster set. Record the p order [py, pz, px], units (Ha, Bohr) and cutoffs in the file.
- Inference runs in the existing OpenCL kernels. PyTorch is not needed at run time.

Installed here: torch 2.7.1 with CUDA, pyopencl 2025.2.6. The GPU has 4 GB and is shared; the linear fit should run on the CPU.

## 5. Later: a learned starting guess

After the preconditioner works: predict the change of the orbitals from the displacement of the atoms, as a correction to the rotated orbitals. In the toy orbital code the learned step did not yet pay off (`LearnedStep` in `lmo_relax.py`), so this is research, not a planned gain.

## 6. When it counts as a success

- Baseline: the region inverse of Stage 3, not a diagonal preconditioner.
- Measure: total time to the relaxed geometry on molecules **not** in the training set, including a polar one such as formamide.
- Required: the same final energy and geometry, and no increase in failed line searches.
- If a model does not beat the baseline, keep the baseline.

## 7. Architecture: a strictly local, equivariant kernel (decision 2026-12-25)

Take the ideas of MACE [1], not its message passing. Code: `scripts/LBO_ML/stencil.py`.

### 7.1 Why simpler than MACE

- **Cost.** DFTB is already cheap. The kernel must cost less than the electronic steps it saves, and for small molecules a message-passing network can cost more than DFTB itself.
- **The solver already passes messages.** Every step applies H and S, so the residual seen by the kernel carries information from the neighbours, and the next step carries it further. The network only turns the residual into a good local correction.
- **Parallelism.** Message passing enlarges the region each atom depends on. This is the argument of Allegro [2], which is strictly local and reports that one tensor-product layer already beats deep message-passing networks on QM9. SLEM [3] is strictly local for H, S and the density matrix.

| Taken from MACE / ACE | Dropped |
|---|---|
| element embeddings | repeated message passing |
| smooth radial functions with a cutoff | 128 channels |
| equivariance by construction | high angular momenta, Clebsch–Gordan products |
| many-body terms as products of ONE neighbour sum | |

`L=0`: an atom is described by its element, charge and potential. `L=1`: plus one sum over neighbours within 4 Å (a descriptor, not message passing). `L=2` and deeper are not pursued. If `L=1` is not clearly better, `L=0` wins.

The atom and pair networks run once per geometry. Only the small orbital scaling and one sparse product are repeated in every electronic step.

### 7.2 Elements: not combinatorial

| Approach | Treatment of S elements | Growth |
|---|---|---|
| Behler–Parrinello [4] | one network per central element; separate descriptors per neighbour element, or pair of elements for angles | ~S² angular descriptors in each of S networks |
| ACE [5] | separate coefficients for each element combination of a ν-neighbour term | ~S^(ν+1) |
| Tensor-reduced ACE [6], MACE [1] | every element is a learned vector of K channels | ~S·K |

Instead of one bin per element, each neighbour is added to K mixed channels:

```
A_k(a) = Σ_b w_k(z_b) · R_k(r_ab) · Y(direction ab)
```

Many-body terms are products of these sums within a channel. A new element adds one vector w, not new pairs and triples.

**For us.** H, C, N, O give only 10 element pairs, so a table per pair is affordable. The combinatorics starts with angles: 4 centres × 10 neighbour pairs = 40 types. We use one network for all pairs:

```
(ssσ, spσ, psσ, ppσ, ppπ) = MLP(h_a, h_b, radial(r_ab))      h_a starts from the learned vector of element a
```

Rare pairs such as N–O then share data with common ones. `T=1` in `stencil.py` replaces this network by a table per pair, as a control.

> These element vectors tie the network to one parameter set. For a kernel that works with other methods see [`Transferable_LCAO_Design.md`](Transferable_LCAO_Design.md).

### 7.3 Equivariance

- MACE carries vectors and higher tensors and combines them with Clebsch–Gordan products.
- We have only s and p orbitals. The network sees invariants and returns **scalars**, which multiply Slater–Koster blocks built from the bond direction. DeePTB [7] uses the same principle for environment-dependent Slater–Koster integrals.
- The five blocks are the complete set for an s,p block that depends only on the axis between the two atoms.
- Directions enter the atomic description as |Σ_b x_b u_ab|², which is invariant.
- Possible extension if two-centre blocks are too limited: blocks built from the summed neighbour directions of an atom.

### 7.4 Loss without reference solutions

E (energy after steps 1–3) + R (residual on the support) + O (|1 − CᵀSC|). Label-free training on the Kohn–Sham residual is known [8], and so is training a guess through the solver [9]. The electron count is exact in the training energy, which uses the exact inverse of CᵀSC; the GPU step uses 1+r+r², so its count is only as good as O.

A learned sparse approximate inverse applied as plain sparse products suits GPUs [10]; our kernel is of this type.

### 7.5 Papers

Known from abstracts and search summaries, not read in full for this project.

1. MACE: Batatia et al., arXiv 2206.07697
2. Allegro: Musaelian et al., Nat. Commun. (2023), arXiv 2204.05249
3. SLEM / DeePTB-E3: arXiv 2407.06053
4. Behler, Parrinello, Phys. Rev. Lett. 98, 146401 (2007) (article number not confirmed by our search)
5. ACE: Drautz, Phys. Rev. B 99, 014104 (2019)
6. Tensor-reduced representations: Darby et al., Phys. Rev. Lett. 131, 028001 (2023), arXiv 2210.01705
7. DeePTB: Gu et al., arXiv 2307.04638
8. Self-consistency training: arXiv 2403.09560
9. SAIL, training through the solver: arXiv 2604.21657
10. Learned sparse approximate inverses on GPUs: arXiv 2510.27517
