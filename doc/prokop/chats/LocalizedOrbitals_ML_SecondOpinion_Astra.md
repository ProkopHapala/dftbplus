> Second opinion by Astra 6.3, received 2026-12-25 on `LABBOOK.md` and `IDEAS.md`. Verbatim copy; our answers and tests are in `doc/prokop/tasts/Localized_Orbitals/LABBOOK.md` from E20 on.

# Second opinion on ML-LMO

I read the LABBOOK, IDEAS, the design documents, the experimental results and the original discussion. I also checked the mathematical form of the current solver and training procedure. This is a conceptual review. I haven't run experiments or modified anything.

My main conclusion is that you may be asking the network to solve a much harder problem than necessary. Your original idea of learning the electronic response to a change in geometry is, in my opinion, more promising than learning a universal iterative electronic minimizer.

I would keep much of the present architecture, but reconsider what exactly it should learn.

———

## 1. Separate electronic prediction from electronic relaxation

This is my strongest recommendation.

Currently you have effectively

Δ C=-M_{θ} R

where R contains two physically different contributions:

- The electronic response required by the displacement of nuclei.
- The electronic error inherited from the preceding geometry.

Linearizing around a converged solution gives

\[
R \approx K\,\delta C_{\rm error}+G\,\Delta X
\]

where K is the electronic Hessian and G is the mixed electronic-nuclear derivative, expressed in your locally rotated frame.

The present network must approximate K⁻¹ accurately enough to predict the response and simultaneously remain stable against arbitrary electronic perturbations.

These are very different learning problems.

Consider instead

\[
\boxed{
\Delta C =
-M_{\rm stable}R
+N_\theta\Delta X
}
\]

where:

- \(M_{\rm stable}\) is a conservative electronic preconditioner, possibly a damped version of your 14 numbers.
- N_{θ} learns the missing response to nuclear motion.

The second term should vanish identically when the geometry does not change.

An even more natural formulation, close to your original idea, is

\[
\Delta C =
-M_{\rm stable}R
-\Delta M_\theta R_{\rm geom}
\]

where \(R_{\rm geom}\) is the change in residual caused by changing geometry while transporting the same electronic state. It could also be approximated directly from Δ H,Δ S and local strain.

### Why this could solve E19

At fixed geometry, the learned correction disappears. Stability is then determined by the conventional electronic solver.

During nuclear motion, the network can be aggressive in predicting the electronic response without repeatedly amplifying its own previous mistake.

There is also a dimensionality argument. Nuclear displacements occupy approximately 3N dimensions. The electronic tangent space of your truncated orbitals can have tens or hundreds of dimensions per atom. Learning the inverse Hessian on the subspace excited by nuclear motion could be substantially easier than learning it everywhere.

This also suggests a new interpretation of E19. The network trained on fresh starts may already be a good approximation to the inverse Hessian on the subspace excited by nuclear displacements, while behaving arbitrarily outside it.

I would give this idea higher priority than A3.

———

## 2. I think E13 needs one more experiment before accepting its conclusion

E13 is an excellent experiment, but it establishes a weaker result than the LABBOOK sometimes attributes to it.

You established that, for a particular residual R, there exists a local operator such that

\[
M R \approx \Delta C_{\rm exact}.
\]

You haven't established that the same operator works for many independent residuals around the same electronic state.

Even a diagonal matrix can map almost any single vector to almost any other vector, provided its components are nonzero and the diagonal coefficients are unrestricted.

### Proposed experiment — E20

Take one molecule at one reference geometry. Generate, say, 50 independent infinitesimal distortions.

Fit one common set of free kernel coefficients to all the distortions simultaneously. Then evaluate it on additional independent distortions of that molecule.

Repeat with three classes of perturbations:

| Perturbation | What it measures |
|---|---|
| Nuclear displacements | Ability to predict physical electronic response |
| Random electronic perturbations | Ability to act as a general preconditioner |
| Electronic errors produced by the network itself | Ability to recover from its own mistakes |

Compare diagonal, SK, general 4×4, orbital coupling and different ranges.

This removes the difficulty of chemistry, transferability and neural-network optimization. It tests the representational power of the operator itself.

I would rank this alongside D1 as the most informative next experiment.

If the common 4 Å operator works exceptionally well for nuclear perturbations but fails for electronic perturbations, that would strongly support the separation proposed in §1.

If even the free common operator struggles with nuclear perturbations, additional network capacity may be addressing the wrong limitation.

———

## 3. Should you use occupied–virtual rotations?

My answer is yes as a mathematical description of the physical response, but probably no as the primary representation of your sparse solver.

For orthonormal occupied and virtual orbitals, the natural first-order response is

\[
\delta C_{\rm occ}=C_{\rm virt}\kappa
\]

and, ignoring charge response for a moment,

       ⟨ a|δ H-ϵᵢδ S|i⟩
κₐᵢ= -──────────────────.
            ϵₐ-ϵᵢ

This is an exceptionally useful equation for thinking about what the network should learn.

It tells you that the essential objects are:

1. The occupied–virtual coupling generated by a perturbation.
2. The corresponding excitation energy.
3. The screening due to electronic self-consistency.

There is no need to construct all the virtual orbitals explicitly.

### Your nonorthogonal representation is actually an advantage

With

P=C(C^{T}SC)⁻¹C^{T}

the occupied projector already satisfies

PSP=P

for any full-rank C, assuming the exact inverse.

You therefore have a physically valid occupied subspace without requiring mutually orthogonal localized orbitals.

E11 is strong evidence for keeping this property. Explicit orthogonalization or exact unitary transformations generally spread orbitals beyond their individual supports. Truncating them again loses the property you worked to enforce.

Instead, I would distinguish two components of an update:

\[
\delta C_{\rm physical}=(I-PS)\delta C,
\]

\[
\delta C_{\rm gauge}=PS\delta C.
\]

The first changes the occupied subspace. The second mixes occupied orbitals among themselves and leaves the exact density unchanged to first order.

With different hard supports, this distinction becomes approximate after truncation. Nevertheless, it is extremely useful diagnostically.

### A potentially important overlooked instability

There is directly relevant prior work by Shi, Karaguesian and Khaliullin, Robust linear-scaling optimization of compact localized orbitals.

They identify nearly invariant mixing between compact occupied orbitals with strongly overlapping localization regions as a source of slow and unstable optimization. They construct an approximate Hessian to identify these problematic modes.

This is close enough to your problem that I would read it carefully before designing B2.

Your instability could involve three different mechanisms:

- Charge oscillations.
- Excessive correction of genuine occupied–virtual excitations.
- Drift in nearly redundant occupied–occupied directions, eventually causing ill-conditioning of C^{T}SC.

They require different remedies.

———

## 4. A better physical interpretation of your orbital coupling B

I think E15 is one of your most interesting results, and deserves more attention than it currently receives.

In an orthonormal representation, the frozen-Hamiltonian linearized orbital problem has the structure of a Sylvester equation,

\[
H_{\rm virt}X-XH_{\rm occ}=-R.
\]

Its inverse depends on both occupied and virtual energies.

Your current structure

Δ C=-M(R+RB)

is approximately a separable approximation to the inverse of this two-sided operator.

That gives a systematic way of improving it.

For a positive excitation gap,

  1      ∞
───── =  ∫ e^{-t(ϵₐ-μ)} e^{t(ϵᵢ-μ)}  dt.
ϵₐ-ϵᵢ    0

A quadrature approximation immediately suggests

┌───────────────────┐
│        K          │
│  Δ C=- ∑ Mₖ R Bₖ  │
│       k=1         │
└───────────────────┘

where each Mₖ acts in atomic-orbital space and each Bₖ in occupied-orbital space.

The interpretation is quite physical:

- One channel describes stiff, high-energy excitations.
- Another describes intermediate excitations.
- Another describes soft, near-gap excitations.

The network can learn local approximations to these factors. You don't need to calculate exponentials.

This generalizes both A8 and E15. Crucially, it permits the spatial response to depend on the occupied excitation channel.

### A particularly strong cheap baseline

Before adding more networks, try replacing the individual orbital energy in your 14-number model by the occupied Hamiltonian matrix itself.

In the orthonormal limit, instead of

Δ Cᵢ=-[D₀+D₁ϵᵢ]Rᵢ

use

Δ C=-D₀R-D₁RA.

The corresponding nonorthogonal version needs the appropriate overlap factors.

This costs a sparse orbital coupling product, which E16 already estimates to be very cheap.

It has another attractive property. In the unrestricted orthonormal case, it transforms correctly under arbitrary rotations of occupied orbitals. Using only diagonal orbital energies loses that property.

I would be genuinely interested to see how much of the learned B improvement survives against this baseline.

———

## 5. A1 — Absolutely use electronic information, but retain its directional character

I agree that the previous density matrix is probably the most valuable missing descriptor.

However, reducing it immediately to five Slater–Koster numbers per bond may discard much of its useful information.

Consider the on-site p-orbital density block,

       ⎛  Dₓₓ    D_{xy}  D_{xz} ⎞
Dᵖᵖₐₐ= ⎜ D_{yx}  D_{yy}  D_{yz} ⎟.
       ⎝ D_{zx}  D_{zy}  D_{zz} ⎠

Its traceless part,

          1
Qₐ=Dᵖᵖₐₐ -─Tr(Dᵖᵖₐₐ)I,
          3

contains information about electronic anisotropy.

In a planar conjugated molecule, it may distinguish the out-of-plane direction from the in-plane directions, even when purely geometric coordination descriptors are ambiguous.

Similarly, the off-site density blocks contain information about bond character, polarization and the orientation of neighbouring electronic environments.

I would try combining A1 and A6 directly:

Mᵖᵖₐₐ=αₐ I+βₐ Qₐ.

Allow the network to predict only the scalar coefficients.

Other inexpensive equivariant contributions could come from

Dᵖˢₐₐ(Dᵖˢₐₐ)^{T},   ∑ Dᵖᵖ_{ab}(Dᵖᵖ_{ab})^{T}.
                    b

Use a consistent treatment of the nonorthogonal AO metric where appropriate.

This gives you electronic anisotropy without introducing a general-purpose equivariant neural network.

I particularly like this because the electronic state already contains information gathered through the previous global solution. A local network can exploit that information without reconstructing it through several rounds of geometric message passing.

I would compare four variants at equal capacity:

| Inputs | Question |
|---|---|
| Geometry only | How much does chemical geometry explain? |
| Geometry + charges | Present electronic baseline |
| Geometry + scalar bond orders | Is conjugation information sufficient? |
| Geometry + density tensors | Does directional electronic information matter? |

Also compare exact previous densities with densities produced during actual approximate relaxation. Their difference measures the feedback risk directly.

———

## 6. E17 does not yet prove conflicting inputs are the main limitation

The name-tag experiment is clever. I agree with the general direction, but I would be more cautious about the conclusion.

Random tags simultaneously provide:

- Distinct identities.
- Additional high-dimensional features.
- Easier separation of training samples.
- The ability to memorize arbitrary molecule-specific corrections.

Their success establishes that additional identifying information helps memorization.

It does not establish that physically indistinguishable environments require different responses. Likewise, similar training-molecule and unseen-molecule errors are consistent with underfitting, but are insufficient to establish its cause.

A cleaner experiment would be to construct chemically controlled pairs.

For example, compare:

- An isolated double bond and a conjugated double bond at the same length.
- Carbonyls in different electrostatic environments.
- The middle bond of polyenes of increasing length.
- Identical local fragments connected to different remote electron donors or acceptors.

Apply the same infinitesimal local distortion and measure the electronic response.

Then ask whether the differences can be predicted from local geometry, density, electrostatic potential or more distant electronic information.

This would be much more convincing scientifically than the name tags. It might even produce one of the central figures of the paper.

———

## 7. Charge response — there is a more systematic approach than B2

Near equilibrium, the electronic Hessian of SCC-DFTB has the schematic structure

K=K₀+J^{T}γ J

where J maps orbital changes to atomic charge changes, and K₀ represents the remaining frozen-potential curvature. Here all quantities are understood on the independent electronic degrees of freedom.

This is interesting because the charge space is much smaller than the orbital space.

Suppose you have a reasonable approximation M≈ K₀⁻¹. The Woodbury identity gives

K⁻¹ = M-MJ^{T} (γ⁻¹+JMJ^{T})⁻¹ JM.

The practical significance is that you could separate:

- A local, learned orbital response.
- A much smaller collective screening problem in atomic charge space.

You do not need to form or invert these matrices explicitly. The equation tells you what approximation to seek.

In particular, JMJ^{T} behaves like an approximate electronic susceptibility in charge space. For an insulator, a local charge-transfer model assembled from bond polarizabilities may be a useful approximation. Charge conservation should be built into that model, including its response to a uniform potential shift.

This gives a physically interpretable route to a learned dielectric preconditioner.

I would investigate this if D1 confirms that unstable modes have substantial charge character.

One warning about the proposed B2 equation in IDEAS: with nonorthogonal localized orbitals, the charge derivative must include the variation of Z=(C^{T}SC)⁻¹, as well as both contributions to the Mulliken population. Otherwise a pure occupied-space reparameterization can spuriously appear to move charge.

———

## 8. D1 — What I would actually measure

I agree with its first-place ranking. I would extend it slightly.

At a fixed geometry, take a well-converged solution inside the chosen supports. Perturb it slightly and characterize the linearized update

\[
T=\frac{\partial C_{\rm next}}{\partial C}.
\]

For each problematic mode, measure:

| Quantity | Interpretation |
|---|---|
| Growth of density error | Physical electronic instability |
| Growth of charge error | SCC feedback |
| Growth of orbital coefficients with little density change | Nearly redundant orbital mixing |
| Smallest eigenvalue of C^{T}SC | Approaching linear dependence |
| Excitation energy and frontier-state content | Small-gap physics |
| Spatial participation ratio | Local versus collective mode |

Repeat with frozen charges and with the exact overlap inverse.

The second control is particularly important. Your improved inverse has the algebraic property

I-OZ=(I-O)⁶

before sparse approximation and rounding.

That is excellent near the identity. But a collective eigenvalue of I-O approaching unity can make the approximation deteriorate even when every individual off-diagonal overlap looks reasonably small.

### Don't restrict the analysis to spectral radius

The learned update is generally nonsymmetric. It can therefore have transient amplification even if all eigenvalues lie inside the unit circle.

Measure both

ρ(T)  and  ‖Tᵏ‖

for a few small k, using a physically meaningful density or energy norm.

This matters particularly because you care about one or two steps, and the geometry changes after each application.

### B1 should wait for this analysis

A small residual does not necessarily mean a small electronic error. For a soft Hessian mode,

Rᵢ=λᵢ eᵢ,

so a large error can have a small residual.

Furthermore, the final stages of relaxation may be precisely where repeated unstable single steps have enough time to accumulate.

I would prefer an adaptive criterion based on estimated force error and observed contraction, rather than residual magnitude alone.

———

## 9. There is a theoretical locality limit, but the gap alone does not determine it

Your 4 Å result is interesting, but I would resist interpreting it as an intrinsic response length.

Consider even a simple one-dimensional operator

K(q)=a+bq².

Its inverse in real space decays approximately as

K⁻¹(x)∝ e^{-|x|/ξ},   ξ=√(b/a).

As the softest mode approaches zero, the required response range grows.

The corresponding relationship in an electronic system depends on band dispersion, the gap, screening, orbital localization and which perturbations actually excite the soft modes.

There is another subtlety. The locality of your kernel is different from the locality of the entire update. The residual already contains Hamiltonian products, orbital coupling and global electrostatic information.

I would perform a controlled scaling experiment with polyacetylene:

- Fix chain length and vary bond alternation to tune the gap.
- Fix bond alternation and vary chain length.
- Distort one central bond.
- Measure the spatial decay of the exact density response.
- Compare the best common local operator at several ranges.

This separates finite-size effects, gap effects and architecture limitations.

If only a few collective modes are responsible for the loss of locality, B5 becomes much more attractive. A small global correction could be more economical than extending every local block.

———

## 10. What would convince a referee that ML earns its place?

At present, I think you have a strong case for localized orbitals and a promising case for learned acceleration.

The most impressive observations to me are:

- E05 — local rotation reduces the energy error of a twisted ribbon from 201 to 2.2 meV/atom.
- E11 — allowing nonorthogonal compact orbitals removes most of the apparent accuracy limitation.
- E03 — fourteen fitted coefficients already replace many conventional iterations.
- E15 — orbital coupling gives a significant improvement at very little computational cost.

The neural network's independent contribution needs a more demanding comparison.

### The baseline ladder I would require

| Method | What it establishes |
|---|---|
| Conventional SCC with warm starts and good extrapolation | Practical external competitor |
| Localized orbitals + conventional preconditioner | Benefit of localization |
| Localized orbitals + 14 fitted coefficients | Benefit of fitted optimization |
| 14 coefficients + analytical orbital coupling | Benefit of respecting the occupied Hamiltonian |
| Previous method + simple density-dependent coefficients | Benefit of electronic descriptors |
| Full neural network | Benefit of nonlinear learned response |

All localized variants should have the same orbital transport, supports, corrected inverse, mixing, training opportunities and convergence requirements.

I would include density extrapolation as an external competitor. Grassmann extrapolation for accelerating geometry optimization, Askarpour et al. (2025) is particularly relevant. Conventional extrapolated SCC-DFTB is the most important practical comparison. CP2K-style orbital transformation is primarily a methodological comparison.

### The main figure should be a Pareto plot

Horizontal axis: total wall-clock time to a relaxed geometry.

Vertical axis: maximum atomic force evaluated independently with fully converged reference electronics at the resulting geometry.

Additional reported quantities:

- Fraction of failed relaxations.
- Final reference energy.
- Number of geometry steps.
- Electronic evaluations per geometry.
- Worst-case and 95th-percentile force errors.
- Behaviour as a function of system size and gap.

E18 is encouraging, but 0.007 meV/atom above a reference trajectory after twenty BFGS steps does not establish convergence to the required geometry. Soft torsional modes can move considerably for very little energy.

For the final evaluation, I would freeze a chemically independent test set now, use several training seeds and report paired improvements per molecule. Keep near-gap-closing cases as a separate stress-test category.

### My stopping rule

I would modify your proposed rule of saving one electronic step.

E16 already shows that two learned steps cost approximately as many operations as three fitted steps. Saving one step may therefore have negligible practical value.

My suggested research criterion would be:

Continue pursuing the full network if it achieves a reproducible 20–30% reduction in total relaxation time at equivalent final accuracy and reliability, or enables an accuracy regime that the cheaper models cannot practically reach.

That percentage is my suggested decision threshold, not an experimentally established number.

Otherwise I would retain the simpler model for production, while publishing the discovered structure of the electronic response if it is scientifically interesting.

———

# My revised ranking

These priorities reflect expected scientific information and potential impact, rather than measured probabilities.

| Rank | Idea | Reason |
|---:|---|---|
| 1 | D1 extended — identify unstable physical and redundant modes | Determines which mathematical problem needs solving |
| 2 | E20 — one common free operator for many perturbations | Tests the actual representational limit |
| 3 | Separate nuclear response from electronic error correction | Potential resolution of E19 and route to one step |
| 4 | Analytical orbital coupling using the occupied Hamiltonian | Cheap, strong baseline and physically motivated improvement |
| 5 | A1 + A6 — density-dependent anisotropic operators | Uses electronic information already available |
| 6 | Several separable response channels MₖRBₖ | Systematic extension of E15 |
| 7 | B2 — charge-space screening | Potentially very important if D1 supports it |
| 8 | A5 — geometry-dependent extrapolation | Strong practical competitor, especially for MD |
| 9 | A3 — train the actual two-step procedure | Sensible if two steps remain necessary |
| 10 | A2 — wider network and longer training | Useful control after establishing representational limits |

I would move B1 down until the instability is understood. I would also postpone online adaptation, spectral penalties and larger geometric descriptors.

## Final judgement

I think the most interesting scientific question in this project is:

> Is the electronic response of a gapped molecule to nuclear motion sufficiently local and low-dimensional that it can be represented by a transferable operator acting on the previous electronic state?

Your experiments already provide encouraging evidence for this hypothesis.

The particularly attractive possibility is that the previous electronic state contains nearly all the nonlocal chemical information you need. The learned operator would only have to describe how that information changes under local strain, while a conventional variational solver maintains electronic stability.

That is the direction I would explore before spending substantial effort on larger networks or GPU optimization.
