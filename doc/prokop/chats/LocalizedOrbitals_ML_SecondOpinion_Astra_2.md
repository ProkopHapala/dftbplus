> Second review by Astra, received 2026-12-25, on entries E20–E25 of `LABBOOK.md`. Verbatim copy; our tests are in the lab book from E26 on.

Yes. After reading E20–E25, I think there are several genuinely interesting new directions. The results change my assessment of the project substantially.

The most important discovery may actually be E24. You found that the electronic minimization problem can be decomposed into a predominantly local orbital response and a collective charge response, and that the latter can be approximated surprisingly well by a graph Laplacian with one universal coefficient.

This gives the method a much stronger physical foundation. It also suggests further simplifications that could make it considerably cheaper.

I would pursue the following ideas, approximately in this order.

———

# 1. Can we eliminate the screening matrix inversion entirely?

This is my strongest new suggestion. I think there is a good chance it works.

Currently, you calculate

δ q=(I+χ_{b}γ)⁻¹δ q₀

where χ_{b}=cL is your approximate bond susceptibility.

Then you calculate the potential correction

δ v=γδ q

and apply the orbital preconditioner again with the corrected residual.

The unfortunate thing is that you have introduced a dense Nₐₜₒₘ× Nₐₜₒₘ linear solve into an otherwise localized algorithm.

But consider your own stability analysis from E24.

### Replace the entire inverse with one scalar

Try simply

┌────────────┐
│ δ v=αγδ q₀ │
└────────────┘

No bond graph, no susceptibility calculation, no matrix inversion.

Just one additional Coulomb potential evaluation.

This initially sounds like a terrible approximation. However, the screening only needs to make the iteration contract sufficiently.

Using your derivation, let g be an eigenvalue of χγ. With this modification, the error propagation factor becomes

T(g)=1-(1-α g)(1+g)

or

┌───────────────────┐
│ T(g)=α g²-(1-α)g. │
└───────────────────┘

This is an interesting polynomial.

You measured approximately 0≤ g≤2.33.

For α=1/3, we obtain:

| g | Without screening | Scalar screening |
|---:|---:|---:|
| 0.0 | 0.00 | 0.00 |
| 0.5 | −0.50 | −0.25 |
| 1.0 | −1.00 | −0.33 |
| 1.5 | −1.50 | −0.25 |
| 2.0 | −2.00 | 0.00 |
| 2.33 | −2.33 | +0.26 |
| 2.5 | −2.50 | +0.42 |
| 3.0 | −3.00 | +1.00 |

Every charge mode in your measured interval would theoretically contract by at least a factor of three per step.

Even better, the optimal minimax scalar over the interval [0,G] can be calculated analytically by balancing the negative minimum and positive maximum of this polynomial:

\[
\alpha_{\rm opt}=
\frac{1}{1+2(\sqrt{2}-1)G}.
\]

For your G=2.33,

\[
\alpha_{\rm opt}=0.3413,
\qquad
\max |T|=0.3179.
\]

For comparison, your bond screening at c=0.2 reportedly reaches |T|≤0.55 on the 14 systems.

These are theoretical predictions under the same ideal frozen-charge-response approximation used in E24. Imperfections of the orbital preconditioner, complex eigenvalues and nonlinear effects could change the result.

### Proposed E26

Compare:

- No screening.
- Current bond screening, c=0.2.
- Exact susceptibility screening.
- Scalar screening, α=0.25,0.30,1/3,0.35.

First use the existing trained models without retraining. Then retrain the most promising variant.

Measure force accuracy, stability and repeated relaxation.

If this works, you have eliminated an entire global linear solver using one dimensionless constant. It would also eliminate problems associated with defining the bond graph.

———

# 2. Can we make screening almost free?

There is another opportunity even if the scalar approximation above works.

Looking at the actual equations in screen_test.py, the learned preconditioner is applied twice:

X₀=-M_{θ} R

δ q₀=JX₀

X=-M_{θ}(R+J^{T}δ v).

Here J^{T} denotes the appropriately scaled potential-to-residual map.

The first application exists only to predict the movement of atomic charges.

You are calculating thousands of orbital coefficient corrections to obtain perhaps a hundred numbers.

### Learn a separate cheap charge predictor

Try

┌─────────────────┐
│  δ q₀=-K_{θ} R  │
└─────────────────┘

where K_{θ} approximates only the contraction JM_{θ}.

The final orbital correction still uses the full learned operator.

There are several levels of approximation worth trying:

| Charge predictor | Expected cost |
|---|---|
| Original full learned orbital step | Current cost |
| Refitted 14-number step followed by J | Much cheaper |
| Only the diagonal part of the learned model | Cheap |
| Direct contraction of residuals and occupied orbitals with fitted weights | Very cheap |
| Direct prediction of charge transfer along bonds | Potentially cheapest |

The last possibility is particularly interesting.

Suppose the network predicts a signed charge transfer f_{ab} associated with each bond, with

f_{ab}=-f_{ba}.

Then

δ qₐ=∑ f_{ab}
     b

automatically conserves total charge.

This approach should be tested especially carefully for disconnected fragments, where genuine interfragment charge transfer could otherwise be excluded.

My first experiment would simply use the 14 numbers for the provisional charge prediction and the full learned operator for the final correction. The provisional predictor may need its own fitted scale.

The cheap model only needs to capture the dangerous collective charge modes accurately. Its errors in all the other electronic degrees of freedom are irrelevant.

———

# 3. I would strengthen the theoretical analysis of screening

There are two important subtleties in the present interpretation.

## 3.1 The susceptibility you measured is an algorithmic susceptibility

You have approximately

χ_{M}=JMJ^{T}.

The physical independent-electron susceptibility would involve the actual inverse frozen-potential electronic Hessian,

\[
\chi_{\rm physical}=JK_0^{-1}J^T.
\]

These coincide when your preconditioner is sufficiently accurate.

This distinction matters because your observation that 91–95% of the off-diagonal susceptibility is local might partly originate from the locality imposed on M.

Similarly, saturation of g in longer polyenes might be a property of the learned solver even when the true physical response continues to become less local.

### An interesting scientific experiment

For small molecules, calculate three susceptibilities independently:

1. Exact frozen-potential electronic response by finite differences of atomic potentials.
2. Response of the 14-number model.
3. Response of the learned model.

Compare their:

- Spatial decay.
- Dominant eigenmodes.
- Response to a uniform electric field.
- Response to alternating atomic potentials.
- Dependence on conjugation length and gap.

If the simple bond Laplacian approximates the actual physical susceptibility well, that becomes an interesting independent scientific result.

If it principally approximates the response of the algorithm, it remains a valuable numerical discovery.

## 3.2 The stability window deserves a slightly more careful check

Your screen_window.py and chain_test.py currently take the real part of the eigenvalues.

However, the learned operator is generally nonsymmetric. Complex eigenvalues are possible.

For example,

λ=0.8+0.8i

has a real part of 0.8, but

|λ|=1.13.

It is unstable.

This does not invalidate your observed successful relaxations. It does mean the theoretical claim about all modes lying inside the stability window needs checking using the complex modulus.

I would additionally measure transient amplification over 2–5 applications of the electronic step, especially on wide ribbons and poorly conditioned orbital representations.

———

# 4. The next major instability is probably going to be the orbital gauge

E20 contains a warning that I would take very seriously:

> At the full energy minimum inside the supports ... our approximate inverse gives strong growth (up to −30 in helicene).

This suggests that your electronic solver can slowly approach a representation in which it becomes unstable precisely because it has successfully minimized the energy.

Your current inverse approximation satisfies, before truncation and rounding,

I-OZ=(I-O)⁶,   O=C^{T}SC.

Consider the effect of the smallest eigenvalue of O.

| λₘᵢₙ(O) | Relative inverse defect in that mode |
|---:|---:|
| 0.95 | 1.6×10⁻⁸ |
| 0.90 | 10⁻⁶ |
| 0.80 | 6.4×10⁻⁵ |
| 0.70 | 7.3×10⁻⁴ |
| 0.50 | 0.0156 |
| 0.25 | 0.178 |

At 0.25, you are already missing almost 18% of the inverse response in that direction.

I see two promising solutions.

## 4.1 Carry the inverse overlap between geometries

This was already mentioned as a minor idea in IDEAS.md. I would promote it substantially.

You are wasting information by rebuilding the inverse around the identity every time.

Instead, carry Zₙ alongside the orbitals and use

┌──────────────────────┐
│  Zₙ₊₁=Zₙ(2I-Oₙ₊₁Zₙ)  │
└──────────────────────┘

where Oₙ₊₁ is the new overlap.

The error satisfies

I-Oₙ₊₁Zₙ₊₁ = (I-Oₙ₊₁Zₙ)².

The convergence now depends primarily on how much the overlap changed, provided the previous inverse was sufficiently accurate.

An overlap matrix with eigenvalues around 0.25 can still be handled efficiently if its change between geometries is small relative to those eigenvalues.

This might simultaneously improve accuracy and reduce operation count.

The important caveat is that the inverse itself can become delocalized as the orbital basis becomes ill-conditioned. Sparse truncation of Z can then defeat this argument. Measure the actual inverse defect and enforce a clear failure criterion, including the upper end of the overlap spectrum.

## 4.2 Optimize localization within the redundant occupied space

I would revisit the nearly invariant occupied-orbital mixing discussed in the previous review.

For an invertible orbital transformation

C'=CU,

the exact density is unchanged:

C'(C'^{T}SC')⁻¹C'^{T} = C(C^{T}SC)⁻¹C^{T}.

This freedom could be exploited to keep orbitals compact and linearly independent.

For example, choose small local orbital transformations that minimize

\[
\mathcal L_{\rm gauge}
=
\sum_{ai}w_{ai}|C_{ai}|^2
-\eta\log\det(C^TSC)
\]

with column norms fixed. Here wₐᵢ penalizes amplitude far from the orbital centre.

The logarithmic determinant provides a barrier against linear dependence.

The crucial difference from the unsuccessful E11 orthogonality penalty is that I would apply this as a separate choice of representation within the occupied space. Exact changes of representation leave the electronic energy untouched.

Individual hard supports complicate this because CU may introduce coefficients outside the allowed regions. Start with transformations between orbitals sharing identical supports, or permit controlled expansions and measure the resulting density change.

I suspect some form of periodic gauge maintenance will eventually become necessary for long MD.

———

# 5. Adaptive supports should use the residual to predict where they need to grow

I think this deserves more attention than simply recalculating the existing support rule at every geometry.

Your current rule estimates the importance of an atom already present in an orbital:

Δ Eₐᵢ ≈ 2|Cₐᵢ|²(Hₐₐ-eᵢ).

However, if an atom is outside the support, its coefficient is exactly zero.

Consequently, a criterion based exclusively on existing coefficients cannot discover that a previously absent atom has become important.

### The complementary criterion follows directly from perturbation theory

For a currently excluded orbital coefficient x, approximate the energy locally by

E(x)=E(0)+4Rx+2kx².

The optimal coefficient is

       R
x_{*}=-─.
       k

The energy gained by including it is approximately

\[
\boxed{
-\Delta E_{\rm add}
\approx
2\frac{R^2}{k}
}
\]

where k is an appropriate positive local curvature estimate.

Interestingly, this is the dual of your present removal criterion.

| Operation | Approximate energy criterion |
|---|---|
| Remove existing coefficient | 2kC² |
| Add missing coefficient | 2R²/k |

For a whole atomic block,

\[
-\Delta E_{\rm add}
\approx
2R_{ai}^TM_{ai}R_{ai},
\]

using a positive local inverse-curvature approximation.

You could evaluate this only in a thin halo surrounding the orbital support.

### Why E08 does not contradict this

E08 found that letting the learned operator consume residuals outside the support made it worse.

Here the external residual has a different purpose. It estimates the benefit of enlarging the variational space.

This is closely related to adaptive basis refinement.

I would also use:

- Separate thresholds for adding and removing atoms.
- Hysteresis to avoid repeated changes.
- An orbital-level budget for the accumulated estimated energy error.
- Explicit measurements of force and energy jumps at every support change.

The last point is especially important for MD.

———

# 6. A potentially serious problem for MD is already present before changing supports

Your current screening model defines a bond by

r_{ab}<1.9 Å.

This is a discontinuous change in the operator.

A hydrogen bond, close intermolecular contact or stretched covalent bond can cross this threshold during perfectly ordinary dynamics.

The atomic charge screening matrix then changes abruptly, despite the underlying Hamiltonian varying smoothly.

There is a similar issue with the hard threshold for orbital coupling,

|Aᵢⱼ|>0.1 eV.

I would perform a very cheap experiment before attempting thermal MD.

### Controlled forward–backward scans

Take systems such as:

- A water dimer or formic acid dimer.
- Two aromatic molecules approaching each other.
- A twisting conjugated bond.
- A bent polyene.
- A carbonyl interacting with a hydrogen-bond donor.

Move one continuous coordinate forward and backward across the relevant thresholds.

Compare:

1. Exact self-consistent energy and forces.
2. Learned step with completely fixed supports and neighbour graph.
3. Learned step with changing screening graph.
4. Learned step with changing orbital supports.
5. The combination.

Measure the artificial work

\[
W_{\rm error}
=
\oint
(F_{\rm approx}-F_{\rm exact})\cdot dX.
\]

This immediately tells you whether a trajectory accumulates energy even when it returns to precisely the same geometry.

A smooth weighted Laplacian,

χ_{b}=B diag(c_{ab})B^{T},

where B is the bond incidence matrix, could maintain charge conservation and positive semidefiniteness while allowing smooth distance-dependent weights.

The scalar screening of §1 avoids the screening-graph issue altogether.

———

# 7. The most promising way to improve MD accuracy is probably extrapolation

I would now move A5 significantly higher in the ranking.

Your present method transfers the previous orbitals, rotates them and applies one electronic correction.

For smooth nuclear dynamics,

C^{*}(t+Δ t)-C^{*}(t)=O(Δ t).

A simple linear extrapolation, after transporting orbitals into a common local frame, gives

\[
C_{\rm pred}=2C_n-C_{n-1}.
\]

For an exact smooth trajectory this reduces the initial error to

O(Δ t²).

That is a potentially much larger gain than anything E22 suggests is available by improving the neural network.

There is, however, an interesting stability catch.

## 7.1 Extrapolation changes the electronic stability condition

Suppose your electronic correction contracts a particular error mode by a factor λ.

Without extrapolation:

eₙ₊₁=λ eₙ.

With linear extrapolation:

eₙ₊₁=λ(2eₙ-eₙ₋₁).

The characteristic equation becomes

z²-2λ z+λ=0.

For real λ, stability requires

┌─────────┐
│  1      │
│ -─<λ<1. │
│  3      │
└─────────┘

This is considerably more restrictive than the original condition -1<λ<1.

For example, an electronic mode with λ=-0.5 is perfectly well behaved without extrapolation, but becomes unstable with it.

This connects directly to your screening results.

The scalar screening derived in §1, with the ideal minimax value α=0.3413, happens to give

-0.318≤ T(g)≤0.318.

That is just inside the stability interval for full linear extrapolation under the idealized model.

I find this coincidence particularly interesting. The margin is too small to rely on without measuring the full iteration.

### More generally, use partial extrapolation

\[
C_{\rm pred}
=
C_n+\beta(C_n-C_{n-1}).
\]

For real electronic eigenvalues and 0≤β≤1, the lower stability boundary becomes

    1
λ>-────.
   1+2β

| Extrapolation β | Lowest stable electronic eigenvalue |
|---:|---:|
| 0 | −1.000 |
| 0.25 | −0.667 |
| 0.5 | −0.500 |
| 0.75 | −0.400 |
| 1 | −0.333 |

You can optimize screening and extrapolation together.

Partial extrapolation retains some first-order predictor error, but might be substantially more robust than full extrapolation.

I would initially test this in MD or prescribed smooth trajectories. BFGS relaxation often changes direction abruptly, so extrapolation based on electronic history alone may be less useful there.

———

# 8. For MD, train against electronic friction

This is perhaps the most interesting new ML objective.

Your present training primarily minimizes electronic energy and density errors.

However, in MD a small systematic force error correlated with nuclear velocity can be far more destructive than a larger uncorrelated force error.

Suppose

\[
F_{\rm approx}=F_{\rm exact}-\Gamma\dot X.
\]

Even a small positive Γ steadily removes kinetic energy.

The relevant observable is

\[
P_{\rm error}
=
\sum_a
(F_a^{\rm approx}-F_a^{\rm exact})\cdot v_a.
\]

This is the instantaneous artificial heating or cooling power.

### A particularly clean experiment

Take a converged geometry X₀ and generate two trajectories approaching it from opposite directions:

X₀-δ X→ X₀

and

X₀+δ X→ X₀.

The exact final electronic solution is identical.

Calculate the approximate forces F₊ and F₋ after one learned step from the two histories.

Decompose the errors into

\[
F_{\rm even}
=
\frac12(F_++F_-)-F_{\rm exact}
\]

and

\[
F_{\rm odd}
=
\frac12(F_+-F_-).
\]

The odd component measures the leading history-dependent response under reversal.

Even more interestingly, the odd component can be measured without knowing the exact final forces.

You could therefore add a training loss

\[
\mathcal L_{\rm reversal}
=
\|F_+-F_-\|^2
\]

or a cheaper directional version,

\[
\mathcal L_{\rm work}
=
\left[
(F_+-F_-)\cdot\widehat{\delta X}
\right]^2.
\]

Keep the existing energy and density objectives to prevent trivial history-independent but inaccurate solutions.

I would first use this as a diagnostic to establish how much electronic friction exists. Differentiating force losses can be expensive during training, but it does not add inference cost.

Your earlier shadow MD work is particularly relevant here. I would eventually investigate combining the learned screened correction with the time-reversible electronic propagation that you already developed there.

———

# 9. There is still an unanswered question about the force errors

For a variational electronic solution, the energy error is approximately quadratic in the electronic error,

     1
Δ E∼ ─ e^{T}Ke,
     2

while the force error is generally linear,

Δ F∼-G^{T}e.

Here G represents the mixed electronic-nuclear Hessian.

This means that two electronic errors with identical energy cost can have radically different consequences for nuclear motion.

It also explains why your density supervision in E14 helped forces even when energy accuracy barely changed.

I would revise S10 accordingly.

### Repeat E22 with screening and three different objectives

Fit the common free operator separately to minimize:

1. Electronic energy error.
2. Occupied-subspace error.
3. Force error.

Measure all three observables for each fitted operator.

The existing E22 estimates the force improvement indirectly from the square root of the energy error ratio. That is a reasonable heuristic, but it is insufficient to establish the attainable force accuracy.

Quite possibly, the network is near the best achievable energy correction while leaving substantial room to improve forces.

A cheap way to make force supervision more tractable is to use random directional derivatives of energy along nuclear perturbations. These measure projections of force error without requiring every force component as an independent training observable.

I would establish the force-specific limit before concluding that improving the network has little remaining value.

———

# 10. Does the network now earn its place?

My assessment has changed since the previous review.

The results of E25 are convincing enough that I would continue developing the learned method.

The advantage of one learned step over two fitted steps is substantial:

| Geometry | Two refitted steps | One learned step | Improvement |
|---|---:|---:|---:|
| 1 | 0.123 | 0.044 | 2.80× |
| 5 | 0.023 | 0.010 | 2.30× |
| 20 | 0.0050 | 0.0034 | 1.47× |

The main remaining question is the cost of achieving that improvement.

There are also two additional controls I would insist on for the paper.

## 10.1 Train the fitted baseline with screening

From the current few_numbers.py and ladder_test.py, the 14 numbers are refitted without screening and subsequently evaluated with screening. The best neural network is trained with screening already included.

Since retraining with screening improved your network from 0.047 to 0.038, the baseline deserves the same opportunity.

## 10.2 Compare against a model of intermediate complexity

The difference between 14 parameters and a neural network with thousands of parameters is enormous.

Consider an intermediate analytical model with perhaps 50–200 parameters:

- Element-dependent diagonal response.
- Orbital-energy dependence.
- Occupied Hamiltonian coupling.
- Local charge and coordination dependence.
- Density-dependent p-orbital anisotropy.
- A few radial SK functions.

This would establish whether the remaining gain comes from genuine nonlinear environment dependence.

It might also discover an exceptionally efficient analytical approximation that is almost as good as the neural network.

Either outcome would be scientifically useful.

———

# 11. What I would prioritize now

I agree with the proposed harder tests, but I would insert several cheap experiments before embarking on long trajectories.

| Priority | Proposed experiment | Expected scientific value |
|---:|---|---|
| 1 | E26 — scalar screening without inversion | Potentially eliminates the main global operation |
| 2 | Forward–backward electronic response and closed-path work | Reveals artificial friction and discontinuities |
| 3 | Long trajectories with overlap spectrum and inverse defect monitored | Establishes the next stability limitation |
| 4 | Cheap provisional charge prediction | Could remove one full learned operator application |
| 5 | Carry inverse overlap between geometries | Improves robustness and potentially speed |
| 6 | Adaptive supports using external residual energy estimates | Essential for large deformations and sustained dynamics |
| 7 | Joint extrapolation and screening stability | Potentially large accuracy improvement in MD |
| 8 | S10 with direct force objectives | Determines remaining ML headroom |
| 9 | Exact physical susceptibility versus learned susceptibility | Strong theoretical result for a paper |
| 10 | A1/A6 density tensors | Still promising, especially for transferability |
| 11 | Wider ribbons, polar systems, zwitterions and independent chemical families | Essential validation |
| 12 | Larger neural networks | Lower priority until the preceding limits are understood |

I would reserve the independent test molecules now, before further design decisions, even if the final evaluation comes much later.

I would also start counting the cost of screening immediately. The current E16 operation counts substantially underestimate the work of the new method because screening includes a second application of the learned operator as well as the charge solve.

———

# Overall scientific assessment

I think the project is becoming more interesting than a conventional machine-learned orbital guess.

You now have a plausible decomposition of electronic structure optimization into three components:

\[
\boxed{
\begin{aligned}
\text{Transport}&:\quad
C_0=\mathcal T(\Delta X)C_{\rm previous}\\[3pt]
\text{Local response}&:\quad
\delta C_0=-M_\theta R\\[3pt]
\text{Collective screening}&:\quad
\delta C=-M_\theta(R+\delta R_{\rm charge})
\end{aligned}
}
\]

Each component exploits a different physical property:

- Approximate covariance of occupied orbitals under local nuclear motion.
- Locality of the frozen-potential electronic response.
- The comparatively low dimensionality of collective electrostatic feedback.

The network only needs to learn the difficult local chemistry. The global physical coupling is handled explicitly.

My most ambitious target would now be one screened electronic correction per geometry, without diagonalization, without iterative SCC, without charge-space matrix inversion, and with an electronic predictor accurate to second order in the nuclear time step.

E24 and E25 make that target plausible enough to investigate seriously.

All the new proposals and numerical bounds above are analytical suggestions based on your reported experiments and my inspection of the current equations. I have not independently rerun the simulations.
