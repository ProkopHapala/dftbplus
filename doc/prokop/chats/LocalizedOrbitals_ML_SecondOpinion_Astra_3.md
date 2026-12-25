> Third review by Astra, received 2026-12-25, on entries E33–E34 of `LABBOOK.md`. Verbatim copy; our tests are in the lab book from E35 on.

I found two particularly promising directions. I also tested several of them numerically using your existing trained network, without retraining.

1. Accuracy — redesign the extrapolation formula around the stability spectrum of the learned operator. This already improved force accuracy by approximately 5.5× in my short trajectory tests.
2. Speed — eliminate redundant electronic evaluations and reorganize the sparse algebra. I reconstructed the actual sparsity patterns from your saved matrices. The GPU is executing considerably more arithmetic than the original theoretical FLOP estimates suggest.

I saved the detailed analysis, equations and experimental results in 2026-12-25_localized_vs_shadow.md.

No production code was changed. My new numerical experiments ran on CPU in double precision because the GPU was unavailable in this environment.

# Part I — How to reach Shadow accuracy

## 1. I think you are using the wrong extrapolation formula

Your current conclusion is that the network must be retrained to prevent overshooting.

That may help, but I would first redesign the predictor.

Consider a general extrapolation from previous corrected orbitals, all transported into the current local frame:

     p-1
Gₙ₊₁= ∑ wⱼCₙ₋ⱼ.
     j=0

Suppose an electronic error mode is multiplied by λ during one correction. The combined predictor-corrector dynamics obey

eₙ₊₁=λ∑ wⱼ eₙ₋ⱼ.
      j

The stability is determined by the roots of

zᵖ=λ∑wⱼzᵖ⁻¹⁻ʲ.
    j

There is an important consequence I overlooked in my previous review.

| Predictor | Weights | Stable interval for real λ |
|---|---|---|
| Last orbitals | 1 | (-1,1) |
| Linear | 2, −1 | (-1/3,1) |
| Quadratic | 3, −3, 1 | (-1/7,1/2) |

The quadratic extrapolation from E33 is considerably more dangerous than the linear one.

Even if you successfully retrain the network to eliminate all eigenvalues below −0.2, quadratic extrapolation can still diverge. Positive eigenvalues above 0.5 are also unstable.

This suggests a different optimization problem.

Find extrapolation coefficients that accurately predict the low-frequency physical motion while keeping the electronic error modes stable.

We have considerable freedom to do this because storing several previous localized orbital matrices is relatively cheap.

## 2. A new five-frame predictor — tested

I numerically optimized five coefficients for low-frequency prediction subject to stability constraints covering the approximate spectrum you measured.

The resulting rounded coefficients are

┌────────────────────┐
│  Gₙ₊₁= 1.65Cₙ      │
│        -0.08Cₙ₋₁   │
│        -0.77Cₙ₋₂   │
│        +0.04Cₙ₋₃   │
│        +0.16Cₙ₋₄.  │
└────────────────────┘

This predictor deliberately sacrifices some formal extrapolation accuracy to suppress the amplification of errors in its history.

It uses the corrected orbitals, turned into the same local frame, and your existing learned correction.

### My numerical results

I ran independent 240-step trajectories at 0.5 fs, using your existing L=0 model, scalar screening, cheap charge prediction, carried inverse overlap and fixed supports. Each method followed its own forces. I evaluated the reference self-consistent DFTB forces every 20 steps.

| System | Predictor | Force RMS [eV/Å] | Relative force error | Energy change [meV/atom] |
|---|---|---:|---:|---:|
| Cyanine | Last orbitals | 0.00762 | 0.552% | −5.51 |
| Cyanine | Five frames | 0.00140 | 0.100% | −1.10 |
| Dye | Last orbitals | 0.00977 | 0.563% | −6.25 |
| Dye | Five frames | 0.00178 | 0.101% | −1.23 |

This is encouraging. The force accuracy is already within the range of several of your reported Shadow calculations, with one learned correction.

The comparison remains preliminary because the Shadow numbers come from different systems and measurement protocols.

### What failed

An eight-frame predictor reached 0.080% on cyanine but collapsed on dye after 59 steps.

The five-frame predictor survived 600 steps on both molecules, but late force-error spikes appeared:

- Cyanine reached 0.0353 eV/Å at step 540.
- Dye reached 0.0104 eV/Å at step 360.

The energy drift also remains too large for accurate NVE dynamics.

Interestingly, partially suppressing the occupied-space component of the extrapolation increment improved the long cyanine run. Removing only 10% of that component gave a worst sampled error of 0.00373 eV/Å over 600 steps.

This deserves investigation. I suspect full projection is unnecessarily destructive to the localized representation, while weak projection provides sufficient damping against gauge drift.

## 3. What happened in real FIRE relaxation?

I also tested the five-frame predictor with your FIRE procedure.

| System | Predictor | Geometry steps | Final RMS force error [eV/Å] |
|---|---|---:|---:|
| Cyanine | Last | 89 | 0.000473 |
| Cyanine | Five frames | 89 | 0.000306 |
| Dye | Last | 126 | 0.000866 |
| Dye | Five frames | 126 | 0.000169 |

The improved force accuracy saved zero geometry steps in these two cases.

This reinforces the conclusion of E32. For geometry relaxation, your present accuracy is already sufficient for many systems.

I would therefore treat Shadow-level accuracy as an opportunity to simplify the electronic solver or take more ambitious geometry steps.

———

# 4. A more ambitious idea — combine Shadow and learned localized orbitals

After reading the actual Shadow implementation, I think the two approaches are sufficiently complementary that a hybrid deserves serious consideration.

Shadow has three important properties:

- The Hamiltonian is constructed from carried charges.
- The electronic correction acts at fixed Hamiltonian.
- The forces correspond to a shadow energy functional.

Your method has two advantages:

- Compact occupied orbitals.
- A transferable local approximation to the electronic inverse Hessian.

Imagine combining them.

### Proposed hybrid

Carry three electronic quantities:

C,  Z=(C^{T}SC)⁻¹,  n

where n denotes the auxiliary atomic charge state.

Then:

1. Predict orbitals and charges from history.
2. Construct H[n] once.
3. Apply one learned orbital correction at fixed H[n].
4. Calculate density, energy-weighted density and output charges.
5. Update the auxiliary charge history.
6. Evaluate the Shadow forces.

This removes the preliminary orbital correction currently used to predict charge movement and the subsequent reconstruction of the screened Hamiltonian.

### I tested a simplified version

I used the five-frame predictor for orbitals and charges, with the charge history updated from

\[
n_{\rm corrected}=n+0.65(q_{\rm out}-n).
\]

| Method | Cyanine force error | Dye force error |
|---|---:|---:|
| Current screening, last orbitals | 0.552% | 0.563% |
| Current screening, five frames | 0.100% | 0.101% |
| Carried charges, five frames | 0.132% | 0.110% |

The new variant also lost less energy than the five-frame screened method during these short trajectories.

However, several smaller charge-update coefficients caused collapse. The coupled orbital-charge dynamics are sensitive to the update strength.

More importantly, it performed worse in FIRE. Cyanine required 114 geometries instead of 89, and dye missed the force target within 150 geometries.

My interpretation: carried charges are promising for smooth dynamics. For aggressive geometry relaxation, the response to the current geometry remains important.

I would investigate this hybrid for MD while retaining your current screening as the primary FIRE method.

———

# Part II — How to make it much faster than Shadow

## 5. Your theoretical FLOP advantage is smaller than you think

I reconstructed the sparsity patterns using your saved orbital matrices, the actual grouping algorithm, ϵ=10⁻⁴ eV and orbital-pair tolerance 3×10⁻⁵.

I counted successful 4×4 block multiplications in the current E34 algorithm, including padding and repeated evaluations.

| System | Actual block arithmetic per geometry | E34 GPU time | Effective throughput |
|---|---:|---:|---:|
| Ribbon 187 | 0.511 GFLOP | 4.7 ms | 109 GFLOP/s |
| Ribbon 788 | 2.639 GFLOP | 22.3 ms | 118 GFLOP/s |
| Stack 812 | 1.166 GFLOP | 11.9 ms | 98 GFLOP/s |

These counts exclude the network, assembly, final force contraction and various scalar operations.

Compare this with E16, which estimated 0.40 GFLOP for one learned step on the large ribbon, under the earlier algorithm and sparsity assumptions.

The difference is substantial.

I see three main reasons:

1. Charge screening introduces additional evaluations.
2. Accurate treatment of overlapping orbitals requires substantially more orbital-matrix products.
3. Grouping and padding inflate the arithmetic.

In fact, the current calculation executes 12 orbital-orbital matrix multiplications per geometry, including inverse updates and the various ZAZ products.

This changes the performance diagnosis considerably.

———

## 6. The sparse GPU implementation wastes arithmetic through grouping

Here is another result from reconstructing your actual sparsity patterns.

| System | Orbitals per group | Inflation of stored C | Inflation of orbital multiplication arithmetic |
|---|---:|---:|---:|
| Ribbon 788 | 2 | 1.24× | 1.51× |
|  | 4 | 1.48× | 2.03× |
|  | 8 | 1.85× | 3.04× |
| Stack 812 | 2 | 1.36× | 2.08× |
|  | 4 | 1.63× | 3.60× |
|  | 8 | 1.98× | 5.72× |

The problem is that four orbitals share the union of their supports. Two groups interact whenever any of their individual orbitals interact.

That introduces additional work in both the output pattern and the intermediate summation.

The effect compounds during matrix multiplication.

This changes my earlier recommendation about increasing tile sizes.

### Separate physical sparsity from computational tiling

I would try:

- Logical groups of two orbitals, possibly individual orbitals.
- Computational tiles of 8–32 orbitals.
- Small occupancy masks indicating which logical blocks actually contribute.
- Cooperative loading of common matrix panels into registers or local memory.

This lets the GPU operate on large regular tiles without artificially expanding the physical localization regions.

There is a trade-off. Smaller logical blocks require more indices. For the 788-atom ribbon, my estimate for explicitly enumerating the contributing block pairs grows from 4.4 MB at group size four to 26 MB at group size two.

Therefore, the goal should be compressed regular structure with small logical masks, rather than simply making everything smaller.

———

## 7. Why dense multiplication is still beating you

Shadow reaches approximately 1.2 TFLOP/s in its optimized dense kernels.

Your present sparse calculation reaches roughly 0.1 TFLOP/s according to my reconstructed block counts.

The explanation is largely arithmetic intensity.

One isolated 4×4 matrix multiplication performs 128 FLOPs and reads two 64-byte blocks. Without cache reuse:

I≈1 FLOP/byte.

There are also indices, output writes and failed lookups.

The dense Shadow implementation reuses the same input panels across many output tiles.

I measured another consequence of the present data layout:

| Operation | Ribbon 788 | Stack 812 |
|---|---:|---:|
| Successful orbital-product lookups | 67% | 70% |
| Successful H/S application lookups | 44% | 21% |

For the stack, almost 80% of candidate lookups in the H/S application find no contributing block.

### My preferred GPU design

I would organize the calculation around spatially adjacent clusters of orbital centres.

Each workgroup owns a small panel of output orbitals and atoms. The workgroup gathers the union of required input panels and reuses them across its outputs.

The expensive intersection of sparsity patterns should be prepared when the support changes.

Then the hot calculation should resemble a sequence of small, regular matrix multiplications with compact masks.

This is more promising than attempting to make the individual lookup-based 4×4 products faster.

———

# 8. Eliminate the second full evaluation using perturbation theory

This is my most interesting new algorithmic speed proposal.

Currently, after calculating an orbital correction, you recompute quantities required for the forces:

SC,  HC,  C^{T}SC,  C^{T}HC,  Z,  ZAZ.

But with good extrapolation, the correction is very small.

Let G be the predicted orbitals and X their correction:

C=G+X.

At fixed Hamiltonian define

Z=(G^{T}SG)⁻¹,   A=G^{T}HG,   K=ZAZ.

Now introduce

J=ZG^{T}SX.

The first-order change of the inverse overlap is

\[
\boxed{
Z_{\rm new}\approx Z-JZ-ZJ^T.
}
\]

Similarly, close to the electronic stationary point,

\[
\boxed{
K_{\rm new}\approx K-JK-KJ^T.
}
\]

The omitted first-order term in the second equation is

ZX^{T}R+R^{T}XZ,

where R is your electronic gradient. Therefore, its magnitude is small when both the correction and the supported residual are small.

We can then construct the force matrices directly:

\[
D=2CZ_{\rm new}C^T,
\]

\[
W=2CK_{\rm new}C^T.
\]

This avoids the second application of H and S for constructing the electronic matrices.

### I tested this approximation too

Using the carried-charge experiment:

| Method | Cyanine | Dye |
|---|---:|---:|
| Exact final matrices | 0.1315% | 0.1099% |
| Linearized final matrices | 0.1324% | 0.1105% |

For smooth trajectories the difference was remarkably small.

Simply freezing K, by contrast, increased the cyanine error to 0.82% and produced severe artificial heating. Accounting for the representation change is essential.

The approximation also produced a population error approaching 0.008 electrons during aggressive FIRE relaxation. I would restrict it to sufficiently small updates with an enforced inverse-defect and electron-count check.

### Potential computational saving

Using the actual stored patterns:

| System | Current E34 | Carried charges | Carried charges + linearized matrices |
|---|---:|---:|---:|
| Ribbon 187 | 0.511 | 0.323 | 0.249 |
| Ribbon 788 | 2.639 | 1.669 | 1.289 |
| Stack 812 | 1.166 | 0.789 | 0.587 |

GFLOP per geometry for the principal block products.

This is approximately a factor of two reduction in arithmetic before optimizing the GPU kernels. It remains an estimate until the sparse implementation is measured.

———

# 9. Where I would actually use more machine learning

I would now shift the emphasis of ML research.

The present network learns a sophisticated orbital preconditioner. E22 and E30 suggest diminishing returns from improving it further within the same architecture.

Several expensive parts of the algorithm still perform exact algebra to calculate quantities that are only needed approximately during prediction.

Those are attractive targets.

## 9.1 Learn the charge correction directly

This is my highest-priority new ML proposal.

Your existing inexpensive charge predictor still requires:

- An electronic residual.
- The provisional orbital change.
- Its overlap change.
- An SX multiplication.
- The population response.
- A second Hamiltonian application.

Instead, train a network to predict directly the quantity

\[
\delta q_{\rm target}
=
0.341\times1.3\,JX_{14}.
\]

You already have an excellent teacher generating these targets without extra reference calculations.

Inputs could include:

- Previous electronic density blocks.
- Changes in H and S.
- Changes in bond lengths and angles.
- Differences between extrapolated and actual local geometry.
- Previous charge mismatch.

Predict signed charge transfers on neighbouring atoms:

f_{ab}=-f_{ba},   δ qₐ=∑ f_{ab}.
                       b

The long-range potential is then calculated normally:

δ v=γδ q.

Train against the actual potential-response error, including the electrostatic metric

\[
\mathcal L_q
=
(\delta q_{\rm pred}-\delta q_{\rm target})^T
\gamma
(\delta q_{\rm pred}-\delta q_{\rm target}).
\]

This could deliver much of the speed advantage of carried charges while retaining the immediate response to nuclear motion that FIRE seems to require.

## 9.2 Learn the error of extrapolation

After extrapolating the previous orbitals, we also know how well the same extrapolation predicts nuclear positions.

Define

\[
\delta R_{\rm innovation}
=
R_{n+1}-\sum_jw_jR_{n-j}.
\]

In practice use local bond vectors in their rotated frames.

Then predict

\[
G_{\rm improved}
=
\sum_jw_jC_{n-j}
+
N_\theta\delta R_{\rm innovation}.
\]

The important advantage is that the new network corrects precisely the part of nuclear motion that the history failed to predict.

For smooth motion this contribution is small. During FIRE resets, sudden changes of direction or accelerated geometry steps, it becomes much more important.

This may help significantly more than increasing the width of the existing preconditioner.

## 9.3 Distill the expensive orbital network

With accurate extrapolation, you may only need the full learned preconditioner in a minority of chemical environments.

Try a decomposition

\[
M=M_{14}+\Delta M_{\rm local}.
\]

Measure the spatial distribution of the improvement contributed by \(\Delta M_{\rm local}\).

If most of the benefit comes from conjugated bonds, lone pairs or atom-orbital pairs near orbital centres, evaluate the expensive correction selectively.

A separate small network could predict the importance of the correction from existing descriptors.

I would first measure the attainable savings using the existing trained model and an ideal selection of important blocks. This would establish whether selective evaluation is worth pursuing at all.

———

# 10. What speed should we realistically aim for?

For the 788-atom ribbon:

- Current sparse calculation: 22.3 ms.
- Dense proxy: 49.8 ms.
- Current advantage: 2.2×.

A meaningful next target would be approximately 5–8 ms for the sparse electronic part, including the learned correction.

That would require approximately 3–4× improvement over E34.

I see a plausible path through:

| Improvement | Potential benefit |
|---|---|
| Remove redundant electronic evaluations | Up to ~2× arithmetic reduction in the tested hybrid |
| Better logical sparsity | 25–40% less work in selected products |
| Cooperative tiled GPU multiplication | Higher throughput, substantial but unmeasured |
| Direct charge prediction | Removes much of the provisional electronic calculation |
| Accurate history prediction | Allows cheaper approximations near convergence |

These gains overlap. Multiplying them together would be misleading.

For 187 atoms, the situation is different. Even completely eliminating all orbital-matrix products at their reported 30–40% runtime share would only accelerate the sparse solver by 1.43–1.67×. You need 1.74× merely to match the dense proxy.

That is why algorithmic simplification is essential.

———

# My recommended next experiments

| Priority | Experiment | Reason |
|---:|---|---|
| 1 | Five-frame predictor with current screening | Already demonstrated approximately 5.5× accuracy improvement |
| 2 | Real ShadowSolid versus LMO on identical trajectories | Establish the actual performance and accuracy target |
| 3 | Direct learned charge prediction | Biggest opportunity to simplify the FIRE solver |
| 4 | Sparse multiplication with small logical masks and cooperative tiles | Main GPU efficiency opportunity |
| 5 | Diagnose late predictor errors on identical replayed geometries | Required before claiming robust Shadow-level accuracy |
| 6 | Linearized final matrices with controlled residual error | Potentially removes much of the second evaluation |
| 7 | Geometry-dependent correction of extrapolation errors | Particularly promising for aggressive FIRE |
| 8 | Retraining against the complete predictor-corrector dynamics | More informative than penalizing overshooting alone |
| 9 | Adaptive evaluation of the learned correction | Establish whether most orbital blocks need ML |
| 10 | Wider or deeper orbital networks | Lower priority |

## My overall recommendation

I would pursue two related algorithms.

For FIRE: retain the current screened localized electronic step, use the five-frame predictor, replace the provisional charge calculation with a learned local response and optimize the sparse algebra.

For accurate MD: investigate the carried-charge hybrid with a proper Shadow charge propagator, stable orbital history and linearized electronic matrices.

The exciting result is that the force accuracy gap to Shadow appears substantially reducible without additional electronic iterations or a larger network.

The remaining challenge is to exploit that accuracy to eliminate expensive calculations while preserving stability. That is where I would concentrate the next round of research.

Full analysis with derivations, numerical results and reproduction details
