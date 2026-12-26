# Fourth review of learned localized orbitals

26 December 2026 · [Questions in the brief](Review_Brief_4.md) · [Evidence through E45](LABBOOK.md) · [Transfer design](Transferable_LCAO_Design.md)

**Try a smaller learned correction only on the weak parts of each orbital.** Keep the five weights, both overlap pushes, charge mixing, the 1% pull and the existing checkpoint. In five CPU replays of the 1 Å deformation, four controls failed and all five modified runs reached the end. On the 203-atom stack the control failed at frame 334. The largest overlap defect anywhere in the modified run was 0.0101. This is the first experiment I would repeat in OpenCL.

**For jumps, predict the change of charge due to the actual deformation.** Giving the step the converged charges reduced the random-jump force error from 0.180 to 0.071 eV/Å on G–C and from 0.131 to 0.037 on the peptide. The dye gains less. A charge predictor alone still leaves a sizable orbital error.

**For speed, first establish the cost of the stable method.** E44 is promising at 203 and 788 atoms. Its timing driver leaves the pull off. E45 enables it for the long paths. Neither measures the cost of discovering neighbours and supports online. I would spend the next GPU effort on the repeated sparse contractions and the cost of the support boundary. Retraining can wait.

## 1. A local change with a measurable effect (Q3)

Let C be the predicted orbital matrix **after** the first push, X the entire learned residual correction including the fitted base, and R = I − CᵀSC. For atom a and orbital i use

```
t_ai = sum over μ on a of C_μi²
d_ai = 1 − 0.35 × 10⁻⁴ / (10⁻⁴ + t_ai)
C⁺   = C + mask ⊙ [ d ⊙ X + ½ C R ]
```

Broadcast one d over the s,p components of the atom. The second push stays at full strength. In the present basis t is invariant under rotation of the p axes. It is a local coefficient norm, distinct from the energy cutoff ε and from a Mulliken population. For a more general basis use the on-site metric C_aiᵀ S_aa C_ai. The test uses only values already present at the update, with no change to the network inputs.

At t = 10⁻⁵ the factor is 0.682. At t = 10⁻² it is 0.9965. A correction that removes 210% of a scalar error leaves λ = −1.10. Multiplying that correction by 0.682 leaves λ ≈ −0.43. For the E35 weights the negative stability boundary is about −0.926. The important selectivity is **where the update is applied**, independent of the sign of the preceding update. A small coefficient can also sit at a physical node. Check torsions through symmetry planes and π bonds, especially where a previously small component has to grow.

### New CPU measurements

These are paired development tests with the original network and fixed supports. The frame number is the first nonfinite or max |Rᵢⱼ| > 0.5, checked every frame. Frame 399 is the end. The force columns are mean RMS vector errors on **the same sampled frames before control failure**, in eV/Å. Stability columns use f32 electronic propagation. Force columns use a separate CPU reference replay in f64. Full details are in §8.

| 1 Å deformation | Path seed | Control, f32 | Selective, f32 | Peak max abs R, selective | Paired frames | Control force | Selective force |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dye | 3 | failed 160 | reached 399 | 0.01340 | 3 | .00326 | .00320 |
| Dye | 17 | reached 399 | reached 399 | 0.00872 | 10 | .00422 | .00423 |
| G–C | 3 | failed 353 | reached 399 | 0.00601 | 8 | .00713 | .00703 |
| G–C | 17 | failed 381 | reached 399 | 0.00725 | 9 | .00936 | .00878 |
| Seven stacked pairs | 3 | failed 334 | reached 399 | 0.01008 | — | unmeasured | unmeasured |

The paired samples show little early accuracy cost. **Late accuracy still needs work.** On dye seed 3 the selective run reached .01333 at frame 360 and .00942 at 399. Across all ten samples its mean was .00536. The corresponding ten-sample means on dye 17, G–C 3 and G–C 17 were .00423, .00716 and .00868. Surviving the path and satisfying a force tolerance are separate outcomes.

Three controls helped distinguish mechanisms on the dye, seed 3, in f64.

* Replacing the turned reference with the current C every 40 frames left failure at 158, exactly as with a fixed reference. On G–C it moved 353 to 358.
* Damping only the extra entries introduced by grouping four orbitals failed at 157. Using the continuous factor above with a tenfold smaller weight scale failed at 294. The individual support edge and the grouping padding are different objects.
* A five-weight alternative (1.44, .19, −.68, −.10, .15), newest first, reduced the scalar history radius at λ = −1.10 from 1.531 to .961. It delayed failure to 361, at the price of roughly 40% higher force error on the first three dye samples. Keep it as a control. The original weights plus selective damping performed better.

The parameters were explored on the dye. Seed 17 changes the smooth oscillations while keeping the imposed deformation direction. These are correlated tests on familiar molecules. **No stability theorem follows.** The push, mask, charge history, changes in d and couplings between orbitals all enter the Jacobian. A scalar bound on a component cannot bound this full map.

**Next test.** Freeze 0.35 and 10⁻⁴ now. Repeat the old failures, long smooth runs, and new deformation directions in OpenCL. Measure both max |Rᵢⱼ| and max row sum of |R|, total charge, worst atom force and wall time. Compare pull on/off crossed with d on/off. A result where d alone eliminates failures would materially change the interpretation of the pull. For a stronger diagnostic propagate two nearly identical electronic histories along the same moving path for 10–30 frames. Track separation in density, overlap and occupied rotation separately. This tests the product of changing Jacobians, including history switches.

## 2. Renew the physical reference while retaining orbital identity (Q1–Q2)

The E45 deformation changes three things together. The original reference becomes stale, the initial support can cease to cover the physical orbital, and local curvature changes with bond compression. The controls above give the strongest immediate evidence for the third mechanism. To separate them, stop at several **healthy** frames before rapid growth. Branch from identical saved histories.

| Branch | Change only this quantity | Interpretation if it helps |
|---|---|---|
| A | Project the old reference into the current occupied span | Physical bias from the old reference |
| B | Add a shell around orbitals with large residual just outside their supports | Missing physical response |
| C | Apply §1 with the old reference and mask | Overshoot within existing supports |
| D | At a diagnostic snapshot only, form freshly localized converged orbitals and compare their best representability inside the old masks | How much error even a good choice of orbitals would leave |

For D allow local occupied rotations before judging the fit. A difference of individual orbital coefficients can be a harmless rotation. Compare the projected density and forces. Use the same frozen geometry to distinguish an actual change in conditioning from accumulation of errors on the way there.

**The simplest renewal is a projected pull.** Let T be the initial localized templates turned with the atoms, U the current predicted orbitals after the first push, Z ≈ 2I − UᵀSU. Form

```
B = Z (SU)ᵀ T
T_occ = U B
```

With a full projector, T_occ is the part of the old template the current occupied space can represent. The old pull toward T also pulls toward its obsolete virtual component. Pulling toward T_occ keeps the label while discarding that component. Use it first as an occasional refresh of the pull target, smoothly blending the old and new targets over several frames. Leave the five corrected histories untouched. Use a fixed set of home templates for identity, since repeatedly copying U into the target can ratify the drift. Trigger on loss of local template overlap or sustained boundary residual, independent of global displacement.

**A cleaner gauge experiment** uses the antisymmetric part of B. For orthonormal U, the gradient of alignment with T along occupied rotations is proportional to skew(UᵀST). Try δU = η U skew(B) on nearby orbital pairs. The ordinary push removes the symmetric overlap error. This term addresses the antisymmetric mixing that the push cannot see. With unrestricted columns, an infinitesimal occupied rotation leaves the projector unchanged to first order. With different support masks, the discarded part of U skew(B) leaks into the physical step. Measure its norm and the density change from this operation alone. Start with pairs sharing most of their support. A concrete control uses disjoint two-column rotations within groups that share an identical mask, choosing the angle to maximize template alignment. Such rotations preserve the span exactly, though they cannot fix inter-group drift. Rotate all five stored frames together if changing coordinates explicitly.

A cheap extra check is to compare the incrementally turned reference with the initial templates turned directly into the current geometry. A closed loop can accumulate a frame rotation even when the nuclei return. Measure the effect on the reference alone before attributing it to the electronic solver.

## 3. What to do after a jump (Q4)

The [rough path generator](../../../../scripts/LBO_ML/step_size.py) draws independent displacements **around one common geometry**. Consecutive increments share one displacement with opposite signs. Their expected correlation per coordinate is −½ before normalization. Extrapolating the last velocity is hazardous, yet history still estimates the centre. Averaging five independent positions would reduce the variance of the prediction error from 2σ² to 1.2σ². Electronic states are correlated, so the 0.775 RMS ratio is a useful scale only.

I tested the history of the turned C and mixed charges together and separately. Each column propagates its own errors. The last column supplies converged charges of the new geometry to the Hamiltonian and model while starting orbitals from the last frame. It is an offline diagnostic. The original learned correction is used throughout.

| Rough 0.1 Å, mean error in eV/Å | Last C and n | Average n only | Average C only | Average both | Last C, exact new n |
|---|---:|---:|---:|---:|---:|
| Dye | .0939 | .0828 | .0986 | .0695 | .0661 |
| G–C | .1798 | .1458 | .2047 | .1393 | .0705 |
| Peptide | .1311 | .1098 | .1505 | .1015 | .0373 |

Averaging both gave a 22–26% gain. Averaging orbitals alone made all three worse. The two predictors should describe the same geometry. On G–C and the peptide the exact-charge experiment motivates a better prior for n. Even this idealized input misses .01 eV/Å by a wide margin. Selective damping with last-state prediction gave .0924, .1727 and .1257 respectively. It addresses a different problem.

**Three next experiments, in order**

1. **Use the known nuclear geometry to select a history.** Compare last, five-frame and mean-of-five predictions of local bond lengths, angles and close nonbonded contacts against the actual geometry. Choose a common set of weights for C and n. Start with one choice per molecule and log switches. Use the mean only where it predicts the new geometry better. Test isolated jumps after a smooth approach, steps along a soft torsion, and repeated random displacements separately. The common-centre advantage can disappear entirely in a real relaxation.
2. **Predict charge flow from the unpredicted strain.** For an oriented bond ab let u_ab be the actual length minus the history prediction. Fit a small antisymmetric flow f_ab = −f_ba linear in u_ab, with a sign set by the difference of endpoint chemical environments. Add its divergence to the predicted atomic populations before the single H build. The sum is conserved by construction. Fit to the difference between converged and history-predicted populations, and measure the remaining potential differences on bonds. Include an interfragment channel if G–C cannot be described by intramolecular bonds alone. A first control uses only bond type and length derivative, with no change to the orbital network.
3. **Predict the orbital change from the same strain.** Fit a local linear map from changes of stretched and bent bond directions in the turned frame to the residual error of the initial guess. Fit only the component outside the occupied space, with a test that rigid motion gives zero. Apply before the first push. If this succeeds on the dye with exact n, combine with the charge flow. On a new geometry the changed H⁰ and S blocks also supply the physical driving term ΔH⁰ − eᵢ ΔS. Compare against geometric strain at a fixed budget.

For each family plot force error versus *unpredicted local strain* as well as largest atomic displacement. A rigid translation by 1 Å, a torsion and a compressed covalent bond have radically different costs for an electronic solver. This comparison can explain which part of the rough benchmark matters in use.

## 4. Where more speed could come from

[E44](LABBOOK.md) gives speed ratios of 1.62× on the 203-atom stack and 2.37× on the 788-atom ribbon against the reported Shadow choices. A **3×** target at those same Shadow times requires 1.60 and 21.67 ms respectively, savings of 46% and 21% from E44. Even removing the whole network at E37's largest reported share would give only 1.10×. Reprofile the stable version before using older kernel percentages to predict gains.

### First choice · use the previous overlap to predict the next push

The extra S-only pass exists because simply omitting the first push failed. A first-order estimate of its input is already available. If V is the last corrected state, T the block rotation into the new geometry, and the predictor is U = T(V + Y), then

```
R_pred ≈ R_last − [ Yᵀ S_old V + transpose ] − Vᵀ (Tᵀ S_new T − S_old) V .
```

This expression shows what has to be predicted. Computing all terms literally risks spending the entire saving. First measure three cheap candidates offline against the **actual pre-push R**. Try the last R, extrapolated historical pre-push defects, then a short-range linear fit of their difference to local bond strain on overlapping orbital pairs. Keep the final S evaluation and both restorative pushes. Test the residual overlap **after** the predicted push, the change in the learned step and stability on the old failures. For a strict one-step solver, a policy can choose the measured push on poorly predicted nuclear moves before the electronic step. Report the fractions and total cost. Reject prediction if it merely moves the instability.

### Second choice · make an accurate density cheaper than evolving every tail

E40 says dropping weak tails can be expensive in force accuracy. Their *values* and their *changes* have different sparsity. Measure the loss if the outer shell is turned and extrapolated and participates in the pushes and final density, but receives a learned correction only every second or fourth geometry. Use nested masks, with an active core determined by recent residual and coefficient weight. The useful saving comes from restricting rows of the **first** H,S application and residual projection. Masking the network output alone saves almost nothing. Include all neighbours needed by active rows, and account for the occupied projection. Time actual excluded blocks, including the halo. A periodically refreshed shell can itself excite an alternating mode, so include all refresh phases in the growth test. If very few blocks disappear, stop here.

### Third choice · exploit the repeated sparse pattern before changing the physics

The [current flow](../../../../scripts/LBO_ML/lmo_cl.py) derives C(1+R) and CK in two traversals of the same right-product pattern before forming D and W. Evaluate them as two outputs of one traversal. Similarly, compare the cost of the same orbital-pair intersections in projection, charge and force calculations. Count productive block pairs, tested pairs and bytes per productive pair. Cache compact intersections only where the saved searches justify the extra reads. Benchmark identical physical masks. Changing four-orbital groups also changes their union supports and can change the answer.

Finally, the present solver still forms a dense γ table and uses all-pair electrostatics. Measure their share separately as size grows. For long stacks test a near-field exact calculation plus distant neutral-fragment multipoles with explicit fragment net charge, using the same approximation in potentials and force derivatives. Check the exact all-pair result for polarized stacks. Localized orbital work alone does not establish linear scaling of the whole solver.

## 5. Does ML earn its place? (Q5)

I would keep it for now. E38 made a strong case against the 14 numbers in the earlier flow. E45 shows that further training bought little. The remaining question is how much of the gain comes from local physics that a small analytic stencil could capture.

Use the same histories, pull, supports, pushes, charge treatment and tail damping for all contestants. Compare the 14 numbers, a lifted atomic block preconditioner, that preconditioner with one nearest-neighbour term, and the checkpoint. For an on-site or nearby block use

```
K_i = H − e_i S + σ S D S
G_a = inverse of the small on-site block K_i,aa
X_ai = −G_a r_ai + β G_a Σ_{b≠a} K_i,ab G_b r_bi .
```

Here D is the single-spin occupied projector represented in AO coefficients. Use a positive lift large enough for the occupied bandwidth and test conditioning. These are tiny local solves. There is no global overlap inverse. Allow one or two energy channels and fit β and the lift on development data. First try the exact local projector blocks as a diagnostic, then charge the practical version for obtaining or reusing them. A low-cost intermediate ML model learns only the lift, step length and neighbour coefficient from dimensionless local invariants.

**Decision rule.** Compare the cheapest stable method reaching a predeclared force tolerance on the same held-out paths, including failure rates and worst atoms. If the analytic method reaches that tolerance in one step and is faster, use it for that regime. If it needs another electronic pass or fails significantly more often, the measured cost of that pass is the value of ML. Also give both methods the same initial guesses at selected frames to isolate the correction from history quality.

## 6. Transfer between Hamiltonians (Q6)

The [fixed-H / response split](Transferable_LCAO_Design.md) is a good experimental design. I would make four changes before X2.

**X1 should test the solver separately from the model.** With O = CᵀSC, R = I − O and A = CᵀHC, E44 uses

```
r = HC(I + R) − SC(A + RA + AR).
H → H + cS   implies   A → A + cO
δr = c SC [(I + R) − (O + RO + OR)] = 2c SC R² .
```

This identity assumes unpruned matrix products. Even a perfectly invariant network can inherit an energy-zero dependence. Test the residual first, then the update with coefficients frozen, then the full network and finally the force. Separate masking and pair pruning. A cheap remedy to try is to centre H and A consistently *before* forming these approximations, using a reference that shifts by c, such as Tr(A)/Tr(O). Restore the corresponding energy-weighted density term in a force expression using uncentred H. Check that the already fitted network sees its original conventions in the control.

**Use electron number as a second algebraic check.** For the final density 2C(I+R)Cᵀ the population deficit relative to 2m electrons is exactly 2 Tr(R²) for m occupied columns with full products. Log the measured sum of output populations and this prediction together. Their difference tests truncation and accumulation. Track the carried population separately. An inexpensive diagnostic correction adds diag[(R²)ᵢᵢ/Oᵢᵢ] to I+R, using row sums of squares. It restores the trace algebraically when Oᵢᵢ > 0, with no dense square. It does not restore idempotency. Evaluate the matching energy-weighted density and forces before adopting any correction.

**Clarify the domain of covariance.** The fixed-H Sylvester equation in §4.1 of the design uses an orthonormal occupied frame. For nonorthogonal C the occupied right operator is O⁻¹A, and the energy gradient carries a right metric factor. Use the orthonormal case for the first transfer tests, then measure the approximation separately. Arbitrary occupied rotations change individual supports and diagonal orbital energies. Coupling through A alone gives no guarantee of covariance. Test column signs, permutations, and rotations within a shared support first. Score changes in the density update. Under general atomic basis changes raw block norms can change, so use normalized on-site metrics or invariant contractions.

**Suggested order.** X1 with exact arithmetic identities and controlled approximations, X0 with real held-out parameters, then X2 at the same geometry with different H,S and identical perturbations in a common metric. For X3 draw table perturbations once per path, preserve Hermiticity, check overlap conditioning and gap, and hold out a whole parameter family. Report error against the local analytic control as well as against target-only training. Use normalized subspace error at fixed H first. Evaluate extrapolated-H paths separately because H at the converged density hides the response error. I would defer new network inputs until the operating point for relaxation is established.

**For exact exchange**, separate three costs and errors. Start with a saved converged Fock matrix and test only the orbital map. Then build F from an extrapolated density and compare with the converged-F result at identical nuclei. Finally test the actual gradient, including exchange integral derivatives, overlap terms and the consequences of nonstationary orbitals. At fixed geometry the exchange operator is linear in the density matrix for a fixed interaction kernel. Its response depends on off-diagonal density changes even at fixed atomic populations. The E44 potential-shift identity cannot reconstruct this from atomic charges. Construct two density perturbations with comparable Mulliken populations and different bond orders, and measure the occupied–virtual part of their Fock response. Record exchange builds, gradient cost and wall time. One extrapolated Fock build leaves the accuracy of the associated forces an open question.

## 7. A Shadow comparison a referee could evaluate (Q7)

1. **Freeze the version.** The [E44 driver](../../../../scripts/LBO_ML/two_products.py) tests the extra push with the default pull of zero. The [E45 driver](../../../../scripts/LBO_ML/net_test.py) takes the pull from the run label. The [E39 comparator](../../../../scripts/LBO_ML/shadow_compare.py) still instantiates the earlier LMO. Put the exact contender with its chosen pull, pushes, d, ε, checkpoint and charge mixing into the comparison. Rerun the corrected molecule Shadow refresh and specify the [ShadowSolid inner count](../../../../rust_dftb/tests/md_shadow.rs). One outer geometry step can contain several residual evaluations.
2. **Remove future information from the timing claim.** LMO currently builds neighbour lists from the union of the whole path and begins with exact localized orbitals. Report the present steady-state result separately from a causal run with a neighbour skin, support and pair updates, initial electronic preparation, warm-up and all maintenance. Include the corresponding Shadow initialization. The first is a useful electronic benchmark. The second determines time to solution. State explicitly if the no-diagonalization claim covers only propagation.
3. **Pair the paths.** Freeze an unseen set by chemical family, including a large system without repeated training fragments. Vary gap, torsion, stack separation, width and compression at comparable atom counts. Use multiple seeds and deformation directions. Replay identical smooth, isolated-jump, reversal and optimizer-recorded paths. Evaluate every frame on small systems and a predeclared dense sample on large ones, with extra checks surrounding failures. E45 sampled nine force frames per long path. Its overlap threshold cannot exclude large interim force spikes.
4. **Report the envelope.** For each method show time against RMS vector error, 95th percentile, worst atomic error, failure fraction and memory. Compare at matched force tolerances chosen before testing. Give paired uncertainty over molecules and paths. Keep failures visible and separate single molecules from batches. Use an independently converged force reference on a subset to check shared force-kernel bias. The 812-atom Shadow failure gives no finite speed ratio.
5. **Finally run actual relaxation.** Keep the requested fixed-path curves as the primary experiment. As a separate application test run the same L-BFGS policy from multiple starts, then verify the maximum force with converged electrons. Measure elapsed time and false convergence. Near a minimum compare the force error projected along the trial step with the actual directional force. Small RMS error can reverse the decision of an optimizer. E36 showed why electronic accuracy alone need not reduce the geometry count.

The claim I would defend today is that the reported E44 solver beat the measured Shadow configurations in accuracy and elapsed time on two specified smooth paths. The crossover depends on support size, shape, batching and electronic conditioning. A general threshold of 200 atoms is premature.

## 8. Reproduction notes for the new probes

These were in-memory CPU experiments with the local checkpoint `roll_800_J0_c0.2.pt`. No production code, weights or GPU timings changed. The experiments used [train_path.step](../../../../scripts/LBO_ML/train_path.py), [lo_torch](../../../../scripts/LBO_ML/lo_torch.py), [torch_dftb](../../../../scripts/LBO_ML/torch_dftb.py) and the [four-orbital grouping](../../../../scripts/LBO_ML/sparse_step.py). They use dense products with masked C. OpenCL pair pruning, table interpolation, reduction order and performance are outside this test.

* Start with `test_dye`, `guanine-cytosine`, `GC_stack7` or `test_peptide` from `lmo_cl.molecule`. Use `step_size.path(x,"smooth",.02,400,seed)` and add the `net_test.py` away displacement with generator seed 8 and factor k/399. The rough experiment uses `path(x,"rough",.1,32,3)` alone.
* Solve frame zero to charge tolerance 10⁻⁹ in the CPU reference. Localize by projection of Lewis orbitals and symmetric orthogonalization. Use individual home-inclusive supports from `lo_torch.support` at ε = 10⁻⁵, group their unions for the update mask and exclude dummy hydrogen p rows. Cut the initial C to individual supports. Calculate initial excess populations with 2C(I+R)Cᵀ. Use the initial cut C as reference. For f32 propagation cast the initial state, masks, tables and model to f32, including the fitted base.
* Six stationary startup steps with pull .01, cf .6 and no extrapolation, then retain the latest state. Each moving geometry has one step. Use five weights after five histories exist when the predicted Cartesian error is less than half the last-frame displacement norm. For the selective version multiply the return value of `net(b,C,st,mask)` in `train_path.step` by d from §1, including startup. Keep the push outside d. The alternative weights control also uses its own nuclear guard.
* For force comparisons use the f64 reference path, converged SCC tolerance 10⁻⁸ and verify residual below 10⁻⁶. Evaluate with final q, A = CᵀH[q]C, density 2C(I+R)Cᵀ and energy-weighted density 2C(A+RA+AR)Cᵀ. Contract derivatives of H⁰, S, and γ, including the SCC potential in the overlap term. Repulsion cancels on identical geometries. The converged reference uses R = 0. I checked the reference contraction against the differentiated orbital energy at frame 40 of the small deformation runs. The exploratory comparisons of renewal and alternative weights used the exact-metric force diagnostic in `lo_torch.forces`.
* Sample away forces every 40 frames and at 399. The f64 control failures were 158 for dye seed 3, 353 and 382 for G–C seeds 3 and 17. For rough paths average frames 8–31. The mean predictor uses five equal weights from frame 5, with last-state prediction for the other channel in single-channel controls. The exact-charge experiment substitutes converged populations before each step. No exact orbitals are supplied after startup.
* The scalar radii in §1 are the largest absolute roots of z⁵ − λ Σⱼ wⱼ z⁽⁵⁻ʲ⁾, j = 1…5, without pull. The selective factor is a testable heuristic for this particular solver. Its parameters, the small sample and the use of familiar systems rule out a general claim of robustness.
