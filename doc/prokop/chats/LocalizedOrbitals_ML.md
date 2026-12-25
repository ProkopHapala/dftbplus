https://claude.ai/share/710a4eee-c49f-458b-9f87-8f95408334ca

---
---

# USER

I have idea to use machine learning to estimate density matrix of molecular orbital coefficietsn during SCF cycle. We assmeble Hamiltonian and Overlap matrix in LCAO and we have density matrix from previous geometry step. We estimate new density matrix due to change of Hamiltonian and S matrix using local traned operator (which see only nearest neighbors - those atoms j with whom our atom i has non zero Hij and Sij. So it is only very small learned stencil (resp stack with many layers but only small number of inputs and oputpus, very fast). Now we can use DM-purification and idenpotency to check error in every step. So the ML is only shortcut, educated guess, accelrators, the purifications is still guarenteeing that the SCF converge even if ML makes mistake...

1) look in literature if you see similar work already published.
2) think it htrou how you would implement it? I would first try with minimum basiset and DFTB+ (sp3 basis for cabon, H,C,N,O organic elements), then I would extent it to normal gaussian basis like pySCF...

---
---

# Claude 5.6 opus

I'll check the literature first, then work through the implementation. I may also run a quick numerical test of the "purification guarantees it" claim, since the design depends on it.

The skill and first results already point to close prior art. I'm reading the closest papers and setting up a small test of the purification argument on real minimal-basis molecules.

The first molecule already tells me something important. I'm queuing one more test, on whether learning the *change* in the density matrix is more local than learning the matrix itself.

**The broad idea, ML density matrix (DM) plus purification to speed up SCF, is already published. I didn't find your specific version: a local operator that updates the previous DM from ΔH and ΔS inside the cycle.** One part needs fixing first: idempotency alone doesn't guarantee the right answer.

## 1. Literature

| Work | What it does | Difference from yours |
|---|---|---|
| [Yescas-Ramos 2026](https://arxiv.org/abs/2604.27256) | Equivariant net plus three McWeeny steps, giving 49–81% fewer SCF iterations | Works from geometry alone; no H or old DM is listed as input. Six small molecules |
| [Hazra 2024](https://doi.org/10.1021/acs.jctc.4c00042) (not read in full) | Predicts the DM to start SCF or run MD | Atomic positions are the only input |
| [Stishenko 2026](https://doi.org/10.1063/5.0302234) | ML plus extrapolation from earlier steps | Kernel regression on interatomic distances, not a local H/S operator |
| [Local-DM network 2025](https://arxiv.org/abs/2501.01863) | Predicts the DM within a cutoff, linear scaling | One-shot, with no correction step described |
| [HamEvo 2026](https://arxiv.org/abs/2606.14498) | Learned SCF update, iterated to a fixed point | Maps H to H; S and P are not inputs |
| [Machine-learned SP2, 2026](https://arxiv.org/abs/2605.08523) | Purification with trained coefficients | No locality or warm start discussed |
| [Ach 2026](https://arxiv.org/abs/2607.09304) | ML starting charges for DFTB+, 22–84% fewer SCC cycles | Little benefit expected in MD, where old charges already help |
| [Polack 2021](https://doi.org/10.1021/acs.jctc.1c00751) (not read in full) | Non-ML DM extrapolation on the Grassmann manifold | Your main baseline, along with XL-BOMD |

Two warnings from this work:
- **Small matrix error doesn't mean fewer iterations.** [SAIL 2026](https://arxiv.org/abs/2604.21657) found that well-fitted DMs could still be slower than the MINAO guess. Training on the occupied–virtual gradient fixed this.
- **Large molecules are harder.** [Liu 2025](https://arxiv.org/abs/2509.25724) saw the DM model's gain drop from about 30% to 8% outside the training sizes.

## 2. What needs fixing

McWeeny purification never sees H. It turns any nearby matrix into *some* projector, not necessarily the right one. You need three checks:

- PSP = P (idempotency)
- Tr(PS) = N (electron count)
- **FPS − SPF = 0** (the DM belongs to this Hamiltonian)

Even these only show a stationary state, so also check occupied/virtual ordering at the end.

I tested this on C16 alkane and polyene (PBE/STO-3G), with random 0.02 Å displacements and H fixed at its converged value. No network was trained. I used exact diagonalization of local clusters to estimate what a local model could learn.

| Guess, after purification | Alkane band-energy error | Polyene band-energy error |
|---|---|---|
| Old P | 73 meV | 134 meV |
| Local prediction of full P, 4 Å | 200 meV | 232 meV |
| **Old P + local ΔP, 4 Å** | **0.9 meV** | **9.8 meV** |
| Old P + local ΔP, 10 Å | <0.01 meV | 7 meV |

- **Your ΔP formulation is the right one.** It is far more local than predicting P itself.
- **Purification can hide errors.** Full-P prediction for polyene at 3 Å became perfectly idempotent with two extra electrons.
- **Conjugation is the hard case.** Polyene (1.8 eV gap) improved slowly and unevenly with radius. One shell of neighbors won't be enough.
- **Refining a guess can cost more than starting over.** SP2 from H took 19–30 matrix multiplications. My unoptimized warm-started Newton solver took 38–128, even from very good guesses. Valence-only DFTB should be easier, because the STO-3G core states widen the spectrum.

## 3. How I would implement it

**Algorithm**
1. Start from the old P and compute ΔH and ΔS.
2. Predict ΔP locally, then apply 1–2 sparse McWeeny steps.
3. Compute Mulliken charges, update H, and repeat with the cheap operator.
4. When the charges settle, do **one exact solve** (diagonalization or SP2).
5. Accept if output and input charges agree. Otherwise continue with normal SCC.

The final result is then as reliable as standard DFTB+, and a bad prediction only costs time. The best case is replacing several diagonalizations per geometry with one or two.

**Model**
- **Start without a neural network.** Fit ΔP as a sum of local block products, such as [P,[P,ΔH]] and [H,[H,[P,[P,ΔH]]]] in an orthogonalized basis, plus ΔS terms.
- **Then let a small MLP set the coefficients** from rotation-invariant atom and pair features. Block products rotate correctly by themselves, so you need no equivariant network. Each product extends the range by one neighbor shell.
- **Physically, this learns a local approximation to linear response**, ΔP_ai ≈ ΔH_ai/(ε_i − ε_a).

**Training**
- Use *intermediate* SCC iterations as well as converged ones, because those are the inputs the model will see.
- Put the loss on the commutator, Mulliken charges and band energy, not only on the elements of P.
- Test on larger molecules than you train on, and report conjugated systems separately.

**Order of work**
1. Python prototype on H and S exported from DFTB+: alkanes, then polyenes, then mixed HCNO.
2. Compare with old charges, Grassmann extrapolation, XL-BOMD and plain SP2. **Stop if the fitted linear version can't beat these.**
3. Write the sparse block kernel in C++ or on GPU, then measure wall time.

**PySCF changes the goal.** In one B3LYP/def2-SVP benchmark, the Fock build took 97.8% of each iteration, so avoiding diagonalization gains almost nothing. There the model must reduce the number of Fock builds. Diffuse functions will also make P and S⁻¹ less local. I would target large DFTB or semiempirical systems, where diagonalization really is the bottleneck.

Coverage: except where marked, I read the papers through automatic summaries of their text, so check exact numbers before reusing them. Very recent preprints may be missing, so "not found" is not proof of novelty.

The next step I suggest is fitting the linear ΔP operator on small alkanes and polyenes, then testing it on longer chains. Should I build that prototype?


---
---

# USER

OK, important consideration is that I want to avoid excesive matrix multiplications, in my target size 100-1000 atoms the purification methods using matrix sparcity does not yet win clearly over diagonalization. There is also problem with the occupied-unoccupied space rotation. The best thing we curnetly use on GPU version of both GPAW and pySCF nd DFTB is "shadow potential" which reduce number of SCF cycles from 5 to 1. Can we use this idea?

I do not want only shortcut number of SCF cycles but also eliminate diagonalization.

One thing to consider - is for us better to predict density matrix or molecular orbitals? For molecular orbitals we can easily check they are correct eigenvectros of new hamiltonain, but we cannot easily systermatically improve them (require orthogonalization), while ensity matrix can be imporved more easily by purification. But from molecular orbitals to density matrix there is additional assembly step which isn dense case is vostly O(n^3) (that is as costly as dianginalization up to constant factor), so I would like to bypass it.

Notice the asymthotics - H,S assemly is O(n^2), H[rho] is O(n^2), so if we can do H,S -> rho using learned operator which is O(n^2) we can bypass all O(n^3) operations. I know that in principle we can do linear scaling, but sadly for ours size 100-1000 atoms the matrixes are not really sparse in pracice and sparse methods does not win over dense methods.


---
---

# Claude 5.6 opus

Yes, I think shadow dynamics fits this well, and your H,S → ρ idea may get past the DM-versus-orbital choice. Before I commit to that, I'm testing three things: what one matrix multiplication really costs next to diagonalization, whether to learn a local *rotation* instead of P or C, and whether shadow MD stays stable with no diagonalization. I'm also checking recent shadow-potential papers.

The MD test was most likely slowed by poor charge mixing in my setup, so I'm restarting it with a proper response kernel.

Enforcing symmetry didn't fix it either. I'll stop guessing and isolate the cause: freeze the atoms, then the charges, and track which error grows.

**Yes: shadow dynamics is the right framework, and it can probably remove the last diagonalization too.** In a small model, I ran 10 ps of shadow MD with no diagonalization, and it matched the normal one-diagonalization version. The key condition is that the operator must correct the *current error* of P, not only respond to ΔH.

## How it fits with shadow potentials

Shadow MD removes the SCF loop, but [its theory](https://arxiv.org/abs/2003.09050) assumes that P for the linearized H is solved exactly. That is the one diagonalization you have left. I would replace it with:

1. Propagate the auxiliary charges as you do now, and build H once.
2. Extrapolate P from earlier steps.
3. Compute the error R = FPS − SPF.
4. Apply the learned correction ΔP = 𝓛[R], then one cheap cleanup.
5. Compute forces, with no SCF and no diagonalization.

## Model test

The model was a 60-site self-consistent tight-binding chain at 300 K. A fitted polynomial stood in for the learned operator; no network was trained.

| Method | Diagonalizations per step | Energy drift (meV/atom/ps) | Error in P |
|---|---|---|---|
| Normal SCF | 5.8 | 0.0000 | 0 |
| Shadow MD | 1 | 0.0000 | 0 |
| **Shadow + error correction** | **0** | **−0.0014** | **10⁻⁵** |
| Same, cut at 6 sites | 0 | −0.029 | 0.035 |
| Learn only ΔH → ΔP | 0 | 0.42, or unstable | 0.11 |
| Extrapolate P only | 0 | 0.0000 | **0.19** |

- **ΔH → ΔP alone accumulates errors.** This changes my earlier advice: feed the operator R.
- **Energy conservation doesn't prove P is right.** Pure extrapolation conserved energy with a badly wrong P.
- **Accuracy matters.** A 3% random error in the correction was fine, but 10% became unstable.
- **Going out of range is dangerous.** In an earlier run, tracking of P failed after the spectrum widened beyond the fitted range.

## Density matrix or orbitals?

**Keep P, but learn a local rotation X:** P′ = (I+X) P (I+X)ᵀ.

- X *is* the occupied–unoccupied rotation. Unlike orbitals, it has no arbitrary signs or mixing of degenerate states.
- With an antisymmetric X in an orthogonal basis, the exact exponential keeps P idempotent. The first-order form above needs an occasional cleanup.
- I cut the exact answer at 4 Å to see the best a local model could do. Rotation beat adding ΔP plus one McWeeny step: 0.8 vs 2.1 meV for the alkane, and 17 vs 30 meV for the polyene.
- For small gaps, add a tiny diagonalization of the frontier orbitals. Eight occupied/empty pairs cut the polyene error from 17 to 7 meV, but did almost nothing for the alkane.

**Building P from orbitals is much cheaper than diagonalization**, despite the same scaling. On this 2-core CPU:

| Matrix size | Diagonalization | One matrix product | C·Cᵀ |
|---|---|---|---|
| 250 | 7.8 ms | 0.5 ms | 0.15 ms |
| 1000 | 131 ms | 13 ms | 4 ms |
| 2500 | 1538 ms | 196 ms | 56 ms |

So avoid 20–30 products, but don't rule out two or three. The GPU ratio could be quite different, so measure it first.

## Can everything be O(n²)?

- **Checking: yes.** Multiply by a few random vectors instead of whole matrices: F(P(Sv)) − S(P(Fv)). Eight vectors gave the commutator error to within 5–8%. The same works for PSP − P, and Tr(PS) is already O(n²).
- **Updating: yes, if X is local.** P can stay fully dense. With about 40 orbitals per row in X, the cost is O(40n²). In operation count that is a few percent of one dense product at n = 2500, but about a third at n = 250.
- **Computing R: only if H and S are cut off.** If you treat them as dense, R costs about two products. This is the main remaining O(n³) step.
- **Forces also need the energy-weighted density matrix.** In a nonorthogonal basis you must predict it or spend extra products. My model had an orthogonal basis, so it didn't test this.

My test code used five dense products per step, so it shows stability, not speed. A realistic first target is **two or three products and no diagonalization**, then a local version of R.

## Safety check

Run the random-vector check every step and diagonalize only when it fails. With a deliberately bad fit, this triggered on 8% of steps and cut the drift from 0.10 to 0.02 meV/atom/ps. With a good fit, it never triggered.

## What is still uncertain

The model is easier than real DFTB: its spectral width is only about twice the gap, and it has nearest-neighbor coupling. Real systems will need a better operator, which is where ML could beat a polynomial. Metals and near-zero gaps need fractional occupations, so I would start with gapped organic molecules.

[Dong et al.](https://journals.aps.org/prl/abstract/10.1103/wl9w-8g8r) (abstract only read) already use a network to predict P and avoid diagonalization, by minimizing the energy directly. I found no paper combining shadow MD with a learned, error-driven update of P, but my search was short.

**Next steps**
1. Time diagonalization against matrix products on your GPU for n = 250–2500. If the ratio is below about 5, this route has little room.
2. Repeat the MD test with real DFTB H and S, including overlap and Pulay forces, first with the polynomial and then with a learned local X.

Should I build step 2 for a small alkane and a polyene?

---
---

# USER

The work you did is very good, but next time please do not rush to simulations without my approval or me asking as it takes lots of time.

Please give me code (python with numpy is fine) so we have to as better conceptual start for implementing real thing. Put explanations and equations in comments including literature references, and considerations where exactly we can improve it by exploring Sparcity and different ML schemes.

In you current analysis I see you stick to density matrix but I asked if maybe learning prediction of changes in molecular orbital coefficients may be better (in need to assemble density matrix but that can be done). Or maybe even better - what if we try to predict highly localized version of molecular orbitals (like natural bond orbitals and wanier functions) and we assume that low laying sigma orbitals are more static so we freeze them and update less often. Then density matrix assembly can be quite sparse and fast less than O(n3)

Think about it as slightly excited orbitals with confinement potential making them artificially more localized by suppressing tails.
This is technique applied to atomic orbitals when wi search atomic basis in Fireball or SIESTA. We do it by applying additional confinement potential. Now the same thing we can apply here when solving for molecular orbitals.

The confinement potential can be different for frontier orbitals (which are more delocalized) and for deeper orbitals. 

In essence we will spend most computing effort on optimizing the occupied frontier orbitals, and much less effort on deeper which are almost frozen.

One more thing: you interpreted your shadow dynamics as dynamics with energy drift. But I care more about fast molecular relaxations thank MD (assume FIRE or BFGS algorithm), so we can and want loose energy. If our error is damping the system it is a feature not a bug.

Now mental picture and general mindset of this project: we can do whatever guess to density or wave function (C coefficients matrix) using learned operator as long as we know how to cheaply:
1) compute error from true solution with current anzactz (C,rho)
2) be able to do systematic step towards the true solution (iteratively improve) which is guaranteed to converge 

In that sense the learned guess doesn't need to be always reliable, it is just shortcut to save some iterations of that procedure 

Now think it through and search literature before jumping to long simulation runs

---
---

# Claude 5.6 opus

Understood: literature and design first, and no long runs without your OK. I'll only run the code for a few seconds to check that it works, for example forces against finite differences. First, the literature on your localized-orbital idea.

The literature is very relevant here: your idea has strong precedents. I'm reading the four closest papers for details that affect the algorithm.

Gradients and forces are exact, and the energy is monotonic. The high starting energies for conjugated molecules point to a bug: the π bond orbitals can start with the wrong phase. I'm fixing that.

One random displacement stretched a C–H bond past the detection cutoff, while the nearest nonbonded pair was well separated. I'm raising the cutoff from 1.25 to 1.4.

I've written `lmo_relax.py`, a NumPy reference code for relaxing molecules with localized orbitals, with no diagonalization and no SCF loop. The equations, references, sparsity notes and ML entry points are in the comments. I ran only short tests (seconds each), and I'll ask before anything longer.

## My view has changed: localized orbitals beat P

I stuck to the density matrix too long. For your goal, localized occupied orbitals look better:

- **Nothing to purify.** With P = C(CᵀSC)⁻¹Cᵀ, idempotency and electron count are exact for any C.
- **P need not be assembled in full.** Charges come directly from C, and forces need P only for atom pairs that overlap.
- **Sparsity helps even when H and S are dense.** Dense H times sparse C costs O(n²k), where k is the number of coefficients per orbital. Small fixed-size blocks also suit GPUs.
- **They are a better ML target.** C–C σ, C–H σ, π and lone pairs are transferable, whereas canonical orbitals change sign and mix between geometries.

## Your two requirements

1. **Cheap error:** Res = HC − SC(O⁻¹CᵀHC), with O = CᵀSC. This gives an energy error per orbital, within about a factor of 2 of the true error in most of the steps I looked at.
2. **Guaranteed step:** a preconditioned downhill step with a line search on the total energy, charges included. The energy can't rise, so a bad guess costs only time.

The guarantee has limits. It needs a gap, it can stop at a wrong occupation (the code checks this at the end), and truncated orbitals converge to the best truncated answer.

**Your damping argument holds to first order.** If the electrons lag behind the atoms, the force error is pure friction. If a guess overshoots, it heats the system, so learned guesses should rather undershoot.

## Frozen and confined orbitals

- **Freeze by measured error, not by label.** A localized σ orbital mixes many canonical levels, so it isn't simply "low-lying". The code updates only orbitals whose error is too large; the others just rotate with their atoms.
- **Confinement goes in the preconditioner.** It suppresses tails during optimization without biasing the final energy. Fireball-style confinement in the energy is also there as an option, but must be switched off at the end. σ orbitals get short radii, π and lone pairs longer ones.

## Closest published work

- **[iOI](https://arxiv.org/abs/2105.00205):** uses a 10⁻⁴ threshold on the occupied–virtual coupling to freeze orbitals, and lets them unfreeze later. This is very close to your freezing idea.
- **[Sparse DFTB](https://arxiv.org/abs/1402.2880):** applies Jacobi rotations only between occupied and virtual orbitals, so they stay local. It runs on CPUs.
- **[MOZYME](https://openmopac.github.io/keywords/MOZYME.html):** the same strategy for semiempirical methods, but a GPU brings it no speedup. That is a gap you could fill.
- **[BigDFT](https://arxiv.org/abs/1401.7441):** adds a quartic confining potential to the Hamiltonian and fades it out during the calculation. This is your confinement idea.
- **[Shi et al.](https://arxiv.org/abs/2004.05901):** the main warning. Overlapping compact orbitals can mix with almost no energy change, which makes optimization slow and unstable. The code includes a simplified version of their cure.

I found no work combining localized orbitals, learned updates and relaxation, but this was not an exhaustive search.

## Test results

Forces and gradients match finite differences. These are average energy evaluations per full relaxation, over three starting geometries:

| Molecule | Tightly converged | Loose electrons | Loose + learned step |
|---|---|---|---|
| Formamide | 846 | 317 | 312 |
| Hexatriene | 775 | 202 | 221 |
| C12 polyene | 1957 | 276 | 280 |
| Decane | 494 | 170 | 206 |

- **Loose electrons are the clear win:** about 3–7 times less work, with final energies within a few meV.
- **The learned step doesn't pay off yet.** It removes most iterations, but preparing its inputs costs as much as it saves. It is a placeholder for a real model.
- **Freezing helps only modestly so far.** σ orbitals needed up to about half as many updates as π. I expect more when only part of a large system moves.
- **Truncation costs 0–0.04 eV,** worst for the C12 polyene.

The Hamiltonian is a toy (extended Hückel plus charges), so ignore its geometries; C–C bonds come out too long. The code uses dense matrices, and I haven't timed it against diagonalization.

## What to do next

1. Replace the `Model` class with real DFTB+ H, S and γ. The solver can stay as it is.
2. Check how many coefficients per orbital you need for 1 meV/atom. This decides whether the approach pays off at 100–1000 atoms.
3. For ML, I would **learn the preconditioner first**. Written as LLᵀ it always points downhill, so even a bad network can't break convergence.

Step 2 needs only one diagonalization per molecule, so it is short. Do you want me to do it, and for which molecules?

Coverage: I read iOI, the sparse DFTB paper and Shi et al. through automatic summaries, and BigDFT only in part. For MOZYME I saw only its manual page. References marked * in the code are from memory, so check them before citing.

---
---

# USER

Ok, this is great but still give me the code also for the original density matrix purification methods so we can compare. Now we should discuss in more depth the two heuristics we have in our algorithm:

1) how to confine the orbitals? We want to make sure they have finite support by setting coefs outside some range exactly to zero. They can have some center of mass which is moving and some cutoff and some envelope or potential which bring them to zero smoothly at that cutoff. But choice of cutoff is quiet empirical art more than algorithm and science. Are there more principled ways? I want to avoid methods which scale badly like Foster-Boys NBO or wanier functions, they need to compute O(n3) diagonalization or repulsion of every orbital to every orbital. We instead want something very local almost like classical forcefield on electrons (electron forcefield) localizing them around their center of mass.

2) The second heuristics is representation of the ML schemes and Training. What should be the input and output vector in order to be small, convolutional (i.e. stencil applied locally on each atom), transferable, equivariant by construction.

Here I see maybe the ML operator in terms of density was more suitable then operator in terms of orbitals?

Note: with orbitals our method which check if they are converged is the Schrödinger equation itself or even just orthogonality we can also compute orthogonalization forces (kinda like Pauli exclusion forces)


---
---

# Claude 5.6 Opus

I'll send the density-matrix code in the same framework so the two can be compared directly. First I'm checking the literature on your two heuristics. I'll only run second-long checks of the code itself.

All core checks pass, including the key identity: the same operator M gives the same step for orbitals and for the density. Now a few second-long comparisons.

I've added the density-matrix version as `dm_relax.py`, using the same Hamiltonian, forces and FIRE as the orbital code. `lmo_relax.py` is updated too; keep both in one folder. I only ran checks lasting seconds.

## Comparison

Cost per relaxation step, in dense matrix products (toy Hamiltonian, 6–26 atoms):

| Method | Products per step |
|---|---|
| SP2 purification inside an SCF loop | 470–680 |
| Density matrix, error-driven step | 28–44 |
| Same, with learned operator | 29–57 |
| Localized orbitals (C stored dense) | 7–19 |

The SP2 figure is pessimistic because I used simple charge mixing. The orbital runs also carry a truncation error of 0.01–0.03 eV on the larger molecules.

## 1. Confinement: replace the radius with an energy tolerance

**Let the error choose the support.** The residual outside an orbital's support comes for free. For each orbital *i* and atom *B*:

- outside: gain = 2 Σ_{μ∈B} Res²_μi / (H_μμ − e_i); add the atom if gain > ε
- inside: a similar estimate of the loss; drop the atom if loss < ε/10

One ε then serves the whole system. It is the same principle as SIESTA's "energy shift", where one parameter fixes the cutoff radii of all orbitals.

| C12 polyene | Mean AOs per orbital | Error (meV/atom) |
|---|---|---|
| Fixed radii | ~28 | 6.4 |
| **ε = 10⁻³ eV** | ~28 | **0.46** |
| ε = 10⁻⁴ eV | ~36 | 0.03 |

The gain comes from shape: supports grow along the conjugated chain, not as spheres. For decane the gain was smaller (0.40 vs 0.76 meV/atom).

**A smooth envelope does nothing by itself.** If C_μi = f(d)·X_μi and X is free, X simply cancels f wherever f > 0. To reach zero smoothly you need an energy term that diverges at the cutoff, such as V₀ exp[−(r_c−r_i)/(r−r_i)]/(r_c−r), plus its force. For relaxation I would skip it, because the energy jump when an atom enters is only about ε.

**Your "electron force field" is possible and local:**
- **Centre:** X_i = Σ_A w_iA R_A, where w_iA is the orbital's population on atom A.
- **Trap:** λ|r − X_i|² pulls the tails in. At fixed occupied space this is essentially the Foster–Boys criterion.
- **Cost:** Foster–Boys needs neither diagonalization nor electron repulsion integrals. With atomic point dipoles and only overlapping neighbours, it is linear scaling.
- **Precedent:** [eFF](https://thesis.library.caltech.edu/1598/1/FinalThesis.pdf) treats electrons as Gaussian packets with only a position and a size, plus a separate Pauli energy term.

**Your deep/frontier split also has a precedent.** Yang's group localizes orbitals by minimizing a weighted sum of spatial and energy variance. This would stop π and σ from mixing.

## Pauli forces and the convergence check

The Pauli force is already in the residual: Res_i = Hψ_i − Σ_j Sψ_j Λ_ji, where the j ≠ i terms are the orthogonalization forces. Two cautions:

- **Orthogonality alone can't show convergence.** Any orthonormal set passes, including a wrong one.
- **Localized orbitals don't satisfy Hψ_i = e_i Sψ_i.** The correct test is Hψ_i = Σ_j Sψ_j Λ_ji.

You can also avoid the global O⁻¹ by using C ← C(3 − O)/2, which only couples overlapping neighbours.

## 2. ML operator: you are right, learn it in the density picture

The choice turns out not to matter for applying it. With K = (1−SP)HP, the **same operator M** gives the same step in both pictures (they agree to 10⁻¹¹):

- density: ΔP = −(1−PS) M K + transpose
- orbitals: ΔC = −(1−PS) M Res

M acts only on atoms, so it never sees orbital signs, labels or Kekulé structures. **Learn it for the density, apply it to orbitals.**

**Representation: a learned Slater–Koster table**
- **Input:** elements and distance; later also charges and coordination.
- **Output:** at most 5 numbers per atom pair (ssσ, spσ, psσ, ppσ, ppπ) and 2 per atom.
- **Equivariant by construction**, because the blocks rotate exactly like H and S.
- **The step is linear in the error**, so the true solution stays a fixed point for any weights.

[DeePTB](https://arxiv.org/abs/2307.04638) uses networks that correct Slater–Koster integrals depending on the environment, but to predict H. [Learned sparse inverses](https://arxiv.org/abs/2510.27517) exist for general linear systems on GPUs. I found nobody combining the two for this purpose, though my search was short.

**Training needs no reference data.** The energy change is quadratic in the weights, so the best weights come from one small linear solve, with the energy itself as the label.

**First result:** 111 numbers, trained in 0.2 s on four small molecules.
- **Unseen alkanes:** one step removes about 98% of the error, slightly better than the full inverse.
- **Unseen polyenes:** about 90%, but it needs more iterations than the full inverse.
- **Formamide:** poor. M was often not positive, so the safety fallback ran in about 70% of steps.

## What I would improve next

1. **Write M = LLᵀ** with Slater–Koster blocks in L. It is then always positive, which targets the formamide failure.
2. **Add energy dependence.** One M can't serve both σ and π. The Laplace trick from MP2, 1/x ≈ Σ w e^(−xt), turns it into a few left and right stencils. For a gap ratio of 10, the maximum error falls from 37% with one term to 5% with two and 0.4% with three.

**The main open question is support size in real 3D molecules.** My tests were chains, the easiest case. Shall I test it on a few compact molecules? It needs one diagonalization each, so seconds. If you have typical target molecules, send me their geometries.

Coverage: for this round I read only abstracts and search excerpts, not full papers. References marked * in the code are from memory.

---
---

# USER

Maybe elaborate more on the reasoning why we can use same ML guess operátor for both density matrix and localized orbitals formulations, I didn't grasp it.

Also I'm not sure we are on the same page about orthogonality. You say it's not enough to monitor and enforce orthogonality.

But my view is following: we want to minimize energy of the system by variationaly updating the molecular orbitals (with additional localization constraints)

We need to keep also two other constraints: the number of electrons (fix total charge) and maintain orthogonality between the orbitals.

If we enforce all These constraint we are guaranteed to find proper solution (proper orbitals) satisfying Schrödinger equation... Or not?

---
---

# Claude 5.6 Opus

You're right about orthogonality: **minimizing the energy with orthogonality and a fixed number of electrons gives the proper solution.** I objected to something narrower, using orthogonality as the *test* of convergence. I'll use an orthogonal basis (S = 1) below to keep the formulas short.

## 1. Orthogonality

There are three ingredients, and each does a different job:

| Ingredient | Role |
|---|---|
| Orthonormal orbitals | Pauli principle: stops all orbitals collapsing into the lowest state |
| Number of electrons | Automatic: m orthonormal orbitals × 2 electrons |
| **Energy minimization** | Selects the right orbitals among all orthonormal sets |

**Example:** take one orbital and two levels, a at −10 eV and b at 0:

```
ψ = cosθ·a + sinθ·b       normalized for EVERY θ
E = −20 cos²θ             minimal only at θ = 0
residual = 10 |sinθ cosθ| zero at the minimum
```

The constraint holds at every θ, so it can't tell you whether you have arrived. It is like a bead on a wire: being on the wire doesn't mean the bead has reached the bottom. You need the remaining force *along* the wire, which is the residual.

**Connection to the Schrödinger equation.** Minimizing with Lagrange multipliers Λ for orthogonality gives:

```
H ψ_i = Σ_j ψ_j Λ_ji
```

The terms on the right with j ≠ i are your Pauli forces. Rotating the occupied orbitals to make Λ diagonal gives the usual Hψ = eψ. So localized orbitals satisfy the Schrödinger equation **as a set**, not one by one. Energy and density are the same either way.

So the recipe is:
- **enforce** orthogonality, which also fixes the electron count
- **minimize** the energy
- **monitor** the residual R = (1 − P)HC

**Three caveats to "guaranteed":**
- **Stationary points:** a zero residual also occurs with a wrong occupation, such as θ = 90° above. Real minimization normally slides off these points, but a symmetric start can get stuck.
- **Self-consistent charges:** with charges included, several local minima are possible.
- **Localization:** choosing localized orbitals by rotating the occupied ones costs nothing. Cutting tails to exactly zero does change the answer, and it conflicts with exact orthogonality, which often needs those tails. That is why my code allows non-orthogonal orbitals and corrects for it with O⁻¹. This handles Pauli exactly, without forcing orthogonality.

## 2. Why the same M works for both

M answers a local question: "given this error on these atoms, how should the wavefunction change there?"

**Step 1, orbitals.** Each orbital has an error vector r_i = (1 − P)Hψ_i, and we correct it by:

```
δψ_i = −M r_i
```

**Step 2, density.** Since P = Σ_i ψ_i ψ_iᵀ, its first-order change is:

```
δP = Σ_i δψ_i ψ_iᵀ + transpose
   = −Σ_i M r_i ψ_iᵀ + transpose
   = −M ( Σ_i r_i ψ_iᵀ ) + transpose
```

M can be pulled out of the sum because it is **linear** and **the same for every orbital**. The bracket is the density error itself:

```
Σ_i r_i ψ_iᵀ = (1 − P) H Σ_i ψ_i ψ_iᵀ = (1 − P) H P = K
```

So δP = −M K + transpose. In matrix form:

```
orbitals:  δC = −M · R          R is n × m
density:   δP = −M · (R Cᵀ)     K = R Cᵀ is n × n
```

M multiplies from the left, on the atom index. The only difference is the extra Cᵀ on the right, which M never touches. It is like an image filter: filtering each image and then adding them gives the same result as adding them first and then filtering.

This is also why orbital signs and choices don't matter. If you mix the orbitals, C → CU, then R → RU and δC → δC·U, but K stays the same.

**When it stops being exact:**
- **M depends on the orbital,** for example through its energy e_i. My `lmo_relax.py` does this with a separate M_i per orbital. The Laplace form recovers it with a few left and right operators.
- **The network is nonlinear in the error.** M can still depend nonlinearly on geometry and charges.
- **Orbitals are truncated.** Each one then gets its own cut.

There is also a more general bridge. For orthonormal C, *any* predicted occupied–virtual density change converts to orbitals by:

```
δC = δP · C
```

So even a general network trained on densities can drive the orbital code, at the cost of one extra product. A linear M avoids that product and never has to form P.

**In short:** learn M from K, which is unique, and apply it to C, which is small.