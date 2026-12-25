# NumericalMathPlayground: what we can use

Paths are relative to `/home/prokophapala/git/NumericalMathPlayground/topics/`. "Chat" means an idea without a test. Long chats were searched by keyword, not read in full.

**No test of σ/π-split supports or energy-dependent confinement exists there.** The measurements in [`Stage0_Results.md`](Stage0_Results.md) are the first.

## Useful

| Source | What | Status |
|---|---|---|
| `LinearScalingQM/DensityMatrix/OrderN_Electronic_Structure_Solver_Gemini.chat.md:34-125` | The same σ/π idea: σ decays fast, truncation is dangerous near the Fermi level; separate method for frontier states | chat; our Stage 0 supports it |
| `LinarElasticity/low_rank_perturbation.md:1735-1860` | Two-level preconditioner: frontier subspace solved exactly, local blocks for the rest | chat; **best candidate for our preconditioner** |
| `LinarElasticity/low_rank_perturbation.md:1405-1460, 2429` | Freezing σ misses its polarization; needs a coupling correction | chat; so converge σ loosely, do not freeze it |
| `LinarElasticity/BlockJacobiGPU.md:132-330` | Solve core plus halo, write the core only, Chebyshev without global sums | chat; CPU prototypes in `TrussSolver.py` |
| `LinearScalingQM/OMM/OMM_testing.progress.md` | Penalty and projection for orthogonality on fixed supports | tested in 1D; penalty worsens with more orbitals, K ≥ 100 diverges. Supports our choice of functional |
| `LinearScalingQM/OMM/OMM_VB.chat.md:4954-5108` | The 2−O form has no barrier against collapse; pairwise overlaps can look fine while three orbitals are dependent | chat; reason to monitor the whole of 1−O |
| `ChemicalGraphs/KekulePure.py` (`solve_constrained`, `snap`) | π bond orders for heterocycles | code; possible π start |
| `ChemicalGraphs/ascii_art_heterocycle.py` | Heterocycles from ASCII drawings, writes XYZ | works; for more test molecules |

## Warnings

- `ChemicalGraphs/KekuleBackend.py::build_zigzag_ribbon`: hetero edges give overlapping atoms, and `bPeriodicX=True` fails. We use our own builders in `rust_dftb/src/geometry/mod.rs`.
- `LinearScalingQM/CheFSI/CheFSI.py` does gradient descent on (H−εS)², not Chebyshev filtering; residuals stayed at 1e-2 to 1e-1.
- Smooth windows needed regularization against growing boundary coefficients. We use hard supports.
- `LinearAlgebra/FastDirectSolvers/Direct_Solver_Disection_DivideConquere.progress.md:257-269`: in f32, good eigenvalues hid bad eigenvectors. Check residuals, not only energies.
- `LinearScalingQM/TestSystems/wrong_hopping.md`: old parameters inverted bonding and antibonding.
