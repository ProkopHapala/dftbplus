# Stage 0: how far must localized orbitals reach? (2026-12-25)

> The σ/π split below was a diagnostic. It is replaced by one energy tolerance without labels: [`Stage1_Results.md`](Stage1_Results.md).

**Result: cut σ bonds and lone pairs at about 5 Å and leave π orbitals unconfined.** In all five carbon systems this gives an energy error of 0.13–0.37 meV/atom and a largest force error of 0.005–0.011 eV/Å. Cutting π orbitals fails even at 12–16 Å when the gap is small.

Reproduce (34 s in all, GPU, f32): `dftb_engine --script scripts/omm_local_truncation.rhai --sk-dir <slakos>/mio/mio-1-1`

## Method

- C stays dense on the GPU; a 0/1 mask confines each orbital (`omm_mask`, `OmmSolver::set_support`). This measures the error of the truncation, **not** a speedup.
- Supports are all atoms within a radius of the home atoms of the orbital (two for a bond, one for a lone pair).
- Full self-consistent DFTB (mio-1-1). Errors are against the same solver without the mask.
- Stop: the last 10 steps together gain less than 0.02 meV/atom. The gradient test alone never triggers, because turning truncated orbitals among each other hardly changes the energy.

## Carbon systems

N replaces some C–H groups in the ribbons and in polyacetylene; the polyyne has N at both ends. Each cell: energy error [meV/atom] / largest force error [eV/Å].

| System | Atoms | Gap [eV] | σ 3 Å | σ 4 Å | **σ 5 Å** | σ 6 Å | π 8 Å | π 12 Å | π 16 Å |
|---|---|---|---|---|---|---|---|---|---|
| polyacetylene + N | 178 | 0.79 | 3.0 / 0.071 | 0.68 / 0.019 | **0.13 / 0.005** | 0.13 / 0.005 | 4.7 / 0.67 | 2.6 / 0.41 | 0.78 / 0.17 |
| polyyne + N | 80 | 1.83 | 2.6 / 0.027 | 0.26 / 0.005 | **0.26 / 0.005** | 0.03 / 0.001 | not converged | 6.7 / 0.66 | 2.8 / 0.39 |
| armchair ribbon, 6 wide, + N | 187 | 1.29 | 5.0 / 0.077 | 2.5 / 0.033 | **0.32 / 0.007** | 0.15 / 0.003 | 2.4 / 0.36 | 0.57 / 0.14 | 0.14 / 0.048 |
| armchair ribbon, 8 wide, + N | 159 | 0.40 | 6.3 / 0.079 | 3.1 / 0.030 | **0.37 / 0.008** | 0.20 / 0.008 | 5.5 / 0.79 | 1.7 / 0.46 | 0.84 / 0.23 |
| helicene (not planar) | 104 | 2.65 | 3.4 / 0.066 | 0.98 / 0.032 | **0.23 / 0.011** | 0.10 / 0.014 | 0.11 / 0.034 | 0.00 / 0.001 | – |

In the σ columns π is unconfined, and the other way round. A 5 Å σ support holds 8 atoms in polyyne, 17 in polyacetylene and about 30 in ribbons and the helicene. **The σ error hardly depends on the gap; the π error does.**

## Other rules

- **Radius growing linearly with orbital energy** (3 to 12 Å): force errors 0.03–0.65 eV/Å. Much worse than the σ/π split, because it still cuts π orbitals. Within one class the energies differ too little to matter; the class is what counts.
- **Support from orbital weight** (`weight 1e-4`): smaller supports (13–22 atoms for σ, 27–101 for π), 0.3–1.4 meV/atom, 0.015–0.19 eV/Å. Good for energy, less so for forces. It uses the exact orbitals, so it is a best case.

## Silicon

| System | Atoms | 4 Å | 5 Å | 6 Å | 8 Å |
|---|---|---|---|---|---|
| Si71 | 71 | 8.5 / 0.050 | 5.1 / 0.053 | 0.12 / 0.003 | 0.09 / 0.001 |
| Si279 | 279 | 26.7 / 0.111 | 20.4 / 0.060 | 4.8 / 0.031 | 1.1 / 0.008 |

This confirms the earlier result: Si needs about 8 Å (88 atoms per orbital). Its σ bonds are longer and decay more slowly. The pessimistic conclusion was about Si and does not carry over to carbon σ bonds. Diamond was not measured: bond detection rejected the crowded surface H atoms of the test cluster.

## Limits of this test

- **The start was the exact orbitals, cut.** Finding the same minimum from a Lewis start is not yet shown.
- **Convergence is slow:** 14–60 steps for good supports, several hundred for tight ones, with the present diagonal preconditioner.
- **Forces do not fully match the energy.** The energy uses O⁻¹, the minimization uses 2−O. In one check (σ 3 Å, 61 atoms) the reported force error was 0.055 eV/Å, but only 0.014 against the finite difference of the truncated energy. Part of `dF` can thus be removed by using one functional for both.
- Idealized, unrelaxed geometries. Only one system is not planar.

## What this means for cost

Dense products cost about `n·m²` (n AOs, m orbitals). In a planar system π orbitals live only on the p_z functions: about n/4 AOs and m/4 orbitals, so a dense π block costs about 1/64 of the full product. It still grows as N³, but reaches the present cost only at about 4 times the size. When the molecule bends, π orbitals reach other AOs and the saving drops to about 1/16. These are operation counts, not timings.
