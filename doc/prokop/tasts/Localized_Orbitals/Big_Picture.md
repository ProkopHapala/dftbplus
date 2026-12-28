# Big picture: what does the work, what costs the time

Short list of facts to keep in mind before planning. Every number has a source; guesses are marked. Update this file when a number changes. Status 2026-12-28.

## 1. Who does the work: algebra or kernel?
- The algebra computes the residual `Res = HC - SC (CᵀHC)` with the actual H and S. It is zero at the solution for ANY Hamiltonian. This is why the method transfers.
- The kernel only turns the residual into a correction: a learned local preconditioner, about (H - e S)⁻¹. Nodes and phases are already in C, H and S.
- Both are needed. Force error [eV/Å], unseen molecules, mio, eps 1e-5, one step per geometry (one seed):

| Step | large steps | small steps |
|---|---|---|
| no step: extrapolation + orthogonalization | 0.42 | 0.58 |
| one number, C -= 0.12 Res | 0.28 | 0.055 |
| 14 fitted numbers | 0.079 | 0.013 |
| trained kernel (mio) | 0.022 | 0.0035 |
| many steps at a fixed geometry | 0.0014 | 0.0014 |

- Transfer: the kernel trained on mio only also halves the error of the 14 numbers on 3ob and GFN2. All three are valence s, p methods with similar couplings, after aligning signs and energy zero. Not shown for metals, small gaps, larger bases.

## 2. Where the time goes (RTX 3090, one geometry of a smooth path, one step, eps 1e-5, 46 launches)
`scale_profile.py`, GPU time of all kernels, `push=(1, 0)`. Overlap error during these runs 0.002-0.004.

| | 29 atoms | 116 | 203 | 406 | 812 | ribbon 474 | ribbon 474, eps 1e-4 |
|---|---|---|---|---|---|---|---|
| system | base pair | 4 pairs | 7 pairs | 14 pairs | 28 pairs | 8 x 24 | 8 x 24 |
| kernels together [ms] | 0.65 | 1.06 | 1.23 | 1.46 | 2.83 | 6.53 | 4.42 |
| whole geometry, clock [ms] | 1.41 | 1.69 | 1.89 | 2.23 | 3.49 | 7.46 | 5.34 |
| **H and S (with their forces)** | 4 % | 3 % | 2 % | 2 % | 2 % | 1 % | 1 % |
| orbital-orbital matrices, residual, density | 37 % | 40 % | 40 % | 40 % | 35 % | 76 % | 60 % |
| products H C, S C | 13 % | 14 % | 14 % | 14 % | 11 % | 6 % | 17 % |
| network | 27 % | 23 % | 20 % | 18 % | 10 % | 5 % | 7 % |
| push, mixing, history | 12 % | 13 % | 15 % | 15 % | 11 % | 11 % | 12 % |
| gamma, Coulomb | 4 % | 5 % | 7 % | 9 % | 29 % | 2 % | 3 % |

Facts:
1. **Assembly of H and S is NOT a bottleneck** (1-4 %). An estimate of "about 40 %" given on 2026-12-27 was a guess and is wrong. H and S are sparse, O(N); only gamma is O(N²).
2. **Prefactors dominate for compact orbitals:** 7x more atoms (116 -> 812) cost 2.7x more time. The GPU is not filled (seen before in E43 on the GTX 1650).
3. **What counts is the reach of the orbitals, not N:** the ribbon with 474 atoms is 2.3x slower than the stack with 812.
4. Single kernels sometimes take up to 10x longer than in a repeated run (`ol_gamma_force` at 812 atoms: 174 and 792 µs): the GPU also serves the desktop and other jobs. Trust sums and trends, not one kernel.

### Orthogonalization
- **Sparse by design, no fill-in.** `C <- C (1 + R/2)`, R = 1 - CᵀSC, evaluated only on the atoms already in the support of an orbital (`ol_mix`, `ol_push`) and only for pairs of orbital groups on a fixed list. A pair is on the list if the estimated overlap or coupling (max of S and H/10 eV) exceeds 3e-4. No inverse, no Cholesky.
- **Price:** inside a fixed support exact orthogonality is impossible. An error of 0.002-0.006 stays; density and energy are corrected to first order in R.
- **Cost of the push itself** (one S C, one CᵀSC, one update): about 12 % of a geometry (203 atoms and ribbon 474; half of `ol_mix` counted). Most of the orbital-orbital time is CᵀHC, the residual and the density, which use the same pair list.
- **The list is not very sparse** (`stack7` 203 atoms / `ribbon8x12` 234 atoms, eps 1e-5):

| | stack7 | ribbon8x12 |
|---|---|---|
| atoms per orbital; per group of 4 | 19; 25 | 66; 81 |
| group pairs computed | 38 % | 68 % |
| pairs with overlap error > 3e-4 | 27 % of these | 13 % of these |
| their part of the squared error | 85 % | 68 % |

- So the pattern is right, but the orbitals of ribbons are too wide. Ideas: (a) separate, shorter list for the push only (gain at most a few % of a geometry; small errors could accumulate, test needed); (b) shorter supports with a kernel trained for them (eps 1e-4: ribbon 6.5 -> 4.4 ms, but the force floor rises from 0.0014 to 0.008 eV/Å); (c) groups of 4 with more similar supports: at most the ratio 25:19.

## 3. Why only about 2x faster than shadow?
- Measured (E39, E44, GTX 1650, smooth path): slower than shadow up to about 100 atoms, 1.6x faster at 203, 2.4x at 788 (ribbon).
- NOT because both share the cost of H and S: that is 1-4 % for us; in the shadow crystal code assembly, forces and the rest are 3-8 % (849 atoms).
- Shadow spends 71 % in dense O(N³) products at 788 atoms (E41), but dense products run near the speed of the GPU. Ours are fewer operations in many small sparse kernels at about 1 % of the peak (GTX 1650, early kernels). Fewer operations, poorly used hardware.
- Expected, NOT measured: the lead grows with size, most for compact orbitals. For small molecules batches decide, and there shadow wins clearly (0.042 ms per base pair against about 1 ms).

## 4. What follows
1. Orbital-orbital matrices, residual and density: fewer and fuller kernels. Largest gain.
2. Smaller reach of the orbitals (eps 1e-4 instead of 1e-5) with a kernel trained for it; decisive for ribbons.
3. Let the network do more, since it is cheap: a better step instead of a second step; learn the orthogonalization and drop the push. Keep ONE residual: it carries the transfer and corrects old errors.
4. Do not optimize the assembly of H and S.
5. In DFT the Fock matrix and the forces cost most for small molecules; there the learned step brings accuracy tests, not speed.

## 5. Open
- `LMO2` must be built with `push=(1, 0)`. The default `(0.3, 0.1)` leaves small overlaps uncorrected and ends in NaN after about 7 geometries; with (1, 0) 300 geometries of a base pair are stable (overlap 0.002). Consider changing the default.
- Sizes above 812 atoms.
- **Two-level step in the engine (E62): better accuracy, no gain in time.** 1.35-1.55x a single step. Halving the blocks does not halve the time as long as launches do not fill the GPU. Merge launches first. For compact molecules two full steps are equally fast and more accurate.
- **Shadow on the RTX 3090 (E62):** about equal up to 200 atoms, 1.1-1.6x slower than the single step at 378 atoms. Presets not tuned.
- Do larger geometry steps in a relaxation pay off with the two-step methods? Not tested; this may matter more than the time per geometry.
- **More training or a bigger model? Neither (E56).** Width 32 is saturated after 2500 iterations (about 6 min); 3x longer or 4x wider gains at most 3 %. Large steps stay about 20x above the limit. **The limit is the single step (E60):** a second full step lowers the large-step force error by 46 %; a cheap first step with short orbitals by 30 % at equal orbital products, without training. **Trained for 3 min (E61): 2.4x lower at equal products, small steps equal, also on 3ob and GFN2; not on PBE.** Time in the engine not measured.
- Short orbitals (eps 1e-4) with a trained tail correction (E57): energy error 6x and force error 40 % smaller than without, on small steps. Its time in the engine is not measured; this decides whether it pays.
- pyscf (E58): the kernel trained on DFTB and GFN2 relaxes small molecules with PBE, at best as well as shadow. Water, methanol and formaldehyde are worse.

Command (`scripts/LBO_ML`): `SK_DIR=<mio-1-1> LMO_NET=<weights> LMO_THETA=<14 numbers> python3 scale_profile.py stack7:1e-5 ribbon8x24:1e-5`
