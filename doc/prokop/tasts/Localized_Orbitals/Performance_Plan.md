# Performance of the learned-step engine: measurement rules, cost analysis, plan

Started 2026-12-28. Goal set by the user: beat the shadow code clearly, ideally by an order of magnitude, on systems of 5 000 - 10 000 atoms (nanocrystals, large graphene-like systems). Accuracy is good enough; this file is about the time of ONE electronic solution per geometry. Not in scope: the relaxation algorithm, training, short orbitals (deferred, needs training), Coulomb with cutoff or Ewald (deferred, separate task).

Results go to [`LABBOOK.md`](LABBOOK.md) (E63 and later); this file holds the rules, the analysis and the state of the work.

## 1. Measurement rules

Wrong harnesses have produced ghosts before. Every timing states which of these it is:

| Quantity | How | Depends on the host language |
|---|---|---|
| **Device time of kernels** | sum of OpenCL event times (end - start) | no |
| Device span | first start to last end; adds idle gaps between kernels | partly: a slow host leaves gaps |
| Host wall time | clock around the calls, queue finished | yes |
| Setup | program build, buffers, lists, supports, start orbitals | not per geometry, reported separately |

- The metric for kernel work is **device time**. The metric for a user is **wall time in the Rust engine**. Python wall time is neither.
- Median over at least 20 geometries after a warm-up, with spread. Idle GPU; all GPU runs of all agents go through one lock file.
- Geometries with a rebuild of the lists are counted separately.
- Tool: `scripts/LBO_ML/kernel_profile.py <system>`.

## 2. Clean numbers of today (single step, RTX 3090, small steps)

| System | atoms | device, kernels [ms] | device span | Python wall | setup [s] |
|---|---|---|---|---|---|
| base pair | 29 | 0.66 | 0.82 | 1.05 | 0.1 |
| 7 base pairs | 203 | 1.21 | 1.29 | 1.58 | 1.5 |
| ribbon 6x48 | 762 | 3.74 | 3.82 | 4.34 | 28 (dense diagonalization for the start, Python only) |

- **Empty kernel: 3.1 µs, gap to the next 1 µs.** 46 launches cost at most 0.19 ms. Launch overhead is NOT the main cost, at any size. (A statement of 2026-12-28 that small systems are "all launch count" was wrong: it divided the kernel time by the number of launches.)
- Python costs 0.23 - 0.52 ms per geometry on top of the device span. The Rust engine removes it (0.15 ms host per geometry, E51).
- Shadow code (Rust, wall): about 1.2 - 1.6 ms at 116 atoms, 3.5 - 4.8 ms at 378, about 11 ms at 762 (two geometries only).

## 3. Where the device time goes

One geometry = 46 launches in four phases:

1. **Prepare:** turn and extrapolate C, pull; H0, S, gamma; extrapolate charges.
2. **Push:** S C, R = 1 - CᵀSC, C += ½ C R.
3. **Step:** H = H0 + potential; H C and S C; A = CᵀHC and R; residual; network; C += correction.
4. **Forces:** H C and S C again; R; charges; A with the new potential; C Z and C K; density D and W; forces.

So per geometry: 3 products of H or S with C, 4 projections Cᵀ(·), 2 products on the orbital-pair pattern, 6 right-multiplications C·(small matrix), 1 density.

Device time by kind of kernel [µs]:

| Kind | kernels | 203 atoms | 762 atoms (ribbon) |
|---|---|---|---|
| projection Cᵀ Y | `os_project` x2, `ol_project2`, `ol_project_shift` | 172 | 1101 |
| right-multiplication C K | `ol_mix` x2, `os_right` x2, `os_residual`, `os_charge_blocks`, `ol_apply` | 339 | 1081 |
| orbital-pair product | `os_multiply` x2 | 83 | 264 |
| density | `os_density` | 28 | 108 |
| H C, S C | `ol_apply2` x2, `os_apply` | 116 | 346 |
| network | `ol_atoms`, `ol_pairs`, `ol_couple`, small ones | 242 | 304 |
| Coulomb | `ol_gamma_force`, `os_potential`, `ol_charge_next`, `ol_gamma` | 102 | 235 |
| all other | 20 small kernels | 131 | 303 |
| **sum** | | **1213** | **3742** |

**Analysis (hypothesis, being tested in the kernel lab):**

- A projection at 762 atoms does about 2.6e7 multiply-adds in 230 µs: 1e11 per second, under 1 % of the arithmetic peak of the card (about 1.8e13).
- All orbital-pair kernels share one shape: ONE work-item per output block, a serial loop over 30 - 70 candidates, and in every iteration a chain of dependent loads (list entry, dense position table, blocks) with a branch on "not present".
- Only 10 - 20 thousand work-items run. That is too few threads to hide memory latency. The kernels wait for memory; they are not limited by arithmetic.
- `ol_atoms` takes the same 130 µs at 203 and 762 atoms: also too few threads (one per atom, long serial network).

**Rough floor for this algorithm** (estimate, to be replaced by measurement): about 5e8 multiply-adds per geometry at 762 atoms. At 10 % of the peak this is 0.3 ms against 2.5 ms now for these kernels.

## 4. Kernel design: term lists built once

For every output block, the host builds ONCE (when the supports change) the list of input pairs that contribute. Example, projection P_gh = Σ_a X_g[a]ᵀ Y_h[a]:

```
terms of pair (g, h):  (block of X_g on atom a, block of Y_h on atom a)   for every atom a in both supports
trow[t] .. trow[t+1]:  range of the terms of output t
```

- The hot kernel only gathers, multiplies and adds: no position table, no branch, no wasted iterations.
- More threads per output: one work-item per chunk of a few terms writes a partial 4 x 4; a second kernel gathers the partials of each output. Still gather-only, no atomics. Alternatives under test: work-group per output with a reduction in local memory; one work-group per orbital group with its blocks staged in local memory.
- Buffers that are always read together (H C and S C) are interleaved; terms are sorted for locality.
- Kernels that walk the same terms are fused: A and R (done already), C Z and C K, the residual with its inputs.
- The dense tables `posX`, `posY`, `posA` (groups x atoms) and `posO` (groups x groups) leave the hot path. This also removes the largest O(N²) memory of the engine and is the precondition for batches (section 5).

Memory of the lists is O(N): 8 bytes per term, 28 kB per atom (stacks) to 72 kB per atom (ribbons); 55 MB at 762 atoms of a ribbon, 0.3 - 0.7 GB at 10 000 atoms.

### Result of the kernel lab (E64; `scripts/LBO_ML/lmo_terms.py`, `rust_dftb/src/methods/sparse/omm_terms.cl`)

Device time of one geometry [ms], old and new flow in turns on the same engine and path:

| System | atoms | old | old kernels with aligned loads | term lists | gain |
|---|---|---|---|---|---|
| base pair | 29 | 0.62 | 0.54 | 0.37 | 1.7 |
| 7 base pairs | 203 | 1.22 | 1.04 | 0.64 | 1.9 |
| ribbon 6x24 | 378 | 2.46 | 1.97 | 1.07 | 2.3 |
| 28 base pairs | 812 | 2.41 | 1.85 | 1.17 | 2.1 |
| ribbon 6x48 | 762 | 3.56 | 2.71 | 1.63 | 2.2 |

- **The pair kernels alone are 3 - 4.7x faster.** Forces equal the old engine to 1e-5 eV/Å rms; the error against diagonalization is unchanged.
- **The hypothesis of section 3 held only in part.** Found by measurement:
  1. `vload4` on a `float*` compiles to four scalar loads on NVIDIA. Declaring the access aligned (four `#define`s) makes the UNCHANGED kernels 1.15 - 1.31x faster.
  2. Lists plus more threads (32 work-items, each a chunk of 4 - 16 products, reduction in local memory) give 3 - 8x on small systems.
  3. On large ribbons loading the blocks is the limit: 30 of 38 µs of a projection are the two block loads. Measured on the card: 2.2 TB/s from the 6 MB cache, 0.40 TB/s for random 64-byte blocks from 16 MB, 0.22 TB/s from 256 MB. Arithmetic never binds (2 - 7 µs per kernel would do).
- **Consequence for 10 000 atoms:** nothing fits in the cache there, so the gain per atom may be smaller. Not measured; needs the Rust port (package D).
- **What is left** (203 / 762 atoms): `ol_atoms` 131 / 128 µs, `ol_gamma_force` 76 / 144, `ol_pairs` 68 / 72: now 43 % and 21 % of a geometry. Next target (package C).
- Variants that did not pay: one list item per pair (1.4 - 2x only), reduction in global memory, work-groups of 64, four lanes per work-item, spatial ordering, unrolling. A list form of H C, S C wins on stacks and loses on ribbons; the engine chooses by the fill of the rows.
- The list builder is numpy with a dense N x N table: fine as a prototype, not for 10 000 atoms.

### Second round: network, Coulomb and small kernels (E65; `scripts/LBO_ML/lmo_net.py`, `rust_dftb/src/methods/sparse/omm_net.cl`)

Device time of one geometry [ms], the three flows in turns:

| System | atoms | old | term lists | + second round | gain against old | launches |
|---|---|---|---|---|---|---|
| base pair | 29 | 0.62 | 0.37 | 0.16 | 3.9 | 46 -> 28 |
| 7 base pairs | 203 | 1.22 | 0.63 | 0.26 | 4.7 | |
| ribbon 6x24 | 378 | 2.48 | 1.08 | 0.65 | 3.8 | |
| ribbon 6x48 | 762 | 3.55 | 1.62 | 1.14 | 3.1 | |
| 28 base pairs | 812 | 2.20 | 1.17 | 0.62 | 3.5 | |

- **Atom network 130 -> 7 - 10 µs:** it has one nonlinearity only, so all matrices behind it are multiplied into ONE matrix on the host; 32 work-items per atom.
- **Coulomb 280 -> about 25 µs at 812 atoms:** gamma is computed on the fly, potential change and force in one pass, 32 work-items per atom. The N x N matrix gamma (400 MB at 10 000 atoms) is no longer needed. Kernel alone on a synthetic lattice of 10 000 atoms: old loops together 5.1 - 5.3 ms, new force pass 0.31 - 0.36 ms.
- Pair network 70 -> 14 - 30 µs, assembly of H0, S, H 19 - 32 -> 7 - 11, forces 31 - 37 -> 10 - 11. Fusions: 46 -> 28 launches.
- **No kernel of the 28 reads a dense position table or gamma.** The old kernels remain in the fallbacks: jump step, rebuild, further steps at one geometry, cold start.
- For about 10 000 atoms the network kernels need a different form (one fully unrolled work-item per pair or atom); both forms exist, with a switch by size. Measured on replicated systems, kernels alone.
- Forces: new - old 5e-5 eV/Å rms (rounding of the new force contraction; against f64 on the same density the new one is slightly better). Error against diagonalization unchanged: 0.004983 (203 atoms), 0.002889 against 0.002886 eV/Å (378 atoms).
- **What dominates now** (762 atoms): the pair products of the first round, about 0.75 of 1.14 ms; they are limited by loading blocks.
- **To do:** the Rust port added its own versions of some kernels to `omm_terms.cl` while this ran; one of each pair has to be chosen. No complete geometry above 812 atoms yet.

## 5. Many molecules in one launch

Question of the user: how to divide a batch among work-groups, since one matrix product cannot be one work-group?

**Answer: no division by molecule is needed.** No kernel of this engine is "one product". Every kernel is "one work-item (or chunk) per OUTPUT BLOCK, driven by index lists". A batch is one block-diagonal system: the lists of all molecules behind each other, with offsets. Blocks of different molecules sit side by side in the same launch. Molecules may have different sizes; nothing is padded.

```
# setup, once per batch
for molecule m:  atom0[m], group0[m], xblock0[m], pair0[m], hblock0[m]  = running offsets
concatenate neighbour lists, supports, group pairs, term lists, adding the offsets
   -> no term ever connects two molecules
mol[a] = molecule of atom a;   (a0[m], a1[m]) = its atom range

# per geometry: the same kernels over the long lists. Only these change:
ol_gamma       item (a, j):  b = a0[mol[a]] + j;  gam[a][j] = gamma(|x_a - x_b|)     # rows of length max atoms per molecule
os_potential   item a:       v[a] = sum over b in a0[mol[a]] .. a1[mol[a]] of gam[a][b - a0] dq[b]
ol_gamma_force item a:       the same range
os_mix_dots    item (m, part): sums over the blocks of molecule m only
os_mix_solve   item m:       two mixing coefficients per molecule;  os_mix reads c[mol of block]
flags          item m:       non-finite values, largest residual per molecule, read back as ONE array
```

What prevents this today:
- the dense position tables are (all groups) x (all atoms): quadratic in the batch. Term lists remove them.
- gamma is (all atoms)².
- decisions on the host (charge factor, rebuild) are per system; they become arrays per molecule. A rebuild of one molecule rewrites only its part of the lists.

Order: after section 4. Expected gain: to be measured; today 28 stacked base pairs cost 86 µs of device time per pair.

## 6. Large systems (5 000 - 10 000 atoms)

**Measured in the Rust engine (E63, `lmo_bench`), smooth path 0.02 Å, single step:**

| System | atoms | wall per geometry [ms] | kernels [ms] | setup [s] | host RAM | GPU memory |
|---|---|---|---|---|---|---|
| ribbon 6xL | 762 | 2.9 - 3.5 | 2.9 - 3.1 | 0.35 | 0.2 GB | 0.4 GB |
| | 1530 | 5.3 | 4.7 | 0.58 | 0.25 GB | 0.5 GB |
| | 3066 | 9.9 | 9.7 | 1.3 | 0.4 GB | 0.7 GB |
| | 6138 | 22.7 | 21.8 | 3.2 | 0.7 GB | 1.4 GB |
| | 10234 | 44.1 | 43.5 | 6.4 | 1.5 GB | 2.6 GB |
| stack of base pairs | 812 | 2.4 | 2.5 | 0.25 | 0.2 GB | 0.3 GB |
| | 3248 | 6.9 | 7.4 | 0.8 | 0.4 GB | 0.7 GB |
| | 10005 | 28.9 | 27.6 | 4.6 | 1.4 GB | 2.3 GB |

- **10 000 atoms run today; memory is not the limit** (12 GB of GPU memory would be reached near 28 000 atoms).
- **Rust and Python agree** on the device time of kernels that do the same work (within about 10 % at 203 atoms). The cost is in the kernels, not in the harness.
- **Projections grow faster than their work:** `ol_project_shift` 0.39 -> 7.6 ms from 1530 to 10234 atoms (work x6.7, time x20). Likely the scattered lookups in the position table (163 MB at 10 000 atoms); not tested directly. Term lists should remove this excess, about 8 of the 44 ms.
- **Coulomb is 13 % at 10 000 atoms** (5.6 ms) and grows as N².
- **New lists cost 0.76 - 0.94 s at 10 000 atoms** on the host, as much as 17 - 21 geometries. They did not occur on 0.02 Å paths, but every 5 - 8 geometries at four times the amplitude.
- **Shadow on the same ribbon paths** (preset `3 4 0`, wall time, free GPU, median; shadow stops with its own error after 16 - 28 geometries from 1530 atoms on):

| atoms | shadow [ms] | learned step [ms] | ratio | shadow host memory | shadow, whole run [s] |
|---|---|---|---|---|---|
| 378 | 4.0 | 2.5 | 1.6 | 0.4 GB | 2 |
| 762 | 11.6 | 2.9 | 4.0 | 1.1 GB | 15 |
| 1530 | 51.3 | 5.3 | 9.6 | 3.6 GB | 141 |
| 2042 | 111 (4 geometries) | 7.6 | 14.7 | 6.4 GB | 340 |
| 4000 | not feasible here: about 25 GB of host memory | 13 | about 36, extrapolated | | |
| 8000 | not feasible | 32 | about 73, extrapolated | | |

  Extrapolation: fit N^2.3 above 700 atoms; the last step alone gives N^2.7, so the true ratios are probably larger. Shadow spends 75 - 80 % in dense products.
- **Pictures** (`scripts/LBO_ML/plot_scaling.py <logs>`, logs in `debug/omm_local/big/logs`, pictures in `debug/omm_local/plots`): `scaling_total.png`, `scaling_lmo_parts.png`, `scaling_terms_parts.png`, `scaling_net_parts.png` (term lists, all new kernels: parts and gain of each part), `scaling_shadow_parts.png`, `scaling_setup.png`.
- **`os_residual` jumps between 1530 and 2042 atoms** (0.28 -> 0.76 ms, reproduced three times). At 2042 atoms the position table reaches 6.8 MB. Fits the idea that the tables fall out of the cache; not tested directly.
- **Open problem, stability after a Lewis start:** stacks end in NaN after 20 - 230 smooth geometries (Python shows the same with a Lewis start, not with exact start orbitals). The weights trained for cold starts (`cold_only.pt`) are not on this machine; a substitute was used. Timings of stacks above 3248 atoms come from 7 - 9 geometries only.

### Term lists in the Rust engine (E66; `lmo_bench ... flow=old|aligned|terms`, default still `old`)

Wall time of one geometry [ms], flows run back to back, 2 host threads. Logs `debug/omm_local/big/logs/{old,aligned,terms}_{ribbon,stack}_<atoms>.txt`.

| System | atoms | old | old + aligned loads | term lists | gain | shadow / term lists | GPU memory old -> new [MiB] |
|---|---|---|---|---|---|---|---|
| ribbon | 762 | 3.20 | 2.25 | 1.60 | 2.0 | 7.2 | 362 -> 486 |
| ribbon | 1530 | 4.61 | 3.99 | 2.66 | 1.7 | 19 | 480 -> 720 |
| ribbon | 2042 | 6.54 | 4.96 | 3.41 | 1.9 | 33 | 580 -> 894 |
| ribbon | 3066 | 10.19 | 7.73 | 4.99 | 2.0 | | 744 -> 1196 |
| ribbon | 6138 | 20.35 | 16.77 | 10.16 | 2.0 | | 1418 -> 2186 |
| ribbon | 10234 | 40.94 | 35.33 | 17.93 | 2.3 | | 2628 -> 3622 |
| stack | 812 | 2.53 | 2.10 | 1.35 | 1.9 | | 346 -> 390 |
| stack | 3248 | 7.34 | 5.79 | 4.32 | 1.7 | | 668 -> 776 |
| stack | 10005 | 25.81 | 23.46 | 14.39 | 1.8 | | 2330 -> 2276 |

- **The gain holds at 10 000 atoms.** Time per atom with term lists is flat from 1530 atoms on (1.6 - 1.75 µs per atom); the old flow gets worse per atom at 10 234.
- **Projections:** 14.7 -> 2.7 ms at 10 234 atoms (5.4x); their time now grows linearly. The growth as N^1.5 of the old kernels was the lookup tables.
- **Repeat with a busy desktop** (browser using 21 - 26 % of the GPU): 3066 atoms 10.4 -> 6.0 - 6.2 ms, gain 1.7 instead of 2.0. Timings on this machine depend on what else draws.
- **Parts at 10 234 atoms** [ms of 19.3 device]: Coulomb 5.8 (30 %, the four old N² loops), C x small matrix 4.5, projections 2.7, pair products and density 1.9, H C and S C 1.8, network 1.1, other 1.6. On the stack of 10 005 atoms Coulomb is 40 %.
- **Rebuild of lists and supports** [ms], forced on a fixed geometry, old -> new: 762 atoms 8.9 -> 12.3; 3066: 41 -> 44; 10 234: 427 -> 164. Inside a moving path at 10 234 atoms 197 - 266 ms (808 ms before this work). Below 3000 atoms the term lists make a rebuild slightly dearer. Still about 9 geometries at 10 000 atoms, not one. Largest parts left: choice of pairs and H C blocks 62 - 92 ms, division among work-groups and upload 33 - 52, neighbour lists 26 - 33.
- **Setup** at 10 234 atoms 3.8 -> 2.0 s.
- **GPU memory goes up on ribbons:** 65 million terms x 8 B are more than the dropped tables.
- **Fusing can hurt at this size:** a kernel with two partial sums needs twice the local memory; fused A and R product 1.75 ms per launch against 0.72 ms for the two apart. The flow has 46 - 49 launches.
- **Forces, term lists against old:** 1.2e-5 to 1.6e-5 eV/Å rms with identical supports (203 - 1530 atoms; jump steps too). From 2042 atoms on the two flows end the cold start with a few different groups (75 of 4157 at 10 234 atoms) and forces differ by up to 0.009 eV/Å on ribbons and 0.048 on the stack of 10 005 near those groups; 15 Å away the difference is back at 1e-5 (checked at 2042 atoms only). So forces depend on the grouping at the level of 0.01 eV/Å: a property of the method to look at, not of the kernels.
- **Not checked:** the tests `same_as_numpy` and `follows_a_path` could not run (`molecules.npz` is missing); the old flow gives bit-identical forces to the binary from before the change.

### Where the limit is now

- **Pair kernels run near the memory bandwidth of the card.** At 10 234 atoms the lists hold 65 million terms; each term loads two blocks of 64 B, so one geometry gathers 8 GB or more in about 11 ms: 0.75 TB/s against 0.94 TB/s peak. (My arithmetic from the term counts, not a counter.) More threads or fusion cannot give much here any more.
- **What can still give a factor:** fewer bytes. Fewer terms (terms grow with the square of the support size: package G, shorter orbitals), or blocks stored in half precision (not tested, accuracy unknown).
- **What gives the next 30 %:** the second-round kernels in Rust (C2): Coulomb 5.8 -> about 0.7 ms and network 1.1 -> about 0.3 ms at 10 000 atoms, expected whole geometry about 13 ms. Not measured.

### All new kernels in the Rust engine (E67; `lmo_bench ... flow=net`, default still `old`)

Wall time of one geometry [ms], three flows back to back, two passes (order reversed in the second). Logs `debug/omm_local/big/logs/net_{ribbon,stack}_<atoms>.txt`.

| System | atoms | old | term lists | all new kernels | gain against old | shadow / new | Coulomb old -> new [µs] | GPU memory [MiB] |
|---|---|---|---|---|---|---|---|---|
| ribbon | 762 | 3.0 | 1.60 | 1.13 | 2.7 | 10 | 255 -> 25 | 476 |
| ribbon | 1530 | 4.6 | 2.66 | 1.90 | 2.4 | 27 | 471 -> 43 | 694 |
| ribbon | 2042 | 6.5 | 3.42 | 2.48 | 2.6 | 45 | 620 -> 56 | 854 |
| ribbon | 3066 | 9.0 | 5.02 | 3.58 | 2.5 | | 992 -> 96 | 1108 |
| ribbon | 6138 | 20.6 | 10.3 | 7.03 | 2.9 | | 2474 -> 330 | 1930 |
| ribbon | 10234 | 39.9 | 18.0 | 11.7 | 3.4 | | 5409 -> 616 | 3000 |
| stack | 812 | 2.45 | 1.30 | 0.78 | 3.2 | | 281 -> 24 | 384 |
| stack | 3248 | 7.7 | 4.15 | 2.48 | 3.1 | | 1147 -> 102 | 714 |
| stack | 10005 | 27 | 14.4 | 7.95 | 3.4 | | 5325 -> 598 | 1760 |

- **Repeat of mine with a busier desktop:** 3066 atoms 10.5 / 6.0 / 4.3 ms, 10 234 atoms 44.3 / 20.5 / 13.4 ms. All three flows 12 - 19 % slower than above, the ratios the same (3.3x at 10 234 atoms).
- **Shadow ratios** use the shadow times measured earlier on a free GPU; the extrapolation gives about 100x at 4000 and 250x at 8000 atoms.
- **Forces, new against term lists, identical supports:** 4.5e-5 to 5.2e-5 eV/Å rms, largest component 1.3e-4 to 5.1e-4, at all sizes including 10 234 atoms, jump steps and a path with four rebuilds. With the state of the cold start saved and loaded (`save=`, `start=`), the flows agree at 10 234 atoms too: the 0.01 - 0.05 eV/Å of E66 came from the grouping.
- **The matrix gamma is gone** from this flow, fallbacks included (jump step, further steps, cold start use one more potential pass, 0.3 ms at 10 234 atoms). Nothing O(N²) is stored. Only the two Coulomb passes take O(N²) time: 0.6 ms = 5 % at 10 234 atoms.
- **Parts at 10 234 atoms** [ms of 11.4 device]: C x small matrix 3.9, projections 2.5, pair products and density 1.7, H C and S C 1.6, Coulomb 0.6, network 0.4, other 0.7. So 85 % are the orbital products, which run near the memory bandwidth.
- **Overlapping kernels, chosen by measurement at 762 / 3066 / 10 234 atoms:** H C, S C: `ot_rows/2` kept (1715 against 1951 µs at 10 234); step: `nt_apply` (396 against 578); K = A + RA + AR: `nt_first_order` (1200 against 1467, and half the list); groups: `nt_groups`.
- **Launches** 45 -> 35 (ribbons), 32 (stacks). The change from 2 to 4 atoms per Coulomb work-group is at 2500 atoms.
- **A rebuild costs as before** (160 ms at 10 234 atoms), which is now 14 geometries. The timed paths contain no rebuild, so this cost is NOT in the table. With a skin of 0.4 Å and steps of 0.02 Å a rebuild can come every 10 - 20 geometries: on a real trajectory it may cost as much as the geometries themselves. Next package (B4).
- **New limit:** the flow refuses to start if the repulsion reaches beyond `rcut` (never with mio).
- **Not done:** the size from which the wide atom kernel is used (5000 atoms) is a guess; stack timings rest on 8 geometries; three tests need exported data and were not run.

### Rebuilds on the GPU (E68; `lmo_bench ... rebuild=gpu|host`, `rebuild_stats=1`, `check=1`; default since E70: `gpu_cells`, see below)

- **What triggers a rebuild:** only the neighbour-list test, and it is exact: 1 - 8 of 34 - 124 thousand watched pairs really come inside a cutoff. On the normal 0.02 Å path no rebuild in 60 - 100 geometries; with 0.04 Å steps one every 10 - 14 geometries, with 0.08 Å every 5 - 7.
- **How much changes:** about 1 % of the entries, but in nearly every row (96 - 99.8 % of the groups), and block numbers shift. Patching does not pay; all lists are made anew on the GPU (count per row, prefix sum on the host, fill; bit matrices for unions and transposes; no global atomics).
- **Time of one rebuild, flow `net`** [ms], before -> after: 762 atoms 13.6 -> 3.8; 3066: 48 -> 6; 10 234: 156 -> 16.5; stack 3248: 46 -> 6 - 10; stack 10 005: 155 -> 17. A rebuild at 10 234 atoms now costs 1.3 geometries.
- **Amortized over a path with 0.04 Å steps** (share of a geometry), before -> after: 10 234 atoms 92 - 103 % -> 11 %; stack 10 005: 170 % -> 18 - 19 %; 3066 atoms 120 % -> 17 - 20 %; 762 atoms 120 % -> 33 - 42 % (floor of about 4 ms per rebuild).
- **Repeat of mine at 10 234 atoms:** geometry 13.5 ms, geometry with a rebuild 30.3 ms (GPU) against 188.7 ms (host).
- **Correctness:** with `check=1` every array, output and term equals a full host rebuild at every rebuild (ribbons 378 - 10 234 atoms, stacks 3248 and 10 005). Forces bit-identical to the binary before, except ribbon 762 with 0.06 Å steps: rms 6e-6, largest 2.7e-4 eV/Å (order of summation after a split of clusters).
- **No missed neighbour:** each atom keeps a slack = least (distance - cutoff) over its watched pairs not in the list; atoms that moved less than half their slack need no test, the others are tested exactly in f64.
- **Left:** the cold start still builds on the host (0.64 s at 10 005 atoms); bit matrices and neighbour search are O(N²) in memory and work (2 MB per matrix at 4000 groups); limits: 65 535 groups, 48 kB of local memory. Test paths: `debug/omm_local/big/rbp/`.
- **Rule deviation by the agent:** in `lmo_engine.rs` two closures became shared functions, one loop moved into a function, a few lines were replaced instead of commented out; `LmoEngine::supports()` now returns `Result<Rows>` read from the GPU.

### Rebuilds through cells of space (E70; `lmo_bench ... rebuild=gpu_cells|gpu|host`, default `gpu_cells`)

Atoms and home atoms of the groups are sorted into cells of 3.38 Å on the host (0.2 ms at 10 234 atoms, 0.02 at 762); every search on the GPU reads only the cells around its owner. The dense route of E68 is `rebuild=gpu`.

**Wall time of one rebuild** [ms], 20 rebuilds at a fixed geometry, both routes back to back, another program was using the GPU part of the time (undisturbed repeats shown; repeats under load were up to 10x slower in either route):

| System | atoms | dense | cells | share of a geometry on 0.04 Å paths, dense -> cells |
|---|---|---|---|---|
| ribbon | 762 | 3.5 | 2.5 | 20 % -> 15 % |
| ribbon | 3066 | 5.7 | 4.7 | 14 % -> 11 % |
| ribbon | 10 234 | 16.0 | 13.8 | 10 % -> 9 % |
| stack | 3248 | 5.6 | 5.0 | 20 % -> 20 % (first rebuild only, 9.2 -> 9.0 ms with the geometry) |
| stack | 10 005 | 14.7 | 12.8 | 17 % -> 16 % (first rebuild only, 25.3 -> 24.3 ms) |

**Device time by class** [ms], dense -> cells; exponent of growth from 762 to 10 234 atoms:

| Class | 762 | 3066 | 10 234 | stack 3248 | stack 10 005 | exponent |
|---|---|---|---|---|---|---|
| geometry only (cells, neighbours, who covers which atoms) | 0.81 -> 0.65 | 1.30 -> 0.85 | 3.13 -> 1.75 | 1.48 -> 1.39 | 3.60 -> 2.67 | 0.52 -> 0.38 |
| numeric tests (residual, weights, tolerance of pairs) | 0.50 -> 0.59 | 1.19 -> 1.50 | 5.19 -> 5.34 | 1.25 -> 1.65 | 6.04 -> 5.34 | 0.90 -> 0.85 |
| writing out the products (term lists) | 1.93 -> 1.00 | 2.82 -> 1.88 | 6.57 -> 5.36 | 2.34 -> 1.34 | 4.61 -> 3.18 | 0.47 -> 0.65 |
| transfers | 0.04 -> 0.03 | 0.09 -> 0.07 | 0.22 -> 0.17 | 0.10 -> 0.08 | 0.30 -> 0.29 | 0.62 -> 0.61 |
| sum | 3.29 -> 2.29 | 5.44 -> 4.32 | 15.2 -> 12.7 | 5.18 -> 4.50 | 14.7 -> 11.5 | |
| for scale: one pass over a term list (`ot_project`) | 0.04 | 0.13 | 0.41 | 0.07 | | |
| search for touching groups alone, boxes (boxes and spheres) | 0.013 (0.014) | 0.021 (0.023) | 0.099 (0.117) | 0.039 (0.042) | 0.119 (0.135) | |

- **Largest kernels at 10 234 atoms** [µs]: `ce_pairs` 2628, `ce_join` 2532, `rb_residual_y` 1989, `tl_residual` 1384, `ce_close` 605.
- **Where cells lose:** the pair search with tolerance test is dearer than the dense one at 762, 3066 and 3248 atoms (0.35 against 0.28, 0.73 against 0.44, 0.96 against 0.56 ms). The gain there comes from writing out the products and from the transposed tables.
- **Memory:** the dense route keeps about 39 MB of bit tables at 10 000 atoms, 350 MB at 30 000 and 3.9 GB at 100 000 (scaled as N²). The cell route has none of them. What remains proportional to N per group belongs to the few groups with orbitals far apart: bitmaps of 0.375 B per atom in local memory, so the route stops with an error at about 80 000 atoms (estimate).
- **Term lists:** 47 million terms = 373 MB (472 with R) at 10 234 atoms. Runs of consecutive blocks exist only in F, P, N and H and save nothing in total.

### Compact groups and rebuilds of the contacts only (E72, E73; `lmo_bench ... near=8 members=k all_pairs=1`, all off by default)

Device times [ms], smallest of 2 - 3 interleaved repeats; the GPU was 70 - 99 % busy with other programs. Rebuild times repeated within about 5 %; times of a geometry above 3000 atoms scattered by up to 40 %, there compare the numbers of terms. Path of 10 234 atoms cut to 34 geometries. `n8` = `near=8`, `m0` = `members=0` (atoms never renewed), `all` = `all_pairs=1`.

| System | variant | geometry | rebuild: geometric | numeric | terms | sum | pairs j >= g | blocks of C | terms [M] |
|---|---|---|---|---|---|---|---|---|---|
| ribbon 762 | today | 1.13 | 0.65 | 0.59 | 0.99 | 2.28 | 9 703 | 21 625 | 4.83 |
| | n8 | 1.13 | 0.64 | 0.59 | 0.98 | 2.27 | 9 713 | 21 565 | 4.80 |
| | m0 | 1.05 | 0.63 | 0.37 | 0.93 | 1.98 | 9 175 | 19 976 | 4.24 |
| | all | 1.24 | 0.66 | 0.40 | 1.09 | 2.20 | 13 514 | 21 545 | 5.52 |
| | m0 all | 1.15 | 0.64 | 0.15 | 1.02 | 1.85 | 12 683 | 19 775 | 4.78 |
| ribbon 3066 | today | 4.22 | 0.85 | 1.49 | 1.85 | 4.29 | 41 927 | 90 888 | 21.2 |
| | n8 | 4.37 | 0.77 | 1.46 | 1.80 | 4.12 | 42 363 | 90 898 | 21.3 |
| | m0 | 3.97 | 0.82 | 0.71 | 1.61 | 3.23 | 39 192 | 82 432 | 18.1 |
| | all | 5.37 | 0.88 | 1.23 | 2.20 | 4.40 | 58 989 | 90 064 | 24.3 |
| | m0 all | 4.37 | 0.83 | 0.31 | 1.93 | 3.16 | 54 651 | 81 166 | 20.4 |
| ribbon 10 234 | today | 14.9 | 1.73 | 5.08 | 5.23 | 12.3 | 138 410 | 295 187 | 67.5 |
| | n8 | 15.3 | 1.45 | 4.45 | 5.07 | 11.6 | 139 726 | 296 024 | 67.9 |
| | m0 | 14.4 | 1.67 | 2.67 | 4.97 | 9.5 | 132 288 | 274 799 | 60.3 |
| | all | 17.6 | 1.94 | 4.75 | 6.36 | 13.2 | 192 366 | 292 572 | 76.7 |
| | m0 all | 17.1 | 1.89 | 1.19 | 5.47 | 8.8 | 183 168 | 271 058 | 68.1 |
| stack 3248 | today | 2.60 | 1.39 | 1.65 | 1.35 | 4.50 | 28 833 | 47 901 | 11.5 |
| | n8 | 2.58 | 1.22 | 1.43 | 1.24 | 4.00 | 28 670 | 47 742 | 11.4 |
| | m0 | 2.41 | 1.36 | 0.97 | 1.26 | 3.69 | 28 145 | 43 134 | 10.1 |
| | all | 3.42 | 1.33 | 1.31 | 1.75 | 4.50 | 60 079 | 47 972 | 17.2 |
| | m0 all | 3.20 | 1.31 | 0.33 | 1.66 | 3.40 | 58 751 | 43 296 | 15.4 |
| stack 10 005 | today | 7.59 | 2.83 | 5.69 | 3.18 | 12.1 | 91 375 | 154 608 | 37.6 |
| | n8 | 8.19 | 2.15 | 4.72 | 2.97 | 10.2 | 90 432 | 154 334 | 37.5 |
| | m0 | 8.37 | 2.62 | 2.84 | 3.04 | 8.8 | 90 089 | 145 224 | 34.8 |
| | all | 12.9 | 2.78 | 5.43 | 4.99 | 13.9 | 189 568 | 154 518 | 55.8 |
| | m0 all | 13.0 | 2.68 | 1.00 | 4.51 | 8.5 | 187 461 | 144 951 | 52.3 |

Terms here are all lists as counted by the engine, including those of the network. Part of the faster geometry with `m0` comes from supports that no longer grow.

**Consequences:**
- `near=8` should become the default: nothing is lost, rebuilds get cheaper, bounding volumes become possible.
- The tolerance test of the pairs stays. With `m0`, dropping it saves 0.1 - 0.7 ms per rebuild (the longer term lists eat most of the 0.2 - 1.8 ms of numeric work), but costs 0.1 - 5 ms at every geometry.
- Renewing only the contacts saves about 2 % of the total time and can run away. Not worth it as a fixed schedule.
- With renewed atoms, the terms (43 % of a rebuild on ribbons) and the numeric tests (35 - 41 % at 3066 and 10 234 atoms) are what is left; the geometric part is 14 - 20 % there.

Known O(N²) parts (old flow; none of the stored ones remains in the flow `net`):

| Part | Size at N atoms, G groups | 10 000 atoms (G about 4 500) |
|---|---|---|
| `gam` | N² x 4 B | 400 MB |
| `posX`, `posY`, `posA` | G N x 4 B each | 180 MB each; gone with term lists |
| `posO` | G² x 4 B | 80 MB; gone with term lists |
| `os_potential`, `ol_charge_next`, `ol_gamma_force` | N serial loops of length N | time grows as N²: Coulomb task, deferred |
| start orbitals | Python: dense diagonalization. Rust: Lewis start, no diagonalization | use Rust only |

Rule for all runs: estimate memory first, grow by at most 2x per step, run inside `systemd-run --user --scope -p MemoryMax=8G`.

## 7. Work packages

| | Package | Who | State |
|---|---|---|---|
| A | Kernel lab: counters, term lists, parallel reduction, fusion for projection, right-multiplication, pair product, density; integrated engine `lmo_terms.py`, `omm_terms.cl` | agent | done, E64: 1.7 - 2.3x per geometry |
| B | Rust timing driver `lmo_bench`, harness cross-check, size ramp to 10 000 atoms | agent | done, E63; results in section 6 |
| B2 | Stability after a Lewis start on stacks; ~~needs the cold-start weights or a new training~~ no training needed for the paths with intact bonds, see below | agent | cause found, E74; option `gain`, off, decision of the user |
| B3 | New lists and supports: already in Rust (2 threads), but 0.6 - 0.9 s at 10 000 atoms = 15 - 20 geometries. Target: below one geometry. Steps: drop the dense tables (A), profile `Supports::new`, release build without debug assertions, then GPU if still needed | after A | partly, E66: 808 -> 200 - 270 ms at 10 000 atoms; still about 9 geometries |
| C | Network kernels, Coulomb loops, assembly, forces, fusions (`lmo_net.py`, `omm_net.cl`) | agent | done, E65: 3.1 - 4.7x per geometry against the old flow |
| C2 | Second-round kernels into the Rust engine; choose between overlapping kernels; drop the matrix gamma | agent | done, E67: 11.7 ms at 10 234 atoms, 2.4 - 3.4x against old; `flow=net`, not the default |
| B4 | Rebuild at 10 000 atoms from 160 ms to about one geometry: measure how much of the lists really changes, then incremental update or GPU | agent | done, E68: 156 -> 16.5 ms at 10 234 atoms; 11 - 19 % of a geometry on paths with 0.04 Å steps |
| D | Term lists and new kernels in the Rust engine, lists built from sparse rows; size ramp to 10 000 atoms; cost of a rebuild | agent | done, E66: 1.7 - 2.3x up to 10 234 atoms; `flow=terms`, not the default |
| E | Batches of molecules (section 5) | after D | open |
| F | Coulomb with cutoff | separate task | deferred |
| G | Shorter orbitals with a network trained for them | needs training | deferred |

**B2, result (E74).** The NaN of the stacks came from supports that were too old: they were renewed only when atoms had moved by the skin. With `gain=1e-3` the engine looks at every 2nd geometry whether an orbital wants an atom outside its support and then renews the supports. All stacks with intact bonds (406 - 10 005 atoms) then run to the end of their paths, up to 300 geometries. Cost: about 6 - 7 % of the device time of a geometry at 3000 - 10 000 atoms, 13 % at 400; ribbons unchanged. Force error against exact forces with it: 0.005 eV/Å at 0.02 Å steps, 0.015 at 0.04 Å (406 atoms). `settle=2` (E75) also settles the supports once after the cold start: ribbon 378 from 0.0065 to 0.0038 eV/Å, 4 - 5 % more blocks at 3000 - 10 000 atoms, 0.06 - 0.3 s once. It does not replace `gain`. Both off, decision of the user. Paths that squeeze bonds until the gap closes (`.x4`, L2.5, L3, 345.L2) still fail; do not use them as stability tests.
