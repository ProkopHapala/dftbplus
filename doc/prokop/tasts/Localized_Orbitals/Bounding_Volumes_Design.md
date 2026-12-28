# Bounding volumes for localized orbitals: broad phase and narrow phase

Design note of 2026-12-28. The idea is the user's (Prokop Hapala); the reflection, the proposed data layout and the plan are Claude's. Measured numbers are marked with their source (LABBOOK entry or log); everything else is a proposal and **not tested**.

Related: [`IDEAS.md`](IDEAS.md) M8 (slaved tails), M11 (confined spheres); [`Performance_Plan.md`](Performance_Plan.md) §6 (term lists, rebuild); [`LABBOOK.md`](LABBOOK.md) E66 - E71.

## 1. The idea

Treat the lists of the localized-orbital engine like collision detection:

- **Every orbital (or group of four) has a bounding volume:** a centre that moves with the orbital and a radius, or an axis-aligned box. A radial confinement potential in the functional keeps the orbital inside it. The volume is a **guarantee**: outside it the orbital is exactly zero.
- **Broad phase:** two orbitals can interact only if their volumes come closer than the range of H and S. This is a test of two centres and two radii. No matrix element, no residual, no tolerance.
- **Narrow phase:** inside the volume the orbital may still be zero on many atoms (on a neighbouring molecule, for example). That is allowed. The volume does not say where the orbital is, only where it certainly is not.
- **Radius per orbital:** frontier and pi orbitals need a large volume, deep sigma orbitals a small one. One radius for all is wrong (measured, section 3).
- **Compact shapes overlap less:** straws in a haystack are more entangled than stones on a heap. The confinement should push orbitals towards compact shapes.

The motivation is the index structure, not only the accuracy per atom: with guaranteed volumes the lists of "who overlaps whom" need not be computed from the matrices and need not be stored as hundreds of megabytes of indices, and they can be rebuilt on the GPU from the geometry alone.

## 2. What it would replace (measured, engine of 2026-12-28)

Ribbon of 10 234 atoms, flow `net`, log `debug/omm_local/big/logs/net_ribbon_10234.txt` and E67, E68.

| quantity | value |
|---|---|
| groups of four orbitals | 4157 |
| blocks of C (4x4 f32) | 274 801 = 17.6 MB |
| blocks of H C, and of S C | 516 505 each = 33 MB each |
| blocks of H, and of S | 306 238 each = 19.6 MB each |
| pairs of groups | 253 729 (61 per group) |
| terms in all term lists (one 4x4 block product each) | 59.8 million = 0.48 GB at 8 B |
| the five term-list buffers with their 25 % reserve | 842 MB |
| all GPU buffers / GPU memory of the process | 2659 MB / 3000 MiB |
| one geometry | 11.7 ms |
| one rebuild of lists and supports on the GPU | 16.5 ms (1.4 geometries), 20 reads back to the host |
| list building on the host in the cold start | about 0.5 s per build |

- **The index lists are several times larger than the matrices they index.** C, H C, S C, H and S together are about 120 MB; the term lists are 0.48 GB.
- **Each geometry reads the 0.48 GB of terms once from memory**, while the 7.7 GB of block reads (59.8 million terms x 2 blocks x 64 B) go to a working set of only about 120 MB.
- **Where a rebuild spends its time** (profile of one rebuild, ms): joining and packing lists 3.8, tolerance test of the pairs of groups 2.5, residual passes for the numeric choice of supports 3.3, reads back to the host 2.2, transposed tables 1.2, neighbour search 0.6, rest 2.9. The residual passes, the tolerance test and the reads back to the host (8.0 ms together) exist only because supports and pairs are chosen from numbers, not from geometry.
- **Rebuilds are rare at small steps** (none in 60 - 100 geometries at 0.02 Å per step; 11 - 19 % of the time at 0.04 Å, E68). So the rebuild is not the main cost today. The memory and the complexity are.

## 3. Measurements on spheres (E69, E71; static, no training)

Method: `scripts/LBO_ML/slaved_tail_test.py`, one geometry per system, exact localized start orbitals. Row **b** is the optimum of the energy functional inside the given support, iterated; it uses **no network**, so its error is the error of the cut itself. Row **tail** adds the computed tail with feedback on the core (M8), with today's network, which was not trained for this. Force error rms in eV/Å against exact diagonalization. Cost = number of list terms relative to today's long support (core / core + tail + feedback), counting every atom of the volume as a stored block.

### Ribbon 6x24, 378 atoms

Orbital energies e = cᵀHc have a gap between -10.8 and -8.2 eV. The 140 orbitals above it are exactly the pi orbitals and exactly the widest ones.

| support | atoms, frontier / deep | cost | b | tail |
|---|---|---|---|---|
| one sphere 5 Å | 26 / 26 | 0.26 / 0.47 | 0.560 | 0.183 |
| one sphere 6 Å | 34 / 34 | 0.35 / 0.57 | 0.343 | 0.137 |
| spheres 8 Å frontier, 4 Å deep | 62 / 24 | 0.33 / 0.52 | 0.119 | 0.058 |
| spheres 9 / 4.5 Å | 69 / 28 | 0.40 / 0.57 | 0.086 | 0.045 |
| spheres 10 / 5 Å | 76 / 35 | 0.49 / 0.62 | 0.073 | 0.035 |
| own radius per orbital: bounding sphere of today's rule at 3e-3 | 30 on average | 0.31 / 0.51 | 0.090 | 0.042 |
| own radius: bounding sphere at 1e-3 | 41 on average | 0.45 / 0.64 | 0.037 | 0.019 |
| today's rule (amplitude and energy), 3e-3 | 41 / 20 | 0.26 / 0.50 | 0.153 | 0.063 |
| today's rule, 1e-3 | 57 / 23 | 0.35 / 0.60 | 0.067 | 0.030 |

- **One radius for all was the cause of the bad first result.** Two guessed radii are 2.9x better than one at the same cost (0.119 against 0.343).
- **With a radius per orbital, spheres are as good as today's supports at equal cost,** with and without the tail (0.090 / 0.042 at cost 0.31 / 0.51 against 0.153 / 0.063 at 0.26 / 0.50).
- With one radius, the long orbitals lose 17.5 meV per orbital at 6 Å and the compact ones 0.20 meV; with today's rule both lose 1.4 meV. Compact orbitals are **better off** in spheres.
- Guessed frontier radii of 8 - 10 Å are below the median extent of those orbitals at 1e-3 (11 Å); 11 - 12 Å is the next guess.

### Stack of molecules, 203 atoms

| support | atoms per group | cost | b | tail |
|---|---|---|---|---|
| one sphere 5 Å | 37 | 1.41 / 1.58 | 0.0149 | 0.0022 |
| one sphere 6 Å | 52 | 2.05 / 2.11 | 0.0011 | 0.0005 |
| spheres 8 / 4 Å | 58 | 2.45 / 2.63 | 0.0020 | 0.0003 |
| today's rule 3e-3 | 12 | 0.50 / 0.93 | 0.069 | 0.0059 |
| today's rule 1e-3 | 13 | 0.55 / 0.92 | 0.039 | 0.0031 |

- **Energy does not predict width here:** only 33 of the 119 highest orbitals are among the widest, and all are short (9 - 10 atoms).
- **A sphere holds three times more atoms than the orbital uses,** because it takes in the neighbouring molecules. If all of them are stored and multiplied, the products cost more than today's long support. This is the case the user means by "inside we can still have zeros".

### Other measurements

- **Shapes of today's supports, ribbon of 3066 atoms (my measurement):** 66 atoms per group (29 - 144), 27 groups per atom, 69 partners per group; a quarter of the groups have an aspect ratio above 3.7 and reach 18 - 25 Å from their centre.
- **What compactness alone would give at equal size:** main products -6 %, products between pairs of groups -40 %, partners 69 -> 54. Size matters for the main products (they go with the square of the number of groups that cover an atom); shape matters for the number of pairs.
- **Silicon nanocrystal, 136 atoms:** all orbital energies within 0.6 eV, radii at 1e-3 of 6.4 - 6.8 Å for nearly all orbitals. One radius looks natural there. Errors in spheres not measured yet.
- **Limits of these numbers:** one geometry per system, at most 80 iterations, no dynamics, network not trained for confined orbitals. The radius-per-orbital rows read the radius off the exact orbitals.

## 4. Reflection (Claude)

**What I got wrong.** I tested spheres as a rule for choosing the support and reported them by accuracy per stored atom ("3.4 - 5x worse", "costs more"). That missed the point twice:

1. I used one radius for all orbitals and so threw away the rule the engine already has (wide frontier orbitals, short deep ones). With a radius per orbital the loss is gone on the ribbon.
2. The main value of a bounding volume is that it makes the lists **implicit**. Today's design, including my GPU rebuild of E68, decides supports and pairs from residuals and overlap estimates and then spells out 60 million products. That is why the index lists are larger than the data and why a rebuild needs 20 round trips to the host. I optimized that route instead of questioning it.

**What still has to be faced.** These points decide whether the design wins; none is settled by argument.

- **A broad phase alone removes the pair search, not the term lists.** The products over shared atoms still need to know which stored block of one orbital meets which block of the other. Either this is spelled out (today), or the storage inside the volume is regular enough that the position of an atom follows from arithmetic. Section 5 proposes the second.
- **Regular storage means stored zeros are multiplied.** The main products cost with the square of the coverage, so a volume that holds 3x more atoms than the orbital uses costs up to 9x more there. The volume must therefore be tight: radius per orbital (ribbon: no loss measured), and on molecular systems a further cheap restriction (own molecule, or bond distance), otherwise the stack result applies.
- **Lookups against lists.** The term lists made the kernels 2x faster than the old kernels with searches and branches (E64). Implicit indexing brings a small lookup back (a table of about 30 entries per group). It also makes the access contiguous and removes 0.48 GB of reads per geometry. Which effect wins is unknown; it must be measured in the kernel lab before the engine is changed.
- **Accuracy in dynamics is untested.** Confinement changes the functional; the network must be retrained; atoms crossing the boundary must not cause force jumps (the confinement makes the weight vanish at the boundary; to be measured).

**What I expect (judgement, not measurement).** The term-list buffers (842 of 2659 MB at 10 234 atoms) go, and with them other index tables that I have not counted; from the term lists alone the same 24 GB card would hold about 130 000 atoms instead of about 80 000. A rebuild becomes a broad phase of well under a millisecond at 10 000 atoms with no host round trip, cheap enough to run every geometry, so the slack test and the rebuild logic disappear. The cold start loses its 0.5 s of host list building. The time per geometry may go either way by some tens of percent.

## 5. Proposed design

### 5.1 Bounding volume and confinement

- **Per orbital:** centre `c` (weight centroid of the orbital, moved only at a rebuild) and radius `R` from a small set of classes, for example 4, 6, 8, 11 Å.
- **Radius from the orbital's own spread,** not from its energy: energy works on ribbons and fails on stacks (section 3). Chosen once after the cold start; changed only when the confinement energy of the orbital exceeds a threshold.
- **Confinement in the functional:** `E_conf = λ Σ_a w_a f(|x_a - c|)`, `w_a` the weight of the orbital on atom a, `f = 0` below `R0 = R - 1.5 Å`, rising smoothly to the wall at `R`. It only raises the energy inside a fixed list; its purpose is that atoms entering or leaving the volume carry no weight, so the lists can change without a jump.
- **Groups:** four orbitals with near centres and the same radius class. The group's volume is the sphere around the mean centre with radius `R` + largest offset.
- **Molecular systems:** volume = sphere AND atoms of the same bonded component (or within k bonds). The component number is static. To be tested on the stack.

### 5.2 Storage: row intervals in raster order

- **Atoms are sorted in raster order of the cells** (cell z, cell y, cell x, then x inside the cell row), cell edge about the range of H and S or half of it. Every row of cells along x is then one contiguous range of atom numbers.
- **The support of a group is a set of row intervals:** for each row of cells that its sphere crosses, the first and last atom inside the sphere. A sphere of 6 Å with rows of 3.4 Å crosses about 16 rows.
- **Blocks are stored row after row.** The position of atom `a` in group `g` is `start[g][row(a)] + a - first[g][row(a)]`: one read of a small table (about 30 entries per group, 1 MB for 4157 groups) and arithmetic.
- **Capacities are fixed by the radius class** (largest number of atoms a sphere of that radius can hold), so no sizes are read back to the host.

### 5.3 Broad phase (GPU, every geometry or with a skin)

```
sort atoms into cells (counting sort; cell edge = r_HS)          # host today, GPU later
for each group g, in parallel:                                    # one work-item per group
    rows[g]  = for each row of cells crossed by sphere(c_g, R_g): (first atom, last atom) inside
    start[g] = prefix sum of the row lengths                       # inside the work-item, <= 32 rows
    pairs[g] = groups h in the cells around g with |c_g - c_h| < R_g + R_h + r_HS    # fixed capacity
```

No matrix element is used. The pair list is a superset of the true one. A skin on `R` keeps the lists valid for several geometries if wanted.

### 5.4 Narrow phase: products without term lists

For an output block that belongs to the pair (g, h), the shared atoms are, row by row, the overlap of two intervals of atom numbers:

```
for each row r of g that h also has:                 # a few rows per pair
    a0 = max(first[g][r], first[h][r]);  a1 = min(last[g][r], last[h][r])
    for a in a0 .. a1:                                # contiguous in both operands
        out += block_g[start[g][r] + a - first[g][r]] * block_h[start[h][r] + a - first[h][r]]
```

- The output owner gathers its inputs, as the engine rules demand. No scatter, no global atomics.
- H C and S C: for the output block (g, a), loop over the neighbours b of a (list of H), position of b in g from the row table; outside the interval the block is zero.
- Zeros inside the volume are multiplied. They are the price of having no lists.

### 5.5 Tails

The slaved tail of M8 lives on the shell between `R` and `R + r_shell`: a second sphere around the same centre, with the same machinery.

## 6. Plan and checks

| step | what | check | gate |
|---|---|---|---|
| 1 (night of 12-28, running) | train one kernel for core update + tail on spheres with a radius per orbital; error against cost while the radius rule is varied, on ribbon, stack and Si nanocrystal | 150 geometries, 16 paths, failures counted; one table error / cost | spheres within 1.3x of today's supports at equal cost on all three, or a cheap restriction that gets there |
| 2 | kernel lab (Python OpenCL, as E64): the four product kernels with row intervals and no term lists against the term-list kernels, same supports, 378 / 762 / 3066 atoms | forces equal to 1e-4 eV/Å; device time per kernel | not slower than 1.2x; otherwise keep term lists and use the volumes only for the rebuild |
| 3 | geometric rebuild in Rust on the GPU: cells, row tables, pairs by spheres, fixed capacities, no host read | list is a superset of today's; forces equal to today's flow; time of a rebuild at 762 - 10 234 atoms | rebuild under 1 ms at 10 000 atoms |
| 4 | confinement and moving centres in the functional and in the network; retrain | force jumps when atoms cross the boundary; energy drift over 150+ geometries | as accurate as today's long step at lower cost |
| 5 | scaling to 30 000 - 100 000 atoms, plots of time and memory | as `plot_scaling.py` | - |

Fallback that keeps most of the gain if step 2 fails: geometric supports and pairs (no residual pass, no tolerance test, no host reads), but term lists written by the GPU from the row intervals as runs (first block a, first block b, length) instead of single terms.

## 7. Open questions

- Is one radius rule good on ribbons, stacks and silicon? (Step 1.)
- How much weight sits at the wall once the confinement is on, and what `λ` is needed?
- Does the lookup of the row table cost more than the term list saved? (Step 2.)
- Boxes or spheres for the volume: boxes make the intersection a box and the rows trivial, spheres hold about half as many atoms. Rows inside a sphere, as proposed, should give both.
- Cells in periodic systems, and very anisotropic systems (ribbons in a large empty box): number of rows per group must stay bounded.
