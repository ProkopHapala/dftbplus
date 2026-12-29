# Bounding volumes for localized orbitals: broad phase and narrow phase

Design note of 2026-12-28. The idea is the user's (Prokop Hapala); the reflection, the proposed data layout and the plan are Claude's. Measured numbers are marked with their source (LABBOOK entry or log); everything else is a proposal and **not tested**.

Related: [`IDEAS.md`](IDEAS.md) M8 (slaved tails), M11 (confined spheres); [`Performance_Plan.md`](Performance_Plan.md) §6 (term lists, rebuild); [`LABBOOK.md`](LABBOOK.md) E66 - E71.

## 0. Big picture and state (2026-12-29, after the user's correction)

Read this section first. It says what the design is for, what has been tested, and what has not. Measurements are from LABBOOK E79 (free GPU) unless another entry is named.

### 0.1 The goal (user)

- **Make the lists orders of magnitude cheaper, in memory and in build time.** The lists are: which orbital groups touch, and which stored block of one meets which block of the other. Today they are computed from matrix elements and written out product by product.
- **It is not meant to make the products themselves cheaper or more accurate.** A design that keeps the cost and accuracy of the products and removes the lists is a success.
- **Priority (user, 2026-12-29): time first, measured separately per step and per rebuild.** A smaller memory footprint is useful but not essential, as long as the lists are built on the GPU and stay there. GPU-first and GPU-persistent: no list is built on, uploaded from or read back to the host on the path.
- **Why it matters:** the lists are rebuilt whenever atoms move by more than the margin. At geometry steps above 0.1 Å, as in relaxation, that is every few steps.

### 0.2 What the lists cost today (sparse lists, the engine before this note)

- **Memory:** 60 - 71 million written-out products at 10 234 atoms: 0.5 GB of indices, 842 MB of buffers with reserve. The orbitals and matrices they index take about 120 MB (section 2).
- **One rebuild costs 1 to 8 geometry steps.** Wall time, free GPU:

| system | one step [ms] | extra time of a step with a rebuild [ms] | rebuild in steps |
|---|---|---|---|
| ribbon, 378 atoms | 0.8 - 1.5 | 2.3 | 2 |
| stack, 406 atoms | 0.5 - 1.3 | 2.3 - 5.8 | 3 - 8 |
| ribbon, 3066 atoms | 4.4 - 7.1 | 4.2 - 8.2 | 0.6 - 1.2 |
| stack, 3248 atoms | 3.2 - 4.9 | 4.8 - 8.5 | 1 - 2.7 |
| ribbon, 10 234 atoms (E70, busy GPU, device time) | 14.7 | 12.7 | 0.9 |

- **How often, against the step size** (rebuilds in 69 geometries; share of the wall time spent in rebuilds):

| largest atomic step | ribbon 3066 | stack 3248 | stack 406 |
|---|---|---|---|
| 0.02 Å | 0 | 6 (18 %) | 1 (7 %) |
| 0.05 Å | 0 | 8 (19 %) | 2 (12 %) |
| 0.1 Å | 8 (5 - 10 %) | 15 (25 %) | 4 (12 %) |
| 0.2 Å | 15 (18 %) | 21 (22 %) | 7 (22 %) |

- **These counts are a lower bound.** The test paths oscillate around the start, so no atom ever leaves the margin of 0.4 Å; every rebuild above was asked for by the numeric test of the supports. In a relaxation atoms drift, and steps of 0.1 - 0.2 Å use up the margin in 2 - 4 steps. With a rebuild every 3 steps the lists would take a quarter of the time on large ribbons and more than half on stacks. **Estimate, not measured: there is no drifting test path yet.**
- **Where a rebuild goes** (10 234 atoms, 12.7 ms device, E70): numeric tests 5.3 ms, writing out the products 5.4 ms, geometry 1.7 ms, of which the search for touching groups is 0.1 ms. **84 % of a rebuild is spent on the two things this design removes.** (Agent's split, shared GPU. My own profile on 2026-12-29, [`Benchmark_Profile.md`](Benchmark_Profile.md) section 4: of 10.8 ms device time the index lists take 4.5 ms, the numeric choice of atoms 2.2 ms, the pairs with their tolerance test 1.9 ms; about 3 ms would remain. The host adds 4 ms of waits on top.)

### 0.3 What has been built and tested, and what has not

| part of the design | state | result |
|---|---|---|
| spheres or boxes find the touching groups | built | 0.1 ms at 10 234 atoms; 1.0 - 1.5 candidates per true pair on ribbons, 3 on stacks |
| compact groups, so that spheres are small | built (`near=8`) | largest radius 2685 -> 34 Å, no cost |
| atom lists from positions alone (all atoms in the sphere, margin 0.5 Å) | built (`fill=1 all_pairs=1 fill_margin=0.5`) | no numeric test left; **no rebuild at all on the test paths, at any step size** |
| **products without written-out lists** (reindex table per group; section 5.0, narrow phase B) | **not built** | - |
| **rebuild that writes no products** (plan step 3, gate: under 1 ms at 10 000 atoms) | **not built** | - |

- **So the primary goal is untested.** The sphere engine of E77/E78 still writes out every product. Its rebuild costs the same as before (11.2 against 11.7 ms at 10 234 atoms) and it needs more memory, not less (3.1 against 2.9 GB), because it stores the zeros inside the spheres and writes their products too.
- **What it does show:** geometric lists are stable and remove the rebuilds that the numeric test asks for. On the test paths that is all of them.
- **Total time today, sparse lists with rebuilds against sphere lists without** (61 geometries, wall ms): ribbon 3066 at 0.05 Å 269 / 377, at 0.1 Å 463 - 485 / 582, at 0.2 Å 529 / 585; stack 3248 at 0.1 Å 402 / 777; stack 406 at 0.2 Å 103 / 128. The gap closes with the step size (1.4x -> 1.1x on the ribbon) but spheres do not win while the products are written out.

### 0.4 What the design should give (projection, not measured)

- **Rebuild:** numeric tests and written-out products go; the geometric part remains: about 1.7 ms instead of 12.7 ms at 10 234 atoms. If the atom lists of the groups are kept and only the contacts are renewed: about 0.1 ms, 100 times less.
- **Memory of the lists:** one table per group (atom -> position of its block), 1 - 20 MB instead of 842 MB.
- **The one risk:** the written-out products were introduced because they made a step 1.7 - 2.3 times faster than kernels that search (E64, E66). Products through a table must keep that speed. **This is the experiment that decides the design, and it has not been run.**

### 0.5 What Claude got wrong

- **Wrong measure.** I judged the spheres by the time of the products and by the force error at 0.02 - 0.04 Å. The design does not aim at either.
- **Wrong step sizes.** At 0.02 Å rebuilds are rare and the lists look free; I wrote "the rebuild is not the main cost today" (section 2). At 0.1 - 0.2 Å it is 18 - 25 % of the time on paths that hide most rebuilds.
- **The accuracy differences I reported vanish at realistic steps.** Force error against exact forces [eV/Å rms, mean of 3 geometries], one learned step per geometry:

| largest atomic step | ribbon 378: sparse / spheres | stack 406: sparse / spheres |
|---|---|---|
| 0.02 Å | 0.0052 / 0.0036 | 0.0042 / 0.0038 |
| 0.05 Å | 0.0187 / 0.0183 | 0.0221 / 0.0223 |
| 0.1 Å | 0.077 / 0.077 | 0.121 / 0.122 |
| 0.2 Å | 0.091 / 0.091 | 0.201 / 0.203 |

- **From 0.05 Å on the list type changes the error by less than 3 %.** The error there is that of the learned step itself, 15 - 50 times larger than at 0.02 Å (largest component 0.3 eV/Å on the ribbon, 0.5 - 2.1 on the stack at 0.1 Å), although the engine already uses its more expensive step for such displacements. So the choice between list designs should be made on build time, memory and simplicity. The accuracy at large steps is a separate problem, of the kernel.
- **The night's agents were sent to stability and accuracy** (E72 - E78), not to plan steps 2 and 3 below, which are the ones that test the goal.

### 0.6 Next steps (proposal, replaces the order of section 6)

1. **Kernel test: products through a reindex table per group against the written-out products,** same lists, 378 to 10 234 atoms. Gate: not slower than 1.2x per geometry.
2. **Rebuild without written-out products in the Rust engine.** Gates: under 1 ms at 10 000 atoms; list memory under 20 MB.
3. **Benchmark on drifting paths with steps of 0.05, 0.1, 0.2 Å:** total time including rebuilds, memory, force error. Small steps only as a control.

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
- **Rebuilds are rare at small steps** (none in 60 - 100 geometries at 0.02 Å per step; 11 - 19 % of the time at 0.04 Å, E68). So the rebuild is not the main cost today. The memory and the complexity are. **(Corrected 2026-12-29: true only at small steps. At 0.1 - 0.2 Å rebuilds take 18 - 25 % of the time on oscillating paths and more on drifting ones; see section 0.2.)**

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

### 5.0 Two levels: what the user means, and what Claude added (correction of 2026-12-28, evening)

The first version of this note mixed two things. The user's picture is level 1. Sections 5.2 and 5.4 are level 2, an optional further step, and were not what the user asked for.

**Level 1, the user's picture: clusters as in an n-body code.**
- Every orbital (group) is a cluster with **its own list of atoms**, as today: only the atoms where it is non-zero, any shape, chosen as today. About 275 000 entries, 1 MB at 10 234 atoms. This list stays.
- The sphere (or box) only bounds that list. It answers **which clusters touch**: the list of pairs of groups (254 000 pairs, 2 MB), the neighbourhood of H C and S C, and when these must be renewed. All of that from centres and radii.
- Zeros inside the sphere are **not stored and not multiplied**. The products cost what they cost today. The objection "spheres cost 3x more on the stack" (section 3) does not apply: it holds only for level 2.
- The radius is only a bound. Too large a radius gives more candidate pairs to look at, not more products.
- **Consequence for the engine: separate two things that one rebuild does together today.** (a) Membership, which atoms belong to an orbital: changes rarely, needs numbers (residual), and can only grow inside the sphere. (b) Contacts, which clusters touch: change with the geometry, need no numbers, are cheap. Today every change of an atom's neighbours repeats both, with the residual passes, the tolerance test and the reads back to the host (8.0 of 16.5 ms).

**The one difference from an n-body code.** There the clusters are disjoint and the narrow phase tests distances between atoms of two clusters. Here the clusters share atoms (27 groups cover each atom), and the narrow phase for a touching pair is a **matching of two atom lists**: which stored block of g sits on the same atom as which block of h. The 60 million terms (0.48 GB, about 240 per pair of groups over the five lists) are this matching, written out. The spheres do not remove it. Three ways to treat it, to be compared by measurement:

| narrow phase | memory | kernels | rebuild |
|---|---|---|---|
| A. matching stored per pair, as today, but written by one work-item per touching pair (merge of two sorted atom lists) | 0.48 GB | as today (fastest known) | no global joins, no host reads |
| B. reindexing table per cluster (atom -> position), matching done in the kernel | about 1 - 20 MB | one lookup per block; the old kernels with lookups were 2x slower (E64), partly for other reasons | pairs only |
| C. matching stored as runs (first block of g, first block of h, length), atoms sorted along space so that shared atoms are consecutive | to be measured (run lengths) | as today, contiguous reads | as A |

Level 1 with narrow phase A is the smallest step and keeps today's kernels: only the rebuild changes. B and C then reduce the memory.

**Measured in the engine the same night (E70, cell route of the rebuild, 10 234 atoms):**
- **The search for touching groups is already negligible:** 0.10 ms with boxes, 0.12 ms with boxes and spheres, of a rebuild of 12.7 ms device time. Numeric tests take 5.3 ms, writing out the matching 5.4 ms, the other geometric steps 1.7 ms. So level 1 gains by doing the numeric part rarely, not by a faster search.
- **The sphere test gives 2.2x more pairs than the tolerance test keeps** (310 759 candidates with j >= g, 302 141 with spheres, about 140 600 kept). Whether the extra pairs may stay in the lists (more products) or need a numeric filter is open.
- **Option C is refuted as a way to save memory:** only two of the term lists have runs at all (6.2 terms per run); as runs the lists take 373 MB, the same as before. Sorting blocks along space makes the runs shorter.
- **Today's groups are not compact, and that has to be fixed first.** The grouping fills groups with leftover orbitals from anywhere: 57 of 4157 groups hold orbitals more than 50 Å apart (worst 2689 Å), and a quarter of the groups have centres more than 5 Å apart. Radius from home to the farthest atom: median 9.9 Å, 90 % below 26 Å, 99 % below 253 Å. With such groups a few bounding spheres cover the whole molecule. Single orbitals would need 73 % of the blocks of the groups (ribbons), 65 % (stacks).
- **Fill of the bounding sphere by today's supports:** 70 % on ribbons, 38 % on stacks.
- **Membership under today's rule changes by 3 - 6 % of the blocks per rebuild,** in most groups; a fixed sphere of 10 Å would change 1.1 - 1.8 %.

**First tests of level 1 in the engine (E72, E73; options `near=`, `members=`, `all_pairs=` of `lmo_bench`, all off by default; times taken on a GPU shared with another training):**
- **Compact groups cost nothing.** With `near=8` (an orbital joins a group only if it shares atoms and its centre is within 8 Å) the largest radius at 10 234 atoms falls from 2685 to 34 Å, the 99 % radius from 253 to 28.5 Å; groups 4157 -> 4251, pairs and terms within 1 %, forces differ by 0.0005 - 0.0014 eV/Å rms from the old grouping. Checked by me at 3066 atoms: lists equal to a full host rebuild at 6 of 6 rebuilds, largest radius 815 -> 32.5 Å. Recommended as the default; not switched yet.
- **Touching spheres against pairs kept by the tolerance test, with compact groups:** 1.45 - 1.49x on ribbons, 3.0x on stacks (own radius per group).
- **The tolerance test should stay.** Keeping every pair that shares an atom changes the forces by at most 0.0001 eV/Å, but gives 13 % more terms on ribbons and 50 % more on stacks, and a geometry gets 10 - 55 % slower.
- **Membership cannot simply be kept, with today's functional.** Renewing the atom lists only at every 2nd rebuild changes forces by 0.002 eV/Å rms (largest atom 0.15); every 4th or never gives NaN at 10 234 atoms after 39 geometries; on the stack of 3248 atoms one skipped renewal is enough for one group to run away (gain outside its support 0.006 -> 0.35 eV in 7 geometries).
- **And it would save little:** a rebuild without the choice of atoms takes 9.5 instead of 12.3 ms at 10 234 atoms, about 2 % of the total time on the 0.04 Å paths.

- **The same effect explains the old NaN of the stacks (E74).** On slow paths no atom moves by the skin, so the lists are never renewed; one pi orbital near the gap grows onto the next molecule (gain outside its list 7.5e-4 -> 2 eV in 22 geometries) and the iteration diverges. Renewing the lists when the measured gain exceeds 1e-3 eV (`gain=1e-3`, off by default) cures every tested path with intact bonds, 406 to 10 005 atoms, up to 300 geometries, with 3 - 11 extra rebuilds per 200 - 300 geometries. Reproduced by me at 406 atoms. Paths that squeeze bonds to 0.2 - 0.6 of their length still fail, from a different cause (gap of single molecules down to 0.02 eV).

**First tests of the confinement on frozen lists (E76; `confine=`, off by default; network not retrained):**
- **It does not stop the runaway.** 0.03 - 10 eV, radial or on a boundary layer: no setting survives on all stacks, from 1 eV on nearly all fail earlier than without it; `gain=1e-3` survives on all.
- **Reason: holes, not the edge.** The atoms the orbitals want lie mostly inside the sphere of the list (12 of 14 on one path), about one bond from an atom of the list, often on a neighbouring molecule. A potential at the outer edge does not act there. A list that is full inside its sphere would not have these holes; not tested.
- **Cost:** radial nearly nothing on the ribbon (0.0037 - 0.0043 eV/Å up to 1 eV, 0.0038 without); the boundary layer 2 - 16 times the error up to 0.3 eV, because it reaches atoms near the centre.
- **Open:** a network trained with the term; at 1 eV the present one diverges even with atoms that stand still.
- **Check of mine (28 base pairs, 812 atoms, 0.04 Å, seed 2, `settle=2 near=8`):** frozen lists fail at geometry 184; with `confine=0.3 width=1.5` at 145; with `gain=1e-3` all 307 geometries, largest gain 0.003 eV. Equal to the agent's table.

**Full spheres by geometry (E77; `fill=1 all_pairs=1`, off by default):**
- **Stable where sparse frozen lists run away:** every atom inside the sphere of the group, no numeric choice, no `gain`: all 7 stack paths (406 - 10 005 atoms; 6 of them kill sparse frozen lists) survive, largest gain outside 1e-4 eV. Condition: the pairs of groups come from geometry too (or a pair tolerance of 3e-6); with the usual 3e-4 the run is dead within 13 geometries. Spheres of 0.8 x the radius are too small.
- **Error and price:** ribbon 0.0028 against 0.0038 eV/Å for 1.2 - 1.4x the device time; stacks the same error for 2.2 - 2.8x, or 1.7 - 1.9x with only the fragments the orbital touches and tolerance 3e-6. A rebuild costs about the same as with sparse lists.
- **Use:** ribbons yes; stacks sparse lists + `gain`, full spheres as robust fallback. Open: atoms that cross the sharp surface at a rebuild cost accuracy (0.0049 -> 0.0062 with a rebuild every 10 geometries); a margin or softer edge.
- **Solved by a margin (E78; `fill_margin=0.5`):** atoms enter at R and leave 0.5 Å later. The error returns to 0.0049, atoms that leave carry at most 1e-5 of weight instead of 1.6e-3, no measurable price. The radial confinement adds nothing to that and harms at 1 eV.
- **Setting for full spheres (E78):** margin 0.5 Å, no confinement, own radii (classes cost 30 - 50 % more terms); factor 1.0, or 0.9 for 10 - 20 % less time (ribbon 0.0034 instead of 0.0028 eV/Å, stacks unchanged).

**Reading (Claude), corrected after E76 and the trainings of the same night.**
- **My expectation was wrong:** I wrote that the confinement potential would remove the push against a fixed atom list. Without retraining it does not (E76). The orbitals do not leak through the outer edge of the list; they want atoms in holes inside its sphere. A wall at the edge cannot act on that.
- **So the two halves of the idea separate.** The bounding box or sphere works as the broad phase (boxes: 1.00 - 1.19 candidates per true pair, candidate list with 1 Å margin never renewed in 149 geometries). Freezing a SPARSE list inside it does not work; the list must follow the gain (`gain=1e-3`, E74), which costs 2 - 11 extra rebuilds per 300 geometries.
- **A list that is full inside its sphere has no holes, and it is stable (E77).** That is the user's original picture of orbitals as spheres. With all atoms within the group's radius in the list and all pairs that share an atom in the pair list (`fill=1 all_pairs=1`), every stack path that fails with frozen sparse lists survives without any gain test, 406 to 10 005 atoms, and the gain outside the lists stays near 1e-4 eV (0.002 with sparse lists and the gain test). Both parts are needed: with the tolerance test on pairs, full lists fail within 13 geometries.
- **Its price is smaller than I estimated from the fill:** device time per geometry 1.2 - 1.4x on ribbons, 2.2 - 2.8x on stacks, 1.7 - 1.9x on stacks when the sphere is restricted to molecules the orbital already touches. On the ribbon the force error falls by a quarter to a third (378 atoms, 0.02 Å: 0.0038 -> 0.0028 on the agent's path, 0.0061 -> 0.0042 on mine); on the stack it equals sparse lists with the gain test.
- **Check of mine:** 812 atoms seed 2, 0.04 Å, `settle=2 near=8 fill=1 all_pairs=1`: all 307 geometries, largest gain 7.4e-5 eV. Ribbon 378 on my path, mean rms over three geometries: no settle 0.0090, settle 0.0061, full spheres 0.0042 eV/Å, blocks of C 9941 -> 12 640.
- **Weak point, open:** atoms that cross the sharp surface at a rebuild cost accuracy (stack 406 at 0.02 Å with a rebuild forced every 10 geometries: 0.0049 -> 0.0062). This is where the radial confinement and a margin between entering and leaving belong; the confinement helped a little (0.0057 at 0.3 eV), the margin is not tested. The radius still comes from one numeric choice after the cold start.
- **Still open:** a network trained with the confinement term.
- **Slaved tails (M8) do not open the other lever either:** trained, a core of 1e-4 with tail matches the long step at 0.83 (ribbon) and 0.99 (stack) of its terms (E69 part 3).
- **What level 1 gives in the engine, in the end:** compact groups (`near=8`), boxes for the candidates, stable stacks through the gain test, and more accurate supports after the cold start (`settle`). No large gain in time per geometry. The remaining large item is memory (narrow phase B). **(Corrected 2026-12-29: narrow phase B and a rebuild without written-out products are not a remainder, they are the goal of the design, and they are untested; see section 0.)**

**Level 2 (Claude's addition, sections 5.2 and 5.4):** make the matching itself implicit by storing every atom of the volume in a regular order. Removes the lists completely, but stores and multiplies zeros, so it needs tight volumes. Only worth trying after level 1, and only where the volumes are well filled (ribbons, crystals).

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

## 8. Products without written-out lists, and less memory traffic (analysis of 2026-12-29, Claude; nothing here is measured unless a source is named)

This section is the specification of the kernel test (section 0.6, step 1) and of the engine that follows if it passes.

### 8.1 Where the bytes go today (10 234 atoms, sparse lists, section 2 and Performance_Plan section 6)

- **85 % of a geometry is orbital products** (9.7 of 11.4 ms device), and they are limited by loading blocks, not by arithmetic: 3.8e9 multiply-adds per geometry would take about 2 ms at 10 % of the card's peak.
- **Every product is a contraction of two rows:** out = Σ over shared keys of (block of row 1) x (block of row 2). Per group: 66 blocks of C, 124 of H C, 61 partner groups; per atom: 30 neighbours in H, 27 groups with a block of C on it, about 50 with a block of H C.
- **The written-out lists are 0.5 GB of indices but only about a tenth of the traffic.** One geometry reads 60 million terms (0.5 GB) and 120 million blocks (7.7 GB). The terms of one output are consecutive, so one of the two blocks comes from a row of 4 - 8 kB that stays in the cache; the other is fetched from memory, 3.8 GB per geometry. Measured on this card (E64): 2.2 TB/s from the cache, 0.40 TB/s for scattered blocks of 64 B out of 16 MB, 0.22 TB/s out of 256 MB.
- **So removing the lists does not by itself make a step faster.** It removes memory and rebuild time (section 0). A faster step needs fewer bytes fetched per product.

### 8.2 Products with implicit matching (replaces the term lists)

Every product kernel gets the same shape, "owner row x streamed row":

```
work-group: one owner row o (its keys, its blocks, its reindex table: 0.5 - 8 kB, read many times, stays in the cache)
work-item or lanes: one output j of the owner = one other row s(o, j), streamed once:
    for k in row s:                              # keys and blocks contiguous in memory
        p = table_o[key_s[k]]                    # position of that key in the owner row, or the zero block
        out_j += block_o[p] (x) block_s[k]
    write out_j once
```

| product | owner row (cached) | streamed row | output |
|---|---|---|---|
| projection CᵀY (A, R; Y = H C, S C) | C of group g, by atom | Y of partner h, by atom | pair (g, h) |
| H C, S C | C of group g, by atom | H of atom a, by neighbour | block (g, a) |
| C K, C R (right-multiplication) | K of group g, by partner | blocks of all groups on atom a (C stored by atom) | block (g, a) |
| pair product R A | R of group g, by partner | A of partner h | pair (g, h) |
| density | C on atom a, by group | C on neighbour b, by group | block (a, b) |

- **Index data is the sparse structure itself:** row starts and keys of C by group and by atom, of H C, of H, of the pairs (4 B per block, about 8 MB at 10 234 atoms), plus one reindex table per row.
- **Reindex table:** per row a small open table key -> position, twice the row length, u16: 1 - 8 MB in total, written by one work-item per row at a rebuild. Zero-memory alternative to measure: binary search in the sorted keys of the owner row.
- **Stored zeros make it branch-free.** With lists that are full inside their sphere most streamed keys hit; a miss maps to a zero block instead of a branch. With sparse lists the miss rate is about 60 % (47 of 124), and the kernel should fetch only the hits.
- **One owner per output, inputs gathered, no atomics:** as the engine rules demand.
- **What it costs against the term lists:** one table read per streamed entry (cached), and streamed entries that miss. What it saves: 8 B of list per product, and the list itself.

### 8.3 Less traffic: tiles of neighbouring groups (the user's point about compact supports)

- **The fetched block serves one product today.** If m neighbouring groups are owners in the same work-group, each streamed block serves m products: the bytes fetched per product fall by m.
- **This needs neighbouring groups to have the same atoms, which is what spheres guarantee.** Groups with centres close together and equal radii have nearly the same atom list and the same partners. Then the tile keeps ONE key list and ONE reindex table, and its blocks are 4 x 4m: zeros where a member is absent. With numerically chosen sparse lists neighbours differ irregularly and the union fills with zeros.
- **Same idea for the streamed side:** rows of a tile of partners stored interleaved are read once by the m work-items that own its members.
- **Price:** the union of the atom lists is larger than each list; products grow with its square. To be measured: union size against tile size for sparse and for sphere lists. The engine already clusters groups in fours along a bisection of space for one kernel (`Order` in `lmo_lists.rs`), and that kernel is the only one where a local copy paid off (E64).
- **Further levers, not in the first test:** blocks in half precision (half the bytes, accuracy unknown); fusing kernels that stream the same rows.

### 8.4 Harness: structures with fixed places, rebuilt without the host

- **Capacities fixed at setup.** With geometric lists the length of a row follows from its radius and the density. Every row gets a fixed place (count at setup plus reserve); a rebuild writes into it. No count pass, no prefix sum, no read back to the host, no allocation. Overflow raises a flag that the host reads with the forces; then the engine fails with the numbers (explicit rebuild of the engine, as for the neighbour capacity today).
- **A rebuild is then:** cells (exists), atoms of each sphere into its row, neighbours of the row (H C pattern), partners by sphere overlap, the by-atom mirror of C, reindex tables. All per-row work-items. Target: under 1 ms at 10 000 atoms, so that it can run whenever an atom crosses a margin, or every geometry.
- **Sparse lists can use the same kernels** (the table does not care how the row was chosen); only the choice of atoms keeps its numeric test.

### 8.5 Test (kernel lab inside `lmo_bench`, engine untouched)

On the live buffers of the engine at one geometry, the same product by the engine's term-list kernel and by the new kernel; outputs compared; device time from events.

| question | variants | gate |
|---|---|---|
| Q1: do products without written-out lists keep the speed? | implicit matching, m = 1; hash table and binary search; stream all or fetch hits only | at most 1.2x the term-list kernel at 3066 and 10 234 atoms |
| Q2: do tiles reduce the time? | m = 2, 4 on the owner side | faster than m = 1; report union size |
| both | sparse lists and sphere lists, ribbon and stack | - |

Order: projection first (clearest case), then right-multiplication (largest part, needs C by atom), then H C.

### 8.6 Three ways to say which blocks meet (user's proposal of 2026-12-29 and a merge)

All three take the atoms of a group and the touching pairs from geometry. They differ in how a pair of groups knows its shared atoms. Numbers for 10 234 atoms, sparse lists (254 000 pairs, about 47 shared atoms per pair and product); sizes and rebuild times of B and C are estimates.

| | A. list per pair, local numbers (user) | B. table per group (section 8.2) | C. two bitmasks per pair (merge) |
|---|---|---|---|
| what is stored | for pair (i, j): the shared atoms as pairs (place in i, place in j), 1 - 2 B each | per group: atom -> place of its block | per pair: one bit per entry of row i and of row j; the k-th set bit of one meets the k-th of the other |
| why it works | - | - | both rows are sorted by atom, so the matching runs in the same order in both |
| index memory | 120 - 240 MB (2 - 4 B per term instead of 8) | 10 - 15 MB | about 30 MB (24 B per pair and product) |
| work in the kernel per product | none: hits only, as today | one table read per streamed entry; misses are read too | bit scan in registers; hits only |
| work at a rebuild | one merge per pair, writes every shared atom | one small table per group | one merge per pair, writes 24 B of fixed size |
| size known in advance | no (needs counting, or a bound per pair) | yes | yes (from the row lengths) |
| risk | still large; rebuild still writes every term | kernel slower through lookups and misses | bit scans must be spread over the lanes of a warp |

- **A is today's structure made geometric and compact.** It keeps the fastest known kernel and removes the numeric tests of a rebuild (5.3 of 12.7 ms), but the lists stay within a factor 2 - 4 of today's and are still written term by term.
- **B has the least memory and the cheapest rebuild, and moves work into every step.**
- **C keeps the kernel of A and comes within a factor 2 - 3 of the memory of B.** The same form fits every product, because each is a contraction of two sorted rows (H C: neighbours of an atom and atoms of a group; C K: groups on an atom and partners of a group).
- **Tiles (section 8.3) combine with all three.**
- **Test:** A, B and C are variants of the same lab (E80), on the projection first. Each is timed twice: the product per step, and the build of its index data per rebuild, by kernels on the GPU with persistent buffers of fixed capacity. The engine's present cost of writing the same term lists is the baseline of the second table.
- **Result for the projection (E80; agent's table, two rows repeated by me).** Time relative to the engine's kernel, ribbon 10 234 atoms, sparse lists / spheres:

| | per step | build of the index per rebuild | index memory [MB] |
|---|---|---|---|
| engine today | 1 | 1 (0.54 / 0.78 ms) | 66 / 99 |
| engine's lists, lanes of a warp interleaved (control) | 0.81 / not run | 1 | 66 / 99 |
| A. list per pair, local numbers | 0.77 / 0.74 | 0.66 / 0.68 | 20 / 30 |
| B. table per group | 0.98 / 0.95 | 0.32 / 0.26 | 15 / 17 |
| B with tiles of 4 groups | 0.80 / 0.83 | not built | 6 / 7 |
| C. two bitmasks per pair | 0.79 / 0.78 | 0.48 / 0.47 | 10 / 16 |

- **Per step all designs hold today's speed.** A and C are about 20 % faster, but the engine's own lists get nearly all of that from a different order of the lanes; the format of the index is worth a few percent.
- **Tiles fetch 2.6 times fewer bytes and are not faster than A and C.** So the amount of memory traffic is not what limits this product (section 8.3 expected that it is).
- **Per rebuild B is cheapest (3 - 4x), C second (2x), A third (1.5x).** B's tables are per row and serve every product; A and C need an index per product.
- **None of this is an order of magnitude,** because the lists are 42 - 66 % of a rebuild and part of every build is a fixed cost.
- **In the engine (E81, 3066 atoms):** all three designs and the reordered lanes are options of the engine for the projections and the shift product (a fifth of a step). Those kernels get 18 - 19 % faster, the whole step 4 %, a rebuild 3 - 8 % (3.87 -> 3.67 - 3.76 ms device), the index data 81 -> 10 - 62 MB. The designs work; the large part of a rebuild is elsewhere: lists of the other products, list of the residual, pair search, numeric tests, waits for the host.
- **Where the engine stands on this already:** on a path the lists are built on the GPU and never leave it (transfers 0.2 of 12.7 ms of a rebuild at 10 234 atoms, E70). What remains on the host: three waits for sizes per rebuild, the sorting of atoms into cells (0.06 ms at 3066 atoms), and all list building of the cold start (0.28 s for 7 builds at 3066 atoms, once per system).
