# Localized-orbital engine: what a step and a list rebuild cost, and how that is measured

Profile of 2026-12-29 (Claude, own runs). Engine as of LABBOOK E78, flow `net`, RTX 3090, release build, binary saved before the kernel lab of E80 was started. All numbers here were measured by me unless a source is named.

Purpose: one place that says what the benchmark numbers of this project mean, what they include, and where they can mislead. Related: [`Performance_Plan.md`](Performance_Plan.md) section 1 (measurement rules), [`Bounding_Volumes_Design.md`](Bounding_Volumes_Design.md) section 0 (what the lists cost and why that matters).

## 1. The three costs, never mixed

| cost | what it is | how often |
|---|---|---|
| **step** | one call `forces_at(x)`: move to the geometry, one learned electronic step, forces | every geometry |
| **rebuild** | new atom lists of the orbitals, new pairs of orbital groups, new index lists for the product kernels | when an atom leaves the margin (0.4 Å), or when the numeric test of the atom lists asks for it |
| **setup** | OpenCL context, tables, kernels, cold start of the orbitals with 7 list builds on the host | once per system (0.7 s at 3066 atoms) |

**Everything in a step and in a rebuild is production code.** Nothing is written to a file and no list travels between CPU and GPU. "Writing the lists" below means: a GPU kernel fills a GPU buffer that other GPU kernels read at every step.

## 2. Two clocks

- **Wall time** of the whole call, queue without profiling: what a user pays. Only the whole call is meaningful: the queue is asynchronous, so a wall time taken around one phase inside a call measures the launching, not the work.
- **Device time** from OpenCL events (queue with profiling): time each kernel was executing. It tells where the time goes, but it omits waits of the GPU for the host, and the profiling queue itself costs about 1 - 4 % (3066 atoms: wall 4.43 ms with events, 4.26 - 4.39 without).
- **Wall minus device** is what the host adds: launches, waits for numbers read back, host-side work.

## 3. A step, by purpose (device time, ms)

Steps of 0.02 Å, 15 - 20 geometries of the second half of a path. "Sparse" = atom lists chosen numerically, with the test of the lists switched on (`near=8 settle=2 gain=1e-3`). "Spheres" = every atom inside the sphere of the group (`fill=1 all_pairs=1 fill_margin=0.5`).

| | ribbon 3066, sparse | ribbon 3066, spheres | stack 3248, sparse | stack 3248, spheres | ribbon 10 234, sparse | ribbon 10 234, spheres |
|---|---|---|---|---|---|---|
| wall, whole step | 4.26 | 6.43 | 3.09 | 8.52 | 15.9 | 20.6 |
| device, all kernels | 4.17 | 5.71 | 2.73 | 7.78 | 15.0 | 20.2 |
| projection Cᵀ(H C), Cᵀ(S C) | 0.87 | 1.57 | 0.44 | 1.46 | 2.71 | 4.54 |
| products of pair matrices | 0.41 | 0.91 | 0.17 | 1.86 | 1.62 | 3.76 |
| H C and S C | 0.49 | 0.51 | 0.66 | 1.58 | 1.84 | 1.92 |
| C x small matrix, residual, update of C | 1.28 | 2.00 | 0.64 | 2.01 | 4.96 | 7.00 |
| density | 0.15 | 0.18 | 0.14 | 0.25 | 0.45 | 0.55 |
| test of the atom lists (gain) | 0.26 | - | not listed | - | not listed | - |
| start of the geometry (turn, extrapolate) | 0.15 | 0.20 | 0.06 | 0.18 | 0.49 | 0.67 |
| network | 0.13 | 0.15 | 0.14 | 0.17 | 0.35 | 0.41 |
| Coulomb | 0.10 | 0.10 | 0.10 | 0.10 | 0.60 | 0.61 |
| H0, S, forces, charges, transfers | 0.11 | 0.10 | 0.12 | 0.13 | 0.23 | 0.23 |
| terms in the index lists [millions] | 19.6 | 30.6 | 10.7 | 36.8 | 64.6 | 101.8 |
| GPU buffers [MB] | 865 | 937 | 482 | 925 | 2865 | 3114 |

- **The five product rows are 87 % of the listed device time at 10 234 atoms.** Network, Coulomb, forces and assembly together are under 10 %.
- **Spheres cost 1.3 - 1.4x per step on ribbons and 2.8x on the stack,** in proportion to their terms.
- **Transfers per step are negligible:** 4 reads and 1 write of 49 kB (forces, charges), 15 µs.

## 4. A rebuild, by purpose (device time, ms)

Three rebuilds forced at one geometry, lower quartile of each kernel.

| | ribbon 3066, sparse | ribbon 3066, spheres | stack 3248, sparse | stack 3248, spheres | ribbon 10 234, sparse | ribbon 10 234, spheres |
|---|---|---|---|---|---|---|
| **wall, whole rebuild** | 5.0 | 9.9 | 4.7 | 9.8 | 14.9 | 17.7 |
| **device, all kernels** | 3.85 | 3.71 | 3.77 | 4.84 | 10.8 | 11.0 |
| index lists of the products (matching, division among work-groups) | 1.48 | 2.07 | 1.02 | 2.66 | 4.48 | 7.14 |
| numeric choice of the atoms (residual, weights) | 0.58 | 0.09 | 0.55 | 0.11 | 2.22 | 0.27 |
| pairs of groups and blocks of H C (with the tolerance test) | 0.77 | 0.43 | 0.93 | 0.58 | 1.88 | 1.11 |
| neighbours of atoms, cells | 0.34 | 0.34 | 0.60 | 0.61 | 0.43 | 0.43 |
| rows by atom, ranks, prefix sums, mirror tables | 0.48 | 0.51 | 0.50 | 0.62 | 1.01 | 1.11 |
| orbitals moved into the new blocks | 0.11 | 0.14 | 0.06 | 0.13 | 0.32 | 0.43 |
| transfers and small | 0.09 | 0.08 | 0.10 | 0.11 | 0.20 | 0.22 |
| rebuild / step (wall) | 1.2 | 1.5 | 1.5 | 1.2 | 0.9 | 0.9 |

- **The index lists are the largest part: 27 - 43 % with sparse lists, 55 - 66 % with spheres.** This is the part that the designs A, B, C of the design note (section 8.6) replace.
- **The numeric choice of atoms is 15 - 21 % with sparse lists and disappears with spheres.**
- **Even without lists and numeric tests about 3 ms remain at 10 234 atoms** (pairs, rows and prefix sums, neighbours, moving the orbitals). The target of 1 ms needs these reduced too.
- **The host adds 1 - 7 ms to every rebuild** (wall minus device). With sparse lists: about 1 ms at 3000 atoms, 4 ms at 10 234. With spheres 5 - 7 ms: the centres of the spheres are computed on the host and uploaded, and there are about 10 reads back per rebuild. **The sphere variant as built is not GPU-first.**

## 5. How often a rebuild happens

Measured in LABBOOK E79 (free GPU, wall): rebuilds in 69 geometries, sparse lists, at largest atomic steps of 0.02 / 0.05 / 0.1 / 0.2 Å: ribbon 3066: 0 / 0 / 8 / 15; stack 3248: 6 / 8 / 15 / 21. Share of the run time 5 - 25 %. With sphere lists: none on these paths.

## 6. What these numbers do NOT show (read before quoting any of them)

1. **Large steps are profiled only as a whole.** Above about 0.1 Å every step takes the engine's more expensive "jump" branch (7.1 instead of 4.4 ms at 3066 atoms, E79). The kernel table of section 3 exists only for small steps; the benchmark refuses to print it when there is no smooth step. So there is no breakdown yet of the steps that matter for relaxation.
2. **The test paths oscillate.** Atoms return, so none leaves the margin of 0.4 Å. Every rebuild counted in section 5 was asked for by the numeric test of the lists. A relaxation, where atoms drift, has more rebuilds. There is no drifting test path yet.
3. **Forced rebuilds are not natural rebuilds.** Section 4 repeats the rebuild at one geometry, so little changes in the lists. On a path the extra wall time of a geometry with a rebuild was 4.2 - 8.5 ms at 3000 atoms (E79), against 4.7 - 5.0 ms here.
4. **Part of the device time is not attributed.** The kernel rows of section 3 sum to 88 - 95 % of the device total in the sparse runs and to 97 - 100 % in the sphere runs. The test of the atom lists appears as a row at 3066 atoms but not at 3248 and 10 234, although the run reports that it was made. Probably the missing part is that test; not checked.
5. **The GPU also draws the desktop.** A browser held 102 MiB and the card showed 20 - 50 % utilization from other processes during these runs; another training uses the card at times. Repeats differ by 5 - 15 %; earlier tables of this project taken beside a training are marked as such.
   **Two effects found on 2026-12-29 (LABBOOK E81):** (a) in some runs the GPU is taken away for about 0.25 ms at a nearly fixed time after the start of a geometry, and the loss is booked on whichever kernel runs at that moment. One kernel then looks 1.7x slower in one run and normal in the next. (b) The wall time of a whole step scatters by up to 20 % between rounds of the same setting. **Rule:** compare settings by the least device time per kernel and by a low quantile of the wall time, in interleaved rounds; `lmo_bench` prints both. A difference of a few percent cannot be shown by wall time on this desktop.
6. **Small systems measure something else.** Below about 1000 atoms the time is set by the number of launches and by how many threads are busy, not by memory. Conclusions for 10 000 atoms must be measured there.
7. **Setup is excluded,** and it is not small: 0.5 s of cold start at 3066 atoms, with all list building on the host.
8. **Switches that change the cost:** these profiles ran with the energy evaluation on; the step-size runs of E79 had it off. Buffers carry a 25 % reserve, counted in the memory rows.
9. **Diagnostics were off:** the comparison of every rebuild with a host rebuild, the per-geometry quality lines, shape and run statistics, the trace. They cost host synchronizations and are for checking only. Writing forces or paths to a file happens outside the timed call.
10. **Substitute network weights for the cold start** (the trained files are on another machine). They change the orbitals after the start, not the cost of a step.
11. **One path per case.** No error bars beyond the ranges given.
12. **The grouping of kernels by purpose is mine,** made from the comments of the kernels; the script that sums them is `agg2.py` in the scratch directory of this session (not kept).

## 7. Gather, not scatter

- **Step kernels:** no atomics at all. Every output block has one owner work-item or work-group, which gathers its inputs and writes once.
- **Rebuild kernels (`omm_cells.cl`, `omm_rebuild.cl`):** no global atomics, and every output buffer has one owner. Inside a work-group they do use atomic counters and atomic bit operations on LOCAL memory, to collect the hits of the 32 lanes into one list. The results are equal, number by number, to the host's lists at every checked rebuild. Whether this local use is acceptable under the project rule is for the user to decide.

## 8. Reproduce

```
PROF=evt <wrapper> ribbon6x640 s0.5 flow=net near=8 settle=2 gain=1e-3 frames=30 step=0.02 seed=1 extra=0 renew=3
PROF=evt <wrapper> ribbon6x640 s0.5 flow=net near=8 settle=2 fill=1 all_pairs=1 fill_margin=0.5 frames=30 step=0.02 seed=1 extra=0 renew=3
```

`<wrapper>` = `lmo_bench <xyz> <parameter file> <mio-1-1 directory>` under a memory cap and the GPU lock. Sections of the output: (b) wall per step, (c) device per kernel, (d) memory, (f) wall of the forced rebuilds, (h) device per kernel of the rebuilds.
