# Rust engine for localized orbitals with one learned step

Status 2026-12-27: steps 1 - 7 of section 6 are written and agree with `lmo_cl.py` on short paths (E51); step 8 (shadow code on the same paths) and long paths are open. Reference implementation: `scripts/LBO_ML/lmo_cl.py` (`LMO2`), results E44 - E50 in `LABBOOK.md`.

## 1. Why

The electronic step itself runs on the GPU and is fast (3.0 ms per smooth geometry, 4.5 ms after a jump, 203 atoms, GTX 1650). What is slow is the host:

- lists, supports and orbital pairs in numpy: about 80 % of a cold start (1.2 - 1.5 s at 800 atoms)
- construction, program build and Python start: about 2 s in total at 800 atoms
- dense host work: all atom distances O(N²), orbital x atom tables, screening of orbital pairs O(N³) (`c @ bS @ c.T`)
- after every rebuild all kernel objects are created again
- `adapt_cf` reads two charge vectors back at every geometry

The kernels stay as they are. The port replaces the harness.

## 2. Scope

Neutral closed-shell molecules of H, C, N, O with known bonds (user decision 2026-12-26). mio-1-1 tables, weights exported from PyTorch. One system at a time. Not in scope now: larger network, other elements, periodic cells, batches of small molecules.

## 3. Parts

| File (`rust_dftb/src/methods/sparse/`) | Content | Reuse |
|---|---|---|
| `lmo_topology.rs` (new) | pure host functions: neighbour lists, supports, orbital pairs, index arrays, grouping. No OpenCL, unit tests | replaces `LMO.lists`, `Sparse.patterns`, `group` |
| `lmo_engine.rs` (new) | `LmoEngine`: buffers, kernels, `cold_start`, `move_to`, `estep`, `forces`, `rebuild` | flow of `LMO2` |
| `omm_local.rs` | Lewis orbitals | `lewis_orbitals` as is; compare with `molecules.py` |
| `sparse_forces.rs` | packed Slater-Koster and repulsive tables | packing for `sparse_hs.cl` as is |
| `gpu_runtime.rs` | context, queue, program, profiling | as is |
| `omm_learned.cl`, `omm_sparse.cl`, `sparse_hs.cl`, `sparse_gamma.cl` | kernels | as is |

Weights: `weights()` arrays written as one flat little-endian f32 file plus a JSON header (name, shape, offset). `serde_json` is there already, no new crate.

## 4. Rules for the engine

1. **No allocation in `move_to`, `estep`, `forces`.** Program, kernels, buffers and host arrays exist after construction.
2. **Rebuild is an explicit reconfiguration step.** Buffers have capacity (25 % reserve). A rebuild within capacity only uploads index arrays and sets the count arguments of the kernels. Beyond capacity: new buffer, counted and logged. More neighbours than `DMAX`: error with atom, count and limit.
3. **No fallback.** Non-finite orbitals or residual: error with geometry number and system. An empty Lewis orbital: error with its atoms. The driver decides about a new cold start.
4. **One host synchronization per geometry**: forces, charges `dq` and `nq` and the flag for non-finite values are read together. `adapt_cf` then works on numbers that are there anyway, in f64.
5. **Decisions in f64 on the host**, matrices in f32 on the device.
6. Restoring invariant of the iteration: the push towards C^T S C = 1 before every step. Measured floor: LABBOOK E40.

## 5. Lists and supports without dense tables

| Now | New | Cost |
|---|---|---|
| all distances N x N | cell list with cells of `rcut + skin` | O(N) |
| supports as G x N logical table | sorted atom list per group | O(N) |
| pairs of orbitals from dense products | for each group: groups met through shared neighbours, marker array | O(N) x neighbours |
| screening `c @ bS @ c.T`, `c @ bH @ c.T` | sum over the stored atom pairs only, threads over groups | O(N) |
| `posX`, `posY`, `posO` full tables on the device | stay for now: the kernels index them | O(N²) memory, u32 |
| `gam` N x N | stays: long-ranged charge interaction | O(N²), cheap on the GPU |

The two remaining O(N²) tables are memory, not time, at 800 atoms (each of the order of a few MB). For several thousand atoms the position tables have to become sorted lists; this is a change of kernels and comes later.

## 6. Order of work, each step with its check

1. Export from Python (`lmo_cl.py`): weights, index arrays, C, charges and forces of a few fixed cases into `debug/`. Check: file read back equal.
2. `lmo_topology.rs`. Check: index arrays identical to numpy for test_dye, helicene, GC_stack7, ribbon6_187; time at 800 atoms.
3. Construction, H0, S, gamma. Check: blocks against Python to f32 rounding.
4. `estep`, `forces` from exported orbitals. Check: forces against Python, then against exact.
5. `cold_start` with growing supports. Check: error after every step as in E49/E50; 812 atoms.
6. `move_to`, history, jump step, rebuild on the way. Check: paths of E46/E48, no failure in 1000 geometries.
7. Counter test: number of buffers, kernels and programs created does not change during 100 geometries (GUIDELINES §4).
8. Speed: same table as E49, and against the shadow code on the same paths.

Targets, to be measured: less than 10 ms for a rebuild at 800 atoms; cold start at 800 atoms dominated by the GPU; smooth geometry not slower than Python.

## 7. Open

- Fewer launches: the kernels were merged where it paid (E44); a smooth geometry should be counted again with `prof` before further merging.
- Lists on the GPU (IDEAS G7) only if the host version misses its target.
- Two sets of weights (cold start, near the solution), same kernels (E50): both stay on the device.
- Lists 2.6 ms + supports 9 ms at 788 atoms; target 10 ms nearly met. A cold start spends about a quarter to a third of its time on them, a geometry within the lists nothing.
- The host needs 0.15 ms per geometry; what is left is GPU time. Largest parts at 104 atoms: `ol_project_shift`, `ol_apply2`, two overlaps `os_project`, `ol_project2`, `os_residual`, `os_density`.
- Not exposed in `dftb_engine` / rhai yet; the program is `lmo_relax`.
