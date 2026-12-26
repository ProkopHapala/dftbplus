# Brief for the fourth review: what happened since the third one

> **Answered.** The review is in [`Review_4_Astra.md`](Review_4_Astra.md), our tests of it in `LABBOOK.md` E46–E47. Sections 2 and 5 below show the state BEFORE it: the pull is now on by default, problems 1, 3 and 4 are solved for the systems tested.

Written 2026-12-26 for a reviewer who has not followed the work. The third review (Astra, 2026-12-25) covered E33–E34 of [`LABBOOK.md`](LABBOOK.md); everything here is E35–E45. Paths are relative to the repository root `/home/prokophapala/git/dftbplus`.

## 1. Goal and rules

- **Goal:** fast geometry relaxation of molecules with a gap, with ONE electronic step per geometry. MD is only a proxy; energy conservation is secondary.
- **Competitor:** our own shadow-potential code (dense, one step per geometry). Not the older formula with 14 fitted numbers.
- **Constraints:** no diagonalization, no inverse of the overlap, no O(N³) step, no message passing in the network, f32 on the GPU, few kernel launches.
- **Measure:** force error and time against the size of the geometry step on given paths, without an optimizer.

## 2. The method now

Notation: C occupied localized orbitals, O = CᵀSC, R = 1 - O, `eps` = energy cut-off that decides which atoms an orbital reaches.

1. Extrapolate orbitals and charges from five geometries (weights 1.65, -0.08, -0.77, 0.04, 0.16) and turn the orbitals with their atoms.
2. Pull weakly to the start orbitals, turned with the atoms: C += 0.01 (Cref - C).
3. Push overlapping orbitals apart: C += ½ C R.
4. Build H from the extrapolated charges, then ONE learned step with another push.
5. Density C (1 + R) Cᵀ, energy-weighted density, forces. The charge history takes n + 0.6 (q - n).

This costs 2 products with H and S together, plus one with S alone. Before, it was 7 separate ones. The pull is OFF by default in the code (`LMO.pull = 0`); the results in section 4 use 0.01.

## 3. What became of the proposals of the third review

| Proposal | Result | Entry |
|---|---|---|
| Five-frame start | Confirmed: force error 3–4.5× smaller. Collapsed in longer runs without a limit on overlaps | E35 |
| 10 % projection against drift | Not enough on our trajectory | E35 |
| Compare with the real shadow code on equal paths | Done | E39, E44 |
| Carry the charges, build H once | Adopted: 25 % faster at 200 atoms and above. Worse for random jumps | E44 |
| First-order D and W | Not as proposed. The inverse is gone, and the second H C is avoided exactly | E42, E44 |
| Train on the complete dynamics | Done: accuracy equal on average | E45 |
| Late error spikes | Two growth mechanisms found by linearizing the map | E45 |
| Learned charge prediction | Not done; carried charges made it less urgent | - |
| Learned correction of the extrapolation | Not done | - |
| Smaller orbital groups, larger work tiles | Not done | - |
| Evaluate the network only where needed | Not done; the network took only 1–9 % of the time (E37) | - |

## 4. Main results

**Against shadow** (smooth path, 0.02 Å per geometry, whole geometry including H, S and forces, GTX 1650). Force error in eV/Å, time in ms:

| System, atoms | shadow, best that ran | ours, one step | eps |
|---|---|---|---|
| guanine-cytosine, 29 | 0.0092, **0.61** | 0.0088, 0.73 | see E44 |
| helicene, 104 | **0.0016, 1.57** | 0.0026, 2.22 | 1e-5 |
| base pairs, 203 | 0.0086, 4.8 | **0.0050, 2.97** | 1e-5 |
| ribbon, 788 | 0.0163, 65 | **0.0047, 27.4** | 1e-5 |
| base pairs, 812 | failed | 0.0079, 9.3 | 1e-4 |

- **Where the gain comes from.** Localization removes dense O(N³) products, which take 71 % of the shadow time at 788 atoms (E41). The network makes the single step accurate, 3–15× better than the 14 numbers (E38). It does not make the method fast.
- **Small molecules:** shadow wins, and by far in batches: 0.042 ms per base pair in a batch of 128. We have no batches.
- **No inverse overlap** (user's idea, E42): the push replaces it; faster at 200 atoms and above, and more stable. The version with the inverse gave NaN in 4 of 5 runs of up to 400 geometries.
- **Accuracy floor** (E40): it came from the supports. `eps` 1e-5 instead of 1e-4 lowers it about 8× for 20–30 % more time.
- **Long runs** (E45): with the weak pull, 7 of 7 systems (up to 203 atoms) are stable for 1000 geometries, mean errors 0.0006–0.0064 eV/Å. Without it, two of the seven fail. **The pull is the gain; retraining gave no better accuracy.**

## 5. Open problems

1. **Far from the start.** On steady deformations of up to 1 Å, the old network with pull fails for the dye (geometry 160), guanine-cytosine (360) and the base pairs (340). The retrained one still fails for the dye (270) and the base pairs (350). Idea: renew the start orbitals on the way. Not tested.
2. **Jumps.** One step after a random jump of 0.1 Å leaves about 0.08–0.11 eV/Å for the dye. Extrapolation cannot help there.
3. **No real relaxation yet with the current flow.** The FIRE and L-BFGS tests (E32, E36) used earlier versions.
4. **Overshoot at the ends of the supports.** The step multiplies some tail errors by about -1.1, beyond the limit of about -0.93 of the five-frame history. The old training molecules (12 atoms on average) hardly had such ends.
5. Not yet in the Rust engine.

## 6. Weak points of the evidence

- One path per system, few measured geometries (3–12) in the comparison with shadow, one GPU, mostly one training seed.
- The crystal shadow code was made for crystals; its failure at 812 atoms says little about shadow in general. Long shadow runs on these paths were not made.
- The test molecules were used for design choices. The base-pair stack consists of molecules from the training set.
- One parameter set (mio-1-1), neutral closed-shell molecules of H, C, N, O.

## 7. New long-term direction

One learned step for many LCAO methods: train on cheap DFTB, fine-tune on range-separated hybrid DFT such as ωB97X. The present network already receives H⁰ and S, but also elements, distances and absolute energies, so it can rely on those and is tied to mio-1-1. Proposal: separate the step at fixed H (linear algebra, should transfer) from the response of H to the density (depends on the method). Nothing is tested yet. See [`Transferable_LCAO_Design.md`](Transferable_LCAO_Design.md).

## 8. Questions for the reviewer

1. How should the start orbitals be renewed far from the start, without diagonalization and without a jump in the history?
2. Is the weak pull the right cure for drift among the occupied orbitals, or is there a local choice of orbitals that fixes it by construction?
3. Can the step be bounded so that it never overshoots at the ends of the supports, without shortening good steps? A shorter step everywhere and damping of reversing steps both failed (E45).
4. What is the best single step after a jump, when neither orbitals nor charges can be extrapolated?
5. Does the network still earn its place, or would a better analytic preconditioner do in the current flow?
6. Is the split in `Transferable_LCAO_Design.md` sound, and are its first experiments (X0–X3) the right ones? What is missing for exact exchange?
7. Which comparison with shadow would convince a sceptical referee?

## 9. What to read

**First**
1. This file.
2. `doc/prokop/tasts/Localized_Orbitals/LABBOOK.md`: summary at the top, then E35–E45, §4 (withdrawn conclusions), §6 (claims, threats to validity)
3. `doc/prokop/tasts/Localized_Orbitals/Transferable_LCAO_Design.md`: future direction

**Then, as needed**
- `doc/prokop/tasts/Localized_Orbitals/Plan_Kernels_and_Direct_C.md`: current work plan, kernel timings
- `doc/prokop/tasts/Localized_Orbitals/IDEAS.md`: ranked ideas. The status column of §8a is older than E39–E45; section 3 above is newer
- `doc/prokop/tasts/Localized_Orbitals/ML_Design.md` §7: network and literature
- `doc/prokop/tasts/Localized_Orbitals/Solver_Design.md`: equations and data layout, older than E42

**Earlier reviews and the original idea**
- `doc/prokop/chats/LocalizedOrbitals_ML.md`
- `doc/prokop/chats/LocalizedOrbitals_ML_SecondOpinion_Astra.md`, `..._Astra_2.md`, `..._Astra_3.md`
- `doc/prokop/reports/2026-12-25_localized_vs_shadow.md`: analysis belonging to the third review

**Shadow method**
- `doc/prokop/reports/2026-12-23_shadow_md_carried_orbitals_gpu.md`
- `rust_dftb/src/qmqm/gpu_shadow.cl`, `rust_dftb/tests/md_shadow.rs`

**Code**
- `scripts/LBO_ML/lmo_cl.py`: complete method in OpenCL; the current flow is class `LMO2`
- `rust_dftb/src/methods/sparse/omm_learned.cl`, `omm_sparse.cl`: kernels
- `scripts/LBO_ML/stencil.py`: the network; `train_path.py`: training along paths
- `scripts/LBO_ML/net_test.py`, `growth_mode.py`, `two_products.py`, `shadow_compare.py`: the main tests

The trained networks and cached data are only on the author's computer, in `debug/omm_local/npy/` (not in git). In use: `roll_800_J0_c0.2.pt`.
