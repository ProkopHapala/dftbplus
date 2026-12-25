# Plan: fewer, fuller kernels, and a network that returns orthogonal orbitals

Started 2026-12-25. Two tasks set by the user. Tick a box only with a number and an E-number in [`LABBOOK.md`](LABBOOK.md). Starting point: the method without inverse overlap (E42; `LMO.pauli = 3, pre = 1, push = (1, 0)`), one electronic step, 64 launches.

Rules: compare with the SHADOW code on the paths of E39, not with the 14 numbers. Force error and time against the geometry step, no optimizers. OpenCL f32, no allocation, build or host sync inside a geometry. Every measuring script about one minute. One PyTorch process, 2 GB RAM free.

## 0. What was measured (E43, `kernel_sequence.py`)

Launch overhead on the GTX 1650: 3–4 µs for an empty kernel; about 2 µs idle between two of our kernels.

| | 29 atoms | 203 atoms |
|---|---|---|
| one geometry, first to last kernel | 967 µs | 3375 µs |
| idle gaps between the 64 kernels | 126 µs (13 %) | 122 µs (4 %) |
| kernels shorter than 10 µs | 32, together 157 µs | 17, together 123 µs |

Time by purpose [µs]:

| Work | 29 atoms | 203 atoms | Remark |
|---|---|---|---|
| S C or H C (`os_apply`, 7 times) | 115 | 820 | largest item |
| CᵀSC or CᵀHC (`os_project`, 6) | 110 | 292 | |
| residual (`os_residual`, 2) | 36 | 247 | the first one only feeds the charge prediction |
| network on atoms (`ol_atoms`) | 110 | 123 | **same time for 7× more atoms: not parallel enough** |
| network on pairs (`ol_pairs`, `ol_couple`) | 78 | 105 | same problem |
| push and mixing (`ol_mix`, 2) | 43 | 148 | |
| density (`os_density`, `os_right` x2) | 42 | 290 | |

**Consequences.**
1. Joining kernels without changing their work can save at most the gaps: about 13 % at 29 atoms, 4 % at 203.
2. The user's second point matters more: kernels that are not parallel enough. `ol_atoms` and `ol_pairs` have one work-item per atom or pair, each doing a long serial calculation; with 29 atoms the GPU is nearly empty.
3. For large systems the gain must come from work that is NOT done: 7 sparse products and 6 projections per geometry. The shadow crystal code applies H and S three times, in one kernel for both.

### Comments of the user (2026-12-25)
- Joining kernels alone does not help much; fewer sequential products does. Do it like the shadow code: one merged function for H C and S C. **Done, E44.**
- Extrapolating the charges is useful. **Done, E44.**
- Doubt that C (2 - O) Cᵀ is as good as pushing C, because the product contains C twice. **Checked, E44:** same order, the push is slightly better (¾ R² against R²), both together are of fourth order.
- Order 1, 2, 3 agreed.

## 1. Task A: kernels

Check after each step: force error unchanged on E39 paths (within 2 %), time at 29, 203 and 788 atoms, number of launches.

- [ ] **A1. Fill the network kernels.** `ol_atoms`, `ol_pairs`, `ol_couple`: a work-group per atom or pair, layers of the network spread over its work-items. Upper limit: about 150 µs of 967 at 29 atoms, nothing at 788.
- [ ] **A2. Join what shares inputs or follows element by element, without barriers between groups:**
  - `os_atom_order` into the kernel that writes C (4 launches)
  - `os_lin` (1 + R) into the readers of R (2)
  - `os_charges` + `os_potential` (3 pairs; the sum over atoms needs a second launch only if N > one group)
  - `ol_push` into `ol_mix` with a second buffer (1)
  - `ol_groups` + `ol_orbitals`, `hs_diag` + `hs_assemble`, `os_right` x2 into one kernel with two outputs (3)
  - `ol_pauli` into `os_residual` (1); `os_multiply` + `os_lin` (2)

  Target 64 → about 45 launches. Expected gain: up to 10 % at 29 atoms, 3 % at 203.
- [x] **A3. Do less work.** (E44: `LMO2`, 7 products → 2 merged + 1; 64 → 45 launches; 203 atoms 4.06 → 2.97 ms, 788 atoms 35.9 → 27.4 ms.) In order of size at 203 atoms, before E44:
  - **The first residual and the charge prediction** (launches 17–21 and 28–33, about 700 µs = 21 %). Ways: (a) extrapolate the charges as the shadow code does (xl), no network output needed; (b) the network predicts the moved charge (T5, **needs the user's approval of a new output**). Test (a) first.
  - **H applied again for W** (52–54, about 200 µs): take A from the step and correct it to first order for the change of C.
  - **S C after the push** (10–12, about 170 µs): S (C + ½ C R) = SC + ½ (SC) R, one product on data already present, truncated to the support. Test whether the truncation matters.
- [ ] **A4. Numbers per kernel**: operations per second against the GPU peak for `os_apply`, `os_project`, `os_residual`, `os_density`. Only then change block sizes or data order.
- [ ] **A5. Batches of small molecules**: put many molecules into ONE sparse system without coupling; only the dense gamma matrix needs blocks. Warning from E43: base pairs in a stack cost about 0.48 ms per pair, the shadow batch 0.042 ms. Batching alone will not catch up; low priority.

Target of the whole task: 203 atoms 3.4 → about 2.2 ms, 788 atoms (eps 1e-5) 36 → about 25 ms.

## 2. Task B: the network returns an already orthogonal C

### How good is one Pauli push?
C' = C (1 + R/2) with R = 1 - O. It is the first-order Taylor term of the exact orthogonalization O^(-1/2). What remains is quadratic: 1 - O' = ¾ R² + ¼ R³. Random symmetric 60 x 60 test:

| largest overlap | norm of R | after 1 push | 2 | 3 |
|---|---|---|---|---|
| 0.1 | 0.41 | 0.052 | 0.0038 | 3e-5 |
| 0.03 | 0.14 | 0.0059 | 4e-5 | 3e-9 |
| 0.01 | 0.04 | 0.0004 | 2e-7 | 1e-13 |

So it is almost exact below about 0.03, but not at 0.1. The NORM of R counts, not its largest element: many small overlaps add up. With truncated orbitals the push is cut to the support, which leaves a small extra error.

**Something better at no extra cost:** at the end do not push C, but use D = C (1 + R) Cᵀ. It is correct to first order in R, and R comes from S C', which the density needs anyway. Pushing C needs a new S C. One more product gives 1 + R + R², correct to second order. The push of C itself then only prepares the next geometry.

### Flow of one geometry (target)
1. Turn and extrapolate C. Assemble H0, S, gamma.
2. S C, R, charges, H C, A, residual. (Once.)
3. **Network: C' = C + change, including the push away from overlapping orbitals.**
4. S C', R'. Density with 1 + R', charges, H, W, forces. (The safety step, no inverse.)

### Steps
- [x] (E45, `train_path.py`) **B0. PyTorch version of the method without inverse** (`lo_torch.run`: new choice beside `zexact`), checked against OpenCL like `lmo_cl.py check`. OpenCL stays the place where results are measured.
- [ ] **B1. Baseline:** current weights without inverse on the test set of B4.
- [x] (E45: long runs stable through the pull to the start orbitals, `LMO.pull = 0.01`; the training itself did not improve the accuracy. Next: renew the start orbitals far from the start) **B2. Retrain, same inputs and outputs, for the flow of E44** (extrapolated charges, no charge prediction). First target: the growing mode of the 203-atom base pairs, which more steps make worse. The present network was trained WITH the inverse and never had to keep orbitals apart. Loss: error of the energy computed WITHOUT inverse (absolute value: this energy can fall below the exact one), summed over 4–8 consecutive geometries, so that drifting overlap is punished. Supports with eps 1e-5, because orthogonality contradicts small supports (E11, E42).
- [ ] **B3. Who does the push?** Three variants, same training: (a) fixed push ½R as now; (b) weight of the push per orbital pair from the existing pair network `B` (its inputs A, R, energies are already there); (c) no fixed push, only the network. If (c) works, one S C and one projection disappear.
- [ ] **B4. Test:** E39 paths against shadow; 400 geometries at 0.02 Å (E42: base pairs 203 rose to 0.051 at the end); jumps 0.1 and 0.2 Å with 1–3 steps; molecules not used in training; 3 seeds.
- [ ] **B5. Optional:** predict the push from geometry alone, before any S C is computed. New inputs, **needs the user's approval**.

Success: no failure in 400 geometries for all test systems, error at 0.02 Å not above E42, and one S C less. Stop if B2 and B3 do not reduce the failures at 0.2 Å: then the limit is the single step, not the training.

### Risks
- An overlap of 0.01 at 20 eV is 0.2 eV. Step 4 must stay, whatever the network does.
- A loss on overlap alone was harmful before (E07, E11). Use the energy or force error of the inverse-free formula instead.
- Longer training sequences need more memory; start with 4 geometries.

## 3. Order
A3(a) and B0 first: both decide what the final flow looks like. Then B2, B3. Then A1, A2 on the final flow, so that kernels are not joined twice. A4 and A5 last.
