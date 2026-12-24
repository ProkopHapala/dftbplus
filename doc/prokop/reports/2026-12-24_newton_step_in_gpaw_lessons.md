# One-pass Newton orbitals outside of MD: problems found in the GPAW port and their repair

2026-12-24. The orbital step of [`2026-12-23_shadow_md_carried_orbitals_gpu.md`](2026-12-23_shadow_md_carried_orbitals_gpu.md) (`gpu_shadow_large.cl`) was ported to
GPAW LCAO as the eigensolver of a normal SCF loop (`~/git/gpaw`, `gpaw/OpenCL/orbital_step.{cl,py}`, test `prokop_tests/test_newton_lcao.py`).
**Nothing in rust_dftb was changed. The shadow MD here works as it is; do not add rotation inside the blocks to it (section 3).**

Notation: `Kx` = occupied-virtual rotation, `Kin` = rotation inside the occupied and the virtual block, `Moff` = off-diagonal part of M inside the blocks.

## 1. What matters where

| use | cure for the ageing frame | why |
|---|---|---|
| carried orbitals, XL-BOMD (here) | rare `shadow_refresh` of the whole history | rotation in every step disturbs the time-reversible history |
| SCF loop or relaxation, orbitals taken from the last step (GPAW) | damped `Kin` in every step **plus the commutator** | there is no history to disturb |

## 2. Problems and repairs

**A. The frame ages when atoms move.** Only `Kx` is rotated, so `Moff` grows (acetamide, dzp: 0.05 -> 0.26 Ha in 8 geometries) and the 2 inner corrections of `Kx`
stop converging. Seen as up to 40 SCF steps per geometry instead of 4. This is the ageing that `shadow_refresh` removes here.
Repair without a history: `Kin = M d/(d^2 + eta^2)`, d = e_j - e_i, in every step. `Moff` stays at ~0.02 Ha.
eta = 0.1 and 0.2 Ha are stable, 0.005 diverges (f32).

**B. `Kin` and `Kx` do not commute.** `U = G(1 + K + K K/2)` with `K = Kx + Kin` has a second-order error in the occupied space. Symptom: everything converges, but
to slightly wrong forces (C96H24: 1.3e-3 instead of 2e-4 eV/A). Repair, in the occupied-virtual block before the second-order formula:

    Kx  <-  Kx + (Kx Kin - Kin Kx)/2        // one more NO x NV product; kernel os_commute

**`refine_once` in `tests/md_shadow.rs` has this error for finite `eta`** (translated to NumPy, f64, random 60 x 60 H, S = 1; error of D for a perturbation of 0.1 / 0.05 / 0.025):

| | error of D | order |
|---|---|---|
| no rotation inside (eta = 1e9, used here) | 1.2e-3 / 1.5e-4 / 1.8e-5 | 3 |
| eta = 0.1 | 1.5e-2 / 3.8e-3 / 9.4e-4 | **2** |
| eta = 0.1 + commutator | 2.3e-3 / 2.8e-4 / 3.5e-5 | 3 |

The GPU kernels here are not affected: they have no `Kin`, and `shadow_refresh` applies a block-diagonal Q, which leaves the occupied space alone.
"No physical effect" in the report of 2026-12-23 is true for a separate block-diagonal rotation, not for `Kin` inside the same second-order formula.

**C. A changed S lowers the order to 2 in all variants**, also without `Kin` (S perturbed too: 2.8e-3 / 6.5e-4 / 1.6e-4). Harmless in MD, where R is small.
For larger moves: orthonormalize the guess first (`G <- G(1 + R/2 + 3/8 R R)`), then the same step. Acetamide, one step after a move: error of D 1e-3 to 3e-3 instead of 8e-3 to 3e-2.
GPAW repeats the step until the largest rotation is below 0.01.

**D. It can converge to the wrong state without any sign in the rotation.** If an occupied and an empty level cross, the occupied orbitals are followed by continuity: rotations go to
zero while D is wrong by 0.3 (seen in cDFT of a charged pair). Check `max e_occ < min e_virt` in every step, not only the size of the rotation. GPAW diagonalizes then.

**E. Lambda = Ct H C** (`lg_lambda`) leaves out the third-order term `Ft (A - e) F`: fine for one small step, visible (6e-5 to 5e-4 Ha) at rotations of ~0.1.

**F. pyopencl only:** kernels do not keep their buffers alive. Work buffers need a reference in Python, else `INVALID_MEM_OBJECT`.

## 3. Tested: does the commutator allow rotation in every MD step? No.

Hypothesis: the divergence of in-step rotation in shadow MD comes from error B. Test in a copy of the repository: formic dimer, 300 K, 0.5 fs, 3000 steps, CPU, one trajectory each.

| rotation inside the blocks | result |
|---|---|
| refresh every 25 steps (existing) | **stable**, drift +0.07 meV/atom/ps, force error 0.55 % |
| none, no refresh | fails at step 709 |
| every step, eta 100 mHa | fails at step 186 |
| every step, eta 100 mHa + commutator | fails at step 162 (f32: 182) |
| every step, eta 200 mHa | fails at step 1558 |
| every step, eta 200 mHa + commutator | fails at step 238 |

So B is a real error of one step, but not the cause of the instability. That is the coupling of a frame rotation to the propagated history, as the first report says.

To repeat it: in `refine_once`, after the inner loop, split `k` into `x` (occupied-virtual) and `y = k - x`, then `k += (x*y - y*x) * half`; run
mode `"xl64 2 100 1000000 0"` against `"xl64 2 1e9 25 0"`.

## 4. Speed in GPAW (GTX 1650, f32, busy machine)

| orbitals | CPU diagonalization, one thread | Newton step |
|---:|---:|---:|
| 312 | 14 ms | 2-4 ms |
| 792 | 185 ms | 12-22 ms |
| 1368 | 860 ms | 40 ms |

cond(S) up to 1.2e5 (dzp basis) is no problem in f32.
