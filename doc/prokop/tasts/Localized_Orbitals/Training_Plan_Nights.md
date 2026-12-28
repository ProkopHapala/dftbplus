# Overnight training on the RTX 3090: Si crystals, large hydrocarbons, ribbons, xTB

Written 2026-12-27. Extends [`Training_Plan_RTX3090.md`](Training_Plan_RTX3090.md) (setup, commands and rules for Si). Results: [`LABBOOK.md`](LABBOOK.md) from E53.

**xTB: yes, start now with GFN2 for H, C, N, O.** It has the same functions as our DFTB (s on H, s+p on C, N, O), so the 4×4 blocks still fit. First version: the step at fixed, converged H. Si waits (GFN2 has d functions there). pyscf and GPAW come later; both are installed.

**Status 2026-12-28: long nights are not worth it for H, C, N, O.** The kernel is saturated after about 6 min (E56 in the labbook). Change the task of the kernel first, then train. DFT is validation only, never training; 3ob is now in the training set, so it is no longer a held-out test.

**Status 2026-12-27, evening: ON HOLD.** Short tests (E53 in the labbook) show that training at 30 atoms per orbital is finished after 40 s and that longer training makes forces worse. First correct what the loss compares with; plan a night only if the learning curve then keeps falling. Preparation step 1 is done. Two runs in parallel cost almost no speed.

## Preparation (daytime)
1. **Reproduce the Si pilot** (step 0 of `Training_Plan_RTX3090.md`), about 15 min. Stop if it is more than 20 % off E52.
2. **Common training code:** checkpoint every 10 min, resume, best by validation, support size as argument, random charge factor, overshoot penalty on large systems, accuracy floor, paths of 200–400 geometries.
3. **References on disk, one file per batch, few loaded at a time.** Rough estimate for 300 crystals: 6 GB or more, too much to hold in RAM.
4. **Si data:** about 300 crystals of 20–200 atoms; test 200–350. All defect variants of one crystal stay in the same set.
5. **Hydrocarbon data:** alkanes, polyenes, PAHs, helicenes, some N/O groups, 30–200 atoms; test 200–350. Open Babel's Python module is missing here; use RDKit, which is installed.
6. **Ribbon data:** armchair, H-terminated, several widths and lengths, flat, bent and twisted, some N edges; test on unseen widths and on about 350 atoms. Gap above 0.5 eV. No zigzag edges (open shell).
7. **Smoke test:** 2 min per queue, including stop and resume.

## Parallel runs
- The card has 24 GB; the pilot used 0.57 GB. Small batches probably leave it partly idle, so 2-4 trainings may fit side by side.
- **Measure first:** iterations per second of 1, 2, 3 and 4 equal trainings at once, with RAM and GPU memory. Use the number with the highest TOTAL rate.
- If the total rate does not grow, use larger batches in one run instead.
- Main memory is the tighter limit: 31 GB, no swap, and one training process reached 4.3 GB before. Every process gets a hard limit (`systemd-run --user --scope -p MemoryMax=...`).
- Compare networks by iterations as well as by time: runs that share the card are slower. Runs that are compared with each other should share it equally.
- The hours below assume one run at a time; parallel runs shorten the night or allow more seeds.

## Night 1: Si nanocrystals, about 8 h (existing plan, runs A–D)
- Six numbers 3 × 10 min; width 32, 3 h; width 64, 3 h; second seed of the better one, 1.5 h. Supports 1e-4 and 3e-4.

## Night 2: hydrocarbons and ribbons, mio-1-1, about 8.5 h
- Fitted numbers as baseline, 30 min. Then three networks, 2 h each: hydrocarbons only, ribbons only, both together. Second seed of the joint one, 2 h.
- **Question:** does one network serve both, or do small-gap ribbons need their own weights or longer range?
- E45 warns that longer training alone gained nothing on paths. The new parts are system size, small gaps and shorter supports.

## Night 3: xTB, about 8 h, only after the daytime check
- **Daytime check:** export H, S and orbitals from tblite (Python package to be installed); confirm function order and that our orbitals reproduce its density. Then run the mio network on GFN2 without retraining.
- Train at fixed H: GFN2 only, 2 h; mio + GFN2 together, 3 h; mio + GFN2 with energies relative to the gap centre and no element or distance input, 3 h. Hold out 3ob completely as the transfer test.
- Later: self-consistent GFN2. Its H also depends on atomic dipoles and quadrupoles, so our charge update is not enough.

## Success, limits and rules
- Force error below 0.005 eV/Å or 1.3 × floor on large unseen systems, 1.5 × better than the fitted numbers, all 200-geometry paths stable. Always report the worst case. For fixed-H xTB: density error against its floor.
- Limits: 6 GB RAM per process, 12 GB RAM and 16 GB GPU memory for all together (the desktop needs the rest); stop below 2.5 GB free RAM; stop a run after 45 min without improvement.
- Results go to `LABBOOK.md` from E53, weights stay in `debug/`, no commits unless you ask.

## Your decisions
1. Which project gets the GPU tonight: this one or the invPPAFM scale night?
2. Approve 12 GB RAM and 16 GB GPU memory in total for parallel runs?
3. Approve the changed network inputs in the last xTB run? The other runs need no new inputs.
4. May I install `tblite` into `~/venvs/ML`?
5. Can you copy `debug/omm_local/npy/` from the other computer? Without it I must first retrain the present mio network as the comparison.
