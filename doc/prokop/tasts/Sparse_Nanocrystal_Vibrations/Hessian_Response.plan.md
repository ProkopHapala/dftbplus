# Sparse vibration response: implementation and parity gates

Source: [Astra review](../../chats/GPU_opt_GeminiNeon.md#astra-63).
The target is time per accurate electronic response, not frozen-force
throughput. Keep the existing cold reference and the trajectory solver.
Use the same geometry, SK pack, mask, charge convention and units for A/B.
Print the device, settings and raw errors. Stop on a failed or unavailable
gate; never substitute an easier reference or enlarge a tolerance.

## P0. Isolate independent displacements

1. On SiH4, snapshot a converged center. Use the actual restore, set_coords,
   scc and forces path at h=0.02 Angstrom. Repeat Si and H displacements
   in forward, reversed and interleaved order, including reversed signs.
2. Compare each force and raw -(F+ - F-)/(2h) column before symmetry or
   projection. Require finite, nonzero response and identical repeats on
   the same device. Record the pre-change failure.
3. Make central restore invalidate trajectory predictor history. Check
   against BoldDmm from the same center. Run existing chained BoldXtrDmm
   and fixed-q batch parity tests separately. Do not change FIRE or MD.

## P1. Establish references

1. Compare independent bold, cold fixed-q and cold SCC on the same columns.
   For cold SCC explicitly forget the projector; a warm step is not SCC.
2. On SiH4 then Si10H16 compare raw asymmetry, translation sum, rigid
   rotations at a minimum and non-rigid frequencies against DFTB+ at the
   same minimum. Keep H/S-only pruning off. Report both signed soft modes
   and stretch errors. Use existing parity gates; do not infer frequency
   accuracy from a column norm. Record the h versus h/2 numerical floor.

## P2. Measure locality before choosing a patch

1. For separate Si interior, Si surface and H directions, measure odd
   responses of H_SK, S, K, W, q and F at fixed q and full SCC. For blocks
   use max(distance of either endpoint to displaced atom); report the
   fraction of squared norm outside each radius and the absolute norm.
2. Check bins recover the full norm and bare H/S changes are incident only.
   Keep explicit and induced electrostatics separate. Do not select a
   cutoff until the tails and unpruned column errors justify it.

## P3. Low-rank perturbation

1. Gather the active AO rows E of one atom (1 or 4 lanes), represent dS
   and dH_SK as E U^T + U E^T, counting the diagonal block only once.
2. Cache Z=S^-1, B=Z H_scc, P=KS. Apply dB=Z(dH-dS B) using skinny factors;
   do not materialize dZ. Include changes of the SCC overlap shift and
   gamma separately. Compare against centered inverse and B differences
   on complete masks first, then measure truncation error independently.

## P4. Fixed-charge tangent solve

1. Enforce d(KSK-K)=0 with the metric term -K dS K and occupied-virtual
   rotations. Solve d(HKS-SKH)=0. Check dTr(KS)=0, symmetry and residual
   against cold fixed-q FD. Check dW and force columns as well as dK.
2. Keep f32 matrix operations and persistent workspaces. Bound iterations,
   reject nonfinite or divergent states, and stop at the measured floor.
   Only try Chebyshev after verifying the operator and spectral interval.

## P5. Screening and acceptance

1. Include dV=(d gamma) Delta q + gamma dq and the Mulliken overlap term.
   Reuse the central charge response operator across directions. Enforce
   charge conservation and check the screened residual against cold SCC.
2. Repeat P0/P1 with the new path opt-in. Compare full spectra on the
   small cages before promotion. Benchmark only bounded columns on larger
   particles, release build, one CPU thread, GPU event and wall timings,
   separating setup and central SCC from per-direction work.

All runs are foreground, unfiltered and under one minute. No full R10+
Hessians. Keep generated artifacts in the repository-root debug directory.

## Final parity status

GTX 1650, full masks, h=0.02 Angstrom, no H/S pruning. P0 SiH4 reversed-order force difference 1.639e-3 Ha/Angstrom to zero. DFTB+ SecondDerivatives with same step and SK pack, same masses via plot_vib_parity.py, sorted modes 7 onward. Cold, bold, screened RMS (cm^-1) respectively: SiH4 Gate F matsci-0-3 (not reoptimized) 0.868, 13.133, 0.095; Si10H16 pbc-0-3 DFTB+ optimized from data/xyz/Si10_H.xyz 0.395, 24.101, 0.350. Screened maximum errors 0.126 and 0.633 cm^-1. Relative symmetrized Hessian errors vs DFTB+ 6.25e-5 and 3.91e-4. No rigid-mode projection; Si10H16 lowest signed frequency -4.95 vs -4.70 cm^-1. Cold and bold used default TC2/NS; response used 1e-6 for both. This is not a solver ranking at identical central tolerances. P2 locality Si10H16: SCC x displacement H index 10 leaves 13.845% squared dK norm outside 4 Angstrom, but 0.066% squared dF; both chosen Si sites (0,1) are surface sites, no interior benchmark. P3 incident formula verified on complete masks only. P4 default projector accuracy stalled residual at 2.91e-5. P5 projected heavy-ball (step 0.25, momentum 0.5) 32 updates on SiH4, 64-72 on Si10H16. No acceleration established; release timing, truncated masks, interior sites, larger particles, reuse of screening preconditioners still open.
