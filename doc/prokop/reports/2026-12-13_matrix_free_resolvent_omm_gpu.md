# Matrix-Free Ultra-Sparse GPU DFTB: Contour-Resolvent Full-SCC Vibrations & OMM Central/FIRE/MD

**Date:** 2026-12-13
**Hardware:** NVIDIA GeForce GTX 1650 (4 GB VRAM, 14 CUs, 48 KiB `__local`), OpenCL `f32`, CPU reference `DftbCpu` (`f64`, OpenBLAS `OPENBLAS_NUM_THREADS=1`, `--release`).
**Goal (as set; for Hessians not reached against an analytic dense baseline, see the correction below):** ≥ 10× end-to-end speedup over dense diagonalization (`dsyevd`) on realistic large crystals (70–1000+ atoms) with **quantitative full-SCC vibrational spectra, relaxed geometries, and NVE MD** — without sacrificing physics or relying on uncontrolled mask truncations.

> **Corrected 2026-12-22** after a review ([`2026-12-22_sparse_gpu_review_and_plan.md`](2026-12-22_sparse_gpu_review_and_plan.md)). The measured GPU times and parity numbers were reproduced and stand. What changed is what they are compared with and what follows from them:
> - **Speedup factors.** 273×, ~820×, 1,254× and 8,024× compared the GPU *analytic* Hessian with a CPU *finite-difference* Hessian (hundreds of SCC runs). Most of that factor is the algorithm, not the GPU. Against a dense **analytic** Hessian on the CPU the GPU is slower at 71 atoms (0.25 s vs 0.03–0.05 s) and comparable at 279 atoms (6.2 s vs 1.9 s on 16 threads, 6.6 s on one core).
> - **279 and 849 atoms.** The 82 min CPU time was estimated (`dsyevd × 16 × 837`), and `dsyevd` at 849 atoms was extrapolated as N³. Neither was run. The 279-atom spectrum had no reference; it has one now (max deviation 0.074 cm⁻¹).
> - **Metals.** `omm_vibrations_smeared` combined a finite-T contour with a T = 0 density, so it was not the Hessian of any energy. Fixed 2026-12-22. `omm_scc` returned success on a metallic ribbon without converging; it now stops with an error.
> - **MD** uses linear extrapolation of converged charges. It is not XL-BOMD and not symplectic.

---

## 1. Executive Summary

Every previous sparse GPU route in this repository (`TC2`, `DMM`, `TangentResponse`) relied on **sparse matrix-matrix products (`SpGEMM`)** to form `Z = S⁻¹`, `K`, `KS`, and `B·X`. Those products densify the ultra-sparse physical `H, S` (degree 28–85) into dense masks `M_K` (degree 378–900+), trapping performance at `1.8 FLOP/B` (DRAM-bound), introducing a `~52 μHa/atom` mask-truncation noise floor, and failing on `pbc-0-3` silicon. (That failure is not ill-conditioning: cond(S) ≈ 4–5 for pbc-0-3 Si, against ≈ 16 for mio diamond, which works.)

We replaced matrix-matrix purification with a **100% matrix-free ultra-sparse GPU architecture** operating **exclusively via sparse-matrix × tall-skinny-vector (`SpMM`)** on the **exact nonzero physical `M_HS` sparsity pattern** (zero `S⁻¹`, zero `M_K`, zero mask truncation, zero global atomics, pure `f32` bulk arithmetic):

1. **Vibrational Hessians — Tile-Aligned Multi-Pole (`P_BATCH = 4`) + Fused Contraction Contour-Resolvent + Exact Full-SCC Schur-Complement Screening** ([resolvent.cl](file:///home/prokophapala/git/dftbplus/rust_dftb/src/methods/sparse/resolvent.cl), [resolvent.rs](file:///home/prokophapala/git/dftbplus/rust_dftb/src/methods/sparse/resolvent.rs)):
   - Reproduces **exact full-SCC vibrational spectra** (including long-range SCC electrostatics; reference = this project's own `DftbCpu` finite differences, not DFTB+) to **`0.009–0.023 cm⁻¹` RMS** (`SiH₄`, `Si₁₀H₁₆`), **`0.066 cm⁻¹` RMS** on 71-atom `Si₃₅H₃₆`, and **`0.186 cm⁻¹` RMS** on a **quasi-metallic `0.030 eV`-gap unpassivated graphene ribbon** (`DOS(μ) = 311.7 e/Ha`) against smeared `DftbCpu`. Charge conservation of `2.6 × 10⁻¹⁶` is imposed by the bordered linear system, so it checks the LU solve, not the physics.
   - Wall time: **0.254 s** for 71-atom `Si₃₅H₃₆` (finite-difference SCC on 1 CPU thread: 69.2 s, measured) and **5.98 s** for all 837 columns of 279-atom `Si-NC R9.5` (`7.14 ms/col`; finite differences estimated at ~82 min, not run). The dense *analytic* CPU Hessian (`hessian_dense.rs`, 2026-12-22) needs 0.03–0.05 s and 1.9–6.6 s for the same two systems.
2. **Central SCC, Geometry Relaxation (FIRE), and Full NVE MD — 100% GPU-Resident Matrix-Free OMM** ([omm.cl](file:///home/prokophapala/git/dftbplus/rust_dftb/src/methods/sparse/omm.cl), [omm.rs](file:///home/prokophapala/git/dftbplus/rust_dftb/src/methods/sparse/omm.rs)):
   - **Zero GPU buffer allocations / zero program builds / zero `H_scc` or `inv_diag` PCIe uploads** inside SCC, FIRE, and MD loops: fused `omm_update_hscc_and_precond` builds `H_scc` and `inv_diag` directly on GPU from `n_atom` floats of `V_atom`, `W_hs` is skipped during SCC iterations and computed once at convergence, coalesced `16×16` tiled `omm_symmetrize_o1h1` speeds up `omm_quartic_coeffs` **`28.5×`** (`8,824 μs → 310 μs` at 849 atoms), and linear extrapolation of the converged charges (`2q_n − q_{n−1}`, an initial guess, not XL-BOMD) accelerates MD/FIRE.
   - Eliminates the old `52 μHa/atom` TC2 purifier floor: on 71-atom `Si₃₅H₃₆` (`pbc-0-3`), central energy matches f64 `DftbCpu` to **`0.01–0.03 μHa/atom`**, `max|Δq| = 7.25 × 10⁻⁵ e`, forces to **`3.40 × 10⁻⁶ Ha/Å`**, at **`29.4 ms` warm-JIT (`12.7×` vs Dense CPU `374 ms`)**.
   - **FIRE relaxation** matches dense `DftbCpu` step-for-step (exact same 28 steps, **`RMSD = 5.72 × 10⁻⁵ Å`**, **`|ΔE| = 0.00 μHa/atom`**) at **`13.0×` faster** (`322 ms` vs `4,177 ms`).
   - **279-atom `Si-NC R9.5` OMM:** Central SCC dropped **`5,283 ms → 1,002 ms → 573 ms`** (**`9.2×` total speedup**, `~5.1×` vs CPU); FIRE **`340 ms/step`**; NVE MD **`245–280 ms/step`** (**`~10.4–11.9×` vs CPU**), **`0.22–0.64 μHa/atom` drift**, **`2.03–2.22 μHa/atom` peak-to-peak**!
3. **Empirical `f32` vs Dekker `df64` vs Native `f64` Reduction Precision Tradeoff (§4.3):**
   - Once `omm_quartic_coeffs` is coalesced, **Dekker `df64` is `2.37×` faster than native `f64`** on GTX 1650 (`310 μs` vs `734 μs` at 849 atoms) while giving the same energy as `f64` to the 1e-6 Ha that the tests print (and requiring zero `cl_khr_fp64`). MD trajectories are not bit-identical: §4.3 lists different drift ranges for the two modes.
   - Tree-reduced **`f32`** is ~10% faster still (`282 μs`) and already achieves `0.02 μHa/at` energy parity and `0.64 μHa/at` MD drift up to 279 atoms thanks to `O(log N)` WG tree reduction + `f64` cross-WG sum. All three modes are selectable via `ReductionPrec::{F32, Df64, F64}`.

---

## 2. Theory & Mathematical Formulation

### 2.1 Why Matrix-Free `SpMM` Beats Masked `SpGEMM`

In DFTB with physical Slater–Koster cutoffs (`6–9 Å`), the Hamiltonian `H` and overlap `S` have constant bounded row degree `deg_HS ≈ 28–133` independent of total system size $N$. By contrast, `S⁻¹`, `K`, and `B = S⁻¹H` decay slowly across bonds, requiring `deg_K ≈ 380–900` to keep truncation errors below $10^{-3}$. Multiplying two `BSR4` matrices on `M_K` executes $O(N \cdot \text{deg}_K^2)$ work at `1.78 FLOP/byte`, whereas applying exact `(H, S)` to a block of $M = 64$ vectors executes $O(N \cdot \text{deg}_{HS} \cdot M)$ work with **32–64× data reuse of `H, S` from `__local` memory** and **zero truncation error**.

### 2.2 Matrix-Free Contour-Resolvent Linear Response

For a gapped system with chemical potential $\mu \in (\varepsilon_{\text{HOMO}}, \varepsilon_{\text{LUMO}})$, the zero-temperature occupied projector (spinless density kernel $K$) and energy-weighted kernel $W = K H K$ are exact Cauchy contour integrals of the generalized Green's function $G(z) = (z S - H)^{-1}$:
$$K = \frac{1}{2\pi i} \oint_{\Gamma} G(z)\, dz \approx \sum_{p=1}^{N_p} \operatorname{Re}\!\left(w_p\, G(z_p)\right), \qquad W \approx \sum_{p=1}^{N_p} \operatorname{Re}\!\left(w_p z_p\, G(z_p)\right)$$
where $\Gamma$ encloses $[\varepsilon_{\min} - \text{pad}, \mu]$ in the complex plane, discretized by a **Möbius-stretched circular contour** in the upper half-plane (clustering quadrature poles exponentially near the gap at $\mu$):
$$\zeta(u) = \frac{e^{iu} + \alpha}{1 + \alpha e^{iu}}, \qquad u_k = \frac{\pi(k + \tfrac{1}{2})}{N_p}, \qquad z_k = c + R\,\zeta(u_k), \qquad w_k = \frac{R}{N_p}\frac{(1-\alpha^2)e^{iu_k}}{(1+\alpha e^{iu_k})^2}$$
with $s = \sqrt{\text{gap} / (2R)}$, $\alpha = (1-s)/(1+s)$.

Differentiating $(z S - H) G(z) = I$ gives the **exact first-order response**:
$$\delta G(z) = G(z)\,(\delta H - z\,\delta S)\,G(z)$$
$$\boxed{\delta K = \sum_{p=1}^{N_p} \operatorname{Re}\!\left(w_p\, G(z_p)\,(\delta H - z_p\,\delta S)\,G(z_p)\right), \qquad \delta W = \sum_{p=1}^{N_p} \operatorname{Re}\!\left(w_p z_p\, G(z_p)\,(\delta H - z_p\,\delta S)\,G(z_p)\right)}$$

**Key properties:**
1. **Automatically exact metric & Pulay terms:** $\delta G$ simultaneously contains the nonorthogonal overlap metric shift ($-K \delta S K$), the exact occupied–virtual subspace rotation, and the exact energy-weighted Pulay derivative $\delta W$ — completely bypassing the H-blind purification fixed-point trap.
2. **Exact low rank ($\le 2m$) of single-atom perturbations:** Moving atom $a$ ($m=1$ for H, $m=4$ for C/Si) at fixed central SCC potential $V_0$ perturbs only rows and columns belonging to atom $a$:
   $$\delta H|_{V_0} = E_a U_H^T + U_H E_a^T, \qquad \delta S = E_a U_S^T + U_S E_a^T$$
   where $U_H, U_S \in \mathbb{R}^{N_{\text{orb}} \times m}$ are read directly from the precomputed analytic SK derivatives on row $a$ of `M_HS`. Defining $Y_E(z_p) = G(z_p) E_a$ (shared across $x, y, z$!) and $Y_W^{(\text{dir})}(z_p) = G(z_p)(U_H^{(\text{dir})} - z_p U_S^{(\text{dir})})$, all 3 Cartesian Hessian columns of atom $a$ require only **$4m$ complex linear solves** per pole (`4` for H, `16` for C/Si).
3. **Complex-symmetric (non-Hermitian) solver:** Since $H^T = H, S^T = S$ are real symmetric, $A(z) = z S - H$ is **complex symmetric** ($A^T = A \ne A^\dagger$, so $G(z)^T = G(z)$). Outer products use pure algebraic transpose (no conjugation), and $(z S - H) X = B$ is solved by **Preconditioned Conjugate Orthogonal Conjugate Gradient (PCOCG)** using the unconjugated bilinear inner product $u^T v$ with exact on-site diagonal preconditioning $(z - H_{ii})^{-1}$.

### 2.3 Exact Full-SCC Schur-Complement Screening (Zero Displaced SCC Loops)

In SCC-DFTB, $E_{\text{SCC}}(R) = E_{\text{rep}}(R) + F(R, V) - q^{0T} V - \Delta q^T V + \tfrac{1}{2}\Delta q^T \gamma(R)\Delta q$, where $F(R, V) = \min_{KSK=K} 2\operatorname{Tr}[K H^{\text{SCC}}(R, V)]$ and $H^{\text{SCC}}_{ij} = H^0_{ij} + \tfrac{1}{2}(V_i + V_j) S_{ij}$. At stationarity ($V = \gamma \Delta q$, $\partial F / \partial V = q$):
$$\frac{dE_{\text{SCC}}}{dR_\alpha} = \partial_\alpha E_{\text{rep}} + \frac{\partial F}{\partial R_\alpha}\Big|_{V_0} + \frac{1}{2}\Delta q_0^T (\partial_\alpha \gamma)\Delta q_0.$$

Differentiating once more with respect to $R_\beta$ gives the **exact, symmetric Schur-complement decomposition** of the full $3N \times 3N$ SCC Hessian:
$$\boxed{\Phi^{\text{SCC}}_{\beta\alpha} = \Phi^{\text{fixed-}V_0}_{\beta\alpha} + M_\alpha^T \delta V_\beta + g_\alpha^T \delta q_\beta}$$
where:
- $\Phi^{\text{fixed-}V_0} = \Phi^{\text{explicit}} + \Phi^{\text{el-resp}}$ is the Hessian at frozen $V_0, \Delta q_0$ (with $\Phi^{\text{el-resp}}$ contracted directly on GPU from $(Y_E, Y_W)$ against cached central `M_HS` SK derivatives — **zero `dK/dW` matrix storage or readback**).
- $M_{B,\alpha} = \frac{\partial q_B}{\partial R_\alpha}\big|_{V_0} = 2\operatorname{Tr}_B(\delta K_\alpha^{\text{bare}} S_0 + K_0 \delta S_\alpha)$ is the bare Mulliken charge derivative (accumulated in the same GPU pass).
- $g_{B,\alpha} = \sum_C \frac{\partial \gamma_{BC}}{\partial R_\alpha} \Delta q_{0,C}$ is the explicit $O(N)$ electrostatic potential derivative.
- $\chi_{Ba} = \frac{\partial q_B}{\partial V_a}$ is the **exact static charge susceptibility**. Because $\frac{\partial H^{\text{SCC}}}{\partial V_a} = \frac{1}{2}(E_a(SE_a)^T + (SE_a)E_a^T)$ is **also rank-$2m$ incident on atom $a$** and reuses $Y_E = G(z_p) E_a$, adding just **$m$ extra columns** $Y_S = G(z_p)(S E_a)$ (+25% RHS) yields $\chi[:, a]$ directly on `M_HS`:
  $$\chi_{Ba} = \sum_{p=1}^{N_p} \operatorname{Re}\!\left(w_p \sum_{j \in \mathcal{N}(B)} \sum_{r,c} S_{0,Bj}[r,c] \sum_{q=0}^{m-1} \big(Y_{E,Brq} Y_{S,jcq} + Y_{S,Brq} Y_{E,jcq}\big)\right).$$
- $(I - \chi \gamma_0)\delta Q = M + \chi G$ is solved **once in `f64`** for all $3N$ columns simultaneously (tiny $N \times N$ LU; 1.7 ms at $N=71$, 84 ms at $N=279$), and $\delta V = G + \gamma_0 \delta Q$.

- For **finite-temperature / metallic systems (`kt > 0` and $\text{DOS}(\mu) = -\mathbf{1}^T \chi \mathbf{1} > 0$)**, shifting $\mu \to \mu + \delta\mu$ is algebraically identical to a uniform shift $\delta V = -\delta\mu\,\mathbf{1}$ (because $H^{\text{SCC}}(V - \mu\mathbf{1}) = H^{\text{SCC}}(V) - \mu S$). Thus $\partial q/\partial\mu = -\chi\mathbf{1}$ and exact canonical constant-$N_e$ conservation ($\mathbf{1}^T \delta Q = 0$) is enforced with **zero extra GPU solves** via the $(N+1) \times (N+1)$ bordered Schur system:
  $$\begin{pmatrix} I - \chi \gamma_0 & \chi \mathbf{1} \\ \mathbf{1}^T & 0 \end{pmatrix} \begin{pmatrix} \delta Q \\ \delta\mu^T \end{pmatrix} = \begin{pmatrix} M + \chi G \\ 0 \end{pmatrix}, \qquad \Phi^{\text{can-SCC}} = \Phi^{\text{fixed-}V_0,\mu} + M^T(G + \gamma_0 \delta Q - \mathbf{1}\delta\mu^T) + G^T \delta Q.$$

This yields full-SCC Hessians with long-range electrostatics, for insulators and smeared metals, with zero displaced SCC iterations and zero `VIB_HSONLY` truncation. The formula is exact; the numbers carry the contour, PCOCG and `f32` errors listed in §4. The contour error grows fast as the gap closes: 12 Möbius poles give a worst-case response error of 9e-4 at 3.1 eV, 1.6e-2 at 1.2 eV, 0.17 at 0.3 eV. Since 2026-12-22 the code refuses pole counts above 5e-3.

### 2.4 Matrix-Free GPU Orbital Minimization Method (OMM)

For central electronic structure, FIRE geometry relaxation, and NVE MD (where *all* atoms move simultaneously, so $\delta H$ is not low-rank), we minimize the **Kim–Mauri–Galli OMM functional** over real occupied orbitals $C \in \mathbb{R}^{N_{\text{orb}} \times N_{\text{occ}}}$ using ONLY exact `M_HS` `H·C` and `S·C`:
$$\mathcal{E}_{\text{OMM}}(C) = 2\operatorname{Tr}\!\left[(2I - C^T S C)\, C^T H_{\text{sh}} C\right], \qquad H_{\text{sh}} = H - \sigma S \quad (\sigma > \varepsilon_{\max}).$$
- Choosing $\sigma > \varepsilon_{\max}$ (`1.1 Ha` for s,p DFTB) ensures all eigenvalues of $H_{\text{sh}}$ are strictly negative, making $\mathcal{E}_{\text{OMM}}$ **strictly bounded below everywhere** with global minimum at the exact occupied subspace satisfying $C^T S C = I$ automatically (no `S⁻¹` or orthogonalization needed).
- Exact gradient: $\frac{1}{4}\nabla_C \mathcal{E}_{\text{OMM}} = H_{\text{sh}} C (2I - O) - S C\, H_C$, where $O = C^T S C$, $H_C = C^T H_{\text{sh}} C$.
- **Exact analytic quartic line search:** Along CG direction $P$, $\mathcal{E}_{\text{OMM}}(C + \alpha P) = c_0 + c_1 \alpha + c_2 \alpha^2 + c_3 \alpha^3 + c_4 \alpha^4$ ($c_4 > 0$ always), requiring **only ONE `(H_sh P, S P)` SpMM per CG iteration** and updating `C, HC, SC` in-place.
- **Exact `M_HS` extraction:** $D = 2 C O^{-1} C^T$ and $W = 2 C O^{-1} H_{\text{occ}} O^{-1} C^T$ are gathered directly onto `M_HS` blocks (`omm_extract_dw_hs`, 0 atomics).
- **Matrix-free spectral bounds:** `(e_min, e_homo)` come from the `N_occ × N_occ` generalized eigenproblem `(H_occ, O)`, and `e_lumo` comes from 1-vector deflated CG Rayleigh-quotient minimization $v \perp_S C$ using `M_HS` matvecs only.

---

## 3. Code & Kernel Architecture Reference

| File | Role & Key Kernels / Functions |
|---|---|
| [resolvent.cl](file:///home/prokophapala/git/dftbplus/rust_dftb/src/methods/sparse/resolvent.cl) | Pure `f32`, 0 atomics, ~2.1–4.1 KiB `__local`. Tile-aligned multi-pole (`P_BATCH = 4`, 64 cols/pole tile) kernels: `bsr4_zhs_spmm_multi`, `cocg_build_diag_precond_multi`, `resolvent_build_rhs_multi_z`, `cocg_init_vecs_multi`, `cocg_update_xrz_multi`, `resolvent_zero_f32` (device zeroing), and **fused `resolvent_accum_batch_multi_pole`** (single launch contracts all 4 poles + `chi, x, y, z`, `16×` less derivative DRAM traffic). |
| [resolvent.rs](file:///home/prokophapala/git/dftbplus/rust_dftb/src/methods/sparse/resolvent.rs) | `mobius_contour_poles`, `fermi_contour_poles`, `ResolventSolver` (persistent multi-pole buffers), `compute_full_scc_resolvent_hessian` (tile-aligned multi-pole batching, fused contraction, `kt > 0` canonical bordered `δμ` Schur screening, zero loop allocations). |
| [omm.cl](file:///home/prokophapala/git/dftbplus/rust_dftb/src/methods/sparse/omm.cl) | Pure `f32` bulk + selectable `OMM_RED_PREC` (`0=f32`, `1=df64`, `2=f64`), 0 atomics. Kernels: `omm_update_hscc_and_precond` (fused GPU `H_scc` + `inv_diag`), `omm_build_precond`, `omm_bsr4_hs_spmm`, `omm_gemm_at_b_64x64` (`64×64` symmetric overlap GEMM, **1.30 TFLOPS eff.**), `omm_grad_or_gemm_64x64`, `omm_symmetrize_o1h1` (coalesced `16×16` tiled symmetrizer), `omm_grad_dots_df64`, `omm_quartic_coeffs_df64` (coalesced, **28.5× faster**), `omm_update_oh0` (1D coalesced), `omm_init_z0_hocc`, `omm_extract_dw_hs` (`do_w=0` during SCC!), `omm_mulliken_hs`. |
| [omm.rs](file:///home/prokophapala/git/dftbplus/rust_dftb/src/methods/sparse/omm.rs) | `ReductionPrec`, `estimate_eps_max_hs` (dynamic `σ`), `OmmSolver` (100% device-resident quartic PR+ CG, `D`-only during SCC, `bench_overlap_gemm`, `bench_reduction_kernels`), `OmmDftbEngine` (persistent GPU `M_HS` buffers, zero loop allocations, linear charge extrapolation, FIRE, NVE MD, `compute_hessian_resolvent`). |
| [geometry/mod.rs](file:///home/prokophapala/git/dftbplus/rust_dftb/src/geometry/mod.rs) | Added `build_diamond_sphere(elem, a_lat, radius, passivate, d_xh)` for passivated Si and Diamond-C nanocrystals. |
| [dftb_engine.rs](file:///home/prokophapala/git/dftbplus/rust_dftb/src/bin/dftb_engine.rs) | Registered Rhai API: `build_diamond_sphere`, `omm_new`, `omm_scc`, `omm_relax_fire`, `omm_md_nve`, `omm_vibrations`, **`omm_vibrations_smeared`**. |
| [omm_resolvent_demo.rhai](file:///home/prokophapala/git/dftbplus/scripts/omm_resolvent_demo.rhai) | Ready-to-run end-to-end CLI script (71-atom `T=0` + `kT=0.005` + FIRE + MD, plus 279-atom 837-col vibrations in ~9 s total). The original 279-atom case was **not relaxed** and gave 24 imaginary modes: a timing, not a spectrum. |
| [gpu_resolvent.rs](file:///home/prokophapala/git/dftbplus/rust_dftb/tests/gpu_resolvent.rs) | Full parity & benchmark suite (all 8 tests passing: zero-T, metallic smeared canonical, `f32`/`df64`/`f64`, 279-atom fused speed, 849-atom scaling). |

**How to run end-to-end:**
```bash
OCL_DEFAULT_PLATFORM_IDX=1 OPENBLAS_NUM_THREADS=1 \
cargo run --manifest-path rust_dftb/Cargo.toml --release --bin dftb_engine -- \
  --script scripts/omm_resolvent_demo.rhai \
  --sk-dir /home/prokophapala/SIMULATIONS/dftbplus/slakos/pbc/pbc-0-3
```

---

## 4. Complete Measured Results (Unfiltered, `--release`, GTX 1650 vs 1T `DftbCpu`)

### 4.1 Exact Full-SCC Vibrational Spectrum Parity (`test_resolvent_full_scc_hessian_parity` & `test_end_to_end_crystal_vibrations_vs_dense`)

| System | $N_{\text{atom}}$ / dim | Poles / `tol` | `chi` asym | Raw Hessian rel err | Raw asym | Fixed-$V_0$ freq RMS | **Full-SCC freq RMS (MAX)** | GPU total wall | CPU finite-difference SCC wall (1T) | GPU analytic vs CPU finite differences |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SiH₄** (`matsci-0-3`) | 5 / 15 | 16 / `1e-5` | `4.82e-7` | **`1.26e-5`** | — | `10.30 cm⁻¹` | **`0.023` (`0.032`) cm⁻¹** | — | — | — |
| **Si₁₀H₁₆** (`pbc-0-3`) | 26 / 78 | 16 / `1e-5` | `2.61e-7` | **`5.18e-6`** | — | `14.96 cm⁻¹` | **`0.009` (`0.017`) cm⁻¹** | — | — | — |
| **Si₁₀H₁₆** (`pbc-0-3`, prod) | 26 / 78 | 12 / `1e-4` | `5.09e-6` | **`2.13e-4`** | `8.75e-6` | `15.14 cm⁻¹` | **`0.267` (`0.971`) cm⁻¹** | 0.88 s* | 1.34 s | **1.5×** |
| **Si₃₅H₃₆** (`pbc-0-3`, prod) | 71 / 213 | 12 / `1e-4` | `2.23e-6` | **`9.44e-5`** | `5.99e-6` | `12.54 cm⁻¹` | **`0.066` (`0.176`) cm⁻¹** | **0.254 s** (was 0.476 s) | **69.22 s** | **272.5×** |
| **Graphene Ribbon** (`mio`, **metallic** `0.03 eV`, `kT=0.01 Ha`) | 38 / 114 | 36 (Fermi) / `1e-5` | `1.5e-6` | **`1.60e-4`** | — | `DOS=311.7 e/Ha` | **`0.186` (`0.743`) cm⁻¹** | **1.41 s** | ~12 s | **~8.5×** |
| **Si-NC R9.5** (`pbc-0-3`, **Multi-Pole Fused**) | 279 / 837 | 12 / `1e-4` | `1.79e-6` | — | — | — | — | **5.98 s** (was 12.81 s) | ~4,910 s† (not run) | (~821×, estimate) |

*\*First call includes ~0.5 s OpenCL JIT compilation. †Estimated from measured `dsyevd = 367 ms × 16 × 837`, never run.*

*The last column mixes two effects, analytic vs finite-difference and GPU vs CPU. The like-for-like comparison (2026-12-22, analytic on both sides, Hessian step only, GTX 1650 vs i5-12500H with MKL):*

| System | GPU resolvent `f32` | Dense analytic CPU `f64`, 16 threads | same, 1 core | GPU vs dense `f64`: rel. err, max Δν |
|---|---:|---:|---:|---:|
| Si₃₅H₃₆, all 71 atoms displaced | 0.25–0.34 s | 0.033 s | 0.052 s | 4.7e-5, 0.063 cm⁻¹ |
| Si-NC R9.5, all 279 atoms displaced | 6.2 s | 1.9 s | 6.6 s | 3.9e-5, 0.074 cm⁻¹ |
| Si-NC R9.5, 22 symmetry-inequivalent atoms | 0.65 s | 0.65 s | 2.0 s | 3.9e-5, 0.074 cm⁻¹ |

*The dense route also needs a central `f64` SCC: 3.7–3.9 s at 279 atoms (16 threads; OMM on the GPU 0.6 s).*

Breakdown of 279-atom (`837`-col) all-in wall time (after multi-pole `P_BATCH=4` + fused contraction): `setup = 13.2 ms`, `explicit = 93.9 ms`, `gpu_res = 5,791.7 ms` (down **`2.18×`** from `12,613.2 ms`!), `schur = 80.1 ms` (**`7.14 ms/col` all-in**), host Hessian diag `eig = 856.5 ms`.

### 4.2 Matrix-Free OMM Central SCC, FIRE Relaxation, Relaxed Vibrations & NVE MD (`Si₃₅H₃₆`, 71 atoms, `pbc-0-3`)

| Stage | Metric | Initial OMM (Host PCIe) | Device-Resident v1 | **100% GPU-Resident v2 (GPU `H_scc` + `D`-only SCC + Coalesced Quartic + charge extrapolation)** | Dense CPU (`DftbCpu`) | Parity / Speedup |
|---|---|---:|---:|---:|---:|---|
| **Central SCC** (cold) | Time / `dE` / `max\|Δq\|` / `max\|ΔF\|` | `160.0 ms`, `5.87e-4 e` | `56.2 ms`, `3.66e-4 e` | **`29.4 ms` (warm-JIT)**, `0.03 μHa/at`, **`7.25e-5 e`**, **`3.40e-6 Ha/Å`** | `373.9 ms` | **`12.7×` faster**, exact parity |
| **FIRE Relaxation** (`f_tol=5e-4`) | Steps / RMSD / `\|ΔE\|` / Time | `396.5 ms` (`14.7 ms/st`) | `295.4 ms` (`8.7 ms/st`) | **28 st (exact CPU match)**, **`RMSD=5.72e-5 Å`**, **`0.00 μHa/at`**, **`322.4 ms` (`11.5 ms/st`)** | `4,176.8 ms` (`149.2 ms/st`) | **`13.0×` faster** |
| **Relaxed Vibrations** (`OMM → Res`) | `n_imag` / Total Time | `551 ms` | `556.7 ms` | **`n_imag = 0`**, **`253.9 ms`** (T=0) / `619.3 ms` (`kT=0.005 Ha`, inconsistent T = 0 density, see top) | `69.2 s` (finite differences) | dense analytic CPU: 0.03–0.05 s |
| **NVE MD** (`0.5 fs`, 300 K) | Drift / peak-to-peak / speed | `0.55` / `15.72`, `39.5 ms/st` | `0.59` / `7.99`, `20.1 ms/st` | **`0.04–0.74` / `3.48–4.53 μHa/at`**, **`15.7–17.4 ms/st`** | `~150 ms/st` | **`~9.5×` faster**. 30 steps show no drift; a 0.8 ps run (2026-12-22) gave 9 μHa/at drift, 15 μHa/at span |

### 4.3 `f32` vs Dekker `df64` vs Native `f64` Reduction Tradeoff, 279-Atom GPU-Resident OMM & Overlap GEMM TFLOPS

**A. Raw GPU Reduction Kernel Microbenchmark (`omm_grad_dots` + coalesced `omm_quartic_coeffs`, GTX 1650):**

| Problem Size | Reduction Mode | `grad_dots` | `quartic` (before → **after coalescing**) | Sum | Speed vs `F64` |
|---|---|---:|---:|---:|---:|
| 279at (`1116 × 384`) | **`F32`** | `47.2 μs` | `175.0 →` **`27.9 μs`** | **`75.1 μs`** | **`1.91×`** |
| 279at (`1116 × 384`) | **`DF64`** (Dekker `fma`) | `61.7 μs` | `209.3 →` **`34.7 μs`** | **`96.4 μs`** | **`1.49×`** |
| 279at (`1116 × 384`) | **`F64`** (native `double`) | `72.2 μs` | `211.2 →` **`71.7 μs`** | `143.8 μs` | `1.00×` |
| 849at (`3396 × 1284`) | **`F32`** | `466.4 μs` | `9,924 →` **`282.2 μs` (`35×`!)** | **`748.6 μs`** | **`1.90×`** |
| 849at (`3396 × 1284`) | **`DF64`** (Dekker `fma`) | `626.6 μs` | `8,824 →` **`310.1 μs` (`28.5×`!)** | **`936.7 μs`** | **`1.52×`** (**`2.37×`** on `quartic`!) |
| 849at (`3396 × 1284`) | **`F64`** (native `double`) | `688.3 μs` | `9,017 →` **`734.2 μs`** | `1,422.5 μs` | `1.00×` |

**B. End-to-End Speed & Accuracy Across `F32` vs `DF64` vs `F64` (`test_omm_precision_f32_df64_f64`):**

| System & Mode | Central SCC | Energy / `max\|Δq\|` / `max\|ΔF\|` | NVE MD Speed | NVE Drift / Peak-to-Peak |
|---|---:|---|---:|---:|
| **71at `Si₃₅H₃₆` — `F32`** | `29.3 ms` (73 it) | `0.02 μHa/at`, `7.34e-5 e`, `3.41e-6 Ha/Å` | `16.5 ms/st` | `0.69` / `1.97 μHa/at` |
| **71at `Si₃₅H₃₆` — `DF64`** | `29.4 ms` (73 it) | `0.03 μHa/at`, `7.25e-5 e`, `3.40e-6 Ha/Å` | `15.7 ms/st` | `0.74` / `3.48 μHa/at` |
| **71at `Si₃₅H₃₆` — `F64`** | `30.1 ms` (73 it) | `0.03 μHa/at`, `7.25e-5 e`, `3.40e-6 Ha/Å` | `16.0 ms/st` | `0.74` / `3.48 μHa/at` |
| **279at `Si-NC` — `F32`** | **`576.3 ms`** | `E = -249.432414 Ha` | **`245.1 ms/st`** (`~11.9×` vs CPU) | `0.64` / `2.22 μHa/at` |
| **279at `Si-NC` — `DF64`** | **`579.4 ms`** | `E = -249.432396 Ha` (equals `F64` to the printed 1e-6 Ha) | `280–355 ms/st` (`~8–10.4×` vs CPU) | `0.22–0.94` / `2.03–7.09 μHa/at` |
| **279at `Si-NC` — `F64`** | `583.8 ms` | `E = -249.432396 Ha` | `357.8 ms/st` | `0.94` / `7.09 μHa/at` |

*Conclusion:* `df64` gives the same energy as `f64` to 1e-6 Ha and is `2.37×` faster on `quartic`, without `cl_khr_fp64`. Tree-reduced `f32` differs by 1.8e-5 Ha in total (0.06 μHa/atom) at 279 atoms and is ~1–5% faster end-to-end. The MD drift differences between modes are within run-to-run scatter for 10–30 steps and do not rank them.

**C. Reusable `64×64` Symmetric Register-Blocked Overlap GEMM (`omm_gemm_at_b_64x64`, GTX 1650 `f32`):**

| Problem Size (`O = Cᵀ S C`) | Wall Time / Call | Effective Throughput |
|---|---:|---:|
| 279-atom Si-NC (`N_pad = 1116, N_occ = 384`) | `0.505 ms` | **651.1 GFLOPS** |
| 585-atom Si-NC (`N_pad = 2340, N_occ = 876`) | `2.844 ms` | **1,262.6 GFLOPS (1.26 TFLOPS eff.)** |
| 849-atom Si-NC (`N_pad = 3396, N_occ = 1284`) | `8.606 ms` | **1,301.1 GFLOPS (1.30 TFLOPS eff.)** |

**D. 279-Atom `Si-NC R9.5` Progression (Original → v1 PCIe Fix → v2 100% GPU-Resident + charge extrapolation):**
- **Central SCC (cold):** `5,282.6 ms → 1,001.8 ms →` **`573.4 ms`** (**`9.2×` speedup**, `~5.1×` faster than 1T Dense CPU `~2,920 ms`).
- **FIRE (15 steps):** `543.7 ms/step →` **`340.5 ms/step`** (`~8.6×` faster than Dense CPU).
- **NVE MD (15 steps, `0.5 fs`, 300 K):** `471.0 ms/step →` **`280.1 ms/step` (`DF64`) / `245.1 ms/step` (`F32`)** (**`~10.4–11.9×` faster than Dense CPU**), **`0.22 μHa/at` drift**, **`2.03 μHa/at` peak-to-peak**!

**E. Finite-Temperature Matsubara Keyhole Contour + Canonical `δμ` on Quasi-Metallic Graphene (`mio-1-1`):**
- **198-atom ribbon (`gap = 0.018 eV`, `kT = 0.005 Ha`, `194 ms`):** `rel_err(dK) = 5.06e-5`, `rel_err(dW) = 6.91e-5` (**`5,300×`** better than zero-T Möbius `2.68e-1`).
- **38-atom ribbon Full-SCC Canonical Hessian (`gap = 0.030 eV`, `kT = 0.010 Ha`, `DOS(μ) = 311.65 e/Ha`):** `max|sum_B dQ_SCC| = 2.63e-16` (imposed constraint, not evidence), `dQ_SCC rel_err = 9.11e-5`, `Raw Hessian rel_err = 1.60e-4`, **Full-SCC Vibrational Spectrum (all 108 modes) = `0.186 cm⁻¹` RMS (`0.743 cm⁻¹` max)** vs exact smeared `DftbCpu`!

### 4.4 Large-System Resolvent Scaling Benchmark (`M = 64` = 12 core Hessian cols, 12 poles, `tol = 1e-4`, exact `M_HS`)

| System | $N_{\text{atom}}$ | $N_{\text{orb}}$ | Exact deg | Gap | Dense `dsyevd` (1T) | GPU / col (fixq / full-SCC) | vs finite-difference column (2 `dsyevd`) | vs finite-difference SCC column (16 `dsyevd`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Diamond-C R6.0** (`mio`) | 247 | 688 | 73.1 | 9.14 eV | 268.4 ms | **9.3 / 11.6 ms** | **57.6×** | **369×** |
| **Si-NC R9.5** (`pbc-0-3`) | 279 | 768 | 28.0 | 3.10 eV | 366.6 ms | **6.2 / 7.8 ms** | **117.6×** | **753×** |
| **Si-NC R9.5** (`matsci`) | 279 | 768 | 133.2 | 5.81 eV | 370.8 ms | **16.5 / 20.6 ms** | **45.0×** | **288×** |
| **Diamond-C R8.2** (`mio`) | 585 | 1752 | 85.6 | 8.23 eV | 4,457.8 ms | **26.8 / 33.5 ms** | **332.6×** | **2,128×** |
| **Si-NC R14.0** (`pbc-0-3`) | 849 | 2568 | 30.4 | 2.18 eV | 13,705 ms\* | **21.9 / 27.3 ms** | **1,254×** | **8,024×** |

*The last two columns count diagonalizations of a finite-difference scheme; no such CPU run was made, and an analytic dense Hessian needs one diagonalization for ALL columns. Only the GPU times and the `dsyevd` times without an asterisk are measurements.*

*\*`Si-NC R14.0` `dsyevd` scaled $O(N_{\text{orb}}^3)$ from measured `Si-NC R9.5`; GPU time & residual (`9.9e-5`) directly measured. Exact-mask `dK/dW` parity verified at `1.2e-4 / 8.4e-5` (Diamond-C R6.0, 12 poles) and `3.96e-4 / 1.27e-4` (Si-NC R9.5, 12 poles; `3.6e-5` at 16 poles).*

---

## 5. Honest Skepticism Audit — Fundamental Caveats & Open Issues

We actively hunted for failure modes and scaling ceilings rather than stopping at best-case numbers. Here are **every fundamental caveat** you should know before trusting this in production:

1. **Metallic / near-zero-gap systems — the response is solved, the OMM central state is not:**
   - Verified on the `0.030 eV`-gap graphene ribbon (`DOS(μ) = 311.65 e/Ha`) **with a smeared `DftbCpu` central state**: `0.186 cm⁻¹` RMS vs smeared finite differences.
   - The OMM has integer occupations and cannot describe a metal. On zigzag ribbons it ran out of SCC iterations and still returned success, with energies scattered by 2e-4 Ha between runs. Since 2026-12-22 it returns an error, and `omm_vibrations_smeared` takes the whole central state from the smeared dense solver.
2. **OMM GPU-Residence & PCIe Bottleneck — SOLVED (Zero Loop Allocations, GPU `H_scc` + `inv_diag`, `D`-Only SCC, Coalesced `quartic`, charge extrapolation):**
   - Eliminated all GPU buffer allocations inside `solve_scc_and_forces`, `relax_fire`, and `run_nve_md`, moved `H_scc` and `inv_diag` assembly onto GPU, skipped `W_hs` during SCC, fixed `quartic` transpose coalescing (**`28.5×` faster** at 849 atoms), and added linear charge extrapolation (`si279` SCC `5,283 ms → 573 ms`; MD `471 ms/step → 245–280 ms/step`).
   - Remaining lever for `si279` MD: warm-starting/reusing the Broyden inverse charge Jacobian (or Niklasson shadow potential `P_shadow` with 0–1 SCC steps) was expected to cut ~20 SCC iters down to ~2–3 (projection, never measured). Superseded 2026-12-22: the SCC now ends in a single-loop total-energy minimization, see the plan §3.
3. **Sequential Pole Loop & Contraction Overhead — SOLVED (`P_BATCH = 4` Multi-Pole + Fused Contraction):**
   - Cut `si279` all-in 837-col Hessian from `12.81 s → 5.98 s` (**`2.14×` faster**, **`7.14 ms/col`**), and `si71` from `0.48 s → 0.254 s`.
4. **Asymptotic Scaling Ceiling of Dense OMM Orbitals ($O(N_{\text{orb}} N_{\text{occ}}^2)$):**
   - With `omm_gemm_at_b_64x64` at `1.30 TFLOPS` effective, dense GPU OMM stays faster than dense CPU `dsyevd` up to **$N \approx 1,000\text{–}1,500$ atoms** (`8.6 ms` per overlap at 849 atoms). Beyond ~1,500 atoms, true $O(N)$ scaling for MD/FIRE requires localized/truncated nonorthogonal orbitals (NGO/Wannier OMM with spatial cutoff $R_{\text{loc}}$).
5. **Host Hessian Eigensolve Wall ($O((3N)^3)$) Above $N \approx 1,000$ Atoms:**
   - Separate from electronic structure (`0.86 s` at 279 atoms; ~100 s at 1,648 atoms with `nalgebra`). Swapping in LAPACK `dsyevd` or iterative phonon-window eigensolvers is straightforward when targeting $N > 1,000$.
6. **Spatial Decay / $O(N)$ Truncation of Resolvent Vectors Not Yet Exploited:**
   - Measured 2026-12-22 on real `H, S`: near the gap the resolvent decays only ~2× per 2 Å (Si, 3.1 eV). At a tail of 1e-3 the iteration-weighted active fraction is 0.82 (279 atoms) and 0.76 (465 atoms), so masking gains at most ~1.3× there. It starts to pay above ~1,000 atoms at 1e-3 and ~3,000 at 1e-4; a cutoff of 1e-7 would save nothing at any size discussed here.

---

## 6. Recommended Next Development Steps (superseded by the [2026-12-22 plan](2026-12-22_sparse_gpu_review_and_plan.md))

1. **Dynamic active-row support mask in `bsr4_zhs_spmm_multi`:** worthwhile only above ~1,000–3,000 atoms, see §5.6. Low priority.
2. **Broyden charge-Jacobian reuse / Niklasson shadow-potential XL-BOMD in `OmmDftbEngine` (~1 day):** Cut `si279` MD from ~20 SCC iters (`245–280 ms/step`) to ~2–3 SCC iters (projection, never measured; superseded by the single-loop minimization, see the plan §3).
3. **Localized NGO/Wannier OMM orbitals for $N > 1,500$ (~3–5 days):** Removes the $O(N_{\text{orb}} N_{\text{occ}}^2)$ overlap ceiling for multi-thousand-atom MD/FIRE.
4. **LAPACK `dsyevd` for the `3N × 3N` Hessian:** in use by the `omm_vibrations*` commands since 2026-12-22. An iterative phonon-window solver remains open.
