//! Persistent SCC plan: pre-built kernels and reusable scratch buffers.
//!
//! Phase 0c of the H-Bond manifest: eliminate per-iteration `Kernel::builder()`
//! calls and per-solve buffer allocations. The plan is created once for a fixed
//! `(n, n_atoms, batch)` configuration and reused across SCC solves and
//! relaxation steps.
//!
//! # Architecture
//!
//! All OpenCL `Kernel` objects are built once at construction time with the
//! plan's own scratch buffers as initial arguments. Per-call methods swap
//! buffer args via `Kernel::set_arg` and enqueue — no `Kernel::builder()` in
//! the hot loop.
//!
//! Scratch buffers are allocated once at construction and reused. The plan
//! owns all working buffers; the caller only provides the persistent inputs
//! (H0, S, gamma, q0, orb_atom) and receives the result.

use std::cell::{Cell, RefCell};

use crate::core::error::{DftbError, Result};
use crate::qmqm::gpu_runtime::{map_ocl_err, GpuRuntime};
use ocl::{Buffer, Event, Kernel, Program};

// ---- Matrix kernel source (same as gpu_matrix.rs) ----
const MATRIX_KERNEL_TEMPLATE: &str = include_str!("gpu_matrix_ops.cl");

// ---- Eigen kernel source and helpers (same as gpu_eigen.rs) ----
const GPU_EIGEN_TEMPLATE: &str = include_str!("gpu_eigen.cl");
// T08: the tiled/direct Jacobi template renders via
// gpu_eigen::render_tiled_source_cfg — no local copy needed.
const EIGEN_MAX_SWEEPS: usize = 20;
const EIGEN_PPG: usize = 8;

fn max_finite_f32(xs: &[f32], ctx: &str) -> Result<f32> {
    let mut m = f32::NEG_INFINITY;
    for (i, &x) in xs.iter().enumerate() {
        if !x.is_finite() {
            return Err(DftbError::InvalidInput(format!(
                "{ctx}[{i}]={x} non-finite"
            )));
        }
        if x > m {
            m = x;
        }
    }
    if !m.is_finite() {
        return Err(DftbError::InvalidInput(format!(
            "{ctx}: no finite values (len={})",
            xs.len()
        )));
    }
    Ok(m)
}

fn eigen_spec_params(n: usize) -> (usize, usize, usize, usize, usize) {
    if n == 0 {
        return (0, 1, 0, 0, 32);
    }
    let jn = if n % 2 == 0 { n } else { n + 1 };
    let jld = jn + 1;
    let jpair = jn / 2;
    let jround = jn - 1;
    let active = jpair * EIGEN_PPG;
    let wg = active.next_power_of_two().max(32).min(1024);
    (jn, jld, jpair, jround, wg)
}

fn eigen_render_source(n: usize) -> String {
    let (jn, jld, jpair, jround, wg) = eigen_spec_params(n);
    GPU_EIGEN_TEMPLATE
        .replace("#define JN 8", &format!("#define JN {}", jn))
        .replace("#define JLD 9", &format!("#define JLD {}", jld))
        .replace("#define JPAIR 4", &format!("#define JPAIR {}", jpair))
        .replace("#define JROUND 7", &format!("#define JROUND {}", jround))
        .replace("#define WG 32", &format!("#define WG {}", wg))
        .replace("#define PPG 8", &format!("#define PPG {}", EIGEN_PPG))
        .replace(
            "#define MAX_SWEEPS 20",
            &format!(
                "#define MAX_SWEEPS {}",
                crate::qmqm::gpu_eigen::jacobi_sweeps(EIGEN_MAX_SWEEPS)
            ),
        )
}

/// §12 D2: tiled-Jacobi arithmetic precision. 0 = pure FP32-FMA,
/// 1 = FP64 scalar rotation construction only, 2 = broad FP64 (reference).
/// Set before `GpuSccPlan::new` (construction-time knob for A/B runs).
/// Default 0 — measured 2026-09-13 (GC PT scan, batch=19, N=86, RTX 3090,
/// evt mode): prec0 gives 0.450 vs 0.655 ms/call (−31% Jacobi) with
/// ΔE ≤ 2e-6 Ha over all 19 points — the in-loop residual is absorbed by
/// the renorm + Rayleigh-quotient repair and warm-start self-correction.
/// The older standalone-solve concern (prec0 residual 4.8e-5) does not
/// survive into production accuracy. prec1/2 remain as certified
/// references: `RUST_DFTB_JACOBI_PREC=1` / `gpu_jacobi_prec(1)`.
pub static JACOBI_PREC: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

pub fn set_jacobi_prec(p: u32) {
    assert!(p <= 2, "JACOBI_PREC must be 0,1,2 — got {p}");
    JACOBI_PREC.store(p, std::sync::atomic::Ordering::Relaxed);
}

fn tiled_render_source(b: usize, wg: usize, prec: u32) -> String {
    // T08: single renderer in gpu_eigen — adds JACOBI_OFF_TOL env and the
    // JACOBI_NO_TAIL variant (RUST_DFTB_JACOBI_NOTAIL=1 → tail-free kernel;
    // the standalone fermi_occ path covers occupation then).
    let no_tail = std::env::var("RUST_DFTB_JACOBI_NOTAIL").ok().as_deref() == Some("1");
    crate::qmqm::gpu_eigen::render_tiled_source_cfg(b, wg, prec, no_tail)
}

// Jacobi outer-sweep cap for the deprecated tiled path (default 100);
// `RUST_DFTB_JACOBI_SWEEPS` override. Now rendered by
// gpu_eigen::render_tiled_source_cfg (same TILED_MAX_SWEEPS=100 there).
// Measured GC N=86 batch=19, one warm SCC call: cap=5 → 56 ms / rms 4.4e-6,
// cap=8 → 80 ms / rms 4.1e-6, cap=16/100 → 80 ms (identical) — i.e. the
// stagnation detector fires at ~8 sweeps, ~10 ms PER SWEEP. Capping below 5
// is counterproductive: cap=3 → SCC needs 60 iters instead of 10.

fn full_local_wg(n: usize) -> usize {
    let n2 = n * n;
    if n2 <= 256 {
        n2.max(1)
    } else {
        256
    }
}

/// Tiled batched-GEMM tile shape — shared by `build_matmul_kernels` and the
/// T06 compact-launch geometry (`LaunchGeom::mm` / `sc`).
const MAT_TILE_M: usize = 16;
const MAT_TILE_N: usize = 16;

fn render_source_full_local(n: usize, wg: usize) -> String {
    MATRIX_KERNEL_TEMPLATE
        .replace("#define FL_NORB 64", &format!("#define FL_NORB {}", n))
        .replace("#define FL_WG 256", &format!("#define FL_WG {}", wg))
}

/// Persistent SCC plan for a fixed `(n, n_atoms, batch)` configuration.
///
/// Owns:
/// - All scratch GPU buffers (reused across SCC solves)
/// - Pre-built kernel handles (no per-iteration `Kernel::builder()`)
/// T06 Phase B: per-replica launch geometry, captured at plan construction.
/// Every per-replica kernel's build-time grid is `batch × fac` (1D) or
/// `(x, y, batch)` (3D); a compact launch of `work_n` slots scales the
/// replica axis to `work_n` via `Kernel::cmd().gws()` — no rebuild.
#[derive(Clone, Copy, Default)]
struct LaunchGeom {
    fuse: usize,        // k_dq_v_hscc: batch*wg_fuse
    jac: usize,         // k_jacobi/_warm (direct|resident): batch*wg
    bjac: usize,        // k_bjacobi/_warm: batch*wg_b
    mm: (usize, usize), // batched_gemm_active (xh/tx/xc + warm): (x, y), dim2=batch
    mm_1d: usize,       // matmul_full_local_batched (n≤64): batch*wg; 0 when 3D path
    occ: usize,         // select_occ / fermi_occ: batch*occ_wg
    den: usize,         // density: batch*wg_den
    ren: usize,         // occ_renorm: batch*n*wg_on
    sn: usize,          // occ_snorm: batch*n*wg_sn
    mull: usize,        // mulliken / mulliken_cs: batch*wg_mull
    sc: (usize, usize), // sc_gemm 3D: (x, y), dim2=batch
    cs: usize,          // csnorm: batch*n*wg_cs
    res: usize,         // residual_mix / commit: batch*wg_res
    diis: usize,        // diis_step: batch*wg_diis
}

/// §17.6: persistent TC2-purification solver — built only under
/// `EigKind::Purify` (RUST_DFTB_EIGSOLVER=purify). The in-loop solve is
/// hp = Xᵀ·H_scc·X (existing cold GEMM handles) → warm-seeded TC2 steps
/// on the d_a/d_b ping-pong → d = X·K·Xᵀ → mulliken(d,S). K persists
/// across SCC iterations: the previous iteration's converged projector
/// is the warm seed for the next H_scc (same geometry ⇒ same metric);
/// `set_geometry` clears `seeded` → Palser re-init.
/// NOT an eigensolver: produces no C/occ/μ — eval/finalize stay on the
/// Jacobi path; purify yields the T=0 projector (kT smearing ignored).
struct PurifyScc {
    k_init_a: Kernel,      // tc2_init_batched — Palser D0 (hp → d_a)
    k_step: Kernel,        // tc2_step_batched — fused D² + trace-branch + freeze
    k_xk_a: Kernel,        // batched_gemm_active: temp = X·d_a
    k_xk_b: Kernel,        // batched_gemm_active: temp = X·d_b (other ping-pong side)
    k_txd: Kernel,         // batched_gemm_active: d = temp·x_t (D = X·K·Xᵀ)
    // ---- DMM warm update (sparse-proven recipe, §7.6.4) ----
    k_span: Kernel,        // spec_span_batched — Gershgorin Δε of hp → spans
    g_hk: Kernel,          // t_buf = hp·K. regtile: B is arg 3; tiled: B is arg 7
    g_kx: Kernel,          // y_buf = K·t_buf. regtile: A is arg 2; tiled: A is arg 6
    g_kk: Kernel,          // t_buf = K·K
    g_tk: Kernel,          // y_buf = t_buf·K
    /// Threads per replica for the 1-D regtile launch. 0 → the 16×16
    /// `batched_gemm_active` path (`enq3` + arg indices 6/7).
    dmm_wg: usize,
    /// Workgroup size of the 1-D purify kernels (one group per replica).
    pur_wg: usize,
    /// `(arg index of A, arg index of B)` on g_hk/g_kx/g_kk/g_tk.
    dmm_ab: (u32, u32),
    k_dmm_upd: Kernel,     // dmm_update_batched — K ← sym(K) − (η/Δε)(T+Tᵀ−2Y)
    k_mcweeny: Kernel,     // mcweeny_combine_batched — K ← 3·t_buf − 2·y_buf
    k_comm: Kernel,        // comm_gate_batched — rh cert → done/pend flags
    d_a: Buffer<f32>,      // K ping-pong A [batch*nn]
    d_b: Buffer<f32>,      // K ping-pong B [batch*nn]
    #[allow(dead_code)]    // bound into kernel args at build; keep-alive only
    t_buf: Buffer<f32>,    // DMM/retract scratch A (H′K, K²) [batch*nn]
    #[allow(dead_code)]
    y_buf: Buffer<f32>,    // DMM/retract scratch B (K·T, K²·K) [batch*nn]
    #[allow(dead_code)]
    spans: Buffer<f32>,    // per-replica Gershgorin Δε of hp [batch]
    rh: Buffer<f32>,       // per-replica commutator certificate [batch]
    rh_host: Vec<f32>,     // host mirror — read once per SCC chunk (allowed sync)
    nocc: Buffer<f32>,     // per-system occ count (Tr target)
    nocc_host: Vec<f32>,
    #[allow(dead_code)]    // device-only for now; read when convergence is host-checked
    traces: Buffer<f32>,
    #[allow(dead_code)]
    errs: Buffer<f32>,
    done: Buffer<i32>,     // per-replica converged flags — cleared per SCC iter
    pend: Buffer<i32>,     // per-replica "needs work" mask (1=pending): armed
                         // from `active` each iter; comm_gate clears it on
                         // certification → the DMM/certificate GEMMs early-out.
    swapped: bool,         // false → current K in d_a; true → d_b
    seeded: bool,          // K holds last iter's state vs needs Palser init
    warm: bool,            // RUST_DFTB_PURIFY_WARM=0 → cold-init every iter
    corr_rounds: usize,    // DMM+McWeeny rounds per warm SCC iter (co-iteration)
    cert_tol: f32,         // rh acceptance — SCC may not stop while rh exceeds this
    fb_pending: bool,      // chunk-end: some ACTIVE replica still has rh > cert_tol
    fallback: bool,        // RUST_DFTB_PURIFY_FALLBACK=1 → old 60-step TC2
                         // after every warm iter. Default off: that block
                         // was the whole per-iter cost and lost to Jacobi.
    dmm_eta: f32,          // η_scale baked into dmm_update — SCC path, not the geometry step
    dmm_cap: f32,          // trust cap baked into dmm_update; the geometry step lifts it
    steps_cold: usize,     // TC2 steps for the unseeded (first) solve only
    gxy: (usize, usize),   // tiled-GEMM (x, y) extents for the back-transform
    /// H0 handle (same device buffer the assembler writes). Geometry cache.
    h0: Buffer<f32>,
    /// C = Xᵀ S, refreshed in set_geometry. [batch·n·n]
    geom_c: Buffer<f32>,
    /// H0' = Xᵀ H0 X, refreshed in set_geometry. [batch·n·n]
    h0_orth: Buffer<f32>,
    k_prep: Kernel,        // T = D·Cᵀ into h_scc
    k_hpsym: Kernel,       // hp = H0' + ½(M+Mᵀ)
    k_kc_a: Kernel,        // y = d_a · C   (C = Xᵀ S)
    k_kc_b: Kernel,        // y = d_b · C
    k_mull_kc: Kernel,     // q from X and Y=K·C, factor 2
    orth_ready: bool,
    /// 8 floats: rh_raw, rh_now, eta, n_acc, bad, live/final R_H, restore, tr.
    bold_state: Buffer<f32>,
    k_bold_seed: Kernel,
    k_bold_arm: Kernel,
    k_bold_pend: Kernel,
    k_bold_trust: Kernel,
    k_bold_restore_a: Kernel, // d_b → d_a when rejected
    k_bold_restore_b: Kernel,
    k_dmm_veta: Kernel,       // descent, η from bold_state[2]
    k_bold_trace: Kernel,
}

/// - The Löwdin transform `X = S^{-1/2}` (recomputed per geometry via `set_geometry`)
///
/// Does NOT own:
/// - H0, S, gamma, q0, orb_atom — these are provided per geometry/solve
///   and may change between relaxation steps.
pub struct GpuSccPlan {
    // Configuration
    n: usize,
    n_atoms: usize,
    batch: usize,

    // Persistent scratch buffers (allocated once)
    pub q_gpu: Buffer<f32>,  // current charges [batch*n_atoms]
    pub dq: Buffer<f32>,     // delta charges [batch*n_atoms]
    pub v: Buffer<f32>,      // gamma potential [batch*n_atoms]
    pub v_ext: Buffer<f32>,  // potential of the other molecules [batch*n_atoms], added to v; zero unless replicas are coupled
    pub h_scc: Buffer<f32>,  // SCC Hamiltonian [batch*nn]
    pub temp: Buffer<f32>,   // GEMM temp [batch*nn]
    pub hp: Buffer<f32>,     // orthogonalized H [batch*nn]
    pub cp: Buffer<f32>,     // eigenvectors in ortho basis [batch*nn]
    pub c: Buffer<f32>,      // eigenvectors in AO basis [batch*nn]
    pub sc: Buffer<f32>,     // T03: S·C [batch*nn] — direct Mulliken + O(N²) renorm
    pub d: Buffer<f32>,      // density matrix [batch*nn]
    pub q_new: Buffer<f32>,  // new charges [batch*n_atoms]
    pub q_next: Buffer<f32>, // mixed next iterate [batch*n_atoms] (commit model)
    pub active: Buffer<i32>, // [batch] 1 = still iterating, 0 = frozen/done
    state_ok: Buffer<i32>,   // [batch] R1: 1 = certified state → k_edm may build its W
    ones: Buffer<i32>,       // [batch] all-ones — for kernels that must never gate (S Jacobi)
    /// T06 Phase A: launch-domain → physical-system mapping [gws_dim].
    /// Batched kernels read `sid = work_ids[get_group_id(axis)]` instead of
    /// using the launch index directly. Identity [0..batch) for now — Phase C
    /// uploads compacted id lists and shrinks launch extents; the physical
    /// [batch][…] buffer layout is unchanged by the mapping.
    pub work_ids: Buffer<i32>,
    /// T06 Phase B: host mirror of the uploaded `work_ids[..work_n]` list —
    /// lets `set_work_domain` skip redundant uploads.
    work_ids_host: Vec<i32>,
    /// T06 Phase B: current launch-domain width. Per-replica kernels are
    /// enqueued with grids scaled to `work_n` slots (== `batch` at full
    /// domain). Reduced only inside the compacted SCC chunk loop and
    /// restored to `batch` on exit — see `set_work_domain`.
    work_n: usize,
    /// T06 Phase B: per-kernel launch factors captured at construction so
    /// compact launches can recompute grid extents without rebuilding
    /// kernels (grid = factor × work_n for 1D, (x, y, work_n) for 3D).
    lg: LaunchGeom,
    pub tr: Buffer<f32>,       // trace [batch]
    pub dot: Buffer<f32>,      // dot product [batch]
    pub rms: Buffer<f32>,      // residual RMS [batch]
    pub occ_mask: Buffer<i32>, // occupation mask [batch*n]
    pub occ_idx: Buffer<i32>,  // sorted occupied column indices [batch*n] (D10)
    pub occ_w: Buffer<f32>,    // per-orbital Fermi weights f_k [batch*n] (smearing)
    pub mu_out: Buffer<f32>,   // Fermi level μ per replica [batch] (W5, diagnostic)
    pub eig_diag: Buffer<f32>, // extracted diagonal [batch*n]
    pub eig_rho: Buffer<f32>,  // occupied Rayleigh quotients ρ_k [batch*n] (§12 D3/D4)
    pub x_buf: Buffer<f32>,    // Löwdin transform S^{-1/2} [batch*nn]
    x_t: Buffer<f32>,          // Xᵀ — H' = Xᵀ·H·X must not rely on X symmetric (D6)
    s_work: Buffer<f32>,       // Jacobi A workspace for S (copy of S; destroyed)
    s_v: Buffer<f32>,          // Jacobi V for S
    s_v_scaled: Buffer<f32>,   // V·rsqrt(λ) (N>64 path; unused N≤64)
    lambda_min: Buffer<f32>,   // [batch] λ_min(S)
    jacobi_diag: Buffer<f32>,  // [batch*4] R5: {off, off/‖A‖_F, stop, sweeps} per Jacobi launch

    // R9b: GPU-side DIIS history buffers
    pub diis_q_hist: Buffer<f32>, // [batch*max_hist*n_atoms] Δq_in ring buffer (D9: Δq-space)
    pub diis_r_hist: Buffer<f32>, // [batch*max_hist*n_atoms] residual ring buffer
    pub diis_buf_idx: Buffer<i32>, // [batch] ring buffer write position
    pub diis_n_filled: Buffer<i32>, // [batch] number of valid entries
    pub diis_coeffs: Buffer<f32>, // [batch*max_hist] coefficients
    pub diis_flag: Buffer<i32>,   // [batch] fallback counter (D9: no printf)
    pub diis_reason: Buffer<i32>, // [batch] last fallback reason
    // pub diis_work: Buffer<f64>,   // REMOVED 2026-09-18: W13 f64 QR columns moved to
    //                              // __local inside diis_step_batched (serial thread-0
    //                              // QR on global scratch was the #2 kernel cost).
    pub diis_max_hist: usize, // max history length (typically 10)

    // Host staging buffers (reused, not re-allocated)
    pub eig_diag_host: Vec<f32>, // [batch*n]
    pub eig_rho_host: Vec<f32>,  // [batch*n] occupied Rayleigh quotients
    pub mask_host: Vec<i32>,     // [batch*n]
    pub e_scal_host: Vec<f64>,   // [batch*4] W12 energy scalar readback
    pub rms_host: Vec<f32>,      // [batch]
    pub active_host: Vec<i32>,   // [batch] staging for `active` mask
    state_ok_host: Vec<i32>,     // [batch] staging for `state_ok` mask
    lambda_min_host: Vec<f32>,   // [batch] overlap λ_min
    jacobi_diag_h: Vec<f32>,     // [batch*4] host readback for R5 reporting
    lowdin_e0_host: Vec<f32>,    // [batch] ‖XᵀSX−I‖∞ before/after repair
    lowdin_e1_host: Vec<f32>,

    /// Dense_Multi_CDFT: optional fragment-charge constraint set. When
    /// attached, `enq_dq_v_hscc` enqueues `cdft_hscc_shift_batched`
    /// after every h_scc rebuild. `None` → literally zero cost.
    pub cdft: Option<crate::qmqm::gpu_cdft::GpuCdft>,

    /// `RUST_DFTB_KTIME=1`: record a profiling event per kernel launch.
    /// Armed only around the measured solve so construction and the
    /// untimed G0 pass stay out of the table.
    ktime: bool,
    kt_arm: Cell<bool>,
    kt_ev: RefCell<Vec<(&'static str, Event)>>,

    // Pre-built kernels (R8: no Kernel::builder() in hot loops)
    // SCC step kernels:
    k_dq_v_hscc: Kernel, // fused_dq_v_hscc_batched (D10/R18)
    k_matmul_xh: Kernel, // Xᵀ · H_scc → temp (via x_t; D6) — cold path
    k_matmul_tx: Kernel, // temp · X → hp — cold path
    k_matmul_xc: Kernel, // X · cp → c — cold path
    // R1: warm-path handles bound to c instead of x_t/x_buf (n>64 only) —
    // zero per-iteration set_arg; warm/cold never share a handle.
    k_matmul_xh_warm: Option<Kernel>, // cᵀ · H_scc → temp (trans_a=1)
    k_matmul_tx_warm: Option<Kernel>, // temp · c → hp
    k_transpose: Kernel,              // transpose_batched — x_t ← x_bufᵀ (D6)
    k_jacobi: Kernel,                 // jacobi, cold: a=hp v=cp init_v=0
    k_jacobi_warm: Option<Kernel>,    // jacobi, warm: a=hp v=c init_v=1 (n>64)
    k_extract_diag: Kernel,           // extract_diagonal_batched
    k_select_occ: Kernel,             // select_occupation_batched (R9: GPU-side occ selection)
    k_fermi_occ: Kernel,              // fermi_occ_batched (W5: device μ bisection + occ_w)
    k_density: Kernel,                // build_density_occ_batched (D, gated on `active`)
    k_edm: Kernel,                    // build_density_occ_batched (W, gated on `state_ok` — R1)
    k_occ_renorm: Kernel,             // occ_normalize_batched (§12 D3: repair C′ orthonormality)
    k_occ_snorm: Kernel,              // snormalize_batched (S-metric col renorm for warm AO basis)
    k_occ_rayleigh: Kernel,           // occ_rayleigh_batched (§12 D4: ρ_k for E_band and W)
    k_mulliken: Kernel,               // mulliken_charges_batched
    k_sc_gemm: Kernel,                // T03: batched_gemm_active SC = S·C
    k_csnorm: Kernel,                 // T03: cs_normalize_batched (paired C,SC S-norm, O(N²))
    k_mulliken_cs: Kernel,            // T03: mulliken_cs_batched (direct populations from C,SC)
    k_residual_mix: Kernel,           // residual_and_mix_batched (simple mixing fallback)
    k_diis: Kernel,                   // diis_step_batched (R9b: GPU-side DIIS)
    k_commit: Kernel,                 // commit_q_batched (q ← q_next for active replicas)
    /// §17.6: TC2-purification solver — `Some` only under
    /// `EigKind::Purify` (RUST_DFTB_EIGSOLVER=purify). Replaces the
    /// eigh_solve→occupation→eigh_finish→populations block inside the
    /// SCC iteration; eval/finalize stay on the Jacobi path.
    purify: Option<PurifyScc>,
    // Energy kernels:
    k_frobenius_trace: Kernel, // frobenius_trace_batched
    k_dot: Kernel,             // dot_batched (dq·v → dot)
    k_dot_q0: Kernel,          // dot_batched (q0·v → tr)

    // Matmul arg layout: for N≤64, buffer args are at [2,3,4]; for N>64, at [6,7,8].
    matmul_buf_base: u32,

    // n_occ for the occupation kernel (set once per solve, not per iteration)
    n_occ: usize,
    /// 1 → one electron more than 2*n_occ (spin-restricted, half-filled level; needs kT>0). Set by GpuDftb::set_net_charge.
    pub n_odd: usize,
    /// Fermi smearing kT (Hartree). 0 → integer occupation (default).
    /// >0 → per-orbital weights occ_w = f(ε,μ,kT), μ solved on device in
    /// the Jacobi tail (R5); `RUST_DFTB_FERMI_REF=1` reverts to the W5
    /// standalone kernel for A/B.
    pub kT: f32,
    /// R5 reference mode: keep the standalone `fermi_occ_batched` +
    /// select_occ/extract_diag chain under smearing instead of the
    /// Jacobi-tail μ solve.
    pub fermi_ref: bool,
    pub occ_w_host: Vec<f32>, // [batch*n] weights, reused as scratch + energy readback

    /// §12 D3/D4: renormalize occupied C′ columns in `finalize` and use
    /// Rayleigh quotients ρ_k (not the drifted Jacobi diagonal ε_k) for
    /// E_band and W. Disable only for A/B measurement.
    pub occ_repair: bool,
    /// §12 D3: also renormalize occupied C′ inside each SCC step (density
    /// path). Measured: AT rms 1.30e-6 stalled@25 → 8.9e-7 converged@13.
    /// Default on; disable only for A/B measurement.
    pub occ_repair_scc: bool,
    /// T03: direct-population path — SCC iterations compute SC=S·C once,
    /// paired-renorm C/SC (O(N²)), and Mulliken charges straight from
    /// C,SC. `density`+`snormalize`+`mulliken(D,S)` leave the SCC loop;
    /// D is still built in `finalize` for force/energy consumers.
    /// `RUST_DFTB_POP=density` selects the legacy path for A/B — explicit,
    /// never an automatic fallback.
    pub direct_pop: bool,
    /// T08: direct kernel carries the fused Fermi tail (default).
    /// `RUST_DFTB_JACOBI_NOTAIL=1` compiles it out (JACOBI_NO_TAIL — drops
    /// ~9 KB/WG local scratch) and the standalone fermi_occ path covers
    /// occupation; a tail request on a no-tail build reports stop=5.
    pub jacobi_tail: bool,
    /// §12 D6: true once x_buf holds a certified X — subsequent set_geometry
    /// calls Newton-polish the old X before considering a Jacobi rebuild.
    x_warm: bool,
    /// §12 D6 A/B: disable to force a full Jacobi(S) rebuild each geometry.
    pub x_reuse: bool,
    /// Warm AO basis: `c` holds the previous solve's eigenvectors
    /// (S-orthonormal). When true and n>64 the eigensolve projects
    /// A = cᵀH_scc c and Jacobi rotates c in place — no X transform,
    /// no X·C′ back-GEMM, ~1-2 sweeps instead of a cold solve.
    b_warm: bool,

    /// Manifest §16.D: `RUST_DFTB_EIGSOLVER=block` selects the new
    /// `block_jacobi_1wg` eigensolver (one WG/system, one thread per row,
    /// pivot+U in local, eig_diag written in-kernel). The direct kernel
    /// stays default. In block mode: no extract_diag launch; occupation
    /// uses the standalone fermi_occ_batched (the fused tail is gone).
    block_mode: bool,
    k_bjacobi: Option<Kernel>, // block jacobi, cold: a=hp v=cp init_v=0
    k_bjacobi_warm: Option<Kernel>, // block jacobi, warm: a=hp v=c init_v=1

    /// T08b: `jacobi_resident_batched` — k_jacobi/k_jacobi_warm are built as
    /// the resident kernel when `eigsolver_kind` selects it (A in __local,
    /// rotations applied to global V once per sweep from this log; ~2.3–2.7×
    /// the streaming kernel at N=86, identical diag/tail contract). The log
    /// is per-sweep scratch: [batch][jround·jpair] double2, allocated only
    /// in ResidentDefV mode (1-elem dummy otherwise — bound but unread).
    jacobi_rotlog: Buffer<f32>,

    // S^{-1/2} kernels — built once; set_geometry only copies S and enqueues.
    k_s_jacobi: Kernel,
    k_s_invsqrt: Option<Kernel>, // N≤64: build_inv_sqrt_from_eig
    k_s_scale: Option<Kernel>,   // N>64: scale_eigenvectors_batched
    k_s_xgemm: Option<Kernel>,   // N>64: X = V_scaled · V^T

    // §12 D5: GPU Löwdin repair (set_geometry only — once per geometry, not
    // a hot loop). Replaces the CPU f64 serial-GEMM `repair_lowdin_x`:
    //   M = XᵀSX (2 GEMMs), Q = (3I−M)/2, X1 = X·Q, M1 = X1ᵀSX1 (2 GEMMs),
    //   per-system accept where ‖M1−I‖ < ‖M−I‖. Only [batch] scalars read back.
    lowdin_t: Buffer<f32>,  // [batch*nn] T1 then X1
    lowdin_m: Buffer<f32>,  // [batch*nn] M then M1
    lowdin_q: Buffer<f32>,  // [batch*nn] Q then T2
    lowdin_e0: Buffer<f32>, // [batch]
    lowdin_e1: Buffer<f32>, // [batch]
    k_lowdin_gemm: Kernel,  // batched_gemm (args re-bound per call)
    k_lowdin_qf: Kernel,    // lowdin_q_from_m_batched
    k_metric: Kernel,       // metric_residual_batched
    k_lowdin_acc: Kernel,   // lowdin_accept_batched
    k_lowdin_acc_c: Kernel, // lowdin_accept_batched bound to `c` (B-repair)

    // R5: Repulsive spline energy (optional — set via set_repulsive_splines)
    k_energy_reduce: Kernel, // W12: energy_reduce_batched (f64 scalar tails)
    e_scal: Buffer<f64>,     // [batch*4] e_band, mts, dq·v, q0·v
    k_rep_energy: Option<Kernel>, // repulsive_energy_batched
    rep_coords: Option<Buffer<f32>>, // [batch*n_atoms*3] coordinates (Bohr)
    rep_species_idx: Option<Buffer<i32>>, // [batch*n_atoms] species index per atom
    rep_spline_offsets: Option<Buffer<i32>>, // [n_species*n_species] offset into spline_data
    rep_spline_data: Option<Buffer<f32>>, // flat buffer with all spline coefficients
    rep_e_rep: Option<Buffer<f32>>, // [batch] repulsive energy output
    rep_n_species: usize,
}

/// Device copy of the SCC guess (charges, Jacobi eigenvectors, purified K)
/// so a batch sweep can repeat the same geometry step.
/// Charge-response history. Captured before a geometry change wipes it.
pub struct DiisSnap {
    q_hist: Buffer<f32>,
    r_hist: Buffer<f32>,
    buf_idx: Buffer<i32>,
    n_filled: Buffer<i32>,
}

pub struct DensityGuess {
    q: Buffer<f32>,
    c: Buffer<f32>,
    d_a: Option<Buffer<f32>>,
    d_b: Option<Buffer<f32>>,
    seeded: bool,
    swapped: bool,
    b_warm: bool,
}

impl GpuSccPlan {
    /// Create a plan for the given configuration. Allocates all scratch
    /// buffers, builds all kernels, and computes the initial Löwdin transform.
    ///
    /// `s_buf` is `[batch][n*n]` overlap matrices. The plan stores its own
    /// copy of `X = S^{-1/2}`; call `set_geometry` to update it when the
    /// geometry changes.
    ///
    /// R1: `h0/g/q0/orb_atom` are the GpuDftb-owned geometry buffers — their
    /// `cl_mem` handles are stable for the plan's lifetime (set_geometry
    /// rewrites contents, never recreates buffers), so every io arg is bound
    /// ONCE here. Per-iteration `set_arg` traffic is zero; only per-solve
    /// scalars are bound via `bind_solve_params`/`bind_mix_params`.
    pub fn new(
        rt: &mut GpuRuntime,
        s_buf: &Buffer<f32>,
        h0_buf: &Buffer<f32>,
        g_buf: &Buffer<f32>,
        q0_buf: &Buffer<f32>,
        orb_atom_buf: &Buffer<i32>,
        n: usize,
        n_atoms: usize,
        batch: usize,
    ) -> Result<Self> {
        let nn = n * n;

        // Persistent S^{-1/2} workspace (filled by set_geometry; no alloc there)
        let s_work = rt.zero_buffer::<f32>(batch * nn)?;
        let s_v = rt.zero_buffer::<f32>(batch * nn)?;
        let s_v_scaled = rt.zero_buffer::<f32>(batch * nn)?;
        let x_buf = rt.zero_buffer::<f32>(batch * nn)?;
        let x_t = rt.zero_buffer::<f32>(batch * nn)?;
        let lambda_min = rt.zero_buffer::<f32>(batch)?;
        let jacobi_diag = rt.zero_buffer::<f32>(batch * 4)?;

        // T08b: eigensolver dispatch (n>64). resident = jacobi_resident_batched
        // (A in __local + deferred V apply) when it fits local_mem — measured
        // ~2.3–2.7× the streaming direct kernel at N=86. rotlog is the
        // rotation-log scratch that mode needs ([batch][RESIDENT_LOG_SWEEPS·
        // jround·jpair] jlog2_t — float2 at prec=0, double2 at prec>=1;
        // n=86/b400 ≈ 47 MB at the prec=0 default — buys batched V replay
        // while staying L2-sized); 1-elem dummy otherwise.
        // R8: env override for A/B sweeps (test processes can't call
        // set_jacobi_prec before a plan is built inside a helper).
        let jacobi_prec = std::env::var("RUST_DFTB_JACOBI_PREC")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .map(|p| {
                assert!(p <= 2, "RUST_DFTB_JACOBI_PREC must be 0,1,2 — got {p}");
                p
            })
            .unwrap_or_else(|| JACOBI_PREC.load(std::sync::atomic::Ordering::Relaxed));
        let eig_kind = crate::qmqm::gpu_eigen::eigsolver_kind(n, rt.caps().local_mem_size);
        let jn_pad = (n + 1) & !1usize;
        let jacobi_rotlog = rt.zero_buffer::<f32>(
            if eig_kind == crate::qmqm::gpu_eigen::EigKind::ResidentDefV && n > 64 {
                batch * crate::qmqm::gpu_eigen::RESIDENT_LOG_SWEEPS * (jn_pad - 1) * (jn_pad / 2) * if jacobi_prec >= 1 { 4 } else { 2 }
            } else {
                1
            },
        )?;

        // Allocate all scratch buffers once
        let q_gpu = rt.zero_buffer::<f32>(batch * n_atoms)?;
        let dq = rt.zero_buffer::<f32>(batch * n_atoms)?;
        let v = rt.zero_buffer::<f32>(batch * n_atoms)?;
        let v_ext = rt.zero_buffer::<f32>(batch * n_atoms)?;
        let h_scc = rt.zero_buffer::<f32>(batch * nn)?;
        let temp = rt.zero_buffer::<f32>(batch * nn)?;
        let hp = rt.zero_buffer::<f32>(batch * nn)?;
        let cp = rt.zero_buffer::<f32>(batch * nn)?;
        let c = rt.zero_buffer::<f32>(batch * nn)?;
        let sc = rt.zero_buffer::<f32>(batch * nn)?; // T03: persistent S·C
        let d = rt.zero_buffer::<f32>(batch * nn)?;
        let q_new = rt.zero_buffer::<f32>(batch * n_atoms)?;
        let q_next = rt.zero_buffer::<f32>(batch * n_atoms)?;
        // 1 = still iterating, 0 = frozen/done. Starts all-active; the SCC
        // loop writes per-replica flags each iteration, and every path
        // outside the loop (finalize/eval) calls activate_all() first —
        // the mask is an SCC-loop construct, default = all-ones.
        let active = rt.buffer_from_slice(&vec![1i32; batch])?;
        let ones = rt.buffer_from_slice(&vec![1i32; batch])?;
        // T06 Phase A: identity launch domain — kernel replica axis is
        // `sid = work_ids[iw]`; physical layout stays [batch][…].
        let work_ids = rt.buffer_from_slice(&(0..batch as i32).collect::<Vec<_>>())?;
        // R1: force-path state-validity mask — a different concept from the
        // `active` SCC-iteration gate. 1 = replica has a certified state
        // (SCC status != Failed) whose C/ρ/occ may feed the W build.
        // All-1 until the first scc(): a pre-SCC eval finalize()s every
        // replica, so all states are consistent.
        let state_ok = rt.buffer_from_slice(&vec![1i32; batch])?;
        let tr = rt.zero_buffer::<f32>(batch)?;
        let dot = rt.zero_buffer::<f32>(batch)?;
        let rms = rt.zero_buffer::<f32>(batch)?;
        let occ_mask = rt.zero_buffer::<i32>(batch * n)?;
        let occ_idx = rt.zero_buffer::<i32>(batch * n)?;
        let occ_w = rt.zero_buffer::<f32>(batch * n)?;
        let mu_out = rt.zero_buffer::<f32>(batch)?;
        let eig_diag = rt.zero_buffer::<f32>(batch * n)?;
        let eig_rho = rt.zero_buffer::<f32>(batch * n)?;

        // R9b: DIIS history. Cap at n_atoms — more vectors than the charge space is rank-deficient
        // (H2O: 10 hist in 3-atom q → pivot fallback). AT n_atoms=30 still uses 10.
        let diis_max_hist = n_atoms.min(10).max(1);
        let diis_q_hist = rt.zero_buffer::<f32>(batch * diis_max_hist * n_atoms)?;
        let diis_r_hist = rt.zero_buffer::<f32>(batch * diis_max_hist * n_atoms)?;
        let diis_buf_idx = rt.zero_buffer::<i32>(batch)?;
        let diis_n_filled = rt.zero_buffer::<i32>(batch)?;
        let diis_coeffs = rt.zero_buffer::<f32>(batch * diis_max_hist)?;
        // W13: f64 QR working columns are now __local inside diis_step_batched
        // (hist×n_atoms f64 per workgroup ≈ 2.3 KB — fits local; the former
        // global scratch made the serial thread-0 QR ~10K global accesses).
        // let diis_work = rt.zero_buffer::<f64>(batch * diis_max_hist * n_atoms)?;
        let diis_flag = rt.zero_buffer::<i32>(batch)?;
        let diis_reason = rt.zero_buffer::<i32>(batch)?;
        eprintln!("[GpuSccPlan] DIIS hist={diis_max_hist} (min(10,n_atoms={n_atoms})) N={n} batch={batch}");

        // ---- Build all kernels once ----
        // Matrix ops program (shared by most kernels)
        let mat_prog = rt.build_program(MATRIX_KERNEL_TEMPLATE)?;

        // T06 Phase B: per-replica launch geometry — captured next to each
        // kernel build so the compact-domain enq sites reuse the exact
        // build-time factors (gws = work_n × factor / dim2 = work_n).
        let mut lg = LaunchGeom::default();

        // 1-3 fused: fused_dq_v_hscc_batched (D10/R18) — one WG/system launch
        // for Δq → V=γΔq → H_scc = H0+½S(V_A+V_B). Δq/V in local, also written
        // to global for the energy dot. args [0]=n [1]=n_atoms [2]=batch
        // [3]=q [4]=q0 [5]=g [6]=h0 [7]=s [8]=orb_atom [9]=dq [10]=v [11]=h_scc
        // [12]=local ldq [13]=local lv
        let wg_fuse = 256usize;
        lg.fuse = wg_fuse;
        let k_dq_v_hscc = Kernel::builder()
            .program(&mat_prog)
            .name("fused_dq_v_hscc_batched")
            .queue(rt.queue().clone())
            .global_work_size(batch * wg_fuse)
            .local_work_size(wg_fuse)
            .arg(n as i32)
            .arg(n_atoms as i32)
            .arg(batch as i32)
            .arg(&q_gpu)
            .arg(q0_buf)
            .arg(g_buf) // R1: io bufs bound once
            .arg(h0_buf)
            .arg(s_buf)
            .arg(orb_atom_buf)
            .arg(&dq)
            .arg(&v)
            .arg(&h_scc)
            .arg_local::<f32>(n_atoms)
            .arg_local::<f32>(n_atoms)
            .arg(&active) // [14] active mask
            .arg(&work_ids) // [15] launch-domain mapping (T06)
            .arg(&v_ext) // [16]
            .build()
            .map_err(map_ocl_err)?;

        // 4-6. Three matmul kernels (Xᵀ·H_scc→temp via x_t, temp·X→hp, X·cp→c).
        // D6: A-operand is x_t, NOT x_buf — Newton-reused X is S^{-1/2}·U
        // (non-symmetric gauge); X·H·X would be the wrong eigenproblem.
        let (
            matmul_buf_base,
            k_matmul_xh,
            k_matmul_tx,
            k_matmul_xc,
            k_matmul_xh_warm,
            k_matmul_tx_warm,
        ) = build_matmul_kernels(
            rt, &mat_prog, n, batch, &x_t, &x_buf, &h_scc, &temp, &hp, &cp, &c, &active, &work_ids,
        )?;
        // T06: matmul launch geometry — n≤64 is a 1D full-local kernel
        // (factor wg); n>64 is the tiled 3D GEMM (replica axis = dim-2).
        if n <= 64 {
            lg.mm_1d = full_local_wg(n);
        } else {
            lg.mm = (
                ((n + MAT_TILE_N - 1) / MAT_TILE_N) * MAT_TILE_N,
                ((n + MAT_TILE_M - 1) / MAT_TILE_M) * MAT_TILE_M,
            );
        }

        // transpose_batched: args [0]=n [1]=batch [2]=a [3]=at — binds
        // x_buf→x_t once; enqueued at the end of every set_geometry.
        let wg_tr = 256usize;
        let k_transpose = Kernel::builder()
            .program(&mat_prog)
            .name("transpose_batched")
            .queue(rt.queue().clone())
            .global_work_size(batch * wg_tr)
            .local_work_size(wg_tr)
            .arg(n as i32)
            .arg(batch as i32)
            .arg(&x_buf)
            .arg(&x_t)
            .arg(&work_ids)
            .build()
            .map_err(map_ocl_err)?;

        // 7. Jacobi eigensolver — gated on `active` so done replicas' WGs exit.
        //    R1: two prebound handles — cold writes V←I into cp (init_v=0),
        //    warm rotates c in place (init_v=1). Warm exists only for n>64.
        let k_jacobi = build_jacobi_kernel(
            rt,
            n,
            batch,
            &hp,
            &cp,
            &active,
            jacobi_prec,
            &jacobi_diag,
            0,
            &occ_w,
            &mu_out,
            eig_kind,
            &jacobi_rotlog,
            &work_ids,
        )?;
        let k_jacobi_warm = if n > 64 {
            Some(build_jacobi_kernel(
                rt,
                n,
                batch,
                &hp,
                &c,
                &active,
                jacobi_prec,
                &jacobi_diag,
                1,
                &occ_w,
                &mu_out,
                eig_kind,
                &jacobi_rotlog,
                &work_ids,
            )?)
        } else {
            None
        };

        // §16.D: block-Jacobi path — `block_jacobi_1wg` (one WG/system, one
        // thread per row, pivot+U in local, eig_diag written in-kernel).
        // T08/T08b dispatch (gpu_eigen::eigsolver_kind): auto = resident for
        // n≤128 when lA fits local, block for n>128, direct otherwise;
        // RUST_DFTB_EIGSOLVER forces any kind. The non-resident direct kernel
        // is built whenever kind is Direct/Block.
        let block_mode = eig_kind == crate::qmqm::gpu_eigen::EigKind::Block;
        let (k_bjacobi, k_bjacobi_warm) = if block_mode {
            if n > 256 {
                return Err(DftbError::InvalidInput(format!(
                    "block_jacobi_1wg: n={n} exceeds capacity 256"
                )));
            }
            (
                Some(crate::qmqm::gpu_eigen::build_block_jacobi_kernel(
                    rt,
                    n,
                    batch,
                    &hp,
                    &cp,
                    &active,
                    &jacobi_diag,
                    &eig_diag,
                    0,
                    &work_ids,
                )?),
                Some(crate::qmqm::gpu_eigen::build_block_jacobi_kernel(
                    rt,
                    n,
                    batch,
                    &hp,
                    &c,
                    &active,
                    &jacobi_diag,
                    &eig_diag,
                    1,
                    &work_ids,
                )?),
            )
        } else {
            (None, None)
        };
        // T06: Jacobi launch factors — eigh_solve picks k_bjacobi under
        // block_mode, else k_jacobi (n≤64 local / direct / resident share
        // their own wg rules, mirrored here from the builders).
        lg.jac = if n <= 64 {
            eigen_spec_params(n).4
        } else {
            crate::qmqm::gpu_eigen::direct_jacobi_wg(rt.caps().max_work_group_size)
        };
        lg.bjac = crate::qmqm::gpu_eigen::block_jacobi_wg(n);

        // 8. extract_diagonal_batched: args [0]=n, [1]=batch, [2]=a, [3]=diag
        let total_diag = n * batch;
        let gws_diag = ((total_diag + 63) / 64) * 64;
        let k_extract_diag = Kernel::builder()
            .program(&mat_prog)
            .name("extract_diagonal_batched")
            .queue(rt.queue().clone())
            .global_work_size(gws_diag)
            .local_work_size(64)
            .arg(n as i32)
            .arg(batch as i32)
            .arg(&hp)
            .arg(&eig_diag)
            .arg(&active)
            .arg(&work_ids)
            .build()
            .map_err(map_ocl_err)?;

        // 8b. select_occupation_batched: GPU-side bitonic sort + occupation marking (R9)
        //     args [0]=n, [1]=n_occ, [2]=batch, [3]=eig_diag, [4]=occ_mask
        //     OCC_MAX_N = next power of 2 ≥ n, specialized via text substitution.
        let occ_max_n = n.next_power_of_two().max(2);
        let occ_source = MATRIX_KERNEL_TEMPLATE.replace(
            "#define OCC_MAX_N 128",
            &format!("#define OCC_MAX_N {}", occ_max_n),
        );
        let occ_prog = rt.build_program(&occ_source)?;
        let occ_wg = occ_max_n.min(256).max(1);
        lg.occ = occ_wg;
        let k_select_occ = Kernel::builder()
            .program(&occ_prog)
            .name("select_occupation_batched")
            .queue(rt.queue().clone())
            .global_work_size(batch * occ_wg)
            .local_work_size(occ_wg)
            .arg(n as i32)
            .arg(0i32)
            .arg(batch as i32) // n_occ=0 dummy, set per-solve
            .arg(&eig_diag)
            .arg(&occ_mask)
            .arg(&occ_idx)
            .arg(&active)
            .arg(&work_ids)
            .build()
            .map_err(map_ocl_err)?;

        // 8c. fermi_occ_batched (W5): device μ bisection + occ_w on eig_diag.
        //     args [0]=n [1]=batch [2]=n_occ [3]=kT [4]=eig_diag [5]=occ_w
        //     [6]=mu_out [7]=le(n) [8]=red(wg f64) [9]=lohi(4 f64) [10]=active
        let wg_fermi = occ_wg;
        let k_fermi_occ = Kernel::builder()
            .program(&mat_prog)
            .name("fermi_occ_batched")
            .queue(rt.queue().clone())
            .global_work_size(batch * wg_fermi)
            .local_work_size(wg_fermi)
            .arg(n as i32)
            .arg(batch as i32)
            .arg(0i32)
            .arg(0.0f32) // n_occ/kT set per-call
            .arg(&eig_diag)
            .arg(&occ_w)
            .arg(&mu_out)
            .arg_local::<f32>(n)
            .arg_local::<f64>(wg_fermi)
            .arg_local::<f64>(4)
            .arg(&active)
            .arg(&work_ids)
            .build()
            .map_err(map_ocl_err)?;

        // 9. build_density_occ_batched (D10): args [0]=n [1]=batch [2]=n_occ
        //    [3]=c [4]=occ_idx [5]=out [6]=use_eig [7]=eig [8]=use_w
        //    [9]=occ_w [10]=lw [11]=loi
        //    use_eig=0 → D (s_k=1); use_eig=1 → W (s_k=ρ_k). Same kernel.
        //    use_w=1 → ×occ_w[k] Fermi weights (smearing, n_occ=n).
        //    Occupied-index list + lower triangle + 4-acc FP32 FMA.
        let wg_den = (n * n).min(256).max(1);
        lg.den = wg_den;
        let k_density = Kernel::builder()
            .program(&mat_prog)
            .name("build_density_occ_batched")
            .queue(rt.queue().clone())
            .global_work_size(batch * wg_den)
            .local_work_size(wg_den)
            .arg(n as i32)
            .arg(batch as i32)
            .arg(0i32) // n_occ=0 dummy, set per-call
            .arg(&c)
            .arg(&occ_idx)
            .arg(&d)
            .arg(0i32)
            .arg(&eig_diag)
            .arg(0i32)
            .arg(&occ_w)
            .arg_local::<f32>(n)
            .arg_local::<i32>(n)
            .arg(&active) // [12] active mask
            .arg(&work_ids)
            .build()
            .map_err(map_ocl_err)?;

        // 9a. k_edm — dedicated W=2Σf_kρ_kCCᵀ handle for the FORCE path.
        //     Same kernel, but gated on `state_ok`, NOT the `active`
        //     iteration mask: at scc_mix exit replicas that converged before
        //     the last iteration have active=0 on the device, so sharing the
        //     mask left their W stale/zero → missing Pulay −W·dS (R1).
        //     Dedicated handle = no arg-restore dance on k_density.
        let k_edm = Kernel::builder()
            .program(&mat_prog)
            .name("build_density_occ_batched")
            .queue(rt.queue().clone())
            .global_work_size(batch * wg_den)
            .local_work_size(wg_den)
            .arg(n as i32)
            .arg(batch as i32)
            .arg(0i32) // n_occ set per-call
            .arg(&c)
            .arg(&occ_idx)
            .arg(&d)
            .arg(1i32)
            .arg(&eig_diag) // out/weights set per-call
            .arg(0i32)
            .arg(&occ_w) // use_w set per-call
            .arg_local::<f32>(n)
            .arg_local::<i32>(n)
            .arg(&state_ok) // [12] force-valid mask
            .arg(&work_ids)
            .build()
            .map_err(map_ocl_err)?;

        // 9b. occ_normalize_batched: args [0]=n [1]=batch [2]=occ_mask [3]=cp [4]=local(wg)
        //     [5]=active [6]=occ_w [7]=use_w — under Fermi every weighted
        //     column is renormed (the integer mask is not maintained then).
        //     One WG per (system, column); unoccupied early-exit.
        let wg_on = 128usize;
        lg.ren = n * wg_on;
        let k_occ_renorm = Kernel::builder()
            .program(&mat_prog)
            .name("occ_normalize_batched")
            .queue(rt.queue().clone())
            .global_work_size(batch * n * wg_on)
            .local_work_size(wg_on)
            .arg(n as i32)
            .arg(batch as i32)
            .arg(&occ_mask)
            .arg(&cp)
            .arg_local::<f32>(wg_on)
            .arg(&active) // [5] active mask
            .arg(&occ_w)
            .arg(0i32) // [6]=occ_w [7]=use_w (bind_solve_params)
            .arg(&work_ids)
            .build()
            .map_err(map_ocl_err)?;

        // 9b2. snormalize_batched: args [0]=n [1]=batch [2]=c [3]=s [4]=local(n+wg)
        //      S-metric column renorm for the warm AO basis — all columns.
        let wg_sn = 128usize;
        lg.sn = n * wg_sn;
        let k_occ_snorm = Kernel::builder()
            .program(&mat_prog)
            .name("snormalize_batched")
            .queue(rt.queue().clone())
            .global_work_size(batch * n * wg_sn)
            .local_work_size(wg_sn)
            .arg(n as i32)
            .arg(batch as i32)
            .arg(&c)
            .arg(s_buf)
            .arg_local::<f32>(n + wg_sn)
            .arg(&active) // [5] active mask
            .arg(&work_ids)
            .build()
            .map_err(map_ocl_err)?;

        // 9c. occ_rayleigh_batched: args [0]=n [1]=batch [2]=occ_mask [3]=c [4]=h_scc [5]=s [6]=rho [7]=local(2n+2·wg)
        //     One WG per (system, column); ρ_k = cᵀH_sc/cᵀSc.
        let wg_or = 128usize;
        let k_occ_rayleigh = Kernel::builder()
            .program(&mat_prog)
            .name("occ_rayleigh_batched")
            .queue(rt.queue().clone())
            .global_work_size(batch * n * wg_or)
            .local_work_size(wg_or)
            .arg(n as i32)
            .arg(batch as i32)
            .arg(&occ_mask)
            .arg(&c)
            .arg(&h_scc)
            .arg(s_buf)
            .arg(&eig_rho)
            .arg_local::<f32>(2 * n + 2 * wg_or)
            .arg(&active) // [8] active mask
            .arg(&occ_w)
            .arg(0i32) // [9]=occ_w [10]=use_w set per-call
            .arg(&work_ids)
            .build()
            .map_err(map_ocl_err)?;

        // 10. mulliken_charges_batched: args [0]=n, [1]=n_atoms, [2]=batch, [3]=d, [4]=s, [5]=orb_atom, [6]=q, [7]=local(n)
        let wg_mull = n.max(n_atoms).min(256).max(1);
        lg.mull = wg_mull;
        let k_mulliken = Kernel::builder()
            .program(&mat_prog)
            .name("mulliken_charges_batched")
            .queue(rt.queue().clone())
            .global_work_size(batch * wg_mull)
            .local_work_size(wg_mull)
            .arg(n as i32)
            .arg(n_atoms as i32)
            .arg(batch as i32)
            .arg(&d)
            .arg(s_buf)
            .arg(orb_atom_buf)
            .arg(&q_new)
            .arg_local::<f32>(n)
            .arg(&active) // [8] active mask
            .arg(&work_ids)
            .build()
            .map_err(map_ocl_err)?;

        // 10a. T03: SC = S·C via the tiled batched GEMM (active-gated —
        //      converged replicas skip it inside a chunk). Handles n<tile.
        const SC_M: usize = 16;
        const SC_N: usize = 16;
        const SC_K: usize = 32;
        lg.sc = (
            ((n + SC_N - 1) / SC_N) * SC_N,
            ((n + SC_M - 1) / SC_M) * SC_M,
        );
        let sc_gws = ocl::SpatialDims::Three(lg.sc.0, lg.sc.1, batch);
        let sc_lws = ocl::SpatialDims::Two(SC_N, SC_M);
        let k_sc_gemm = Kernel::builder()
            .program(&mat_prog)
            .name("batched_gemm_active")
            .queue(rt.queue().clone())
            .global_work_size(sc_gws)
            .local_work_size(sc_lws)
            .arg(n as i32)
            .arg(batch as i32)
            .arg(0i32)
            .arg(0i32)
            .arg(1.0f32)
            .arg(0.0f32)
            .arg(s_buf)
            .arg(&c)
            .arg(&sc)
            .arg_local::<f32>(SC_M * SC_K)
            .arg_local::<f32>(SC_N * (SC_K + 1))
            .arg(&active)
            .arg(&work_ids)
            .build()
            .map_err(map_ocl_err)?;

        // 10b. T03: cs_normalize_batched — paired S-metric renorm from the
        //      materialized SC (replaces snormalize_batched on this path).
        //      One WG per (system, column); all columns.
        let wg_cs = 128usize;
        lg.cs = n * wg_cs;
        let k_csnorm = Kernel::builder()
            .program(&mat_prog)
            .name("cs_normalize_batched")
            .queue(rt.queue().clone())
            .global_work_size(batch * n * wg_cs)
            .local_work_size(wg_cs)
            .arg(n as i32)
            .arg(batch as i32)
            .arg(&c)
            .arg(&sc)
            .arg_local::<f32>(wg_cs)
            .arg(&active) // [5] active mask
            .arg(&work_ids)
            .build()
            .map_err(map_ocl_err)?;

        // 10c. T03: mulliken_cs_batched — direct populations q_A =
        //      2Σ_k w_k Σ_{μ∈A} C[μ,k]·SC[μ,k]. Same two-phase shape and WG
        //      sizing as mulliken_charges_batched; use_w bound per call.
        let k_mulliken_cs = Kernel::builder()
            .program(&mat_prog)
            .name("mulliken_cs_batched")
            .queue(rt.queue().clone())
            .global_work_size(batch * wg_mull)
            .local_work_size(wg_mull)
            .arg(n as i32)
            .arg(n_atoms as i32)
            .arg(batch as i32)
            .arg(&c)
            .arg(&sc)
            .arg(orb_atom_buf)
            .arg(&occ_mask)
            .arg(&occ_w)
            .arg(0i32)
            .arg(&q_new)
            .arg_local::<f32>(n)
            .arg(&active) // [11] active mask
            .arg(&work_ids)
            .build()
            .map_err(map_ocl_err)?;

        // 11. residual_and_mix_batched: args [0]=n_atoms, [1]=batch, [2]=alpha, [3]=q_new,
        //     [4]=q_old, [5]=q_mixed(→q_next), [6]=rms, [7]=active, [8]=local(wg)
        let wg_res = 256usize;
        lg.res = wg_res;
        let k_residual_mix = Kernel::builder()
            .program(&mat_prog)
            .name("residual_and_mix_batched")
            .queue(rt.queue().clone())
            .global_work_size(batch * wg_res)
            .local_work_size(wg_res)
            .arg(n_atoms as i32)
            .arg(batch as i32)
            .arg(0.3f32) // alpha, set per-call
            .arg(&q_new)
            .arg(&q_gpu)
            .arg(&q_next)
            .arg(&rms)
            .arg(&active)
            .arg_local::<f32>(wg_res)
            .arg(&work_ids)
            .build()
            .map_err(map_ocl_err)?;

        // 11a. commit_q_batched: args [0]=n_atoms [1]=batch [2]=q_next [3]=q [4]=active
        let k_commit = Kernel::builder()
            .program(&mat_prog)
            .name("commit_q_batched")
            .queue(rt.queue().clone())
            .global_work_size(batch * wg_res)
            .local_work_size(wg_res)
            .arg(n_atoms as i32)
            .arg(batch as i32)
            .arg(&q_next)
            .arg(&q_gpu)
            .arg(&active)
            .arg(&work_ids)
            .build()
            .map_err(map_ocl_err)?;

        // 11b. diis_step_batched: specialize DIIS_MAX_HIST (private Bd[NP1²] is compile-time).
        // Local scratch is scratch[lid] for lid < lsz — must be ≥ workgroup, not n_atoms.
        let wg_diis = 256usize;
        lg.diis = wg_diis;
        let diis_src = MATRIX_KERNEL_TEMPLATE.replace(
            "#ifndef DIIS_MAX_HIST\n#define DIIS_MAX_HIST 10\n#endif",
            &format!("#define DIIS_MAX_HIST {diis_max_hist}"),
        );
        if !diis_src.contains(&format!("#define DIIS_MAX_HIST {diis_max_hist}")) {
            return Err(DftbError::InvalidInput(format!(
                "DIIS_MAX_HIST specialize failed hist={diis_max_hist}"
            )));
        }
        if diis_max_hist != 10 && diis_src.contains("#define DIIS_MAX_HIST 10") {
            return Err(DftbError::InvalidInput(
                "DIIS_MAX_HIST specialize left default 10".into(),
            ));
        }
        let diis_prog = rt.build_program(&diis_src)?;
        // args: [0]n_atoms [1]batch [2]alpha [3]q_new [4]q_old [5]q0
        //       [6]q_next [7]dq_hist [8]r_hist [9]buf_idx [10]n_filled
        //       [11]coeffs [12]diis_flag [13]diis_reason [14]rms [15]active
        //       [16]rms_tol (W4: device-side convergence mark) [17]scratch(local)
        // R7: q_next arg bound to q_gpu — the kernel commits the mixed
        // iterate in-place for still-active replicas (converged/failed
        // replicas return before the mix, keeping q_n — the commit-model
        // semantics folded into the DIIS launch; commit_q_batched is not
        // needed on this path and must NOT follow it).
        let k_diis = Kernel::builder()
            .program(&diis_prog)
            .name("diis_step_batched")
            .queue(rt.queue().clone())
            .global_work_size(batch * wg_diis)
            .local_work_size(wg_diis)
            .arg(n_atoms as i32)
            .arg(batch as i32)
            .arg(0.3f32)
            .arg(&q_new)
            .arg(&q_gpu)
            .arg(q0_buf)
            .arg(&q_gpu)
            .arg(&diis_q_hist)
            .arg(&diis_r_hist)
            .arg(&diis_buf_idx)
            .arg(&diis_n_filled)
            .arg(&diis_coeffs)
            .arg(&diis_flag)
            .arg(&diis_reason)
            .arg(&rms)
            .arg(&active)
            .arg(0.0f32) // rms_tol — set per call in scc_step_diis*
            .arg_local::<f32>(wg_diis)
            // [18] W13: f64 QR working columns — LOCAL (was a 928 KB global
            // scratch; the thread-0 QR did ~10K serial global accesses → the
            // #2 kernel at 15.6% of SCC dev time).
            .arg_local::<f64>(diis_max_hist * n_atoms)
            .arg(&work_ids) // [19] T06
            .build()
            .map_err(map_ocl_err)?;

        // 12. frobenius_trace_batched: args [0]=n, [1]=batch, [2]=a, [3]=b, [4]=tr, [5]=local(wg)
        let wg_frob = 256usize;
        let k_frobenius_trace = Kernel::builder()
            .program(&mat_prog)
            .name("frobenius_trace_batched")
            .queue(rt.queue().clone())
            .global_work_size(batch * wg_frob)
            .local_work_size(wg_frob)
            .arg(n as i32)
            .arg(batch as i32)
            .arg(&d)
            .arg(&h_scc)
            .arg(&tr) // dummy b, set per-call
            .arg_local::<f32>(wg_frob)
            .arg(&work_ids)
            .build()
            .map_err(map_ocl_err)?;

        // 13. dot_batched: args [0]=n, [1]=batch, [2]=x, [3]=y, [4]=dot, [5]=local(wg)
        //     Two bound handles (R1): dq·v→dot and q0·v→tr.
        let wg_dot = 256usize;
        let k_dot = Kernel::builder()
            .program(&mat_prog)
            .name("dot_batched")
            .queue(rt.queue().clone())
            .global_work_size(batch * wg_dot)
            .local_work_size(wg_dot)
            .arg(n_atoms as i32)
            .arg(batch as i32) // n_atoms for dot (charge vector length)
            .arg(&dq)
            .arg(&v)
            .arg(&dot)
            .arg_local::<f32>(wg_dot)
            .arg(&work_ids)
            .build()
            .map_err(map_ocl_err)?;
        let k_dot_q0 = Kernel::builder()
            .program(&mat_prog)
            .name("dot_batched")
            .queue(rt.queue().clone())
            .global_work_size(batch * wg_dot)
            .local_work_size(wg_dot)
            .arg(n_atoms as i32)
            .arg(batch as i32)
            .arg(q0_buf)
            .arg(&v)
            .arg(&tr)
            .arg_local::<f32>(wg_dot)
            .arg(&work_ids)
            .build()
            .map_err(map_ocl_err)?;

        // W12. energy_reduce_batched — f64 scalar tails, one readback.
        // [10]=use_w [11]=occ_repair set per call (kT/occ_repair changeable).
        let wg_ered = 128usize;
        let e_scal = rt.zero_buffer::<f64>(batch * 4)?;
        let k_energy_reduce = Kernel::builder()
            .program(&mat_prog)
            .name("energy_reduce_batched")
            .queue(rt.queue().clone())
            .global_work_size(batch * wg_ered)
            .local_work_size(wg_ered)
            .arg(n as i32)
            .arg(n_atoms as i32)
            .arg(batch as i32)
            .arg(&eig_rho)
            .arg(&eig_diag)
            .arg(&occ_w)
            .arg(&occ_mask)
            .arg(&dq)
            .arg(q0_buf)
            .arg(&v)
            .arg(0i32)
            .arg(0i32)
            .arg(&e_scal)
            .arg_local::<f64>(wg_ered)
            .arg(&work_ids)
            .build()
            .map_err(map_ocl_err)?;

        let k_s_jacobi = if block_mode {
            crate::qmqm::gpu_eigen::build_block_jacobi_kernel(
                rt,
                n,
                batch,
                &s_work,
                &s_v,
                &ones,
                &jacobi_diag,
                &eig_diag,
                0,
                &work_ids,
            )?
        } else {
            build_jacobi_kernel(
                rt,
                n,
                batch,
                &s_work,
                &s_v,
                &ones,
                jacobi_prec,
                &jacobi_diag,
                0,
                &occ_w,
                &mu_out,
                eig_kind,
                &jacobi_rotlog,
                &work_ids,
            )?
        };
        let (k_s_invsqrt, k_s_scale, k_s_xgemm) = build_sinv_kernels(
            rt,
            &mat_prog,
            n,
            batch,
            &s_work,
            &s_v,
            &s_v_scaled,
            &x_buf,
            &lambda_min,
            &work_ids,
        )?;

        // §12 D5: GPU Löwdin repair buffers + kernels (set_geometry only).
        // batched_gemm handles trans + n<tile bounds, so it serves all n.
        let lowdin_t = rt.zero_buffer::<f32>(batch * nn)?;
        let lowdin_m = rt.zero_buffer::<f32>(batch * nn)?;
        let lowdin_q = rt.zero_buffer::<f32>(batch * nn)?;
        let lowdin_e0 = rt.zero_buffer::<f32>(batch)?;
        let lowdin_e1 = rt.zero_buffer::<f32>(batch)?;
        const LG_M: usize = 16;
        const LG_N: usize = 16;
        const LG_K: usize = 32;
        let lg_gws = ocl::SpatialDims::Three(
            ((n + LG_N - 1) / LG_N) * LG_N,
            ((n + LG_M - 1) / LG_M) * LG_M,
            batch,
        );
        let lg_lws = ocl::SpatialDims::Two(LG_N, LG_M);
        let k_lowdin_gemm = Kernel::builder()
            .program(&mat_prog)
            .name("batched_gemm")
            .queue(rt.queue().clone())
            .global_work_size(lg_gws)
            .local_work_size(lg_lws)
            .arg(n as i32)
            .arg(batch as i32)
            .arg(0i32)
            .arg(0i32)
            .arg(1.0f32)
            .arg(0.0f32)
            .arg(&lowdin_t)
            .arg(&lowdin_t)
            .arg(&lowdin_m) // placeholder, re-bound per call
            .arg_local::<f32>(LG_M * LG_K)
            .arg_local::<f32>(LG_N * (LG_K + 1)) // W2: padded Bs for the trans-B layout
            .arg(&work_ids)
            .build()
            .map_err(map_ocl_err)?;
        let k_lowdin_qf = Kernel::builder()
            .program(&mat_prog)
            .name("lowdin_q_from_m_batched")
            .queue(rt.queue().clone())
            .global_work_size(batch * 256)
            .local_work_size(256)
            .arg(n as i32)
            .arg(batch as i32)
            .arg(&lowdin_m)
            .arg(&lowdin_q)
            .arg(&work_ids)
            .build()
            .map_err(map_ocl_err)?;
        let k_metric = Kernel::builder()
            .program(&mat_prog)
            .name("metric_residual_batched")
            .queue(rt.queue().clone())
            .global_work_size(batch * 256)
            .local_work_size(256)
            .arg(n as i32)
            .arg(batch as i32)
            .arg(&lowdin_m)
            .arg(&lowdin_e0) // res re-bound per call
            .arg_local::<f32>(256)
            .arg(&work_ids)
            .build()
            .map_err(map_ocl_err)?;
        let k_lowdin_acc = Kernel::builder()
            .program(&mat_prog)
            .name("lowdin_accept_batched")
            .queue(rt.queue().clone())
            .global_work_size(batch * 256)
            .local_work_size(256)
            .arg(n as i32)
            .arg(batch as i32)
            .arg(&lowdin_e0)
            .arg(&lowdin_e1)
            .arg(&lowdin_t)
            .arg(&x_buf)
            .arg(&work_ids)
            .build()
            .map_err(map_ocl_err)?;
        // Same accept kernel, output bound to `c` — the warm AO basis
        // metric-repair (G=BᵀS_newB, B←B·(3I−G)/2) across geometry changes.
        let k_lowdin_acc_c = Kernel::builder()
            .program(&mat_prog)
            .name("lowdin_accept_batched")
            .queue(rt.queue().clone())
            .global_work_size(batch * 256)
            .local_work_size(256)
            .arg(n as i32)
            .arg(batch as i32)
            .arg(&lowdin_e0)
            .arg(&lowdin_e1)
            .arg(&lowdin_t)
            .arg(&c)
            .arg(&work_ids)
            .build()
            .map_err(map_ocl_err)?;

        // §17.6: EigKind::Purify — persistent TC2 solver. In-loop solve:
        // hp = Xᵀ·H_scc·X (existing cold GEMM handles) → warm-seeded TC2
        // steps on d_a/d_b → d = X·K·Xᵀ → mulliken(d,S). K stays in
        // d_a/d_b across SCC iterations — the previous iteration's
        // converged projector is the warm seed for the next H_scc (same
        // geometry ⇒ same X); set_geometry clears `seeded`.
        let purify = if eig_kind == crate::qmqm::gpu_eigen::EigKind::Purify {
            let (pwg, ptile, pgemm, pshape) =
                crate::qmqm::gpu_purify::purify_shape_config(n)?;
            let psrc = crate::qmqm::gpu_purify::render_purify_source(n, pwg, ptile, pgemm, pshape);
            let pprog = rt.build_program(&psrc)?;
            let d_a = rt.zero_buffer::<f32>(batch * nn)?;
            let d_b = rt.zero_buffer::<f32>(batch * nn)?;
            let nocc = rt.zero_buffer::<f32>(batch)?;
            let traces = rt.zero_buffer::<f32>(batch)?;
            let errs = rt.zero_buffer::<f32>(batch)?;
            let done = rt.zero_buffer::<i32>(batch)?;
            let pend = rt.zero_buffer::<i32>(batch)?;
            let ptol: f32 = std::env::var("RUST_DFTB_PURIFY_TOL")
                .ok().and_then(|s| s.parse().ok()).unwrap_or(1e-5);
            let steps_cold: usize = std::env::var("RUST_DFTB_PURIFY_COLD_STEPS")
                .ok().and_then(|s| s.parse().ok()).unwrap_or(60);
            let k_init_a = Kernel::builder()
                .program(&pprog)
                .name("tc2_init_batched")
                .queue(rt.queue().clone())
                .global_work_size(batch * pwg)
                .local_work_size(pwg)
                .arg(&hp)
                .arg(&d_a)
                .arg(&traces)
                .arg(n as i32)
                .arg(batch as i32)
                .arg(&done) // warm fallback: certified replicas keep their K
                .build()
                .map_err(map_ocl_err)?;
            // DMM warm-update scratch + knobs (sparse-proven recipe —
            // replaces the refuted δK0-shift / XL-extrapolation seeds).
            let t_buf = rt.zero_buffer::<f32>(batch * nn)?;
            let y_buf = rt.zero_buffer::<f32>(batch * nn)?;
            let spans = rt.zero_buffer::<f32>(batch)?;
            let rh = rt.zero_buffer::<f32>(batch)?;
            // Warm solve = certificate-gated schedule (chat doc §17 option
            // A — a predetermined SMALL count with a device convergence
            // flag; NOT the old fixed 16×DMM+8×McWeeny+4×TC2, ~57 launches
            // regardless of seed quality). Round 0 certifies the carried
            // projector; each round = DMM + McWeeny retract + re-cert, all
            // gated on the device `pend` mask so certified replicas pay
            // launch overhead only. Replicas still above cert_tol keep the updated K and continue
            // next SCC iteration (co-iteration). A full Palser+TC2 rerun
            // after every warm iter is RUST_DFTB_PURIFY_FALLBACK=1 only.
            let corr_rounds: usize = std::env::var("RUST_DFTB_PURIFY_CORR")
                .ok().and_then(|s| s.parse().ok()).unwrap_or(2);
            let cert_tol: f32 = std::env::var("RUST_DFTB_PURIFY_RTOL")
                .ok().and_then(|s| s.parse().ok()).unwrap_or(1e-3);
            let dmm_eta: f32 = std::env::var("RUST_DFTB_PURIFY_DMM_ETA")
                .ok().and_then(|s| s.parse().ok()).unwrap_or(1.0);
            // Trust region per DMM step: s_eff = min(η/Δε, cap/‖G‖_F).
            let dmm_cap: f32 = std::env::var("RUST_DFTB_PURIFY_DMM_CAP")
                .ok().and_then(|s| s.parse().ok()).unwrap_or(10.0);
            let k_step = Kernel::builder()
                .program(&pprog)
                .name("tc2_step_batched")
                .queue(rt.queue().clone())
                .global_work_size(batch * pwg)
                .local_work_size(pwg)
                .arg(&d_a)
                .arg(&d_b)
                .arg(&nocc)
                .arg(&traces)
                .arg(&errs)
                .arg(&done)
                .arg(ptol)
                .arg(n as i32)
                .arg(batch as i32)
                .arg(1i32) // mirror_done — keep ping-pong parity per replica
                .build()
                .map_err(map_ocl_err)?;
            // Back-transform GEMM handles — batched_gemm_active honours
            // the compact work domain like the other in-loop GEMMs.
            // temp = X·K (one handle per ping-pong side), d = temp·x_t.
            const PT_K: usize = 32;
            let pgws = ocl::SpatialDims::Three(
                ((n + MAT_TILE_N - 1) / MAT_TILE_N) * MAT_TILE_N,
                ((n + MAT_TILE_M - 1) / MAT_TILE_M) * MAT_TILE_M,
                batch,
            );
            let plws = ocl::SpatialDims::Two(MAT_TILE_N, MAT_TILE_M);
            let pa_loc = MAT_TILE_M * PT_K;
            let pb_loc = MAT_TILE_N * (PT_K + 1);
            let mut mk_pg = |a: &Buffer<f32>, b: &Buffer<f32>, co: &Buffer<f32>, alpha: f32, mask: &Buffer<i32>| {
                Kernel::builder()
                    .program(&mat_prog)
                    .name("batched_gemm_active")
                    .queue(rt.queue().clone())
                    .global_work_size(pgws.clone())
                    .local_work_size(plws.clone())
                    .arg(n as i32)
                    .arg(batch as i32)
                    .arg(0i32)
                    .arg(0i32)
                    .arg(alpha)
                    .arg(0.0f32)
                    .arg(a)
                    .arg(b)
                    .arg(co)
                    .arg_local::<f32>(pa_loc)
                    .arg_local::<f32>(pb_loc)
                    .arg(mask)
                    .arg(&work_ids)
                    .build()
                    .map_err(map_ocl_err)
            };
            // D = 2·X·K·Xᵀ — the production density convention carries the
            // closed-shell ×2 (build_density_occ_batched folds it in);
            // mulliken(D,S) then yields Ne electrons, not nocc.
            let k_xk_a = mk_pg(&x_buf, &d_a, &temp, 2.0, &active)?;
            let k_xk_b = mk_pg(&x_buf, &d_b, &temp, 2.0, &active)?;
            let k_txd = mk_pg(&temp, &x_t, &d, 1.0, &active)?;
            let nn_cache = batch * n * n;
            let geom_c = rt.zero_buffer::<f32>(nn_cache)?;
            let h0_orth = rt.zero_buffer::<f32>(nn_cache)?;
            // Y = K·(XᵀS). Bound here, before the regtile program build
            // mutably borrows rt (mk_pg holds the queue).
            let k_kc_a = mk_pg(&d_a, &geom_c, &y_buf, 1.0, &active)?;
            let k_kc_b = mk_pg(&d_b, &geom_c, &y_buf, 1.0, &active)?;
            // DMM GEMM handles — the K operand sits on the solve-time
            // ping-pong side, so those args are rebound per solve via
            // set_arg (built against d_a as the placeholder). These gate on
            // `pend` (not `active`): comm_gate clears pend[sid] the moment a
            // replica certifies → its GEMM workgroups exit immediately.
            //   T = hp·K → t_buf      Y = K·T → y_buf
            //   K² = K·K → t_buf      K³ = t_buf·K → y_buf   (retract)
            // Default for n≥64 is the measured general-GEMM winner
            // (11×11 × 8×8 regs, 88-wide tile). At n=28 that tile is
            // mostly padding and lost to 16×16 (formic 0.30 → 0.34 ms/iter).
            // RUST_DFTB_PURIFY_MM=tiled|regtile forces either kernel.
            let regtile = match std::env::var("RUST_DFTB_PURIFY_MM").ok().as_deref() {
                Some("tiled") => false,
                Some("regtile") => true,
                _ => n >= 64,
            };
            let (g_hk, g_kx, g_kk, g_tk, dmm_wg, dmm_ab) = if regtile {
                let prog = crate::qmqm::gpu_gemm::dmm_regtile_program(rt)?;
                let wg = crate::qmqm::gpu_gemm::DMM_REGTILE_WG;
                let mk = |a: &Buffer<f32>, b: &Buffer<f32>, c: &Buffer<f32>| {
                    crate::qmqm::gpu_gemm::dmm_regtile_kernel(
                        rt, &prog, n, batch, a, b, c, &pend, &work_ids,
                    )
                };
                let g_hk = mk(&hp, &d_a, &t_buf)?;
                let g_kx = mk(&d_a, &t_buf, &y_buf)?;
                let g_kk = mk(&d_a, &d_a, &t_buf)?;
                let g_tk = mk(&t_buf, &d_a, &y_buf)?;
                (g_hk, g_kx, g_kk, g_tk, wg, (2u32, 3u32))
            } else {
                let g_hk = mk_pg(&hp, &d_a, &t_buf, 1.0, &pend)?;
                let g_kx = mk_pg(&d_a, &t_buf, &y_buf, 1.0, &pend)?;
                let g_kk = mk_pg(&d_a, &d_a, &t_buf, 1.0, &pend)?;
                let g_tk = mk_pg(&t_buf, &d_a, &y_buf, 1.0, &pend)?;
                (g_hk, g_kx, g_kk, g_tk, 0usize, (6u32, 7u32))
            };
            let k_span = Kernel::builder()
                .program(&pprog).name("spec_span_batched")
                .queue(rt.queue().clone())
                .global_work_size(batch * pwg).local_work_size(pwg)
                .arg(&hp).arg(&spans).arg(n as i32).arg(batch as i32)
                .build().map_err(map_ocl_err)?;
            let k_dmm_upd = Kernel::builder()
                .program(&pprog).name("dmm_update_batched")
                .queue(rt.queue().clone())
                .global_work_size(batch * pwg).local_work_size(pwg)
                .arg(&d_a).arg(&t_buf).arg(&y_buf).arg(&spans)
                .arg(dmm_eta).arg(dmm_cap).arg(n as i32).arg(batch as i32)
                .arg(&pend)
                .build().map_err(map_ocl_err)?;
            let k_mcweeny = Kernel::builder()
                .program(&pprog).name("mcweeny_combine_batched")
                .queue(rt.queue().clone())
                .global_work_size(batch * pwg).local_work_size(pwg)
                .arg(&d_a).arg(&t_buf).arg(&y_buf).arg(n as i32).arg(batch as i32)
                .arg(&pend)
                .build().map_err(map_ocl_err)?;
            let k_comm = Kernel::builder()
                .program(&pprog).name("comm_gate_batched")
                .queue(rt.queue().clone())
                .global_work_size(batch * pwg).local_work_size(pwg)
                .arg(&t_buf).arg(&rh).arg(n as i32).arg(batch as i32)
                .arg(&done).arg(&pend).arg(cert_tol)
                .build().map_err(map_ocl_err)?;
            let bold_state = rt.zero_buffer::<f32>(8)?;
            let k_bold_seed = Kernel::builder()
                .program(&pprog).name("bold_seed_batched")
                .queue(rt.queue().clone())
                .global_work_size(1).local_work_size(1)
                .arg(&rh).arg(&bold_state)
                .build().map_err(map_ocl_err)?;
            let k_bold_arm = Kernel::builder()
                .program(&pprog).name("bold_arm_flag_batched")
                .queue(rt.queue().clone())
                .global_work_size(1).local_work_size(1)
                .arg(&bold_state).arg(0i32)
                .build().map_err(map_ocl_err)?;
            let k_bold_trust = Kernel::builder()
                .program(&pprog).name("bold_trust_flag_batched")
                .queue(rt.queue().clone())
                .global_work_size(1).local_work_size(1)
                .arg(&rh).arg(&bold_state)
                .build().map_err(map_ocl_err)?;
            let k_bold_pend = Kernel::builder()
                .program(&pprog).name("bold_pend_batched")
                .queue(rt.queue().clone())
                .global_work_size(batch * pwg).local_work_size(pwg)
                .arg(&bold_state).arg(&pend).arg(batch as i32)
                .build().map_err(map_ocl_err)?;
            let k_copy = |src: &Buffer<f32>, dst: &Buffer<f32>, gate: i32| {
                Kernel::builder()
                    .program(&pprog).name("bold_kcopy_batched")
                    .queue(rt.queue().clone())
                    .global_work_size(batch * pwg).local_work_size(pwg)
                    .arg(src).arg(dst).arg(&bold_state).arg(gate)
                    .arg(n as i32).arg(batch as i32)
                    .build()
                    .map_err(map_ocl_err)
            };
            let k_bold_restore_a = k_copy(&d_b, &d_a, 6)?;
            let k_bold_restore_b = k_copy(&d_a, &d_b, 6)?;
            let k_dmm_veta = Kernel::builder()
                .program(&pprog).name("dmm_update_veta_batched")
                .queue(rt.queue().clone())
                .global_work_size(batch * pwg).local_work_size(pwg)
                .arg(&d_a).arg(&t_buf).arg(&y_buf).arg(&spans)
                .arg(&bold_state).arg(1.0e6f32).arg(n as i32).arg(batch as i32)
                .arg(&pend)
                .build().map_err(map_ocl_err)?;
            let k_bold_trace = Kernel::builder()
                .program(&pprog).name("bold_trace_batched")
                .queue(rt.queue().clone())
                .global_work_size(pwg).local_work_size(pwg)
                .arg(&d_a).arg(&rh).arg(&bold_state).arg(n as i32)
                .build().map_err(map_ocl_err)?;
            if n_atoms > wg_mull {
                return Err(DftbError::InvalidInput(format!(
                    "mulliken_kc: n_atoms {n_atoms} exceeds workgroup {wg_mull}"
                )));
            }
            let k_prep = Kernel::builder()
                .program(&mat_prog).name("orth_dv_ct_batched")
                .queue(rt.queue().clone())
                .global_work_size(batch * wg_mull).local_work_size(wg_mull)
                .arg(n as i32).arg(n_atoms as i32).arg(batch as i32)
                .arg(&geom_c).arg(&v).arg(orb_atom_buf).arg(&h_scc)
                .arg(&active).arg(&work_ids)
                .build().map_err(map_ocl_err)?;
            let k_hpsym = Kernel::builder()
                .program(&mat_prog).name("hp_from_h0_sym_batched")
                .queue(rt.queue().clone())
                .global_work_size(batch * wg_mull).local_work_size(wg_mull)
                .arg(n as i32).arg(batch as i32)
                .arg(&h0_orth).arg(&temp).arg(&hp)
                .arg(&active).arg(&work_ids)
                .build().map_err(map_ocl_err)?;
            let k_mull_kc = Kernel::builder()
                .program(&mat_prog).name("mulliken_kc_batched")
                .queue(rt.queue().clone())
                .global_work_size(batch * wg_mull).local_work_size(wg_mull)
                .arg(n as i32).arg(n_atoms as i32).arg(batch as i32)
                .arg(&x_buf).arg(&y_buf).arg(orb_atom_buf).arg(&q_new)
                .arg_local::<f32>(n)
                .arg(&active).arg(&work_ids)
                .build().map_err(map_ocl_err)?;
            Some(PurifyScc {
                k_init_a,
                k_step,
                k_xk_a,
                k_xk_b,
                k_txd,
                k_span,
                g_hk,
                g_kx,
                g_kk,
                g_tk,
                dmm_wg,
                pur_wg: pwg,
                dmm_ab,
                k_dmm_upd,
                k_mcweeny,
                k_comm,
                d_a,
                d_b,
                t_buf,
                y_buf,
                spans,
                rh,
                rh_host: vec![0.0; batch],
                nocc,
                nocc_host: vec![0.0; batch],
                traces,
                errs,
                done,
                pend,
                swapped: false,
                seeded: false,
                warm: std::env::var("RUST_DFTB_PURIFY_WARM").ok().as_deref() != Some("0"),
                corr_rounds,
                cert_tol,
                fb_pending: true,
                fallback: std::env::var("RUST_DFTB_PURIFY_FALLBACK").ok().as_deref() == Some("1"),
                dmm_eta,
                dmm_cap,
                steps_cold,
                gxy: (
                    ((n + MAT_TILE_N - 1) / MAT_TILE_N) * MAT_TILE_N,
                    ((n + MAT_TILE_M - 1) / MAT_TILE_M) * MAT_TILE_M,
                ),
                h0: h0_buf.clone(),
                geom_c,
                h0_orth,
                k_prep,
                k_hpsym,
                k_kc_a,
                k_kc_b,
                k_mull_kc,
                orth_ready: false,
                bold_state,
                k_bold_seed,
                k_bold_arm,
                k_bold_pend,
                k_bold_trust,
                k_bold_restore_a,
                k_bold_restore_b,
                k_dmm_veta,
                k_bold_trace,
            })
        } else {
            None
        };

        let mut plan = Self {
            n,
            n_atoms,
            batch,
            q_gpu,
            dq,
            v,
            v_ext,
            h_scc,
            temp,
            hp,
            cp,
            c,
            sc,
            d,
            q_new,
            q_next,
            active,
            state_ok,
            ones,
            work_ids,
            work_ids_host: (0..batch as i32).collect(),
            work_n: batch,
            lg,
            tr,
            dot,
            rms,
            occ_mask,
            occ_idx,
            occ_w,
            mu_out,
            eig_diag,
            eig_rho,
            x_buf,
            x_t,
            s_work,
            s_v,
            s_v_scaled,
            lambda_min,
            jacobi_diag,
            diis_q_hist,
            diis_r_hist,
            diis_buf_idx,
            diis_n_filled,
            diis_coeffs,
            diis_flag,
            diis_reason,
            diis_max_hist,
            eig_diag_host: vec![0.0; batch * n],
            eig_rho_host: vec![0.0; batch * n],
            mask_host: vec![0; batch * n],
            e_scal_host: vec![0.0; batch * 4],
            rms_host: vec![0.0; batch],
            active_host: vec![1; batch],
            state_ok_host: vec![1; batch],
            lambda_min_host: vec![0.0; batch],
            jacobi_diag_h: vec![0.0; batch * 4],
            lowdin_e0_host: vec![0.0; batch],
            lowdin_e1_host: vec![0.0; batch],
            k_dq_v_hscc,
            k_matmul_xh,
            k_matmul_tx,
            k_matmul_xc,
            k_matmul_xh_warm,
            k_matmul_tx_warm,
            k_transpose,
            k_jacobi,
            k_jacobi_warm,
            k_bjacobi,
            k_bjacobi_warm,
            k_extract_diag,
            k_select_occ,
            k_fermi_occ,
            k_density,
            k_edm,
            k_occ_renorm,
            k_occ_snorm,
            k_occ_rayleigh,
            k_mulliken,
            k_sc_gemm,
            k_csnorm,
            k_mulliken_cs,
            k_residual_mix,
            k_diis,
            k_commit,
            purify,
            k_frobenius_trace,
            k_dot,
            k_dot_q0,
            matmul_buf_base,
            n_occ: 0,
            n_odd: 0,
            kT: 0.0,
            fermi_ref: std::env::var("RUST_DFTB_FERMI_REF").ok().as_deref() == Some("1"),
            occ_w_host: vec![0.0; batch * n],
            occ_repair: true,
            occ_repair_scc: true,
            direct_pop: std::env::var("RUST_DFTB_POP").ok().as_deref() != Some("density"),
            jacobi_tail: std::env::var("RUST_DFTB_JACOBI_NOTAIL").ok().as_deref() != Some("1"),
            block_mode,
            jacobi_rotlog,
            x_warm: false,
            x_reuse: true,
            b_warm: false,
            k_s_jacobi,
            k_s_invsqrt,
            k_s_scale,
            k_s_xgemm,
            lowdin_t,
            lowdin_m,
            lowdin_q,
            lowdin_e0,
            lowdin_e1,
            k_lowdin_gemm,
            k_lowdin_qf,
            k_metric,
            k_lowdin_acc,
            k_lowdin_acc_c,
            k_energy_reduce,
            e_scal,
            k_rep_energy: None,
            rep_coords: None,
            rep_species_idx: None,
            rep_spline_offsets: None,
            rep_spline_data: None,
            rep_e_rep: None,
            rep_n_species: 0,
            cdft: None,
            ktime: std::env::var("RUST_DFTB_KTIME").ok().as_deref() == Some("1"),
            kt_arm: Cell::new(false),
            kt_ev: RefCell::new(Vec::new()),
        };
        plan.set_geometry(rt, s_buf).map_err(|e| {
            DftbError::InvalidInput(format!("GpuSccPlan::new initial S^{{-1/2}}+repair: {e}"))
        })?;
        if std::env::var_os("RUST_DFTB_KINFO").is_some() {
            use ocl::enums::KernelWorkGroupInfo::{LocalMemSize, PrivateMemSize, WorkGroupSize};
            let dev = *rt.device();
            let show = |name: &str, k: &Kernel| {
                eprintln!(
                    "[kinfo] n={} batch={} {name}: local={:?} private={:?} max_wg={:?}",
                    n,
                    batch,
                    k.wg_info(dev, LocalMemSize).ok(),
                    k.wg_info(dev, PrivateMemSize).ok(),
                    k.wg_info(dev, WorkGroupSize).ok()
                );
            };
            show("batched_gemm_active", &plan.k_matmul_xh);
            show("jacobi", &plan.k_jacobi);
            if let Some(p) = &plan.purify {
                show("tc2_step", &p.k_step);
                show(if p.dmm_wg > 0 { "dmm_regtile" } else { "dmm_gemm" }, &p.g_hk);
                show("dmm_update", &p.k_dmm_upd);
            }
        }
        Ok(plan)
    }

    /// R1: bind the per-solve scalars — n_occ/kT-derived args (occupation,
    /// density, Rayleigh weight flag). Called once per solve entry
    /// (scc_mix top / scc_step* wrappers / finalize), never per iteration.
    /// Reads `self.kT`, so it must run AFTER smearing is set.
    pub fn bind_solve_params(&mut self, n_occ: usize) -> Result<()> {
        if self.n_odd != 0 && (self.kT <= 0.0 || self.purify.is_some()) {
            return Err(DftbError::InvalidInput(format!("odd electron count needs Fermi smearing (kT={}) and an eigensolver, not purification (purify={})", self.kT, self.purify.is_some())));
        }
        let n_el = (2 * n_occ + self.n_odd) as i32;
        let use_w = (self.kT > 0.0) as i32;
        let n_den = if self.kT > 0.0 {
            self.n as i32
        } else {
            n_occ as i32
        };
        // R5: Jacobi tail runs the μ solve only on the n>64 kernel (the
        // n≤64 local kernel has no tail — fermi_occ covers that path).
        let fermi_tail =
            (self.kT > 0.0 && !self.fermi_ref && self.n > 64 && self.jacobi_tail) as i32;
        self.k_select_occ
            .set_arg(1u32, n_occ as i32)
            .map_err(map_ocl_err)?;
        self.k_fermi_occ
            .set_arg(2u32, n_el)
            .map_err(map_ocl_err)?;
        self.k_fermi_occ
            .set_arg(3u32, self.kT)
            .map_err(map_ocl_err)?;
        self.k_density.set_arg(2u32, n_den).map_err(map_ocl_err)?;
        self.k_density.set_arg(8u32, use_w).map_err(map_ocl_err)?;
        self.k_mulliken_cs
            .set_arg(8u32, use_w)
            .map_err(map_ocl_err)?;
        self.k_occ_rayleigh
            .set_arg(10u32, use_w)
            .map_err(map_ocl_err)?;
        self.k_occ_renorm
            .set_arg(7u32, use_w)
            .map_err(map_ocl_err)?;
        if self.n > 64 {
            self.k_jacobi
                .set_arg(7u32, fermi_tail)
                .map_err(map_ocl_err)?;
            self.k_jacobi
                .set_arg(8u32, n_el)
                .map_err(map_ocl_err)?;
            self.k_jacobi.set_arg(9u32, self.kT).map_err(map_ocl_err)?;
            if let Some(k) = self.k_jacobi_warm.as_mut() {
                k.set_arg(7u32, fermi_tail).map_err(map_ocl_err)?;
                k.set_arg(8u32, n_el).map_err(map_ocl_err)?;
                k.set_arg(9u32, self.kT).map_err(map_ocl_err)?;
            }
        }
        self.n_occ = n_occ;
        // §17.6: purify path — upload the Tr target (nocc per system).
        if let Some(pur) = self.purify.as_mut() {
            for x in pur.nocc_host.iter_mut() {
                *x = n_occ as f32;
            }
            pur.nocc.write(&pur.nocc_host).enq().map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// R1: bind the mixer scalars — alpha + device convergence tolerance.
    /// Separate from bind_solve_params so eval-time finalize can't leave a
    /// stale rms_tol on the DIIS handle.
    pub fn bind_mix_params(&mut self, alpha: f32, rms_tol: f32) -> Result<()> {
        self.k_diis.set_arg(2u32, alpha).map_err(map_ocl_err)?;
        self.k_diis.set_arg(16u32, rms_tol).map_err(map_ocl_err)?;
        self.k_residual_mix
            .set_arg(2u32, alpha)
            .map_err(map_ocl_err)?;
        Ok(())
    }

    // ---- T06 Phase B: compact launch-domain helpers ----
    // Every per-replica kernel is built once with a `batch`-wide grid; the
    // SCC chunk loop shrinks the domain via `cmd().global_work_size()` per launch —
    // no rebuilds, no new args. `work_ids[..work_n]` maps launch-domain
    // index → physical slot, so compact launches touch only active slots.

    /// 1D kernels: build grid is `batch × fac` → launch `work_n × fac`.
    /// One-GEMM H′ and Mulliken on the bold step. `RUST_DFTB_BOLD_CHEAP=0`
    /// keeps the two-GEMM form (Xᵀ·H·X and X·K·Xᵀ).
    fn bold_one_gemm() -> bool {
        std::env::var("RUST_DFTB_BOLD_CHEAP").ok().as_deref() != Some("0")
    }

    /// Host trust loop: a `read_buffer` (queue finish) on every attempt,
    /// plus a full-matrix read for Tr(K). `RUST_DFTB_BOLD_DIAG=1`.
    fn bold_diag() -> bool {
        std::env::var("RUST_DFTB_BOLD_DIAG").ok().as_deref() == Some("1")
    }

    fn enq1(&self, k: &Kernel, fac: usize, name: &'static str) -> Result<()> {
        unsafe {
            if self.ktime && self.kt_arm.get() {
                let mut ev = Event::empty();
                k.cmd()
                    .global_work_size(self.work_n * fac)
                    .enew(&mut ev)
                    .enq()
                    .map_err(map_ocl_err)?;
                self.kt_ev.borrow_mut().push((name, ev));
            } else {
                k.cmd()
                    .global_work_size(self.work_n * fac)
                    .enq()
                    .map_err(map_ocl_err)?;
            }
            Ok(())
        }
    }

    /// 3D GEMM launches: fixed (x, y) extents; replica axis = `work_n`.
    fn enq3(&self, k: &Kernel, xy: (usize, usize), name: &'static str) -> Result<()> {
        unsafe {
            if self.ktime && self.kt_arm.get() {
                let mut ev = Event::empty();
                k.cmd()
                    .global_work_size(ocl::SpatialDims::Three(xy.0, xy.1, self.work_n))
                    .enew(&mut ev)
                    .enq()
                    .map_err(map_ocl_err)?;
                self.kt_ev.borrow_mut().push((name, ev));
            } else {
                k.cmd()
                    .global_work_size(ocl::SpatialDims::Three(xy.0, xy.1, self.work_n))
                    .enq()
                    .map_err(map_ocl_err)?;
            }
            Ok(())
        }
    }

    /// Matmul handle: 1D full-local kernel for n≤64, tiled 3D otherwise.
    fn enq_mm(&self, k: &Kernel, name: &'static str) -> Result<()> {
        if self.lg.mm_1d > 0 {
            self.enq1(k, self.lg.mm_1d, name)
        } else {
            self.enq3(k, self.lg.mm, name)
        }
    }

    /// Start recording kernel events. No-op unless `RUST_DFTB_KTIME=1`.
    pub fn ktime_begin(&self) {
        self.kt_ev.borrow_mut().clear();
        self.kt_arm.set(self.ktime);
    }

    /// Drain recorded launches. Device time is CL_PROFILING START→END,
    /// summed per kernel. Disarms so the following readback is not counted.
    pub fn ktime_report(&self, title: &str) {
        self.kt_arm.set(false);
        if !self.ktime {
            return;
        }
        use ocl::enums::{ProfilingInfo, ProfilingInfoResult};
        use std::collections::BTreeMap;
        let evs = std::mem::take(&mut *self.kt_ev.borrow_mut());
        let mut acc: BTreeMap<&'static str, (u64, f64)> = BTreeMap::new();
        for (name, ev) in evs {
            let _ = ev.wait_for();
            if let (Ok(ProfilingInfoResult::Start(t0)), Ok(ProfilingInfoResult::End(t1))) = (
                ev.profiling_info(ProfilingInfo::Start),
                ev.profiling_info(ProfilingInfo::End),
            ) {
                let slot = acc.entry(name).or_insert((0, 0.0));
                slot.0 += 1;
                slot.1 += (t1 - t0) as f64 * 1e-6;
            }
        }
        let mut rows: Vec<(&str, u64, f64)> = acc.into_iter().map(|(n, (c, ms))| (n, c, ms)).collect();
        rows.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        let total: f64 = rows.iter().map(|r| r.2).sum();
        eprintln!("[ktime] {title}: kernel-exec {total:.2} ms");
        eprintln!("[ktime]   {:<42} {:>7} {:>10} {:>10} {:>6}", "kernel", "calls", "ms", "ms/call", "%");
        for (name, n, ms) in rows {
            eprintln!(
                "[ktime]   {name:<42} {n:>7} {ms:10.3} {:10.4} {:5.1}%",
                if n > 0 { ms / n as f64 } else { 0.0 },
                if total > 0.0 { 100.0 * ms / total } else { 0.0 }
            );
        }
    }

    /// Upload a compact work list (physical slot ids of still-active
    /// replicas) and shrink the launch domain to `ids.len()`. Idempotent:
    /// the device write is skipped when the list is unchanged. Call only at
    /// chunk boundaries where `active_host` was just read back.
    pub fn set_work_domain(&mut self, rt: &GpuRuntime, ids: &[i32]) -> Result<()> {
        if ids.is_empty() || ids.len() > self.batch {
            return Err(DftbError::InvalidInput(format!(
                "set_work_domain: {} ids outside 1..={}",
                ids.len(),
                self.batch
            )));
        }
        if let Some(i) = ids.iter().position(|&s| s < 0 || s as usize >= self.batch) {
            return Err(DftbError::InvalidInput(format!(
                "set_work_domain: ids[{i}]={} outside 0..{}",
                ids[i], self.batch
            )));
        }
        if ids != self.work_ids_host.as_slice() {
            self.work_ids.write(ids).enq().map_err(map_ocl_err)?;
            self.work_ids_host.clear();
            self.work_ids_host.extend_from_slice(ids);
        }
        self.work_n = ids.len();
        Ok(())
    }

    /// Restore the full launch domain — identity `work_ids`, `work_n =
    /// batch`. Called at SCC-loop exit and defensively before finalize so a
    /// compact tail list can never leak into eval/force/readback paths.
    pub fn restore_work_domain(&mut self, rt: &GpuRuntime) -> Result<()> {
        if self.work_n != self.batch {
            self.work_ids_host = (0..self.batch as i32).collect();
            self.work_ids
                .write(&self.work_ids_host)
                .enq()
                .map_err(map_ocl_err)?;
            self.work_n = self.batch;
        }
        Ok(())
    }

    /// Current launch-domain width (compact list length during the SCC
    /// chunk loop, `batch` otherwise). Diagnostic.
    pub fn work_n(&self) -> usize {
        self.work_n
    }

    /// §17.6: purify-path in-loop solve — hp = Xᵀ·H_scc·X → warm-seeded
    /// TC2 steps → d = X·K·Xᵀ → mulliken(d,S). Replaces
    /// eigh_solve→occupation→eigh_finish→populations inside the SCC
    /// iteration. Fixed step budget (errs/traces/done are device-side
    /// diagnostics — no host convergence readback inside the chunk).
    /// Purify kernels launch the full domain: SCC-converged replicas
    /// still burn WGs (they freeze via done[] only within an iter).
    fn purify_solve_enq(&mut self, rt: &mut GpuRuntime) -> Result<()> {
        // Orthogonalize: hp = Xᵀ·H_scc·X — cold GEMM handles are always
        // geometry-current (x_buf/x_t refreshed by set_geometry).
        self.enq_mm(&self.k_matmul_xh, "batched_gemm_active  Xᵀ·H")?;
        self.enq_mm(&self.k_matmul_tx, "batched_gemm_active  (XᵀH)·X")?;
        rt.prof_tick("scc.pur_ortho");
        let work_n = self.work_n;
        let swapped = {
            let pur = self.purify.as_mut().ok_or_else(|| {
                DftbError::InvalidInput("purify_solve_enq: purify plan not built".into())
            })?;
            // Re-arm the freeze flags EVERY iteration — a latched done[s]=1
            // makes tc2_step a no-op for that replica (both cold and warm).
            // `pend` mirrors the SCC `active` mask: the DMM/certificate
            // GEMMs gate on it so a replica stops paying GEMMs the moment
            // the certificate passes (comm_gate clears pend on-device).
            pur.done.cmd().fill(0i32, None).enq().map_err(map_ocl_err)?;
            let gxy = pur.gxy;
            unsafe {
                self.active
                    .cmd()
                    .queue(rt.queue())
                    .copy(&pur.pend, None, Some(self.batch))
                    .enq()
                    .map_err(map_ocl_err)?;
            }
            let dmm_wg = pur.dmm_wg;
            let (arg_a, arg_b) = pur.dmm_ab;
            let (n_hk, n_kx, n_kk, n_tk) = if dmm_wg > 0 {
                (
                    "gemm_regtile_masked  H'·K",
                    "gemm_regtile_masked  K·T",
                    "gemm_regtile_masked  K·K",
                    "gemm_regtile_masked  (K·K)·K",
                )
            } else {
                (
                    "batched_gemm_active  H'·K",
                    "batched_gemm_active  K·T",
                    "batched_gemm_active  K·K",
                    "batched_gemm_active  (K·K)·K",
                )
            };
            let g3 = |k: &Kernel, name: &'static str| -> Result<()> { unsafe {
                if self.ktime && self.kt_arm.get() {
                    let mut ev = Event::empty();
                    let cmd = k.cmd();
                    let r = if dmm_wg > 0 {
                        cmd.global_work_size(work_n * dmm_wg).enew(&mut ev).enq()
                    } else {
                        cmd.global_work_size(ocl::SpatialDims::Three(gxy.0, gxy.1, work_n)).enew(&mut ev).enq()
                    };
                    r.map_err(map_ocl_err)?;
                    self.kt_ev.borrow_mut().push((name, ev));
                } else {
                    let cmd = k.cmd();
                    if dmm_wg > 0 {
                        cmd.global_work_size(work_n * dmm_wg).enq()
                    } else {
                        cmd.global_work_size(ocl::SpatialDims::Three(gxy.0, gxy.1, work_n)).enq()
                    }
                    .map_err(map_ocl_err)?;
                }
                Ok(())
            } };
            let built = |k: &Kernel, name: &'static str| -> Result<()> { unsafe {
                if self.ktime && self.kt_arm.get() {
                    let mut ev = Event::empty();
                    k.cmd().enew(&mut ev).enq().map_err(map_ocl_err)?;
                    self.kt_ev.borrow_mut().push((name, ev));
                } else {
                    k.cmd().enq().map_err(map_ocl_err)?;
                }
                Ok(())
            } };
            if pur.seeded && pur.warm {
                // ---- warm: cert-gated correction (chat §17 option A) ----
                // Seed = last converged K IN PLACE. Round 0 = certificate
                // only: a good carry needs zero corrections. Each round:
                // Y = K·T (T=H′K fresh from the cert), DMM subspace step,
                // McWeeny retract, re-certify. All launches are enqueued
                // unconditionally but every kernel/GEMM gates on the
                // device `pend` mask — certified replicas early-out.
                built(&pur.k_span, "spec_span_batched")?;
                let kbuf = if pur.swapped { &pur.d_b } else { &pur.d_a };
                pur.g_hk.set_arg(arg_b, kbuf).map_err(map_ocl_err)?;
                pur.g_kx.set_arg(arg_a, kbuf).map_err(map_ocl_err)?;
                pur.g_kk.set_arg(arg_a, kbuf).map_err(map_ocl_err)?;
                pur.g_kk.set_arg(arg_b, kbuf).map_err(map_ocl_err)?;
                pur.g_tk.set_arg(arg_b, kbuf).map_err(map_ocl_err)?;
                pur.k_dmm_upd.set_arg(0u32, kbuf).map_err(map_ocl_err)?;
                pur.k_mcweeny.set_arg(0u32, kbuf).map_err(map_ocl_err)?;
                g3(&pur.g_hk, n_hk)?;   // T = H′·K (seed certificate input)
                built(&pur.k_comm, "comm_gate_batched")?;
                rt.prof_tick("scc.pur_seedcert");
                for _ in 0..pur.corr_rounds {
                    g3(&pur.g_kx, n_kx)?;   // Y = K·T
                    built(&pur.k_dmm_upd, "dmm_update_batched")?;
                    g3(&pur.g_kk, n_kk)?;   // t_buf = K·K
                    g3(&pur.g_tk, n_tk)?;   // y_buf = t_buf·K
                    built(&pur.k_mcweeny, "mcweeny_combine_batched")?;
                    g3(&pur.g_hk, n_hk)?;   // T = H′·K (re-certify)
                    built(&pur.k_comm, "comm_gate_batched")?;
                }
                rt.prof_tick("scc.pur_corr");
                // Full Palser+TC2 after the short update. Off by default:
                // it turned every SCC iteration into a cold purify (~6 ms
                // at n=86, batch=400) and lost to warm Jacobi. Set
                // RUST_DFTB_PURIFY_FALLBACK=1 to restore that schedule.
                // mirror_done=0 + even step count keeps final K on the
                // start side so `swapped` stays valid.
                if pur.fallback {
                    pur.k_init_a.set_arg(1u32, kbuf).map_err(map_ocl_err)?;
                    built(&pur.k_init_a, "tc2_init_batched")?;
                    pur.k_step.set_arg(9u32, 0i32).map_err(map_ocl_err)?; // mirror_done=0
                    let cur = pur.swapped;
                    let steps_fb = pur.steps_cold + (pur.steps_cold & 1); // force even
                    for i in 0..steps_fb {
                        let (din, dout) = if (i & 1) == (cur as usize) {
                            (&pur.d_a, &pur.d_b)
                        } else {
                            (&pur.d_b, &pur.d_a)
                        };
                        pur.k_step.set_arg(0u32, din).map_err(map_ocl_err)?;
                        pur.k_step.set_arg(1u32, dout).map_err(map_ocl_err)?;
                        built(&pur.k_step, "tc2_step_batched")?;
                    }
                    pur.k_step.set_arg(9u32, 1i32).map_err(map_ocl_err)?; // restore mirror
                }
            } else {
                // Cold: Palser–Gershgorin init hp → d_a, then TC2.
                built(&pur.k_init_a, "tc2_init_batched")?;
                pur.swapped = false;
                pur.seeded = true;
                for _ in 0..pur.steps_cold {
                    if pur.swapped {
                        pur.k_step.set_arg(0u32, &pur.d_b).map_err(map_ocl_err)?;
                        pur.k_step.set_arg(1u32, &pur.d_a).map_err(map_ocl_err)?;
                    } else {
                        pur.k_step.set_arg(0u32, &pur.d_a).map_err(map_ocl_err)?;
                        pur.k_step.set_arg(1u32, &pur.d_b).map_err(map_ocl_err)?;
                    }
                    built(&pur.k_step, "tc2_step_batched")?;
                    pur.swapped = !pur.swapped;
                }
                rt.prof_tick("scc.pur_tc2");
            }
            // ---- R_H certificate on the FINAL K (both paths) ----
            // T = H′·K → t_buf, then rh = ‖T−Tᵀ‖_F/(2‖T‖_F). One extra
            // GEMM; comm≈0 certifies the occupied subspace (trace +
            // idempotency alone accept wrong-subspace projectors).
            {
                let kbuf = if pur.swapped { &pur.d_b } else { &pur.d_a };
                pur.g_hk.set_arg(arg_b, kbuf).map_err(map_ocl_err)?;
                g3(&pur.g_hk, n_hk)?;
                built(&pur.k_comm, "comm_gate_batched")?;
            }
            if std::env::var_os("RUST_DFTB_PURIFY_DEBUG").is_some() {
                let mut tr_h = vec![0.0f32; self.batch.min(4)];
                let mut er_h = vec![0.0f32; self.batch.min(4)];
                let mut rh_h = vec![0.0f32; self.batch.min(4)];
                rt.read_buffer(&pur.traces, &mut tr_h)?;
                rt.read_buffer(&pur.errs, &mut er_h)?;
                rt.read_buffer(&pur.rh, &mut rh_h)?;
                eprintln!("[purify] tr={tr_h:?} er={er_h:?} rh={rh_h:?} seeded={}", pur.seeded);
                // Certificate: ‖H'K − KH'‖_F on replica 0 (host f64). The
                // correct occupied projector commutes with H'; an
                // idempotent wrong-subspace projector passes tr/er but
                // fails this.
                let n = self.n;
                let mut h_h = vec![0.0f32; n * n];
                let mut k_h = vec![0.0f32; n * n];
                rt.read_buffer(&self.hp, &mut h_h)?;
                let kbuf = if pur.swapped { &pur.d_b } else { &pur.d_a };
                rt.read_buffer(kbuf, &mut k_h)?;
                let mut c2 = 0.0f64;
                for i in 0..n {
                    for j in 0..n {
                        let mut c = 0.0f64;
                        for l in 0..n {
                            c += h_h[i * n + l] as f64 * k_h[l * n + j] as f64
                                - k_h[i * n + l] as f64 * h_h[l * n + j] as f64;
                        }
                        c2 += c * c;
                    }
                }
                eprintln!("[purify] comm=‖H'K−KH'‖_F={:.3e}", c2.sqrt());
            }
            pur.swapped
        };
        rt.prof_tick("scc.pur_cert");
        // D = X·K·Xᵀ — `swapped` mirrors purify_tc2_batched: the newest K
        // lives in d_b when swapped. These handles are batched_gemm_active
        // → enq3 with the tiled extents honours the compact work domain.
        let pur = self.purify.as_ref().unwrap();
        self.enq3(if swapped { &pur.k_xk_b } else { &pur.k_xk_a }, pur.gxy, "batched_gemm_active  X·K")?;
        self.enq3(&pur.k_txd, pur.gxy, "batched_gemm_active  (XK)·Xᵀ")?;
        rt.prof_tick("scc.pur_back");
        self.enq1(&self.k_mulliken, self.lg.mull, "mulliken_charges_batched")?;
        rt.prof_tick("scc.mulliken");
        if std::env::var_os("RUST_DFTB_PURIFY_DEBUG").is_some() {
            let mut q_h = vec![0.0f32; self.n_atoms.min(4)];
            rt.read_buffer(&self.q_new, &mut q_h)?;
            let mut q_in = vec![0.0f32; self.n_atoms.min(4)];
            rt.read_buffer(&self.q_gpu, &mut q_in)?;
            eprintln!("[purify] q_in={q_in:?} q_out={q_h:?}");
        }
        Ok(())
    }

    /// One geometry step from the carried orthogonal K. Up to two
    /// accepted commutator steps, then one McWeeny. η starts at 8. A
    /// step that raises R_H is restored and η is halved — fixed η = 8
    /// climbed on the dense 0.02 Å step (2.3e-2 → 6.0e-2). No charge
    /// mixer, no TC2. Returns (R_H before, R_H after McWeeny, Tr(K) of
    /// replica 0, η of the last accepted step, number accepted).
    pub fn geom_bold_dmm(&mut self, rt: &mut GpuRuntime) -> Result<(f32, f32, f32, f32, usize)> {
        self.geom_bold_dmm_capped(rt, 2)
    }

    /// Same step with a fixed cap on accepted commutator steps. The
    /// Hamiltonian is not rebuilt. `max_acc` is the only difference from
    /// `geom_bold_dmm` (which uses 2).
    pub fn geom_bold_dmm_capped(
        &mut self,
        rt: &mut GpuRuntime,
        max_acc: usize,
    ) -> Result<(f32, f32, f32, f32, usize)> {
        if max_acc == 0 || max_acc > 32 {
            return Err(DftbError::InvalidInput(format!(
                "geom_bold_dmm_capped: max_acc={max_acc} outside 1..=32"
            )));
        }
        if self.n_occ == 0 {
            return Err(DftbError::InvalidInput(
                "geom_bold_dmm: n_occ is 0 — SCC has not bound the occupation".into(),
            ));
        }
        {
            let pur = self.purify.as_ref().ok_or_else(|| {
                DftbError::InvalidInput("geom_bold_dmm: purify plan was not built".into())
            })?;
            if !pur.seeded {
                return Err(DftbError::InvalidInput(
                    "geom_bold_dmm: K is not seeded — refuse to invent a Palser density".into(),
                ));
            }
        }
        if self.work_ids_host.len() != self.work_n
            || self.work_ids_host.iter().enumerate().any(|(i, &s)| s != i as i32)
        {
            return Err(DftbError::InvalidInput(format!(
                "geom_bold_dmm: work domain is not replicas 0..{} — the checkpoint copies that prefix",
                self.work_n
            )));
        }
        self.activate_all(rt)?;
        self.enq_dq_v_hscc()?;
        if Self::bold_one_gemm() {
            if self.cdft.is_some() {
                return Err(DftbError::InvalidInput(
                    "geom_bold_dmm: one-GEMM H' does not apply the CDFT shift — set RUST_DFTB_BOLD_CHEAP=0".into(),
                ));
            }
            let ready = self.purify.as_ref().unwrap().orth_ready;
            if !ready {
                return Err(DftbError::InvalidInput(
                    "geom_bold_dmm: orthogonal H0'/XᵀS cache is empty — set_geometry did not refresh it".into(),
                ));
            }
            // V is in `v`. T = D·Cᵀ overwrites h_scc; M = Xᵀ·T lands in temp.
            self.enq1(&self.purify.as_ref().unwrap().k_prep, self.lg.mull, "orth_dv_ct_batched")?;
            self.enq_mm(&self.k_matmul_xh, "batched_gemm_active  Xᵀ·(D Cᵀ)")?;
            self.enq1(&self.purify.as_ref().unwrap().k_hpsym, self.lg.mull, "hp_from_h0_sym_batched")?;
        } else {
            self.enq_mm(&self.k_matmul_xh, "batched_gemm_active  Xᵀ·H")?;
            self.enq_mm(&self.k_matmul_tx, "batched_gemm_active  (XᵀH)·X")?;
        }
        let host_report = {
            let pur = self.purify.as_mut().unwrap();
            let work_n = self.work_n;
            let pwg = pur.pur_wg;
            let dmm_wg = pur.dmm_wg;
            let gxy = pur.gxy;
            let (arg_a, arg_b) = pur.dmm_ab;
            let (n_hk, n_kx, n_kk, n_tk) = if dmm_wg > 0 {
                (
                    "gemm_regtile_masked  H'·K",
                    "gemm_regtile_masked  K·T",
                    "gemm_regtile_masked  K·K",
                    "gemm_regtile_masked  (K·K)·K",
                )
            } else {
                (
                    "batched_gemm_active  H'·K",
                    "batched_gemm_active  K·T",
                    "batched_gemm_active  K·K",
                    "batched_gemm_active  (K·K)·K",
                )
            };
            let g3 = |k: &Kernel, name: &'static str| -> Result<()> { unsafe {
                if self.ktime && self.kt_arm.get() {
                    let mut ev = Event::empty();
                    let cmd = k.cmd();
                    let r = if dmm_wg > 0 {
                        cmd.global_work_size(work_n * dmm_wg).enew(&mut ev).enq()
                    } else {
                        cmd.global_work_size(ocl::SpatialDims::Three(gxy.0, gxy.1, work_n)).enew(&mut ev).enq()
                    };
                    r.map_err(map_ocl_err)?;
                    self.kt_ev.borrow_mut().push((name, ev));
                } else {
                    let cmd = k.cmd();
                    if dmm_wg > 0 {
                        cmd.global_work_size(work_n * dmm_wg).enq()
                    } else {
                        cmd.global_work_size(ocl::SpatialDims::Three(gxy.0, gxy.1, work_n)).enq()
                    }
                    .map_err(map_ocl_err)?;
                }
                Ok(())
            } };
            let built = |k: &Kernel, name: &'static str| -> Result<()> { unsafe {
                let gws = work_n * pwg;
                if self.ktime && self.kt_arm.get() {
                    let mut ev = Event::empty();
                    k.cmd().global_work_size(gws).enew(&mut ev).enq().map_err(map_ocl_err)?;
                    self.kt_ev.borrow_mut().push((name, ev));
                } else {
                    k.cmd().global_work_size(gws).enq().map_err(map_ocl_err)?;
                }
                Ok(())
            } };
            let arm = |pur: &mut PurifyScc| -> Result<()> {
                pur.pend.cmd().fill(1i32, None).enq().map_err(map_ocl_err)?;
                pur.done.cmd().fill(0i32, None).enq().map_err(map_ocl_err)?;
                Ok(())
            };
            arm(pur)?;
            built(&pur.k_span, "spec_span_batched")?;
            let kbuf_is_b = pur.swapped;
            let kbuf = if kbuf_is_b { &pur.d_b } else { &pur.d_a };
            pur.g_hk.set_arg(arg_b, kbuf).map_err(map_ocl_err)?;
            pur.g_kx.set_arg(arg_a, kbuf).map_err(map_ocl_err)?;
            pur.g_kk.set_arg(arg_a, kbuf).map_err(map_ocl_err)?;
            pur.g_kk.set_arg(arg_b, kbuf).map_err(map_ocl_err)?;
            pur.g_tk.set_arg(arg_b, kbuf).map_err(map_ocl_err)?;
            pur.k_dmm_upd.set_arg(0u32, kbuf).map_err(map_ocl_err)?;
            pur.k_mcweeny.set_arg(0u32, kbuf).map_err(map_ocl_err)?;
            pur.k_dmm_veta.set_arg(0u32, kbuf).map_err(map_ocl_err)?;
            pur.k_bold_trace.set_arg(0u32, kbuf).map_err(map_ocl_err)?;
            pur.k_bold_arm.set_arg(1u32, max_acc as i32).map_err(map_ocl_err)?;
            let one = |k: &Kernel, name: &'static str| -> Result<()> { unsafe {
                if self.ktime && self.kt_arm.get() {
                    let mut ev = Event::empty();
                    k.cmd().global_work_size(1).enew(&mut ev).enq().map_err(map_ocl_err)?;
                    self.kt_ev.borrow_mut().push((name, ev));
                } else {
                    k.cmd().global_work_size(1).enq().map_err(map_ocl_err)?;
                }
                Ok(())
            } };
            // Certificate of the carried K, before any rotation.
            g3(&pur.g_hk, n_hk)?;
            built(&pur.k_comm, "comm_gate_batched")?;
            let diag = Self::bold_diag();
            let host_report = if diag {
                rt.read_buffer(&pur.rh, &mut pur.rh_host)?;
                let rh_raw = pur.rh_host[0];
                if !rh_raw.is_finite() {
                    return Err(DftbError::InvalidInput(format!(
                        "geom_bold_dmm: R_H(raw)={rh_raw} non-finite"
                    )));
                }
                arm(pur)?;
                // η starts at 8 with the trust cap lifted. A step that
                // raises R_H is put back and retried at half η. The cap
                // stays off: it would hide the step the trust region is
                // judging. Below η = 1/16 the carried K is kept as-is.
                pur.k_dmm_upd.set_arg(5u32, 1.0e6f32).map_err(map_ocl_err)?;
                let nn = self.work_n * self.n * self.n;
                let mut eta = 8.0f32;
                let mut rh_now = rh_raw;
                let mut n_acc = 0usize;
                while n_acc < max_acc && eta >= 1.0 / 16.0 {
                    unsafe {
                        let (src, dst) = if kbuf_is_b {
                            (&pur.d_b, &pur.d_a)
                        } else {
                            (&pur.d_a, &pur.d_b)
                        };
                        src.cmd().queue(rt.queue()).copy(dst, None, Some(nn)).enq().map_err(map_ocl_err)?;
                    }
                    pur.k_dmm_upd.set_arg(4u32, eta).map_err(map_ocl_err)?;
                    arm(pur)?;
                    g3(&pur.g_hk, n_hk)?;
                    g3(&pur.g_kx, n_kx)?;
                    built(&pur.k_dmm_upd, "dmm_update_batched")?;
                    arm(pur)?;
                    g3(&pur.g_hk, n_hk)?;
                    built(&pur.k_comm, "comm_gate_batched")?;
                    rt.read_buffer(&pur.rh, &mut pur.rh_host)?;
                    let rh_try = pur.rh_host[0];
                    if !rh_try.is_finite() {
                        return Err(DftbError::InvalidInput(format!(
                            "geom_bold_dmm: R_H={rh_try} non-finite at η={eta}"
                        )));
                    }
                    if rh_try > rh_now {
                        unsafe {
                            let (src, dst) = if kbuf_is_b {
                                (&pur.d_a, &pur.d_b)
                            } else {
                                (&pur.d_b, &pur.d_a)
                            };
                            src.cmd().queue(rt.queue()).copy(dst, None, Some(nn)).enq().map_err(map_ocl_err)?;
                        }
                        eta *= 0.5;
                    } else {
                        rh_now = rh_try;
                        n_acc += 1;
                    }
                }
                let eta_acc = if n_acc == 0 { 0.0 } else { eta };
                pur.k_dmm_upd.set_arg(4u32, pur.dmm_eta).map_err(map_ocl_err)?;
                pur.k_dmm_upd.set_arg(5u32, pur.dmm_cap).map_err(map_ocl_err)?;
                g3(&pur.g_kk, n_kk)?;
                g3(&pur.g_tk, n_tk)?;
                built(&pur.k_mcweeny, "mcweeny_combine_batched")?;
                arm(pur)?;
                g3(&pur.g_hk, n_hk)?;
                built(&pur.k_comm, "comm_gate_batched")?;
                rt.read_buffer(&pur.rh, &mut pur.rh_host)?;
                let rh = pur.rh_host[0];
                let n = self.n;
                let mut k_h = vec![0.0f32; n * n];
                let kbuf = if kbuf_is_b { &pur.d_b } else { &pur.d_a };
                rt.read_buffer(kbuf, &mut k_h)?;
                let mut tr = 0.0f32;
                for i in 0..n {
                    tr += k_h[i * n + i];
                }
                if !rh.is_finite() || !tr.is_finite() {
                    return Err(DftbError::InvalidInput(format!(
                        "geom_bold_dmm: R_H={rh} Tr(K)={tr} non-finite"
                    )));
                }
                Some((rh_raw, rh, tr, eta_acc, n_acc))
            } else {
                // One rejected halving plus the accepted steps. η = 8
                // rejects once on the 0.02 Å step and η = 4 then accepts;
                // a longer reject chain fails below rather than stopping short.
                one(&pur.k_bold_seed, "bold_seed_batched")?;
                let n_try = max_acc + 1;
                for _ in 0..n_try {
                    one(&pur.k_bold_arm, "bold_arm_flag_batched")?;
                    built(&pur.k_bold_pend, "bold_pend_batched")?;
                    // Queued device copy, same as the diagnostic loop. A
                    // kernel copy of the whole prefix was slower than the sync
                    // it replaced.
                    unsafe {
                        let (src, dst) = if kbuf_is_b {
                            (&pur.d_b, &pur.d_a)
                        } else {
                            (&pur.d_a, &pur.d_b)
                        };
                        let nn = self.work_n * self.n * self.n;
                        src.cmd().queue(rt.queue()).copy(dst, None, Some(nn)).enq().map_err(map_ocl_err)?;
                    }
                    g3(&pur.g_hk, n_hk)?;
                    g3(&pur.g_kx, n_kx)?;
                    built(&pur.k_dmm_veta, "dmm_update_veta_batched")?;
                    g3(&pur.g_hk, n_hk)?;
                    built(&pur.k_comm, "comm_gate_batched")?;
                    one(&pur.k_bold_trust, "bold_trust_flag_batched")?;
                    if kbuf_is_b {
                        built(&pur.k_bold_restore_b, "bold_kcopy_batched")?;
                    } else {
                        built(&pur.k_bold_restore_a, "bold_kcopy_batched")?;
                    }
                }
                arm(pur)?;
                g3(&pur.g_kk, n_kk)?;
                g3(&pur.g_tk, n_tk)?;
                built(&pur.k_mcweeny, "mcweeny_combine_batched")?;
                g3(&pur.g_hk, n_hk)?;
                built(&pur.k_comm, "comm_gate_batched")?;
                built(&pur.k_bold_trace, "bold_trace_batched")?;
                None
            };
            host_report
        };
        let swapped = self.purify.as_ref().unwrap().swapped;
        if Self::bold_one_gemm() {
            let pur = self.purify.as_ref().unwrap();
            self.enq3(if swapped { &pur.k_kc_b } else { &pur.k_kc_a }, pur.gxy, "batched_gemm_active  K·(XᵀS)")?;
            self.enq1(&pur.k_mull_kc, self.lg.mull, "mulliken_kc_batched")?;
        } else {
            let pur = self.purify.as_ref().unwrap();
            self.enq3(if swapped { &pur.k_xk_b } else { &pur.k_xk_a }, pur.gxy, "batched_gemm_active  X·K")?;
            self.enq3(&pur.k_txd, pur.gxy, "batched_gemm_active  (XK)·Xᵀ")?;
            self.enq1(&self.k_mulliken, self.lg.mull, "mulliken_charges_batched")?;
        }
        let (rh_raw, rh, tr, eta_acc, n_acc) = if let Some(rep) = host_report {
            rep
        } else {
            let mut st = [0.0f32; 8];
            rt.read_buffer(&self.purify.as_ref().unwrap().bold_state, &mut st)?;
            if st[4] != 0.0 {
                return Err(DftbError::InvalidInput(format!(
                    "geom_bold_dmm: non-finite bold state rh_raw={} rh_now={} eta={} n_acc={} tr={}",
                    st[0], st[1], st[2], st[3], st[7]
                )));
            }
            let n_acc = st[3] as usize;
            if n_acc < max_acc && st[2] >= 1.0 / 16.0 {
                return Err(DftbError::InvalidInput(format!(
                    "geom_bold_dmm: attempt budget exhausted with n_acc={n_acc} max_acc={max_acc} eta={} — set RUST_DFTB_BOLD_DIAG=1",
                    st[2]
                )));
            }
            let eta_acc = if n_acc == 0 { 0.0 } else { st[2] };
            (st[0], st[5], st[7], eta_acc, n_acc)
        };
        Ok((rh_raw, rh, tr, eta_acc, n_acc))
    }

    /// Replica 0 of the carried K and of the cached H'₀ = Xᵀ H0 X.
    /// Diagnostic read for the SCC-energy log. Not used by the step itself.
    pub fn read_bold_k_h0(&self, rt: &GpuRuntime, k: &mut [f32], h0p: &mut [f32]) -> Result<()> {
        let n2 = self.n * self.n;
        if k.len() != n2 || h0p.len() != n2 {
            return Err(DftbError::InvalidInput(format!(
                "read_bold_k_h0: K {} H0' {} != n² {n2}",
                k.len(),
                h0p.len()
            )));
        }
        let pur = self.purify.as_ref().ok_or_else(|| {
            DftbError::InvalidInput("read_bold_k_h0: purify plan was not built".into())
        })?;
        if !pur.orth_ready {
            return Err(DftbError::InvalidInput(
                "read_bold_k_h0: H0' cache is empty — set_geometry did not refresh it".into(),
            ));
        }
        let src = if pur.swapped { &pur.d_b } else { &pur.d_a };
        rt.read_buffer(src, k)?;
        rt.read_buffer(&pur.h0_orth, h0p)?;
        Ok(())
    }

    /// D10/R18: one fused launch for Δq → V=γΔq → H_scc. Replaces the
    /// delta_q + gamma_matvec + h_scc_update sequence (3 launches, and the
    /// dq/v global round-trip between them). All args bound at construction.
    /// Δq, V and H_scc at `q_gpu`, all replicas (shadow MD: no eigensolver follows).
    pub fn enq_hamiltonian(&mut self, rt: &mut GpuRuntime) -> Result<()> {
        self.restore_work_domain(rt)?;
        self.activate_all(rt)?;
        self.enq_dq_v_hscc()
    }

    /// Enqueue Δq·V, q0·V and the repulsive energy; `read_energy_tails` fetches them later, after the other kernels are queued.
    pub fn enq_energy_tails(&mut self) -> Result<()> {
        self.k_energy_reduce.set_arg(10u32, 0i32).map_err(map_ocl_err)?;
        self.k_energy_reduce.set_arg(11u32, 0i32).map_err(map_ocl_err)?;
        unsafe { self.k_energy_reduce.enq().map_err(map_ocl_err)?; }
        if let Some(ref k) = self.k_rep_energy { unsafe { k.enq().map_err(map_ocl_err)?; } }
        Ok(())
    }

    /// −½Δq·V − q0·V + E_rep per replica: everything of the energy except 2·Tr(CᵀHC).
    pub fn read_energy_tails(&mut self, rt: &GpuRuntime) -> Result<Vec<f64>> {
        rt.read_buffer(&self.e_scal, &mut self.e_scal_host)?;
        let mut e: Vec<f64> = self.e_scal_host.chunks(4).map(|s| -0.5 * s[2] - s[3]).collect();
        if let Some(ref b) = self.rep_e_rep {
            let mut r = vec![0.0f32; self.batch];
            rt.read_buffer(b, &mut r)?;
            for (e, r) in e.iter_mut().zip(&r) { *e += *r as f64; }
        }
        Ok(e)
    }

    fn enq_dq_v_hscc(&mut self) -> Result<()> {
        self.enq1(&self.k_dq_v_hscc, self.lg.fuse, "fused_dq_v_hscc_batched")?;
        // Dense_Multi_CDFT: λ_F·½S(w_μ+w_ν) constraint shift on top of the
        // freshly built H_scc — every rebuild (SCC iter, finalize, eval).
        if let Some(c) = &self.cdft {
            c.enq_shift_n(self.work_n)?;
        }
        Ok(())
    }

    /// Eigenproblem solve: h_scc → rotated matrix in `hp` (eigenvalues on
    /// its diagonal), eigenvectors in `cp` (cold) or `c` (warm).
    ///
    /// Warm path (b_warm, n>64): A = cᵀ·H_scc·c — c is the previous
    /// eigenbasis, S-orthonormal, so the projected problem is already
    /// near-diagonal and Jacobi exits in ~1-2 sweeps. Jacobi rotates c
    /// in place (init_v=1): on exit c IS the new eigenvector matrix —
    /// no X·C′ back-transform GEMM at all.
    /// Cold path: A = Xᵀ·H_scc·X, Jacobi with V=I into cp.
    /// R1: all kernels fully bound at construction — warm path uses the
    /// c-bound handle variants (k_*_warm), cold the x-bound ones. Zero
    /// per-iteration set_arg.
    /// `want_eig`: also run extract_diag → eig_diag (finalize/eval need
    /// it; in-loop the production smeared path doesn't — the Jacobi tail
    /// reads the spectrum straight off hp's diagonal).
    fn eigh_solve(&mut self, rt: &GpuRuntime, want_eig: bool) -> Result<()> {
        if self.b_warm && self.n > 64 {
            let k_xh = self.k_matmul_xh_warm.as_ref().ok_or_else(|| {
                DftbError::InvalidInput("warm GEMM handle missing for n>64".into())
            })?;
            let k_tx = self.k_matmul_tx_warm.as_ref().ok_or_else(|| {
                DftbError::InvalidInput("warm GEMM handle missing for n>64".into())
            })?;
            let k_j = if self.block_mode {
                self.k_bjacobi_warm.as_ref().ok_or_else(|| {
                    DftbError::InvalidInput("warm block-Jacobi handle missing".into())
                })?
            } else {
                self.k_jacobi_warm.as_ref().ok_or_else(|| {
                    DftbError::InvalidInput("warm Jacobi handle missing for n>64".into())
                })?
            };
            self.enq_mm(k_xh, "batched_gemm_active  cᵀ·H")?;
            rt.prof_tick("scc.gemm_th");
            self.enq_mm(k_tx, "batched_gemm_active  (cᵀH)·c")?;
            rt.prof_tick("scc.gemm_th2");
            let jfac = if self.block_mode {
                self.lg.bjac
            } else {
                self.lg.jac
            };
            self.enq1(k_j, jfac, if self.block_mode { "block_jacobi_1wg" } else { "jacobi_resident_batched" })?;
            rt.prof_tick("scc.jacobi");
            // W1 (§14): NO report_jacobi here — read_buffer → queue.finish()
            // drained the whole pipeline mid-iteration, once per SCC iter.
            // Diag stays on device; the host certifies once at solve end
            // via check_jacobi().
        } else {
            self.enq_mm(&self.k_matmul_xh, "batched_gemm_active  Xᵀ·H")?;
            rt.prof_tick("scc.gemm_th");
            self.enq_mm(&self.k_matmul_tx, "batched_gemm_active  (XᵀH)·X")?;
            rt.prof_tick("scc.gemm_th2");
            let k_j = if self.block_mode {
                self.k_bjacobi
                    .as_ref()
                    .ok_or_else(|| DftbError::InvalidInput("block-Jacobi handle missing".into()))?
            } else {
                &self.k_jacobi
            };
            let jfac = if self.block_mode {
                self.lg.bjac
            } else {
                self.lg.jac
            };
            self.enq1(k_j, jfac, if self.block_mode { "block_jacobi_1wg" } else { "jacobi_resident_batched" })?;
            rt.prof_tick("scc.jacobi");
            // W1: deferred to check_jacobi() at solve end (see above).
        }
        // R5: eig_diag is needed whenever the standalone occupation kernels
        // (select_occ/fermi_occ) run — integer occ, fermi_ref, and ANY smeared
        // path without the fused Jacobi tail (n≤64 local kernel has no tail:
        // fermi_occ bisects on eig_diag — stale zeros gave uniform occ_w=2/3
        // and a constant map → false "convergence" at [5.33,1.33,1.33] on H2O).
        // Also needed for the finalize/eval readback. Skipped only when the
        // fused n>64 tail produced occ_w, or block mode (kernel writes it).
        if !self.block_mode
            && (want_eig || self.kT <= 0.0 || self.fermi_ref || self.n <= 64 || !self.jacobi_tail)
        {
            // T06: flat grid is padded work_n*n — both the slot id and the
            // diag output index remap through work_ids.
            let g = ((self.work_n * self.n + 63) / 64) * 64;
            unsafe {
                if self.ktime && self.kt_arm.get() {
                    let mut ev = Event::empty();
                    self.k_extract_diag.cmd().global_work_size(g).enew(&mut ev).enq().map_err(map_ocl_err)?;
                    self.kt_ev.borrow_mut().push(("extract_diagonal_batched", ev));
                } else {
                    self.k_extract_diag.cmd().global_work_size(g).enq().map_err(map_ocl_err)?;
                }
            }
        }
        rt.prof_tick("scc.extract_diag");
        Ok(())
    }

    /// Eigenvector production after `eigh_solve`+`occupation`. Warm: c is
    /// already the eigenbasis — S-metric column renorm arrests f32 drift.
    /// Cold: renorm occupied C′ columns then c = X·C′; marks b_warm so the
    /// next solve at the same geometry can take the warm path.
    fn eigh_finish(&mut self, _rt: &GpuRuntime, renorm: bool) -> Result<()> {
        if self.b_warm && self.n > 64 {
            // T03: on the direct-population path the S-metric renorm is done
            // by cs_normalize on the materialized SC (populations() step);
            // snormalize's per-column S streaming is redundant there.
            if renorm && !self.direct_pop {
                unsafe {
                    self.enq1(&self.k_occ_snorm, self.lg.sn, "snormalize_batched")?;
                }
            }
        } else {
            if renorm {
                self.enq1(&self.k_occ_renorm, self.lg.ren, "occ_normalize_batched")?;
            }
            self.enq_mm(&self.k_matmul_xc, "batched_gemm_active  X·C′")?;
            self.b_warm = self.n > 64;
        }
        Ok(())
    }

    /// T03: population step after `eigh_finish` has produced the final AO
    /// eigenvectors `c`. Direct path: SC=S·C once (tiled GEMM), optional
    /// paired renorm of C/SC (the S-metric repair that snormalize did),
    /// then Mulliken charges straight from C,SC — no density matrix.
    /// Legacy path (`direct_pop=false`): D build + Mulliken(D,S).
    fn populations(&mut self, rt: &mut GpuRuntime, renorm: bool) -> Result<()> {
        if self.direct_pop {
            self.enq3(&self.k_sc_gemm, self.lg.sc, "batched_gemm_active  S·C")?;
            rt.prof_tick("scc.sc_gemm");
            if renorm {
                self.enq1(&self.k_csnorm, self.lg.cs, "cs_normalize_batched")?;
            }
            self.enq1(&self.k_mulliken_cs, self.lg.mull, "mulliken_cs_batched")?;
        } else {
            self.enq1(&self.k_density, self.lg.den, "density_batched")?;
            rt.prof_tick("scc.density");
            self.enq1(&self.k_mulliken, self.lg.mull, "mulliken_charges_batched")?;
            rt.prof_tick("scc.mulliken");
        }
        Ok(())
    }

    /// Metric-repair the warm AO basis B (=c) against a new overlap S:
    ///   G = BᵀSB, B ← B·(3I−G)/2  — same Newton step as the Löwdin repair,
    /// looped up to LOWDIN_REUSE_MAX times (quadratic convergence: a
    /// metric defect ~0.3 needs all 3 steps to reach 1e-5).
    /// Returns max ‖BᵀSB−I‖∞ after the accepted steps.
    /// Newton residual bound: for the inverse-sqrt map g→(3g−g²)/2 the
    /// per-eigenvalue residual contracts as |r'| = r²(3+r)/4 ≤ ¾e²+¼e³ with
    /// e = ‖G−I‖∞ (row-sum ≥ ‖·‖₂). Rigorous certification of a step
    /// WITHOUT computing G1 (W7/I13).
    fn newton_bound(e: f32) -> f32 {
        0.75 * e * e + 0.25 * e * e * e
    }

    fn repair_basis_c(&mut self, rt: &GpuRuntime, s_buf: &Buffer<f32>) -> Result<f32> {
        let mut e1m = 0.0f32;
        for _ in 0..Self::LOWDIN_REUSE_MAX {
            unsafe {
                set_lowdin_gemm(&self.k_lowdin_gemm, 1, 0, &self.c, s_buf, &self.lowdin_t)?; // T = BᵀS
                self.k_lowdin_gemm.enq().map_err(map_ocl_err)?;
                set_lowdin_gemm(
                    &self.k_lowdin_gemm,
                    0,
                    0,
                    &self.lowdin_t,
                    &self.c,
                    &self.lowdin_m,
                )?; // G = T·B
                self.k_lowdin_gemm.enq().map_err(map_ocl_err)?;
                self.k_metric
                    .set_arg(3u32, &self.lowdin_e0)
                    .map_err(map_ocl_err)?;
                self.k_metric.enq().map_err(map_ocl_err)?; // e0 = ‖G−I‖∞ (row-sum)
                self.k_lowdin_qf.enq().map_err(map_ocl_err)?; // Q = (3I−G)/2
                set_lowdin_gemm(
                    &self.k_lowdin_gemm,
                    0,
                    0,
                    &self.c,
                    &self.lowdin_q,
                    &self.lowdin_t,
                )?; // B1 = B·Q
                self.k_lowdin_gemm.enq().map_err(map_ocl_err)?;
            }
            // W7: ONE readback per attempt. If the Newton bound certifies
            // EVERY replica (bound < tol), the step is applied unconditionally
            // — T2/G1/e1/accept and the second readback are provable dead work.
            rt.read_buffer(&self.lowdin_e0, &mut self.lowdin_e0_host)?;
            let mut e0m = 0.0f32;
            let mut all_cert = true;
            for b in 0..self.batch {
                let e0 = self.lowdin_e0_host[b];
                if !e0.is_finite() {
                    return Err(DftbError::InvalidInput(format!(
                        "warm-basis repair replica {b}: e0={e0} non-finite"
                    )));
                }
                e0m = e0m.max(e0);
                if Self::newton_bound(e0) >= Self::LOWDIN_REUSE_TOL {
                    all_cert = false;
                }
            }
            if all_cert {
                let len = self.batch * self.n * self.n;
                unsafe {
                    self.lowdin_t
                        .cmd()
                        .queue(rt.queue())
                        .copy(&self.c, None, Some(len))
                        .enq()
                        .map_err(map_ocl_err)?;
                }
                return Ok(Self::newton_bound(e0m)); // certified upper bound on true e1
            }
            // Uncertified replicas → measured verification + guarded accept.
            unsafe {
                set_lowdin_gemm(
                    &self.k_lowdin_gemm,
                    1,
                    0,
                    &self.lowdin_t,
                    s_buf,
                    &self.lowdin_q,
                )?; // T2 = B1ᵀS
                self.k_lowdin_gemm.enq().map_err(map_ocl_err)?;
                set_lowdin_gemm(
                    &self.k_lowdin_gemm,
                    0,
                    0,
                    &self.lowdin_q,
                    &self.lowdin_t,
                    &self.lowdin_m,
                )?; // G1 = T2·B1
                self.k_lowdin_gemm.enq().map_err(map_ocl_err)?;
                self.k_metric
                    .set_arg(3u32, &self.lowdin_e1)
                    .map_err(map_ocl_err)?;
                self.k_metric.enq().map_err(map_ocl_err)?; // e1 = ‖G1−I‖∞
                self.k_lowdin_acc_c.enq().map_err(map_ocl_err)?; // B ← B1 if e1<e0
            }
            rt.read_buffer(&self.lowdin_e1, &mut self.lowdin_e1_host)?;
            e1m = 0.0;
            for b in 0..self.batch {
                let (e0, e1) = (self.lowdin_e0_host[b], self.lowdin_e1_host[b]);
                if !e0.is_finite() || !e1.is_finite() {
                    return Err(DftbError::InvalidInput(format!(
                        "warm-basis repair replica {b}: e0={e0} e1={e1} non-finite"
                    )));
                }
                // If the accept kernel rejected the step (e1≥e0), c is
                // unchanged and the effective residual is e0, not e1.
                e1m = e1m.max(if e1 < e0 { e1 } else { e0 });
            }
            if e1m < Self::LOWDIN_REUSE_TOL {
                break;
            }
        }
        Ok(e1m)
    }

    /// Update the Löwdin transform for a new geometry. Call this when the
    /// overlap matrix changes (e.g. between relaxation steps).
    /// Copies S into a workspace and overwrites `x_buf` in place — no Buffer/Kernel alloc.
    /// §12 D6: accept XᵀSX−I ∞-norm below this after Newton reuse — the same
    /// level the post-Jacobi polish reaches (≈3e-7), well under the 1e-5 that
    /// would measurably perturb eigenpairs.
    const LOWDIN_REUSE_TOL: f32 = 1e-5;
    /// Max Newton steps before falling back to full Jacobi(S). Quadratic
    /// convergence: 1 step ≈ (δS)², so 3 steps cover a decade of overlap drift.
    const LOWDIN_REUSE_MAX: usize = 3;

    pub fn set_geometry(&mut self, rt: &mut GpuRuntime, s_buf: &Buffer<f32>) -> Result<()> {
        self.set_geometry_inner(rt, s_buf, false)
    }

    /// Geometry update that keeps the purified projector. For a small
    /// move the previous K is the SCC guess in the new orthogonal basis
    /// (X is Newton-repaired in this same call). A charge reset still
    /// goes through `reset_purify`.
    pub fn set_geometry_keep_k(&mut self, rt: &mut GpuRuntime, s_buf: &Buffer<f32>) -> Result<()> {
        self.set_geometry_inner(rt, s_buf, true)
    }

    fn set_geometry_inner(
        &mut self,
        rt: &mut GpuRuntime,
        s_buf: &Buffer<f32>,
        keep_purify: bool,
    ) -> Result<()> {
        // Lazy-X (2026-09-13): repair the warm AO basis B (=c) FIRST — when it
        // certifies (the common FIRE-step case), the whole Löwdin X path
        // (≤3 Newton iters of GEMMs+readbacks, possibly a cold Jacobi(S),
        // plus the Xᵀ transpose) is dead work because the warm eigensolve
        // never touches X. X is repaired/rebuilt ONLY on the cold path —
        // i.e. when B repair fails or was never warm. This is not a silent
        // fallback: the cold path is the certified primary route; the warm
        // basis is an accelerator that must pass the same metric check.
        // §17.6: K is expressed in the previous orthogonal basis. The
        // default drops it and the next solve starts from Palser.
        // `keep_purify` leaves it as the guess after a small move; X is
        // still repaired below.
        if !keep_purify {
            if let Some(pur) = self.purify.as_mut() {
                pur.seeded = false;
                pur.fb_pending = true;
            }
        }
        let mut b_ok = false;
        if self.b_warm {
            let e = self.repair_basis_c(rt, s_buf)?;
            if e < Self::LOWDIN_REUSE_TOL {
                eprintln!("[GpuSccPlan] warm basis metric-repaired ‖BᵀSB−I‖∞={e:.2e}");
                b_ok = true;
            } else {
                eprintln!(
                    "[GpuSccPlan] warm basis repair failed ‖BᵀSB−I‖∞={e:.2e} — next solve cold"
                );
                self.b_warm = false;
            }
        }
        if !b_ok {
            // D6: warm X from the previous geometry — Newton-polish it against
            // the new S (M = XᵀSX is already ≈I for small moves). Rebuild X
            // from a full Jacobi(S) only when the metric refuses to certify.
            let mut reused = false;
            if self.x_warm && self.x_reuse {
                for _ in 0..Self::LOWDIN_REUSE_MAX {
                    let e1 = self.repair_lowdin_gpu(rt, s_buf)?;
                    if e1 < Self::LOWDIN_REUSE_TOL {
                        reused = true;
                        break;
                    }
                }
                if !reused {
                    eprintln!("[GpuSccPlan] Löwdin X reuse exceeded tolerance after {} Newton steps — full Jacobi rebuild",
                        Self::LOWDIN_REUSE_MAX);
                }
            }
            if !reused {
                self.clear_jacobi_diag(rt)?; // T01: the S-Jacobi rebuild is its own window
                enqueue_sinv(
                    rt,
                    s_buf,
                    &self.s_work,
                    self.batch * self.n * self.n,
                    &self.k_s_jacobi,
                    self.k_s_invsqrt.as_ref(),
                    self.k_s_scale.as_ref(),
                    self.k_s_xgemm.as_ref(),
                )?;
                self.report_jacobi_all(rt, "S-Jacobi")?;
                rt.read_buffer(&self.lambda_min, &mut self.lambda_min_host)?;
                check_overlap_lambda(&self.lambda_min_host)?;
                self.repair_lowdin_gpu(rt, s_buf)?;
                self.x_warm = true;
            }
            // D6: refresh x_t = Xᵀ — H' = Xᵀ·H·X must not rely on X symmetric.
            unsafe {
                self.k_transpose.enq().map_err(map_ocl_err)?;
            }
        }
        self.refresh_orth_cache(s_buf)?;
        Ok(())
    }

    /// Cache C = XᵀS and H0' = Xᵀ H0 X for the one-GEMM bold update.
    /// Full batch only: the Löwdin GEMM launches the construction grid.
    fn refresh_orth_cache(&mut self, s_buf: &Buffer<f32>) -> Result<()> {
        if self.purify.is_none() {
            return Ok(());
        }
        if self.work_n != self.batch
            || self.work_ids_host.iter().enumerate().any(|(i, &s)| s != i as i32)
        {
            return Err(DftbError::InvalidInput(format!(
                "refresh_orth_cache: work domain is not replicas 0..{} — refuse a partial XᵀS",
                self.batch
            )));
        }
        let (geom_c, h0, h0_orth) = {
            let pur = self.purify.as_ref().unwrap();
            (pur.geom_c.clone(), pur.h0.clone(), pur.h0_orth.clone())
        };
        unsafe {
            set_lowdin_gemm(&self.k_lowdin_gemm, 0, 0, &self.x_t, s_buf, &geom_c)?;
            self.k_lowdin_gemm.enq().map_err(map_ocl_err)?;
            set_lowdin_gemm(&self.k_lowdin_gemm, 0, 0, &self.x_t, &h0, &self.temp)?;
            self.k_lowdin_gemm.enq().map_err(map_ocl_err)?;
            set_lowdin_gemm(&self.k_lowdin_gemm, 0, 0, &self.temp, &self.x_buf, &h0_orth)?;
            self.k_lowdin_gemm.enq().map_err(map_ocl_err)?;
        }
        self.purify.as_mut().unwrap().orth_ready = true;
        Ok(())
    }

    /// §12 D5: Löwdin X repair fully on GPU — replaces the CPU f64 serial-GEMM
    /// `repair_lowdin_x`. Five f32 `batched_gemm` calls:
    ///   T1 = Xᵀ·S, M = T1·X, X1 = X·(3I−M)/2, T2 = X1ᵀ·S, M1 = T2·X1.
    /// Accept per system where ‖M1−I‖∞ < ‖M−I‖∞; only 2·batch floats read back.
    /// The kernel accepts only on strict improvement, so an already-converged
    /// or NaN M1 leaves X untouched (fail-safe, no silent write).
    /// Returns max‖XᵀSX−I‖∞ after the accepted step (or e0 if rejected).
    fn repair_lowdin_gpu(&mut self, rt: &GpuRuntime, s_buf: &Buffer<f32>) -> Result<f32> {
        unsafe {
            set_lowdin_gemm(
                &self.k_lowdin_gemm,
                1,
                0,
                &self.x_buf,
                s_buf,
                &self.lowdin_t,
            )?; // T1 = XᵀS
            self.k_lowdin_gemm.enq().map_err(map_ocl_err)?;
            set_lowdin_gemm(
                &self.k_lowdin_gemm,
                0,
                0,
                &self.lowdin_t,
                &self.x_buf,
                &self.lowdin_m,
            )?; // M = T1·X
            self.k_lowdin_gemm.enq().map_err(map_ocl_err)?;
            self.k_metric
                .set_arg(3u32, &self.lowdin_e0)
                .map_err(map_ocl_err)?;
            self.k_metric.enq().map_err(map_ocl_err)?; // e0 = ‖M−I‖∞ (row-sum)
            self.k_lowdin_qf.enq().map_err(map_ocl_err)?; // Q = (3I−M)/2
            set_lowdin_gemm(
                &self.k_lowdin_gemm,
                0,
                0,
                &self.x_buf,
                &self.lowdin_q,
                &self.lowdin_t,
            )?; // X1 = X·Q
            self.k_lowdin_gemm.enq().map_err(map_ocl_err)?;
        }
        // W7: one readback; if the Newton bound ¾e0²+¼e0³ certifies EVERY
        // replica, apply X1 unconditionally — T2/M1/e1/accept are dead work.
        rt.read_buffer(&self.lowdin_e0, &mut self.lowdin_e0_host)?;
        let mut e0m = 0.0f32;
        let mut all_cert = true;
        for b in 0..self.batch {
            let e0 = self.lowdin_e0_host[b];
            if !e0.is_finite() {
                return Err(DftbError::InvalidInput(format!(
                    "Löwdin Newton replica {b}: residual non-finite e0={e0}"
                )));
            }
            e0m = e0m.max(e0);
            if Self::newton_bound(e0) >= Self::LOWDIN_REUSE_TOL {
                all_cert = false;
            }
        }
        if all_cert {
            let len = self.batch * self.n * self.n;
            unsafe {
                self.lowdin_t
                    .cmd()
                    .queue(rt.queue())
                    .copy(&self.x_buf, None, Some(len))
                    .enq()
                    .map_err(map_ocl_err)?;
            }
            eprintln!("[GpuSccPlan] Löwdin Newton max||XᵀSX−I||∞ {e0m:.3e} → bound {:.3e} (certified, skipped e1)",
                Self::newton_bound(e0m));
            return Ok(Self::newton_bound(e0m));
        }
        unsafe {
            set_lowdin_gemm(
                &self.k_lowdin_gemm,
                1,
                0,
                &self.lowdin_t,
                s_buf,
                &self.lowdin_q,
            )?; // T2 = X1ᵀS
            self.k_lowdin_gemm.enq().map_err(map_ocl_err)?;
            set_lowdin_gemm(
                &self.k_lowdin_gemm,
                0,
                0,
                &self.lowdin_q,
                &self.lowdin_t,
                &self.lowdin_m,
            )?; // M1 = T2·X1
            self.k_lowdin_gemm.enq().map_err(map_ocl_err)?;
            self.k_metric
                .set_arg(3u32, &self.lowdin_e1)
                .map_err(map_ocl_err)?;
            self.k_metric.enq().map_err(map_ocl_err)?; // e1 = ‖M1−I‖∞
            self.k_lowdin_acc.enq().map_err(map_ocl_err)?; // X ← X1 if e1<e0
        }
        rt.read_buffer(&self.lowdin_e1, &mut self.lowdin_e1_host)?;
        let mut e1m = 0.0f32;
        let mut nskip = 0usize;
        for b in 0..self.batch {
            let (e0, e1) = (self.lowdin_e0_host[b], self.lowdin_e1_host[b]);
            if !e1.is_finite() {
                return Err(DftbError::InvalidInput(format!(
                    "Löwdin Newton replica {b}: residual non-finite e1={e1}"
                )));
            }
            e1m = e1m.max(e1);
            if !(e1 < e0) {
                nskip += 1;
            }
        }
        eprintln!("[GpuSccPlan] Löwdin Newton max||XᵀSX−I||∞ {e0m:.3e} → {e1m:.3e} wrote={} skipped={nskip}", nskip < self.batch);
        Ok(if nskip < self.batch { e1m } else { e0m })
    }

    /// Set the initial charges for a new SCC solve (e.g. warm-start from
    /// a previous relaxation step).
    pub fn set_initial_charges(&mut self, rt: &GpuRuntime, init_q: &[f32]) -> Result<()> {
        if init_q.len() != self.batch * self.n_atoms {
            return Err(DftbError::InvalidInput(format!(
                "set_initial_charges: len {} != batch*n_atoms {}*{} = {}",
                init_q.len(),
                self.batch,
                self.n_atoms,
                self.batch * self.n_atoms
            )));
        }
        self.q_gpu.write(init_q).enq().map_err(map_ocl_err)?;
        Ok(())
    }

    /// Set the repulsive spline data for repulsive energy evaluation (R5).
    ///
    /// Arguments:
    /// - `coords` — `[batch*n_atoms*3]` atom coordinates in Bohr
    /// - `species_idx` — `[batch*n_atoms]` species index per atom (0-based)
    /// - `spline_offsets` — `[n_species*n_species]` offset into spline_data
    ///   (-1 = no spline for that pair)
    /// - `spline_data` — flat buffer with all spline coefficients
    /// - `n_species` — number of unique species
    /// - `max_intervals` — max number of spline intervals across all pairs
    ///
    /// Spline data layout per pair (at offset spline_offsets[p]):
    ///   [0]   n_intervals (i32 as f32 bit pattern)
    ///   [1]   cutoff (f32)
    ///   [2-4] exp_coeffs (a, b, c) (3 f32)
    ///   [5..5+max_intervals]  x_start (max_intervals f32)
    ///   [5+max_intervals..5+max_intervals+(max_intervals-1)*4]  sp_coeffs
    ///   [5+max_intervals+(max_intervals-1)*4..5+max_intervals+(max_intervals-1)*4+6]  sp_last_coeffs
    pub fn set_repulsive_splines(
        &mut self,
        rt: &mut GpuRuntime,
        coords: &[f32],
        species_idx: &[i32],
        spline_offsets: &[i32],
        spline_data: &[f32],
        n_species: usize,
        max_intervals: usize,
    ) -> Result<()> {
        let batch = self.batch;
        let n_atoms = self.n_atoms;

        // Upload buffers
        let rep_coords = rt.buffer_from_slice(coords)?;
        let rep_species_idx = rt.buffer_from_slice(species_idx)?;
        let rep_spline_offsets = rt.buffer_from_slice(spline_offsets)?;
        let rep_spline_data = rt.buffer_from_slice(spline_data)?;
        let rep_e_rep = rt.zero_buffer::<f32>(batch)?;

        // Build kernel with REP_MAX_INTERVALS specialization
        let source = MATRIX_KERNEL_TEMPLATE.replace(
            "#define REP_MAX_INTERVALS 30",
            &format!("#define REP_MAX_INTERVALS {}", max_intervals),
        );
        let prog = rt.build_program(&source)?;
        let wg = 256usize;
        let k_rep_energy = Kernel::builder()
            .program(&prog)
            .name("repulsive_energy_batched")
            .queue(rt.queue().clone())
            .global_work_size(batch * wg)
            .local_work_size(wg)
            .arg(n_atoms as i32)
            .arg(batch as i32)
            .arg(&rep_coords)
            .arg(&rep_species_idx)
            .arg(&rep_spline_offsets)
            .arg(n_species as i32)
            .arg(&rep_spline_data)
            .arg(&rep_e_rep)
            .arg(&self.work_ids)
            .build()
            .map_err(map_ocl_err)?;

        self.k_rep_energy = Some(k_rep_energy);
        self.rep_coords = Some(rep_coords);
        self.rep_species_idx = Some(rep_species_idx);
        self.rep_spline_offsets = Some(rep_spline_offsets);
        self.rep_spline_data = Some(rep_spline_data);
        self.rep_e_rep = Some(rep_e_rep);
        self.rep_n_species = n_species;
        Ok(())
    }

    /// Bind the repulsive-energy kernel's coord arg to a persistent buffer
    /// (e.g. `buf_coords_bohr`) — removes the per-geometry rep_coords upload.
    pub fn bind_rep_energy_coords(&mut self, coords: &Buffer<f32>) -> Result<()> {
        if let Some(ref mut k) = self.k_rep_energy {
            k.set_arg(2u32, coords).map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Update coordinates for repulsive energy evaluation (call when
    /// geometry changes, before compute_energy). DEPRECATED when the coord
    /// arg is bound to a persistent buffer via `bind_rep_energy_coords`.
    #[allow(dead_code)]
    pub fn set_repulsive_coords(&mut self, rt: &GpuRuntime, coords: &[f32]) -> Result<()> {
        if let Some(ref buf) = self.rep_coords {
            if coords.len() != self.batch * self.n_atoms * 3 {
                return Err(DftbError::InvalidInput(format!(
                    "set_repulsive_coords: len {} != batch*n_atoms*3 {}*{}*3 = {}",
                    coords.len(),
                    self.batch,
                    self.n_atoms,
                    self.batch * self.n_atoms * 3
                )));
            }
            buf.write(coords).enq().map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Run one SCC iteration step (steps 1-9 of the SCC loop).
    /// Returns the max RMS residual across all systems.
    ///
    /// All buffer args are from the plan's own scratch buffers; the caller
    /// only provides the persistent inputs (H0, S, gamma, q0, orb_atom).
    pub fn scc_step(&mut self, rt: &mut GpuRuntime, n_occ: usize, alpha: f32) -> Result<f32> {
        // T06: synchronous path always runs the full domain.
        self.restore_work_domain(rt)?;
        // R1: bind solve scalars once per call (this is the reference path —
        // the chunked hot loop binds once per solve instead).
        self.bind_solve_params(n_occ)?;
        self.bind_mix_params(alpha, 0.0)?;

        // 1-3. Δq → V=γΔq → H_scc = H0+½S(V_A+V_B) — one fused launch (D10/R18)
        self.enq_dq_v_hscc()?;

        if self.purify.is_some() {
            // §17.6: purify path — Xᵀ·H_scc·X → warm-seeded TC2 →
            // D = X·K·Xᵀ → mulliken(D,S). No eigensolve/occupation.
            self.purify_solve_enq(rt)?;
        } else {
            // 4-6. Eigenproblem: warm A=cᵀH_scc c + in-place Jacobi, or cold
            //      A=XᵀH_sccX + Jacobi(V=I) → cp. Eigenvalues on diag(hp).
            self.eigh_solve(rt, false)?;
            self.occupation(rt)?;

            // 6b-7. Column renorm (S-metric on c warm / plain on cp cold) and
            //       cold-path c = X·cp.
            self.eigh_finish(rt, self.occ_repair_scc)?;

            // 8-9. T03: populations — direct path: SC=S·C + paired renorm +
            //      Mulliken(C,SC); legacy: D build + Mulliken(D,S).
            self.populations(rt, self.occ_repair_scc)?;
        }

        // R6: no in-loop occ_rayleigh — ρ_k feeds only E_band/W, both
        // computed on the certified finalize state. A committed step leaves
        // the state stale anyway (state_fresh=false → eval re-finalizes).

        // 10. residual + mix → q_next (host commits to q_gpu only for active replicas)
        self.enq1(&self.k_residual_mix, self.lg.res, "residual_mix_batched")?;
        // Synchronous single-step API commits the mixed iterate — the
        // chunked hot loop is the only path that defers commits.
        self.enq1(&self.k_commit, self.lg.res, "commit_q_batched")?;

        // Read RMS and return max
        rt.read_buffer(&self.rms, &mut self.rms_host)?;
        max_finite_f32(&self.rms_host, "SCC rms")
    }

    /// Occupation selection after `eigh_solve`: integer sort by default.
    /// Under smearing the production path needs NOTHING here — the Jacobi
    /// tail already wrote occ_w+mu (R5). `fermi_ref` reverts to the W5
    /// standalone kernel + integer mask for A/B.
    fn occupation(&mut self, rt: &mut GpuRuntime) -> Result<()> {
        if self.kT > 0.0 && !self.fermi_ref && self.n > 64 && !self.block_mode && self.jacobi_tail {
            return Ok(()); // R5: Jacobi tail wrote occ_w+mu on device
        }
        // Block mode (§16.D): no fused tail — block_jacobi_1wg wrote
        // eig_diag; the standalone W5 kernels produce occ_mask + occ_w+mu.
        self.enq1(&self.k_select_occ, self.lg.occ, "select_occupation_batched")?;
        rt.prof_tick("scc.select_occ");
        if self.kT <= 0.0 {
            return Ok(());
        }
        // W5 smearing (reference mode / n≤64): fermi_occ_batched solves μ
        // per replica on device (f64 bracketed bisection on eig_diag) and
        // writes occ_w — no host sync.
        self.enq1(&self.k_fermi_occ, self.lg.occ, "fermi_occ_batched")?;
        rt.prof_tick("scc.fermi_occ");
        Ok(())
    }

    /// One SCC step with GPU DIIS. Returns max residual RMS (√(Σres²/n_atoms)).
    ///
    /// This is the same as `scc_step` but uses `diis_step_batched` instead
    /// of simple mixing. The DIIS kernel maintains a per-system ring buffer
    /// of q_in and residual history, builds the B matrix, solves the small
    /// DIIS linear system, and mixes on the GPU. Only the RMS scalar is
    /// read back to the host for convergence inspection.
    pub fn scc_step_diis(
        &mut self,
        rt: &mut GpuRuntime,
        n_occ: usize,
        alpha: f32,
        rms_tol: f32,
    ) -> Result<f32> {
        // T06: synchronous path always runs the full domain.
        self.restore_work_domain(rt)?;
        self.bind_solve_params(n_occ)?;
        self.bind_mix_params(alpha, rms_tol)?;
        self.scc_step_diis_enq(rt)?;
        // R7: diis_step_batched commits its own mixed iterate into q_gpu —
        // no separate commit launch (and q_next is not written on this path).
        // Read RMS and return max (only scalar readback)
        rt.read_buffer(&self.rms, &mut self.rms_host)?;
        max_finite_f32(&self.rms_host, "DIIS rms")
    }

    /// W4: the enqueue-only body of `scc_step_diis` — no host readback.
    /// `diis_step_batched` writes `rms[sid]` and clears `active[sid]` itself
    /// when rms < `rms_tol` (or nonfinite); `commit_q_batched` and all
    /// per-iteration kernels gate on the same device mask, so a chunk of
    /// these can run without any host sync.
    ///
    /// R1: requires `bind_solve_params` + `bind_mix_params` to have run —
    /// `scc_step_diis` and the chunked `scc_mix` loop both bind first.
    pub fn scc_step_diis_enq(&mut self, rt: &mut GpuRuntime) -> Result<()> {
        // Steps 1-9: same as scc_step (Δq → V → H_scc → eigh → occ → C → D → q_new)
        self.enq_dq_v_hscc()?;
        rt.prof_tick("scc.hscc");

        if self.purify.is_some() {
            // §17.6: purify path — Xᵀ·H_scc·X → warm-seeded TC2 →
            // D = X·K·Xᵀ → mulliken(D,S). No eigensolve/occupation.
            self.purify_solve_enq(rt)?;
        } else {
            self.eigh_solve(rt, false)?;
            rt.prof_tick("scc.eigh");
            self.occupation(rt)?;
            rt.prof_tick("scc.occ");
            self.eigh_finish(rt, self.occ_repair_scc)?;
            rt.prof_tick("scc.eigh_finish");

            // T03: populations — direct path builds no density matrix.
            self.populations(rt, self.occ_repair_scc)?;
            rt.prof_tick("scc.pop");
            if std::env::var_os("RUST_DFTB_PURIFY_DEBUG").is_some() {
                let mut q_h = vec![0.0f32; self.n_atoms.min(4)];
                rt.read_buffer(&self.q_new, &mut q_h)?;
                let mut q_in = vec![0.0f32; self.n_atoms.min(4)];
                rt.read_buffer(&self.q_gpu, &mut q_in)?;
                eprintln!("[eigh] q_in={q_in:?} q_out={q_h:?}");
            }
        }

        // R6: in-loop occ_rayleigh removed — ρ_k is consumed only by
        // energy_from_state / build_edm, both on the finalized state.

        // 10. GPU-side DIIS mixing (R9b + D9: Δq-anchored, drop-oldest retry)
        unsafe {
            self.enq1(&self.k_diis, self.lg.diis, "diis_step_batched")?;
        }
        rt.prof_tick("scc.diis");
        Ok(())
    }

    /// W4: single chunk-end sync — reads `rms` and `active` back into the
    /// host mirrors (`rms_host`, `active_host`). One `queue.finish()` covers
    /// the whole chunk; the second read is served by the already-drained queue.
    pub fn read_chunk_status(&mut self, rt: &GpuRuntime) -> Result<()> {
        rt.read_buffer(&self.rms, &mut self.rms_host)?;
        rt.read_buffer(&self.active, &mut self.active_host)?;
        // Purify: certificate readback at the SAME chunk-end sync.
        // A replica whose charge residual already met tol is not done
        // while its subspace commutator is still above cert_tol — DIIS
        // cleared `active` on rms alone; put it back so the next chunk
        // keeps tracking K. NaN residuals stay stopped.
        let mut rearm = false;
        if let Some(pur) = self.purify.as_mut() {
            rt.read_buffer(&pur.rh, &mut pur.rh_host)?;
            for b in 0..self.batch {
                if self.active_host[b] == 0
                    && self.rms_host[b].is_finite()
                    && pur.rh_host[b] > pur.cert_tol
                {
                    self.active_host[b] = 1;
                    rearm = true;
                }
            }
            pur.fb_pending = (0..self.batch)
                .any(|b| self.active_host[b] != 0 && pur.rh_host[b] > pur.cert_tol);
            if std::env::var_os("RUST_DFTB_PURIFY_DEBUG").is_some() {
                let mut mx = 0.0f32;
                let mut n_bad = 0usize;
                for b in 0..self.batch {
                    if self.active_host[b] == 0 {
                        continue;
                    }
                    mx = mx.max(pur.rh_host[b]);
                    if pur.rh_host[b] > pur.cert_tol {
                        n_bad += 1;
                    }
                }
                let mut rms_mx = 0.0f32;
                let mut n_charge_done = 0usize;
                for b in 0..self.batch {
                    if self.active_host[b] == 0 {
                        continue;
                    }
                    rms_mx = rms_mx.max(self.rms_host[b]);
                    if pur.rh_host[b] > pur.cert_tol && self.rms_host[b] < 1e-6 {
                        n_charge_done += 1;
                    }
                }
                eprintln!("[purify] chunk-end: active_uncertified={n_bad} (charge rms already <1e-6: {n_charge_done}) max_rh={mx:.3e} max_rms={rms_mx:.3e} fb={}", pur.fb_pending);
                if n_bad > 0 {
                    let bad: Vec<String> = (0..self.batch)
                        .filter(|&b| self.active_host[b] != 0 && pur.rh_host[b] > pur.cert_tol)
                        .take(8)
                        .map(|b| format!("{b}:{:.2e}", pur.rh_host[b]))
                        .collect();
                    eprintln!("[purify]   worst: {}", bad.join(" "));
                }
            }
        }
        if rearm {
            self.set_active(rt)?;
        }
        max_finite_f32(&self.rms_host, "DIIS rms (chunk end)")?;
        Ok(())
    }

    /// Purify path: subspace commutator still above the acceptance
    /// threshold. Charge RMS alone is not convergence. Jacobi path
    /// always returns false.
    /// Chunk-end snapshot: active count, max charge RMS, max commutator,
    /// and how many active replicas still fail the commutator tolerance.
    pub fn chunk_diag(&self) -> (usize, f32, f32, usize) {
        let mut n_act = 0usize;
        let mut max_rms = 0.0f32;
        let mut max_rh = 0.0f32;
        let mut n_rh = 0usize;
        let tol = self.purify.as_ref().map(|p| p.cert_tol).unwrap_or(0.0);
        for b in 0..self.batch {
            if self.active_host[b] == 0 {
                continue;
            }
            n_act += 1;
            max_rms = max_rms.max(self.rms_host[b]);
            if let Some(pur) = &self.purify {
                let rh = pur.rh_host[b];
                max_rh = max_rh.max(rh);
                if rh > tol {
                    n_rh += 1;
                }
            }
        }
        (n_act, max_rms, max_rh, n_rh)
    }

    pub fn purify_lagging(&self, sid: usize) -> bool {
        match &self.purify {
            Some(pur) => pur.rh_host.get(sid).copied().unwrap_or(0.0) > pur.cert_tol,
            None => false,
        }
    }

    /// Upload `active_host` to the `active` device mask. 1 = still iterating,
    /// 0 = done/frozen (mixer + commit early-out on it).
    pub fn set_active(&mut self, rt: &GpuRuntime) -> Result<()> {
        self.active
            .write(&self.active_host)
            .enq()
            .map_err(map_ocl_err)?;
        Ok(())
    }

    /// Upload the force-path validity mask (R1). 1 = replica has a certified
    /// electronic state (SCC Converged/Plateau) whose C/ρ/occ may feed W.
    /// A Failed replica keeps its previous W — its (finite, garbage) forces
    /// are parked via `scc_ok`, whereas rebuilding W from a diverged state
    /// could produce NaN that poisons the shared FIRE reductions.
    pub fn set_state_ok(&mut self, rt: &GpuRuntime, ok: &[bool]) -> Result<()> {
        for (d, &o) in self.state_ok_host.iter_mut().zip(ok.iter()) {
            *d = o as i32;
        }
        self.state_ok
            .write(&self.state_ok_host)
            .enq()
            .map_err(map_ocl_err)?;
        Ok(())
    }

    /// Mark every replica active on the device mask. All SCC-loop kernels
    /// gate on `active`; paths outside the SCC loop (finalize/eval/forces/
    /// measure) must run for every replica — call this first.
    pub fn activate_all(&mut self, rt: &GpuRuntime) -> Result<()> {
        for f in self.active_host.iter_mut() {
            *f = 1;
        }
        self.set_active(rt)
    }

    /// Commit q_next → q_gpu for active replicas only. Done replicas keep the
    /// just-solved input charge so the device state (C,D,H_scc,Δq,V) stays
    /// consistent with q_gpu after the SCC loop exits.
    pub fn commit_q_next(&mut self, rt: &GpuRuntime) -> Result<()> {
        self.enq1(&self.k_commit, self.lg.res, "commit_q_batched")?;
        Ok(())
    }

    /// Reset DIIS history (call when geometry changes or for warm start).
    /// Mix `q_new` into `q_gpu` with the existing charge DIIS. Does not
    /// rebuild H or touch K. `rms_tol = 0` so a small residual does not
    /// freeze the replica; the caller decides when to stop.
    pub fn diis_on_qnew(&mut self, rt: &mut GpuRuntime) -> Result<f32> {
        self.activate_all(rt)?;
        self.bind_mix_params(0.3, 0.0)?;
        self.enq1(&self.k_diis, self.lg.diis, "diis_step_batched")?;
        rt.read_buffer(&self.rms, &mut self.rms_host)?;
        max_finite_f32(&self.rms_host, "bold DIIS rms")
    }

    pub fn reset_diis(&mut self, rt: &GpuRuntime) -> Result<()> {
        let batch = self.batch;
        // Zero out buf_idx, n_filled, and the fallback status counters
        let zeros_i = vec![0i32; batch];
        self.diis_buf_idx
            .write(&zeros_i)
            .enq()
            .map_err(map_ocl_err)?;
        self.diis_n_filled
            .write(&zeros_i)
            .enq()
            .map_err(map_ocl_err)?;
        self.diis_flag.write(&zeros_i).enq().map_err(map_ocl_err)?;
        self.diis_reason
            .write(&zeros_i)
            .enq()
            .map_err(map_ocl_err)?;
        Ok(())
    }

    pub fn capture_diis(&mut self, rt: &GpuRuntime) -> Result<DiisSnap> {
        Ok(DiisSnap {
            q_hist: rt.copy_buffer(&self.diis_q_hist, self.diis_q_hist.len())?,
            r_hist: rt.copy_buffer(&self.diis_r_hist, self.diis_r_hist.len())?,
            buf_idx: rt.copy_buffer(&self.diis_buf_idx, self.batch)?,
            n_filled: rt.copy_buffer(&self.diis_n_filled, self.batch)?,
        })
    }

    pub fn restore_diis(&mut self, rt: &GpuRuntime, snap: &DiisSnap) -> Result<()> {
        rt.copy_into(&snap.q_hist, &self.diis_q_hist, self.diis_q_hist.len())?;
        rt.copy_into(&snap.r_hist, &self.diis_r_hist, self.diis_r_hist.len())?;
        rt.copy_into(&snap.buf_idx, &self.diis_buf_idx, self.batch)?;
        rt.copy_into(&snap.n_filled, &self.diis_n_filled, self.batch)?;
        Ok(())
    }

    /// Snapshot the current charges, eigenvectors and (if purifying) K.
    pub fn capture_density(&mut self, rt: &GpuRuntime) -> Result<DensityGuess> {
        let q = rt.copy_buffer(&self.q_gpu, self.q_gpu.len())?;
        let c = rt.copy_buffer(&self.c, self.c.len())?;
        let (d_a, d_b, seeded, swapped) = if let Some(pur) = &self.purify {
            (
                Some(rt.copy_buffer(&pur.d_a, pur.d_a.len())?),
                Some(rt.copy_buffer(&pur.d_b, pur.d_b.len())?),
                pur.seeded,
                pur.swapped,
            )
        } else {
            (None, None, false, false)
        };
        rt.finish()?;
        Ok(DensityGuess {
            q,
            c,
            d_a,
            d_b,
            seeded,
            swapped,
            b_warm: self.b_warm,
        })
    }

    /// Put a captured guess back. Does not touch the geometry or X.
    pub fn restore_density(&mut self, rt: &GpuRuntime, g: &DensityGuess) -> Result<()> {
        rt.copy_into(&g.q, &self.q_gpu, g.q.len())?;
        rt.copy_into(&g.c, &self.c, g.c.len())?;
        if let Some(pur) = self.purify.as_mut() {
            if let (Some(a), Some(b)) = (&g.d_a, &g.d_b) {
                rt.copy_into(a, &pur.d_a, a.len())?;
                rt.copy_into(b, &pur.d_b, b.len())?;
            }
            pur.seeded = g.seeded;
            pur.swapped = g.swapped;
        }
        self.b_warm = g.b_warm;
        rt.finish()?;
        Ok(())
    }

    /// Jacobi warm-orbital flag. Cold throughput sets this false so the
    /// next solve is not started from the previous eigenvectors.
    pub fn set_basis_warm(&mut self, warm: bool) {
        self.b_warm = warm;
    }

    /// §17.6: a fresh SCC solve (reset_q0) must start the purifier cold —
    /// warm-seeding a converged K is a no-op that freezes the projector
    /// regardless of the new q0 (the original warm-seed bug).
    pub fn reset_purify(&mut self) {
        if let Some(pur) = self.purify.as_mut() {
            pur.seeded = false;
            pur.fb_pending = true;
        }
    }

    /// Read DIIS fallback counters set by the kernel (replaces printf, D9).
    /// Returns per-system (fallback_count, last_reason). Reason codes:
    /// 1 = pivot/scale, 2 = non-finite coefficient, 3 = |Σc−1| too large.
    pub fn diis_status(
        &mut self,
        rt: &GpuRuntime,
        flag_host: &mut [i32],
        reason_host: &mut [i32],
    ) -> Result<()> {
        if flag_host.len() != self.batch || reason_host.len() != self.batch {
            return Err(DftbError::InvalidInput(format!(
                "diis_status: host len {}/{} != batch {}",
                flag_host.len(),
                reason_host.len(),
                self.batch
            )));
        }
        rt.read_buffer(&self.diis_flag, flag_host)?;
        rt.read_buffer(&self.diis_reason, reason_host)?;
        Ok(())
    }
    /// Returns energies per system.
    ///
    /// R7: Calls `finalize` first to ensure D, Δq, V all correspond to the
    /// current q_gpu. Without this, D is from q_n (last scc_step) but Δq/V
    /// would be from q_{n+1} (mixed), creating an energy-gradient inconsistency.
    pub fn compute_energy(&mut self, rt: &mut GpuRuntime, n_occ: usize) -> Result<Vec<f64>> {
        // R7: Finalize — re-solve electronics with current q_gpu so D, Δq, V
        // all correspond to the same charge state.
        self.finalize(rt, n_occ)?;
        self.energy_from_state(rt)
    }

    /// Band + repulsive energy from the current finalized state. Does **not** re-solve.
    /// Caller must have called `finalize` (or `eval`).
    pub fn energy_from_state(&mut self, rt: &mut GpuRuntime) -> Result<Vec<f64>> {
        // E = Tr(D H0) + ½ Δq·V.  On the CPU this is identical to
        //   2 Σ_{k occ} ε_k − ½ Δq·V − q0·V
        // (AT identity holds to 5e-10).  Tr(D H0) in f32 for N=87 was 7e-5 Ha
        // off CPU because D is a noisy f32 projector; occupied ε are better.
        // §12 D4: with occ_repair the weight is the Rayleigh quotient ρ_k of
        // the renormalized vectors (eig_rho), not the drifted Jacobi diagonal.
        // SSOT: doc/prokop/topical_audit/f32_floor_dense_hbond.md
        let batch = self.batch;
        // W12: all scalar tails in one f64 device reduction + one readback.
        self.k_energy_reduce
            .set_arg(10u32, (self.kT > 0.0) as i32)
            .map_err(map_ocl_err)?;
        self.k_energy_reduce
            .set_arg(11u32, self.occ_repair as i32)
            .map_err(map_ocl_err)?;
        unsafe {
            self.k_energy_reduce.enq().map_err(map_ocl_err)?;
        }
        rt.read_buffer(&self.e_scal, &mut self.e_scal_host)?;

        let mut e = vec![0.0f64; batch];
        let kt = self.kT as f64;
        for bi in 0..batch {
            let (e_band, mts, dqv, q0v) = (
                self.e_scal_host[4 * bi],
                self.e_scal_host[4 * bi + 1],
                self.e_scal_host[4 * bi + 2],
                self.e_scal_host[4 * bi + 3],
            );
            e[bi] = e_band + if self.kT > 0.0 { 2.0 * kt * mts } else { 0.0 } - 0.5 * dqv - q0v;
            if !e[bi].is_finite() {
                return Err(DftbError::InvalidInput(format!(
                    "energy_from_state: E[{bi}]={} band={e_band} −TS={} Δq·V={} q0·V={}",
                    e[bi],
                    2.0 * kt * mts,
                    dqv,
                    q0v
                )));
            }
        }

        // R5: Add repulsive energy if spline data is set
        if let Some(ref k) = self.k_rep_energy {
            let rep_buf = self.rep_e_rep.as_ref().unwrap();
            unsafe {
                k.enq().map_err(map_ocl_err)?;
            }
            let mut e_rep = vec![0.0f32; batch];
            rt.read_buffer(rep_buf, &mut e_rep)?;
            for i in 0..batch {
                if !e_rep[i].is_finite() {
                    return Err(DftbError::InvalidInput(format!(
                        "E_rep[{i}]={} non-finite",
                        e_rep[i]
                    )));
                }
                e[i] += e_rep[i] as f64;
            }
        }

        Ok(e)
    }

    /// Finalize the electronic state: do one unmixed electronic solve with
    /// the current q_gpu so D, C, H_scc, V, Δq all correspond to q_gpu.
    ///
    /// R7: After `scc_step`, q_gpu is the mixed q_{n+1} but D/C/H_scc/V are
    /// from q_n. This method re-solves steps 1-8 of the SCC loop without
    /// mixing, so all quantities are consistent with the final charges.
    /// Call this before `compute_energy` or before computing forces.
    pub fn finalize(&mut self, rt: &mut GpuRuntime, n_occ: usize) -> Result<()> {
        // T06 Phase B: defensive full-domain restore — finalize/eval solve
        // every replica, so a compact tail list must never leak in here.
        self.restore_work_domain(rt)?;
        // Finalize runs OUTSIDE the SCC loop — all replicas must be solved
        // at their q_gpu, including ones that were frozen at loop exit.
        self.activate_all(rt)?;
        self.clear_jacobi_diag(rt)?; // T01: new certification window
        self.bind_solve_params(n_occ)?; // occ/density/Rayleigh scalars

        // 1-3. Δq → V=γΔq → H_scc — one fused launch (D10/R18)
        self.enq_dq_v_hscc()?;

        // 4-6. Eigenproblem (warm cᵀHc or cold XᵀHX) → eigenvalues on
        //      diag(hp), eigenvectors in c (warm, in place) or cp (cold).
        self.eigh_solve(rt, true)?; // want eig_diag for eval/measure
        self.occupation(rt)?;

        // 6b-7. §12 D3: column renorm — S-metric on c (warm) or plain on
        //       C′ (cold, then c = X·C′). Repairs the Jacobi normality loss.
        self.eigh_finish(rt, self.occ_repair)?;

        // T03: populations — direct path produces q_new from C,SC (and does
        // the paired S-renorm); legacy path: D build + Mulliken(D,S).
        self.populations(rt, self.occ_repair)?;

        // 7b. §12 D4: ρ_k = cᵀH_scc c_k / cᵀSc_k on the renormalized AO
        //     eigenvectors — replaces the drifted Jacobi diagonal ε_k as the
        //     weight in E_band and W. Under Fermi smearing ρ is needed for
        //     ALL fractionally-weighted orbitals, not only the integer-occ set.
        if self.occ_repair || self.kT > 0.0 {
            unsafe {
                self.k_occ_rayleigh.enq().map_err(map_ocl_err)?;
            }
        }

        // 8. D = 2·Σ_{k∈occ} C[:,k]·C[:,k]^T  (D10: occ_idx + triangle).
        //    Still materialized on the direct path — it is OUT of the SCC
        //    loop here and feeds the force kernels (dm) and density_matrix().
        if self.direct_pop {
            unsafe {
                self.k_density.enq().map_err(map_ocl_err)?;
            }
        }

        Ok(())
    }

    /// W = 2 Σ_{k occ} w_k C_k C_kᵀ into `out`. Dedicated `k_edm` handle
    /// (R1): same kernel as the D build, but gated on `state_ok` (certified
    /// state) instead of the SCC `active` iteration mask — at scc_mix exit
    /// early-converged replicas have active=0 yet still need a fresh W
    /// matching their final C/ρ for the Pulay force term.
    /// Weight is ρ_k (Rayleigh quotient of the stored vectors, §12 D4) when
    /// `occ_repair` or smearing is on, else the raw Jacobi diagonal ε_k.
    pub fn build_edm(&mut self, out: &Buffer<f32>, n_occ: usize) -> Result<()> {
        let n_den = if self.kT > 0.0 {
            self.n as i32
        } else {
            n_occ as i32
        };
        self.k_edm.set_arg(2u32, n_den).map_err(map_ocl_err)?;
        self.k_edm.set_arg(5u32, out).map_err(map_ocl_err)?;
        let w = if self.occ_repair || self.kT > 0.0 {
            &self.eig_rho
        } else {
            &self.eig_diag
        };
        self.k_edm.set_arg(7u32, w).map_err(map_ocl_err)?;
        self.k_edm
            .set_arg(8u32, (self.kT > 0.0) as i32)
            .map_err(map_ocl_err)?;
        unsafe { self.k_edm.enq().map_err(map_ocl_err) }
    }

    /// T01: clear the Jacobi diagnostic latch before a solve window.
    /// The kernels record {off, rel, stop, sweeps} only while the stored
    /// stop is ≤0 — a failure record is sticky and never overwritten by a
    /// later converged launch — so each independent solve window (one SCC
    /// loop, one finalize, one S-Jacobi rebuild) must reset it. Without the
    /// clear, a previous window's failure would park every replica forever.
    /// Device-side fill: no alloc, no host sync, in-order with the launches.
    pub fn clear_jacobi_diag(&mut self, rt: &GpuRuntime) -> Result<()> {
        if self.n <= 64 && !self.block_mode {
            return Ok(());
        } // local kernel has no diag
        self.jacobi_diag
            .cmd()
            .fill(0.0f32, None)
            .enq()
            .map_err(map_ocl_err)
    }

    /// W1 (manifest §14): deferred Jacobi certification — read the diag
    /// buffer ONCE at solve end, not per iteration (the old per-iteration
    /// `report_jacobi` inside `eigh_solve` did `read_buffer` →
    /// `queue.finish()`, draining the whole async pipeline mid-iteration).
    /// `ran[b] != 0` marks replicas that launched at least one H-Jacobi
    /// this solve — skip the rest (their diag is stale/garbage).
    ///
    /// Policy per replica (the diag holds the LAST Jacobi launch's record —
    /// a mid-iteration stall shows up via rms/status anyway):
    ///   stop=3 capacity   → Err (the host n≤256 guard should never let this through)
    ///   stop=4 non-finite → not certified
    ///   stop=1/2          → certified only if the achieved rel. off-norm is
    ///                       at the f32 floor (≤1e-4); above it the eigensolve
    ///                       failed its contract → not certified
    ///   stop=0            → certified
    /// Non-certified replicas are reported as Failed by the caller.
    pub fn check_jacobi(&mut self, rt: &GpuRuntime, ran: &[i32]) -> Result<Vec<bool>> {
        let mut ok = vec![true; self.batch];
        if self.n <= 64 && !self.block_mode {
            return Ok(ok);
        } // full-local kernel has no diag
        rt.read_buffer(&self.jacobi_diag, &mut self.jacobi_diag_h)?;
        // R8b: env-gated sweep/stop distribution report (diagnostic only).
        if std::env::var_os("RUST_DFTB_JACOBI_REPORT").is_some() {
            let mut nsw = Vec::with_capacity(self.batch);
            let mut stops = [0usize; 5];
            let mut rel_sum = 0.0f64;
            for b in 0..self.batch {
                if ran.get(b).copied().unwrap_or(0) == 0 {
                    continue;
                }
                let s = self.jacobi_diag_h[4 * b + 2] as usize;
                stops[s.min(4)] += 1;
                nsw.push(self.jacobi_diag_h[4 * b + 3]);
                rel_sum += self.jacobi_diag_h[4 * b + 1] as f64;
            }
            nsw.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            if !nsw.is_empty() {
                let mean = nsw.iter().map(|&x| x as f64).sum::<f64>() / nsw.len() as f64;
                eprintln!("[jacobi-report] n={} sweeps mean={:.1} p50={:.0} p90={:.0} max={:.0} rel={:.2e} stops=[{},{},{},{},{}]",
                    nsw.len(), mean, nsw[nsw.len()/2], nsw[(nsw.len()*9)/10], nsw[nsw.len()-1],
                    rel_sum / nsw.len() as f64, stops[0], stops[1], stops[2], stops[3], stops[4]);
            }
        }
        for b in 0..self.batch {
            if ran.get(b).copied().unwrap_or(0) == 0 {
                continue;
            }
            let stop = self.jacobi_diag_h[4 * b + 2] as i32;
            if stop == 0 {
                continue;
            }
            let (off, rel, nsw) = (
                self.jacobi_diag_h[4 * b],
                self.jacobi_diag_h[4 * b + 1],
                self.jacobi_diag_h[4 * b + 3],
            );
            eprintln!("[GpuSccPlan] Jacobi replica {b}: stop={stop} (1=stall 2=maxsweeps 3=n>256 4=nonfinite 5=tail-compiled-out) off={off:.3e} off/‖A‖={rel:.3e} sweeps={nsw:.0}");
            if stop == 3 {
                return Err(DftbError::InvalidInput(format!(
                    "Jacobi replica {b}: n>256 reached the kernel — host capacity guard failed (bug, not data)"
                )));
            }
            // stop=4 non-finite, stop=5 Fermi tail requested on a
            // JACOBI_NO_TAIL build, or 1/2 with residual above the f32
            // floor → uncertified
            if stop == 4 || stop == 5 || rel > 1.0e-4 {
                ok[b] = false;
            }
        }
        Ok(ok)
    }

    /// Last Jacobi record for replica 0: off, off/‖A‖, stop, sweeps.
    /// The n≤64 full-local kernel does not write this record.
    pub fn jacobi_diag0(&mut self, rt: &GpuRuntime) -> Result<Option<(f32, f32, f32, f32)>> {
        if self.n <= 64 && !self.block_mode {
            return Ok(None);
        }
        rt.read_buffer(&self.jacobi_diag, &mut self.jacobi_diag_h)?;
        let h = &self.jacobi_diag_h;
        Ok(Some((h[0], h[1], h[2], h[3])))
    }

    /// R5: read Jacobi stop diagnostics and report non-converged exits for
    /// replicas that actually ran (`active` mask). diag[sid] =
    /// {off, off/‖A‖_F, stop, sweeps}; stop: 0 converged · 1 stagnation ·
    /// 2 MAX_CSWEEPS · 3 n>capacity · 4 non-finite.
    /// Rare-path only (S-Jacobi cold rebuild) — never call per iteration.
    #[allow(dead_code)] // kept for one-shot diagnostics; production checks use check_jacobi
    fn report_jacobi(&mut self, rt: &GpuRuntime, tag: &str) -> Result<()> {
        self.report_jacobi_impl(rt, tag, false)
    }

    /// R5: same report for the S-Jacobi — all replicas ran (ones mask).
    fn report_jacobi_all(&mut self, rt: &GpuRuntime, tag: &str) -> Result<()> {
        self.report_jacobi_impl(rt, tag, true)
    }

    fn report_jacobi_impl(&mut self, rt: &GpuRuntime, tag: &str, all: bool) -> Result<()> {
        if self.n <= 64 && !self.block_mode {
            return Ok(());
        } // full-local kernel has no diag arg
        rt.read_buffer(&self.jacobi_diag, &mut self.jacobi_diag_h)?;
        for b in 0..self.batch {
            if !all && self.active_host[b] == 0 {
                continue;
            }
            let stop = self.jacobi_diag_h[4 * b + 2] as i32;
            if stop != 0 {
                eprintln!(
                    "[GpuSccPlan] {tag} replica {b}: Jacobi stop={stop} (1=stall 2=maxsweeps 3=n>256 4=nonfinite) off={:.3e} off/‖A‖={:.3e} sweeps={:.0}",
                    self.jacobi_diag_h[4 * b], self.jacobi_diag_h[4 * b + 1], self.jacobi_diag_h[4 * b + 3]
                );
            }
        }
        Ok(())
    }

    /// Read back final charges from the plan.
    pub fn read_charges(&self, rt: &GpuRuntime) -> Result<Vec<f32>> {
        let mut charges = vec![0.0f32; self.batch * self.n_atoms];
        rt.read_buffer(&self.q_gpu, &mut charges)?;
        Ok(charges)
    }

    /// Read back eigenvalues (sorted ascending per system).
    pub fn read_eigenvalues(&mut self, rt: &mut GpuRuntime) -> Result<Vec<f32>> {
        let n = self.n;
        let batch = self.batch;
        unsafe {
            self.k_extract_diag.enq().map_err(map_ocl_err)?;
        }
        rt.read_buffer(&self.eig_diag, &mut self.eig_diag_host)?;
        let mut eigenvalues = vec![0.0f32; batch * n];
        for bi in 0..batch {
            let mut eigs: Vec<f32> = self.eig_diag_host[bi * n..(bi + 1) * n].to_vec();
            eigs.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            eigenvalues[bi * n..(bi + 1) * n].copy_from_slice(&eigs);
        }
        Ok(eigenvalues)
    }

    /// Get the plan configuration.
    pub fn config(&self) -> (usize, usize, usize) {
        (self.n, self.n_atoms, self.batch)
    }
}

// ---- Helper functions for building persistent kernels ----

/// Set matmul buffer arguments at the correct indices.
/// For N≤64 (full-local): a=[2], b=[3], c=[4].
/// For N>64 (tiled):      a=[6], b=[7], c=[8].
/// R1: unused since the SCC GEMMs moved to fully-bound per-variant handles —
/// retained for one-shot rebinds (e.g. future diagnostics).
#[allow(dead_code)]
fn set_matmul_args(
    k: &Kernel,
    base: u32,
    a: &Buffer<f32>,
    b: &Buffer<f32>,
    c: &Buffer<f32>,
) -> Result<()> {
    k.set_arg(base, a).map_err(map_ocl_err)?;
    k.set_arg(base + 1, b).map_err(map_ocl_err)?;
    k.set_arg(base + 2, c).map_err(map_ocl_err)?;
    Ok(())
}

/// Build the matmul kernels needed by the SCC step.
/// Returns (buf_base, k_xh, k_tx, k_xc, k_xh_warm, k_tx_warm) — the *_warm
/// handles are Some only for n>64 (the warm path rotates the previous
/// eigenbasis c; n≤64 always runs cold).
/// W4: the tiled path uses `batched_gemm_active` — a replica that converged
/// (or failed) inside an un-interrupted chunk exits before any tile work.
fn build_matmul_kernels(
    rt: &mut GpuRuntime,
    mat_prog: &Program,
    n: usize,
    batch: usize,
    x_t_buf: &Buffer<f32>,
    x_buf: &Buffer<f32>,
    h_scc: &Buffer<f32>,
    temp: &Buffer<f32>,
    hp: &Buffer<f32>,
    cp: &Buffer<f32>,
    c: &Buffer<f32>,
    active: &Buffer<i32>,
    work_ids: &Buffer<i32>,
) -> Result<(u32, Kernel, Kernel, Kernel, Option<Kernel>, Option<Kernel>)> {
    if n <= 64 {
        // Full-local matmul: args [0]=n, [1]=batch, [2]=a, [3]=b, [4]=c
        let wg = full_local_wg(n);
        let source = render_source_full_local(n, wg);
        let prog = rt.build_program(&source)?;
        let k_xh = Kernel::builder()
            .program(&prog)
            .name("matmul_full_local_batched")
            .queue(rt.queue().clone())
            .global_work_size(batch * wg)
            .local_work_size(wg)
            .arg(n as i32)
            .arg(batch as i32)
            .arg(x_t_buf)
            .arg(h_scc)
            .arg(temp)
            .arg(work_ids)
            .build()
            .map_err(map_ocl_err)?;
        let k_tx = Kernel::builder()
            .program(&prog)
            .name("matmul_full_local_batched")
            .queue(rt.queue().clone())
            .global_work_size(batch * wg)
            .local_work_size(wg)
            .arg(n as i32)
            .arg(batch as i32)
            .arg(temp)
            .arg(x_buf)
            .arg(hp)
            .arg(work_ids)
            .build()
            .map_err(map_ocl_err)?;
        let k_xc = Kernel::builder()
            .program(&prog)
            .name("matmul_full_local_batched")
            .queue(rt.queue().clone())
            .global_work_size(batch * wg)
            .local_work_size(wg)
            .arg(n as i32)
            .arg(batch as i32)
            .arg(x_buf)
            .arg(cp)
            .arg(c)
            .arg(work_ids)
            .build()
            .map_err(map_ocl_err)?;
        Ok((2, k_xh, k_tx, k_xc, None, None))
    } else {
        // Tiled GEMM: args [0]=n, [1]=batch, [2]=trans_a, [3]=trans_b, [4]=alpha, [5]=beta, [6]=a, [7]=b, [8]=c, [9]=local_a, [10]=local_b
        const TILE_K: usize = 32;
        let row_groups = (n + MAT_TILE_M - 1) / MAT_TILE_M;
        let col_groups = (n + MAT_TILE_N - 1) / MAT_TILE_N;
        let gws = ocl::SpatialDims::Three(col_groups * MAT_TILE_N, row_groups * MAT_TILE_M, batch);
        let lws = ocl::SpatialDims::Two(MAT_TILE_N, MAT_TILE_M);
        let a_local = MAT_TILE_M * TILE_K;
        let b_local = MAT_TILE_N * (TILE_K + 1); // W2: padded Bs for the trans-B layout
                                                 // batched_gemm_active: same arg order as batched_gemm + [11] active.
        let k_xh = Kernel::builder()
            .program(mat_prog)
            .name("batched_gemm_active")
            .queue(rt.queue().clone())
            .global_work_size(gws.clone())
            .local_work_size(lws.clone())
            .arg(n as i32)
            .arg(batch as i32)
            .arg(0i32)
            .arg(0i32)
            .arg(1.0f32)
            .arg(0.0f32) // no transpose, α=1, β=0
            .arg(x_t_buf)
            .arg(h_scc)
            .arg(temp)
            .arg_local::<f32>(a_local)
            .arg_local::<f32>(b_local)
            .arg(active)
            .arg(work_ids)
            .build()
            .map_err(map_ocl_err)?;
        let k_tx = Kernel::builder()
            .program(mat_prog)
            .name("batched_gemm_active")
            .queue(rt.queue().clone())
            .global_work_size(gws.clone())
            .local_work_size(lws.clone())
            .arg(n as i32)
            .arg(batch as i32)
            .arg(0i32)
            .arg(0i32)
            .arg(1.0f32)
            .arg(0.0f32)
            .arg(temp)
            .arg(x_buf)
            .arg(hp)
            .arg_local::<f32>(a_local)
            .arg_local::<f32>(b_local)
            .arg(active)
            .arg(work_ids)
            .build()
            .map_err(map_ocl_err)?;
        let k_xc = Kernel::builder()
            .program(mat_prog)
            .name("batched_gemm_active")
            .queue(rt.queue().clone())
            .global_work_size(gws.clone())
            .local_work_size(lws.clone())
            .arg(n as i32)
            .arg(batch as i32)
            .arg(0i32)
            .arg(0i32)
            .arg(1.0f32)
            .arg(0.0f32)
            .arg(x_buf)
            .arg(cp)
            .arg(c)
            .arg_local::<f32>(a_local)
            .arg_local::<f32>(b_local)
            .arg(active)
            .arg(work_ids)
            .build()
            .map_err(map_ocl_err)?;
        // R1 warm variants (c is the previous S-orthonormal eigenbasis):
        // temp = cᵀ·H_scc (trans_a=1), hp = temp·c.
        let k_xh_warm = Kernel::builder()
            .program(mat_prog)
            .name("batched_gemm_active")
            .queue(rt.queue().clone())
            .global_work_size(gws.clone())
            .local_work_size(lws.clone())
            .arg(n as i32)
            .arg(batch as i32)
            .arg(1i32)
            .arg(0i32)
            .arg(1.0f32)
            .arg(0.0f32)
            .arg(c)
            .arg(h_scc)
            .arg(temp)
            .arg_local::<f32>(a_local)
            .arg_local::<f32>(b_local)
            .arg(active)
            .arg(work_ids)
            .build()
            .map_err(map_ocl_err)?;
        let k_tx_warm = Kernel::builder()
            .program(mat_prog)
            .name("batched_gemm_active")
            .queue(rt.queue().clone())
            .global_work_size(gws)
            .local_work_size(lws)
            .arg(n as i32)
            .arg(batch as i32)
            .arg(0i32)
            .arg(0i32)
            .arg(1.0f32)
            .arg(0.0f32)
            .arg(temp)
            .arg(c)
            .arg(hp)
            .arg_local::<f32>(a_local)
            .arg_local::<f32>(b_local)
            .arg(active)
            .arg(work_ids)
            .build()
            .map_err(map_ocl_err)?;
        Ok((6, k_xh, k_tx, k_xc, Some(k_xh_warm), Some(k_tx_warm)))
    }
}

/// Build the Jacobi eigensolver kernel (full-local for N≤64, direct cyclic for N>64).
/// R5 capacity guard: `jacobi_cyclic_global_batched` keeps jn/2 pair rotations in
/// `__local` arrays of 128 → n ≤ 256. Larger N is rejected here (the kernel also
/// early-outs with diag stop=3 rather than overrunning local memory).
fn build_jacobi_kernel(
    rt: &mut GpuRuntime,
    n: usize,
    batch: usize,
    a_buf: &Buffer<f32>,
    v_buf: &Buffer<f32>,
    act_buf: &Buffer<i32>,
    prec: u32,
    diag: &Buffer<f32>,
    init_v: i32,         // R1: baked at build — separate cold/warm handles
    occ_w: &Buffer<f32>, // R5: Fermi tail outputs (n>64 kernel only)
    mu: &Buffer<f32>,
    kind: crate::qmqm::gpu_eigen::EigKind,
    rotlog: &Buffer<f32>,
    work_ids: &Buffer<i32>,
) -> Result<Kernel> {
    if n <= 64 {
        let (_, _, _, _, wg) = eigen_spec_params(n);
        let source = eigen_render_source(n);
        let program = rt.build_program(&source)?;
        Kernel::builder()
            .program(&program)
            .name("jacobi_cyclic_local_batched")
            .queue(rt.queue().clone())
            .global_work_size(batch * wg)
            .local_work_size(wg)
            .arg(a_buf)
            .arg(v_buf)
            .arg(n as i32)
            .arg(batch as i32)
            .arg(work_ids)
            .build()
            .map_err(map_ocl_err)
    } else {
        use crate::qmqm::gpu_eigen::EigKind;
        match kind {
            EigKind::ResidentDefV | EigKind::ResidentAV => {
                // T08b: A resident in __local; deferred-V mode streams the
                // rotation log to global V once per sweep. Same arg/tail
                // contract as the direct kernel (tail scalars at 7..11).
                let no_tail = std::env::var("RUST_DFTB_JACOBI_NOTAIL").ok().as_deref() == Some("1");
                crate::qmqm::gpu_eigen::build_resident_jacobi_kernel(
                    rt,
                    n,
                    batch,
                    a_buf,
                    v_buf,
                    act_buf,
                    prec,
                    diag,
                    init_v,
                    occ_w,
                    mu,
                    rotlog,
                    kind == EigKind::ResidentAV,
                    no_tail,
                    work_ids,
                )
            }
            // §17.6: EigKind::Purify still needs a real Jacobi kernel —
            // finalize/eval run the certified cold eigh path; the in-loop
            // solve is the only thing purify replaces.
            EigKind::Direct | EigKind::Block | EigKind::Purify => {
                if n > 256 {
                    return Err(DftbError::InvalidInput(format!(
                        "jacobi_cyclic_global_batched: n={n} exceeds capacity 256 (jn/2 pair rotations fit __local rot[128]) — no safe path yet"
                    )));
                }
                let b = 32usize;
                // W3 (manifest §14): WG=512 measured ~1.55× faster than 256 on the
                // direct kernel (N≈87, RTX 3090, direct_jacobi_bench 2026-09-13:
                // 4.37 vs 6.85 ms). Batch doesn't change per-replica time — one WG
                // per system already parallelizes. T08: reductions are now
                // arbitrary-WG safe (fold-then-halve) — RUST_DFTB_JACOBI_WG sweeps
                // WG≈N (96/128/160…) without the PoT clamp.
                let wg = crate::qmqm::gpu_eigen::direct_jacobi_wg(rt.caps().max_work_group_size);
                let source = tiled_render_source(b, wg, prec);
                let program = rt.build_program(&source)?;
                // Direct cyclic Jacobi (replaces the ~16k-barrier tiled path).
                // args: [0]=A [1]=V [2]=n [3]=batch [4]=init_v (0=V←I cold, 1=warm)
                // [5]=active mask — done replicas' WGs exit immediately
                // [6]=diag — [batch][4] {off, off/‖A‖_F, stop, sweeps} (R5)
                // [7]=fermi_tail [8]=n_occ_fermi [9]=kT [10]=occ_w [11]=mu —
                //     scalars set by bind_solve_params (R5: μ+occ_w in the tail)
                Kernel::builder()
                    .program(&program)
                    .name("jacobi_cyclic_global_batched")
                    .queue(rt.queue().clone())
                    .global_work_size(batch * wg)
                    .local_work_size(wg)
                    .arg(a_buf)
                    .arg(v_buf)
                    .arg(n as i32)
                    .arg(batch as i32)
                    .arg(init_v)
                    .arg(act_buf)
                    .arg(diag)
                    .arg(0i32)
                    .arg(0i32)
                    .arg(0.0f32)
                    .arg(occ_w)
                    .arg(mu)
                    .arg(work_ids)
                    .build()
                    .map_err(map_ocl_err)
            }
        }
    }
}

/// Persistent S^{-1/2} kernels. Full-local `build_inv_sqrt_from_eig` for N≤64;
/// tiled scale + GEMM for N>64. Buffers are bound once; `enqueue_sinv` only copies S.
fn build_sinv_kernels(
    rt: &mut GpuRuntime,
    mat_prog: &Program,
    n: usize,
    batch: usize,
    s_work: &Buffer<f32>,
    s_v: &Buffer<f32>,
    s_v_scaled: &Buffer<f32>,
    x_buf: &Buffer<f32>,
    lambda_min: &Buffer<f32>,
    work_ids: &Buffer<i32>,
) -> Result<(Option<Kernel>, Option<Kernel>, Option<Kernel>)> {
    if n <= 64 {
        let (_, _, _, _, wg) = eigen_spec_params(n);
        let source = eigen_render_source(n.max(1));
        let program = rt.build_program(&source)?;
        let k = Kernel::builder()
            .program(&program)
            .name("build_inv_sqrt_from_eig")
            .queue(rt.queue().clone())
            .global_work_size(batch.max(1) * wg)
            .local_work_size(wg)
            .arg(s_work)
            .arg(s_v)
            .arg(x_buf)
            .arg(lambda_min)
            .arg(n as i32)
            .arg(batch as i32)
            .arg(work_ids)
            .build()
            .map_err(map_ocl_err)?;
        Ok((Some(k), None, None))
    } else {
        let wg = 256usize;
        let source = eigen_render_source(64); // LAMBDA_FLOOR only; n is a kernel arg
        let program = rt.build_program(&source)?;
        let k_scale = Kernel::builder()
            .program(&program)
            .name("scale_eigenvectors_batched")
            .queue(rt.queue().clone())
            .global_work_size(batch * wg)
            .local_work_size(wg)
            .arg(s_work)
            .arg(s_v)
            .arg(s_v_scaled)
            .arg(lambda_min)
            .arg(n as i32)
            .arg(batch as i32)
            .arg(work_ids)
            .build()
            .map_err(map_ocl_err)?;
        const TILE_M: usize = 16;
        const TILE_N: usize = 16;
        const TILE_K: usize = 32;
        let row_groups = (n + TILE_M - 1) / TILE_M;
        let col_groups = (n + TILE_N - 1) / TILE_N;
        let gws = ocl::SpatialDims::Three(col_groups * TILE_N, row_groups * TILE_M, batch);
        let lws = ocl::SpatialDims::Two(TILE_N, TILE_M);
        let k_gemm = Kernel::builder()
            .program(mat_prog)
            .name("batched_gemm")
            .queue(rt.queue().clone())
            .global_work_size(gws)
            .local_work_size(lws)
            .arg(n as i32)
            .arg(batch as i32)
            .arg(0i32)
            .arg(1i32)
            .arg(1.0f32)
            .arg(0.0f32) // X = V_scaled · V^T
            .arg(s_v_scaled)
            .arg(s_v)
            .arg(x_buf)
            .arg_local::<f32>(TILE_M * TILE_K)
            .arg_local::<f32>(TILE_N * (TILE_K + 1)) // W2: padded Bs
            .arg(work_ids)
            .build()
            .map_err(map_ocl_err)?;
        Ok((None, Some(k_scale), Some(k_gemm)))
    }
}

fn enqueue_sinv(
    rt: &GpuRuntime,
    s_buf: &Buffer<f32>,
    s_work: &Buffer<f32>,
    n_elem: usize,
    k_jacobi: &Kernel,
    k_invsqrt: Option<&Kernel>,
    k_scale: Option<&Kernel>,
    k_xgemm: Option<&Kernel>,
) -> Result<()> {
    rt.copy_into(s_buf, s_work, n_elem)
        .map_err(|e| DftbError::InvalidInput(format!("S→s_work copy for S^{{-1/2}}: {e}")))?;
    unsafe {
        k_jacobi
            .enq()
            .map_err(|e| DftbError::InvalidInput(format!("S Jacobi for S^{{-1/2}}: {e}")))?;
    }
    if let Some(k) = k_invsqrt {
        unsafe {
            k.enq()
                .map_err(|e| DftbError::InvalidInput(format!("build_inv_sqrt_from_eig: {e}")))?;
        }
    } else {
        let k_s = k_scale.ok_or_else(|| {
            DftbError::InvalidInput("S^{-1/2} tiled path missing scale kernel".into())
        })?;
        let k_g = k_xgemm.ok_or_else(|| {
            DftbError::InvalidInput("S^{-1/2} tiled path missing GEMM kernel".into())
        })?;
        unsafe {
            k_s.enq().map_err(|e| {
                DftbError::InvalidInput(format!("scale_eigenvectors for S^{{-1/2}}: {e}"))
            })?;
        }
        unsafe {
            k_g.enq().map_err(|e| {
                DftbError::InvalidInput(format!("X=V_scaled·V^T for S^{{-1/2}}: {e}"))
            })?;
        }
    }
    Ok(())
}

fn check_overlap_lambda(ls: &[f32]) -> Result<()> {
    for (i, &l) in ls.iter().enumerate() {
        if !l.is_finite() || l <= 1e-6 {
            return Err(DftbError::InvalidInput(format!(
                "S^{{-1/2}}: overlap λ_min[{i}]={l} (non-finite or ≤1e-6). Kernel would rsqrt-clamp — fail loud instead."
            )));
        }
    }
    Ok(())
}

/// Re-bind a `batched_gemm` handle for the Löwdin repair GEMM sequence.
/// Buffers/scalars at indices: [2]=trans_a [3]=trans_b [6]=A [7]=B [8]=C.
fn set_lowdin_gemm(
    k: &Kernel,
    ta: i32,
    tb: i32,
    a: &Buffer<f32>,
    b: &Buffer<f32>,
    c: &Buffer<f32>,
) -> Result<()> {
    k.set_arg(2u32, ta).map_err(map_ocl_err)?;
    k.set_arg(3u32, tb).map_err(map_ocl_err)?;
    k.set_arg(6u32, a).map_err(map_ocl_err)?;
    k.set_arg(7u32, b).map_err(map_ocl_err)?;
    k.set_arg(8u32, c).map_err(map_ocl_err)?;
    Ok(())
}

/// One Newton step on X: M=XᵀSX=I+E → X ← X(I−E/2), then symmetrize.
/// Host f64, once per geometry. Skips writeback if it does not reduce max|E|.
///
/// CPU reference for `GpuSccPlan::repair_lowdin_gpu` (§12 D5) — retained for
/// parity checks; not called in production (O(batch·N³) serial f64 on host).
#[allow(dead_code)]
fn repair_lowdin_x(
    rt: &GpuRuntime,
    x_buf: &Buffer<f32>,
    s_buf: &Buffer<f32>,
    n: usize,
    batch: usize,
    scratch_x: &mut [f32],
    scratch_s: &mut [f32],
    work_a: &mut [f64],
    work_b: &mut [f64],
    work_c: &mut [f64],
) -> Result<()> {
    let nn = n * n;
    if scratch_x.len() != batch * nn || scratch_s.len() != batch * nn {
        return Err(DftbError::InvalidInput(format!(
            "repair_lowdin_x: scratch {}/{} != batch*n² {batch}*{nn}",
            scratch_x.len(),
            scratch_s.len()
        )));
    }
    if work_a.len() != nn || work_b.len() != nn || work_c.len() != nn {
        return Err(DftbError::InvalidInput(format!(
            "repair_lowdin_x: work len {} {} {} != n² {nn}",
            work_a.len(),
            work_b.len(),
            work_c.len()
        )));
    }
    rt.read_buffer(x_buf, scratch_x)?;
    rt.read_buffer(s_buf, scratch_s)?;
    let mut e0_max = 0.0f64;
    let mut e1_max = 0.0f64;
    let mut wrote = false;
    for b in 0..batch {
        let x = &mut scratch_x[b * nn..(b + 1) * nn];
        let s = &scratch_s[b * nn..(b + 1) * nn];
        for i in 0..nn {
            work_a[i] = x[i] as f64;
            work_b[i] = s[i] as f64;
        }
        // C = Xᵀ S
        gemm_at_b(work_a, work_b, work_c, n);
        // M = C X  → work_b
        gemm_nn(work_c, work_a, work_b, n);
        let e0 = max_metric_err(work_b, n);
        if !e0.is_finite() {
            return Err(DftbError::InvalidInput(format!(
                "repair_lowdin_x: max|XᵀSX−I| replica {b} = {e0} non-finite"
            )));
        }
        e0_max = e0_max.max(e0);
        if e0 < 1e-8 {
            e1_max = e1_max.max(e0);
            continue;
        }
        // E = M − I in work_b; XE in work_c; X1 = X − ½ XE in work_a (overwrite copy of X)
        for i in 0..n {
            work_b[i * n + i] -= 1.0;
        }
        gemm_nn(work_a, work_b, work_c, n);
        for i in 0..nn {
            let v = work_a[i] - 0.5 * work_c[i];
            if !v.is_finite() {
                return Err(DftbError::InvalidInput(format!(
                    "repair_lowdin_x: X1[{i}]={v} replica {b} non-finite"
                )));
            }
            work_a[i] = v;
        }
        for i in 0..n {
            for j in 0..i {
                let a = 0.5 * (work_a[i * n + j] + work_a[j * n + i]);
                work_a[i * n + j] = a;
                work_a[j * n + i] = a;
            }
        }
        // M1 = X1ᵀ S X1
        for i in 0..nn {
            work_b[i] = s[i] as f64;
        }
        gemm_at_b(work_a, work_b, work_c, n);
        gemm_nn(work_c, work_a, work_b, n);
        let e1 = max_metric_err(work_b, n);
        if !e1.is_finite() {
            return Err(DftbError::InvalidInput(format!(
                "repair_lowdin_x: after Newton max|E| replica {b} = {e1} non-finite"
            )));
        }
        if e1 < e0 {
            for i in 0..nn {
                x[i] = work_a[i] as f32;
            }
            wrote = true;
            e1_max = e1_max.max(e1);
        } else {
            e1_max = e1_max.max(e0);
            eprintln!("[GpuSccPlan] Löwdin Newton skip replica {b}: max|E| {e0:.3e} → {e1:.3e} (not improved)");
        }
    }
    if wrote {
        rt.write_buffer(x_buf, scratch_x)?;
    }
    eprintln!("[GpuSccPlan] Löwdin Newton max||XᵀSX−I|| {e0_max:.3e} → {e1_max:.3e} wrote={wrote}");
    Ok(())
}

#[allow(dead_code)]
fn gemm_nn(a: &[f64], b: &[f64], c: &mut [f64], n: usize) {
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0f64;
            for k in 0..n {
                s += a[i * n + k] * b[k * n + j];
            }
            c[i * n + j] = s;
        }
    }
}

#[allow(dead_code)]
fn gemm_at_b(a: &[f64], b: &[f64], c: &mut [f64], n: usize) {
    // C = Aᵀ B, A,B row-major
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0f64;
            for k in 0..n {
                s += a[k * n + i] * b[k * n + j];
            }
            c[i * n + j] = s;
        }
    }
}

#[allow(dead_code)]
fn max_metric_err(m: &[f64], n: usize) -> f64 {
    let mut mx = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let t = if i == j { 1.0 } else { 0.0 };
            mx = mx.max((m[i * n + j] - t).abs());
        }
    }
    mx
}
