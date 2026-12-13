//! GPU wrapper for the BSR4 sparse purification kernels
//! (`sparse_bsr4_purification.cl`).
//!
//! This module is self-contained: it owns its compiled `Program` (built from
//! the shared `GpuRuntime`'s context/device so no second OpenCL context is
//! created) and exposes both low-level buffer-level kernel launches and
//! high-level `Bsr4Matrix`-in / `Bsr4Matrix`-out convenience methods.
//!
//! It does **not** depend on any `qmqm` solver logic — only on the shared
//! `GpuRuntime` OpenCL runtime.

use crate::core::error::{DftbError, Result};
use crate::methods::sparse::bsr4::{dense_max_abs_diff, Bsr4Matrix, SpgemmPlan, BS, BS2};
use crate::qmqm::gpu_runtime::{map_ocl_err, GpuRuntime};
use ocl::prm::Float4;
use ocl::{builders::ProgramBuilder, flags, Buffer, Kernel, Program};
use std::sync::Arc;

const BSR4_KERNEL_SOURCE: &str = include_str!("sparse_bsr4_purification.cl");
const GAMMA_KERNEL_SOURCE: &str = include_str!("sparse_gamma.cl");
const HS_KERNEL_SOURCE: &str = include_str!("sparse_hs.cl");

/// Tile size (work-group size) of the n-body γ/γ′ kernels — staged j-atoms
/// per work-group in __local memory.
const GAMMA_WG: u32 = 128;

/// Occupation contract for a claimed TC2 projector (second review §3.5).
/// `||KSK−K||` alone accepts a wrong-rank projector, including K=0.
/// DEPRECATED scale: absolute 0.05-electron trace tolerance. Replaced by
/// `tc2_trace_tol` (GPT-5.6 item 2) — kept for legacy call sites only.
pub const TC2_TRACE_TOL: f32 = 5e-2;

/// GPT-5.6 item 3: explicit purification outcome — reaching a numerical
/// floor is NOT ordinary convergence. `Err` from the purify call is the
/// `Failed` case (kept as `Err` for fail-loud propagation); a floor result
/// returns `NumericalFloor` so the caller's run mode decides whether it is
/// usable (screening may accept it; a vibrational Hessian should not).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PurifyStatus {
    /// `R_I < tol` with a trace inside `tc2_trace_tol`.
    Converged,
    /// Best-K snapshot at the measured f32/mask floor — `R_I < tol` was
    /// NOT reached. Energies/forces built on this K are NOT validated.
    NumericalFloor,
    /// Purification produced no usable state (also the placeholder for
    /// result structs before any purify has run). Hard purify failures
    /// still propagate as `Err`.
    Failed,
    /// Terminal FF32 McWeeny polish applied on a converged/floor f32
    /// state and the returned K's residual was MEASURED on it. A
    /// successful high-accuracy outcome — stronger than `Converged`,
    /// not a `NumericalFloor` (which means "could not reach tol").
    PolishedFF,
}

/// Size-scaled trace acceptance: `max(2e-5·Nocc, 1e-4)` electrons.
/// 2e-5·Nocc ≈ the measured f32 SpGEMM noise on T's diagonal (0.05 e⁻ at
/// Nocc=2627); the 1e-4 floor keeps small systems honest (SiH4 Nocc=4 →
/// 1e-4, ~500× tighter than the old constant).
pub fn tc2_trace_tol(nocc: f64) -> f64 {
    (2e-5 * nocc).max(1e-4)
}

/// Relative Tr(KS) deviation that triggers the TC2 trace-rescaling guard.
/// Healthy f32 jitter is ~1e-5 relative (measured: ±0.03 on Nocc=2627);
/// spectral leakage outside [0,1] shows up as a DOUBLING drift starting
/// around 1e-4. 5e-5 catches the runaway without touching normal operation.
pub const TC2_TRACE_GUARD_REL: f64 = 5e-5;

/// Relative Tr(KS) deviation below which TC2 is considered to have LOCKED
/// onto Nocc; the rescaling guard arms only after that. Before the lock the
/// trace legitimately swings (driving it to Nocc is what the branch does).
pub const TC2_TRACE_LOCK_REL: f64 = 1e-3;

/// Idempotency residual below which TC2 counts as being in its endgame
/// (required, together with `TC2_TRACE_LOCK_REL`, to arm the trace guard).
pub const TC2_LOCK_RI: f32 = 1e-2;

/// Consecutive TC2 checks without joint (R_I, trace) improvement before the
/// iteration is declared at its floor and exits with the best valid K.
pub const TC2_STAGNANT_MAX: usize = 8;

/// Performance statistics for a sparse SCC/purification run.
///
/// Every performance run should end with `print_execution_audit()` to make
/// hidden host costs visible and prevent the recurring failure of optimizing
/// the kernel while ignoring the harness bottleneck (P0, manifest v3 §4.1).
///
/// Fields follow the manifest v3 `SparsePerfStats` struct specification.
/// The key distinction from the old struct:
/// - `n_orb_physical` vs `n_orb_padded` — tracks the H-padding overhead;
/// - `plan_terms` / `plan_bytes` — symbolic SpGEMM plan statistics (P4);
/// - `host_syncs` — counts queue synchronizations, not just reads (a 4-byte
///   read can cost far more than its bandwidth suggests);
/// - `t_mask_plan` — geometric mask + symbolic plan construction time;
/// - `t_kinit` — K₀ initialization (Z·H·Z + spectral bounds);
/// - `t_scc` — complete SCC loop (gamma + Hscc + TC2 + charge mixing);
/// - `t_host_sync` — time spent in host synchronization (finish/read).
#[derive(Debug, Clone, Default)]
pub struct SparsePerfStats {
    // ── Problem size ──
    pub n_atom: usize,
    pub n_orb_physical: usize, // sum of physical orbitals (1 for H, 4 for Si/C)
    pub n_orb_padded: usize,   // n_atom * 4 (BSR4 padded)

    // ── Sparsity ──
    pub nnz_hs: usize,         // H/S block count (physical SK mask + skin)
    pub nnz_k: usize,          // K/density-kernel block count
    pub nnz_z: usize,          // Z/S⁻¹ block count
    pub plan_terms: usize,     // symbolic SpGEMM contribution count (P4)
    pub plan_bytes: usize,     // bytes in the symbolic plan (P4)
    pub gpu_bytes_peak: usize, // peak GPU memory allocated

    // ── Host/device traffic ──
    pub kernel_launches: usize,
    pub host_syncs: usize,      // queue finish + blocking read count
    pub host_read_bytes: usize, // total bytes read back to host
    /// Largest dense host allocation observed in this run (bytes). 0 means
    /// uninstrumented, not a proof that no dense alloc happened (review G1.9).
    pub largest_dense: usize,

    // ── Stage timings (seconds) ──
    pub t_mask_plan: f64,   // geometric mask + symbolic plan construction
    pub t_hs: f64,          // H/S assembly
    pub t_gamma_build: f64, // gamma matrix construction (per geometry)
    pub t_gamma_mv: f64,    // gamma matvec (per SCC iteration)
    pub t_inverse: f64,     // Newton-Schulz approximate inverse
    pub t_kinit: f64,       // K₀ initialization (Z·H·Z + spectral bounds)
    pub t_tc2: f64,         // TC2 purification
    pub t_scc: f64,         // complete SCC loop (gamma + Hscc + TC2 + mixing)
    pub t_force: f64,       // force evaluation
    pub t_host_sync: f64,   // time in host synchronization (finish + read)
    pub t_total: f64,       // total wall time

    // ── Legacy aliases (for backward compatibility with existing callers) ──
    pub gpu_bytes: usize,       // alias for gpu_bytes_peak
    pub n_kernel_launch: usize, // alias for kernel_launches
    pub n_host_read: usize,     // alias for host_syncs
    pub t_ns: f64,              // alias for t_inverse
    pub t_gamma: f64,           // alias for t_gamma_mv
}

impl SparsePerfStats {
    /// Print the execution audit to stderr (fail-loud: makes hidden costs visible).
    pub fn print_audit(&self) {
        eprintln!("=== SPARSE EXECUTION AUDIT (P0, manifest v3 §4.1) ===");
        eprintln!("N atoms                 {}", self.n_atom);
        eprintln!("N orbs (physical)       {}", self.n_orb_physical);
        eprintln!("N orbs (padded BSR4)    {}", self.n_orb_padded);
        let pad_overhead = if self.n_orb_physical > 0 {
            100.0 * (self.n_orb_padded as f64 / self.n_orb_physical as f64 - 1.0)
        } else {
            0.0
        };
        eprintln!("H-padding overhead      {pad_overhead:.1}%");
        eprintln!("H/S blocks (nnz_hs)     {}", self.nnz_hs);
        eprintln!("K blocks (nnz_k)        {}", self.nnz_k);
        eprintln!("Z blocks (nnz_z)        {}", self.nnz_z);
        if self.plan_terms > 0 {
            eprintln!("Plan terms              {}", self.plan_terms);
            eprintln!("Plan bytes              {}", self.plan_bytes);
            let avg = self.plan_terms as f64 / self.nnz_k.max(1) as f64;
            eprintln!("Avg terms/output block  {avg:.1}");
        }
        eprintln!("GPU bytes peak          {}", self.gpu_bytes_peak);
        eprintln!("kernel launches         {}", self.kernel_launches);
        eprintln!("host syncs              {}", self.host_syncs);
        eprintln!("host read bytes         {}", self.host_read_bytes);
        // P0: print the measured counter, not a hardcoded 0 (review G1.9).
        if self.largest_dense == 0 {
            eprintln!("largest dense alloc     0 bytes (uninstrumented — not a P0 proof)");
        } else {
            eprintln!(
                "largest dense alloc     {} bytes (must be 0 in production sparse path)",
                self.largest_dense
            );
        }

        eprintln!();
        eprintln!("--- Stage timings (seconds) ---");
        eprintln!("mask/plan   {:.6}", self.t_mask_plan);
        eprintln!("H/S assembly {:.6}", self.t_hs);
        eprintln!("gamma build  {:.6}", self.t_gamma_build);
        eprintln!("gamma matvec {:.6}", self.t_gamma_mv);
        eprintln!("inverse (NS) {:.6}", self.t_inverse);
        eprintln!("K init       {:.6}", self.t_kinit);
        eprintln!("TC2          {:.6}", self.t_tc2);
        eprintln!("SCC total    {:.6}", self.t_scc);
        eprintln!("force        {:.6}", self.t_force);
        eprintln!("host sync    {:.6}", self.t_host_sync);

        let accounted = self.t_mask_plan
            + self.t_hs
            + self.t_gamma_build
            + self.t_gamma_mv
            + self.t_inverse
            + self.t_kinit
            + self.t_tc2
            + self.t_scc
            + self.t_force
            + self.t_host_sync;
        let t_misc = self.t_total - accounted;
        eprintln!("misc/other  {:.6}", t_misc);
        eprintln!("TOTAL       {:.6}", self.t_total);

        // Warn if host synchronization is a large fraction of total time.
        if self.t_host_sync > 0.3 * self.t_total && self.t_total > 0.01 {
            eprintln!("WARNING: host sync is {:.0}% of total — a 4-byte read can cost more than its bandwidth",
                100.0 * self.t_host_sync / self.t_total);
        }
        if t_misc > 0.6 * self.t_total && self.t_total > 0.01 {
            eprintln!(
                "WARNING: misc/other is {:.0}% of total — kernel speedup may be irrelevant",
                100.0 * t_misc / self.t_total
            );
        }
        // P0 firewall check: host syncs should be minimal in the hot loop.
        // A typical TC2 run with check_every=5 should have ~max_iter/5 syncs.
        if self.host_syncs > 100 && self.t_total > 0.01 {
            eprintln!(
                "WARNING: {} host syncs — consider reducing check frequency or fusing diagnostics",
                self.host_syncs
            );
        }
    }
}

/// Tunable build-time parameters for the BSR4 kernels. These are passed to
/// the OpenCL compiler as `-D` defines; the `.cl` file guards each with
/// `#ifndef` so unspecified values keep their defaults.
#[derive(Debug, Clone)]
pub struct SparseBsr4Config {
    /// Workgroup size for the SpGEMM kernels. Must be a multiple of 16
    /// (one 16-thread team per output 4×4 block). Default 128.
    pub wg: i32,
    /// Max blocks in a left row that fits in the local-memory cache.
    /// Local mem ≈ `MAX_LEFT_BLOCKS * (16*4 + 4)` bytes. Default 512 (~34.8 KiB
    /// of the 48 KiB/SM budget — halves SpGEMM occupancy vs 256 but required:
    /// matsci Si r_hs≈11.7 Å gives ~280 block-neighbors/row on bulk-like
    /// interiors). Denser chemistries may need more; degree-bucketed kernels
    /// are the scalable answer (see R7/Gate-E).
    pub max_left_blocks: i32,
    /// Workgroup size for reduction kernels. Default 256.
    pub reduce_wg: i32,
    /// PR1 (manifest §15.9): compile the plan SpGEMMs with 8 independent
    /// f32 accumulators per lane (two quads alternating over plan terms —
    /// halves the serial FMA dependency chain vs F7's 4). A/B experiment:
    /// default OFF — the reassociation shifts K by ~ulp noise, which the
    /// tight FD-vs-analytic force gate (G3.4, ~1e-4) can detect. Enable
    /// via `RUST_DFTB_SPGEMM_ACC8=1` for perf measurement; promote to
    /// default only if it actually wins.
    pub spgemm_acc8: bool,
    /// ACC16 (GPT-5.6 study): four quads (16 accumulators) cycling over
    /// plan terms t+=4 — quarter-length f32 accumulation chains. Targets
    /// the measured R_I~2e-5 floor ≈ deg·ε_f32 at deg~330. Enable via
    /// `RUST_DFTB_SPGEMM_ACC16=1` (takes precedence over ACC8).
    pub spgemm_acc16: bool,
    /// Kahan-compensated f32 accumulation in the plan SpGEMMs (GPT-5.6):
    /// each accumulator carries a compensation term — summation error
    /// ~ε_f32 independent of chain length (~4× the flops of ACC4, so an
    /// endgame/diagnostic variant, not the always-on default). Enable via
    /// `RUST_DFTB_SPGEMM_KAHAN=1` (takes precedence over ACC8/ACC16).
    pub spgemm_kahan: bool,
    /// FF32-POLISH (manifest §4.12.2 consolidated): read the A_lo tile
    /// from global memory (L2-cached, ~300× reuse/row) instead of a second
    /// `__local` tile — halves the ff kernel's local footprint and
    /// restores 2 WG/SM occupancy. Default ON (measured 44→38 ms/step,
    /// numerics identical); `RUST_DFTB_FF_LO_GLOBAL=0` opts out.
    pub ff_lo_global: bool,
    /// FF32-POLISH: two alternating (hi,lo) accumulator sets per lane
    /// in the ff product kernels — halves the serial TwoSum dependency
    /// chain (the ff analogue of ACC8). Default ON (measured 38→28
    /// ms/step, trajectory unchanged to ~6 digits);
    /// `RUST_DFTB_FF_ACC2=0` opts out.
    pub ff_acc2: bool,
}

impl Default for SparseBsr4Config {
    fn default() -> Self {
        Self {
            wg: 128,
            max_left_blocks: 512,
            reduce_wg: 256,
            spgemm_acc8: matches!(std::env::var("RUST_DFTB_SPGEMM_ACC8"), Ok(v) if v == "1" || v.eq_ignore_ascii_case("true")),
            spgemm_acc16: matches!(std::env::var("RUST_DFTB_SPGEMM_ACC16"), Ok(v) if v == "1" || v.eq_ignore_ascii_case("true")),
            spgemm_kahan: matches!(std::env::var("RUST_DFTB_SPGEMM_KAHAN"), Ok(v) if v == "1" || v.eq_ignore_ascii_case("true")),
            ff_lo_global: !matches!(std::env::var("RUST_DFTB_FF_LO_GLOBAL"), Ok(v) if v == "0" || v.eq_ignore_ascii_case("false")),
            ff_acc2: !matches!(std::env::var("RUST_DFTB_FF_ACC2"), Ok(v) if v == "0" || v.eq_ignore_ascii_case("false")),
        }
    }
}

/// Host NS/TC2 iteration prints. Default on (G3 diagnostics). Set
/// `RUST_DFTB_SPARSE_ALGEBRA_VERBOSE=0` to silence inside FIRE loops.
pub(crate) fn algebra_verbose() -> bool {
    match std::env::var("RUST_DFTB_SPARSE_ALGEBRA_VERBOSE") {
        Ok(v) if v == "0" || v.eq_ignore_ascii_case("false") => false,
        _ => true,
    }
}

/// `RUST_DFTB_TC2_GUARD=0` disables the endgame trace rescale — AB
/// bisection toggle for the f32-leakage fix (GPT-5.6 item 1 protocol).
pub(crate) fn tc2_guard_enabled() -> bool {
    !matches!(std::env::var("RUST_DFTB_TC2_GUARD"), Ok(v) if v == "0" || v.eq_ignore_ascii_case("false"))
}

/// `RUST_DFTB_TC2_PLATEAU=0` disables the best-K plateau restore — AB
/// bisection toggle (restores the old hard-fail-on-runaway behaviour).
pub(crate) fn tc2_plateau_enabled() -> bool {
    !matches!(std::env::var("RUST_DFTB_TC2_PLATEAU"), Ok(v) if v == "0" || v.eq_ignore_ascii_case("false"))
}

/// `RUST_DFTB_SPARSE_PLANS=0` forces the intersection SpGEMM instead of
/// the planned 4-accumulator kernel — AB bisection toggle.
pub(crate) fn sparse_plans_enabled() -> bool {
    !matches!(std::env::var("RUST_DFTB_SPARSE_PLANS"), Ok(v) if v == "0" || v.eq_ignore_ascii_case("false"))
}

/// `RUST_DFTB_TRUNC_PRODUCTS=1` stores the T=K·S intermediate on M_K
/// instead of the true product support M_K∘M_HS (sparse_system.rs).
/// Needed on large crystals: M_TKS spans r_k+r_hs — on a sphere whose
/// diameter is < 2·(r_k+r_hs) interior rows are dense (deg→N_atom) and
/// exceed MAX_LEFT_BLOCKS when T is a left operand. Cost: downstream
/// products (T·K, T·Q, T·Z, R_H) lose the K·S tail (~7e-6/product —
/// negligible when the stored-K mask floor is ≫ that). Diagonal blocks
/// (trace, Mulliken) are identical either way.
pub(crate) fn trunc_products() -> bool {
    matches!(std::env::var("RUST_DFTB_TRUNC_PRODUCTS"), Ok(v) if v == "1" || v.eq_ignore_ascii_case("true"))
}

/// Compiled BSR4 sparse kernel set bound to an OpenCL device.
pub struct SparseBsr4Gpu {
    rt: GpuRuntime,
    program: Program,
    config: SparseBsr4Config,
    // Cached kernel handles — built once at init, reused for every launch.
    // This eliminates the per-call Kernel::builder() overhead.
    k_spgemm_masked: Kernel,
    k_spgemm_bsym: Kernel,
    k_zero: Kernel,
    k_axpby: Kernel,
    k_broadcast: Kernel,
    k_mcweeny: Kernel,
    k_tc2: Kernel,
    k_symmetrize: Kernel,
    k_dmm_update: Kernel,
    k_ns_update: Kernel,
    k_mcweeny_sym: Kernel,
    k_mulliken_ks: Kernel,
    k_trace_partial: Kernel,
    k_reduce: Kernel,
    k_identity_residual: Kernel,
    k_idempotency: Kernel,
    // P4: symbolic SpGEMM plan kernel (Bsym variant)
    k_spgemm_plan_bsym: Kernel,
    // GPT-5.6 item 4: generic planned SpGEMM (no symmetry — for P² with
    // non-symmetric P = KS).
    k_spgemm_plan: Kernel,
    // FF32-POLISH (manifest §4.12.2 r2): float-float (hi+lo) planned
    // SpGEMM + elementwise 3Q−2V McWeeny combine. Emulated ~46-bit
    // arithmetic using only f32 FMA — no native fp64 (RTX 3090 fp64 is
    // ~1/64). (The fused product+combine variant lost its compensation
    // under compiler scheduling — split path verified 9.7e-14.)
    k_spgemm_plan_bsym_ff: Kernel,
    // Specialized variants (manifest §4.12.2 consolidated): ff0 = plain
    // f32 A (no lA_lo tile — half the local memory); ffb = ff B operand
    // too (V = T·Q 3-product path).
    k_spgemm_plan_bsym_ff0: Kernel,
    k_spgemm_plan_bsym_ffb: Kernel,
    k_mcw_ff_combine: Kernel,
    // GPT-5.6 #9: device-side inf_norm, identity, scale for NS Z0 init
    k_row_abs_sum: Kernel,
    k_reduce_max: Kernel,
    k_build_identity: Kernel,
    k_scale: Kernel,
    // GPT-5.6 #19: device-side Gershgorin spectral bounds
    k_gershgorin_partial: Kernel,
    k_reduce_min: Kernel,
    // Phase F (second GPT-5.6 review): device Hscc build (R13), masked
    // trace/mulliken (R14), sparse Tr(K·H0) energy (R7), ‖X‖² partial (R12),
    // cross-mask restrict for K0's Z|M_K (R8b).
    k_build_hscc: Kernel,
    k_trace_hk: Kernel,
    k_frob_sq: Kernel,
    k_restrict: Kernel,
    // GPT-5.6 item 2: per-atom trace partials → host f64 reduction for the
    // TC2 trace/branch decision.
    k_trace_atom: Kernel,
    // Tiled n-body γ/γ′ kernels (sparse_gamma.cl): V = γ·dq and the SCC
    // double-counting force, both all-pairs gathers — no dense gmat.
    k_gamma_v: Kernel,
    k_gamma_f: Kernel,
    // R17: sparse pair physics (sparse_hs.cl) — H0/S assembly, analytic
    // derivative contraction vs K/W, repulsive energy+force, per-atom
    // gather, dummy-lane diagnostic. All write-owned outputs, no atomics.
    k_hs_diag: Kernel,
    k_hs_assemble: Kernel,
    k_hs_contract: Kernel,
    k_rep_eval: Kernel,
    k_force_gather: Kernel,
    k_hs_kdummy: Kernel,
    /// Device-buffer allocation counter (F3): incremented by every
    /// `buf_*`/`zero_*` helper. The persistent-workspace contract requires
    /// this to be flat across an SCC iteration — tests assert zero growth.
    pub n_buf_allocs: std::cell::Cell<u64>,
}

impl SparseBsr4Gpu {
    /// Initialize OpenCL and compile the BSR4 kernels with the given config.
    /// All kernel handles are built once and cached for the lifetime of this
    /// `SparseBsr4Gpu`. Per-launch calls use `set_arg` to swap buffers, never
    /// `Kernel::builder()`.
    pub fn new(config: SparseBsr4Config) -> Result<Self> {
        if config.wg % 16 != 0 || config.wg <= 0 {
            return Err(DftbError::InvalidInput(format!(
                "wg must be a positive multiple of 16, got {}",
                config.wg
            )));
        }
        let mut rt = GpuRuntime::new()?;
        super::harness::check_sparse_device(&rt)?;
        let device = rt.device().clone();
        let context = rt.context().clone();

        let mut builder = ProgramBuilder::new();
        builder.devices(device);
        builder.src(BSR4_KERNEL_SOURCE);
        builder.src(GAMMA_KERNEL_SOURCE);
        builder.src(HS_KERNEL_SOURCE);
        builder.cmplr_def("WG", config.wg);
        builder.cmplr_def("GWG", GAMMA_WG as i32);
        builder.cmplr_def("MAX_LEFT_BLOCKS", config.max_left_blocks);
        builder.cmplr_def("REDUCE_WG", config.reduce_wg);
        builder.cmplr_def("ACC8", config.spgemm_acc8 as i32);
        builder.cmplr_def("ACC16", config.spgemm_acc16 as i32);
        builder.cmplr_def("KAHAN", config.spgemm_kahan as i32);
        builder.cmplr_def("FFLO_GLOBAL", config.ff_lo_global as i32);
        builder.cmplr_def("FFACC2", config.ff_acc2 as i32);
        let program = builder.build(&context).map_err(map_ocl_err)?;

        // Touch the program cache so the runtime is aware (no-op effectively,
        // but keeps the runtime's cache consistent if later reused).
        let _ = rt.build_program(BSR4_KERNEL_SOURCE);
        let _ = &mut rt; // silence unused_mut if any

        // Build dummy buffers for kernel construction. Kernels require all
        // args to be present at build time; we swap them with set_arg per
        // launch. These are 1-element buffers kept alive for the lifetime of
        // this struct.
        let queue = rt.queue().clone();
        let dummy_u32 = Buffer::<u32>::builder()
            .queue(queue.clone())
            .flags(flags::MEM_READ_WRITE)
            .len(1)
            .fill_val(0u32)
            .build()
            .map_err(map_ocl_err)?;
        let dummy_f32 = Buffer::<f32>::builder()
            .queue(queue.clone())
            .flags(flags::MEM_READ_WRITE)
            .len(1)
            .fill_val(0.0f32)
            .build()
            .map_err(map_ocl_err)?;
        let dummy_i32 = Buffer::<i32>::builder()
            .queue(queue.clone())
            .flags(flags::MEM_READ_WRITE)
            .len(1)
            .fill_val(-1i32)
            .build()
            .map_err(map_ocl_err)?;

        let wg_usize = config.wg as usize;
        let reduce_wg_usize = config.reduce_wg as usize;
        let gws_spgemm = wg_usize; // will be scaled by nrow per launch
        let gws_elem = BS2; // per-block elementwise kernels
        let gws_reduce = reduce_wg_usize;

        // Helper: build a kernel with dummy args matching the kernel signature.
        // Each kernel's arg count and types must match the .cl definition.
        let build_k = |name: &str,
                       n_scalar_u32: usize,
                       n_buf_u32: usize,
                       n_buf_f32: usize,
                       n_scalar_f32: usize|
         -> Result<Kernel> {
            let mut b = Kernel::builder();
            b.program(&program).name(name).queue(queue.clone());
            for _ in 0..n_scalar_u32 {
                b.arg(0u32);
            }
            for _ in 0..n_buf_u32 {
                b.arg(&dummy_u32);
            }
            for _ in 0..n_buf_f32 {
                b.arg(&dummy_f32);
            }
            for _ in 0..n_scalar_f32 {
                b.arg(0.0f32);
            }
            b.build().map_err(map_ocl_err)
        };

        // bsr4_spgemm_masked: nrow, A_row,A_col,A, B_row,B_col,B, C_row,C_col,C
        //   1 u32 scalar, 3 u32 bufs, 3 f32 bufs (A,B,C), 0 f32 scalar
        // Actually: A,B,C are f32 value bufs; A_row,A_col,B_row,B_col,C_row,C_col are u32 bufs
        //   = 1 scalar_u32, 6 buf_u32, 3 buf_f32
        let k_spgemm_masked = {
            let mut b = Kernel::builder();
            b.program(&program)
                .name("bsr4_spgemm_masked")
                .queue(queue.clone());
            b.arg(0u32); // nrow
            b.arg(&dummy_u32);
            b.arg(&dummy_u32);
            b.arg(&dummy_f32); // A_row, A_col, A
            b.arg(&dummy_u32);
            b.arg(&dummy_u32);
            b.arg(&dummy_f32); // B_row, B_col, B
            b.arg(&dummy_u32);
            b.arg(&dummy_u32);
            b.arg(&dummy_f32); // C_row, C_col, C
            b.build().map_err(map_ocl_err)?
        };
        let k_spgemm_bsym = {
            let mut b = Kernel::builder();
            b.program(&program)
                .name("bsr4_spgemm_masked_Bsym")
                .queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_u32);
            b.arg(&dummy_u32);
            b.arg(&dummy_f32);
            b.arg(&dummy_u32);
            b.arg(&dummy_u32);
            b.arg(&dummy_f32);
            b.arg(&dummy_u32);
            b.arg(&dummy_u32);
            b.arg(&dummy_f32);
            b.build().map_err(map_ocl_err)?
        };
        // bsr4_zero: nblock, A   -> 1 u32 scalar, 1 f32 buf
        let k_zero = {
            let mut b = Kernel::builder();
            b.program(&program).name("bsr4_zero").queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_f32);
            b.build().map_err(map_ocl_err)?
        };
        // bsr4_axpby: nblock, alpha, A, beta, B, C  -> 1 u32, 2 f32 buf (A,B are f32, C is f32), 2 f32 scalar
        //   args: nblock(u32), alpha(f32), A(f32 buf), beta(f32), B(f32 buf), C(f32 buf)
        let k_axpby = {
            let mut b = Kernel::builder();
            b.program(&program).name("bsr4_axpby").queue(queue.clone());
            b.arg(0u32);
            b.arg(0.0f32);
            b.arg(&dummy_f32);
            b.arg(0.0f32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(0u32); // F5 sa
            b.arg(0u32); // F5 sb
            b.arg(0u32); // F5 sc
            b.build().map_err(map_ocl_err)?
        };
        // bsr4_broadcast: n, src, dst -> 1 u32, 2 f32 buf
        let k_broadcast = {
            let mut b = Kernel::builder();
            b.program(&program)
                .name("bsr4_broadcast")
                .queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.build().map_err(map_ocl_err)?
        };
        // bsr4_mcweeny: nblock, Q, V, Knew  -> 1 u32, 3 f32 buf
        let k_mcweeny = {
            let mut b = Kernel::builder();
            b.program(&program)
                .name("bsr4_mcweeny")
                .queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.build().map_err(map_ocl_err)?
        };
        // bsr4_tc2: nblock, K, Q_KSK, branch(u32, host f64 decision), Knew
        //   -> 2 u32 scalars, 3 f32 bufs
        let k_tc2 = {
            let mut b = Kernel::builder();
            b.program(&program).name("bsr4_tc2").queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(0u32);
            b.arg(&dummy_f32);
            b.build().map_err(map_ocl_err)?
        };
        // bsr4_symmetrize: nblock, transpose_block, A -> 1 u32, 1 u32 buf, 1 f32 buf
        let k_symmetrize = {
            let mut b = Kernel::builder();
            b.program(&program)
                .name("bsr4_symmetrize")
                .queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_u32);
            b.arg(&dummy_f32);
            b.arg(0u32); // F5 sa
            b.build().map_err(map_ocl_err)?
        };
        // bsr4_mulliken_KS (R14): nrow, diag_block, ks, n_orb, q, q_dum
        //   -> 1 u32 scalar, 2 u32 bufs (diag_block, n_orb), 3 f32 bufs
        // bsr4_mulliken_KS (R14, packed out F7): nrow, diag_block, ks, n_orb, q_pack
        //   -> 1 u32, 2 u32 bufs, 2 f32 bufs
        let k_mulliken_ks = {
            let mut b = Kernel::builder();
            b.program(&program)
                .name("bsr4_mulliken_KS")
                .queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_u32);
            b.arg(&dummy_f32);
            b.arg(&dummy_u32);
            b.arg(&dummy_f32);
            b.build().map_err(map_ocl_err)?
        };
        // bsr4_trace_KS_partial (R14): nrow, diag_block, ks, n_orb, partial
        //   -> 1 u32, 2 u32 bufs, 2 f32 bufs
        let k_trace_partial = {
            let mut b = Kernel::builder();
            b.program(&program)
                .name("bsr4_trace_KS_partial")
                .queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_u32);
            b.arg(&dummy_f32);
            b.arg(&dummy_u32);
            b.arg(&dummy_f32);
            b.build().map_err(map_ocl_err)?
        };
        // reduce_sum_f32: n, input, output -> 1 u32, 2 f32 buf
        let k_reduce = {
            let mut b = Kernel::builder();
            b.program(&program)
                .name("reduce_sum_f32")
                .queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.build().map_err(map_ocl_err)?
        };
        // bsr4_identity_residual_partial: nblock, diag_flag, A, partial
        let k_identity_residual = {
            let mut b = Kernel::builder();
            b.program(&program)
                .name("bsr4_identity_residual_partial")
                .queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_u32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.build().map_err(map_ocl_err)?
        };
        // bsr4_idempotency_partial: nblock, q_ksk, k, partial -> 1 u32, 3 f32 buf
        let k_idempotency = {
            let mut b = Kernel::builder();
            b.program(&program)
                .name("bsr4_idempotency_partial")
                .queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.build().map_err(map_ocl_err)?
        };
        // P4: bsr4_spgemm_plan_Bsym: nrow, A_row, A, B, plan_ptr, plan_a_idx,
        //     plan_b_idx, C_row, C  (GPT-5.6 #5: removed A_col, C_col — dead code)
        //   -> 1 u32 scalar, 5 u32 bufs, 3 f32 bufs
        let k_spgemm_plan_bsym = {
            let mut b = Kernel::builder();
            b.program(&program)
                .name("bsr4_spgemm_plan_Bsym")
                .queue(queue.clone());
            b.arg(0u32); // nrow
            b.arg(&dummy_u32);
            b.arg(&dummy_f32); // A_row, A
            b.arg(&dummy_f32); // B
            b.arg(&dummy_u32);
            b.arg(&dummy_u32);
            b.arg(&dummy_u32); // plan_ptr, plan_a_idx, plan_b_idx
            b.arg(&dummy_u32);
            b.arg(&dummy_f32); // C_row, C
            b.arg(0u32); // F5 sa (block stride)
            b.arg(0u32); // F5 sb
            b.arg(0u32); // F5 sc
            b.build().map_err(map_ocl_err)?
        };
        // bsr4_spgemm_plan (generic, GPT-5.6 #4): same signature as the
        // Bsym variant — plan_b_idx indexes B_kj directly.
        let k_spgemm_plan = {
            let mut b = Kernel::builder();
            b.program(&program)
                .name("bsr4_spgemm_plan")
                .queue(queue.clone());
            b.arg(0u32); // nrow
            b.arg(&dummy_u32);
            b.arg(&dummy_f32); // A_row, A
            b.arg(&dummy_f32); // B
            b.arg(&dummy_u32);
            b.arg(&dummy_u32);
            b.arg(&dummy_u32); // plan_ptr, plan_a_idx, plan_b_idx
            b.arg(&dummy_u32);
            b.arg(&dummy_f32); // C_row, C
            b.arg(0u32); // F5 sa (block stride)
            b.arg(0u32); // F5 sb
            b.arg(0u32); // F5 sc
            b.build().map_err(map_ocl_err)?
        };
        // bsr4_spgemm_plan_Bsym_ff (FF32-POLISH): nrow, A_row, A_hi,
        //   A_lo, a_has_lo, B, plan_ptr, plan_a_idx, plan_b_idx, C_row,
        //   C_hi, C_lo -> 2 u32 scalars, 4 u32 bufs, 5 f32 bufs
        let k_spgemm_plan_bsym_ff = {
            let mut b = Kernel::builder();
            b.program(&program)
                .name("bsr4_spgemm_plan_Bsym_ff")
                .queue(queue.clone());
            b.arg(0u32); // nrow
            b.arg(&dummy_u32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32); // A_row, A_hi, A_lo
            b.arg(0u32); // a_has_lo
            b.arg(&dummy_f32); // B
            b.arg(&dummy_u32);
            b.arg(&dummy_u32);
            b.arg(&dummy_u32); // plan
            b.arg(&dummy_u32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32); // C_row, C_hi, C_lo
            b.build().map_err(map_ocl_err)?
        };
        // bsr4_spgemm_plan_Bsym_ff0: nrow, A_row, A, B, plan_ptr,
        //   plan_a_idx, plan_b_idx, C_row, C_hi, C_lo
        //   -> 1 u32 scalar, 4 u32 bufs, 4 f32 bufs
        let k_spgemm_plan_bsym_ff0 = {
            let mut b = Kernel::builder();
            b.program(&program)
                .name("bsr4_spgemm_plan_Bsym_ff0")
                .queue(queue.clone());
            b.arg(0u32); // nrow
            b.arg(&dummy_u32);
            b.arg(&dummy_f32); // A_row, A
            b.arg(&dummy_f32); // B
            b.arg(&dummy_u32);
            b.arg(&dummy_u32);
            b.arg(&dummy_u32); // plan
            b.arg(&dummy_u32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32); // C_row, C_hi, C_lo
            b.build().map_err(map_ocl_err)?
        };
        // bsr4_spgemm_plan_Bsym_ffb: nrow, A_row, A_hi, A_lo, B_hi, B_lo,
        //   plan_ptr, plan_a_idx, plan_b_idx, C_row, C_hi, C_lo
        //   -> 1 u32 scalar, 4 u32 bufs, 6 f32 bufs
        let k_spgemm_plan_bsym_ffb = {
            let mut b = Kernel::builder();
            b.program(&program)
                .name("bsr4_spgemm_plan_Bsym_ffb")
                .queue(queue.clone());
            b.arg(0u32); // nrow
            b.arg(&dummy_u32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32); // A_row, A_hi, A_lo
            b.arg(&dummy_f32);
            b.arg(&dummy_f32); // B_hi, B_lo
            b.arg(&dummy_u32);
            b.arg(&dummy_u32);
            b.arg(&dummy_u32); // plan
            b.arg(&dummy_u32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32); // C_row, C_hi, C_lo
            b.build().map_err(map_ocl_err)?
        };
        // bsr4_mcw_ff_combine (FF32-POLISH): nblock, Q_hi, Q_lo, V_hi,
        //   V_lo, Knew -> 1 u32 scalar, 5 f32 bufs (elementwise)
        let k_mcw_ff_combine = {
            let mut b = Kernel::builder();
            b.program(&program)
                .name("bsr4_mcw_ff_combine")
                .queue(queue.clone());
            b.arg(0u32); // nblock
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32); // Q,V hi/lo
            b.arg(&dummy_f32); // Knew
            b.build().map_err(map_ocl_err)?
        };
        // GPT-5.6 #9: device-side inf_norm, identity, scale
        // bsr4_row_abs_sum: n_atom, row_ptr, col_idx, values, row_sums
        //   -> 1 u32 scalar, 2 u32 bufs, 2 f32 bufs
        let k_row_abs_sum = {
            let mut b = Kernel::builder();
            b.program(&program)
                .name("bsr4_row_abs_sum")
                .queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_u32);
            b.arg(&dummy_u32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.build().map_err(map_ocl_err)?
        };
        // reduce_max_f32: n, x, out -> 1 u32 scalar, 2 f32 bufs
        let k_reduce_max = {
            let mut b = Kernel::builder();
            b.program(&program)
                .name("reduce_max_f32")
                .queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.build().map_err(map_ocl_err)?
        };
        // bsr4_build_identity_dev: nblock, diag_flag, values (writes ALL
        // structural entries — cold-restart safe for persistent buffers)
        //   -> 1 u32 scalar, 1 u32 buf, 1 f32 buf
        let k_build_identity = {
            let mut b = Kernel::builder();
            b.program(&program)
                .name("bsr4_build_identity_dev")
                .queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_u32);
            b.arg(&dummy_f32);
            b.build().map_err(map_ocl_err)?
        };
        // bsr4_scale_dev: nblock, alpha, values -> 1 u32 scalar, 1 f32 scalar, 1 f32 buf
        let k_scale = {
            let mut b = Kernel::builder();
            b.program(&program)
                .name("bsr4_scale_dev")
                .queue(queue.clone());
            b.arg(0u32);
            b.arg(0.0f32);
            b.arg(&dummy_f32);
            b.build().map_err(map_ocl_err)?
        };
        // GPT-5.6 #19: Gershgorin bounds + min reduction
        // bsr4_gershgorin_partial: n_atom, row_ptr, col_idx, values, diag_flag,
        //   emin_partial, emax_partial -> 1 u32 scalar, 4 u32 bufs, 3 f32 bufs
        let k_gershgorin_partial = {
            let mut b = Kernel::builder();
            b.program(&program)
                .name("bsr4_gershgorin_partial")
                .queue(queue.clone());
            b.arg(0u32); // n_atom
            b.arg(&dummy_u32);
            b.arg(&dummy_u32);
            b.arg(&dummy_f32); // row_ptr, col_idx, values
            b.arg(&dummy_u32); // diag_flag
            b.arg(&dummy_f32);
            b.arg(&dummy_f32); // emin_partial, emax_partial
            b.build().map_err(map_ocl_err)?
        };
        // reduce_min_f32: n, x, out -> 1 u32 scalar, 2 f32 bufs
        let k_reduce_min = {
            let mut b = Kernel::builder();
            b.program(&program)
                .name("reduce_min_f32")
                .queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.build().map_err(map_ocl_err)?
        };
        // bsr4_build_Hscc (R13): nrow, row_ptr, col_idx, H0, S, V, n_orb, H
        //   -> 1 u32 scalar, 3 u32 bufs, 4 f32 bufs
        let k_build_hscc = {
            let mut b = Kernel::builder();
            b.program(&program)
                .name("bsr4_build_Hscc")
                .queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_u32);
            b.arg(&dummy_u32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(&dummy_u32);
            b.arg(&dummy_f32);
            b.arg(0u32); // F5 sblk (replica block stride)
            b.build().map_err(map_ocl_err)?
        };
        // bsr4_trace_hk_partial (R7): nblock_hs, H, K, hs_to_kT, partial
        //   -> 1 u32 scalar, 2 f32 bufs, 1 i32 buf, 1 f32 buf
        let k_trace_hk = {
            let mut b = Kernel::builder();
            b.program(&program)
                .name("bsr4_trace_hk_partial")
                .queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(&dummy_i32);
            b.arg(&dummy_f32);
            b.build().map_err(map_ocl_err)?
        };
        // bsr4_frobenius_sq_partial (R12): n, x, partial -> 1 u32, 2 f32 bufs
        let k_frob_sq = {
            let mut b = Kernel::builder();
            b.program(&program)
                .name("bsr4_frobenius_sq_partial")
                .queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.build().map_err(map_ocl_err)?
        };
        // bsr4_restrict (R8b): nblock_out, map(i32), in, out
        //   -> 1 u32 scalar, 1 i32 buf, 2 f32 bufs
        let k_restrict = {
            let mut b = Kernel::builder();
            b.program(&program)
                .name("bsr4_restrict")
                .queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_i32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.build().map_err(map_ocl_err)?
        };
        // bsr4_trace_atom (GPT-5.6 #2): nrow, diag_block, T, n_orb, trace_atom
        //   -> 1 u32 scalar, 2 u32 bufs, 2 f32 bufs
        let k_trace_atom = {
            let mut b = Kernel::builder();
            b.program(&program)
                .name("bsr4_trace_atom")
                .queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_u32);
            b.arg(&dummy_f32);
            b.arg(&dummy_u32);
            b.arg(&dummy_f32);
            b.build().map_err(map_ocl_err)?
        };
        // gamma_matvec / gamma_force (sparse_gamma.cl): n, xyzu, dq, out
        //   -> 1 u32 scalar, 3 f32 bufs (float4* args take Buffer<f32>)
        let k_gamma_v = {
            let mut b = Kernel::builder();
            b.program(&program)
                .name("gamma_matvec")
                .queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.build().map_err(map_ocl_err)?
        };
        let k_gamma_f = {
            let mut b = Kernel::builder();
            b.program(&program).name("gamma_force").queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.build().map_err(map_ocl_err)?
        };
        // ---- sparse_hs.cl (R17 pair physics) ----
        // hs_diag: n, hs_diag, n_orb, onsite, h, s
        let k_hs_diag = {
            let mut b = Kernel::builder();
            b.program(&program).name("hs_diag").queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_u32);
            b.arg(&dummy_u32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(0u32); // F5 sblk
            b.build().map_err(map_ocl_err)?
        };
        // hs_assemble: npairs, pairs, xyzu, species, n_orb, nsp, sk_meta,
        //   sk_parm, sk_ctrl, max_ctrl, taper(float4), h, s
        let k_hs_assemble = {
            let mut b = Kernel::builder();
            b.program(&program).name("hs_assemble").queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_i32);
            b.arg(&dummy_f32);
            b.arg(&dummy_u32);
            b.arg(&dummy_u32);
            b.arg(0u32);
            b.arg(&dummy_i32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(0u32);
            b.arg(Float4::new(0.0, 0.0, 0.0, 0.0));
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(0u32); // F5 n_atom (xyzu replica stride)
            b.arg(0u32); // F5 sblk (h/s replica stride)
            b.build().map_err(map_ocl_err)?
        };
        // hs_contract: npairs, pairs, pairs_k, xyzu, species, n_orb, nsp,
        //   sk_meta, sk_parm, sk_ctrl, max_ctrl, taper, k, w, v, pf, n_atom
        let k_hs_contract = {
            let mut b = Kernel::builder();
            b.program(&program).name("hs_contract").queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_i32);
            b.arg(&dummy_i32);
            b.arg(&dummy_f32);
            b.arg(&dummy_u32);
            b.arg(&dummy_u32);
            b.arg(0u32);
            b.arg(&dummy_i32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(0u32);
            b.arg(Float4::new(0.0, 0.0, 0.0, 0.0));
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(0u32); // F1: n_atom (replica stride)
            b.arg(0u32); // F5: k_str (0 = shared)
            b.arg(0u32); // F5: w_str (0 = shared)
            b.build().map_err(map_ocl_err)?
        };
        // rep_eval: nrep, rpairs, xyzu, species, nsp, rep_off, rep_max_int,
        //   rep_data, pf_rep, pe_rep, n_atom
        let k_rep_eval = {
            let mut b = Kernel::builder();
            b.program(&program).name("rep_eval").queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_i32);
            b.arg(&dummy_f32);
            b.arg(&dummy_u32);
            b.arg(0u32);
            b.arg(&dummy_i32);
            b.arg(0u32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(0u32); // F1: n_atom (replica stride)
            b.build().map_err(map_ocl_err)?
        };
        // force_gather: n, fp_ptr, fp_list, pf, rp_ptr, rp_list, pf_rep, gf,
        //   f_nscc, f_shift, f_rep, f_dc, f_tot, npairs, nrep
        let k_force_gather = {
            let mut b = Kernel::builder();
            b.program(&program)
                .name("force_gather")
                .queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_u32);
            b.arg(&dummy_i32);
            b.arg(&dummy_f32);
            b.arg(&dummy_u32);
            b.arg(&dummy_i32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(0u32); // F1: npairs (replica stride)
            b.arg(0u32); // F1: nrep   (replica stride)
            b.build().map_err(map_ocl_err)?
        };
        // hs_kdummy: n, k_diag, k_vals, n_orb, partial
        let k_hs_kdummy = {
            let mut b = Kernel::builder();
            b.program(&program).name("hs_kdummy").queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_u32);
            b.arg(&dummy_f32);
            b.arg(&dummy_u32);
            b.arg(&dummy_f32);
            b.build().map_err(map_ocl_err)?
        };
        let k_dmm_update = {
            let mut b = Kernel::builder();
            b.program(&program).name("bsr4_dmm_update").queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_u32);
            b.arg(0.0f32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(0u32);
            b.build().map_err(map_ocl_err)?
        };
        let k_ns_update = {
            let mut b = Kernel::builder();
            b.program(&program).name("bsr4_ns_update").queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_u32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(0u32);
            b.build().map_err(map_ocl_err)?
        };
        let k_mcweeny_sym = {
            let mut b = Kernel::builder();
            b.program(&program).name("bsr4_mcweeny_sym").queue(queue.clone());
            b.arg(0u32);
            b.arg(&dummy_u32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(&dummy_f32);
            b.arg(0u32);
            b.build().map_err(map_ocl_err)?
        };

        let _ = gws_spgemm;
        let _ = gws_elem;
        let _ = gws_reduce;
        let _ = build_k;

        Ok(Self {
            rt,
            program,
            config,
            k_spgemm_masked,
            k_spgemm_bsym,
            k_zero,
            k_axpby,
            k_broadcast,
            k_mcweeny,
            k_tc2,
            k_symmetrize,
            k_dmm_update,
            k_ns_update,
            k_mcweeny_sym,
            k_mulliken_ks,
            k_trace_partial,
            k_reduce,
            k_identity_residual,
            k_idempotency,
            k_spgemm_plan_bsym,
            k_spgemm_plan,
            k_spgemm_plan_bsym_ff,
            k_spgemm_plan_bsym_ff0,
            k_spgemm_plan_bsym_ffb,
            k_mcw_ff_combine,
            k_row_abs_sum,
            k_reduce_max,
            k_build_identity,
            k_scale,
            k_gershgorin_partial,
            k_reduce_min,
            k_build_hscc,
            k_trace_hk,
            k_frob_sq,
            k_restrict,
            k_trace_atom,
            k_gamma_v,
            k_gamma_f,
            k_hs_diag,
            k_hs_assemble,
            k_hs_contract,
            k_rep_eval,
            k_force_gather,
            k_hs_kdummy,
            n_buf_allocs: std::cell::Cell::new(0),
        })
    }

    /// Borrow the underlying runtime (for buffer allocation helpers).
    pub fn runtime(&self) -> &GpuRuntime {
        &self.rt
    }

    pub fn config(&self) -> &SparseBsr4Config {
        &self.config
    }

    /// Validate that no row in `row_ptr` exceeds `MAX_LEFT_BLOCKS`.
    /// The GPU SpGEMM kernels silently `return` (producing zero output) when
    /// a row's degree exceeds the local-memory cache size. This host-side
    /// check makes the failure loud and early, per AGENTS.md "Fail Fast".
    ///
    /// Call this before any SpGEMM launch with the left operand's `row_ptr`.
    fn check_row_degree(&self, row_ptr: &[u32], n_atom: usize) -> Result<()> {
        let max = self.config.max_left_blocks as u32;
        for i in 0..n_atom {
            let na = row_ptr[i + 1] - row_ptr[i];
            if na > max {
                return Err(DftbError::InvalidInput(format!(
                    "bsr4_spgemm: row {i} has {na} blocks > MAX_LEFT_BLOCKS={max}. \
                     The GPU kernel cannot cache this row in local memory. \
                     Options: (1) increase SparseBsr4Config.max_left_blocks, \
                     (2) use a sparser mask, (3) implement degree-bucketed kernels."
                )));
            }
        }
        Ok(())
    }

    /// Device-side variant: read `row_ptr` from the GPU buffer and check.
    /// Used by device-resident methods where `row_ptr` is not on the host.
    fn check_row_degree_dev(&self, row_ptr_buf: &Buffer<u32>, n_atom: usize) -> Result<()> {
        let mut row_ptr = vec![0u32; n_atom + 1];
        self.read_u32(row_ptr_buf, &mut row_ptr)?;
        self.check_row_degree(&row_ptr, n_atom)
    }

    /// Left-operand degree check for the row-caching SpGEMM kernels —
    /// uses the struct's host-computed `max_deg` (no device read).
    fn check_left_degree(&self, a: &GpuBsrMatrix) -> Result<()> {
        let max = self.config.max_left_blocks as u32;
        if a.struct_.max_deg > max {
            return Err(DftbError::InvalidInput(format!(
                "bsr4_spgemm: left-operand row degree {} > MAX_LEFT_BLOCKS={max}. \
                 The GPU kernel caches the left row in local memory. \
                 Options: (1) increase SparseBsr4Config.max_left_blocks, \
                 (2) use a sparser mask, (3) implement degree-bucketed kernels.",
                a.struct_.max_deg
            )));
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Buffer helpers
    // ------------------------------------------------------------------

    /// Allocate a `u32` GPU buffer from a host slice.
    pub fn buf_u32(&self, data: &[u32]) -> Result<Buffer<u32>> {
        self.n_buf_allocs.set(self.n_buf_allocs.get() + 1);
        Buffer::<u32>::builder()
            .queue(self.rt.queue().clone())
            .flags(flags::MEM_READ_WRITE | flags::MEM_COPY_HOST_PTR)
            .len(data.len())
            .copy_host_slice(data)
            .build()
            .map_err(map_ocl_err)
    }

    /// Allocate an `f32` GPU buffer from a host slice.
    pub fn buf_f32(&self, data: &[f32]) -> Result<Buffer<f32>> {
        self.n_buf_allocs.set(self.n_buf_allocs.get() + 1);
        Buffer::<f32>::builder()
            .queue(self.rt.queue().clone())
            .flags(flags::MEM_READ_WRITE | flags::MEM_COPY_HOST_PTR)
            .len(data.len())
            .copy_host_slice(data)
            .build()
            .map_err(map_ocl_err)
    }

    /// Allocate an `i32` GPU buffer from a host slice.
    pub fn buf_i32(&self, data: &[i32]) -> Result<Buffer<i32>> {
        self.n_buf_allocs.set(self.n_buf_allocs.get() + 1);
        Buffer::<i32>::builder()
            .queue(self.rt.queue().clone())
            .flags(flags::MEM_READ_WRITE | flags::MEM_COPY_HOST_PTR)
            .len(data.len())
            .copy_host_slice(data)
            .build()
            .map_err(map_ocl_err)
    }

    /// Allocate a zero-filled `f32` buffer.
    pub fn zero_f32(&self, len: usize) -> Result<Buffer<f32>> {
        self.n_buf_allocs.set(self.n_buf_allocs.get() + 1);
        Buffer::<f32>::builder()
            .queue(self.rt.queue().clone())
            .flags(flags::MEM_READ_WRITE)
            .len(len)
            .fill_val(0.0f32)
            .build()
            .map_err(map_ocl_err)
    }

    /// Device→device copy of `len` f32 elements (same queue order).
    pub fn copy_f32(&self, src: &Buffer<f32>, dst: &Buffer<f32>, len: usize) -> Result<()> {
        src.copy(dst, Some(0), Some(len)).enq().map_err(map_ocl_err)
    }

    /// Read an `f32` buffer back to host (blocking).
    pub fn read_f32(&self, buf: &Buffer<f32>, out: &mut [f32]) -> Result<()> {
        self.rt.read_buffer(buf, out)
    }

    /// Read a `u32` buffer back to host (blocking).
    pub fn read_u32(&self, buf: &Buffer<u32>, out: &mut [u32]) -> Result<()> {
        self.rt.read_buffer(buf, out)
    }

    fn queue(&self) -> &ocl::Queue {
        self.rt.queue()
    }

    /// Block until the in-order queue drains (benchmarks/diagnostics).
    pub fn finish(&self) -> Result<()> {
        self.rt.finish()
    }

    /// Stage profiler passthroughs (`RUST_DFTB_PROF` gated; see `GpuRuntime::Prof`).
    pub fn prof_tick(&self, name: &'static str) {
        self.rt.prof_tick(name);
    }
    /// Restart the stage clock (evt mode inserts a device anchor marker).
    pub fn prof_reset(&self) {
        self.rt.prof_reset();
    }
    /// Print the accumulated stage table.
    pub fn prof_report(&self, title: &str) {
        self.rt.prof_report(title);
    }

    // ------------------------------------------------------------------
    // Low-level kernel launches
    // ------------------------------------------------------------------

    /// Generic masked block-sparse product `C = P_M(A·B)`.
    /// `C` must already be allocated with the right size; it is overwritten.
    pub fn spgemm_masked(
        &self,
        nrow: usize,
        a: &Bsr4Matrix,
        b: &Bsr4Matrix,
        c_row: &Buffer<u32>,
        c_col: &Buffer<u32>,
        c: &Buffer<f32>,
    ) -> Result<()> {
        self.check_row_degree(&a.row_ptr, nrow)?;
        let a_row = self.buf_u32(&a.row_ptr)?;
        let a_col = self.buf_u32(&a.col_idx)?;
        let a_val = self.buf_f32(&a.values)?;
        let b_row = self.buf_u32(&b.row_ptr)?;
        let b_col = self.buf_u32(&b.col_idx)?;
        let b_val = self.buf_f32(&b.values)?;
        let kernel = Kernel::builder()
            .program(&self.program)
            .name("bsr4_spgemm_masked")
            .queue(self.queue().clone())
            .global_work_size(nrow * self.config.wg as usize)
            .local_work_size(self.config.wg as usize)
            .arg(nrow as u32)
            .arg(&a_row)
            .arg(&a_col)
            .arg(&a_val)
            .arg(&b_row)
            .arg(&b_col)
            .arg(&b_val)
            .arg(c_row)
            .arg(c_col)
            .arg(c)
            .build()
            .map_err(map_ocl_err)?;
        unsafe {
            kernel.enq().map_err(map_ocl_err)?;
        }
        self.rt.finish()
    }

    /// Masked product with symmetric right operand `B` (two-pointer
    /// intersection, no binary search). `C = P_M(A·B)` with `B = B^T`.
    pub fn spgemm_masked_bsym(
        &self,
        nrow: usize,
        a: &Bsr4Matrix,
        b: &Bsr4Matrix,
        c_row: &Buffer<u32>,
        c_col: &Buffer<u32>,
        c: &Buffer<f32>,
    ) -> Result<()> {
        self.check_row_degree(&a.row_ptr, nrow)?;
        let a_row = self.buf_u32(&a.row_ptr)?;
        let a_col = self.buf_u32(&a.col_idx)?;
        let a_val = self.buf_f32(&a.values)?;
        let b_row = self.buf_u32(&b.row_ptr)?;
        let b_col = self.buf_u32(&b.col_idx)?;
        let b_val = self.buf_f32(&b.values)?;
        let kernel = Kernel::builder()
            .program(&self.program)
            .name("bsr4_spgemm_masked_Bsym")
            .queue(self.queue().clone())
            .global_work_size(nrow * self.config.wg as usize)
            .local_work_size(self.config.wg as usize)
            .arg(nrow as u32)
            .arg(&a_row)
            .arg(&a_col)
            .arg(&a_val)
            .arg(&b_row)
            .arg(&b_col)
            .arg(&b_val)
            .arg(c_row)
            .arg(c_col)
            .arg(c)
            .build()
            .map_err(map_ocl_err)?;
        unsafe {
            kernel.enq().map_err(map_ocl_err)?;
        }
        self.rt.finish()
    }

    /// `C = alpha*A + beta*B` (identical CSR structure for A, B, C).
    pub fn axpby(
        &self,
        nblock: usize,
        alpha: f32,
        a: &Buffer<f32>,
        beta: f32,
        b: &Buffer<f32>,
        c: &Buffer<f32>,
    ) -> Result<()> {
        let total = nblock * BS2;
        let kernel = Kernel::builder()
            .program(&self.program)
            .name("bsr4_axpby")
            .queue(self.queue().clone())
            .global_work_size(total)
            .arg(nblock as u32)
            .arg(alpha)
            .arg(a)
            .arg(beta)
            .arg(b)
            .arg(c)
            .build()
            .map_err(map_ocl_err)?;
        unsafe {
            kernel.enq().map_err(map_ocl_err)?;
        }
        self.rt.finish()
    }

    /// Zero a value buffer.
    pub fn zero(&self, nblock: usize, a: &Buffer<f32>) -> Result<()> {
        let total = nblock * BS2;
        let kernel = Kernel::builder()
            .program(&self.program)
            .name("bsr4_zero")
            .queue(self.queue().clone())
            .global_work_size(total)
            .arg(nblock as u32)
            .arg(a)
            .build()
            .map_err(map_ocl_err)?;
        unsafe {
            kernel.enq().map_err(map_ocl_err)?;
        }
        self.rt.finish()
    }

    /// Generalized McWeeny combination: `Knew = 3*Q - 2*V`.
    pub fn mcweeny(
        &self,
        nblock: usize,
        q: &Buffer<f32>,
        v: &Buffer<f32>,
        knew: &Buffer<f32>,
    ) -> Result<()> {
        let total = nblock * BS2;
        let kernel = Kernel::builder()
            .program(&self.program)
            .name("bsr4_mcweeny")
            .queue(self.queue().clone())
            .global_work_size(total)
            .arg(nblock as u32)
            .arg(q)
            .arg(v)
            .arg(knew)
            .build()
            .map_err(map_ocl_err)?;
        unsafe {
            kernel.enq().map_err(map_ocl_err)?;
        }
        self.rt.finish()
    }

    /// Metric TC2 update. `branch` is the host f64 decision:
    /// 1 → Knew=Q (Tr>Nocc), 0 → Knew=2K−Q (Tr≤Nocc).
    pub fn tc2(
        &self,
        nblock: usize,
        k: &Buffer<f32>,
        q: &Buffer<f32>,
        branch: u32,
        knew: &Buffer<f32>,
    ) -> Result<()> {
        let total = nblock * BS2;
        let kernel = Kernel::builder()
            .program(&self.program)
            .name("bsr4_tc2")
            .queue(self.queue().clone())
            .global_work_size(total)
            .arg(nblock as u32)
            .arg(k)
            .arg(q)
            .arg(branch)
            .arg(knew)
            .build()
            .map_err(map_ocl_err)?;
        unsafe {
            kernel.enq().map_err(map_ocl_err)?;
        }
        self.rt.finish()
    }

    /// Symmetrize a BSR4 matrix in place using a precomputed transpose map.
    pub fn symmetrize(
        &self,
        nblock: usize,
        transpose_block: &Buffer<u32>,
        a: &Buffer<f32>,
    ) -> Result<()> {
        let kernel = Kernel::builder()
            .program(&self.program)
            .name("bsr4_symmetrize")
            .queue(self.queue().clone())
            .global_work_size(nblock)
            .arg(nblock as u32)
            .arg(transpose_block)
            .arg(a)
            .build()
            .map_err(map_ocl_err)?;
        unsafe {
            kernel.enq().map_err(map_ocl_err)?;
        }
        self.rt.finish()
    }

    /// Mulliken charges from `KS`: `q_A = 2 * Tr((KS)_AA)` on physical lanes;
    /// `qpack` is a 2·nrow buffer — q at [0..nrow), q_dum at [nrow..2nrow).
    pub fn mulliken_ks(
        &self,
        nrow: usize,
        diag_block: &Buffer<u32>,
        ks: &Buffer<f32>,
        n_orb: &Buffer<u32>,
        qpack: &Buffer<f32>,
    ) -> Result<()> {
        let kernel = Kernel::builder()
            .program(&self.program)
            .name("bsr4_mulliken_KS")
            .queue(self.queue().clone())
            .global_work_size(nrow)
            .arg(nrow as u32)
            .arg(diag_block)
            .arg(ks)
            .arg(n_orb)
            .arg(qpack)
            .build()
            .map_err(map_ocl_err)?;
        unsafe {
            kernel.enq().map_err(map_ocl_err)?;
        }
        self.rt.finish()
    }

    /// `Tr(KS) = sum_A Tr((KS)_AA)` — partial reduction. Recursively reduce
    /// `partial` until a single float remains; returns that float on host.
    pub fn trace_ks(
        &self,
        nrow: usize,
        diag_block: &Buffer<u32>,
        ks: &Buffer<f32>,
        n_orb: &Buffer<u32>,
    ) -> Result<f32> {
        let reduce_wg = self.config.reduce_wg as usize;
        // Stage 1: per-atom diagonal trace + first reduction.
        let n_groups = div_ceil(nrow, reduce_wg);
        let partial = self.zero_f32(n_groups)?;
        let kernel = Kernel::builder()
            .program(&self.program)
            .name("bsr4_trace_KS_partial")
            .queue(self.queue().clone())
            .global_work_size(n_groups * reduce_wg)
            .local_work_size(reduce_wg)
            .arg(nrow as u32)
            .arg(diag_block)
            .arg(ks)
            .arg(n_orb)
            .arg(&partial)
            .build()
            .map_err(map_ocl_err)?;
        unsafe {
            kernel.enq().map_err(map_ocl_err)?;
        }
        self.rt.finish()?;
        self.reduce_to_one(n_groups, &partial)
    }

    /// `||KSK - K||_F^2` — partial reduction over all block scalars.
    pub fn idempotency_err(
        &self,
        nblock: usize,
        q_ksk: &Buffer<f32>,
        k: &Buffer<f32>,
    ) -> Result<f32> {
        let reduce_wg = self.config.reduce_wg as usize;
        let n = nblock * BS2;
        let n_groups = div_ceil(n, reduce_wg);
        let partial = self.zero_f32(n_groups)?;
        let kernel = Kernel::builder()
            .program(&self.program)
            .name("bsr4_idempotency_partial")
            .queue(self.queue().clone())
            .global_work_size(n_groups * reduce_wg)
            .local_work_size(reduce_wg)
            .arg(nblock as u32)
            .arg(q_ksk)
            .arg(k)
            .arg(&partial)
            .build()
            .map_err(map_ocl_err)?;
        unsafe {
            kernel.enq().map_err(map_ocl_err)?;
        }
        self.rt.finish()?;
        let s2 = self.reduce_to_one(n_groups, &partial)?;
        Ok(s2.sqrt())
    }

    /// Recursive `reduce_sum_f32` until one float remains.
    fn reduce_to_one(&self, mut n: usize, input: &Buffer<f32>) -> Result<f32> {
        let reduce_wg = self.config.reduce_wg as usize;
        let mut current = input.clone();
        while n > 1 {
            let n_groups = div_ceil(n, reduce_wg);
            let out = self.zero_f32(n_groups)?;
            let kernel = Kernel::builder()
                .program(&self.program)
                .name("reduce_sum_f32")
                .queue(self.queue().clone())
                .global_work_size(n_groups * reduce_wg)
                .local_work_size(reduce_wg)
                .arg(n as u32)
                .arg(&current)
                .arg(&out)
                .build()
                .map_err(map_ocl_err)?;
            unsafe {
                kernel.enq().map_err(map_ocl_err)?;
            }
            self.rt.finish()?;
            current = out;
            n = n_groups;
        }
        let mut host = [0.0f32; 1];
        self.read_f32(&current, &mut host)?;
        Ok(host[0])
    }

    // ------------------------------------------------------------------
    // High-level Bsr4Matrix convenience methods
    // ------------------------------------------------------------------

    /// Run generic masked SpGEMM and return the result as a `Bsr4Matrix`
    /// with the given output mask `(c_row, c_col)`.
    pub fn matmul_masked(
        &self,
        a: &Bsr4Matrix,
        b: &Bsr4Matrix,
        c_mask: &(Vec<u32>, Vec<u32>),
    ) -> Result<Bsr4Matrix> {
        let nrow = a.n_atom;
        let nblock = c_mask.1.len();
        let c_row = self.buf_u32(&c_mask.0)?;
        let c_col = self.buf_u32(&c_mask.1)?;
        let c = self.zero_f32(nblock * BS2)?;
        self.spgemm_masked(nrow, a, b, &c_row, &c_col, &c)?;
        let mut values = vec![0.0f32; nblock * BS2];
        self.read_f32(&c, &mut values)?;
        Bsr4Matrix::from_parts(nrow, c_mask.0.clone(), c_mask.1.clone(), values)
    }

    /// Run symmetric-right masked SpGEMM and return the result as a
    /// `Bsr4Matrix`. `b` must be symmetric.
    pub fn matmul_masked_bsym(
        &self,
        a: &Bsr4Matrix,
        b: &Bsr4Matrix,
        c_mask: &(Vec<u32>, Vec<u32>),
    ) -> Result<Bsr4Matrix> {
        let nrow = a.n_atom;
        let nblock = c_mask.1.len();
        let c_row = self.buf_u32(&c_mask.0)?;
        let c_col = self.buf_u32(&c_mask.1)?;
        let c = self.zero_f32(nblock * BS2)?;
        self.spgemm_masked_bsym(nrow, a, b, &c_row, &c_col, &c)?;
        let mut values = vec![0.0f32; nblock * BS2];
        self.read_f32(&c, &mut values)?;
        Bsr4Matrix::from_parts(nrow, c_mask.0.clone(), c_mask.1.clone(), values)
    }

    /// Compute `Q = K·S·K` via two masked products:
    ///   `T = P_MT(K·S)`  (on the T mask)
    ///   `Q = P_MK(T·K)`  (on the K mask)
    /// Returns `(T, Q)`. Both `S` and `K` are symmetric, so both products use
    /// the symmetric-right kernel.
    pub fn ksk(
        &self,
        k: &Bsr4Matrix,
        s: &Bsr4Matrix,
        k_mask: &(Vec<u32>, Vec<u32>),
        t_mask: &(Vec<u32>, Vec<u32>),
    ) -> Result<(Bsr4Matrix, Bsr4Matrix)> {
        let t = self.matmul_masked_bsym(k, s, t_mask)?;
        let q = self.matmul_masked_bsym(&t, k, k_mask)?;
        Ok((t, q))
    }

    /// One generalized McWeeny purification step:
    ///   `Q = K·S·K`, `V = Q·S·K`, `K' = 3Q − 2V`.
    /// `V = K·S·K·S·K` is computed as `(Q·S)·K` using the T mask for the
    /// intermediate `Q·S` and the K mask for the final product.
    pub fn mcweeny_step(
        &self,
        k: &Bsr4Matrix,
        s: &Bsr4Matrix,
        k_mask: &(Vec<u32>, Vec<u32>),
        t_mask: &(Vec<u32>, Vec<u32>),
    ) -> Result<Bsr4Matrix> {
        let (_t_ks, q) = self.ksk(k, s, k_mask, t_mask)?;
        let us = self.matmul_masked_bsym(&q, s, t_mask)?; // U = Q·S
        let v = self.matmul_masked_bsym(&us, k, k_mask)?; // V = U·K = KSKSK
        let nblock = k.nblock();
        let q_buf = self.buf_f32(&q.values)?;
        let v_buf = self.buf_f32(&v.values)?;
        let knew_buf = self.zero_f32(nblock * BS2)?;
        self.mcweeny(nblock, &q_buf, &v_buf, &knew_buf)?;
        let mut values = vec![0.0f32; nblock * BS2];
        self.read_f32(&knew_buf, &mut values)?;
        Bsr4Matrix::from_parts(k.n_atom, k.row_ptr.clone(), k.col_idx.clone(), values)
    }

    /// One metric TC2 purification step:
    ///   `Q = K·S·K`, `n = Tr(KS)`, then `K' = Q` if `n > Nocc` else `2K − Q`.
    /// Returns `(K', n)` where `n` is the current `Tr(KS)`.
    pub fn tc2_step(
        &self,
        k: &Bsr4Matrix,
        s: &Bsr4Matrix,
        nocc: f32,
        k_mask: &(Vec<u32>, Vec<u32>),
        t_mask: &(Vec<u32>, Vec<u32>),
        diag_block: &Buffer<u32>,
        n_orb: &Buffer<u32>,
    ) -> Result<(Bsr4Matrix, f32)> {
        // T = K·S (on T mask); trace uses T's diagonal blocks.
        let t = self.matmul_masked_bsym(k, s, t_mask)?;
        // Tr(KS) = sum_A Tr(T_AA). diag_block indexes into T's structure.
        let n = self.trace_ks(k.n_atom, diag_block, &self.buf_f32(&t.values)?, n_orb)?;
        // Q = T·K (on K mask).
        let q = self.matmul_masked_bsym(&t, k, k_mask)?;
        let nblock = k.nblock();
        let k_buf = self.buf_f32(&k.values)?;
        let q_buf = self.buf_f32(&q.values)?;
        // TC2 branch decided on host from the trace (f32 sum here — this is
        // the legacy host-side path; the production workspace uses f64).
        let branch = (n > nocc) as u32;
        let knew_buf = self.zero_f32(nblock * BS2)?;
        self.tc2(nblock, &k_buf, &q_buf, branch, &knew_buf)?;
        let mut values = vec![0.0f32; nblock * BS2];
        self.read_f32(&knew_buf, &mut values)?;
        Bsr4Matrix::from_parts(k.n_atom, k.row_ptr.clone(), k.col_idx.clone(), values)
            .map(|m| (m, n))
    }

    /// Symmetrize a `Bsr4Matrix` on the GPU and return the result.
    pub fn symmetrize_mat(&self, m: &Bsr4Matrix) -> Result<Bsr4Matrix> {
        let transpose = crate::methods::sparse::bsr4::transpose_block_map(m);
        let tbuf = self.buf_u32(&transpose)?;
        let vals = self.buf_f32(&m.values)?;
        self.symmetrize(m.nblock(), &tbuf, &vals)?;
        let mut out = vec![0.0f32; m.values.len()];
        self.read_f32(&vals, &mut out)?;
        Bsr4Matrix::from_parts(m.n_atom, m.row_ptr.clone(), m.col_idx.clone(), out)
    }

    /// Mulliken charges `q_A = 2·Tr((KS)_AA)` on physical lanes from a `KS`
    /// matrix. Returns `(q_phys, q_dum)` — `q_dum` is the dummy-lane
    /// occupation diagnostic (R14).
    pub fn mulliken(&self, ks: &Bsr4Matrix, atom_n_orb: &[u8]) -> Result<(Vec<f32>, Vec<f32>)> {
        let diag = crate::methods::sparse::bsr4::diag_block_map(ks)?;
        let diag_buf = self.buf_u32(&diag)?;
        let ks_buf = self.buf_f32(&ks.values)?;
        let n_orb_u32: Vec<u32> = atom_n_orb.iter().map(|&n| n as u32).collect();
        let n_orb_buf = self.buf_u32(&n_orb_u32)?;
        let qpack = self.zero_f32(2 * ks.n_atom)?;
        self.mulliken_ks(ks.n_atom, &diag_buf, &ks_buf, &n_orb_buf, &qpack)?;
        let mut packed = vec![0.0f32; 2 * ks.n_atom];
        self.read_f32(&qpack, &mut packed)?;
        Ok((packed[..ks.n_atom].to_vec(), packed[ks.n_atom..].to_vec()))
    }

    // ==================================================================
    // P0 high-level solver pieces (per SparseLargeSystemOpenCL.chat.md)
    // ==================================================================

    /// Frobenius norm of a Bsr4Matrix via GPU reduction.
    /// Uses `bsr4_idempotency_partial` with a zero K buffer (so it computes
    /// sum Q[i]^2 = ||Q||_F^2), then takes sqrt on host.
    pub fn frobenius_norm(&self, m: &Bsr4Matrix) -> Result<f32> {
        let nblock = m.nblock();
        let q_buf = self.buf_f32(&m.values)?;
        let zero = self.zero_f32(m.values.len())?;
        let norm_sq = self.idempotency_err(nblock, &q_buf, &zero)?;
        Ok(norm_sq)
    }

    /// Direct identity residual `||A - I||_F` via the
    /// `bsr4_identity_residual_partial` kernel.  This avoids the
    /// catastrophic cancellation in `||A||² - 2·Tr(A) + N` when A ≈ I.
    pub fn identity_residual(&self, a: &Bsr4Matrix) -> Result<f32> {
        let nblock = a.nblock();
        let a_buf = self.buf_f32(&a.values)?;
        // Build diag_flag: 1 for diagonal blocks, 0 otherwise.
        let diag = crate::methods::sparse::bsr4::diag_block_map(a)?;
        let mut diag_flag = vec![0u32; nblock];
        for &b in &diag {
            diag_flag[b as usize] = 1;
        }
        let diag_flag_buf = self.buf_u32(&diag_flag)?;
        // Partial reduction + recursive reduction.
        let reduce_wg = self.config.reduce_wg as usize;
        let n_groups = div_ceil(nblock * BS2, reduce_wg);
        let partial = self.zero_f32(n_groups)?;
        self.identity_residual_partial_dev(nblock, &diag_flag_buf, &a_buf, &partial)?;
        let s2 = self.reduce_to_one_dev(n_groups, &partial)?;
        Ok(s2.sqrt())
    }

    /// Newton-Schulz / Hotelling iteration for sparse approximate inverse:
    ///
    ///   Z_{n+1} = 2 Z_n - Z_n S Z_n
    ///
    /// with Z₀ = α·I, α = 1/||S||_∞.
    ///
    /// Uses M_K for Z storage and M_T = M_K ∘ M_HS for the intermediate
    /// T = Z·S.  Monitors R_Z = ||I - ZS||_F / sqrt(N_orb).
    ///
    /// Stops when R_Z < tol or when improvement stalls (R_Z^{n+1} > 0.9 R_Z^n
    /// for `stall` consecutive iterations).
    ///
    /// Returns (Z, final_R_Z, iterations).
    pub fn newton_schulz_inverse(
        &self,
        s: &Bsr4Matrix,
        k_mask: &(Vec<u32>, Vec<u32>),
        t_mask: &(Vec<u32>, Vec<u32>),
        max_iter: usize,
        tol: f32,
        stall: usize,
    ) -> Result<(Bsr4Matrix, f32, usize)> {
        let n_atom = s.n_atom;
        let n_orb = (n_atom * BS) as f32;

        // Z₀ = α·I on M_K, α = 1/||S||_∞.
        let s_inf = crate::methods::sparse::bsr4::inf_norm(s);
        let alpha = 1.0 / s_inf.max(1e-30);
        let mut z = crate::methods::sparse::bsr4::build_identity(n_atom, k_mask)?;
        for v in z.values.iter_mut() {
            *v *= alpha;
        }

        let mut prev_rz = f32::INFINITY;
        let mut stall_count = 0;
        let mut iter_done = 0;

        for iter in 0..max_iter {
            iter_done = iter + 1;
            // T = Z·S  (on M_T, S symmetric → Bsym)
            let t = self.matmul_masked_bsym(&z, s, t_mask)?;

            // R_Z = ||I - T||_F / sqrt(N_orb) — direct identity residual,
            // avoids catastrophic cancellation in ||T||² - 2·Tr(T) + N when
            // T ≈ I (which falsely rounds to zero in f32).
            let rz = self.identity_residual(&t)? / n_orb.sqrt();

            if algebra_verbose() {
                println!("  Newton-Schulz iter {iter}: R_Z = {rz:e}");
            }

            if rz < tol {
                return Ok((z, rz, iter_done));
            }
            if iter > 0 && rz > 0.9 * prev_rz {
                stall_count += 1;
                if stall_count >= stall {
                    println!("  Newton-Schulz stalled after {iter_done} iters, R_Z = {rz:e}");
                    return Err(DftbError::InvalidInput(format!(
                        "Newton-Schulz did not converge: stalled after {iter_done} iters, R_Z={rz:e} (tol={tol:e})"
                    )));
                }
            } else {
                stall_count = 0;
            }
            prev_rz = rz;

            // Q = T·Z  (on M_K, Z symmetric → Bsym)
            let q = self.matmul_masked_bsym(&t, &z, k_mask)?;

            // Z_new = 2*Z - Q  (axpby: alpha=2, beta=-1)
            let nblock = z.nblock();
            let z_buf = self.buf_f32(&z.values)?;
            let q_buf = self.buf_f32(&q.values)?;
            let znew_buf = self.zero_f32(nblock * BS2)?;
            self.axpby(nblock, 2.0, &z_buf, -1.0, &q_buf, &znew_buf)?;
            let mut znew_vals = vec![0.0f32; nblock * BS2];
            self.read_f32(&znew_buf, &mut znew_vals)?;
            z = Bsr4Matrix::from_parts(n_atom, k_mask.0.clone(), k_mask.1.clone(), znew_vals)?;
            z = self.symmetrize_mat(&z)?;
        }

        // Final residual — direct identity residual, no cancellation.
        let t = self.matmul_masked_bsym(&z, s, t_mask)?;
        let rz = self.identity_residual(&t)? / n_orb.sqrt();
        Err(DftbError::InvalidInput(format!(
            "Newton-Schulz did not converge: exhausted {max_iter} iters, final R_Z={rz:e} (tol={tol:e})"
        )))
    }

    /// Build the Hamiltonian-derived initial density kernel:
    ///
    ///   K₀ = (εmax·Z - Z·H·Z) / (εmax - εmin)
    ///
    /// where Z ≈ S⁻¹.  Uses:
    ///   B = Z·H   (on M_T, generic SpGEMM — Z symmetric, H symmetric, but
    ///              Z·H is NOT symmetric)
    ///   A = B·Z   (on M_K, Bsym — Z is symmetric right operand)
    ///   K₀ = (emax·Z - A) / Δε   (elementwise axpby)
    ///
    /// Returns K₀ on M_K.
    pub fn build_k0(
        &self,
        h: &Bsr4Matrix,
        s: &Bsr4Matrix,
        z: &Bsr4Matrix,
        k_mask: &(Vec<u32>, Vec<u32>),
        t_mask: &(Vec<u32>, Vec<u32>),
        emin: f32,
        emax: f32,
    ) -> Result<Bsr4Matrix> {
        let delta = (emax - emin).max(1e-12);
        let alpha_k = emax / delta;
        let beta_k = -1.0 / delta;

        // B = Z·H  (on M_T, generic — Z·H not symmetric)
        let b = self.matmul_masked(z, h, t_mask)?;

        // A = B·Z  (on M_K, Bsym — Z symmetric)
        let a = self.matmul_masked_bsym(&b, z, k_mask)?;

        // K₀ = alpha_k * Z - beta_k_abs * A  (axpby with beta = beta_k)
        let nblock = z.nblock();
        let z_buf = self.buf_f32(&z.values)?;
        let a_buf = self.buf_f32(&a.values)?;
        let k0_buf = self.zero_f32(nblock * BS2)?;
        self.axpby(nblock, alpha_k, &z_buf, beta_k, &a_buf, &k0_buf)?;
        let mut k0_vals = vec![0.0f32; nblock * BS2];
        self.read_f32(&k0_buf, &mut k0_vals)?;
        let mut k0 = Bsr4Matrix::from_parts(z.n_atom, k_mask.0.clone(), k_mask.1.clone(), k0_vals)?;
        k0 = self.symmetrize_mat(&k0)?;
        Ok(k0)
    }

    /// Compute spectral bounds (emin, emax) of B = Z·H via Gershgorin at the
    /// orbital level, with `padding` fractional widening.
    ///
    /// Returns bounds suitable for K₀ construction. Conservative is safe;
    /// too-tight bounds can push K₀S eigenvalues outside [0,1].
    pub fn spectral_bounds(
        &self,
        h: &Bsr4Matrix,
        z: &Bsr4Matrix,
        t_mask: &(Vec<u32>, Vec<u32>),
        padding: f32,
    ) -> Result<(f32, f32)> {
        let b = self.matmul_masked(z, h, t_mask)?;
        let (mut emin, mut emax) = crate::methods::sparse::bsr4::gershgorin_bounds(&b)?;
        let span = (emax - emin).abs() * padding;
        emin -= span;
        emax += span;
        Ok((emin, emax))
    }

    /// Hamiltonian commutator residual:
    ///
    ///   R_H = ||H·K·S - S·K·H||_F
    ///
    /// For the exact ground-state projector, HKS = SKH, so R_H → 0.
    /// This catches the case where K is idempotent but projects onto the
    /// wrong subspace.
    ///
    /// Uses full-mask-compatible logic: all products on the same mask.
    /// For multi-mask, all products use `mask` (which must be large enough
    /// to contain the support of all intermediates — use full mask for now).
    pub fn hamiltonian_residual(
        &self,
        h: &Bsr4Matrix,
        k: &Bsr4Matrix,
        s: &Bsr4Matrix,
        mask: &(Vec<u32>, Vec<u32>),
    ) -> Result<f32> {
        // KS = K·S  (Bsym, S symmetric)
        let ks = self.matmul_masked_bsym(k, s, mask)?;
        // HKS = H·KS  (generic — KS not symmetric)
        let hks = self.matmul_masked(h, &ks, mask)?;

        // SK = S·K  (Bsym, K symmetric)
        let sk = self.matmul_masked_bsym(s, k, mask)?;
        // SKH = SK·H  (Bsym, H symmetric)
        let skh = self.matmul_masked_bsym(&sk, h, mask)?;

        // R_H = ||HKS - SKH||_F
        // Use axpby to compute diff = HKS - SKH, then frobenius_norm.
        let nblock = hks.nblock();
        let hks_buf = self.buf_f32(&hks.values)?;
        let skh_buf = self.buf_f32(&skh.values)?;
        let diff_buf = self.zero_f32(nblock * BS2)?;
        self.axpby(nblock, 1.0, &hks_buf, -1.0, &skh_buf, &diff_buf)?;
        let mut diff_vals = vec![0.0f32; nblock * BS2];
        self.read_f32(&diff_buf, &mut diff_vals)?;
        let diff = Bsr4Matrix::from_parts(
            hks.n_atom,
            hks.row_ptr.clone(),
            hks.col_idx.clone(),
            diff_vals,
        )?;
        self.frobenius_norm(&diff)
    }

    /// Full TC2 purification loop from a starting K₀:
    ///
    ///   repeat:
    ///     KS = K·S, Q = KS·K, n = Tr(KS)
    ///     K = Q if n > Nocc else 2K-Q
    ///     symmetrize, monitor
    ///
    /// Stops when ||KSK-K||_F < tol or max_iter reached.
    /// Returns (K_final, final_R_I, final_Tr, iterations).
    pub fn tc2_purify(
        &self,
        k0: &Bsr4Matrix,
        s: &Bsr4Matrix,
        nocc: f32,
        k_mask: &(Vec<u32>, Vec<u32>),
        t_mask: &(Vec<u32>, Vec<u32>),
        n_orb: &[u8],
        max_iter: usize,
        tol: f32,
    ) -> Result<(Bsr4Matrix, f32, f32, usize, Vec<(usize, f32, f32)>)> {
        let diag_dummy = crate::methods::sparse::bsr4::Bsr4Matrix::from_structure(
            k0.n_atom,
            t_mask.0.clone(),
            t_mask.1.clone(),
        )?;
        let diag = crate::methods::sparse::bsr4::diag_block_map(&diag_dummy)?;
        let diag_buf = self.buf_u32(&diag)?;
        let n_orb_u32: Vec<u32> = n_orb.iter().map(|&n| n as u32).collect();
        let n_orb_buf = self.buf_u32(&n_orb_u32)?;

        let mut k = k0.clone();
        let mut r_i = f32::INFINITY;
        let mut tr = 0.0f32;
        let mut history: Vec<(usize, f32, f32)> = Vec::new();

        // Track best iteration to guard against TC2 divergence.
        // TC2 can converge to a minimum R_I then diverge (especially in f32
        // when the tolerance is below the achievable precision).
        let mut best_k = k.clone();
        let mut best_r_i = f32::INFINITY;
        let mut best_tr = 0.0f32;
        let mut best_iter = 0usize;

        for iter in 0..max_iter {
            // Q = K·S·K  (on K mask)
            let (_t, q) = self.ksk(&k, s, k_mask, t_mask)?;
            // R_I = ||KSK - K||_F
            let q_buf = self.buf_f32(&q.values)?;
            let k_buf = self.buf_f32(&k.values)?;
            r_i = self.idempotency_err(k.nblock(), &q_buf, &k_buf)?;

            // Tr(KS) via T = K·S
            let t = self.matmul_masked_bsym(&k, s, t_mask)?;
            let t_buf = self.buf_f32(&t.values)?;
            tr = self.trace_ks(k.n_atom, &diag_buf, &t_buf, &n_orb_buf)?;

            if algebra_verbose() {
                println!("  TC2 iter {iter}: R_I={r_i:e}  Tr(KS)={tr:.6}  (Nocc={nocc})");
            }
            history.push((iter, r_i, tr));

            // Track best (minimum R_I) iteration
            if r_i < best_r_i {
                best_r_i = r_i;
                best_k = k.clone();
                best_tr = tr;
                best_iter = iter;
            }

            if r_i < tol {
                if (tr as f64 - nocc as f64).abs() <= tc2_trace_tol(nocc as f64) {
                    return Ok((k, r_i, tr, iter + 1, history));
                }
                if algebra_verbose() {
                    println!(
                        "  TC2 R_I={r_i:e} < tol but Tr(KS)={tr:.6} != Nocc={nocc} (wrong-rank projector not accepted)"
                    );
                }
            }

            // Divergence detection: if R_I has grown by >10x from the best,
            // TC2 is diverging. Return the best K found.
            if r_i > best_r_i * 10.0 && best_r_i < f32::INFINITY {
                println!(
                    "  TC2 diverging at iter {iter}: R_I={r_i:e} > 10×best={best_r_i:e}, returning best (iter {best_iter})"
                );
                return Err(DftbError::InvalidInput(format!(
                    "TC2 purification did not converge: diverged at iter {iter}, best R_I={best_r_i:e} at iter {best_iter} (tol={tol:e}, max_iter={max_iter})"
                )));
            }

            let (knew, _) = self.tc2_step(&k, s, nocc, k_mask, t_mask, &diag_buf, &n_orb_buf)?;
            k = self.symmetrize_mat(&knew)?;
        }

        // Exhausted iterations without converging.
        if best_r_i < r_i {
            println!("  TC2 exhausted {max_iter} iters, best R_I={best_r_i:e} at iter {best_iter}");
            Err(DftbError::InvalidInput(format!(
                "TC2 purification did not converge: exhausted {max_iter} iters, best R_I={best_r_i:e} at iter {best_iter} (tol={tol:e})"
            )))
        } else {
            Err(DftbError::InvalidInput(format!(
                "TC2 purification did not converge: exhausted {max_iter} iters, final R_I={r_i:e} (tol={tol:e})"
            )))
        }
    }
}

/// Compare a GPU-produced `Bsr4Matrix` against a dense reference (already
/// expanded) and return the max absolute elementwise difference.
///
/// **P0 firewall (manifest v3 §4.1):** This calls `to_dense()` and is
/// **reference/test-only**. When the `sparse_firewall` feature is enabled,
/// this function panics.
pub fn compare_to_dense(gpu: &Bsr4Matrix, dense_ref: &[f32]) -> f32 {
    #[cfg(feature = "sparse_firewall")]
    {
        panic!(
            "P0 SPARSE FIREWALL: compare_to_dense() called from production sparse path. \
                This calls to_dense() which allocates an O(Norb²) dense matrix. \
                Disable the `sparse_firewall` feature for test/reference use."
        );
    }
    #[cfg(not(feature = "sparse_firewall"))]
    {
        let dense_gpu = gpu.to_dense();
        dense_max_abs_diff(&dense_gpu, dense_ref)
    }
}

fn div_ceil(a: usize, b: usize) -> usize {
    (a + b - 1) / b
}

// Re-export BS/BS2 for convenience.
pub use crate::methods::sparse::bsr4::{BS as PUB_BS, BS2 as PUB_BS2};

// ============================================================================
// Device-resident BSR4 structures (P0-D: GPU residency)
//
// These structures keep CSR structure and values on the GPU for the entire
// purification loop, eliminating the per-operation host→GPU→host round-trips
// that dominate the current wrapper. See GPU_Optimization.chat.md §17–§19,
// §31.6.
// ============================================================================

/// Immutable BSR4 CSR structure on the GPU: row pointers, column indices,
/// diagonal block map, and transpose block map. Uploaded once and shared
/// by all matrices with the same sparsity pattern.
pub struct GpuBsrStructure {
    pub n_atom: usize,
    pub nblock: usize,
    /// Max blocks in any row — the SpGEMM kernels cache the LEFT row in
    /// local mem (MAX_LEFT_BLOCKS); only left operands are degree-checked.
    pub max_deg: u32,
    row_ptr: Buffer<u32>,
    col_idx: Buffer<u32>,
    diag_block: Buffer<u32>,
    diag_flag: Buffer<u32>,
    transpose_block: Buffer<u32>,
}

impl GpuBsrStructure {
    /// Public accessor for the transpose-block map (needed by `symmetrize_dev`).
    pub fn transpose_block(&self) -> &Buffer<u32> {
        &self.transpose_block
    }
    /// Public accessor for the diagonal-block map (needed by `trace_ks_*`).
    pub fn diag_block(&self) -> &Buffer<u32> {
        &self.diag_block
    }
    /// Public accessor for the row pointer buffer.
    pub fn row_ptr(&self) -> &Buffer<u32> {
        &self.row_ptr
    }
    /// Public accessor for the column index buffer.
    pub fn col_idx(&self) -> &Buffer<u32> {
        &self.col_idx
    }
    /// Public accessor for the diagonal-block flag buffer (1 per block).
    pub fn diag_flag(&self) -> &Buffer<u32> {
        &self.diag_flag
    }

    /// Build a device-resident structure from a host CSR mask `(row_ptr,
    /// col_idx)`. Computes `diag_block_map` and `transpose_block_map` on the
    /// host, then uploads all four arrays once.
    pub fn new(gpu: &SparseBsr4Gpu, n_atom: usize, mask: &(Vec<u32>, Vec<u32>)) -> Result<Self> {
        // Store max row degree — checked only when the structure is used as
        // the LEFT operand of a row-caching SpGEMM (see check_row_degree at
        // the *_dev entry points). Output/product masks can legitimately be
        // wider than MAX_LEFT_BLOCKS.
        let max_deg = (0..n_atom)
            .map(|i| mask.0[i + 1] - mask.0[i])
            .max()
            .unwrap_or(0);
        let nblock = mask.1.len();
        let row_ptr = gpu.buf_u32(&mask.0)?;
        let col_idx = gpu.buf_u32(&mask.1)?;
        // Compute diag and transpose maps on host (they are structural and
        // never change during purification).
        let dummy = Bsr4Matrix::from_structure(n_atom, mask.0.clone(), mask.1.clone())?;
        let diag = crate::methods::sparse::bsr4::diag_block_map(&dummy)?;
        let transpose = crate::methods::sparse::bsr4::transpose_block_map(&dummy);
        let mut diag_flag = vec![0u32; nblock];
        for &b in &diag {
            diag_flag[b as usize] = 1;
        }
        let diag_block = gpu.buf_u32(&diag)?;
        let diag_flag = gpu.buf_u32(&diag_flag)?;
        let transpose_block = gpu.buf_u32(&transpose)?;
        Ok(Self {
            n_atom,
            nblock,
            max_deg,
            row_ptr,
            col_idx,
            diag_block,
            diag_flag,
            transpose_block,
        })
    }

    pub fn n_atom(&self) -> usize {
        self.n_atom
    }
    pub fn nblock(&self) -> usize {
        self.nblock
    }

    /// Read `row_ptr` back to host (blocking). Used for one-time setup.
    pub fn row_ptr_host(&self, gpu: &SparseBsr4Gpu) -> Result<Vec<u32>> {
        let mut out = vec![0u32; self.n_atom + 1];
        gpu.read_u32(&self.row_ptr, &mut out)?;
        Ok(out)
    }

    /// Read `col_idx` back to host (blocking). Used for one-time setup.
    pub fn col_idx_host(&self, gpu: &SparseBsr4Gpu) -> Result<Vec<u32>> {
        let mut out = vec![0u32; self.nblock];
        gpu.read_u32(&self.col_idx, &mut out)?;
        Ok(out)
    }
}

/// A device-resident BSR4 matrix: a reference to an immutable `GpuBsrStructure`
/// plus a device values buffer. The structure is shared (via `Arc`); only the
/// values differ between matrices with the same mask.
pub struct GpuBsrMatrix {
    pub struct_: Arc<GpuBsrStructure>,
    pub values: Buffer<f32>,
}

/// Device-resident symbolic SpGEMM plan (P4, manifest v3 §4.6).
/// Uploaded once for a frozen mask triple and reused across launches.
pub struct SpgemmPlanGpu {
    pub plan_ptr: Buffer<u32>,
    pub plan_a_idx: Buffer<u32>,
    pub plan_b_idx: Buffer<u32>,
}

impl GpuBsrMatrix {
    /// Create a device-resident matrix from a host `Bsr4Matrix`, uploading
    /// values once. The structure is built (or reused) from the matrix's CSR
    /// mask.
    pub fn from_host(gpu: &SparseBsr4Gpu, m: &Bsr4Matrix) -> Result<Self> {
        let structure =
            GpuBsrStructure::new(gpu, m.n_atom, &(m.row_ptr.clone(), m.col_idx.clone()))?;
        let values = gpu.buf_f32(&m.values)?;
        Ok(Self {
            struct_: Arc::new(structure),
            values,
        })
    }

    /// Create a zero-filled device-resident matrix on a given structure.
    pub fn zero(gpu: &SparseBsr4Gpu, struct_: &Arc<GpuBsrStructure>) -> Result<Self> {
        let values = gpu.zero_f32(struct_.nblock * BS2)?;
        Ok(Self {
            struct_: struct_.clone(),
            values,
        })
    }

    /// Upload values from a host slice into an existing device buffer
    /// (overwrites). The slice length must match `nblock * BS2`.
    pub fn upload_values(&self, gpu: &SparseBsr4Gpu, host: &[f32]) -> Result<()> {
        if host.len() != self.struct_.nblock * BS2 {
            return Err(DftbError::InvalidInput(format!(
                "upload_values: len {} != nblock {} * BS2 {}",
                host.len(),
                self.struct_.nblock,
                BS2
            )));
        }
        gpu.write_f32(&self.values, host)
    }

    /// Read values back to host (blocking). Use sparingly — only for
    /// diagnostics or final output.
    pub fn read_values(&self, gpu: &SparseBsr4Gpu) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; self.struct_.nblock * BS2];
        gpu.read_f32(&self.values, &mut out)?;
        Ok(out)
    }

    /// Convert back to a host `Bsr4Matrix` (blocking readback).
    pub fn to_host(&self, gpu: &SparseBsr4Gpu) -> Result<Bsr4Matrix> {
        let values = self.read_values(gpu)?;
        // Reconstruct row_ptr and col_idx from the structure. We need to read
        // them back from the device.
        let mut row_ptr = vec![0u32; self.struct_.n_atom + 1];
        gpu.read_u32(&self.struct_.row_ptr, &mut row_ptr)?;
        let mut col_idx = vec![0u32; self.struct_.nblock];
        gpu.read_u32(&self.struct_.col_idx, &mut col_idx)?;
        Bsr4Matrix::from_parts(self.struct_.n_atom, row_ptr, col_idx, values)
    }
}

// ============================================================================
// Device-resident kernel launches (no host transfer, no allocation, no
// Kernel::builder() per call). These use the cached kernel handles and
// `set_arg` to swap buffers.
// ============================================================================

impl SparseBsr4Gpu {
    /// Write an f32 buffer (non-blocking unless the queue is flushed).
    pub fn write_f32(&self, buf: &Buffer<f32>, data: &[f32]) -> Result<()> {
        buf.write(data).enq().map_err(map_ocl_err)
    }

    /// Tiled n-body V = γ·dq on device (sparse_gamma.cl::gamma_matvec).
    /// `xyzu` = 4·n_atom f32 (x,y,z Å, w = Hubbard u Ha); `dq`,`v` = n_atom.
    /// Each work-item owns one target atom and gathers over GWG-sized
    /// __local tiles — no atomics, no dense γ matrix.
    pub fn gamma_v_dev(
        &self,
        n_atom: usize,
        xyzu: &Buffer<f32>,
        dq: &Buffer<f32>,
        v: &Buffer<f32>,
        batch: usize,
    ) -> Result<()> {
        let k = &self.k_gamma_v;
        k.set_arg(0, n_atom as u32).map_err(map_ocl_err)?;
        k.set_arg(1, xyzu).map_err(map_ocl_err)?;
        k.set_arg(2, dq).map_err(map_ocl_err)?;
        k.set_arg(3, v).map_err(map_ocl_err)?;
        // F1: dim1 = replica slot (JobId); batch=1 ≡ the scalar path.
        let gws = n_atom.div_ceil(GAMMA_WG as usize) * GAMMA_WG as usize;
        unsafe {
            k.cmd()
                .global_work_size(ocl::SpatialDims::Two(gws, batch))
                .local_work_size(ocl::SpatialDims::Two(GAMMA_WG as usize, 1))
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Tiled n-body SCC double-counting force (sparse_gamma.cl::gamma_force):
    /// `f[i] = −dq_i·Σ_j γ′_ij·dq_j·r̂_ij` in Ha/Å — replaces the CPU
    /// `scc_double_counting_force` O(N²) loop. `f` = 4·n_atom f32 (xyz used).
    pub fn gamma_f_dev(
        &self,
        n_atom: usize,
        xyzu: &Buffer<f32>,
        dq: &Buffer<f32>,
        f: &Buffer<f32>,
        batch: usize,
    ) -> Result<()> {
        let k = &self.k_gamma_f;
        k.set_arg(0, n_atom as u32).map_err(map_ocl_err)?;
        k.set_arg(1, xyzu).map_err(map_ocl_err)?;
        k.set_arg(2, dq).map_err(map_ocl_err)?;
        k.set_arg(3, f).map_err(map_ocl_err)?;
        // F1: dim1 = replica slot (JobId); batch=1 ≡ the scalar path.
        let gws = n_atom.div_ceil(GAMMA_WG as usize) * GAMMA_WG as usize;
        unsafe {
            k.cmd()
                .global_work_size(ocl::SpatialDims::Two(gws, batch))
                .local_work_size(ocl::SpatialDims::Two(GAMMA_WG as usize, 1))
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // R17 pair physics (sparse_hs.cl). All launches are enqueue-only —
    // no finish(), no allocation. Buffer args are f32/i32/u32 views into
    // the kernel's float4/int4/int2 pointers (layout documented in the .cl).
    // ------------------------------------------------------------------

    /// Diagonal H/S blocks: onsite (physical lanes), E_DUMMY on padded H
    /// lanes, identity on S. `h`/`s` must be pre-zeroed (bsr4_zero).
    pub fn hs_diag_dev(
        &self,
        n_atom: usize,
        hs_diag: &Buffer<u32>,
        n_orb: &Buffer<u32>,
        onsite: &Buffer<f32>,
        h: &Buffer<f32>,
        s: &Buffer<f32>,
        sblk: u32,
        batch: usize,
    ) -> Result<()> {
        let k = &self.k_hs_diag;
        k.set_arg(0, n_atom as u32).map_err(map_ocl_err)?;
        k.set_arg(1, hs_diag).map_err(map_ocl_err)?;
        k.set_arg(2, n_orb).map_err(map_ocl_err)?;
        k.set_arg(3, onsite).map_err(map_ocl_err)?;
        k.set_arg(4, h).map_err(map_ocl_err)?;
        k.set_arg(5, s).map_err(map_ocl_err)?;
        k.set_arg(6, sblk).map_err(map_ocl_err)?;
        unsafe {
            k.cmd()
                .global_work_size(ocl::SpatialDims::Two(n_atom, batch))
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Off-diagonal H0/S pair assembly over M_HS pairs (one work-item per
    /// pair, writes both BSR orientations). `pairs` = int4 {i,j,bij,bji};
    /// `taper` = (r0_ang, w_ang, enabled, 0).
    pub fn hs_assemble_dev(
        &self,
        npairs: usize,
        pairs: &Buffer<i32>,
        xyzu: &Buffer<f32>,
        species: &Buffer<u32>,
        n_orb: &Buffer<u32>,
        nsp: u32,
        sk_meta: &Buffer<i32>,
        sk_parm: &Buffer<f32>,
        sk_ctrl: &Buffer<f32>,
        max_ctrl: u32,
        taper: [f32; 4],
        h: &Buffer<f32>,
        s: &Buffer<f32>,
        n_atom: u32,
        sblk: u32,
        batch: usize,
    ) -> Result<()> {
        let k = &self.k_hs_assemble;
        k.set_arg(0, npairs as u32).map_err(map_ocl_err)?;
        k.set_arg(1, pairs).map_err(map_ocl_err)?;
        k.set_arg(2, xyzu).map_err(map_ocl_err)?;
        k.set_arg(3, species).map_err(map_ocl_err)?;
        k.set_arg(4, n_orb).map_err(map_ocl_err)?;
        k.set_arg(5, nsp).map_err(map_ocl_err)?;
        k.set_arg(6, sk_meta).map_err(map_ocl_err)?;
        k.set_arg(7, sk_parm).map_err(map_ocl_err)?;
        k.set_arg(8, sk_ctrl).map_err(map_ocl_err)?;
        k.set_arg(9, max_ctrl).map_err(map_ocl_err)?;
        k.set_arg(10, Float4::new(taper[0], taper[1], taper[2], taper[3]))
            .map_err(map_ocl_err)?;
        k.set_arg(11, h).map_err(map_ocl_err)?;
        k.set_arg(12, s).map_err(map_ocl_err)?;
        k.set_arg(13, n_atom).map_err(map_ocl_err)?;
        k.set_arg(14, sblk).map_err(map_ocl_err)?;
        unsafe {
            k.cmd()
                .global_work_size(ocl::SpatialDims::Two(npairs, batch))
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Analytic pair-force contraction: pf[2p] = non_scc force-on-i
    /// (Ha/Å), pf[2p+1] = scc_shift force-on-i. `pairs_k` = M_K block of
    /// (i,j) or −1; `v_atom` = device V[N] shifts; `k`/`w` = device
    /// values on M_K / M_HS.
    pub fn hs_contract_dev(
        &self,
        npairs: usize,
        n_atom: usize,
        pairs: &Buffer<i32>,
        pairs_k: &Buffer<i32>,
        xyzu: &Buffer<f32>,
        species: &Buffer<u32>,
        n_orb: &Buffer<u32>,
        nsp: u32,
        sk_meta: &Buffer<i32>,
        sk_parm: &Buffer<f32>,
        sk_ctrl: &Buffer<f32>,
        max_ctrl: u32,
        taper: [f32; 4],
        k_vals: &Buffer<f32>,
        w_vals: &Buffer<f32>,
        v_atom: &Buffer<f32>,
        pf: &Buffer<f32>,
        batch: usize,
        k_str: u32,
        w_str: u32,
    ) -> Result<()> {
        let k = &self.k_hs_contract;
        k.set_arg(0, npairs as u32).map_err(map_ocl_err)?;
        k.set_arg(1, pairs).map_err(map_ocl_err)?;
        k.set_arg(2, pairs_k).map_err(map_ocl_err)?;
        k.set_arg(3, xyzu).map_err(map_ocl_err)?;
        k.set_arg(4, species).map_err(map_ocl_err)?;
        k.set_arg(5, n_orb).map_err(map_ocl_err)?;
        k.set_arg(6, nsp).map_err(map_ocl_err)?;
        k.set_arg(7, sk_meta).map_err(map_ocl_err)?;
        k.set_arg(8, sk_parm).map_err(map_ocl_err)?;
        k.set_arg(9, sk_ctrl).map_err(map_ocl_err)?;
        k.set_arg(10, max_ctrl).map_err(map_ocl_err)?;
        k.set_arg(11, Float4::new(taper[0], taper[1], taper[2], taper[3]))
            .map_err(map_ocl_err)?;
        k.set_arg(12, k_vals).map_err(map_ocl_err)?;
        k.set_arg(13, w_vals).map_err(map_ocl_err)?;
        k.set_arg(14, v_atom).map_err(map_ocl_err)?;
        k.set_arg(15, pf).map_err(map_ocl_err)?;
        k.set_arg(16, n_atom as u32).map_err(map_ocl_err)?;
        k.set_arg(17, k_str).map_err(map_ocl_err)?;
        k.set_arg(18, w_str).map_err(map_ocl_err)?;
        // F1: dim1 = replica slot; batch=1 ≡ the scalar path.
        unsafe {
            k.cmd()
                .global_work_size(ocl::SpatialDims::Two(npairs, batch))
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Repulsive energy+force per pair (packed records from
    /// `pack_repulsive_gpu`). pf_rep[p] = (F_i xyz Ha/Å, E_pair Ha);
    /// pe_rep[p] = E_pair for the host f64 sum.
    pub fn rep_eval_dev(
        &self,
        nrep: usize,
        n_atom: usize,
        rpairs: &Buffer<i32>,
        xyzu: &Buffer<f32>,
        species: &Buffer<u32>,
        nsp: u32,
        rep_off: &Buffer<i32>,
        rep_max_int: u32,
        rep_data: &Buffer<f32>,
        pf_rep: &Buffer<f32>,
        pe_rep: &Buffer<f32>,
        batch: usize,
    ) -> Result<()> {
        let k = &self.k_rep_eval;
        k.set_arg(0, nrep as u32).map_err(map_ocl_err)?;
        k.set_arg(1, rpairs).map_err(map_ocl_err)?;
        k.set_arg(2, xyzu).map_err(map_ocl_err)?;
        k.set_arg(3, species).map_err(map_ocl_err)?;
        k.set_arg(4, nsp).map_err(map_ocl_err)?;
        k.set_arg(5, rep_off).map_err(map_ocl_err)?;
        k.set_arg(6, rep_max_int).map_err(map_ocl_err)?;
        k.set_arg(7, rep_data).map_err(map_ocl_err)?;
        k.set_arg(8, pf_rep).map_err(map_ocl_err)?;
        k.set_arg(9, pe_rep).map_err(map_ocl_err)?;
        k.set_arg(10, n_atom as u32).map_err(map_ocl_err)?;
        // F1: dim1 = replica slot; batch=1 ≡ the scalar path.
        unsafe {
            k.cmd()
                .global_work_size(ocl::SpatialDims::Two(nrep.max(1), batch))
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Per-atom gather: each work-item owns one atom, sums its incident
    /// pair forces (± sign from the packed (p<<1)|is_j list), writes the
    /// five component buffers exactly once. `gf` = device γ′ force.
    pub fn force_gather_dev(
        &self,
        n_atom: usize,
        fp_ptr: &Buffer<u32>,
        fp_list: &Buffer<i32>,
        pf: &Buffer<f32>,
        rp_ptr: &Buffer<u32>,
        rp_list: &Buffer<i32>,
        pf_rep: &Buffer<f32>,
        gf: &Buffer<f32>,
        f_nscc: &Buffer<f32>,
        f_shift: &Buffer<f32>,
        f_rep: &Buffer<f32>,
        f_dc: &Buffer<f32>,
        f_tot: &Buffer<f32>,
        npairs: usize,
        nrep: usize,
        batch: usize,
    ) -> Result<()> {
        let k = &self.k_force_gather;
        k.set_arg(0, n_atom as u32).map_err(map_ocl_err)?;
        k.set_arg(1, fp_ptr).map_err(map_ocl_err)?;
        k.set_arg(2, fp_list).map_err(map_ocl_err)?;
        k.set_arg(3, pf).map_err(map_ocl_err)?;
        k.set_arg(4, rp_ptr).map_err(map_ocl_err)?;
        k.set_arg(5, rp_list).map_err(map_ocl_err)?;
        k.set_arg(6, pf_rep).map_err(map_ocl_err)?;
        k.set_arg(7, gf).map_err(map_ocl_err)?;
        k.set_arg(8, f_nscc).map_err(map_ocl_err)?;
        k.set_arg(9, f_shift).map_err(map_ocl_err)?;
        k.set_arg(10, f_rep).map_err(map_ocl_err)?;
        k.set_arg(11, f_dc).map_err(map_ocl_err)?;
        k.set_arg(12, f_tot).map_err(map_ocl_err)?;
        k.set_arg(13, npairs as u32).map_err(map_ocl_err)?;
        k.set_arg(14, nrep as u32).map_err(map_ocl_err)?;
        // F1: dim1 = replica slot; batch=1 ≡ the scalar path.
        unsafe {
            k.cmd()
                .global_work_size(ocl::SpatialDims::Two(n_atom, batch))
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Dummy-orbital occupation diagnostic: per-atom Σ|2·K_dd| over padded
    /// lanes of the diagonal K block → `partial` (host f64 reduces).
    pub fn hs_kdummy_dev(
        &self,
        n_atom: usize,
        k_diag: &Buffer<u32>,
        k_vals: &Buffer<f32>,
        n_orb: &Buffer<u32>,
        partial: &Buffer<f32>,
    ) -> Result<()> {
        let k = &self.k_hs_kdummy;
        k.set_arg(0, n_atom as u32).map_err(map_ocl_err)?;
        k.set_arg(1, k_diag).map_err(map_ocl_err)?;
        k.set_arg(2, k_vals).map_err(map_ocl_err)?;
        k.set_arg(3, n_orb).map_err(map_ocl_err)?;
        k.set_arg(4, partial).map_err(map_ocl_err)?;
        unsafe {
            k.cmd()
                .global_work_size(n_atom)
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Device-side ||A||_inf into caller-owned buffers (persistent —
    /// `inf_norm_dev` allocates; this one doesn't). `row_sums` ≥ 4·n_atom,
    /// `scratch_a`/`scratch_b` ≥ n_groups, `out` ≥ 1.
    pub fn inf_norm_into_dev(
        &self,
        struct_: &GpuBsrStructure,
        a: &Buffer<f32>,
        row_sums: &Buffer<f32>,
        scratch_a: &Buffer<f32>,
        scratch_b: &Buffer<f32>,
        out: &Buffer<f32>,
    ) -> Result<()> {
        let n_atom = struct_.n_atom;
        let n_orb = n_atom * BS;
        let k = &self.k_row_abs_sum;
        k.set_arg(0, n_atom as u32).map_err(map_ocl_err)?;
        k.set_arg(1, &struct_.row_ptr).map_err(map_ocl_err)?;
        k.set_arg(2, &struct_.col_idx).map_err(map_ocl_err)?;
        k.set_arg(3, a).map_err(map_ocl_err)?;
        k.set_arg(4, row_sums).map_err(map_ocl_err)?;
        unsafe {
            k.cmd().global_work_size(n_orb).enq().map_err(map_ocl_err)?;
        }
        self.reduce_minmax_to_dev(n_orb, row_sums, scratch_a, scratch_b, out, true)
    }

    /// Device-resident masked SpGEMM with symmetric right operand.
    /// `C = P_M(A·B)` where `B = B^T`. No host transfer, no allocation,
    /// no `finish()`. The caller is responsible for ensuring `C` is zeroed
    /// if needed (the kernel overwrites, not accumulates).
    ///
    /// **Does not call finish()** — the caller controls synchronization.
    pub fn spgemm_bsym_dev(
        &self,
        a: &GpuBsrMatrix,
        b: &GpuBsrMatrix,
        c: &GpuBsrMatrix,
    ) -> Result<()> {
        self.check_left_degree(a)?;
        let nrow = a.struct_.n_atom;
        let gws = nrow * self.config.wg as usize;
        let k = &self.k_spgemm_bsym;
        k.set_arg(0, nrow as u32).map_err(map_ocl_err)?;
        k.set_arg(1, &a.struct_.row_ptr).map_err(map_ocl_err)?;
        k.set_arg(2, &a.struct_.col_idx).map_err(map_ocl_err)?;
        k.set_arg(3, &a.values).map_err(map_ocl_err)?;
        k.set_arg(4, &b.struct_.row_ptr).map_err(map_ocl_err)?;
        k.set_arg(5, &b.struct_.col_idx).map_err(map_ocl_err)?;
        k.set_arg(6, &b.values).map_err(map_ocl_err)?;
        k.set_arg(7, &c.struct_.row_ptr).map_err(map_ocl_err)?;
        k.set_arg(8, &c.struct_.col_idx).map_err(map_ocl_err)?;
        k.set_arg(9, &c.values).map_err(map_ocl_err)?;
        // Use a default global work size; the actual size is set via
        // cmd_buffer. ocl Kernel::enq uses the builder's GWS.
        // We need to re-set the global work size per launch.
        // Unfortunately ocl Kernel doesn't support changing GWS after build.
        // We use the raw enqueue path.
        unsafe {
            // ocl Kernel enq uses the GWS set at build time. To change it,
            // we use the underlying clEnqueueNDRangeKernel via ocl's
            // internal API. The simplest approach: use Kernel::cmd() which
            // returns a builder that allows setting GWS per launch.
            k.cmd()
                .global_work_size(gws)
                .local_work_size(self.config.wg as usize)
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Device-resident generic masked SpGEMM (non-symmetric right operand).
    /// `C = P_M(A·B)`. No host transfer.
    pub fn spgemm_masked_dev(
        &self,
        a: &GpuBsrMatrix,
        b: &GpuBsrMatrix,
        c: &GpuBsrMatrix,
    ) -> Result<()> {
        self.check_left_degree(a)?;
        let nrow = a.struct_.n_atom;
        let gws = nrow * self.config.wg as usize;
        let k = &self.k_spgemm_masked;
        k.set_arg(0, nrow as u32).map_err(map_ocl_err)?;
        k.set_arg(1, &a.struct_.row_ptr).map_err(map_ocl_err)?;
        k.set_arg(2, &a.struct_.col_idx).map_err(map_ocl_err)?;
        k.set_arg(3, &a.values).map_err(map_ocl_err)?;
        k.set_arg(4, &b.struct_.row_ptr).map_err(map_ocl_err)?;
        k.set_arg(5, &b.struct_.col_idx).map_err(map_ocl_err)?;
        k.set_arg(6, &b.values).map_err(map_ocl_err)?;
        k.set_arg(7, &c.struct_.row_ptr).map_err(map_ocl_err)?;
        k.set_arg(8, &c.struct_.col_idx).map_err(map_ocl_err)?;
        k.set_arg(9, &c.values).map_err(map_ocl_err)?;
        unsafe {
            k.cmd()
                .global_work_size(gws)
                .local_work_size(self.config.wg as usize)
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    // -----------------------------------------------------------------
    // P4: Symbolic SpGEMM plan (manifest v3 §4.6)
    // -----------------------------------------------------------------

    /// Upload a symbolic SpGEMM plan to the device. The plan is built once
    /// for a frozen mask triple (A, B, C) and reused across all SpGEMM
    /// launches with that mask. See `bsr4::build_spgemm_plan_bsym`.
    pub fn upload_plan(&self, plan: &SpgemmPlan) -> Result<SpgemmPlanGpu> {
        let plan_ptr = self.rt.buffer_from_slice(&plan.plan_ptr)?;
        let plan_a_idx = self.rt.buffer_from_slice(&plan.plan_a_idx)?;
        let plan_b_idx = self.rt.buffer_from_slice(&plan.plan_b_idx)?;
        Ok(SpgemmPlanGpu {
            plan_ptr,
            plan_a_idx,
            plan_b_idx,
        })
    }

    /// Device-resident symbolic-plan SpGEMM (Bsym variant).
    /// `C = P_M(A·B)` where B is symmetric, using a precomputed plan.
    /// No host transfer, no intersection at runtime — only loads + 4×4 FMAs.
    pub fn spgemm_plan_bsym_dev(
        &self,
        a: &GpuBsrMatrix,
        b: &GpuBsrMatrix,
        plan: &SpgemmPlanGpu,
        c: &GpuBsrMatrix,
    ) -> Result<()> {
        self.check_left_degree(a)?;
        let nrow = a.struct_.n_atom;
        let gws = nrow * self.config.wg as usize;
        let k = &self.k_spgemm_plan_bsym;
        k.set_arg(0, nrow as u32).map_err(map_ocl_err)?;
        k.set_arg(1, &a.struct_.row_ptr).map_err(map_ocl_err)?;
        k.set_arg(2, &a.values).map_err(map_ocl_err)?;
        k.set_arg(3, &b.values).map_err(map_ocl_err)?;
        k.set_arg(4, &plan.plan_ptr).map_err(map_ocl_err)?;
        k.set_arg(5, &plan.plan_a_idx).map_err(map_ocl_err)?;
        k.set_arg(6, &plan.plan_b_idx).map_err(map_ocl_err)?;
        k.set_arg(7, &c.struct_.row_ptr).map_err(map_ocl_err)?;
        k.set_arg(8, &c.values).map_err(map_ocl_err)?;
        k.set_arg(9, 0u32).map_err(map_ocl_err)?; // F5 strides: scalar = shared
        k.set_arg(10, 0u32).map_err(map_ocl_err)?;
        k.set_arg(11, 0u32).map_err(map_ocl_err)?;
        unsafe {
            k.cmd()
                .global_work_size(ocl::SpatialDims::Two(gws, 1))
                .local_work_size(ocl::SpatialDims::Two(self.config.wg as usize, 1))
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// F5 multi-replica planned b-symmetric SpGEMM: one 2D launch
    /// (dim1 = replica slot). Value buffers are flat `batch·nblk·16`
    /// slabs; `sa`/`sb`/`sc` are per-replica BLOCK strides (0 = shared
    /// read-only operand — e.g. a central matrix). Structures/plans are
    /// shared: all replicas have identical sparsity (frozen topology).
    pub fn spgemm_plan_bsym_batch(
        &self,
        a: &GpuBsrMatrix,
        a_vals: &Buffer<f32>,
        sa: u32,
        b_vals: &Buffer<f32>,
        sb: u32,
        plan: &SpgemmPlanGpu,
        c: &GpuBsrMatrix,
        c_vals: &Buffer<f32>,
        sc: u32,
        batch: usize,
    ) -> Result<()> {
        self.check_left_degree(a)?;
        let nrow = a.struct_.n_atom;
        let gws = nrow * self.config.wg as usize;
        let k = &self.k_spgemm_plan_bsym;
        k.set_arg(0, nrow as u32).map_err(map_ocl_err)?;
        k.set_arg(1, &a.struct_.row_ptr).map_err(map_ocl_err)?;
        k.set_arg(2, a_vals).map_err(map_ocl_err)?;
        k.set_arg(3, b_vals).map_err(map_ocl_err)?;
        k.set_arg(4, &plan.plan_ptr).map_err(map_ocl_err)?;
        k.set_arg(5, &plan.plan_a_idx).map_err(map_ocl_err)?;
        k.set_arg(6, &plan.plan_b_idx).map_err(map_ocl_err)?;
        k.set_arg(7, &c.struct_.row_ptr).map_err(map_ocl_err)?;
        k.set_arg(8, c_vals).map_err(map_ocl_err)?;
        k.set_arg(9, sa).map_err(map_ocl_err)?;
        k.set_arg(10, sb).map_err(map_ocl_err)?;
        k.set_arg(11, sc).map_err(map_ocl_err)?;
        unsafe {
            k.cmd()
                .global_work_size(ocl::SpatialDims::Two(gws, batch))
                .local_work_size(ocl::SpatialDims::Two(self.config.wg as usize, 1))
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Same planned b-symmetric SpGEMM but creates a kernel EVENT so the
    /// caller can read CL_PROFILING_COMMAND_{START,END} — TRUE kernel
    /// execution time, unlike marker-elapsed spans (queue created with
    /// profiling when RUST_DFTB_KTIME=1 or PROF=evt).
    pub fn spgemm_plan_bsym_dev_ev(
        &self,
        a: &GpuBsrMatrix,
        b: &GpuBsrMatrix,
        plan: &SpgemmPlanGpu,
        c: &GpuBsrMatrix,
        ev: &mut ocl::Event,
    ) -> Result<()> {
        self.check_left_degree(a)?;
        let nrow = a.struct_.n_atom;
        let gws = nrow * self.config.wg as usize;
        let k = &self.k_spgemm_plan_bsym;
        k.set_arg(0, nrow as u32).map_err(map_ocl_err)?;
        k.set_arg(1, &a.struct_.row_ptr).map_err(map_ocl_err)?;
        k.set_arg(2, &a.values).map_err(map_ocl_err)?;
        k.set_arg(3, &b.values).map_err(map_ocl_err)?;
        k.set_arg(4, &plan.plan_ptr).map_err(map_ocl_err)?;
        k.set_arg(5, &plan.plan_a_idx).map_err(map_ocl_err)?;
        k.set_arg(6, &plan.plan_b_idx).map_err(map_ocl_err)?;
        k.set_arg(7, &c.struct_.row_ptr).map_err(map_ocl_err)?;
        k.set_arg(8, &c.values).map_err(map_ocl_err)?;
        k.set_arg(9, 0u32).map_err(map_ocl_err)?; // F5 strides: scalar = shared
        k.set_arg(10, 0u32).map_err(map_ocl_err)?;
        k.set_arg(11, 0u32).map_err(map_ocl_err)?;
        unsafe {
            k.cmd()
                .global_work_size(ocl::SpatialDims::Two(gws, 1))
                .local_work_size(ocl::SpatialDims::Two(self.config.wg as usize, 1))
                .enew(ev)
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Generic planned SpGEMM `C = P_M(A·B)` — no symmetry assumed on B
    /// (GPT-5.6 item 4). The plan's `plan_b_idx` indexes `B_kj` directly.
    /// No host transfer, no `finish()`.
    pub fn spgemm_plan_dev(
        &self,
        a: &GpuBsrMatrix,
        b: &GpuBsrMatrix,
        plan: &SpgemmPlanGpu,
        c: &GpuBsrMatrix,
    ) -> Result<()> {
        self.check_left_degree(a)?;
        let nrow = a.struct_.n_atom;
        let gws = nrow * self.config.wg as usize;
        let k = &self.k_spgemm_plan;
        k.set_arg(0, nrow as u32).map_err(map_ocl_err)?;
        k.set_arg(1, &a.struct_.row_ptr).map_err(map_ocl_err)?;
        k.set_arg(2, &a.values).map_err(map_ocl_err)?;
        k.set_arg(3, &b.values).map_err(map_ocl_err)?;
        k.set_arg(4, &plan.plan_ptr).map_err(map_ocl_err)?;
        k.set_arg(5, &plan.plan_a_idx).map_err(map_ocl_err)?;
        k.set_arg(6, &plan.plan_b_idx).map_err(map_ocl_err)?;
        k.set_arg(7, &c.struct_.row_ptr).map_err(map_ocl_err)?;
        k.set_arg(8, &c.values).map_err(map_ocl_err)?;
        k.set_arg(9, 0u32).map_err(map_ocl_err)?; // F5 strides: scalar = shared
        k.set_arg(10, 0u32).map_err(map_ocl_err)?;
        k.set_arg(11, 0u32).map_err(map_ocl_err)?;
        unsafe {
            k.cmd()
                .global_work_size(ocl::SpatialDims::Two(gws, 1))
                .local_work_size(ocl::SpatialDims::Two(self.config.wg as usize, 1))
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// F5 multi-replica generic planned SpGEMM (no B symmetry assumed).
    /// Same contract as `spgemm_plan_bsym_batch`.
    pub fn spgemm_plan_batch(
        &self,
        a: &GpuBsrMatrix,
        a_vals: &Buffer<f32>,
        sa: u32,
        b_vals: &Buffer<f32>,
        sb: u32,
        plan: &SpgemmPlanGpu,
        c: &GpuBsrMatrix,
        c_vals: &Buffer<f32>,
        sc: u32,
        batch: usize,
    ) -> Result<()> {
        self.check_left_degree(a)?;
        let nrow = a.struct_.n_atom;
        let gws = nrow * self.config.wg as usize;
        let k = &self.k_spgemm_plan;
        k.set_arg(0, nrow as u32).map_err(map_ocl_err)?;
        k.set_arg(1, &a.struct_.row_ptr).map_err(map_ocl_err)?;
        k.set_arg(2, a_vals).map_err(map_ocl_err)?;
        k.set_arg(3, b_vals).map_err(map_ocl_err)?;
        k.set_arg(4, &plan.plan_ptr).map_err(map_ocl_err)?;
        k.set_arg(5, &plan.plan_a_idx).map_err(map_ocl_err)?;
        k.set_arg(6, &plan.plan_b_idx).map_err(map_ocl_err)?;
        k.set_arg(7, &c.struct_.row_ptr).map_err(map_ocl_err)?;
        k.set_arg(8, c_vals).map_err(map_ocl_err)?;
        k.set_arg(9, sa).map_err(map_ocl_err)?;
        k.set_arg(10, sb).map_err(map_ocl_err)?;
        k.set_arg(11, sc).map_err(map_ocl_err)?;
        unsafe {
            k.cmd()
                .global_work_size(ocl::SpatialDims::Two(gws, batch))
                .local_work_size(ocl::SpatialDims::Two(self.config.wg as usize, 1))
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// FF32-POLISH (manifest §4.12.2 r2): planned b-symmetric SpGEMM with
    /// float-float output `C = (C_hi, C_lo)` = P_M(A·B). `a` supplies the
    /// row structure + hi part; `a_lo` is the low part (any valid buffer
    /// when `a_has_lo` is false — it is never read). All-f32 arithmetic
    /// (TwoProd+TwoSum via FMA) — ~46 effective bits, no native fp64.
    /// No host transfer, no `finish()`.
    pub fn spgemm_plan_bsym_ff_dev(
        &self,
        a: &GpuBsrMatrix,
        a_lo: &Buffer<f32>,
        a_has_lo: bool,
        b: &GpuBsrMatrix,
        plan: &SpgemmPlanGpu,
        c: &GpuBsrMatrix,
        c_lo: &Buffer<f32>,
    ) -> Result<()> {
        self.check_left_degree(a)?;
        let nrow = a.struct_.n_atom;
        let gws = nrow * self.config.wg as usize;
        let k = &self.k_spgemm_plan_bsym_ff;
        k.set_arg(0, nrow as u32).map_err(map_ocl_err)?;
        k.set_arg(1, &a.struct_.row_ptr).map_err(map_ocl_err)?;
        k.set_arg(2, &a.values).map_err(map_ocl_err)?;
        k.set_arg(3, a_lo).map_err(map_ocl_err)?;
        k.set_arg(4, a_has_lo as u32).map_err(map_ocl_err)?;
        k.set_arg(5, &b.values).map_err(map_ocl_err)?;
        k.set_arg(6, &plan.plan_ptr).map_err(map_ocl_err)?;
        k.set_arg(7, &plan.plan_a_idx).map_err(map_ocl_err)?;
        k.set_arg(8, &plan.plan_b_idx).map_err(map_ocl_err)?;
        k.set_arg(9, &c.struct_.row_ptr).map_err(map_ocl_err)?;
        k.set_arg(10, &c.values).map_err(map_ocl_err)?;
        k.set_arg(11, c_lo).map_err(map_ocl_err)?;
        unsafe {
            k.cmd()
                .global_work_size(gws)
                .local_work_size(self.config.wg as usize)
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// FF product with a plain-f32 left operand (`bsr4_spgemm_plan_Bsym_ff0`
    /// — no lo tile, half the local footprint). For T = K·S where K is
    /// stored f32. No host transfer, no `finish()`.
    pub fn spgemm_plan_bsym_ff0_dev(
        &self,
        a: &GpuBsrMatrix,
        b: &GpuBsrMatrix,
        plan: &SpgemmPlanGpu,
        c: &GpuBsrMatrix,
        c_lo: &Buffer<f32>,
    ) -> Result<()> {
        self.check_left_degree(a)?;
        let nrow = a.struct_.n_atom;
        let gws = nrow * self.config.wg as usize;
        let k = &self.k_spgemm_plan_bsym_ff0;
        k.set_arg(0, nrow as u32).map_err(map_ocl_err)?;
        k.set_arg(1, &a.struct_.row_ptr).map_err(map_ocl_err)?;
        k.set_arg(2, &a.values).map_err(map_ocl_err)?;
        k.set_arg(3, &b.values).map_err(map_ocl_err)?;
        k.set_arg(4, &plan.plan_ptr).map_err(map_ocl_err)?;
        k.set_arg(5, &plan.plan_a_idx).map_err(map_ocl_err)?;
        k.set_arg(6, &plan.plan_b_idx).map_err(map_ocl_err)?;
        k.set_arg(7, &c.struct_.row_ptr).map_err(map_ocl_err)?;
        k.set_arg(8, &c.values).map_err(map_ocl_err)?;
        k.set_arg(9, c_lo).map_err(map_ocl_err)?;
        unsafe {
            k.cmd()
                .global_work_size(gws)
                .local_work_size(self.config.wg as usize)
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// FF product with BOTH operands carrying lo parts
    /// (`bsr4_spgemm_plan_Bsym_ffb`): A = (a.values, a_lo),
    /// B = (b.values, b_lo). For V = T_ff·Q_ff (the 3-product McWeeny
    /// path). No host transfer, no `finish()`.
    pub fn spgemm_plan_bsym_ffb_dev(
        &self,
        a: &GpuBsrMatrix,
        a_lo: &Buffer<f32>,
        b: &GpuBsrMatrix,
        b_lo: &Buffer<f32>,
        plan: &SpgemmPlanGpu,
        c: &GpuBsrMatrix,
        c_lo: &Buffer<f32>,
    ) -> Result<()> {
        self.check_left_degree(a)?;
        let nrow = a.struct_.n_atom;
        let gws = nrow * self.config.wg as usize;
        let k = &self.k_spgemm_plan_bsym_ffb;
        k.set_arg(0, nrow as u32).map_err(map_ocl_err)?;
        k.set_arg(1, &a.struct_.row_ptr).map_err(map_ocl_err)?;
        k.set_arg(2, &a.values).map_err(map_ocl_err)?;
        k.set_arg(3, a_lo).map_err(map_ocl_err)?;
        k.set_arg(4, &b.values).map_err(map_ocl_err)?;
        k.set_arg(5, b_lo).map_err(map_ocl_err)?;
        k.set_arg(6, &plan.plan_ptr).map_err(map_ocl_err)?;
        k.set_arg(7, &plan.plan_a_idx).map_err(map_ocl_err)?;
        k.set_arg(8, &plan.plan_b_idx).map_err(map_ocl_err)?;
        k.set_arg(9, &c.struct_.row_ptr).map_err(map_ocl_err)?;
        k.set_arg(10, &c.values).map_err(map_ocl_err)?;
        k.set_arg(11, c_lo).map_err(map_ocl_err)?;
        unsafe {
            k.cmd()
                .global_work_size(gws)
                .local_work_size(self.config.wg as usize)
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Elementwise float-float McWeeny combine:
    /// `Knew = round_f32(3·Q_ff − 2·V_ff)` on M_K (all buffers same
    /// structure). No host transfer, no `finish()`.
    pub fn mcw_ff_combine_dev(
        &self,
        nblock: usize,
        q: &Buffer<f32>,
        q_lo: &Buffer<f32>,
        v: &Buffer<f32>,
        v_lo: &Buffer<f32>,
        knew: &Buffer<f32>,
    ) -> Result<()> {
        let gws = nblock * BS2;
        let k = &self.k_mcw_ff_combine;
        k.set_arg(0, nblock as u32).map_err(map_ocl_err)?;
        k.set_arg(1, q).map_err(map_ocl_err)?;
        k.set_arg(2, q_lo).map_err(map_ocl_err)?;
        k.set_arg(3, v).map_err(map_ocl_err)?;
        k.set_arg(4, v_lo).map_err(map_ocl_err)?;
        k.set_arg(5, knew).map_err(map_ocl_err)?;
        unsafe {
            k.cmd().global_work_size(gws).enq().map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Device-resident `C = alpha*A + beta*B` (elementwise, same structure).
    /// No host transfer, no `finish()`.
    pub fn axpby_dev(
        &self,
        nblock: usize,
        alpha: f32,
        a: &Buffer<f32>,
        beta: f32,
        b: &Buffer<f32>,
        c: &Buffer<f32>,
    ) -> Result<()> {
        self.axpby_batch(nblock, alpha, a, 0, beta, b, 0, c, 0, 1)
    }

    /// F5 multi-replica axpby: 2D launch (dim1 = replica slot). sa/sb/sc
    /// are ELEMENT strides per replica (0 = shared read-only operand).
    pub fn axpby_batch(
        &self,
        nblock: usize,
        alpha: f32,
        a: &Buffer<f32>,
        sa: u32,
        beta: f32,
        b: &Buffer<f32>,
        sb: u32,
        c: &Buffer<f32>,
        sc: u32,
        batch: usize,
    ) -> Result<()> {
        let total = nblock * BS2;
        let k = &self.k_axpby;
        k.set_arg(0, nblock as u32).map_err(map_ocl_err)?;
        k.set_arg(1, alpha).map_err(map_ocl_err)?;
        k.set_arg(2, a).map_err(map_ocl_err)?;
        k.set_arg(3, beta).map_err(map_ocl_err)?;
        k.set_arg(4, b).map_err(map_ocl_err)?;
        k.set_arg(5, c).map_err(map_ocl_err)?;
        k.set_arg(6, sa).map_err(map_ocl_err)?;
        k.set_arg(7, sb).map_err(map_ocl_err)?;
        k.set_arg(8, sc).map_err(map_ocl_err)?;
        unsafe {
            k.cmd()
                .global_work_size(ocl::SpatialDims::Two(total, batch))
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// F5 broadcast: dst[rep·n + i] = src[i] — replicate shared values
    /// (central K₀/Z₀) into all replica slots. One launch, no sync.
    pub fn broadcast_dev(
        &self,
        n: usize,
        src: &Buffer<f32>,
        dst: &Buffer<f32>,
        batch: usize,
    ) -> Result<()> {
        let k = &self.k_broadcast;
        k.set_arg(0, n as u32).map_err(map_ocl_err)?;
        k.set_arg(1, src).map_err(map_ocl_err)?;
        k.set_arg(2, dst).map_err(map_ocl_err)?;
        unsafe {
            k.cmd()
                .global_work_size(ocl::SpatialDims::Two(n, batch))
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Device-resident zero of a values buffer. No `finish()`.
    pub fn zero_dev(&self, nblock: usize, a: &Buffer<f32>) -> Result<()> {
        let total = nblock * BS2;
        let k = &self.k_zero;
        k.set_arg(0, nblock as u32).map_err(map_ocl_err)?;
        k.set_arg(1, a).map_err(map_ocl_err)?;
        unsafe {
            k.cmd().global_work_size(total).enq().map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Device-resident TC2 update: `branch` is the host f64 decision
    /// (1 → Knew=Q, 0 → Knew=2K−Q). No host transfer, no `finish()`.
    pub fn tc2_dev(
        &self,
        nblock: usize,
        k: &Buffer<f32>,
        q: &Buffer<f32>,
        branch: u32,
        knew: &Buffer<f32>,
    ) -> Result<()> {
        let total = nblock * BS2;
        let kern = &self.k_tc2;
        kern.set_arg(0, nblock as u32).map_err(map_ocl_err)?;
        kern.set_arg(1, k).map_err(map_ocl_err)?;
        kern.set_arg(2, q).map_err(map_ocl_err)?;
        kern.set_arg(3, branch).map_err(map_ocl_err)?;
        kern.set_arg(4, knew).map_err(map_ocl_err)?;
        unsafe {
            kern.cmd()
                .global_work_size(total)
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Device-resident symmetrize in place. No `finish()`.
    pub fn symmetrize_dev(
        &self,
        nblock: usize,
        transpose_block: &Buffer<u32>,
        a: &Buffer<f32>,
    ) -> Result<()> {
        self.symmetrize_batch(nblock, transpose_block, a, 0, 1)
    }

    /// F5 multi-replica symmetrize: dim1 = replica slot; `sa` = ELEMENT
    /// stride of `a` per replica (0 = single shared matrix).
    pub fn symmetrize_batch(
        &self,
        nblock: usize,
        transpose_block: &Buffer<u32>,
        a: &Buffer<f32>,
        sa: u32,
        batch: usize,
    ) -> Result<()> {
        let k = &self.k_symmetrize;
        k.set_arg(0, nblock as u32).map_err(map_ocl_err)?;
        k.set_arg(1, transpose_block).map_err(map_ocl_err)?;
        k.set_arg(2, a).map_err(map_ocl_err)?;
        k.set_arg(3, sa).map_err(map_ocl_err)?;
        unsafe {
            k.cmd()
                .global_work_size(ocl::SpatialDims::Two(nblock, batch))
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Fused pair-owner DMM update: `K ← sym(K + step·(X + Xᵀ − 2Y))` in one pass.
    pub fn dmm_update_batch(
        &self,
        nblock: usize,
        transpose_block: &Buffer<u32>,
        step: f32,
        x: &Buffer<f32>,
        y: &Buffer<f32>,
        k_buf: &Buffer<f32>,
        sk: u32,
        batch: usize,
    ) -> Result<()> {
        let k = &self.k_dmm_update;
        k.set_arg(0, nblock as u32).map_err(map_ocl_err)?;
        k.set_arg(1, transpose_block).map_err(map_ocl_err)?;
        k.set_arg(2, step).map_err(map_ocl_err)?;
        k.set_arg(3, x).map_err(map_ocl_err)?;
        k.set_arg(4, y).map_err(map_ocl_err)?;
        k.set_arg(5, k_buf).map_err(map_ocl_err)?;
        k.set_arg(6, sk).map_err(map_ocl_err)?;
        unsafe {
            k.cmd()
                .global_work_size(ocl::SpatialDims::Two(nblock, batch))
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Fused pair-owner Newton–Schulz update: `Z ← sym(2Z − Q)` in-place.
    pub fn ns_update_batch(
        &self,
        nblock: usize,
        transpose_block: &Buffer<u32>,
        q: &Buffer<f32>,
        z: &Buffer<f32>,
        sz: u32,
        batch: usize,
    ) -> Result<()> {
        let k = &self.k_ns_update;
        k.set_arg(0, nblock as u32).map_err(map_ocl_err)?;
        k.set_arg(1, transpose_block).map_err(map_ocl_err)?;
        k.set_arg(2, q).map_err(map_ocl_err)?;
        k.set_arg(3, z).map_err(map_ocl_err)?;
        k.set_arg(4, sz).map_err(map_ocl_err)?;
        unsafe {
            k.cmd()
                .global_work_size(ocl::SpatialDims::Two(nblock, batch))
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Fused pair-owner McWeeny + symmetrize: `K ← sym(3Q − 2V)` in one pass.
    pub fn mcweeny_sym_dev(
        &self,
        nblock: usize,
        transpose_block: &Buffer<u32>,
        q: &Buffer<f32>,
        v: &Buffer<f32>,
        k_buf: &Buffer<f32>,
    ) -> Result<()> {
        let k = &self.k_mcweeny_sym;
        k.set_arg(0, nblock as u32).map_err(map_ocl_err)?;
        k.set_arg(1, transpose_block).map_err(map_ocl_err)?;
        k.set_arg(2, q).map_err(map_ocl_err)?;
        k.set_arg(3, v).map_err(map_ocl_err)?;
        k.set_arg(4, k_buf).map_err(map_ocl_err)?;
        k.set_arg(5, 0u32).map_err(map_ocl_err)?;
        unsafe {
            k.cmd()
                .global_work_size(ocl::SpatialDims::Two(nblock, 1))
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Device-resident `Tr(KS)` partial reduction. Writes partial sums to
    /// `partial` buffer. No `finish()`.
    /// `n_orb` masks physical diagonal lanes (R14): only lanes d < n_orb[i]
    /// count toward Tr(KS). Pass a buffer of `u32` per atom.
    pub fn trace_ks_partial_dev(
        &self,
        nrow: usize,
        diag_block: &Buffer<u32>,
        ks: &Buffer<f32>,
        n_orb: &Buffer<u32>,
        partial: &Buffer<f32>,
    ) -> Result<()> {
        let reduce_wg = self.config.reduce_wg as usize;
        let n_groups = div_ceil(nrow, reduce_wg);
        let k = &self.k_trace_partial;
        k.set_arg(0, nrow as u32).map_err(map_ocl_err)?;
        k.set_arg(1, diag_block).map_err(map_ocl_err)?;
        k.set_arg(2, ks).map_err(map_ocl_err)?;
        k.set_arg(3, n_orb).map_err(map_ocl_err)?;
        k.set_arg(4, partial).map_err(map_ocl_err)?;
        unsafe {
            k.cmd()
                .global_work_size(n_groups * reduce_wg)
                .local_work_size(reduce_wg)
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Device-resident `reduce_sum_f32`. No `finish()`.
    pub fn reduce_dev(&self, n: usize, input: &Buffer<f32>, output: &Buffer<f32>) -> Result<()> {
        let reduce_wg = self.config.reduce_wg as usize;
        let n_groups = div_ceil(n, reduce_wg);
        let k = &self.k_reduce;
        k.set_arg(0, n as u32).map_err(map_ocl_err)?;
        k.set_arg(1, input).map_err(map_ocl_err)?;
        k.set_arg(2, output).map_err(map_ocl_err)?;
        unsafe {
            k.cmd()
                .global_work_size(n_groups * reduce_wg)
                .local_work_size(reduce_wg)
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Device-resident idempotency partial reduction. No `finish()`.
    pub fn idempotency_partial_dev(
        &self,
        nblock: usize,
        q_ksk: &Buffer<f32>,
        k: &Buffer<f32>,
        partial: &Buffer<f32>,
    ) -> Result<()> {
        let reduce_wg = self.config.reduce_wg as usize;
        let n = nblock * BS2;
        let n_groups = div_ceil(n, reduce_wg);
        let kern = &self.k_idempotency;
        kern.set_arg(0, nblock as u32).map_err(map_ocl_err)?;
        kern.set_arg(1, q_ksk).map_err(map_ocl_err)?;
        kern.set_arg(2, k).map_err(map_ocl_err)?;
        kern.set_arg(3, partial).map_err(map_ocl_err)?;
        unsafe {
            kern.cmd()
                .global_work_size(n_groups * reduce_wg)
                .local_work_size(reduce_wg)
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Device-resident direct identity residual partial reduction. No
    /// cancellation through a trace or matrix norm is used.
    pub fn identity_residual_partial_dev(
        &self,
        nblock: usize,
        diag_flag: &Buffer<u32>,
        a: &Buffer<f32>,
        partial: &Buffer<f32>,
    ) -> Result<()> {
        let reduce_wg = self.config.reduce_wg as usize;
        let n = nblock * BS2;
        let n_groups = div_ceil(n, reduce_wg);
        let kern = &self.k_identity_residual;
        kern.set_arg(0, nblock as u32).map_err(map_ocl_err)?;
        kern.set_arg(1, diag_flag).map_err(map_ocl_err)?;
        kern.set_arg(2, a).map_err(map_ocl_err)?;
        kern.set_arg(3, partial).map_err(map_ocl_err)?;
        unsafe {
            kern.cmd()
                .global_work_size(n_groups * reduce_wg)
                .local_work_size(reduce_wg)
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Reduce a partial vector into a preallocated one-float device buffer.
    /// scratch_a and scratch_b must not alias input or output.
    fn reduce_to_output_dev(
        &self,
        mut n: usize,
        input: &Buffer<f32>,
        scratch_a: &Buffer<f32>,
        scratch_b: &Buffer<f32>,
        output: &Buffer<f32>,
    ) -> Result<()> {
        if n == 0 {
            return Err(DftbError::InvalidInput("reduction input is empty".into()));
        }
        let reduce_wg = self.config.reduce_wg as usize;
        let mut current = input;
        let mut use_a = true;
        loop {
            let n_groups = div_ceil(n, reduce_wg);
            let out = if n_groups == 1 {
                output
            } else if use_a {
                scratch_a
            } else {
                scratch_b
            };
            self.reduce_dev(n, current, out)?;
            if n_groups == 1 {
                return Ok(());
            }
            current = out;
            use_a = !use_a;
            n = n_groups;
        }
    }

    /// Enqueue per-atom trace contributions `trace_atom[i] = Tr(T_ii)`
    /// (physical lanes only, R14). One thread per atom — the f32 per-atom
    /// partial is essentially exact; the host reduces it in f64.
    /// No `finish()`.
    pub fn trace_atom_dev(
        &self,
        nrow: usize,
        diag_block: &Buffer<u32>,
        t: &Buffer<f32>,
        n_orb: &Buffer<u32>,
        trace_atom: &Buffer<f32>,
    ) -> Result<()> {
        let k = &self.k_trace_atom;
        k.set_arg(0, nrow as u32).map_err(map_ocl_err)?;
        k.set_arg(1, diag_block).map_err(map_ocl_err)?;
        k.set_arg(2, t).map_err(map_ocl_err)?;
        k.set_arg(3, n_orb).map_err(map_ocl_err)?;
        k.set_arg(4, trace_atom).map_err(map_ocl_err)?;
        unsafe {
            k.cmd().global_work_size(nrow).enq().map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// `Tr(T)` with an f64 host reduction over per-atom partials
    /// (GPT-5.6 item 2). `host_out` is a caller-owned staging buffer of
    /// length `n_atom` (persistent — no per-call allocation). This is the
    /// ONE sync + N_atom-float readback that the TC2 branch already needs.
    pub fn trace_ks_f64(
        &self,
        struct_: &GpuBsrStructure,
        t: &Buffer<f32>,
        n_orb: &Buffer<u32>,
        trace_atom: &Buffer<f32>,
        host_out: &mut [f32],
    ) -> Result<f64> {
        self.trace_atom_dev(struct_.n_atom, &struct_.diag_block, t, n_orb, trace_atom)?;
        self.read_f32(trace_atom, host_out)?;
        Ok(host_out.iter().map(|&x| x as f64).sum())
    }

    /// Enqueue Tr(KS) into a preallocated one-float device buffer.
    /// `n_orb` masks physical diagonal lanes (R14).
    pub fn trace_ks_to_dev(
        &self,
        struct_: &GpuBsrStructure,
        ks: &Buffer<f32>,
        n_orb: &Buffer<u32>,
        partial: &Buffer<f32>,
        scratch_a: &Buffer<f32>,
        scratch_b: &Buffer<f32>,
        output: &Buffer<f32>,
    ) -> Result<()> {
        let reduce_wg = self.config.reduce_wg as usize;
        let n_groups = div_ceil(struct_.n_atom, reduce_wg);
        self.trace_ks_partial_dev(struct_.n_atom, &struct_.diag_block, ks, n_orb, partial)?;
        self.reduce_to_output_dev(n_groups, partial, scratch_a, scratch_b, output)
    }

    /// Enqueue ||KSK-K||² into a preallocated one-float device buffer.
    pub fn idempotency_to_dev(
        &self,
        nblock: usize,
        q_ksk: &Buffer<f32>,
        k: &Buffer<f32>,
        partial: &Buffer<f32>,
        scratch_a: &Buffer<f32>,
        scratch_b: &Buffer<f32>,
        output: &Buffer<f32>,
    ) -> Result<()> {
        let reduce_wg = self.config.reduce_wg as usize;
        let n_groups = div_ceil(nblock * BS2, reduce_wg);
        self.idempotency_partial_dev(nblock, q_ksk, k, partial)?;
        self.reduce_to_output_dev(n_groups, partial, scratch_a, scratch_b, output)
    }

    /// Enqueue direct ||A-I||² reduction into a device scalar.
    pub fn identity_residual_to_dev(
        &self,
        struct_: &GpuBsrStructure,
        a: &Buffer<f32>,
        partial: &Buffer<f32>,
        scratch_a: &Buffer<f32>,
        scratch_b: &Buffer<f32>,
        output: &Buffer<f32>,
    ) -> Result<()> {
        let reduce_wg = self.config.reduce_wg as usize;
        let n_groups = div_ceil(struct_.nblock * BS2, reduce_wg);
        self.identity_residual_partial_dev(struct_.nblock, &struct_.diag_flag, a, partial)?;
        self.reduce_to_output_dev(n_groups, partial, scratch_a, scratch_b, output)
    }

    /// Device-resident full `Tr(KS)` reduction: enqueues partial + recursive
    /// reduction, returns one f32 to host. This is the **only** host transfer
    /// in the hot loop — a single scalar. `n_orb` masks physical lanes (R14).
    pub fn trace_ks_dev(
        &self,
        struct_: &GpuBsrStructure,
        ks: &Buffer<f32>,
        n_orb: &Buffer<u32>,
    ) -> Result<f32> {
        let nrow = struct_.n_atom;
        let reduce_wg = self.config.reduce_wg as usize;
        let n_groups = div_ceil(nrow, reduce_wg);
        let partial = self.zero_f32(n_groups)?;
        self.trace_ks_partial_dev(nrow, &struct_.diag_block, ks, n_orb, &partial)?;
        self.reduce_to_one_dev(n_groups, &partial)
    }

    /// Device-resident `||KSK - K||_F`: enqueues partial + recursive
    /// reduction, returns one f32 to host.
    pub fn idempotency_err_dev(
        &self,
        nblock: usize,
        q_ksk: &Buffer<f32>,
        k: &Buffer<f32>,
    ) -> Result<f32> {
        let reduce_wg = self.config.reduce_wg as usize;
        let n = nblock * BS2;
        let n_groups = div_ceil(n, reduce_wg);
        let partial = self.zero_f32(n_groups)?;
        self.idempotency_partial_dev(nblock, q_ksk, k, &partial)?;
        let s2 = self.reduce_to_one_dev(n_groups, &partial)?;
        Ok(s2.sqrt())
    }

    /// Recursive reduction on device until one float remains. Reads that one
    /// float to host (the only host transfer).
    fn reduce_to_one_dev(&self, mut n: usize, input: &Buffer<f32>) -> Result<f32> {
        let reduce_wg = self.config.reduce_wg as usize;
        let mut current = input.clone();
        while n > 1 {
            let n_groups = div_ceil(n, reduce_wg);
            let out = self.zero_f32(n_groups)?;
            self.reduce_dev(n, &current, &out)?;
            current = out;
            n = n_groups;
        }
        let mut host = [0.0f32; 1];
        self.read_f32(&current, &mut host)?;
        Ok(host[0])
    }

    /// Device-resident Mulliken charges: `q_A = 2*Tr_phys((KS)_AA)`.
    /// `n_orb` masks physical diagonal lanes (R14); `q_dum` receives the
    /// dummy-lane diagonal content (should be ~0 — occupation leak check).
    /// Reads `2*n_atom` floats to host; returns `(q_phys, q_dum)`.
    pub fn mulliken_dev(
        &self,
        struct_: &GpuBsrStructure,
        ks: &Buffer<f32>,
        n_orb: &Buffer<u32>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let nrow = struct_.n_atom;
        let qbuf = self.zero_f32(nrow)?;
        let dbuf = self.zero_f32(nrow)?;
        let k = &self.k_mulliken_ks;
        k.set_arg(0, nrow as u32).map_err(map_ocl_err)?;
        k.set_arg(1, &struct_.diag_block).map_err(map_ocl_err)?;
        k.set_arg(2, ks).map_err(map_ocl_err)?;
        k.set_arg(3, n_orb).map_err(map_ocl_err)?;
        k.set_arg(4, &qbuf).map_err(map_ocl_err)?;
        k.set_arg(5, &dbuf).map_err(map_ocl_err)?;
        unsafe {
            k.cmd().global_work_size(nrow).enq().map_err(map_ocl_err)?;
        }
        let mut q = vec![0.0f32; nrow];
        let mut qd = vec![0.0f32; nrow];
        self.read_f32(&qbuf, &mut q)?;
        self.read_f32(&dbuf, &mut qd)?;
        Ok((q, qd))
    }

    /// Device-resident Mulliken into caller-owned buffers (no per-call alloc).
    /// `qbuf`/`dbuf` must be `n_atom` floats.
    pub fn mulliken_to_dev(
        &self,
        struct_: &GpuBsrStructure,
        ks: &Buffer<f32>,
        n_orb: &Buffer<u32>,
        qpack: &Buffer<f32>,
    ) -> Result<()> {
        let nrow = struct_.n_atom;
        let k = &self.k_mulliken_ks;
        k.set_arg(0, nrow as u32).map_err(map_ocl_err)?;
        k.set_arg(1, &struct_.diag_block).map_err(map_ocl_err)?;
        k.set_arg(2, ks).map_err(map_ocl_err)?;
        k.set_arg(3, n_orb).map_err(map_ocl_err)?;
        k.set_arg(4, qpack).map_err(map_ocl_err)?;
        unsafe {
            k.cmd().global_work_size(nrow).enq().map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Device-resident SCC Hamiltonian build (R13):
    ///   H_scc[μ,ν] = H0[μ,ν] + ½·S[μ,ν]·(V_i + V_j)   on physical lanes only
    /// Dummy lanes keep H0 (E_DUMMY diagonals, zero elsewhere). One kernel
    /// launch; `v` is `n_atom` floats (atom potentials, already uploaded).
    pub fn build_hscc_dev(
        &self,
        struct_: &GpuBsrStructure,
        h0: &Buffer<f32>,
        s: &Buffer<f32>,
        v_atom: &Buffer<f32>,
        n_orb: &Buffer<u32>,
        h_out: &Buffer<f32>,
        sblk: u32,
        batch: usize,
    ) -> Result<()> {
        // SC4 (manifest §15.9): the kernel caches the row's V/n_orb in
        // `__local` arrays sized MAX_LEFT_BLOCKS and silently `return`s on
        // a wider row — leaving those H_scc rows stale. Guard like the
        // SpGEMM left operands: fail loud before enqueue.
        let max = self.config.max_left_blocks as u32;
        if struct_.max_deg > max {
            return Err(DftbError::InvalidInput(format!(
                "bsr4_build_hscc: row degree {} > MAX_LEFT_BLOCKS={max} — \
                 the kernel caches the row's V_j/n_orb_j in local memory and would \
                 silently leave the row stale. Shrink the H/S mask or raise \
                 SparseBsr4Config.max_left_blocks.",
                struct_.max_deg
            )));
        }
        let wg = self.config.wg as usize;
        let k = &self.k_build_hscc;
        k.set_arg(0, struct_.n_atom as u32).map_err(map_ocl_err)?;
        k.set_arg(1, &struct_.row_ptr).map_err(map_ocl_err)?;
        k.set_arg(2, &struct_.col_idx).map_err(map_ocl_err)?;
        k.set_arg(3, h0).map_err(map_ocl_err)?;
        k.set_arg(4, s).map_err(map_ocl_err)?;
        k.set_arg(5, v_atom).map_err(map_ocl_err)?;
        k.set_arg(6, n_orb).map_err(map_ocl_err)?;
        k.set_arg(7, h_out).map_err(map_ocl_err)?;
        k.set_arg(8, sblk).map_err(map_ocl_err)?;
        unsafe {
            k.cmd()
                .global_work_size(ocl::SpatialDims::Two(struct_.n_atom * wg, batch))
                .local_work_size(ocl::SpatialDims::Two(wg, 1))
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Enqueue `Tr(K·H)` over the H/S support into a 1-float device buffer.
    /// `hs_to_kT` maps hs block (i,j) → k block of (j,i), or −1 (R7).
    pub fn trace_hk_to_dev(
        &self,
        nblock_hs: usize,
        h: &Buffer<f32>,
        k: &Buffer<f32>,
        hs_to_kT: &Buffer<i32>,
        partial: &Buffer<f32>,
        scratch_a: &Buffer<f32>,
        scratch_b: &Buffer<f32>,
        output: &Buffer<f32>,
    ) -> Result<()> {
        let reduce_wg = self.config.reduce_wg as usize;
        let n_groups = div_ceil(nblock_hs * BS2, reduce_wg);
        let kern = &self.k_trace_hk;
        kern.set_arg(0, nblock_hs as u32).map_err(map_ocl_err)?;
        kern.set_arg(1, h).map_err(map_ocl_err)?;
        kern.set_arg(2, k).map_err(map_ocl_err)?;
        kern.set_arg(3, hs_to_kT).map_err(map_ocl_err)?;
        kern.set_arg(4, partial).map_err(map_ocl_err)?;
        unsafe {
            kern.cmd()
                .global_work_size(n_groups * reduce_wg)
                .local_work_size(reduce_wg)
                .enq()
                .map_err(map_ocl_err)?;
        }
        self.reduce_to_output_dev(n_groups, partial, scratch_a, scratch_b, output)
    }

    /// Tail size for reductions finished on the host in f64 (PR3, manifest
    /// §15.9): the device tree shrinks partials until ≤ REDUCE_TAIL remain,
    /// then they are downloaded and summed in f64. Sums of squares need no
    /// Kahan — an f64 sum of ≤128 f32 partials is already exact for our
    /// purposes, and it makes the measured f32 floor trustworthy.
    pub const REDUCE_TAIL: usize = 128;

    /// Reduce device `partial[0..n]` to a host f64: shrink on GPU until
    /// ≤ `tail.len()` entries remain, then download and sum in f64.
    /// `tail` is caller-provided staging (resized once to REDUCE_TAIL).
    /// Public so callers can enqueue partial kernels + OTHER work before
    /// the single blocking reduce+read (TC2 one-read path).
    pub fn reduce_partials_f64(
        &self,
        mut n: usize,
        input: &Buffer<f32>,
        scratch_a: &Buffer<f32>,
        scratch_b: &Buffer<f32>,
        tail: &mut Vec<f32>,
    ) -> Result<f64> {
        if n == 0 {
            return Err(DftbError::InvalidInput("reduction input is empty".into()));
        }
        if tail.len() < Self::REDUCE_TAIL {
            tail.resize(Self::REDUCE_TAIL, 0.0);
        }
        let reduce_wg = self.config.reduce_wg as usize;
        let mut current = input;
        let mut use_a = true;
        while n > tail.len() {
            let out = if use_a { scratch_a } else { scratch_b };
            self.reduce_dev(n, current, out)?;
            current = out;
            use_a = !use_a;
            n = div_ceil(n, reduce_wg);
        }
        self.read_f32(current, &mut tail[..n])?;
        Ok(tail[..n].iter().map(|&x| x as f64).sum())
    }

    /// `‖KSK−K‖_F²` → host f64 (f32 partials + ≤128-entry GPU tail).
    pub fn idempotency_to_f64(
        &self,
        nblock: usize,
        q_ksk: &Buffer<f32>,
        k: &Buffer<f32>,
        partial: &Buffer<f32>,
        scratch_a: &Buffer<f32>,
        scratch_b: &Buffer<f32>,
        tail: &mut Vec<f32>,
    ) -> Result<f64> {
        let n_groups = div_ceil(nblock * BS2, self.config.reduce_wg as usize);
        self.idempotency_partial_dev(nblock, q_ksk, k, partial)?;
        self.reduce_partials_f64(n_groups, partial, scratch_a, scratch_b, tail)
    }

    /// `‖A−I‖_F²` over a BSR structure → host f64 (PR3 tail).
    pub fn identity_residual_to_f64(
        &self,
        struct_: &GpuBsrStructure,
        a: &Buffer<f32>,
        partial: &Buffer<f32>,
        scratch_a: &Buffer<f32>,
        scratch_b: &Buffer<f32>,
        tail: &mut Vec<f32>,
    ) -> Result<f64> {
        let n_groups = div_ceil(struct_.nblock * BS2, self.config.reduce_wg as usize);
        self.identity_residual_partial_dev(struct_.nblock, &struct_.diag_flag, a, partial)?;
        self.reduce_partials_f64(n_groups, partial, scratch_a, scratch_b, tail)
    }

    /// `‖X‖_F²` of a values buffer → host f64 (PR3 tail).
    pub fn frob_sq_to_f64(
        &self,
        n: usize,
        x: &Buffer<f32>,
        partial: &Buffer<f32>,
        scratch_a: &Buffer<f32>,
        scratch_b: &Buffer<f32>,
        tail: &mut Vec<f32>,
    ) -> Result<f64> {
        let n_groups = div_ceil(n, self.config.reduce_wg as usize);
        let kern = &self.k_frob_sq;
        kern.set_arg(0, n as u32).map_err(map_ocl_err)?;
        kern.set_arg(1, x).map_err(map_ocl_err)?;
        kern.set_arg(2, partial).map_err(map_ocl_err)?;
        let reduce_wg = self.config.reduce_wg as usize;
        unsafe {
            kern.cmd()
                .global_work_size(n_groups * reduce_wg)
                .local_work_size(reduce_wg)
                .enq()
                .map_err(map_ocl_err)?;
        }
        self.reduce_partials_f64(n_groups, partial, scratch_a, scratch_b, tail)
    }

    /// Reduce + read for residual partials enqueued EARLIER by
    /// `idempotency_partial_dev` (TC2 one-read path: the partial kernel
    /// is enqueued behind other work, the blocking read comes later).
    pub fn idempotency_finish_f64(
        &self,
        nblock: usize,
        partial: &Buffer<f32>,
        scratch_a: &Buffer<f32>,
        scratch_b: &Buffer<f32>,
        tail: &mut Vec<f32>,
    ) -> Result<f64> {
        let n_groups = div_ceil(nblock * BS2, self.config.reduce_wg as usize);
        self.reduce_partials_f64(n_groups, partial, scratch_a, scratch_b, tail)
    }

    /// `Tr(K·H)` over the H/S support → host f64 (PR3 tail; PR4 wants this
    /// extensive sum with an f64 final reduction, not one f32 scalar).
    pub fn trace_hk_to_f64(
        &self,
        nblock_hs: usize,
        h: &Buffer<f32>,
        k: &Buffer<f32>,
        hs_to_kT: &Buffer<i32>,
        partial: &Buffer<f32>,
        scratch_a: &Buffer<f32>,
        scratch_b: &Buffer<f32>,
        tail: &mut Vec<f32>,
    ) -> Result<f64> {
        let reduce_wg = self.config.reduce_wg as usize;
        let n_groups = div_ceil(nblock_hs * BS2, reduce_wg);
        let kern = &self.k_trace_hk;
        kern.set_arg(0, nblock_hs as u32).map_err(map_ocl_err)?;
        kern.set_arg(1, h).map_err(map_ocl_err)?;
        kern.set_arg(2, k).map_err(map_ocl_err)?;
        kern.set_arg(3, hs_to_kT).map_err(map_ocl_err)?;
        kern.set_arg(4, partial).map_err(map_ocl_err)?;
        unsafe {
            kern.cmd()
                .global_work_size(n_groups * reduce_wg)
                .local_work_size(reduce_wg)
                .enq()
                .map_err(map_ocl_err)?;
        }
        self.reduce_partials_f64(n_groups, partial, scratch_a, scratch_b, tail)
    }

    /// Enqueue `||X||_F²` of a values buffer into a 1-float device buffer (R12).
    pub fn frob_sq_to_dev(
        &self,
        n: usize,
        x: &Buffer<f32>,
        partial: &Buffer<f32>,
        scratch_a: &Buffer<f32>,
        scratch_b: &Buffer<f32>,
        output: &Buffer<f32>,
    ) -> Result<()> {
        let reduce_wg = self.config.reduce_wg as usize;
        let n_groups = div_ceil(n, reduce_wg);
        let kern = &self.k_frob_sq;
        kern.set_arg(0, n as u32).map_err(map_ocl_err)?;
        kern.set_arg(1, x).map_err(map_ocl_err)?;
        kern.set_arg(2, partial).map_err(map_ocl_err)?;
        unsafe {
            kern.cmd()
                .global_work_size(n_groups * reduce_wg)
                .local_work_size(reduce_wg)
                .enq()
                .map_err(map_ocl_err)?;
        }
        self.reduce_to_output_dev(n_groups, partial, scratch_a, scratch_b, output)
    }

    /// Restrict values from a wider mask to a narrower one via a block map
    /// (out-block → in-block, −1 → zeros). Used for Z|M_K in K0 (R8b).
    pub fn restrict_dev(
        &self,
        nblock_out: usize,
        map: &Buffer<i32>,
        input: &Buffer<f32>,
        output: &Buffer<f32>,
    ) -> Result<()> {
        let k = &self.k_restrict;
        k.set_arg(0, nblock_out as u32).map_err(map_ocl_err)?;
        k.set_arg(1, map).map_err(map_ocl_err)?;
        k.set_arg(2, input).map_err(map_ocl_err)?;
        k.set_arg(3, output).map_err(map_ocl_err)?;
        unsafe {
            k.cmd()
                .global_work_size(nblock_out * BS2)
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Device-resident Frobenius norm of a values buffer.
    /// Uses `idempotency_err_dev` with a zero K buffer. Reads 1 scalar.
    pub fn frobenius_norm_dev(&self, nblock: usize, vals: &Buffer<f32>) -> Result<f32> {
        let zero = self.zero_f32(nblock * BS2)?;
        self.idempotency_err_dev(nblock, vals, &zero)
    }

    /// Device-resident direct identity residual `||A-I||_F` (true Frobenius
    /// norm — `sqrt` applied on host) via the
    /// `bsr4_identity_residual_partial` kernel.  Avoids the catastrophic
    /// cancellation in `||A||² - 2·Tr(A) + N` when A ≈ I. Reads 1 scalar.
    ///
    /// Contract: returns ‖A−I‖_F, NOT its square. `identity_residual_to_dev`
    /// writes the *squared* norm into the output buffer; this function takes
    /// the square root. The N4 "NS residual failure" was this missing sqrt.
    pub fn identity_residual_norm_dev(
        &self,
        struct_: &GpuBsrStructure,
        a: &Buffer<f32>,
    ) -> Result<f32> {
        let reduce_wg = self.config.reduce_wg as usize;
        let reduce_len = div_ceil(struct_.nblock * BS2, reduce_wg);
        let partial = self.zero_f32(reduce_len)?;
        let scratch_a = self.zero_f32(reduce_len)?;
        let scratch_b = self.zero_f32(reduce_len)?;
        let output = self.zero_f32(1)?;
        self.identity_residual_to_dev(struct_, a, &partial, &scratch_a, &scratch_b, &output)?;
        let mut host = [0.0f32; 1];
        self.read_f32(&output, &mut host)?;
        Ok(host[0].sqrt())
    }

    // ------------------------------------------------------------------
    // GPT-5.6 #9: Device-side inf_norm, identity, scale.
    // These avoid downloading S and row_ptr/col_idx for NS Z0 init.
    // ------------------------------------------------------------------

    /// Compute ||A||_inf on the device (max absolute orbital-level row sum).
    /// Reads 1 scalar to host. Uses two kernels: row_abs_sum + reduce_max.
    pub fn inf_norm_dev(&self, struct_: &GpuBsrStructure, a: &Buffer<f32>) -> Result<f32> {
        let n_atom = struct_.n_atom;
        let n_orb = n_atom * BS;
        // Step 1: per-orbital absolute row sums.
        let row_sums = self.zero_f32(n_orb)?;
        let k = &self.k_row_abs_sum;
        k.set_arg(0, n_atom as u32).map_err(map_ocl_err)?;
        k.set_arg(1, &struct_.row_ptr).map_err(map_ocl_err)?;
        k.set_arg(2, &struct_.col_idx).map_err(map_ocl_err)?;
        k.set_arg(3, a).map_err(map_ocl_err)?;
        k.set_arg(4, &row_sums).map_err(map_ocl_err)?;
        unsafe {
            k.cmd().global_work_size(n_orb).enq().map_err(map_ocl_err)?;
        }
        // Step 2: max-reduce the row sums to a single scalar.
        let reduce_wg = self.config.reduce_wg as usize;
        let mut n = n_orb;
        let mut current = row_sums;
        loop {
            let n_groups = div_ceil(n, reduce_wg);
            let out = self.zero_f32(n_groups)?;
            let kr = &self.k_reduce_max;
            kr.set_arg(0, n as u32).map_err(map_ocl_err)?;
            kr.set_arg(1, &current).map_err(map_ocl_err)?;
            kr.set_arg(2, &out).map_err(map_ocl_err)?;
            unsafe {
                kr.cmd()
                    .global_work_size(n_groups * reduce_wg)
                    .local_work_size(reduce_wg)
                    .enq()
                    .map_err(map_ocl_err)?;
            }
            current = out;
            n = n_groups;
            if n <= 1 {
                break;
            }
        }
        let mut host = [0.0f32; 1];
        self.read_f32(&current, &mut host)?;
        Ok(host[0])
    }

    /// Build identity matrix on the device into `values` (on the given
    /// structure). **Writes every structural entry** — diagonal blocks get I,
    /// all other entries get 0 — so a cold restart never leaves stale
    /// off-diagonal values in a persistent buffer (second review R6).
    /// Uses `diag_flag` — no host download of row_ptr/col_idx.
    pub fn build_identity_dev(
        &self,
        struct_: &GpuBsrStructure,
        values: &Buffer<f32>,
    ) -> Result<()> {
        let nblock = struct_.nblock;
        let k = &self.k_build_identity;
        k.set_arg(0, nblock as u32).map_err(map_ocl_err)?;
        k.set_arg(1, &struct_.diag_flag).map_err(map_ocl_err)?;
        k.set_arg(2, values).map_err(map_ocl_err)?;
        unsafe {
            k.cmd()
                .global_work_size(nblock * BS2)
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Scale all elements of a BSR4 values buffer by `alpha` on the device.
    pub fn scale_dev(&self, nblock: usize, alpha: f32, values: &Buffer<f32>) -> Result<()> {
        let total = nblock * BS2;
        let k = &self.k_scale;
        k.set_arg(0, nblock as u32).map_err(map_ocl_err)?;
        k.set_arg(1, alpha).map_err(map_ocl_err)?;
        k.set_arg(2, values).map_err(map_ocl_err)?;
        unsafe {
            k.cmd().global_work_size(total).enq().map_err(map_ocl_err)?;
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // GPT-5.6 #19: Device-side Gershgorin spectral bounds.
    // ------------------------------------------------------------------

    /// Compute Gershgorin spectral bounds (emin, emax) of a BSR4 matrix
    /// on the device. Reads 2 scalars to host. No matrix download.
    pub fn gershgorin_bounds_dev(
        &self,
        struct_: &GpuBsrStructure,
        values: &Buffer<f32>,
    ) -> Result<(f32, f32)> {
        let n_atom = struct_.n_atom;
        let n_orb = n_atom * BS;
        // Step 1: per-orbital Gershgorin bounds.
        let emin_partial = self.zero_f32(n_orb)?;
        let emax_partial = self.zero_f32(n_orb)?;
        let k = &self.k_gershgorin_partial;
        k.set_arg(0, n_atom as u32).map_err(map_ocl_err)?;
        k.set_arg(1, &struct_.row_ptr).map_err(map_ocl_err)?;
        k.set_arg(2, &struct_.col_idx).map_err(map_ocl_err)?;
        k.set_arg(3, values).map_err(map_ocl_err)?;
        k.set_arg(4, &struct_.diag_flag).map_err(map_ocl_err)?;
        k.set_arg(5, &emin_partial).map_err(map_ocl_err)?;
        k.set_arg(6, &emax_partial).map_err(map_ocl_err)?;
        unsafe {
            k.cmd().global_work_size(n_orb).enq().map_err(map_ocl_err)?;
        }
        // Step 2: reduce emin (min) and emax (max) to single scalars.
        let emin = self.reduce_min_dev(n_orb, &emin_partial)?;
        let emax = self.reduce_max_scalar_dev(n_orb, &emax_partial)?;
        Ok((emin, emax))
    }

    /// Gershgorin bounds with caller-owned buffers — no allocation.
    /// `emin_partial`/`emax_partial` need `n_atom*BS` floats; `scratch_a/b`
    /// need `ceil(n_orb/reduce_wg)`; `emin_out`/`emax_out` are 1 float each.
    /// Caller reads the two scalar outputs.
    pub fn gershgorin_to_dev(
        &self,
        struct_: &GpuBsrStructure,
        values: &Buffer<f32>,
        emin_partial: &Buffer<f32>,
        emax_partial: &Buffer<f32>,
        scratch_a: &Buffer<f32>,
        scratch_b: &Buffer<f32>,
        emin_out: &Buffer<f32>,
        emax_out: &Buffer<f32>,
    ) -> Result<()> {
        let n_orb = struct_.n_atom * BS;
        let k = &self.k_gershgorin_partial;
        k.set_arg(0, struct_.n_atom as u32).map_err(map_ocl_err)?;
        k.set_arg(1, &struct_.row_ptr).map_err(map_ocl_err)?;
        k.set_arg(2, &struct_.col_idx).map_err(map_ocl_err)?;
        k.set_arg(3, values).map_err(map_ocl_err)?;
        k.set_arg(4, &struct_.diag_flag).map_err(map_ocl_err)?;
        k.set_arg(5, emin_partial).map_err(map_ocl_err)?;
        k.set_arg(6, emax_partial).map_err(map_ocl_err)?;
        unsafe {
            k.cmd().global_work_size(n_orb).enq().map_err(map_ocl_err)?;
        }
        self.reduce_minmax_to_dev(n_orb, emin_partial, scratch_a, scratch_b, emin_out, false)?;
        self.reduce_minmax_to_dev(n_orb, emax_partial, scratch_a, scratch_b, emax_out, true)?;
        Ok(())
    }

    /// Ping-pong min/max reduction into a caller-owned 1-float output
    /// (no allocation — used inside the workspace's persistent buffers).
    fn reduce_minmax_to_dev(
        &self,
        mut n: usize,
        input: &Buffer<f32>,
        scratch_a: &Buffer<f32>,
        scratch_b: &Buffer<f32>,
        output: &Buffer<f32>,
        is_max: bool,
    ) -> Result<()> {
        let reduce_wg = self.config.reduce_wg as usize;
        let kern = if is_max {
            &self.k_reduce_max
        } else {
            &self.k_reduce_min
        };
        let mut current = input;
        let mut use_a = true;
        loop {
            let n_groups = div_ceil(n, reduce_wg);
            let out = if n_groups == 1 {
                output
            } else if use_a {
                scratch_a
            } else {
                scratch_b
            };
            kern.set_arg(0, n as u32).map_err(map_ocl_err)?;
            kern.set_arg(1, current).map_err(map_ocl_err)?;
            kern.set_arg(2, out).map_err(map_ocl_err)?;
            unsafe {
                kern.cmd()
                    .global_work_size(n_groups * reduce_wg)
                    .local_work_size(reduce_wg)
                    .enq()
                    .map_err(map_ocl_err)?;
            }
            if n_groups == 1 {
                return Ok(());
            }
            current = out;
            use_a = !use_a;
            n = n_groups;
        }
    }

    /// Device-side min reduction to a single scalar. Reads 1 float to host.
    fn reduce_min_dev(&self, mut n: usize, input: &Buffer<f32>) -> Result<f32> {
        let reduce_wg = self.config.reduce_wg as usize;
        let mut current = input.clone();
        while n > 1 {
            let n_groups = div_ceil(n, reduce_wg);
            let out = self.zero_f32(n_groups)?;
            let k = &self.k_reduce_min;
            k.set_arg(0, n as u32).map_err(map_ocl_err)?;
            k.set_arg(1, &current).map_err(map_ocl_err)?;
            k.set_arg(2, &out).map_err(map_ocl_err)?;
            unsafe {
                k.cmd()
                    .global_work_size(n_groups * reduce_wg)
                    .local_work_size(reduce_wg)
                    .enq()
                    .map_err(map_ocl_err)?;
            }
            current = out;
            n = n_groups;
        }
        let mut host = [0.0f32; 1];
        self.read_f32(&current, &mut host)?;
        Ok(host[0])
    }

    /// Device-side max reduction to a single scalar. Reads 1 float to host.
    fn reduce_max_scalar_dev(&self, mut n: usize, input: &Buffer<f32>) -> Result<f32> {
        let reduce_wg = self.config.reduce_wg as usize;
        let mut current = input.clone();
        while n > 1 {
            let n_groups = div_ceil(n, reduce_wg);
            let out = self.zero_f32(n_groups)?;
            let k = &self.k_reduce_max;
            k.set_arg(0, n as u32).map_err(map_ocl_err)?;
            k.set_arg(1, &current).map_err(map_ocl_err)?;
            k.set_arg(2, &out).map_err(map_ocl_err)?;
            unsafe {
                k.cmd()
                    .global_work_size(n_groups * reduce_wg)
                    .local_work_size(reduce_wg)
                    .enq()
                    .map_err(map_ocl_err)?;
            }
            current = out;
            n = n_groups;
        }
        let mut host = [0.0f32; 1];
        self.read_f32(&current, &mut host)?;
        Ok(host[0])
    }

    /// Device-resident spectral bounds of B = Z·H with fractional padding.
    /// Computes B on device, then Gershgorin bounds on device, reads only
    /// 2 scalars (emin, emax) to host. No matrix download.
    ///
    /// `b` must be a preallocated scratch buffer on `t_struct` for B = Z·H.
    pub fn spectral_bounds_dev(
        &self,
        z: &GpuBsrMatrix,
        h: &GpuBsrMatrix,
        b: &GpuBsrMatrix,
        padding: f32,
    ) -> Result<(f32, f32)> {
        // B = Z·H on device (generic SpGEMM — Z·H not symmetric).
        self.spgemm_masked_dev(z, h, b)?;
        let (mut emin, mut emax) = self.gershgorin_bounds_dev(&b.struct_, &b.values)?;
        let span = (emax - emin).abs() * padding;
        emin -= span;
        emax += span;
        Ok((emin, emax))
    }

    /// Device-resident K0 construction:
    ///
    ///   K₀ = (εmax·Z - Z·H·Z) / (εmax - εmin)
    ///
    /// All products on device, no host roundtrip. Uses preallocated
    /// scratch buffers:
    /// - `b`: scratch for B = Z·H (on t_struct)
    /// - `a`: scratch for A = B·Z (on k_struct)
    /// - `k0`: output K0 (on k_struct)
    ///
    /// Returns nothing — K0 is written into `k0.values`. Caller should
    /// symmetrize if needed.
    pub fn build_k0_dev(
        &self,
        z: &GpuBsrMatrix,
        h: &GpuBsrMatrix,
        b: &GpuBsrMatrix,
        a: &GpuBsrMatrix,
        k0: &GpuBsrMatrix,
        emin: f32,
        emax: f32,
    ) -> Result<()> {
        let delta = (emax - emin).max(1e-12);
        let alpha_k = emax / delta;
        let beta_k = -1.0 / delta;

        // B = Z·H on device (generic SpGEMM — Z·H not symmetric).
        self.spgemm_masked_dev(z, h, b)?;

        // A = B·Z on device (Bsym — Z symmetric right operand).
        self.spgemm_bsym_dev(b, z, a)?;

        // K₀ = alpha_k * Z + beta_k * A  (axpby)
        let nblock = z.struct_.nblock;
        self.axpby_dev(nblock, alpha_k, &z.values, beta_k, &a.values, &k0.values)?;

        // Symmetrize K0.
        self.symmetrize_dev(nblock, &k0.struct_.transpose_block, &k0.values)?;

        Ok(())
    }

    /// Device-resident Newton-Schulz / Hotelling iteration for sparse
    /// approximate inverse:
    ///
    ///   Z_{n+1} = 2 Z_n - Z_n S Z_n
    ///
    /// with Z₀ = α·I, α = 1/||S||_∞.
    ///
    /// All matrices stay on the GPU for the entire loop. Per iteration:
    ///   T = Z·S          (spgemm_bsym_dev — 0 transfers)
    ///   ||I-T||_F        (identity_residual_norm_dev — 1 scalar read)
    ///   R_Z = ||I-T||_F / sqrt(N_orb)  (host)
    ///   Q = T·Z          (spgemm_bsym_dev — 0 transfers)
    ///   Znew = 2·Z - Q   (axpby_dev — 0 transfers)
    ///   symmetrize(Znew) (symmetrize_dev — 0 transfers)
    ///   swap(Z, Znew)
    ///
    /// 2 SpGEMMs, 1 scalar read per iteration. No matrix host transfers.
    /// Returns (Z_host, final_R_Z, iterations).
    pub fn newton_schulz_inverse_dev(
        &self,
        s: &GpuBsrMatrix,
        k_struct: &Arc<GpuBsrStructure>,
        t_struct: &Arc<GpuBsrStructure>,
        max_iter: usize,
        tol: f32,
        stall: usize,
    ) -> Result<(Bsr4Matrix, f32, usize)> {
        let n_atom = s.struct_.n_atom;
        let n_orb = (n_atom * BS) as f32;
        let nblock = k_struct.nblock;

        // GPT-5.6 #9: Z₀ = α·I on M_K, α = 1/||S||_∞.
        // ||S||_∞ and identity construction happen entirely on the device —
        // no S download, no row_ptr/col_idx download, no host identity build.
        let s_inf = self.inf_norm_dev(&s.struct_, &s.values)?;
        if !s_inf.is_finite() || s_inf < 1e-30 {
            return Err(DftbError::InvalidInput(format!(
                "Newton-Schulz Z0 init: ||S||_inf = {s_inf:e} is non-finite or near-zero"
            )));
        }
        let alpha = 1.0 / s_inf;

        // Allocate persistent device buffers: Z, Znew, T, Q.
        let mut z = GpuBsrMatrix::zero(self, k_struct)?;
        let mut znew = GpuBsrMatrix::zero(self, k_struct)?;
        let t = GpuBsrMatrix::zero(self, t_struct)?;
        let q = GpuBsrMatrix::zero(self, k_struct)?;

        // Build identity on device, then scale by alpha.
        self.build_identity_dev(k_struct, &z.values)?;
        self.scale_dev(nblock, alpha, &z.values)?;

        let mut prev_rz = f32::INFINITY;
        let mut stall_count = 0;
        let mut iter_done = 0;

        for iter in 0..max_iter {
            iter_done = iter + 1;
            // T = Z·S (Bsym: S symmetric)
            self.spgemm_bsym_dev(&z, s, &t)?;

            // R_Z = ||I - T||_F / sqrt(N_orb) — direct identity residual,
            // avoids catastrophic cancellation in ||T||² - 2·Tr(T) + N.
            let rz = self.identity_residual_norm_dev(t_struct, &t.values)? / n_orb.sqrt();

            println!("  Newton-Schulz-dev iter {iter}: R_Z = {rz:e}");

            if rz < tol {
                let z_out = z.to_host(self)?;
                return Ok((z_out, rz, iter_done));
            }
            if iter > 0 && rz > 0.9 * prev_rz {
                stall_count += 1;
                if stall_count >= stall {
                    println!("  Newton-Schulz-dev stalled after {iter_done} iters, R_Z = {rz:e}");
                    let z_out = z.to_host(self)?;
                    return Err(DftbError::InvalidInput(format!(
                        "Newton-Schulz did not converge: stalled after {iter_done} iters, R_Z={rz:e} (tol={tol:e})"
                    )));
                }
            } else {
                stall_count = 0;
            }
            prev_rz = rz;

            // Q = T·Z (Bsym: Z symmetric)
            self.spgemm_bsym_dev(&t, &z, &q)?;

            // Znew = 2*Z - Q
            self.axpby_dev(nblock, 2.0, &z.values, -1.0, &q.values, &znew.values)?;

            // Symmetrize Znew in place.
            self.symmetrize_dev(nblock, &k_struct.transpose_block, &znew.values)?;

            // Swap Z and Znew.
            std::mem::swap(&mut z.values, &mut znew.values);
        }

        // Final residual — direct identity residual, no cancellation.
        self.spgemm_bsym_dev(&z, s, &t)?;
        let rz = self.identity_residual_norm_dev(t_struct, &t.values)? / n_orb.sqrt();
        let z_out = z.to_host(self)?;
        Err(DftbError::InvalidInput(format!(
            "Newton-Schulz did not converge: exhausted {max_iter} iters, final R_Z={rz:e} (tol={tol:e})"
        )))
    }
}

// ============================================================================
// Persistent sparse purification workspace (P0-D)
//
// All matrices stay on the GPU for the entire purification loop. The only
// host transfer per iteration is a single scalar `Tr(KS)` for the TC2 branch
// decision and optionally `R_I` for convergence checking.
// ============================================================================

/// Persistent device-resident workspace for TC2 / Newton–Schulz purification.
///
/// All buffers are allocated once at construction and reused for every
/// iteration. The structures (`k_struct`, `t_struct`) are shared `Arc`s
/// uploaded once. Kernel handles are borrowed from `SparseBsr4Gpu`.
///
/// See GPU_Optimization.chat.md §17–§19, §31.6 for the design rationale.
pub struct SparsePurifyWorkspace {
    /// Shared GPU runtime + cached kernels.
    gpu: SparseBsr4Gpu,
    /// Immutable structure for K, Q, Knew (all share the K mask).
    k_struct: Arc<GpuBsrStructure>,
    /// Immutable structure for T = K·S (the product mask, possibly different
    /// from K mask).
    t_struct: Arc<GpuBsrStructure>,
    /// S values (constant during purification).
    s: GpuBsrMatrix,
    /// K current values (on k_struct).
    k: GpuBsrMatrix,
    /// Knew output (on k_struct).
    knew: GpuBsrMatrix,
    /// T = K·S intermediate (on t_struct).
    t: GpuBsrMatrix,
    /// Q = T·K = KSK (on k_struct).
    q: GpuBsrMatrix,
    /// 1-float buffer for Tr(KS) — written by reduction, read to host for
    /// the TC2 branch decision.
    trace_buf: Buffer<f32>,
    /// 1-float device residual buffer.
    residual_buf: Buffer<f32>,
    /// Scratch buffer for reductions (reused across iterations).
    reduce_partial: Buffer<f32>,
    reduce_a: Buffer<f32>,
    reduce_b: Buffer<f32>,
    /// Physical orbitals per atom — masks the padded BSR4 lanes in the
    /// masked trace/mulliken kernels (second review R14).
    n_orb_buf: Buffer<u32>,
    /// Number of occupied orbitals.
    nocc: f32,
    /// P4: Precomputed symbolic plans for the two recurring SpGEMMs.
    /// Built once at construction, reused across all TC2 iterations.
    /// plan_ks: T = K·S (A=K on k_mask, B=S on s_mask, C=T on t_mask)
    /// plan_tk: Q = T·K (A=T on t_mask, B=K on k_mask, C=Q on k_mask)
    plan_ks: Option<SpgemmPlanGpu>,
    plan_tk: Option<SpgemmPlanGpu>,
}

impl SparsePurifyWorkspace {
    /// Build a workspace from initial host matrices. `k0` and `s` must already
    /// be on their respective masks (`k_mask` for K, `s_mask` for S). The
    /// `t_mask` is the product mask `M_T = M_K ∘ M_HS`.
    ///
    /// **All structures and values are uploaded once here and never
    /// re-uploaded during purification.**
    ///
    /// P4: Symbolic SpGEMM plans for the two recurring products (K·S and
    /// T·K) are built here and reused across all TC2 iterations. If plan
    /// building fails (e.g., row degree overflow), the workspace falls
    /// back to the runtime intersection kernel.
    pub fn new(
        gpu: SparseBsr4Gpu,
        k0: &Bsr4Matrix,
        s: &Bsr4Matrix,
        k_mask: &(Vec<u32>, Vec<u32>),
        t_mask: &(Vec<u32>, Vec<u32>),
        n_orb: &[u8],
        nocc: f32,
    ) -> Result<Self> {
        if n_orb.len() != k0.n_atom {
            return Err(DftbError::InvalidInput(format!(
                "SparsePurifyWorkspace::new: n_orb len {} != n_atom {}",
                n_orb.len(),
                k0.n_atom
            )));
        }
        let n_orb_u32: Vec<u32> = n_orb.iter().map(|&n| n as u32).collect();
        let n_orb_buf = gpu.buf_u32(&n_orb_u32)?;
        let k_struct = Arc::new(GpuBsrStructure::new(&gpu, k0.n_atom, k_mask)?);
        let t_struct = Arc::new(GpuBsrStructure::new(&gpu, k0.n_atom, t_mask)?);

        // S lives on its own structure (which may differ from K). For TC2,
        // S is the right operand in T=K·S and must have its own structure.
        // However, the SpGEMM kernel reads B's row_ptr/col_idx from B's
        // structure, so S needs its own GpuBsrStructure.
        let s_struct = Arc::new(GpuBsrStructure::new(
            &gpu,
            s.n_atom,
            &(s.row_ptr.clone(), s.col_idx.clone()),
        )?);
        let s_mat = GpuBsrMatrix {
            struct_: s_struct,
            values: gpu.buf_f32(&s.values)?,
        };

        let k = GpuBsrMatrix {
            struct_: k_struct.clone(),
            values: gpu.buf_f32(&k0.values)?,
        };
        let knew = GpuBsrMatrix::zero(&gpu, &k_struct)?;
        let t = GpuBsrMatrix::zero(&gpu, &t_struct)?;
        let q = GpuBsrMatrix::zero(&gpu, &k_struct)?;

        let trace_buf = gpu.zero_f32(1)?;
        let residual_buf = gpu.zero_f32(1)?;
        let nrow = k0.n_atom;
        let reduce_wg = gpu.config().reduce_wg as usize;
        let reduce_len = div_ceil(nrow.max(k_struct.nblock * BS2), reduce_wg);
        let reduce_partial = gpu.zero_f32(reduce_len)?;
        let reduce_a = gpu.zero_f32(reduce_len)?;
        let reduce_b = gpu.zero_f32(reduce_len)?;

        // P4: Build symbolic plans for the two recurring SpGEMMs.
        // Plan for T = K·S: A=K (k_mask), B=S (s_mask, sym), C=T (t_mask).
        // Plan for Q = T·K: A=T (t_mask), B=K (k_mask, sym), C=Q (k_mask).
        // SC3 (manifest §15.9): plan failure is a hard error — `None` (the
        // intersection kernel) only via the explicit SPARSE_PLANS=0 toggle.
        let plans_on = sparse_plans_enabled();
        let plan_ks = if plans_on {
            let k_dummy =
                Bsr4Matrix::from_structure(k0.n_atom, k_mask.0.clone(), k_mask.1.clone())?;
            let s_dummy =
                Bsr4Matrix::from_structure(s.n_atom, s.row_ptr.clone(), s.col_idx.clone())?;
            let plan = crate::methods::sparse::bsr4::build_spgemm_plan_bsym(&k_dummy, &s_dummy, t_mask)
                .map_err(|e| DftbError::InvalidInput(format!("plan_ks build failed (plans are mandatory in production — fix the mask or set RUST_DFTB_SPARSE_PLANS=0 for diagnostic intersection mode): {e}")))?;
            Some(
                gpu.upload_plan(&plan)
                    .map_err(|e| DftbError::InvalidInput(format!("plan_ks upload failed: {e}")))?,
            )
        } else {
            None
        };
        let plan_tk = if plans_on {
            let t_dummy =
                Bsr4Matrix::from_structure(k0.n_atom, t_mask.0.clone(), t_mask.1.clone())?;
            let k_dummy =
                Bsr4Matrix::from_structure(k0.n_atom, k_mask.0.clone(), k_mask.1.clone())?;
            let plan =
                crate::methods::sparse::bsr4::build_spgemm_plan_bsym(&t_dummy, &k_dummy, k_mask)
                    .map_err(|e| {
                        DftbError::InvalidInput(format!(
                            "plan_tk build failed (plans are mandatory in production): {e}"
                        ))
                    })?;
            Some(
                gpu.upload_plan(&plan)
                    .map_err(|e| DftbError::InvalidInput(format!("plan_tk upload failed: {e}")))?,
            )
        } else {
            None
        };

        Ok(Self {
            gpu,
            k_struct,
            t_struct,
            s: s_mat,
            k,
            knew,
            t,
            q,
            trace_buf,
            residual_buf,
            reduce_partial,
            reduce_a,
            reduce_b,
            n_orb_buf,
            nocc,
            plan_ks,
            plan_tk,
        })
    }

    /// Run one TC2 purification step on the device:
    ///
    /// ```text
    /// T = K·S          (SpGEMM #1, Bsym)
    /// Q = T·K          (SpGEMM #2, Bsym)
    /// n = Tr(T)        (reduction → 1 scalar to host)
    /// Knew = Q if n > Nocc else 2K−Q
    /// swap(K, Knew)
    /// ```
    ///
    /// **Exactly 2 SpGEMMs, zero matrix host transfers, 1 scalar read.**
    /// No `Kernel::builder()`, no `Buffer::builder()`, no `finish()` between
    /// kernels (only before the scalar read).
    ///
    /// Returns `Tr(KS)` for this iteration.
    fn tc2_products_dev(&mut self, with_residual: bool) -> Result<()> {
        // P4: Use symbolic plan if available; else fall back to intersection kernel.
        match &self.plan_ks {
            Some(plan) => self
                .gpu
                .spgemm_plan_bsym_dev(&self.k, &self.s, plan, &self.t)?,
            None => self.gpu.spgemm_bsym_dev(&self.k, &self.s, &self.t)?,
        }
        match &self.plan_tk {
            Some(plan) => self
                .gpu
                .spgemm_plan_bsym_dev(&self.t, &self.k, plan, &self.q)?,
            None => self.gpu.spgemm_bsym_dev(&self.t, &self.k, &self.q)?,
        }
        self.gpu.trace_ks_to_dev(
            &self.t_struct,
            &self.t.values,
            &self.n_orb_buf,
            &self.reduce_partial,
            &self.reduce_a,
            &self.reduce_b,
            &self.trace_buf,
        )?;
        if with_residual {
            self.gpu.idempotency_to_dev(
                self.k.struct_.nblock,
                &self.q.values,
                &self.k.values,
                &self.reduce_partial,
                &self.reduce_a,
                &self.reduce_b,
                &self.residual_buf,
            )?;
        }
        Ok(())
    }

    /// TC2 update with host-decided branch. `tc2_products_dev` must have
    /// run first so `trace_buf` holds Tr(KS); this reads that one scalar
    /// and decides the branch on the host (f32 read → f64 compare; this is
    /// the legacy path — the production workspace uses per-atom f64).
    fn tc2_update_dev(&mut self) -> Result<f32> {
        let mut tr = [0.0f32; 1];
        self.gpu.read_f32(&self.trace_buf, &mut tr)?;
        if !tr[0].is_finite() {
            return Err(DftbError::InvalidInput(format!(
                "TC2 trace is non-finite before update: Tr(KS)={}",
                tr[0]
            )));
        }
        let branch = (tr[0] as f64 > self.nocc as f64) as u32;
        let nblock = self.k.struct_.nblock;
        self.gpu.tc2_dev(
            nblock,
            &self.k.values,
            &self.q.values,
            branch,
            &self.knew.values,
        )?;
        self.gpu
            .symmetrize_dev(nblock, &self.k_struct.transpose_block, &self.knew.values)?;
        std::mem::swap(&mut self.k.values, &mut self.knew.values);
        Ok(tr[0])
    }

    pub fn tc2_step_dev(&mut self) -> Result<f32> {
        self.tc2_products_dev(false)?;
        self.tc2_update_dev()
    }

    /// Compute `R_I = ||KSK - K||_F` on the device. Q already contains KSK
    /// from the last `tc2_step_dev`. This reads 1 scalar to host.
    ///
    /// If `recompute_q` is true, recompute Q = T·K first (needed if called
    /// standalone without a preceding step).
    pub fn idempotency_err_dev(&self, recompute_q: bool) -> Result<f32> {
        let nblock = self.k.struct_.nblock;
        if recompute_q {
            // T = K·S, Q = T·K
            self.gpu.spgemm_bsym_dev(&self.k, &self.s, &self.t)?;
            self.gpu.spgemm_bsym_dev(&self.t, &self.k, &self.q)?;
        }
        self.gpu
            .idempotency_err_dev(nblock, &self.q.values, &self.k.values)
    }

    /// Compute `Tr(KS)` for the current K using the workspace's persistent
    /// buffers.  Requires `self.t` to already contain K·S (e.g. after
    /// `tc2_products_dev` or `idempotency_err_dev(true)`).  Reads 1 scalar.
    fn trace_ks_current_dev(&self) -> Result<f32> {
        self.gpu.trace_ks_to_dev(
            &self.t_struct,
            &self.t.values,
            &self.n_orb_buf,
            &self.reduce_partial,
            &self.reduce_a,
            &self.reduce_b,
            &self.trace_buf,
        )?;
        let mut tr = [0.0f32; 1];
        self.gpu.read_f32(&self.trace_buf, &mut tr)?;
        Ok(tr[0])
    }

    /// Run the full TC2 purification loop on the device. Returns
    /// `(K_final_host, final_R_I, final_Tr, iterations, history)`.
    ///
    /// **A2 fix (GPT-5.6 issue #3, manifest §4.7):** Residual is computed
    /// BEFORE the update, using the Q already computed from the 2 SpGEMMs.
    /// No extra KSK for convergence check. No per-iteration host sync.
    ///
    /// Normal iteration: 2 SpGEMMs, 0 host reads, 0 queue finish.
    /// Diagnostic iteration: 2 SpGEMMs + 2 cheap reductions + 1 combined
    /// scalar read (trace + residual).
    ///
    /// If residual < tol on a diagnostic iteration, returns OLD K without
    /// swapping to the unnecessary next iterate.
    pub fn tc2_purify_dev(
        &mut self,
        max_iter: usize,
        tol: f32,
        check_every: usize,
    ) -> Result<(Bsr4Matrix, f32, f32, usize, Vec<(usize, f32, f32)>)> {
        let mut history: Vec<(usize, f32, f32)> = Vec::new();
        let mut best_r_i = f32::INFINITY;
        let mut best_iter = 0usize;
        let mut last_tr = 0.0f32;
        let mut last_r_i = f32::INFINITY;

        for iter in 0..max_iter {
            // Compute T=K·S, Q=T·K=KSK, trace=Tr(T) on device.
            // On diagnostic iterations, also compute R_I=||Q-K|| on device.
            // Both use the SAME Q from the SAME 2 SpGEMMs — no extra products.
            let do_check = (iter % check_every == 0) || (iter == max_iter - 1);
            self.tc2_products_dev(do_check)?;

            if do_check {
                // Read 2 scalars: trace and residual (the only host sync).
                let mut tr = [0.0f32; 1];
                self.gpu.read_f32(&self.trace_buf, &mut tr)?;
                if !tr[0].is_finite() {
                    return Err(DftbError::InvalidInput(format!(
                        "TC2 trace non-finite at iter {iter}: Tr(KS)={}",
                        tr[0]
                    )));
                }
                let mut ri_sq = [0.0f32; 1];
                self.gpu.read_f32(&self.residual_buf, &mut ri_sq)?;
                let ri = ri_sq[0].sqrt();
                if !ri.is_finite() {
                    return Err(DftbError::InvalidInput(format!(
                        "TC2 residual non-finite at iter {iter}: R_I={}",
                        ri
                    )));
                }
                last_tr = tr[0];
                last_r_i = ri;
                println!(
                    "  TC2-dev iter {iter}: R_I={ri:e}  Tr(KS)={:.6}  (Nocc={})",
                    tr[0], self.nocc
                );
                history.push((iter, ri, tr[0]));
                if ri < best_r_i {
                    best_r_i = ri;
                    best_iter = iter;
                }

                // Convergence: return OLD K (before update) — it is already
                // good enough. No swap needed.
                if ri < tol {
                    if (tr[0] as f64 - self.nocc as f64).abs() <= tc2_trace_tol(self.nocc as f64) {
                        let k_host = self.k.to_host(&self.gpu)?;
                        return Ok((k_host, ri, tr[0], iter + 1, history));
                    }
                    println!(
                        "  TC2-dev R_I={ri:e} < tol but Tr(KS)={:.6} != Nocc={} (wrong-rank projector not accepted)",
                        tr[0], self.nocc
                    );
                }

                // Divergence detection.
                if ri > best_r_i * 10.0 && best_r_i < f32::INFINITY {
                    println!(
                        "  TC2-dev diverging at iter {iter}: R_I={ri:e} > 10×best={best_r_i:e}"
                    );
                    let k_host = self.k.to_host(&self.gpu)?;
                    return Err(DftbError::InvalidInput(format!(
                        "TC2 purification did not converge: diverged at iter {iter}, best R_I={best_r_i:e} at iter {best_iter} (tol={tol:e}, max_iter={max_iter})"
                    )));
                }
            }

            // Update K: Knew = TC2_branch(K, Q, trace, Nocc), symmetrize, swap.
            // trace_buf is already on device — no host read needed.
            self.tc2_update_dev()?;
        }

        // Exhausted max_iter without convergence.
        let k_host = self.k.to_host(&self.gpu)?;
        let final_r_i = if last_r_i.is_nan() || last_r_i.is_infinite() {
            // Never checked — compute now.
            self.idempotency_err_dev(true)?
        } else {
            last_r_i
        };
        let final_tr = if last_r_i.is_nan() || last_r_i.is_infinite() {
            self.gpu.spgemm_bsym_dev(&self.k, &self.s, &self.t)?;
            self.trace_ks_current_dev()?
        } else {
            last_tr
        };
        if best_r_i < final_r_i {
            println!(
                "  TC2-dev exhausted {} iters, best R_I={best_r_i:e} at iter {best_iter}",
                max_iter
            );
            Err(DftbError::InvalidInput(format!(
                "TC2 purification did not converge: exhausted {max_iter} iters, best R_I={best_r_i:e} at iter {best_iter} (tol={tol:e})"
            )))
        } else {
            Err(DftbError::InvalidInput(format!(
                "TC2 purification did not converge: exhausted {max_iter} iters, final R_I={final_r_i:e} (tol={tol:e})"
            )))
        }
    }

    /// Borrow the underlying GPU.
    pub fn gpu(&self) -> &SparseBsr4Gpu {
        &self.gpu
    }

    /// Read the current K back to host (blocking).
    pub fn k_to_host(&self) -> Result<Bsr4Matrix> {
        self.k.to_host(&self.gpu)
    }

    /// Read current Mulliken charges `q_A = 2*Tr_phys((KS)_AA)` from the
    /// device (physical lanes only, R14). Computes T=K·S first, then reads
    /// `n_atom` floats. Returns `(q_phys, q_dum)` — `q_dum` should be ~0.
    pub fn mulliken_dev(&mut self) -> Result<(Vec<f32>, Vec<f32>)> {
        // T = K·S
        self.gpu.spgemm_bsym_dev(&self.k, &self.s, &self.t)?;
        self.gpu
            .mulliken_dev(&self.t_struct, &self.t.values, &self.n_orb_buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::methods::dftb::forces::gamma_prime_full;
    use crate::methods::dftb::gamma::gamma_full;
    use crate::methods::sparse::harness::require_sparse_gpu;

    /// GPU tiled n-body γ/γ′ vs the CPU analytic reference (gamma_full /
    /// gamma_prime_full + scc_double_counting_force coefficient) on random
    /// atoms with two Hubbard-U species. Odd N exercises tile-tail padding.
    #[test]
    fn gamma_kernels_match_cpu() {
        const A2B: f64 = 1.889_726_133;
        let Some(gpu) = require_sparse_gpu() else {
            eprintln!("gamma_kernels_match_cpu: no sparse GPU — skipped");
            return;
        };
        let n = 313usize;
        let mut st = 0x9e3779b9u64;
        let mut rnd = || {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (st >> 33) as f64 / (1u64 << 33) as f64
        };
        let coords: Vec<[f64; 3]> = (0..n)
            .map(|_| [40.0 * rnd(), 40.0 * rnd(), 40.0 * rnd()])
            .collect();
        let us = [0.36f64, 0.419f64];
        let u: Vec<f64> = (0..n).map(|i| us[i % 2]).collect();
        let dq: Vec<f64> = (0..n).map(|_| 0.4 * (rnd() - 0.5)).collect();
        let mut xyzu = vec![0.0f32; 4 * n];
        for i in 0..n {
            xyzu[4 * i] = coords[i][0] as f32;
            xyzu[4 * i + 1] = coords[i][1] as f32;
            xyzu[4 * i + 2] = coords[i][2] as f32;
            xyzu[4 * i + 3] = u[i] as f32;
        }
        let dqf: Vec<f32> = dq.iter().map(|&x| x as f32).collect();
        let b_xyzu = gpu.buf_f32(&xyzu).unwrap();
        let b_dq = gpu.buf_f32(&dqf).unwrap();
        let b_v = gpu.zero_f32(n).unwrap();
        let b_f = gpu.zero_f32(4 * n).unwrap();
        gpu.gamma_v_dev(n, &b_xyzu, &b_dq, &b_v, 1).unwrap();
        gpu.gamma_f_dev(n, &b_xyzu, &b_dq, &b_f, 1).unwrap();
        let mut v = vec![0.0f32; n];
        let mut f = vec![0.0f32; 4 * n];
        gpu.read_f32(&b_v, &mut v).unwrap();
        gpu.read_f32(&b_f, &mut f).unwrap();

        let (mut ev, mut ef, mut vscale, mut fscale) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for i in 0..n {
            let mut vv = 0.0f64;
            let mut ff = [0.0f64; 3];
            for j in 0..n {
                let dx = coords[i][0] - coords[j][0];
                let dy = coords[i][1] - coords[j][1];
                let dz = coords[i][2] - coords[j][2];
                let r_ang = (dx * dx + dy * dy + dz * dz).sqrt();
                let r_b = r_ang * A2B;
                vv += gamma_full(r_b, u[i], u[j]) * dq[j];
                if r_ang >= 1.0e-2 {
                    let gp = gamma_prime_full(r_b, u[i], u[j]);
                    let c = -dq[i] * dq[j] * gp / r_b * A2B * A2B;
                    ff[0] += c * dx;
                    ff[1] += c * dy;
                    ff[2] += c * dz;
                }
            }
            ev = ev.max((v[i] as f64 - vv).abs());
            vscale = vscale.max(vv.abs());
            for c in 0..3 {
                ef = ef.max((f[4 * i + c] as f64 - ff[c]).abs());
                fscale = fscale.max(ff[c].abs());
            }
        }
        eprintln!(
            "gamma parity: max|dV|={ev:.3e} (|V|~{vscale:.2e})  max|dF|={ef:.3e} (|F|~{fscale:.2e})"
        );
        assert!(ev < 2e-5, "V parity failed: {ev:.3e}");
        assert!(ef < 1e-5, "F parity failed: {ef:.3e}");
    }
}
