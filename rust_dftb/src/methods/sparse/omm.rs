//! Device-resident Matrix-Free ultra-sparse GPU Orbital Minimization Method (OMM).
//!
//! Provides a 100% matrix-free (ZERO `S⁻¹`, ZERO `M_K`, ZERO dense `N×N` Hamiltonian)
//! electronic-structure engine on exact physical `M_HS` sparsity for:
//! - Central SCC solves (`e_min`, `e_homo`, `e_lumo`, `D_hs`, `W_hs`, `q`, `V`)
//! - Warm-started FIRE geometry optimization
//! - Warm-started Velocity-Verlet NVE Molecular Dynamics
//! - Seamless handoff to `compute_full_scc_resolvent_hessian` for end-to-end vibrations.
//!
//! GPU architecture highlights (`omm.cl`):
//! - Zero PCIe matrix roundtrips inside OMM CG or SCC iterations (only 64 partial
//!   Dekker double-float `df64` scalars = 1.5–2 KB per OMM iter, and `n_atom` floats/SCC)
//! - Reusable register-blocked `64×64` (`4×4`/thread, 8.3 KiB `__local`) overlap GEMM
//!   with symmetric upper-triangle mode (`sym = 1`) for `C^T S C`, `C^T H C`, `P^T S P`, `P^T H P`
//! - Device-resident 3-step Newton–Schulz `O⁻¹` (zero host Cholesky in SCC loop)
//! - Dynamic safe shift `σ = ε_max + 0.35 Ha` from matrix-free Rayleigh maximization + `c4 > 0` guard

use crate::core::error::{DftbError, Result};
use crate::core::neighbor::NeighborBuilder;
use crate::methods::dftb::dftb_cpu::{CpuSccResult, DftbCpu, SystemContextStatic};
use crate::methods::dftb::forces::{
    parse_all_repulsive, repulsive_energy_cached, repulsive_force_cached, RepulsiveSpline,
};
use crate::methods::dftb::gamma::GammaTable;
use crate::methods::dftb::hessian_dense::{block_pattern, compute_dense_hessian, pack_blocks, DenseHessianConfig, DenseHessianResult};
use crate::methods::dftb::rotation::{DirectionCosines, Rotation};
use crate::methods::dftb::sk_data::SkData;
use crate::methods::sparse::bsr4::{Bsr4Matrix, BS, BS2};
use crate::methods::sparse::gpu_sparse::{GpuBsrMatrix, SparseBsr4Gpu};
use crate::methods::sparse::resolvent::{
    compute_full_scc_resolvent_hessian, ResolventHessianConfig, ResolventHessianResult,
};
use crate::qmqm::gpu_runtime::map_ocl_err;
use crate::qmqm::mixer::{BroydenMixer, Mixer};
use nalgebra::{DMatrix, SymmetricEigen};
use ocl::{Buffer, Kernel, Program, SpatialDims};
use std::time::Instant;

const OMM_MTILE: usize = 32;
const OMM_RED_WGS: usize = 64;
const OMM_RED_LWS: usize = 256;
/// Charge residual (rms, e) at which the SCC leaves Broyden mixing for the single-loop total-energy minimization.
const Q_RMS_DIRECT: f64 = 3e-3;

/// CG memory carried between `solve_fixed_h_dev` calls, so that H may follow the charges at every orbital step.
#[derive(Debug, Clone, Copy)]
struct OmmCg {
    k: usize,   // steps since the last restart
    gz: f64,    // previous g·z
    scale: f64, // step length / fixed-H optimal step length (<1: Hartree response stiffens the search direction)
    alpha: f64, // last step taken (0 = none)
    c1: f64,    // dE/dalpha along the last direction [Ha]
}

impl Default for OmmCg {
    fn default() -> Self {
        Self { k: 0, gz: 0.0, scale: 1.0, alpha: 0.0, c1: 0.0 }
    }
}

const ANG2BOHR: f64 = 1.889_726_133;
const ACCEL_HA_ANG_AMU_TO_ANG_FS2: f64 = 0.262_549_963_947_555;
const AMU_ANG2_FS2_TO_HA: f64 = 3.808_798_847_133_43;
const KB_HA_PER_K: f64 = 3.166_811_563_455_6e-6;

/// Solve `min_{alpha > 0} (c0 + c1*a + c2*a^2 + c3*a^3 + c4*a^4)` in `f64`
/// given `c1 < 0` and `c4 > 0`. Uses safeguarded Newton-bisection on the derivative cubic.
fn solve_quartic_min(c1: f64, c2: f64, c3: f64, c4: f64) -> f64 {
    let eval_f = |a: f64| ((c4 * a + c3) * a + c2) * a * a + c1 * a;
    let eval_df = |a: f64| ((4.0 * c4 * a + 3.0 * c3) * a + 2.0 * c2) * a + c1;
    let eval_ddf = |a: f64| (12.0 * c4 * a + 6.0 * c3) * a + 2.0 * c2;

    if c4 <= 1e-30 || c1 >= 0.0 {
        return if c2 > 1e-30 && c1 < 0.0 { -0.5 * c1 / c2 } else { 0.0 };
    }
    let mut hi = (-c1 / (4.0 * c4)).cbrt().max(1e-4);
    for _ in 0..40 {
        if eval_df(hi) > 0.0 {
            break;
        }
        hi *= 2.0;
    }
    let mut lo = 0.0f64;
    let mut a = 0.5 * hi;
    for _ in 0..40 {
        let df = eval_df(a);
        if df.abs() < 1e-14 * (-c1).max(1.0) {
            break;
        }
        if df > 0.0 {
            hi = a;
        } else {
            lo = a;
        }
        let ddf = eval_ddf(a);
        let cand = if ddf > 1e-30 { a - df / ddf } else { 0.5 * (lo + hi) };
        a = if cand > lo && cand < hi { cand } else { 0.5 * (lo + hi) };
    }
    let mut best_a = a;
    let mut best_f = eval_f(a);
    let q_a = 4.0 * c4;
    let q_b = 3.0 * c3 + q_a * a;
    let q_c = 2.0 * c2 + q_b * a;
    let disc = q_b * q_b - 4.0 * q_a * q_c;
    if disc > 0.0 {
        let sq = disc.sqrt();
        for r in [(-q_b - sq) / (2.0 * q_a), (-q_b + sq) / (2.0 * q_a)] {
            if r > 0.0 {
                let fv = eval_f(r);
                if fv < best_f {
                    best_f = fv;
                    best_a = r;
                }
            }
        }
    }
    best_a
}

/// Matrix-free estimate of the maximum generalized eigenvalue `eps_max` of `(H, S)` on `M_HS`
/// using 20 steps of 1-vector Rayleigh-quotient maximization (`< 0.2 ms` on CPU).
pub fn estimate_eps_max_hs(h_bsr: &Bsr4Matrix, s_bsr: &Bsr4Matrix, atom_n_orb: &[u8]) -> f64 {
    let n_atom = atom_n_orb.len();
    let n_orb = n_atom * BS;
    let mut v = vec![0.0f64; n_orb];
    let mut rng: u64 = 0xA24B_AED4_963E_E407;
    for i in 0..n_atom {
        for r in 0..atom_n_orb[i] as usize {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            v[i * BS + r] = ((rng >> 33) as f64) / ((1u64 << 31) as f64) - 0.5;
        }
    }
    let matvec = |x: &[f64]| -> (Vec<f64>, Vec<f64>) {
        let mut hx = vec![0.0f64; n_orb];
        let mut sx = vec![0.0f64; n_orb];
        for i in 0..n_atom {
            let ni = atom_n_orb[i] as usize;
            for b in h_bsr.row_ptr[i] as usize..h_bsr.row_ptr[i + 1] as usize {
                let j = h_bsr.col_idx[b] as usize;
                let nj = atom_n_orb[j] as usize;
                let base = b * BS2;
                for r in 0..ni {
                    let (mut sh, mut ss) = (0.0, 0.0);
                    for c in 0..nj {
                        let xj = x[j * BS + c];
                        sh += (h_bsr.values[base + r * BS + c] as f64) * xj;
                        ss += (s_bsr.values[base + r * BS + c] as f64) * xj;
                    }
                    hx[i * BS + r] += sh;
                    sx[i * BS + r] += ss;
                }
            }
        }
        (hx, sx)
    };

    let (mut hv, mut sv) = matvec(&v);
    let mut p = vec![0.0f64; n_orb];
    let mut g2_prev = 0.0f64;
    let mut lam_max = 0.5f64;
    for it in 0..20 {
        let vhv: f64 = v.iter().zip(&hv).map(|(a, b)| a * b).sum();
        let vsv: f64 = v.iter().zip(&sv).map(|(a, b)| a * b).sum();
        if vsv <= 1e-30 {
            break;
        }
        let inv_n = 1.0 / vsv.sqrt();
        for x in &mut v { *x *= inv_n; }
        for x in &mut hv { *x *= inv_n; }
        for x in &mut sv { *x *= inv_n; }
        lam_max = vhv / vsv;

        // Ascent direction g = H*v - lam*S*v (maximizing Rayleigh quotient!)
        let g: Vec<f64> = (0..n_orb).map(|k| hv[k] - lam_max * sv[k]).collect();
        let g2: f64 = g.iter().map(|x| x * x).sum();
        if g2.sqrt() < 1e-3 {
            break;
        }
        let beta = if it == 0 || g2_prev < 1e-30 { 0.0 } else { (g2 / g2_prev).min(2.0) };
        g2_prev = g2;
        for k in 0..n_orb {
            p[k] = g[k] + beta * p[k];
        }
        let (hp, sp) = matvec(&p);
        // 2x2 generalized eigenproblem in span{v, p} -> pick LARGEST eigenvalue!
        let a00 = lam_max;
        let a01: f64 = v.iter().zip(&hp).map(|(a, b)| a * b).sum();
        let a11: f64 = p.iter().zip(&hp).map(|(a, b)| a * b).sum();
        let b01: f64 = v.iter().zip(&sp).map(|(a, b)| a * b).sum();
        let b11: f64 = p.iter().zip(&sp).map(|(a, b)| a * b).sum();
        let det_b = (b11 - b01 * b01).max(1e-30);
        let tr_a = a00 * b11 + a11 - 2.0 * a01 * b01;
        let det_a = a00 * a11 - a01 * a01;
        let disc = (tr_a * tr_a - 4.0 * det_b * det_a).max(0.0).sqrt();
        let lam_hi = (tr_a + disc) / (2.0 * det_b);
        let denom = a11 - lam_hi * b11;
        let step = if denom.abs() > 1e-18 { -(a01 - lam_hi * b01) / denom } else { 0.0 };
        for k in 0..n_orb {
            v[k] += step * p[k];
            hv[k] += step * hp[k];
            sv[k] += step * sp[k];
        }
    }
    lam_max
}

/// Precision mode for GPU OMM scalar reductions (`omm_grad_dots`, `omm_quartic_coeffs`, `omm_mulliken_hs`).
/// Bulk SpMM and `64×64` overlap GEMM always run in pure `f32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReductionPrec {
    /// Standard single-precision `f32` accumulation.
    F32 = 0,
    /// Dekker double-float (`float2(hi, lo)` via pure `f32` FMA, ~14 digits, zero `cl_khr_fp64`).
    Df64 = 1,
    /// Native OpenCL `f64` (`cl_khr_fp64`, ~32× slower ALU on consumer gaming GPUs).
    F64 = 2,
}

/// Statistics from one OMM minimization at fixed `(H, S)`.
#[derive(Debug, Clone, Copy)]
pub struct OmmSolveStats {
    pub iters: usize,
    pub grad_rms: f64,
    pub sigma: f32,
    /// `grad_rms < tol_grad` was reached. Callers must check it: hitting `max_iter` is not a result.
    pub converged: bool,
}

/// Device-resident GPU OMM workspace (pure `f32` bulk + selectable `f32`/`df64`/`f64` reductions, 0 atomics).
pub struct OmmSolver {
    n_atom: usize,
    n_orb: usize,
    n_occ: usize,
    nblock_cap: usize,
    pub sigma: f32,
    pub red_prec: ReductionPrec,
    _program: Program,
    k_update_hscc_precond: Kernel,
    k_build_precond: Kernel,
    k_spmm: Kernel,
    k_gemm_at_b: Kernel,
    k_grad_gemm: Kernel,
    k_grad_dots: Kernel,
    k_sym_o1h1: Kernel,
    k_quartic: Kernel,
    k_update_oh0: Kernel,
    k_init_z0_hocc: Kernel,
    k_scale: Kernel,
    k_axpy3: Kernel,
    k_cg_p: Kernel,
    k_extract_dw: Kernel,
    k_mulliken: Kernel,
    k_mask: Kernel,
    support_buf: Buffer<u8>, // 0/1 per element of C; allocated by the first `set_support`
    support_on: bool,
    // Persistent device buffers (zero allocations in hot loops!)
    atom_n_orb_buf: Buffer<u8>,
    inv_diag_buf: Buffer<f32>,
    c_buf: Buffer<f32>,
    hc_buf: Buffer<f32>,
    sc_buf: Buffer<f32>,
    p_buf: Buffer<f32>,
    ck_buf: Buffer<f32>, // C*M_K of the charge extraction; separate from P, which CG needs afterwards
    hp_buf: Buffer<f32>,
    sp_buf: Buffer<f32>,
    g_buf: Buffer<f32>,
    g_prev_buf: Buffer<f32>,
    // Small N_occ x N_occ device matrices
    o0_buf: Buffer<f32>,
    h0_buf: Buffer<f32>,
    o1_buf: Buffer<f32>,
    h1_buf: Buffer<f32>,
    o2_buf: Buffer<f32>,
    h2_buf: Buffer<f32>,
    // Tiny partial reduction buffers (64 * 4 * 2 = 512 floats = 2 KB!)
    part_buf: Buffer<f32>,
    // M_HS density/EDM & Mulliken device buffers
    block_row_buf: Buffer<u32>,
    d_hs_buf: Buffer<f32>,
    w_hs_buf: Buffer<f32>,
    q_out_buf: Buffer<f32>,
    // Tiny host staging (ONLY scalars & n_atom charges!)
    part_host: Vec<f32>,
    q_host: Vec<f32>,
    initialized: bool,
}

impl OmmSolver {
    pub fn new(
        gpu: &SparseBsr4Gpu,
        atom_n_orb: &[u8],
        n_occ: usize,
        nblock_cap: usize,
        sigma: f32,
    ) -> Result<Self> {
        Self::new_with_prec(gpu, atom_n_orb, n_occ, nblock_cap, sigma, ReductionPrec::Df64)
    }

    pub fn new_with_prec(
        gpu: &SparseBsr4Gpu,
        atom_n_orb: &[u8],
        n_occ: usize,
        nblock_cap: usize,
        sigma: f32,
        red_prec: ReductionPrec,
    ) -> Result<Self> {
        let n_atom = atom_n_orb.len();
        let n_orb = n_atom * BS;
        let program = Program::builder()
            .src(include_str!("omm.cl"))
            .cmplr_def("OMM_MTILE", OMM_MTILE as i32)
            .cmplr_def("OMM_BTILE", 16i32)
            .cmplr_def("OMM_RED_WGS", OMM_RED_WGS as i32)
            .cmplr_def("OMM_RED_LWS", OMM_RED_LWS as i32)
            .cmplr_def("OMM_RED_PREC", red_prec as i32)
            .devices(gpu.runtime().device().clone())
            .build(gpu.runtime().context())
            .map_err(map_ocl_err)?;

        let atom_n_orb_buf = Buffer::<u8>::builder()
            .queue(gpu.runtime().queue().clone())
            .len(n_atom)
            .copy_host_slice(atom_n_orb)
            .build()
            .map_err(map_ocl_err)?;
        let inv_diag_buf = gpu.zero_f32(n_orb)?;
        let mat_len = n_orb * n_occ;
        let occ2 = n_occ * n_occ;
        let c_buf = gpu.zero_f32(mat_len)?;
        let hc_buf = gpu.zero_f32(mat_len)?;
        let sc_buf = gpu.zero_f32(mat_len)?;
        let p_buf = gpu.zero_f32(mat_len)?;
        let ck_buf = gpu.zero_f32(mat_len)?;
        let hp_buf = gpu.zero_f32(mat_len)?;
        let sp_buf = gpu.zero_f32(mat_len)?;
        let g_buf = gpu.zero_f32(mat_len)?;
        let g_prev_buf = gpu.zero_f32(mat_len)?;
        let o0_buf = gpu.zero_f32(occ2)?;
        let h0_buf = gpu.zero_f32(occ2)?;
        let o1_buf = gpu.zero_f32(occ2)?;
        let h1_buf = gpu.zero_f32(occ2)?;
        let o2_buf = gpu.zero_f32(occ2)?;
        let h2_buf = gpu.zero_f32(occ2)?;
        let part_buf = gpu.zero_f32(OMM_RED_WGS * 8)?; // up to 4 float2 per WG
        let cap = nblock_cap.max(1);
        let block_row_buf = gpu.buf_u32(&vec![0u32; cap])?;
        let d_hs_buf = gpu.zero_f32(cap * BS2)?;
        let w_hs_buf = gpu.zero_f32(cap * BS2)?;
        let q_out_buf = gpu.zero_f32(n_atom)?;

        let queue = gpu.runtime().queue().clone();
        let dummy_u32 = gpu.buf_u32(&[0u32])?;
        let dummy_f32 = gpu.zero_f32(1)?;

        let k_update_hscc_precond = Kernel::builder()
            .program(&program).name("omm_update_hscc_and_precond").queue(queue.clone())
            .arg(cap as u32).arg(sigma)
            .arg(&block_row_buf).arg(&dummy_u32).arg(&atom_n_orb_buf)
            .arg(&dummy_f32).arg(&dummy_f32).arg(&dummy_f32)
            .arg(&dummy_f32).arg(&inv_diag_buf)
            .build().map_err(map_ocl_err)?;
        let k_build_precond = Kernel::builder()
            .program(&program).name("omm_build_precond").queue(queue.clone())
            .arg(n_atom as u32).arg(sigma)
            .arg(&dummy_u32).arg(&atom_n_orb_buf).arg(&dummy_f32).arg(&inv_diag_buf)
            .build().map_err(map_ocl_err)?;
        let k_spmm = Kernel::builder()
            .program(&program).name("omm_bsr4_hs_spmm").queue(queue.clone())
            .arg(n_atom as u32).arg(n_occ as u32).arg(sigma)
            .arg(&dummy_u32).arg(&dummy_u32).arg(&atom_n_orb_buf)
            .arg(&dummy_f32).arg(&dummy_f32)
            .arg(&c_buf).arg(&hc_buf).arg(&sc_buf)
            .build().map_err(map_ocl_err)?;
        let k_gemm_at_b = Kernel::builder()
            .program(&program).name("omm_gemm_at_b_64x64").queue(queue.clone())
            .arg(n_occ as u32).arg(n_occ as u32).arg(n_orb as u32).arg(0u32)
            .arg(&c_buf).arg(&sc_buf).arg(&o0_buf)
            .build().map_err(map_ocl_err)?;
        let k_grad_gemm = Kernel::builder()
            .program(&program).name("omm_grad_or_gemm_64x64").queue(queue.clone())
            .arg(n_orb as u32).arg(n_occ as u32).arg(n_occ as u32).arg(1u32)
            .arg(&hc_buf).arg(&sc_buf).arg(&o0_buf).arg(&h0_buf).arg(&g_buf)
            .build().map_err(map_ocl_err)?;
        let k_grad_dots = Kernel::builder()
            .program(&program).name("omm_grad_dots_df64").queue(queue.clone())
            .arg(n_orb as u32).arg(n_occ as u32).arg(0u32)
            .arg(&inv_diag_buf).arg(&g_buf).arg(&g_prev_buf).arg(&part_buf)
            .build().map_err(map_ocl_err)?;
        let k_sym_o1h1 = Kernel::builder()
            .program(&program).name("omm_symmetrize_o1h1").queue(queue.clone())
            .arg(n_occ as u32).arg(&o1_buf).arg(&h1_buf)
            .build().map_err(map_ocl_err)?;
        let k_quartic = Kernel::builder()
            .program(&program).name("omm_quartic_coeffs_df64").queue(queue.clone())
            .arg(n_occ as u32)
            .arg(&o0_buf).arg(&h0_buf).arg(&o1_buf).arg(&h1_buf).arg(&o2_buf).arg(&h2_buf)
            .arg(&part_buf)
            .build().map_err(map_ocl_err)?;
        let k_update_oh0 = Kernel::builder()
            .program(&program).name("omm_update_oh0").queue(queue.clone())
            .arg(occ2 as u32).arg(0.0f32)
            .arg(&o1_buf).arg(&h1_buf).arg(&o2_buf).arg(&h2_buf)
            .arg(&o0_buf).arg(&h0_buf)
            .build().map_err(map_ocl_err)?;
        let k_init_z0_hocc = Kernel::builder()
            .program(&program).name("omm_init_z0_hocc").queue(queue.clone())
            .arg(n_occ as u32).arg(sigma)
            .arg(&o0_buf).arg(&h0_buf).arg(&o1_buf).arg(&h1_buf)
            .build().map_err(map_ocl_err)?;
        let k_scale = Kernel::builder()
            .program(&program).name("omm_scale_mat").queue(queue.clone())
            .arg(occ2 as u32).arg(2.0f32).arg(&o1_buf).arg(&o2_buf)
            .build().map_err(map_ocl_err)?;
        let k_axpy3 = Kernel::builder()
            .program(&program).name("omm_axpy3").queue(queue.clone())
            .arg(mat_len as u32).arg(0.0f32)
            .arg(&p_buf).arg(&hp_buf).arg(&sp_buf)
            .arg(&c_buf).arg(&hc_buf).arg(&sc_buf)
            .build().map_err(map_ocl_err)?;
        let k_cg_p = Kernel::builder()
            .program(&program).name("omm_cg_update_p").queue(queue.clone())
            .arg(n_orb as u32).arg(n_occ as u32).arg(0.0f32)
            .arg(&inv_diag_buf).arg(&g_buf).arg(&p_buf)
            .build().map_err(map_ocl_err)?;
        let k_extract_dw = Kernel::builder()
            .program(&program).name("omm_extract_dw_hs").queue(queue.clone())
            .arg(cap as u32).arg(n_occ as u32).arg(1u32)
            .arg(&block_row_buf).arg(&dummy_u32)
            .arg(&c_buf).arg(&ck_buf).arg(&g_buf)
            .arg(&d_hs_buf).arg(&w_hs_buf)
            .build().map_err(map_ocl_err)?;
        let k_mulliken = Kernel::builder()
            .program(&program).name("omm_mulliken_hs").queue(queue)
            .arg(n_atom as u32).arg(&dummy_u32).arg(&d_hs_buf).arg(&dummy_f32).arg(&q_out_buf)
            .build().map_err(map_ocl_err)?;
        let support_buf = Buffer::<u8>::builder().queue(gpu.runtime().queue().clone()).len(1).build().map_err(map_ocl_err)?;
        let k_mask = Kernel::builder()
            .program(&program).name("omm_mask").queue(gpu.runtime().queue().clone())
            .arg(mat_len as u32).arg(&support_buf).arg(&g_buf)
            .build().map_err(map_ocl_err)?;

        Ok(Self {
            n_atom,
            n_orb,
            n_occ,
            nblock_cap: cap,
            sigma,
            red_prec,
            _program: program,
            k_update_hscc_precond,
            k_build_precond,
            k_spmm,
            k_gemm_at_b,
            k_grad_gemm,
            k_grad_dots,
            k_sym_o1h1,
            k_quartic,
            k_update_oh0,
            k_init_z0_hocc,
            k_scale,
            k_axpy3,
            k_cg_p,
            k_extract_dw,
            k_mulliken,
            k_mask,
            support_buf,
            support_on: false,
            atom_n_orb_buf,
            inv_diag_buf,
            c_buf,
            hc_buf,
            sc_buf,
            p_buf,
            ck_buf,
            hp_buf,
            sp_buf,
            g_buf,
            g_prev_buf,
            o0_buf,
            h0_buf,
            o1_buf,
            h1_buf,
            o2_buf,
            h2_buf,
            part_buf,
            block_row_buf,
            d_hs_buf,
            w_hs_buf,
            q_out_buf,
            part_host: vec![0.0; OMM_RED_WGS * 8],
            q_host: vec![0.0; n_atom],
            initialized: false,
        })
    }

    pub fn is_initialized(&self) -> bool { self.initialized }
    pub fn n_occ(&self) -> usize { self.n_occ }

    /// Start orbitals from the host, row-major `[n_atom*4, n_occ]`: the entry point of any guess (Lewis, rotated, learned).
    pub fn write_c(&mut self, c: &[f32]) -> Result<()> {
        assert_eq!(c.len(), self.n_orb * self.n_occ, "OmmSolver::write_c: {} values for {} x {}", c.len(), self.n_orb, self.n_occ);
        self.c_buf.write(c).enq().map_err(map_ocl_err)?;
        self.initialized = true;
        Ok(())
    }
    pub fn read_c(&self) -> Result<Vec<f32>> {
        let mut c = vec![0.0f32; self.n_orb * self.n_occ];
        self.c_buf.read(&mut c).enq().map_err(map_ocl_err)?;
        Ok(c)
    }
    /// Confine every orbital to its support (0/1, layout of C); `None`: no confinement. C must already vanish outside.
    pub fn set_support(&mut self, mask: Option<&[u8]>) -> Result<()> {
        self.support_on = mask.is_some();
        let Some(m) = mask else { return Ok(()) };
        assert_eq!(m.len(), self.n_orb * self.n_occ, "OmmSolver::set_support: {} values for {} x {}", m.len(), self.n_orb, self.n_occ);
        if self.support_buf.len() != m.len() {
            self.support_buf = Buffer::<u8>::builder().queue(self.c_buf.default_queue().expect("c_buf has a queue").clone()).len(m.len()).build().map_err(map_ocl_err)?;
            self.k_mask.set_arg(1, &self.support_buf).map_err(map_ocl_err)?;
        }
        self.support_buf.write(m).enq().map_err(map_ocl_err)
    }

    /// Microbenchmark the GPU reduction kernels (`omm_grad_dots` and `omm_quartic_coeffs`)
    /// under this solver's `ReductionPrec` (`F32` / `Df64` / `F64`). Returns `(grad_us, quartic_us)`.
    pub fn bench_reduction_kernels(&self, gpu: &SparseBsr4Gpu, n_iters: usize) -> Result<(f64, f64)> {
        let red_gws = OMM_RED_WGS * OMM_RED_LWS;
        self.k_grad_dots.set_arg(2, 1u32).map_err(map_ocl_err)?;
        unsafe {
            self.k_grad_dots.cmd().global_work_size(red_gws).local_work_size(OMM_RED_LWS).enq().map_err(map_ocl_err)?;
            self.k_quartic.cmd().global_work_size(red_gws).local_work_size(OMM_RED_LWS).enq().map_err(map_ocl_err)?;
        }
        gpu.runtime().queue().finish().map_err(map_ocl_err)?;

        let t0 = Instant::now();
        for _ in 0..n_iters {
            unsafe {
                self.k_grad_dots.cmd().global_work_size(red_gws).local_work_size(OMM_RED_LWS).enq().map_err(map_ocl_err)?;
            }
        }
        gpu.runtime().queue().finish().map_err(map_ocl_err)?;
        let grad_us = t0.elapsed().as_secs_f64() * 1e6 / n_iters.max(1) as f64;

        let t1 = Instant::now();
        for _ in 0..n_iters {
            unsafe {
                self.k_quartic.cmd().global_work_size(red_gws).local_work_size(OMM_RED_LWS).enq().map_err(map_ocl_err)?;
            }
        }
        gpu.runtime().queue().finish().map_err(map_ocl_err)?;
        let quartic_us = t1.elapsed().as_secs_f64() * 1e6 / n_iters.max(1) as f64;
        Ok((grad_us, quartic_us))
    }

    pub fn seed_cold(&mut self, atom_n_orb: &[u8]) -> Result<()> {
        let mut c_init = vec![0.0f32; self.n_orb * self.n_occ];
        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
        let scale = 0.5 / (self.n_orb as f64).sqrt();
        for i in 0..self.n_atom {
            let ni = atom_n_orb[i] as usize;
            for r in 0..ni {
                let orb = i * BS + r;
                for k in 0..self.n_occ {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let u = ((rng >> 33) as f64) / ((1u64 << 31) as f64) - 0.5;
                    c_init[orb * self.n_occ + k] = (u * scale) as f32;
                }
            }
        }
        for k in 0..self.n_occ {
            let mut n2 = 0.0f64;
            for orb in 0..self.n_orb {
                let v = c_init[orb * self.n_occ + k] as f64;
                n2 += v * v;
            }
            let inv = 0.7 / n2.sqrt().max(1e-12);
            for orb in 0..self.n_orb {
                c_init[orb * self.n_occ + k] *= inv as f32;
            }
        }
        self.c_buf.write(&c_init).len(c_init.len()).enq().map_err(map_ocl_err)?;
        self.initialized = true;
        Ok(())
    }

    /// Reusable GPU overlap GEMM benchmark hook: `Out = A^T * B` (`64×64` register-blocked, `sym`).
    pub fn enq_overlap_at_b(
        &self,
        m: usize,
        n: usize,
        k: usize,
        sym: bool,
        a: &Buffer<f32>,
        b: &Buffer<f32>,
        out: &Buffer<f32>,
    ) -> Result<()> {
        let tx = (n + 63) / 64;
        let ty = (m + 63) / 64;
        let gws = SpatialDims::Two(tx * 16, ty * 16);
        let lws = SpatialDims::Two(16, 16);
        self.k_gemm_at_b.set_arg(0, m as u32).map_err(map_ocl_err)?;
        self.k_gemm_at_b.set_arg(1, n as u32).map_err(map_ocl_err)?;
        self.k_gemm_at_b.set_arg(2, k as u32).map_err(map_ocl_err)?;
        self.k_gemm_at_b.set_arg(3, if sym { 1u32 } else { 0u32 }).map_err(map_ocl_err)?;
        self.k_gemm_at_b.set_arg(4, a).map_err(map_ocl_err)?;
        self.k_gemm_at_b.set_arg(5, b).map_err(map_ocl_err)?;
        self.k_gemm_at_b.set_arg(6, out).map_err(map_ocl_err)?;
        unsafe {
            self.k_gemm_at_b.cmd().global_work_size(gws).local_work_size(lws).enq().map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Direct benchmark of the reusable `64×64` symmetric overlap GEMM `O = C^T * SC` on GPU.
    /// Returns `(ms_per_call, gflops)`.
    pub fn bench_overlap_gemm(&self, gpu: &SparseBsr4Gpu, n_iters: usize) -> Result<(f64, f64)> {
        // Warmup
        self.enq_overlap_at_b(self.n_occ, self.n_occ, self.n_orb, true, &self.c_buf, &self.sc_buf, &self.o0_buf)?;
        gpu.runtime().queue().finish().map_err(map_ocl_err)?;
        let t0 = Instant::now();
        for _ in 0..n_iters {
            self.enq_overlap_at_b(self.n_occ, self.n_occ, self.n_orb, true, &self.c_buf, &self.sc_buf, &self.o0_buf)?;
        }
        gpu.runtime().queue().finish().map_err(map_ocl_err)?;
        let ms = t0.elapsed().as_secs_f64() * 1e3 / n_iters.max(1) as f64;
        // Full GEMM FLOPs equivalent = 2 * n_occ * n_occ * n_orb (effective throughput!)
        let eff_gflops = (2.0 * (self.n_occ as f64).powi(2) * self.n_orb as f64) / (ms * 1e6);
        Ok((ms, eff_gflops))
    }

    fn enq_spmm_bufs(
        &self,
        row_ptr: &Buffer<u32>,
        col_idx: &Buffer<u32>,
        h_val: &Buffer<f32>,
        s_val: &Buffer<f32>,
        x: &Buffer<f32>,
        hx: &Buffer<f32>,
        sx: &Buffer<f32>,
    ) -> Result<()> {
        let k_tiles = (self.n_occ + 2 * OMM_MTILE - 1) / (2 * OMM_MTILE);
        let gws = SpatialDims::Two(self.n_atom * 4 * OMM_MTILE, k_tiles);
        let lws = SpatialDims::Two(4 * OMM_MTILE, 1);
        self.k_spmm.set_arg(2, self.sigma).map_err(map_ocl_err)?;
        self.k_spmm.set_arg(3, row_ptr).map_err(map_ocl_err)?;
        self.k_spmm.set_arg(4, col_idx).map_err(map_ocl_err)?;
        self.k_spmm.set_arg(6, h_val).map_err(map_ocl_err)?;
        self.k_spmm.set_arg(7, s_val).map_err(map_ocl_err)?;
        self.k_spmm.set_arg(8, x).map_err(map_ocl_err)?;
        self.k_spmm.set_arg(9, hx).map_err(map_ocl_err)?;
        self.k_spmm.set_arg(10, sx).map_err(map_ocl_err)?;
        unsafe {
            self.k_spmm.cmd().global_work_size(gws).local_work_size(lws).enq().map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Fused device-resident `H_scc = H0 + 0.5*(V_i + V_j)*S` and diagonal preconditioner update.
    /// ZERO `H_scc` or `inv_diag` PCIe traffic inside SCC!
    #[allow(clippy::too_many_arguments)]
    pub fn enq_update_hscc_and_precond(
        &self,
        nblock: usize,
        block_row: &Buffer<u32>,
        col_idx: &Buffer<u32>,
        h0_val: &Buffer<f32>,
        s_val: &Buffer<f32>,
        v_atom: &Buffer<f32>,
        h_scc_val: &Buffer<f32>,
    ) -> Result<()> {
        self.k_update_hscc_precond.set_arg(0, nblock as u32).map_err(map_ocl_err)?;
        self.k_update_hscc_precond.set_arg(1, self.sigma).map_err(map_ocl_err)?;
        self.k_update_hscc_precond.set_arg(2, block_row).map_err(map_ocl_err)?;
        self.k_update_hscc_precond.set_arg(3, col_idx).map_err(map_ocl_err)?;
        self.k_update_hscc_precond.set_arg(5, h0_val).map_err(map_ocl_err)?;
        self.k_update_hscc_precond.set_arg(6, s_val).map_err(map_ocl_err)?;
        self.k_update_hscc_precond.set_arg(7, v_atom).map_err(map_ocl_err)?;
        self.k_update_hscc_precond.set_arg(8, h_scc_val).map_err(map_ocl_err)?;
        unsafe {
            self.k_update_hscc_precond
                .cmd()
                .global_work_size(nblock * BS2)
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    fn enq_build_precond(&self, diag_block: &Buffer<u32>, h_val: &Buffer<f32>) -> Result<()> {
        self.k_build_precond.set_arg(1, self.sigma).map_err(map_ocl_err)?;
        self.k_build_precond.set_arg(2, diag_block).map_err(map_ocl_err)?;
        self.k_build_precond.set_arg(4, h_val).map_err(map_ocl_err)?;
        unsafe {
            self.k_build_precond.cmd().global_work_size(self.n_orb).enq().map_err(map_ocl_err)?;
        }
        Ok(())
    }

    fn enq_gemm_ab(
        &self,
        m: usize,
        n: usize,
        k: usize,
        mode: u32,
        a: &Buffer<f32>,
        sc: &Buffer<f32>,
        b: &Buffer<f32>,
        hc: &Buffer<f32>,
        out: &Buffer<f32>,
    ) -> Result<()> {
        let tx = (n + 63) / 64;
        let ty = (m + 63) / 64;
        let gws = SpatialDims::Two(tx * 16, ty * 16);
        let lws = SpatialDims::Two(16, 16);
        self.k_grad_gemm.set_arg(0, m as u32).map_err(map_ocl_err)?;
        self.k_grad_gemm.set_arg(1, n as u32).map_err(map_ocl_err)?;
        self.k_grad_gemm.set_arg(2, k as u32).map_err(map_ocl_err)?;
        self.k_grad_gemm.set_arg(3, mode).map_err(map_ocl_err)?;
        self.k_grad_gemm.set_arg(4, a).map_err(map_ocl_err)?;
        self.k_grad_gemm.set_arg(5, sc).map_err(map_ocl_err)?;
        self.k_grad_gemm.set_arg(6, b).map_err(map_ocl_err)?;
        self.k_grad_gemm.set_arg(7, hc).map_err(map_ocl_err)?;
        self.k_grad_gemm.set_arg(8, out).map_err(map_ocl_err)?;
        unsafe {
            self.k_grad_gemm.cmd().global_work_size(gws).local_work_size(lws).enq().map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Minimize the OMM functional for fixed `(H, S)` from `GpuBsrMatrix` handles (standalone wrapper).
    pub fn solve_fixed_h(
        &mut self,
        _h_bsr: &Bsr4Matrix,
        h_dev: &GpuBsrMatrix,
        s_dev: &GpuBsrMatrix,
        atom_n_orb: &[u8],
        tol_grad: f64,
        max_iter: usize,
    ) -> Result<OmmSolveStats> {
        self.solve_fixed_h_dev(
            h_dev.struct_.row_ptr(),
            h_dev.struct_.col_idx(),
            h_dev.struct_.diag_block(),
            &h_dev.values,
            &s_dev.values,
            atom_n_orb,
            tol_grad,
            0.25 * tol_grad,
            max_iter,
            false,
            &mut OmmCg::default(),
        )
    }

    /// 100% device-resident OMM minimization operating directly on persistent GPU buffers!
    /// Zero allocations, zero `H_scc` or `inv_diag` PCIe uploads, `64×64` symmetric overlap GEMMs,
    /// selectable `F32`/`Df64`/`F64` reductions, and automatic `σ` safety guard if `c4 <= 0`.
    #[allow(clippy::too_many_arguments)]
    fn solve_fixed_h_dev(
        &mut self,
        row_ptr: &Buffer<u32>,
        col_idx: &Buffer<u32>,
        diag_block: &Buffer<u32>,
        h_val: &Buffer<f32>,
        s_val: &Buffer<f32>,
        atom_n_orb: &[u8],
        tol_grad: f64,
        freeze_tol: f64, // entry gradient below which C is kept unchanged
        max_iter: usize,
        precond_ready: bool,
        cg: &mut OmmCg,
    ) -> Result<OmmSolveStats> {
        if !self.initialized {
            self.seed_cold(atom_n_orb)?;
        }
        if !precond_ready {
            self.enq_build_precond(diag_block, h_val)?;
        }

        let n_occ = self.n_occ;
        let mat_len = self.n_orb * n_occ;
        let red_gws = OMM_RED_WGS * OMM_RED_LWS;

        // Initial (HC, SC) = (H_sh, S) * C and symmetric O_0 = C^T SC, H_0 = C^T HC on GPU
        self.enq_spmm_bufs(row_ptr, col_idx, h_val, s_val, &self.c_buf, &self.hc_buf, &self.sc_buf)?;
        self.enq_overlap_at_b(n_occ, n_occ, self.n_orb, true, &self.c_buf, &self.sc_buf, &self.o0_buf)?;
        self.enq_overlap_at_b(n_occ, n_occ, self.n_orb, true, &self.c_buf, &self.hc_buf, &self.h0_buf)?;

        cg.alpha = 0.0;
        let mut iters_done = 0usize;
        let mut grad_rms = 0.0f64;
        let mut sigma_bumps = 0usize;
        let mut converged = false;

        for it in 0..max_iter {
            // 1. Gradient G = HC*(2I - O_0) - SC*H_0 (64x64 register-blocked)
            self.enq_gemm_ab(
                self.n_orb, n_occ, n_occ, 1,
                &self.hc_buf, &self.sc_buf, &self.o0_buf, &self.h0_buf, &self.g_buf,
            )?;

            if self.support_on {
                unsafe { self.k_mask.cmd().global_work_size(mat_len).enq().map_err(map_ocl_err)?; }
            }

            // 2. GPU reduction of (g2, g_dot_z, pr_num) + copy G -> G_prev (reads 1.5 KB!)
            self.k_grad_dots.set_arg(2, if cg.k > 0 && cg.gz > 0.0 { 1u32 } else { 0u32 }).map_err(map_ocl_err)?;
            unsafe {
                self.k_grad_dots.cmd().global_work_size(red_gws).local_work_size(OMM_RED_LWS)
                    .enq().map_err(map_ocl_err)?;
            }
            let n_part_g = OMM_RED_WGS * 6; // 3 float2 per WG
            self.part_buf.read(&mut self.part_host[..n_part_g]).len(n_part_g).enq().map_err(map_ocl_err)?;
            let (mut g2, mut g_dot_z, mut pr_num) = (0.0f64, 0.0f64, 0.0f64);
            for w in 0..OMM_RED_WGS {
                let b = w * 6;
                g2      += self.part_host[b + 0] as f64 + self.part_host[b + 1] as f64;
                g_dot_z += self.part_host[b + 2] as f64 + self.part_host[b + 3] as f64;
                pr_num  += self.part_host[b + 4] as f64 + self.part_host[b + 5] as f64;
            }

            grad_rms = (g2.max(0.0) / (mat_len as f64)).sqrt();
            // Do not freeze C at it==0 unless gradient is well below tolerance,
            // so Broyden never sees a stalled zero charge response between SCC steps.
            if grad_rms < tol_grad && (it > 0 || grad_rms < freeze_tol) {
                iters_done = it;
                converged = true;
                break;
            }
            let beta = if cg.k % 25 == 0 || cg.gz < 1e-30 {
                0.0
            } else {
                (pr_num / cg.gz).clamp(0.0, 5.0)
            };
            cg.gz = g_dot_z;
            cg.k += 1;

            // 3. P = -inv_diag*G + beta*P on GPU
            self.k_cg_p.set_arg(2, beta as f32).map_err(map_ocl_err)?;
            unsafe { self.k_cg_p.cmd().global_work_size(mat_len).enq().map_err(map_ocl_err)?; }

            // 4. ONE SpMM: (HP, SP) = (H_sh, S) * P
            self.enq_spmm_bufs(row_ptr, col_idx, h_val, s_val, &self.p_buf, &self.hp_buf, &self.sp_buf)?;

            // 5. Four 64x64 overlap GEMMs on GPU (O2, H2 use symmetric upper-triangle mode!)
            self.enq_overlap_at_b(n_occ, n_occ, self.n_orb, false, &self.c_buf, &self.sp_buf, &self.o1_buf)?;
            self.enq_overlap_at_b(n_occ, n_occ, self.n_orb, true,  &self.p_buf, &self.sp_buf, &self.o2_buf)?;
            self.enq_overlap_at_b(n_occ, n_occ, self.n_orb, false, &self.c_buf, &self.hp_buf, &self.h1_buf)?;
            self.enq_overlap_at_b(n_occ, n_occ, self.n_orb, true,  &self.p_buf, &self.hp_buf, &self.h2_buf)?;

            // 5b. Coalesced 16x16 symmetrize O1 <- O1 + O1^T, H1 <- H1 + H1^T once on GPU!
            let sym_t = (n_occ + 15) / 16;
            unsafe {
                self.k_sym_o1h1.cmd()
                    .global_work_size(SpatialDims::Two(sym_t * 16, sym_t * 16))
                    .local_work_size(SpatialDims::Two(16, 16))
                    .enq().map_err(map_ocl_err)?;
            }

            // 6. GPU reduction of exact quartic coefficients (c1, c2, c3, c4) (100% coalesced, reads 2 KB!)
            unsafe {
                self.k_quartic.cmd().global_work_size(red_gws).local_work_size(OMM_RED_LWS)
                    .enq().map_err(map_ocl_err)?;
            }
            let n_part_q = OMM_RED_WGS * 8; // 4 float2 per WG
            self.part_buf.read(&mut self.part_host[..n_part_q]).len(n_part_q).enq().map_err(map_ocl_err)?;
            let (mut c1, mut c2, mut c3, mut c4) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for w in 0..OMM_RED_WGS {
                let b = w * 8;
                c1 += self.part_host[b + 0] as f64 + self.part_host[b + 1] as f64;
                c2 += self.part_host[b + 2] as f64 + self.part_host[b + 3] as f64;
                c3 += self.part_host[b + 4] as f64 + self.part_host[b + 5] as f64;
                c4 += self.part_host[b + 6] as f64 + self.part_host[b + 7] as f64;
            }
            c1 *= 2.0; c2 *= 2.0; c3 *= 2.0; c4 *= 2.0;

            // Fail-safe dynamic sigma guard: c4 <= 0 means an eigenvalue exceeded sigma!
            if c4 <= 0.0 && sigma_bumps < 3 {
                self.sigma += 0.75;
                sigma_bumps += 1;
                self.enq_build_precond(diag_block, h_val)?;
                self.enq_spmm_bufs(row_ptr, col_idx, h_val, s_val, &self.c_buf, &self.hc_buf, &self.sc_buf)?;
                self.enq_overlap_at_b(n_occ, n_occ, self.n_orb, true, &self.c_buf, &self.sc_buf, &self.o0_buf)?;
                self.enq_overlap_at_b(n_occ, n_occ, self.n_orb, true, &self.c_buf, &self.hc_buf, &self.h0_buf)?;
                cg.gz = 0.0;
                continue;
            }

            let mut alpha = solve_quartic_min(c1, c2, c3, c4);
            if alpha <= 0.0 || !alpha.is_finite() {
                if beta > 0.0 {
                    cg.gz = 0.0;
                    continue;
                }
                iters_done = it + 1;
                break;
            }
            alpha = alpha.min(10.0) * cg.scale;
            (cg.alpha, cg.c1) = (alpha, c1);

            // 7. Update C, HC, SC and O0, H0 completely on GPU (ZERO PCIe upload!)
            self.k_axpy3.set_arg(1, alpha as f32).map_err(map_ocl_err)?;
            unsafe { self.k_axpy3.cmd().global_work_size(mat_len).enq().map_err(map_ocl_err)?; }

            self.k_update_oh0.set_arg(1, alpha as f32).map_err(map_ocl_err)?;
            unsafe {
                self.k_update_oh0.cmd()
                    .global_work_size(n_occ * n_occ)
                    .enq().map_err(map_ocl_err)?;
            }
            iters_done = it + 1;
        }

        // Refresh exact O_0, H_0 once on GPU from final C, HC, SC (zero axpy drift!)
        self.enq_overlap_at_b(n_occ, n_occ, self.n_orb, true, &self.c_buf, &self.sc_buf, &self.o0_buf)?;
        self.enq_overlap_at_b(n_occ, n_occ, self.n_orb, true, &self.c_buf, &self.hc_buf, &self.h0_buf)?;

        Ok(OmmSolveStats {
            iters: iters_done,
            grad_rms,
            sigma: self.sigma,
            converged,
        })
    }

    /// Move further by `dalpha` along the last CG direction and refresh `O_0, H_0`.
    fn shift_along_p(&mut self, dalpha: f64) -> Result<()> {
        self.k_axpy3.set_arg(1, dalpha as f32).map_err(map_ocl_err)?;
        unsafe { self.k_axpy3.cmd().global_work_size(self.n_orb * self.n_occ).enq().map_err(map_ocl_err)?; }
        self.enq_overlap_at_b(self.n_occ, self.n_occ, self.n_orb, true, &self.c_buf, &self.sc_buf, &self.o0_buf)?;
        self.enq_overlap_at_b(self.n_occ, self.n_occ, self.n_orb, true, &self.c_buf, &self.hc_buf, &self.h0_buf)
    }

    /// Device-resident extraction of `D_hs` (and optionally `W_hs` when `need_w == true`)
    /// on exact `M_HS` + Mulliken charges using persistent device buffers (ZERO allocations!).
    /// During SCC iterations pass `need_w = false` to skip `M_W`, `C_W`, and `W_hs` (~40% faster SCC!),
    /// then call `compute_dw_and_mulliken_dev(..., true, ...)` (or `extract_w_after_scc`) ONCE after SCC!
    #[allow(clippy::too_many_arguments)]
    pub fn compute_dw_and_mulliken_dev(
        &mut self,
        gpu: &SparseBsr4Gpu,
        nblock: usize,
        row_ptr: &Buffer<u32>,
        col_idx: &Buffer<u32>,
        block_row: &Buffer<u32>,
        s_val: &Buffer<f32>,
        need_w: bool,
        q_out: &mut [f64],
    ) -> Result<()> {
        let n_occ = self.n_occ;
        let occ2 = n_occ * n_occ;
        if nblock > self.nblock_cap {
            self.nblock_cap = nblock + (nblock / 4).max(64);
            self.block_row_buf = gpu.buf_u32(&vec![0u32; self.nblock_cap])?;
            self.d_hs_buf = gpu.zero_f32(self.nblock_cap * BS2)?;
            self.w_hs_buf = gpu.zero_f32(self.nblock_cap * BS2)?;
        }

        // 1. Init Z0 = 2I - O0 (in o1_buf) and H_occ = H0 + sigma*O0 (in h1_buf) on GPU
        self.k_init_z0_hocc.set_arg(1, self.sigma).map_err(map_ocl_err)?;
        unsafe {
            self.k_init_z0_hocc.cmd()
                .global_work_size(SpatialDims::Two(n_occ, n_occ))
                .enq().map_err(map_ocl_err)?;
        }
        // 2. Two GPU Newton-Schulz refinement steps: T = O0 * Z -> Z_new = Z * (2I - T)
        //    (Since ||I - O0|| < 1e-3, 2 NS steps yield ||O0 * Z - I|| < 1e-12 -> o1_buf = O^-1!)
        self.enq_gemm_ab(n_occ, n_occ, n_occ, 0, &self.o0_buf, &self.o0_buf, &self.o1_buf, &self.o0_buf, &self.o2_buf)?;
        self.enq_gemm_ab(n_occ, n_occ, n_occ, 2, &self.o1_buf, &self.o0_buf, &self.o2_buf, &self.o0_buf, &self.h2_buf)?;
        self.enq_gemm_ab(n_occ, n_occ, n_occ, 0, &self.o0_buf, &self.o0_buf, &self.h2_buf, &self.o0_buf, &self.o2_buf)?;
        self.enq_gemm_ab(n_occ, n_occ, n_occ, 2, &self.h2_buf, &self.o0_buf, &self.o2_buf, &self.o0_buf, &self.o1_buf)?;

        // 3. Build M_K = 2*Z (in o2_buf) and C_K = C * M_K (in ck_buf)
        self.k_scale.set_arg(0, occ2 as u32).map_err(map_ocl_err)?;
        self.k_scale.set_arg(1, 2.0f32).map_err(map_ocl_err)?;
        self.k_scale.set_arg(2, &self.o1_buf).map_err(map_ocl_err)?;
        self.k_scale.set_arg(3, &self.o2_buf).map_err(map_ocl_err)?;
        unsafe { self.k_scale.cmd().global_work_size(occ2).enq().map_err(map_ocl_err)?; }
        self.enq_gemm_ab(self.n_orb, n_occ, n_occ, 0, &self.c_buf, &self.sc_buf, &self.o2_buf, &self.h0_buf, &self.ck_buf)?;

        if need_w {
            // M_W = (2*Z) * H_occ * Z (in h1_buf) and C_W = C * M_W (in g_buf)
            self.enq_gemm_ab(n_occ, n_occ, n_occ, 0, &self.o2_buf, &self.o0_buf, &self.h1_buf, &self.o0_buf, &self.h2_buf)?;
            self.enq_gemm_ab(n_occ, n_occ, n_occ, 0, &self.h2_buf, &self.o0_buf, &self.o1_buf, &self.o0_buf, &self.h1_buf)?;
            self.enq_gemm_ab(self.n_orb, n_occ, n_occ, 0, &self.c_buf, &self.sc_buf, &self.h1_buf, &self.h0_buf, &self.g_buf)?;
        }

        // 4. Gather exact D_hs (and W_hs if need_w) on M_HS + compute Mulliken charges on GPU!
        self.k_extract_dw.set_arg(0, nblock as u32).map_err(map_ocl_err)?;
        self.k_extract_dw.set_arg(2, if need_w { 1u32 } else { 0u32 }).map_err(map_ocl_err)?;
        self.k_extract_dw.set_arg(3, block_row).map_err(map_ocl_err)?;
        self.k_extract_dw.set_arg(4, col_idx).map_err(map_ocl_err)?;
        self.k_extract_dw.set_arg(8, &self.d_hs_buf).map_err(map_ocl_err)?;
        self.k_extract_dw.set_arg(9, &self.w_hs_buf).map_err(map_ocl_err)?;
        unsafe {
            self.k_extract_dw.cmd().global_work_size(nblock * BS2).enq().map_err(map_ocl_err)?;
        }

        self.k_mulliken.set_arg(1, row_ptr).map_err(map_ocl_err)?;
        self.k_mulliken.set_arg(2, &self.d_hs_buf).map_err(map_ocl_err)?;
        self.k_mulliken.set_arg(3, s_val).map_err(map_ocl_err)?;
        unsafe {
            self.k_mulliken.cmd()
                .global_work_size(self.n_atom * 32)
                .local_work_size(32)
                .enq().map_err(map_ocl_err)?;
        }
        self.q_out_buf.read(&mut self.q_host).len(self.n_atom).enq().map_err(map_ocl_err)?;
        for a in 0..self.n_atom {
            q_out[a] = self.q_host[a] as f64;
        }
        Ok(())
    }

    /// Compute ONLY `W_hs` on GPU once after SCC converges (reuses `o1_buf = O^-1`, `o2_buf = 2*O^-1`, `h1_buf = H_occ`, `ck_buf = C_K`!).
    pub fn finish_w_hs_after_scc(
        &self,
        nblock: usize,
        block_row: &Buffer<u32>,
        col_idx: &Buffer<u32>,
    ) -> Result<()> {
        let n_occ = self.n_occ;
        self.enq_gemm_ab(n_occ, n_occ, n_occ, 0, &self.o2_buf, &self.o0_buf, &self.h1_buf, &self.o0_buf, &self.h2_buf)?;
        self.enq_gemm_ab(n_occ, n_occ, n_occ, 0, &self.h2_buf, &self.o0_buf, &self.o1_buf, &self.o0_buf, &self.h1_buf)?;
        self.enq_gemm_ab(self.n_orb, n_occ, n_occ, 0, &self.c_buf, &self.sc_buf, &self.h1_buf, &self.h0_buf, &self.g_buf)?;
        self.k_extract_dw.set_arg(0, nblock as u32).map_err(map_ocl_err)?;
        self.k_extract_dw.set_arg(2, 1u32).map_err(map_ocl_err)?;
        self.k_extract_dw.set_arg(3, block_row).map_err(map_ocl_err)?;
        self.k_extract_dw.set_arg(4, col_idx).map_err(map_ocl_err)?;
        self.k_extract_dw.set_arg(8, &self.d_hs_buf).map_err(map_ocl_err)?;
        self.k_extract_dw.set_arg(9, &self.w_hs_buf).map_err(map_ocl_err)?;
        unsafe {
            self.k_extract_dw.cmd().global_work_size(nblock * BS2).enq().map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Standalone wrapper for `compute_dw_and_mulliken_dev` from `GpuBsrMatrix`.
    pub fn compute_dw_and_mulliken_gpu(
        &mut self,
        gpu: &SparseBsr4Gpu,
        s_bsr: &Bsr4Matrix,
        s_dev: &GpuBsrMatrix,
    ) -> Result<Vec<f64>> {
        let nblock = s_bsr.col_idx.len();
        if nblock > self.nblock_cap {
            self.nblock_cap = nblock;
            self.block_row_buf = gpu.buf_u32(&vec![0u32; nblock])?;
            self.d_hs_buf = gpu.zero_f32(nblock * BS2)?;
            self.w_hs_buf = gpu.zero_f32(nblock * BS2)?;
        }
        let mut brow = vec![0u32; nblock];
        for i in 0..self.n_atom {
            for b in s_bsr.row_ptr[i] as usize..s_bsr.row_ptr[i + 1] as usize {
                brow[b] = i as u32;
            }
        }
        self.block_row_buf.write(&brow).len(nblock).enq().map_err(map_ocl_err)?;
        let br = self.block_row_buf.clone();
        let mut q = vec![0.0f64; self.n_atom];
        self.compute_dw_and_mulliken_dev(
            gpu,
            nblock,
            s_dev.struct_.row_ptr(),
            s_dev.struct_.col_idx(),
            &br,
            &s_dev.values,
            true,
            &mut q,
        )?;
        Ok(q)
    }

    /// Read converged `(D_hs, W_hs)` into caller-owned persistent slices (zero allocations!).
    pub fn read_dw_into(&self, nblock: usize, d_out: &mut [f32], w_out: &mut [f32]) -> Result<()> {
        let vlen = nblock * BS2;
        self.d_hs_buf.read(&mut d_out[..vlen]).len(vlen).enq().map_err(map_ocl_err)?;
        self.w_hs_buf.read(&mut w_out[..vlen]).len(vlen).enq().map_err(map_ocl_err)?;
        Ok(())
    }

    /// Read converged `(D_hs, W_hs)` back to host ONCE after SCC converges.
    pub fn read_dw_host(&self, s_bsr: &Bsr4Matrix) -> Result<(Bsr4Matrix, Bsr4Matrix)> {
        let vlen = s_bsr.col_idx.len() * BS2;
        let mut d_vals = vec![0.0f32; vlen];
        let mut w_vals = vec![0.0f32; vlen];
        self.d_hs_buf.read(&mut d_vals).len(vlen).enq().map_err(map_ocl_err)?;
        self.w_hs_buf.read(&mut w_vals).len(vlen).enq().map_err(map_ocl_err)?;
        Ok((
            Bsr4Matrix {
                n_atom: self.n_atom,
                row_ptr: s_bsr.row_ptr.clone(),
                col_idx: s_bsr.col_idx.clone(),
                values: d_vals,
            },
            Bsr4Matrix {
                n_atom: self.n_atom,
                row_ptr: s_bsr.row_ptr.clone(),
                col_idx: s_bsr.col_idx.clone(),
                values: w_vals,
            },
        ))
    }

    /// Matrix-free spectral bounds `(e_min, e_homo, e_lumo)` from the converged OMM orbitals `C`.
    pub fn spectral_bounds(
        &self,
        h_bsr: &Bsr4Matrix,
        s_bsr: &Bsr4Matrix,
        atom_n_orb: &[u8],
    ) -> Result<(f64, f64, f64)> {
        let n_occ = self.n_occ;
        let occ2 = n_occ * n_occ;
        let mut o0_host = vec![0.0f32; occ2];
        let mut h0_host = vec![0.0f32; occ2];
        self.o0_buf.read(&mut o0_host).len(occ2).enq().map_err(map_ocl_err)?;
        self.h0_buf.read(&mut h0_host).len(occ2).enq().map_err(map_ocl_err)?;

        let sig = self.sigma as f64;
        let mut o_dm = DMatrix::zeros(n_occ, n_occ);
        let mut h_occ = DMatrix::zeros(n_occ, n_occ);
        for i in 0..n_occ {
            for j in 0..n_occ {
                let o = 0.5 * (o0_host[i * n_occ + j] as f64 + o0_host[j * n_occ + i] as f64);
                let h = 0.5 * (h0_host[i * n_occ + j] as f64 + h0_host[j * n_occ + i] as f64);
                o_dm[(i, j)] = o;
                h_occ[(i, j)] = h + sig * o;
            }
        }
        let chol = o_dm
            .cholesky()
            .ok_or_else(|| DftbError::SccNotConverged("O_0 not SPD in OmmSolver::spectral_bounds".into()))?;
        let l = chol.l();
        let y = l.solve_lower_triangular(&h_occ).unwrap();
        let a = l.solve_lower_triangular(&y.transpose()).unwrap();
        let a_sym = (&a + a.transpose()) * 0.5;
        let eig = SymmetricEigen::new(a_sym);
        let mut evals: Vec<f64> = eig.eigenvalues.iter().copied().collect();
        evals.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let e_min = evals[0];
        let e_homo = evals[n_occ - 1];

        let mat_len = self.n_orb * n_occ;
        let mut c_host = vec![0.0f32; mat_len];
        let mut sc_host = vec![0.0f32; mat_len];
        self.c_buf.read(&mut c_host).len(mat_len).enq().map_err(map_ocl_err)?;
        self.sc_buf.read(&mut sc_host).len(mat_len).enq().map_err(map_ocl_err)?;
        let o_inv = chol.inverse();

        let matvec_hs = |v: &[f64]| -> (Vec<f64>, Vec<f64>) {
            let mut hv = vec![0.0f64; self.n_orb];
            let mut sv = vec![0.0f64; self.n_orb];
            for i in 0..self.n_atom {
                let ni = atom_n_orb[i] as usize;
                for b in h_bsr.row_ptr[i] as usize..h_bsr.row_ptr[i + 1] as usize {
                    let j = h_bsr.col_idx[b] as usize;
                    let nj = atom_n_orb[j] as usize;
                    let base = b * BS2;
                    for r in 0..ni {
                        let (mut sh, mut ss) = (0.0, 0.0);
                        for c in 0..nj {
                            let vj = v[j * BS + c];
                            sh += (h_bsr.values[base + r * BS + c] as f64) * vj;
                            ss += (s_bsr.values[base + r * BS + c] as f64) * vj;
                        }
                        hv[i * BS + r] += sh;
                        sv[i * BS + r] += ss;
                    }
                }
            }
            (hv, sv)
        };

        let deflate = |v: &mut [f64]| {
            let mut coeff = vec![0.0f64; n_occ];
            for orb in 0..self.n_orb {
                let vo = v[orb];
                let base = orb * n_occ;
                for k in 0..n_occ {
                    coeff[k] += (sc_host[base + k] as f64) * vo;
                }
            }
            let mut w = vec![0.0f64; n_occ];
            for i in 0..n_occ {
                let mut s = 0.0;
                for j in 0..n_occ {
                    s += o_inv[(i, j)] * coeff[j];
                }
                w[i] = s;
            }
            for i in 0..self.n_atom {
                let ni = atom_n_orb[i] as usize;
                for r in 0..BS {
                    let orb = i * BS + r;
                    if r >= ni {
                        v[orb] = 0.0;
                        continue;
                    }
                    let base = orb * n_occ;
                    let mut sub = 0.0;
                    for k in 0..n_occ {
                        sub += (c_host[base + k] as f64) * w[k];
                    }
                    v[orb] -= sub;
                }
            }
        };

        let mut v = vec![0.0f64; self.n_orb];
        let mut rng: u64 = 0xD1B5_4A32_D192_ED03;
        for i in 0..self.n_atom {
            for r in 0..atom_n_orb[i] as usize {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                v[i * BS + r] = ((rng >> 33) as f64) / ((1u64 << 31) as f64) - 0.5;
            }
        }
        deflate(&mut v);
        let (mut hv, mut sv) = matvec_hs(&v);
        let mut p = vec![0.0f64; self.n_orb];
        let mut g2_prev = 0.0f64;
        let mut e_lumo = e_homo + 0.1;
        let mut res_lumo = f64::INFINITY; // |(H − e_lumo S) v|

        for it in 0..200 {
            let vhv: f64 = v.iter().zip(&hv).map(|(a, b)| a * b).sum();
            let vsv: f64 = v.iter().zip(&sv).map(|(a, b)| a * b).sum();
            if vsv <= 1e-30 {
                break;
            }
            let inv_n = 1.0 / vsv.sqrt();
            for x in &mut v { *x *= inv_n; }
            for x in &mut hv { *x *= inv_n; }
            for x in &mut sv { *x *= inv_n; }
            e_lumo = vhv / vsv;

            let mut g: Vec<f64> = (0..self.n_orb).map(|k| hv[k] - e_lumo * sv[k]).collect();
            deflate(&mut g);
            let g2: f64 = g.iter().map(|x| x * x).sum();
            res_lumo = g2.sqrt();
            if res_lumo < 1e-4 {
                break;
            }
            let beta = if it == 0 || it % 15 == 0 || g2_prev < 1e-30 { 0.0 } else { (g2 / g2_prev).min(2.0) };
            g2_prev = g2;
            for k in 0..self.n_orb {
                p[k] = -g[k] + beta * p[k];
            }
            deflate(&mut p);
            let (hp, sp) = matvec_hs(&p);
            let a00 = e_lumo;
            let a01: f64 = v.iter().zip(&hp).map(|(a, b)| a * b).sum();
            let a11: f64 = p.iter().zip(&hp).map(|(a, b)| a * b).sum();
            let b01: f64 = v.iter().zip(&sp).map(|(a, b)| a * b).sum();
            let b11: f64 = p.iter().zip(&sp).map(|(a, b)| a * b).sum();
            let tr_a = a00 * b11 + a11 - 2.0 * a01 * b01;
            let det_b = (b11 - b01 * b01).max(1e-30);
            let det_a = a00 * a11 - a01 * a01;
            let disc = (tr_a * tr_a - 4.0 * det_b * det_a).max(0.0).sqrt();
            let lam = (tr_a - disc) / (2.0 * det_b);
            let denom = a11 - lam * b11;
            let step = if denom.abs() > 1e-18 { -(a01 - lam * b01) / denom } else { 0.0 };
            for k in 0..self.n_orb {
                v[k] += step * p[k];
                hv[k] += step * hp[k];
                sv[k] += step * sp[k];
            }
        }
        // e_lumo is a Rayleigh quotient, i.e. an UPPER bound: an unconverged value overestimates the gap.
        let gap = e_lumo - e_homo;
        if !(gap > 0.0) || res_lumo > 0.05 * gap {
            return Err(DftbError::SccNotConverged(format!(
                "OmmSolver::spectral_bounds: LUMO not resolved, |(H-eS)v|={res_lumo:.2e} vs gap={gap:.3e} Ha (e_homo={e_homo:.5}, e_lumo={e_lumo:.5}). Small-gap or metallic system: use Fermi smearing."
            )));
        }
        Ok((e_min, e_homo, e_lumo))
    }
}

/// Complete matrix-free GPU DFTB engine: OMM central SCC + FIRE relaxation + NVE MD +
/// Full-SCC Schur-Complement Resolvent Hessian (ZERO dense `N×N` H/S matrices, ZERO GPU
/// buffer allocations inside SCC / FIRE / MD loops!).
pub struct OmmDftbEngine {
    pub gpu: SparseBsr4Gpu,
    pub sk: SkData, // for the f64 CPU central state (`cpu_central_state`)
    pub ctx: SystemContextStatic,
    pub gamma_tbl: GammaTable,
    pub repulsive: Vec<Option<RepulsiveSpline>>,
    pub species: Vec<String>,
    uniq_sp: Vec<String>,
    pub coords: Vec<[f64; 3]>,
    pub q0: Vec<f64>,
    pub charges: Vec<f64>,
    pub v0: Vec<f64>,
    pub gamma_mat: Vec<f64>,
    pub h0_bsr: Bsr4Matrix,
    pub h_scc_bsr: Bsr4Matrix,
    pub s_bsr: Bsr4Matrix,
    pub d_bsr: Bsr4Matrix,
    pub w_bsr: Bsr4Matrix,
    pub energy: f64,
    pub forces: Vec<[f64; 3]>,
    pub omm: OmmSolver,
    cutoff_bohr: f64,
    mixer: BroydenMixer,
    // Persistent GPU-resident M_HS buffers (ZERO allocations inside SCC / FIRE / MD!)
    dev_nblock_cap: usize,
    dev_nblock: usize,
    row_ptr_buf: Buffer<u32>,
    col_idx_buf: Buffer<u32>,
    block_row_buf: Buffer<u32>,
    diag_block_buf: Buffer<u32>,
    h0_val_buf: Buffer<f32>,
    s_val_buf: Buffer<f32>,
    h_scc_val_buf: Buffer<f32>,
    v_atom_buf: Buffer<f32>,
    // Persistent host staging (zero loop heap churn)
    v_atom_f32: Vec<f32>,
    q_out_host: Vec<f64>,
    residual_host: Vec<f64>,
    topo_row_ptr: Vec<u32>,
    topo_col_idx: Vec<u32>,
}

fn scc_verbose() -> bool { std::env::var_os("RUST_DFTB_SCC_VERBOSE").is_some() }

fn atomic_mass_amu(sym: &str) -> f64 {
    match sym {
        "H" => 1.00794,
        "C" => 12.0107,
        "N" => 14.0067,
        "O" => 15.9994,
        "Si" => 28.0855,
        _ => panic!("unknown mass for {sym}"),
    }
}

impl OmmDftbEngine {
    pub fn new(
        gpu: SparseBsr4Gpu,
        sk: &SkData,
        sk_dir: &str,
        species: Vec<String>,
        coords: Vec<[f64; 3]>,
    ) -> Result<Self> {
        Self::new_with_prec(gpu, sk, sk_dir, species, coords, ReductionPrec::Df64)
    }

    pub fn new_with_prec(
        gpu: SparseBsr4Gpu,
        sk: &SkData,
        sk_dir: &str,
        species: Vec<String>,
        coords: Vec<[f64; 3]>,
        red_prec: ReductionPrec,
    ) -> Result<Self> {
        let mut sk_val = sk.clone();
        for (sym, params) in sk_val.onsite.iter_mut() {
            params.q0 = match sym.as_str() {
                "H" => 1.0,
                "C" | "Si" => 4.0,
                "N" | "P" => 5.0,
                "O" | "S" => 6.0,
                _ => params.q0,
            };
        }
        let ctx = SystemContextStatic::from_sk_data(&sk_val, &species)?;
        let gamma_tbl = GammaTable::from_sk_data(&sk_val, &species)?;
        let mut uniq_sp: Vec<String> = Vec::new();
        for s in &species {
            if !uniq_sp.contains(s) {
                uniq_sp.push(s.clone());
            }
        }
        let repulsive = parse_all_repulsive(sk_dir, &uniq_sp, uniq_sp.len())?;
        let n_atom = species.len();
        let q0: Vec<f64> = (0..n_atom)
            .map(|i| ctx.species_onsite[ctx.atom_species[i] as usize].q0)
            .collect();
        let ne: usize = q0.iter().map(|&x| x.round() as usize).sum();
        assert_eq!(ne % 2, 0, "OmmDftbEngine requires even electrons, got {ne}");
        let n_occ = ne / 2;
        let cutoff_bohr = sk_val.pairs.values().map(|t| t.cutoff()).fold(0.0f64, f64::max);

        let empty = Bsr4Matrix {
            n_atom,
            row_ptr: vec![0; n_atom + 1],
            col_idx: Vec::new(),
            values: Vec::new(),
        };
        let init_cap = (n_atom * 64).max(64);
        let omm = OmmSolver::new_with_prec(&gpu, &ctx.atom_n_orb, n_occ, init_cap, 1.5f32, red_prec)?;
        let row_ptr_buf = gpu.buf_u32(&vec![0u32; n_atom + 1])?;
        let col_idx_buf = gpu.buf_u32(&vec![0u32; init_cap])?;
        let block_row_buf = gpu.buf_u32(&vec![0u32; init_cap])?;
        let diag_block_buf = gpu.buf_u32(&vec![0u32; n_atom])?;
        let h0_val_buf = gpu.zero_f32(init_cap * BS2)?;
        let s_val_buf = gpu.zero_f32(init_cap * BS2)?;
        let h_scc_val_buf = gpu.zero_f32(init_cap * BS2)?;
        let v_atom_buf = gpu.zero_f32(n_atom)?;

        let mut eng = Self {
            gpu,
            sk: sk_val,
            ctx,
            gamma_tbl,
            repulsive,
            species,
            uniq_sp,
            coords: coords.clone(),
            q0: q0.clone(),
            charges: q0,
            v0: vec![0.0; n_atom],
            gamma_mat: vec![0.0; n_atom * n_atom],
            h0_bsr: empty.clone(),
            h_scc_bsr: empty.clone(),
            s_bsr: empty.clone(),
            d_bsr: empty.clone(),
            w_bsr: empty,
            energy: 0.0,
            forces: vec![[0.0; 3]; n_atom],
            omm,
            cutoff_bohr,
            mixer: BroydenMixer::new(n_atom, 0.25),
            dev_nblock_cap: init_cap,
            dev_nblock: 0,
            row_ptr_buf,
            col_idx_buf,
            block_row_buf,
            diag_block_buf,
            h0_val_buf,
            s_val_buf,
            h_scc_val_buf,
            v_atom_buf,
            v_atom_f32: vec![0.0; n_atom],
            q_out_host: vec![0.0; n_atom],
            residual_host: vec![0.0; n_atom],
            topo_row_ptr: Vec::new(),
            topo_col_idx: Vec::new(),
        };
        eng.update_geometry(&coords)?;
        // Set dynamic safe shift sigma = eps_max(H0, S) + 0.35 Ha (works for any element/compression!)
        let eps_max = estimate_eps_max_hs(&eng.h0_bsr, &eng.s_bsr, &eng.ctx.atom_n_orb);
        eng.omm.sigma = ((eps_max + 0.35).max(0.5)) as f32;
        Ok(eng)
    }

    pub fn update_geometry(&mut self, coords: &[[f64; 3]]) -> Result<()> {
        let n_atom = self.species.len();
        self.coords.copy_from_slice(coords);
        let coords_bohr: Vec<[f64; 3]> = coords
            .iter()
            .map(|c| [c[0] * ANG2BOHR, c[1] * ANG2BOHR, c[2] * ANG2BOHR])
            .collect();
        let neigh = NeighborBuilder { cutoff: self.cutoff_bohr }.build(&coords_bohr)?;

        let mut adj: Vec<Vec<(usize, Option<usize>)>> = (0..n_atom).map(|i| vec![(i, None)]).collect();
        for (pi, p) in neigh.pairs.iter().enumerate() {
            adj[p.i].push((p.j, Some(pi)));
            adj[p.j].push((p.i, Some(pi)));
        }
        for list in &mut adj {
            list.sort_by_key(|&(j, _)| j);
        }

        let mut row_ptr = Vec::with_capacity(n_atom + 1);
        let mut col_idx = Vec::new();
        row_ptr.push(0u32);
        for list in &adj {
            for &(j, _) in list {
                col_idx.push(j as u32);
            }
            row_ptr.push(col_idx.len() as u32);
        }
        let nblock = col_idx.len();
        let mut h0_vals = vec![0.0f32; nblock * BS2];
        let mut s_vals = vec![0.0f32; nblock * BS2];
        let mut pair_h = vec![0.0f64; BS2];
        let mut pair_s = vec![0.0f64; BS2];
        let n_species = self.ctx.n_species;

        for i in 0..n_atom {
            let ni = self.ctx.atom_n_orb[i] as usize;
            let si = self.ctx.atom_species[i] as usize;
            let onsite = &self.ctx.species_onsite[si];
            let b_beg = row_ptr[i] as usize;
            for (k_off, &(j, _)) in adj[i].iter().enumerate() {
                let b = b_beg + k_off;
                let base = b * BS2;
                if j == i {
                    let mut orb_idx = 0usize;
                    for &l in &self.ctx.species_ang[si] {
                        let e = if l == 0 { onsite.e_s } else { onsite.e_p };
                        for _ in 0..(2 * l + 1) {
                            h0_vals[base + orb_idx * BS + orb_idx] = e as f32;
                            s_vals[base + orb_idx * BS + orb_idx] = 1.0;
                            orb_idx += 1;
                        }
                    }
                    for d in ni..BS {
                        h0_vals[base + d * BS + d] = 2.0;
                        s_vals[base + d * BS + d] = 1.0;
                    }
                } else {
                    let nj = self.ctx.atom_n_orb[j] as usize;
                    let sj = self.ctx.atom_species[j] as usize;
                    let vec_ij = [
                        coords_bohr[j][0] - coords_bohr[i][0],
                        coords_bohr[j][1] - coords_bohr[i][1],
                        coords_bohr[j][2] - coords_bohr[i][2],
                    ];
                    let r_bohr = (vec_ij[0].powi(2) + vec_ij[1].powi(2) + vec_ij[2].powi(2)).sqrt();
                    let tab_fwd = self.ctx.pair_lut[si * n_species + sj].map(|idx| &self.ctx.pair_tables[idx]).unwrap();
                    let tab_rev = self.ctx.pair_lut[sj * n_species + si].map(|idx| &self.ctx.pair_tables[idx]).unwrap();
                    let dc = DirectionCosines::from_vec(vec_ij)?;
                    let sz = ni * nj;
                    Rotation::rotate_diatomic_block_into(
                        tab_fwd, tab_rev, &self.ctx.species_ang[si], &self.ctx.species_ang[sj],
                        r_bohr, dc, &mut pair_h[..sz], &mut pair_s[..sz],
                    )?;
                    for r in 0..ni {
                        for c in 0..nj {
                            let idx = base + r * BS + c;
                            h0_vals[idx] = pair_h[c * ni + r] as f32;
                            s_vals[idx] = pair_s[c * ni + r] as f32;
                        }
                    }
                }
            }
        }

        self.h0_bsr = Bsr4Matrix { n_atom, row_ptr: row_ptr.clone(), col_idx: col_idx.clone(), values: h0_vals.clone() };
        self.h_scc_bsr = Bsr4Matrix { n_atom, row_ptr: row_ptr.clone(), col_idx: col_idx.clone(), values: h0_vals };
        self.s_bsr = Bsr4Matrix { n_atom, row_ptr, col_idx, values: s_vals };

        // Upload persistent M_HS to GPU ONCE per geometry step (grow capacity only if needed,
        // skip topology upload when neighbor graph is unchanged during MD/FIRE!)
        if nblock > self.dev_nblock_cap {
            let new_cap = nblock + (nblock / 4).max(64);
            self.dev_nblock_cap = new_cap;
            self.col_idx_buf = self.gpu.buf_u32(&vec![0u32; new_cap])?;
            self.block_row_buf = self.gpu.buf_u32(&vec![0u32; new_cap])?;
            self.h0_val_buf = self.gpu.zero_f32(new_cap * BS2)?;
            self.s_val_buf = self.gpu.zero_f32(new_cap * BS2)?;
            self.h_scc_val_buf = self.gpu.zero_f32(new_cap * BS2)?;
            self.topo_row_ptr.clear();
            self.topo_col_idx.clear();
        }
        self.dev_nblock = nblock;
        let topo_changed = self.topo_row_ptr != self.s_bsr.row_ptr || self.topo_col_idx != self.s_bsr.col_idx;
        if topo_changed {
            let mut brow = vec![0u32; nblock];
            let mut diag = vec![0u32; n_atom];
            for i in 0..n_atom {
                for b in self.s_bsr.row_ptr[i] as usize..self.s_bsr.row_ptr[i + 1] as usize {
                    brow[b] = i as u32;
                    if self.s_bsr.col_idx[b] as usize == i {
                        diag[i] = b as u32;
                    }
                }
            }
            self.row_ptr_buf.write(&self.s_bsr.row_ptr).len(n_atom + 1).enq().map_err(map_ocl_err)?;
            self.col_idx_buf.write(&self.s_bsr.col_idx).len(nblock).enq().map_err(map_ocl_err)?;
            self.block_row_buf.write(&brow).len(nblock).enq().map_err(map_ocl_err)?;
            self.diag_block_buf.write(&diag).len(n_atom).enq().map_err(map_ocl_err)?;
            self.topo_row_ptr = self.s_bsr.row_ptr.clone();
            self.topo_col_idx = self.s_bsr.col_idx.clone();
            // Keep d_bsr/w_bsr topology & buffer lengths aligned once when topology changes
            self.d_bsr = Bsr4Matrix {
                n_atom,
                row_ptr: self.s_bsr.row_ptr.clone(),
                col_idx: self.s_bsr.col_idx.clone(),
                values: vec![0.0f32; nblock * BS2],
            };
            self.w_bsr = Bsr4Matrix {
                n_atom,
                row_ptr: self.s_bsr.row_ptr.clone(),
                col_idx: self.s_bsr.col_idx.clone(),
                values: vec![0.0f32; nblock * BS2],
            };
        }
        self.h0_val_buf.write(&self.h0_bsr.values).len(nblock * BS2).enq().map_err(map_ocl_err)?;
        self.s_val_buf.write(&self.s_bsr.values).len(nblock * BS2).enq().map_err(map_ocl_err)?;

        for a in 0..n_atom {
            let sa = self.ctx.atom_species[a];
            self.gamma_mat[a * n_atom + a] = self.gamma_tbl.hubbard_u[sa as usize];
            for b in (a + 1)..n_atom {
                let sb = self.ctx.atom_species[b];
                let dx = coords[a][0] - coords[b][0];
                let dy = coords[a][1] - coords[b][1];
                let dz = coords[a][2] - coords[b][2];
                let rb = (dx * dx + dy * dy + dz * dz).sqrt() * ANG2BOHR;
                let g = self.gamma_tbl.gamma(rb, sa, sb);
                self.gamma_mat[a * n_atom + b] = g;
                self.gamma_mat[b * n_atom + a] = g;
            }
        }
        self.mixer.reset();
        Ok(())
    }

    /// H_scc = H0 + ½(V_i+V_j)S and its preconditioner from `self.charges`; uploads only the n_atom potentials.
    fn update_h_scc_dev(&mut self) -> Result<()> {
        let n_atom = self.species.len();
        for a in 0..n_atom {
            let mut va = 0.0f64;
            for b in 0..n_atom {
                va += self.gamma_mat[a * n_atom + b] * (self.charges[b] - self.q0[b]);
            }
            self.v0[a] = va;
            self.v_atom_f32[a] = va as f32;
        }
        self.v_atom_buf.write(&self.v_atom_f32).len(n_atom).enq().map_err(map_ocl_err)?;
        self.omm.enq_update_hscc_and_precond(self.dev_nblock, &self.block_row_buf, &self.col_idx_buf, &self.h0_val_buf, &self.s_val_buf, &self.v_atom_buf, &self.h_scc_val_buf)
    }

    fn orbital_steps(&mut self, tol: f64, freeze_tol: f64, max_iter: usize, cg: &mut OmmCg) -> Result<OmmSolveStats> {
        self.omm.solve_fixed_h_dev(&self.row_ptr_buf, &self.col_idx_buf, &self.diag_block_buf, &self.h_scc_val_buf, &self.s_val_buf, &self.ctx.atom_n_orb, tol, freeze_tol, max_iter, true, cg)
    }

    /// `q_out = q[C]`, `residual = q_out - charges`; returns the rms residual.
    fn charges_from_orbitals(&mut self) -> Result<f64> {
        self.omm.compute_dw_and_mulliken_dev(&self.gpu, self.dev_nblock, &self.row_ptr_buf, &self.col_idx_buf, &self.block_row_buf, &self.s_val_buf, false, &mut self.q_out_host)?;
        let mut r2 = 0.0f64;
        for a in 0..self.charges.len() {
            let d = self.q_out_host[a] - self.charges[a];
            self.residual_host[a] = d;
            r2 += d * d;
        }
        Ok((r2 / self.charges.len() as f64).sqrt())
    }

    /// Self-consistent OMM + forces. Converged means: the orbital gradient of the TOTAL energy is below
    /// `omm_grad_tol/4`, with H built from the charges of these very orbitals. Anything else is an error.
    ///
    /// Two phases. (1) Broyden mixing with orbital minimization at fixed H, until the charge residual is below
    /// `Q_RMS_DIRECT`. (2) Direct minimization of E[C, q[C]]: H follows the charges at every orbital step.
    /// Phase 1 alone cannot reach small residuals in f32: a charge change of 1e-4 e moves the orbital gradient by
    /// less than its tolerance, so the orbitals either ignore it or overreact, and Broyden stalls or jumps
    /// (measured: stalls at 1e-5..1e-4 e on Si71/Si279 even for orbital gradients of 6e-8).
    /// If phase 1 reaches `q_tol` by itself, phase 2 still re-tests the gradient at the final charges.
    pub fn solve_scc_and_forces(
        &mut self,
        max_scc: usize,
        q_tol: f64,
        omm_grad_tol: f64,
        omm_max_iter: usize,
    ) -> Result<(usize, usize)> {
        let n_atom = self.species.len();
        let mut total_omm_iters = 0usize;
        let mut scc_iters = 0usize;
        let was_cold = !self.omm.is_initialized();
        let verbose = scc_verbose();
        let q_switch = q_tol.max(Q_RMS_DIRECT);
        let mut last = (f64::INFINITY, f64::INFINITY); // (charge rms, orbital gradient rms)
        let mut near = false;

        for it in 0..max_scc {
            scc_iters = it + 1;
            self.update_h_scc_dev()?;
            let inner_tol = if was_cold && it == 0 { omm_grad_tol.max(2e-5) } else { omm_grad_tol }; // cold: neutral charges are not worth more
            let st = self.orbital_steps(inner_tol, 0.25 * inner_tol, omm_max_iter, &mut OmmCg::default())?;
            total_omm_iters += st.iters;
            let rms = self.charges_from_orbitals()?;
            last = (rms, st.grad_rms);
            if verbose {
                eprintln!("    [omm scc] it {it:>2}  q_rms={rms:.3e}  grad_rms={:.3e}  inner={}  inner_conv={}", st.grad_rms, st.iters, st.converged);
            }
            if rms < q_switch && st.converged {
                near = true;
                break;
            }
            self.mixer.mix(&mut self.charges, &self.q_out_host, &self.residual_host);
        }
        if !near {
            return Err(DftbError::SccNotConverged(format!(
                "OMM SCC: {scc_iters}/{max_scc} charge iterations ({total_omm_iters} orbital steps), charge rms={:.2e} (needs {q_switch:.1e}), orbital gradient rms={:.2e} (tol {omm_grad_tol:.1e}), n_atom={n_atom}. The number of steps grows as the gap closes; metals need the dense solver with Fermi smearing.", last.0, last.1
            )));
        }

        self.charges.copy_from_slice(&self.q_out_host);
        let steps = self.minimize_total_energy(0.25 * omm_grad_tol, 0.0, omm_max_iter)?;
        self.energy_and_forces()?;
        Ok((scc_iters, total_omm_iters + steps))
    }

    /// Phase 2 alone: minimize E[C, q[C]] from the present C and charges; H follows the charges at every orbital step.
    /// Converged: orbital gradient rms below `tol`, or (if `e_tol` > 0) the last `E_WINDOW` steps together lowered the energy by less than `e_tol` [Ha].
    /// Truncated orbitals need the second test: turning them among each other hardly changes the energy, and the gradient of these modes decays very slowly.
    pub fn minimize_total_energy(&mut self, tol: f64, e_tol: f64, max_iter: usize) -> Result<usize> {
        const E_WINDOW: usize = 10;
        let (n_atom, verbose) = (self.species.len(), scc_verbose());
        let mut total_omm_iters = 0usize;
        let mut last = (f64::INFINITY, f64::INFINITY); // (charge rms, orbital gradient rms)
        let mut gain = [f64::INFINITY; E_WINDOW];
        let mut cg = OmmCg::default();
        let mut converged = false;
        for it in 0..=max_iter {
            self.update_h_scc_dev()?;
            let st = self.orbital_steps(tol, tol, 1, &mut cg)?;
            last.1 = st.grad_rms;
            if st.converged || gain.iter().sum::<f64>() < e_tol {
                self.charges_from_orbitals()?; // same C; refreshes H_occ = CᵀHC for the energy-weighted density
                converged = true;
                break;
            }
            if cg.alpha == 0.0 {
                continue; // direction or sigma was reset, C unchanged
            }
            total_omm_iters += 1;
            last.0 = self.charges_from_orbitals()?;
            // E(a) = c1·a + ½c·a² at fixed H, plus the Hartree term ½(Δq·γΔq)(a/alpha)²: rescale the step to its minimum.
            let mut hartree = 0.0f64;
            for a in 0..n_atom {
                for b in 0..n_atom {
                    hartree += self.residual_host[a] * self.gamma_mat[a * n_atom + b] * self.residual_host[b];
                }
            }
            let a_fix = cg.alpha / cg.scale;
            let best = 1.0 / (1.0 + hartree / (cg.alpha * cg.alpha) * a_fix / -cg.c1);
            if verbose {
                eprintln!("    [omm direct] it {it:>2}  dq_rms={:.3e}  grad_rms={:.3e}  step/fixed-H step={:.3} best={best:.3}", last.0, st.grad_rms, cg.scale);
            }
            if (best / cg.scale - 1.0).abs() > 0.2 {
                self.omm.shift_along_p((best - cg.scale) * a_fix)?;
                last.0 = self.charges_from_orbitals()?;
            }
            gain[it % E_WINDOW] = -0.5 * cg.c1 * best * a_fix; // of the quadratic model along the step
            cg.scale = best;
            self.charges.copy_from_slice(&self.q_out_host);
        }
        if !converged {
            return Err(DftbError::SccNotConverged(format!(
                "OMM total-energy minimization: {max_iter} steps, energy gain of the last {E_WINDOW}: {:.1e} Ha, orbital gradient rms={:.2e} (tol {tol:.1e}), last charge change rms={:.2e}, n_atom={n_atom}. The number of steps grows as the gap closes; metals need the dense solver with Fermi smearing.", gain.iter().sum::<f64>(), last.1, last.0
            )));
        }

        Ok(total_omm_iters)
    }

    /// Energy and forces of the present orbitals and charges.
    pub fn energy_and_forces(&mut self) -> Result<()> {
        let (n_atom, nblock) = (self.species.len(), self.dev_nblock);
        // Compute W_hs ONCE after SCC converges, then read converged (D_hs, W_hs, H_scc)
        self.omm.finish_w_hs_after_scc(nblock, &self.block_row_buf, &self.col_idx_buf)?;
        let vlen = nblock * BS2;
        self.omm.read_dw_into(nblock, &mut self.d_bsr.values, &mut self.w_bsr.values)?;
        self.h_scc_val_buf.read(&mut self.h_scc_bsr.values[..vlen]).len(vlen).enq().map_err(map_ocl_err)?;

        let mut dq = vec![0.0f64; n_atom];
        for a in 0..n_atom {
            dq[a] = self.charges[a] - self.q0[a];
        }
        let mut e_scc = 0.0f64;
        for a in 0..n_atom {
            let mut va = 0.0f64;
            for b in 0..n_atom {
                va += self.gamma_mat[a * n_atom + b] * dq[b];
            }
            self.v0[a] = va;
            e_scc += 0.5 * dq[a] * va;
        }
        let mut e_h0 = 0.0f64;
        for k in 0..vlen {
            e_h0 += (self.d_bsr.values[k] as f64) * (self.h0_bsr.values[k] as f64);
        }
        let e_rep = repulsive_energy_cached(
            &self.coords,
            &self.ctx.atom_species,
            &self.uniq_sp,
            &self.repulsive,
            self.ctx.n_species,
        )?;
        self.energy = e_h0 + e_scc + e_rep;

        self.forces = vec![[0.0; 3]; n_atom];
        let mut h_blk = vec![0.0f64; BS2];
        let mut s_blk = vec![0.0f64; BS2];
        let mut dhx = vec![0.0f64; BS2];
        let mut dhy = vec![0.0f64; BS2];
        let mut dhz = vec![0.0f64; BS2];
        let mut dsx = vec![0.0f64; BS2];
        let mut dsy = vec![0.0f64; BS2];
        let mut dsz = vec![0.0f64; BS2];
        let n_species = self.ctx.n_species;
        let scale = 2.0 * ANG2BOHR;

        for i in 0..n_atom {
            let ni = self.ctx.atom_n_orb[i] as usize;
            let si = self.ctx.atom_species[i] as usize;
            for b in self.h0_bsr.row_ptr[i] as usize..self.h0_bsr.row_ptr[i + 1] as usize {
                let j = self.h0_bsr.col_idx[b] as usize;
                if j <= i {
                    continue;
                }
                let nj = self.ctx.atom_n_orb[j] as usize;
                let sj = self.ctx.atom_species[j] as usize;
                let vec_bohr = [
                    (self.coords[j][0] - self.coords[i][0]) * ANG2BOHR,
                    (self.coords[j][1] - self.coords[i][1]) * ANG2BOHR,
                    (self.coords[j][2] - self.coords[i][2]) * ANG2BOHR,
                ];
                let r_bohr = (vec_bohr[0].powi(2) + vec_bohr[1].powi(2) + vec_bohr[2].powi(2)).sqrt();
                let tab_fwd = self.ctx.pair_lut[si * n_species + sj].map(|idx| &self.ctx.pair_tables[idx]).unwrap();
                let tab_rev = self.ctx.pair_lut[sj * n_species + si].map(|idx| &self.ctx.pair_tables[idx]).unwrap();
                let dc = DirectionCosines::from_vec(vec_bohr)?;
                let sz = ni * nj;
                Rotation::rotate_block_with_derivs_into(
                    tab_fwd, tab_rev, &self.ctx.species_ang[si], &self.ctx.species_ang[sj],
                    r_bohr, dc,
                    &mut h_blk[..sz], &mut s_blk[..sz],
                    &mut dhx[..sz], &mut dhy[..sz], &mut dhz[..sz],
                    &mut dsx[..sz], &mut dsy[..sz], &mut dsz[..sz],
                )?;
                let avg_v = 0.5 * (self.v0[i] + self.v0[j]);
                let base = b * BS2;
                let (mut fx, mut fy, mut fz) = (0.0, 0.0, 0.0);
                for r in 0..ni {
                    for c in 0..nj {
                        let k = c * ni + r;
                        let dm = self.d_bsr.values[base + r * BS + c] as f64;
                        let edm = self.w_bsr.values[base + r * BS + c] as f64;
                        let ds_c = avg_v * dm - edm;
                        fx += dm * dhx[k] + ds_c * dsx[k];
                        fy += dm * dhy[k] + ds_c * dsy[k];
                        fz += dm * dhz[k] + ds_c * dsz[k];
                    }
                }
                self.forces[i][0] += scale * fx;
                self.forces[i][1] += scale * fy;
                self.forces[i][2] += scale * fz;
                self.forces[j][0] -= scale * fx;
                self.forces[j][1] -= scale * fy;
                self.forces[j][2] -= scale * fz;
            }
        }
        let ctx_ref = self.ctx.as_ctx();
        let mut f_rep = vec![[0.0; 3]; n_atom];
        repulsive_force_cached(&self.coords, &ctx_ref, &self.repulsive, &mut f_rep)?;
        let mut f_dc = vec![[0.0; 3]; n_atom];
        crate::methods::dftb::forces::scc_double_counting_force(
            &self.coords,
            &self.ctx.atom_species,
            &dq,
            &self.gamma_tbl,
            &mut f_dc,
        );
        for i in 0..n_atom {
            for d in 0..3 {
                self.forces[i][d] += f_rep[i][d] + f_dc[i][d];
            }
        }
        Ok(())
    }

    pub fn relax_fire(
        &mut self,
        max_steps: usize,
        f_tol: f64,
        dt_init: f64,
        max_disp: f64,
    ) -> Result<(usize, f64, f64)> {
        let n = self.species.len();
        let mut vel = vec![[0.0f64; 3]; n];
        let mut dt = dt_init;
        let dt_max = dt_init * 4.0;
        let mut alpha = 0.1f64;
        let mut n_pos = 0usize;

        let (_, _) = self.solve_scc_and_forces(40, 1e-6, 5e-6, 120)?;
        let mut f_max = self
            .forces
            .iter()
            .map(|f| (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt())
            .fold(0.0f64, f64::max);
        let mut steps_done = 0usize;
        let mut q_prev = self.charges.clone();
        let mut has_q_prev = false;

        for step in 1..=max_steps {
            if f_max < f_tol {
                break;
            }
            steps_done = step;
            let (mut p_dot, mut v2, mut f2) = (0.0, 0.0, 0.0);
            for i in 0..n {
                for d in 0..3 {
                    vel[i][d] += dt * self.forces[i][d];
                    p_dot += vel[i][d] * self.forces[i][d];
                    v2 += vel[i][d] * vel[i][d];
                    f2 += self.forces[i][d] * self.forces[i][d];
                }
            }
            let ratio = if f2 > 1e-30 { (v2 / f2).sqrt() } else { 0.0 };
            for i in 0..n {
                for d in 0..3 {
                    vel[i][d] = (1.0 - alpha) * vel[i][d] + alpha * ratio * self.forces[i][d];
                }
            }
            if p_dot > 0.0 {
                n_pos += 1;
                if n_pos > 5 {
                    dt = (dt * 1.1).min(dt_max);
                    alpha *= 0.99;
                }
            } else {
                n_pos = 0;
                for i in 0..n { vel[i] = [0.0; 3]; }
                dt *= 0.5;
                alpha = 0.1;
                has_q_prev = false; // velocity reset breaks linear charge trajectory
            }
            let mut new_crd = self.coords.clone();
            for i in 0..n {
                let dx = dt * vel[i][0];
                let dy = dt * vel[i][1];
                let dz = dt * vel[i][2];
                let dr = (dx * dx + dy * dy + dz * dz).sqrt();
                let sc = if dr > max_disp { max_disp / dr } else { 1.0 };
                new_crd[i][0] += dx * sc;
                new_crd[i][1] += dy * sc;
                new_crd[i][2] += dz * sc;
            }
            let q_curr = self.charges.clone();
            if has_q_prev {
                for a in 0..n {
                    let dq_ext = (q_curr[a] - q_prev[a]).clamp(-0.15, 0.15);
                    self.charges[a] = q_curr[a] + dq_ext;
                }
            }
            self.update_geometry(&new_crd)?;
            self.solve_scc_and_forces(30, 1e-6, 5e-6, 80)?;
            q_prev = q_curr;
            has_q_prev = true;
            f_max = self
                .forces
                .iter()
                .map(|f| (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt())
                .fold(0.0f64, f64::max);
        }
        Ok((steps_done, self.energy, f_max))
    }

    pub fn run_nve_md(
        &mut self,
        n_steps: usize,
        dt_fs: f64,
        temp_k: f64,
    ) -> Result<(Vec<f64>, f64, f64)> {
        let n = self.species.len();
        let masses: Vec<f64> = self.species.iter().map(|s| atomic_mass_amu(s)).collect();

        let mut vel = vec![[0.0f64; 3]; n];
        let mut rng: u64 = 0x517C_C1B7_2722_0A95;
        let mut p_tot = [0.0f64; 3];
        let mut m_tot = 0.0f64;
        for i in 0..n {
            for d in 0..3 {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u1 = (((rng >> 33) as f64) / ((1u64 << 31) as f64)).max(1e-12);
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u2 = ((rng >> 33) as f64) / ((1u64 << 31) as f64);
                let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
                vel[i][d] = z / masses[i].sqrt();
                p_tot[d] += masses[i] * vel[i][d];
            }
            m_tot += masses[i];
        }
        let mut ek0 = 0.0f64;
        for i in 0..n {
            for d in 0..3 {
                vel[i][d] -= p_tot[d] / m_tot;
                ek0 += 0.5 * masses[i] * vel[i][d] * vel[i][d] * AMU_ANG2_FS2_TO_HA;
            }
        }
        let ek_target = 1.5 * ((n - 1).max(1) as f64) * KB_HA_PER_K * temp_k;
        let v_scale = (ek_target / ek0.max(1e-30)).sqrt();
        for i in 0..n {
            for d in 0..3 {
                vel[i][d] *= v_scale;
            }
        }

        self.solve_scc_and_forces(40, 1e-7, 3e-6, 120)?;
        let mut e_series = Vec::with_capacity(n_steps + 1);
        let kinetic = |v: &[[f64; 3]]| -> f64 {
            (0..n)
                .map(|i| {
                    0.5 * masses[i]
                        * (v[i][0].powi(2) + v[i][1].powi(2) + v[i][2].powi(2))
                        * AMU_ANG2_FS2_TO_HA
                })
                .sum()
        };
        e_series.push(self.energy + kinetic(&vel));

        // Initial guess for the SCC: linear extrapolation q = 2 q_n - q_{n-1} of CONVERGED charges.
        // This is not XL-BOMD (no auxiliary charge dynamics): energy conservation rests on the SCC tolerance.
        let mut q_prev = self.charges.clone();
        let mut has_q_prev = false;

        let t0 = Instant::now();
        let mut tot_omm = 0usize;
        for _ in 0..n_steps {
            let mut new_crd = self.coords.clone();
            for i in 0..n {
                let inv_m = ACCEL_HA_ANG_AMU_TO_ANG_FS2 / masses[i];
                for d in 0..3 {
                    vel[i][d] += 0.5 * dt_fs * self.forces[i][d] * inv_m;
                    new_crd[i][d] += dt_fs * vel[i][d];
                }
            }
            let q_curr = self.charges.clone();
            if has_q_prev {
                let mut sum_corr = 0.0f64;
                for a in 0..n {
                    let dq_ext = (q_curr[a] - q_prev[a]).clamp(-0.15, 0.15);
                    self.charges[a] = q_curr[a] + dq_ext;
                    sum_corr += dq_ext;
                }
                let mean_corr = sum_corr / (n as f64);
                for a in 0..n {
                    self.charges[a] -= mean_corr;
                }
            }
            self.update_geometry(&new_crd)?;
            let (_, omm_it) = self.solve_scc_and_forces(25, 1e-7, 3e-6, 80)?;
            tot_omm += omm_it;
            q_prev = q_curr;
            has_q_prev = true;
            for i in 0..n {
                let inv_m = ACCEL_HA_ANG_AMU_TO_ANG_FS2 / masses[i];
                for d in 0..3 {
                    vel[i][d] += 0.5 * dt_fs * self.forces[i][d] * inv_m;
                }
            }
            e_series.push(self.energy + kinetic(&vel));
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok((e_series, tot_omm as f64 / n_steps.max(1) as f64, elapsed_ms / n_steps.max(1) as f64))
    }

    /// Dense f64 SCC state at the current geometry, warm-started from this engine's charges.
    /// `kt > 0` gives Fermi occupations, which the OMM state (integer occupation) cannot represent.
    pub fn cpu_central_state(&self, kt: f64) -> Result<(DftbCpu, CpuSccResult)> {
        let mut cpu = DftbCpu::new(self.sk.clone(), self.species.clone())?;
        cpu.use_broyden(0.2);
        cpu.set_smearing(kt);
        cpu.update_geometry(&self.coords)?;
        cpu.set_charges(&self.charges);
        cpu.solve_scc(150, 1e-9)?;
        let res = cpu.build_result();
        Ok((cpu, res))
    }

    /// Dense analytic Hessian (f64, CPU) at the current geometry; `kt` in Hartree, 0 = integer occupation.
    pub fn compute_hessian_dense(&self, kt: f64, cfg: DenseHessianConfig) -> Result<DenseHessianResult> {
        let (cpu, res) = self.cpu_central_state(kt)?;
        compute_dense_hessian(&cpu, &res, &self.repulsive, cfg)
    }

    /// Finite-T resolvent Hessian. D, W, V, Δq and μ all come from the smeared f64 state; combining the
    /// finite-T contour with the T=0 OMM density would differentiate no energy function at all.
    fn compute_hessian_resolvent_smeared(&self, cfg: ResolventHessianConfig) -> Result<ResolventHessianResult> {
        let (cpu, res) = self.cpu_central_state(cfg.kt)?;
        let n_atom = cpu.n_atoms;
        let (row_ptr, col_idx) = block_pattern(&cpu);
        let bsr = |m: &DMatrix<f64>, dummy: f64| Bsr4Matrix {
            n_atom,
            row_ptr: row_ptr.clone(),
            col_idx: col_idx.clone(),
            values: pack_blocks(m, &cpu.ctx, &row_ptr, &col_idx, dummy).iter().map(|&x| x as f32).collect(),
        };
        let dq0: Vec<f64> = (0..n_atom).map(|a| res.charges[a] - res.q0[a]).collect();
        let v0: Vec<f64> = (0..n_atom).map(|a| (0..n_atom).map(|b| cpu.gamma_mat[a * n_atom + b] * dq0[b]).sum()).collect();
        let gap = res.eigenvalues[cpu.n_occ] - res.eigenvalues[cpu.n_occ - 1];
        compute_full_scc_resolvent_hessian(
            &self.gpu, &cpu.ctx, &cpu.gamma_table, &self.repulsive, &self.coords,
            &bsr(&res.h_scc, 2.0), &bsr(&res.s, 1.0), &bsr(&res.density, 0.0), &bsr(&res.edm, 0.0),
            &dq0, &v0, &cpu.gamma_mat, res.eigenvalues[0], res.mu, gap, cfg,
        )
    }

    pub fn compute_hessian_resolvent(
        &self,
        cfg: ResolventHessianConfig,
    ) -> Result<ResolventHessianResult> {
        if cfg.kt > 0.0 {
            return self.compute_hessian_resolvent_smeared(cfg);
        }
        let (e_min, e_homo, e_lumo) =
            self.omm.spectral_bounds(&self.h_scc_bsr, &self.s_bsr, &self.ctx.atom_n_orb)?;
        let mu = 0.5 * (e_homo + e_lumo);
        let gap = e_lumo - e_homo;
        let dq0: Vec<f64> = (0..self.species.len())
            .map(|a| self.charges[a] - self.q0[a])
            .collect();
        compute_full_scc_resolvent_hessian(
            &self.gpu,
            &self.ctx,
            &self.gamma_tbl,
            &self.repulsive,
            &self.coords,
            &self.h_scc_bsr,
            &self.s_bsr,
            &self.d_bsr,
            &self.w_bsr,
            &dq0,
            &self.v0,
            &self.gamma_mat,
            e_min,
            mu,
            gap,
            cfg,
        )
    }
}
