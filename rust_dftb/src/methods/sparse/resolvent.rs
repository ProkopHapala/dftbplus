//! Matrix-free ultra-sparse GPU Contour-Resolvent Green's function solver (`G(z) = (z·S − H)⁻¹`).
//!
//! Operates EXCLUSIVELY on the physical ultra-sparse `M_HS` matrices `H` and `S`
//! applied to tall-skinny blocks of `M` complex vectors (`SpMM`), completely avoiding:
//! - `Z = S⁻¹` inversion and fill-in
//! - `M_K` / `M_TKS` matrix-matrix densification and mask truncation floors
//! - `MAX_LEFT_BLOCKS` shared-memory caps (`bsr4_zhs_spmm` tiles in ~2.1 KiB `__local`)
//!
//! For any gapped system with chemical potential `mu` in `(e_homo, e_lumo)`,
//! Möbius-stretched circular contour quadrature in the upper half-plane yields:
//!   `K   = Σ_p Re( w_p · G(z_p) )`
//!   `W   = Σ_p Re( w_p · z_p · G(z_p) )`
//!   `δK  = Σ_p Re( w_p · G(z_p) · (δH − z_p δS) · G(z_p) )`
//!   `δW  = Σ_p Re( w_p · z_p · G(z_p) · (δH − z_p δS) · G(z_p) )`
//! where a single-atom nuclear displacement has rank `≤ 2m` (`m=1` for H, `m=4` for Si/C),
//! requiring only `4m` vector solves for all 3 Cartesian directions `(x, y, z)` of an atom
//! (`E_a` is shared across `x, y, z`).

use crate::core::error::{DftbError, Result};
use crate::core::symmetry::AtomSymmetry;
use crate::methods::dftb::dftb_cpu::SystemContextStatic;
use crate::methods::dftb::forces::{gamma_prime_full, RepulsiveSpline};
use crate::methods::dftb::gamma::GammaTable;
use crate::methods::dftb::rotation::{DirectionCosines, Rotation};
use crate::methods::sparse::bsr4::{Bsr4Matrix, BS, BS2};
use crate::methods::sparse::gpu_sparse::{GpuBsrMatrix, SparseBsr4Gpu};
use crate::qmqm::gpu_runtime::map_ocl_err;
use nalgebra::DMatrix;
use ocl::{Buffer, Kernel, Program, SpatialDims};
use std::time::Instant;

const R_MTILE: usize = 32;
const R_TILE_W: usize = 2 * R_MTILE; // 64 columns per pole tile
const R_RED_WG: usize = 128;
const MAX_P_BATCH: usize = 4;
const MAX_CHI_SLOTS: usize = 16;
const MAX_COL_SLOTS: usize = 48;
const ANG2BOHR: f64 = 1.889_726_133;

/// One quadrature pole in the upper half-plane (already includes the `1/N_p` weight).
#[derive(Debug, Clone, Copy)]
pub struct ContourPole {
    pub z_re: f64,
    pub z_im: f64,
    pub w_re: f64,
    pub w_im: f64,
}

/// Build `n_poles` Möbius-stretched circular contour poles in the upper half-plane
/// enclosing `[e_min - pad, mu]` with nodes clustered near the gap at `mu`.
pub fn mobius_contour_poles(e_min: f64, mu: f64, gap_est: f64, n_poles: usize) -> Vec<ContourPole> {
    assert!(n_poles >= 2, "mobius_contour_poles: need n_poles >= 2");
    assert!(mu > e_min, "mobius_contour_poles: mu={mu} must exceed e_min={e_min}");
    let e_lo = e_min - 0.5;
    let center = 0.5 * (e_lo + mu);
    let radius = 0.5 * (mu - e_lo);
    let s = (gap_est.max(1e-3) / (2.0 * radius)).sqrt().clamp(0.05, 0.99);
    let alpha = ((1.0 - s) / (1.0 + s)).clamp(0.0, 0.85);
    let one_m_a2 = 1.0 - alpha * alpha;
    let inv_np = 1.0 / (n_poles as f64);

    let mut poles = Vec::with_capacity(n_poles);
    for k in 0..n_poles {
        let u = std::f64::consts::PI * (k as f64 + 0.5) * inv_np;
        let (su, cu) = u.sin_cos(); // e^{iu} = (cu, su)
        // denom = 1 + alpha * e^{iu}
        let dr = 1.0 + alpha * cu;
        let di = alpha * su;
        let d2 = dr * dr + di * di;
        // zeta = (e^{iu} + alpha) / (1 + alpha * e^{iu})
        let nr = cu + alpha;
        let ni = su;
        let zr = (nr * dr + ni * di) / d2;
        let zi = (ni * dr - nr * di) / d2;
        let z_re = center + radius * zr;
        let z_im = radius * zi;
        // denom^2 = (dr + i di)^2
        let d2r = dr * dr - di * di;
        let d2i = 2.0 * dr * di;
        let d4 = d2r * d2r + d2i * d2i;
        // w = (radius / N_p) * (1 - alpha^2) * e^{iu} / denom^2
        let fac = radius * inv_np * one_m_a2;
        let w_re = fac * (cu * d2r + su * d2i) / d4;
        let w_im = fac * (su * d2r - cu * d2i) / d4;
        poles.push(ContourPole { z_re, z_im, w_re, w_im });
    }
    poles
}

/// Complex Fermi-Dirac function `f(z) = 1 / (1 + exp((z - mu) / kt))`.
fn complex_fermi(z_re: f64, z_im: f64, mu: f64, kt: f64) -> (f64, f64) {
    let x = (z_re - mu) / kt;
    let y = z_im / kt;
    if x > 50.0 {
        // exp(-x) * exp(-i y)
        let em = (-x).exp();
        let (sy, cy) = y.sin_cos();
        return (em * cy, -em * sy);
    }
    if x < -50.0 {
        return (1.0, 0.0);
    }
    let ex = x.exp();
    let (sy, cy) = y.sin_cos();
    let dr = 1.0 + ex * cy;
    let di = ex * sy;
    let d2 = dr * dr + di * di;
    (dr / d2, -di / d2)
}

/// Gauss-Legendre nodes and weights on `[-1, 1]` (Newton-Raphson on Legendre P_n).
fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    let mut out = Vec::with_capacity(n);
    let m = (n + 1) / 2;
    let pi = std::f64::consts::PI;
    for i in 0..m {
        let mut x = (pi * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut dp = 0.0;
        for _ in 0..20 {
            let mut p0 = 1.0;
            let mut p1 = x;
            for k in 2..=n {
                let pk = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / (k as f64);
                p0 = p1;
                p1 = pk;
            }
            dp = (n as f64) * (x * p1 - p0) / (x * x - 1.0);
            let dx = p1 / dp;
            x -= dx;
            if dx.abs() < 1e-15 {
                break;
            }
        }
        let w = 2.0 / ((1.0 - x * x) * dp * dp);
        out.push((-x, w));
        if i != n - 1 - i {
            out.push((x, w));
        }
    }
    out.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    out
}

/// Finite-temperature Fermi–Dirac / Matsubara keyhole contour poles (`f(E) = 1 / (1 + exp((E - mu)/kt))`).
///
/// Works for **metals, zero-gap graphene ribbons, semiconductors, and insulators** alike!
/// Uses the exact 2-segment TranSIESTA/OpenMX keyhole contour + Matsubara residues:
/// 1. Quarter-ellipse arc from `e_lo = e_min - 0.5` to `(mu - 16*kt) + i*y_cross` (where `f(z) ≈ 1`),
///    with `n_arc` Gauss–Legendre nodes.
/// 2. Short horizontal line across `[mu - 16*kt, mu + 16*kt]` at exact height `y_cross = 2*n_mat*pi*kt`
///    (an even multiple of `pi*kt`, so `f(z)` is purely REAL and monotonic with zero oscillations!),
///    with `n_arc` Gauss–Legendre nodes.
/// 3. `n_mat` exact Matsubara poles `z_m = mu + i*(2m - 1)*pi*kt` (`w_m = 2*kt`) inside the contour
///    (default `n_mat = 4`, giving only `~20` total poles for ANY temperature, exact to `~1e-7`,
///    with `Im(z_p) >= pi*kt` even at `gap = 0`!).
///
/// Plugs directly into `ResolventSolver` with ZERO kernel changes and ZERO `S^-1`!
pub fn fermi_contour_poles(e_min: f64, mu: f64, kt: f64, n_arc: usize) -> Vec<ContourPole> {
    assert!(kt > 0.0 && n_arc >= 6, "fermi_contour_poles: need kt > 0 and n_arc >= 6");
    let pi = std::f64::consts::PI;
    let n_mat = 4usize; // y_cross = 8*pi*kt — exact even multiple of pi*kt!
    let y_cross = 2.0 * (n_mat as f64) * pi * kt;
    let half_w = 16.0 * kt; // f(mu + 16*kt) = 1.1e-7, 1 - f(mu - 16*kt) = 1.1e-7
    let x_left = mu - half_w;
    let e_lo = (e_min - 0.5).min(x_left - 0.5);
    let a_rad = x_left - e_lo;

    let gl = gauss_legendre(n_arc);
    let mut poles = Vec::with_capacity(2 * n_arc + n_mat);

    // 1. Tall circular arc from (e_lo, 0) to (x_left, y_cross) centered on real axis:
    //    R_arc = (a_rad^2 + y_cross^2) / (2 * a_rad) >> y_cross (stays far from real-axis spectrum!),
    //    angle theta in [theta0, pi] traversed counterclockwise -> Re(z) <= x_left everywhere!
    let r_arc = (a_rad * a_rad + y_cross * y_cross) / (2.0 * a_rad);
    let c_arc = e_lo + r_arc;
    let theta0 = y_cross.atan2(x_left - c_arc);
    let half_span = 0.5 * (pi - theta0);
    let mid_theta = 0.5 * (pi + theta0);
    for &(xi, wi) in &gl {
        let theta = mid_theta + half_span * xi;
        let dtheta = half_span * wi;
        let (st, ct) = theta.sin_cos();
        let z_re = c_arc + r_arc * ct;
        let z_im = r_arc * st;
        let (fr, fi) = complex_fermi(z_re, z_im, mu, kt);
        let gr = (r_arc / pi) * dtheta * ct;
        let gi = (r_arc / pi) * dtheta * st;
        let w_re = fr * gr - fi * gi;
        let w_im = fr * gi + fi * gr;
        poles.push(ContourPole { z_re, z_im, w_re, w_im });
    }

    // 2. Horizontal line across Fermi strip: u in [-half_w, +half_w], traversed right -> left (dz = -du)
    //    At y_cross = 2*n_mat*pi*kt, f(mu + u + i*y_cross) = 1 / (1 + exp(u/kt)) is purely REAL!
    //    dz/(pi*i) = (-du)/(pi*i) = +i * du / pi
    for &(xi, wi) in &gl {
        let u = half_w * xi;
        let du = half_w * wi;
        let z_re = mu + u;
        let z_im = y_cross;
        let f_real = 1.0 / (1.0 + (u / kt).exp());
        poles.push(ContourPole {
            z_re,
            z_im,
            w_re: 0.0,
            w_im: (f_real / pi) * du,
        });
    }

    // 3. Exact Matsubara poles strictly inside the keyhole contour
    for m in 1..=n_mat {
        poles.push(ContourPole {
            z_re: mu,
            z_im: (2 * m - 1) as f64 * pi * kt,
            w_re: 2.0 * kt,
            w_im: 0.0,
        });
    }
    poles
}

/// Statistics from one pole solve `(z S - H) X = B`.
#[derive(Debug, Clone, Copy)]
pub struct PoleSolveStats {
    pub iters: usize,
    pub max_rel_res: f64,
    pub converged: bool,
}

/// Persistent GPU multi-RHS PCOCG solver on the ultra-sparse `M_HS` structure.
pub struct ResolventSolver {
    n_atom: usize,
    n_orb: usize,
    max_m: usize,
    max_tiles: usize,
    nblock_hs: usize,
    _program: Program,
    k_spmm: Kernel,
    k_spmm_multi: Kernel,
    k_precond: Kernel,
    k_precond_multi: Kernel,
    k_init: Kernel,
    k_init_multi: Kernel,
    k_dots: Kernel,
    k_alpha: Kernel,
    k_xrz: Kernel,
    k_xrz_multi: Kernel,
    k_beta: Kernel,
    k_p: Kernel,
    k_accum_hs: Kernel,
    k_accum_chi: Kernel,
    k_accum_hess_mull: Kernel,
    k_accum_batch_multi: Kernel,
    k_build_rhs: Kernel,
    k_build_rhs_multi: Kernel,
    k_zero_f32: Kernel,
    // Persistent device buffers (zero allocations during solves!)
    block_row: Buffer<u32>,
    inv_diag: Buffer<f32>,       // 2 * n_orb (single-pole)
    inv_diag_multi: Buffer<f32>, // 2 * n_orb * max_tiles (multi-pole)
    z_tiles_buf: Buffer<f32>,    // 2 * max_tiles
    w_tiles_buf: Buffer<f32>,    // 2 * max_tiles
    wz_tiles_buf: Buffer<f32>,   // 2 * max_tiles
    b_buf: Buffer<f32>,          // 2 * n_orb * max_m
    uh_buf: Buffer<f32>,         // n_orb * max_m (real static U_H for device RHS build)
    us_buf: Buffer<f32>,         // n_orb * max_m (real static U_S for device RHS build)
    x_buf: Buffer<f32>,
    r_buf: Buffer<f32>,
    z_buf: Buffer<f32>,
    p_buf: Buffer<f32>,
    ap_buf: Buffer<f32>,
    rho_buf: Buffer<f32>,     // 2 * max_m
    rho_new_buf: Buffer<f32>, // 2 * max_m
    denom_buf: Buffer<f32>,   // 2 * max_m
    alpha_buf: Buffer<f32>,   // 2 * max_m
    beta_buf: Buffer<f32>,    // 2 * max_m
    b_norm2_buf: Buffer<f32>, // max_m
    res2_buf: Buffer<f32>,    // max_m
    active_buf: Buffer<i32>,  // max_m
    dk_hs_buf: Buffer<f32>,   // 16 * nblock_hs
    dw_hs_buf: Buffer<f32>,   // 16 * nblock_hs
    chi_col_buf: Buffer<f32>, // MAX_CHI_SLOTS * n_atom
    phi_el_buf: Buffer<f32>,  // MAX_COL_SLOTS * 3 * n_atom
    m_dk_buf: Buffer<f32>,    // MAX_COL_SLOTS * n_atom
    // Persistent host staging
    active_host: Vec<i32>,
    b_norm2_host: Vec<f32>,
    res2_host: Vec<f32>,
    z_tiles_host: Vec<f32>,
    w_tiles_host: Vec<f32>,
    wz_tiles_host: Vec<f32>,
}

impl ResolventSolver {
    /// Allocate persistent workspace for `M <= max_m` simultaneous complex RHS vectors
    /// on the ultra-sparse `M_HS` structure of `h_hs` / `s_hs`.
    pub fn new(gpu: &SparseBsr4Gpu, h_hs: &Bsr4Matrix, max_m: usize) -> Result<Self> {
        let n_atom = h_hs.n_atom;
        let n_orb = 4 * n_atom;
        let nblock_hs = h_hs.col_idx.len();
        if n_atom == 0 || max_m == 0 {
            return Err(DftbError::InvalidInput(format!(
                "ResolventSolver::new: invalid n_atom={n_atom} max_m={max_m}"
            )));
        }
        let max_tiles = (max_m / R_TILE_W).max(1);
        let program = Program::builder()
            .src(include_str!("resolvent.cl"))
            .cmplr_def("R_MTILE", R_MTILE as i32)
            .cmplr_def("R_BTILE", 16i32)
            .cmplr_def("R_RED_WG", R_RED_WG as i32)
            .devices(gpu.runtime().device().clone())
            .build(gpu.runtime().context())
            .map_err(map_ocl_err)?;

        let mut brow = vec![0u32; nblock_hs];
        for i in 0..n_atom {
            for b in h_hs.row_ptr[i] as usize..h_hs.row_ptr[i + 1] as usize {
                brow[b] = i as u32;
            }
        }
        let block_row = gpu.buf_u32(&brow)?;
        let inv_diag = gpu.zero_f32(2 * n_orb)?;
        let inv_diag_multi = gpu.zero_f32(2 * n_orb * max_tiles)?;
        let z_tiles_buf = gpu.zero_f32(2 * max_tiles)?;
        let w_tiles_buf = gpu.zero_f32(2 * max_tiles)?;
        let wz_tiles_buf = gpu.zero_f32(2 * max_tiles)?;
        let vec_len = 2 * n_orb * max_m;
        let b_buf = gpu.zero_f32(vec_len)?;
        let uh_buf = gpu.zero_f32(n_orb * max_m)?;
        let us_buf = gpu.zero_f32(n_orb * max_m)?;
        let x_buf = gpu.zero_f32(vec_len)?;
        let r_buf = gpu.zero_f32(vec_len)?;
        let z_buf = gpu.zero_f32(vec_len)?;
        let p_buf = gpu.zero_f32(vec_len)?;
        let ap_buf = gpu.zero_f32(vec_len)?;
        let rho_buf = gpu.zero_f32(2 * max_m)?;
        let rho_new_buf = gpu.zero_f32(2 * max_m)?;
        let denom_buf = gpu.zero_f32(2 * max_m)?;
        let alpha_buf = gpu.zero_f32(2 * max_m)?;
        let beta_buf = gpu.zero_f32(2 * max_m)?;
        let b_norm2_buf = gpu.zero_f32(max_m)?;
        let res2_buf = gpu.zero_f32(max_m)?;
        let active_buf = gpu.buf_i32(&vec![1i32; max_m])?;
        let dk_hs_buf = gpu.zero_f32(16 * nblock_hs.max(1))?;
        let dw_hs_buf = gpu.zero_f32(16 * nblock_hs.max(1))?;
        let chi_col_buf = gpu.zero_f32(MAX_CHI_SLOTS * n_atom)?;
        let phi_el_buf = gpu.zero_f32(MAX_COL_SLOTS * 3 * n_atom)?;
        let m_dk_buf = gpu.zero_f32(MAX_COL_SLOTS * n_atom)?;

        let queue = gpu.runtime().queue().clone();
        let dummy_u32 = gpu.buf_u32(&[0u32])?;
        let dummy_f32 = gpu.zero_f32(1)?;

        let k_spmm = Kernel::builder()
            .program(&program).name("bsr4_zhs_spmm").queue(queue.clone())
            .arg(n_atom as u32).arg(max_m as u32).arg(0.0f32).arg(0.0f32)
            .arg(&dummy_u32).arg(&dummy_u32).arg(&dummy_f32).arg(&dummy_f32)
            .arg(&p_buf).arg(&ap_buf).arg(&active_buf)
            .build().map_err(map_ocl_err)?;
        let k_spmm_multi = Kernel::builder()
            .program(&program).name("bsr4_zhs_spmm_multi").queue(queue.clone())
            .arg(n_atom as u32).arg(1u32).arg(&z_tiles_buf)
            .arg(&dummy_u32).arg(&dummy_u32).arg(&dummy_f32).arg(&dummy_f32)
            .arg(&p_buf).arg(&ap_buf).arg(&active_buf)
            .build().map_err(map_ocl_err)?;
        let k_precond = Kernel::builder()
            .program(&program).name("cocg_build_diag_precond").queue(queue.clone())
            .arg(n_atom as u32).arg(0.0f32).arg(0.0f32)
            .arg(&dummy_u32).arg(&dummy_f32).arg(&inv_diag)
            .build().map_err(map_ocl_err)?;
        let k_precond_multi = Kernel::builder()
            .program(&program).name("cocg_build_diag_precond_multi").queue(queue.clone())
            .arg(n_atom as u32).arg(1u32).arg(&z_tiles_buf)
            .arg(&dummy_u32).arg(&dummy_f32).arg(&inv_diag_multi)
            .build().map_err(map_ocl_err)?;
        let k_init = Kernel::builder()
            .program(&program).name("cocg_init_vecs").queue(queue.clone())
            .arg(n_orb as u32).arg(max_m as u32)
            .arg(&b_buf).arg(&inv_diag).arg(&x_buf).arg(&r_buf).arg(&z_buf).arg(&p_buf)
            .build().map_err(map_ocl_err)?;
        let k_init_multi = Kernel::builder()
            .program(&program).name("cocg_init_vecs_multi").queue(queue.clone())
            .arg(n_orb as u32).arg(1u32)
            .arg(&b_buf).arg(&inv_diag_multi).arg(&x_buf).arg(&r_buf).arg(&z_buf).arg(&p_buf)
            .build().map_err(map_ocl_err)?;
        let k_dots = Kernel::builder()
            .program(&program).name("cocg_col_dots").queue(queue.clone())
            .arg(n_orb as u32).arg(max_m as u32)
            .arg(&r_buf).arg(&z_buf).arg(&active_buf).arg(&rho_buf).arg(&b_norm2_buf)
            .build().map_err(map_ocl_err)?;
        let k_alpha = Kernel::builder()
            .program(&program).name("cocg_calc_alpha").queue(queue.clone())
            .arg(max_m as u32).arg(&rho_buf).arg(&denom_buf).arg(&alpha_buf).arg(&active_buf)
            .build().map_err(map_ocl_err)?;
        let k_xrz = Kernel::builder()
            .program(&program).name("cocg_update_xrz").queue(queue.clone())
            .arg(n_orb as u32).arg(max_m as u32)
            .arg(&alpha_buf).arg(&active_buf).arg(&inv_diag)
            .arg(&p_buf).arg(&ap_buf).arg(&x_buf).arg(&r_buf).arg(&z_buf)
            .build().map_err(map_ocl_err)?;
        let k_xrz_multi = Kernel::builder()
            .program(&program).name("cocg_update_xrz_multi").queue(queue.clone())
            .arg(n_orb as u32).arg(1u32)
            .arg(&alpha_buf).arg(&active_buf).arg(&inv_diag_multi)
            .arg(&p_buf).arg(&ap_buf).arg(&x_buf).arg(&r_buf).arg(&z_buf)
            .build().map_err(map_ocl_err)?;
        let k_beta = Kernel::builder()
            .program(&program).name("cocg_calc_beta").queue(queue.clone())
            .arg(max_m as u32).arg(1.0e-10f32)
            .arg(&rho_new_buf).arg(&res2_buf).arg(&b_norm2_buf)
            .arg(&rho_buf).arg(&beta_buf).arg(&active_buf)
            .build().map_err(map_ocl_err)?;
        let k_p = Kernel::builder()
            .program(&program).name("cocg_update_p").queue(queue.clone())
            .arg(n_orb as u32).arg(max_m as u32)
            .arg(&beta_buf).arg(&active_buf).arg(&z_buf).arg(&p_buf)
            .build().map_err(map_ocl_err)?;
        let k_accum_hs = Kernel::builder()
            .program(&program).name("resolvent_accum_dk_dw_hs").queue(queue.clone())
            .arg(nblock_hs as u32).arg(max_m as u32).arg(0u32).arg(0u32).arg(0u32)
            .arg(0.0f32).arg(0.0f32).arg(0.0f32).arg(0.0f32)
            .arg(&block_row).arg(&dummy_u32).arg(&x_buf).arg(&dk_hs_buf).arg(&dw_hs_buf)
            .build().map_err(map_ocl_err)?;
        let k_accum_chi = Kernel::builder()
            .program(&program).name("resolvent_accum_chi_col").queue(queue.clone())
            .arg(n_atom as u32).arg(max_m as u32).arg(0u32).arg(0u32).arg(0u32).arg(0u32)
            .arg(0.0f32).arg(0.0f32)
            .arg(&dummy_u32).arg(&dummy_u32).arg(&dummy_f32).arg(&x_buf).arg(&chi_col_buf)
            .build().map_err(map_ocl_err)?;
        let k_accum_hess_mull = Kernel::builder()
            .program(&program).name("resolvent_accum_hess_mull_dir").queue(queue.clone())
            .arg(n_atom as u32).arg(max_m as u32).arg(0u32).arg(0u32).arg(0u32).arg(0u32)
            .arg(0.0f32).arg(0.0f32).arg(0.0f32).arg(0.0f32)
            .arg(&dummy_u32).arg(&dummy_u32)
            .arg(&dummy_f32).arg(&dummy_f32).arg(&dummy_f32).arg(&dummy_f32)
            .arg(&dummy_f32).arg(&dummy_f32).arg(&dummy_f32)
            .arg(&x_buf).arg(&phi_el_buf).arg(&m_dk_buf)
            .build().map_err(map_ocl_err)?;
        let k_accum_batch_multi = Kernel::builder()
            .program(&program).name("resolvent_accum_batch_multi_pole").queue(queue.clone())
            .arg(n_atom as u32).arg(1u32).arg(1u32).arg(1u32)
            .arg(&w_tiles_buf).arg(&wz_tiles_buf)
            .arg(&dummy_u32).arg(&dummy_u32)
            .arg(&dummy_f32).arg(&dummy_f32).arg(&dummy_f32).arg(&dummy_f32)
            .arg(&dummy_f32).arg(&dummy_f32).arg(&dummy_f32)
            .arg(&x_buf).arg(&chi_col_buf).arg(&phi_el_buf).arg(&m_dk_buf)
            .build().map_err(map_ocl_err)?;
        let k_build_rhs = Kernel::builder()
            .program(&program).name("resolvent_build_rhs_z").queue(queue.clone())
            .arg(n_orb as u32).arg(max_m as u32).arg(0.0f32).arg(0.0f32)
            .arg(&uh_buf).arg(&us_buf).arg(&b_buf)
            .build().map_err(map_ocl_err)?;
        let k_build_rhs_multi = Kernel::builder()
            .program(&program).name("resolvent_build_rhs_multi_z").queue(queue.clone())
            .arg(n_orb as u32).arg(1u32).arg(1u32).arg(&z_tiles_buf)
            .arg(&uh_buf).arg(&us_buf).arg(&b_buf)
            .build().map_err(map_ocl_err)?;
        let k_zero_f32 = Kernel::builder()
            .program(&program).name("resolvent_zero_f32").queue(queue)
            .arg(1u32).arg(&chi_col_buf)
            .build().map_err(map_ocl_err)?;

        Ok(Self {
            n_atom,
            n_orb,
            max_m,
            max_tiles,
            nblock_hs,
            _program: program,
            k_spmm,
            k_spmm_multi,
            k_precond,
            k_precond_multi,
            k_init,
            k_init_multi,
            k_dots,
            k_alpha,
            k_xrz,
            k_xrz_multi,
            k_beta,
            k_p,
            k_accum_hs,
            k_accum_chi,
            k_accum_hess_mull,
            k_accum_batch_multi,
            k_build_rhs,
            k_build_rhs_multi,
            k_zero_f32,
            block_row,
            inv_diag,
            inv_diag_multi,
            z_tiles_buf,
            w_tiles_buf,
            wz_tiles_buf,
            b_buf,
            uh_buf,
            us_buf,
            x_buf,
            r_buf,
            z_buf,
            p_buf,
            ap_buf,
            rho_buf,
            rho_new_buf,
            denom_buf,
            alpha_buf,
            beta_buf,
            b_norm2_buf,
            res2_buf,
            active_buf,
            dk_hs_buf,
            dw_hs_buf,
            chi_col_buf,
            phi_el_buf,
            m_dk_buf,
            active_host: vec![1i32; max_m],
            b_norm2_host: vec![0.0f32; max_m],
            res2_host: vec![0.0f32; max_m],
            z_tiles_host: vec![0.0f32; 2 * max_tiles],
            w_tiles_host: vec![0.0f32; 2 * max_tiles],
            wz_tiles_host: vec![0.0f32; 2 * max_tiles],
        })
    }

    pub fn x_buf(&self) -> &Buffer<f32> { &self.x_buf }
    pub fn dk_hs_buf(&self) -> &Buffer<f32> { &self.dk_hs_buf }
    pub fn dw_hs_buf(&self) -> &Buffer<f32> { &self.dw_hs_buf }

    /// Upload static real `(U_H, U_S)` (`n_orb * m` floats each) ONCE before a pole loop.
    /// Then call `solve_pole_device_rhs` for every pole with ZERO host assembly and ZERO PCIe!
    pub fn upload_uh_us(&self, m: usize, uh: &[f32], us: &[f32]) -> Result<()> {
        let len = self.n_orb * m;
        if m == 0 || m > self.max_m || uh.len() != len || us.len() != len {
            return Err(DftbError::InvalidInput(format!(
                "ResolventSolver::upload_uh_us: m={m} max_m={} len={} uh={} us={}",
                self.max_m, len, uh.len(), us.len()
            )));
        }
        self.uh_buf.write(uh).len(len).enq().map_err(map_ocl_err)?;
        self.us_buf.write(us).len(len).enq().map_err(map_ocl_err)?;
        Ok(())
    }

    /// Build `B = U_H - z * U_S` on GPU and solve `(z * S - H) * X = B` with zero host RHS traffic.
    pub fn solve_pole_device_rhs(
        &mut self,
        h_dev: &GpuBsrMatrix,
        s_dev: &GpuBsrMatrix,
        z_re: f32,
        z_im: f32,
        m: usize,
        tol: f32,
        max_iter: usize,
        check_every: usize,
    ) -> Result<PoleSolveStats> {
        if m == 0 || m > self.max_m {
            return Err(DftbError::InvalidInput(format!(
                "ResolventSolver::solve_pole_device_rhs: m={m} max_m={}",
                self.max_m
            )));
        }
        let tot = self.n_orb * m;
        self.k_build_rhs.set_arg(1, m as u32).map_err(map_ocl_err)?;
        self.k_build_rhs.set_arg(2, z_re).map_err(map_ocl_err)?;
        self.k_build_rhs.set_arg(3, z_im).map_err(map_ocl_err)?;
        unsafe {
            self.k_build_rhs.cmd().global_work_size(tot).enq().map_err(map_ocl_err)?;
        }
        self.solve_pole_inner(h_dev, s_dev, z_re, z_im, m, tol, max_iter, check_every)
    }

    /// Solve `(z * S - H) * X = B` for `m <= max_m` complex RHS columns on GPU.
    /// `b_interleaved` holds `2 * n_orb * m` floats: `[re, im]` at `2 * (orb * m + col)`.
    /// Solution remains in `self.x_buf` (read back with `read_solution` if needed).
    pub fn solve_pole(
        &mut self,
        h_dev: &GpuBsrMatrix,
        s_dev: &GpuBsrMatrix,
        z_re: f32,
        z_im: f32,
        m: usize,
        b_interleaved: &[f32],
        tol: f32,
        max_iter: usize,
        check_every: usize,
    ) -> Result<PoleSolveStats> {
        if m == 0 || m > self.max_m || b_interleaved.len() != 2 * self.n_orb * m {
            return Err(DftbError::InvalidInput(format!(
                "ResolventSolver::solve_pole: m={m} max_m={} len={} != {}",
                self.max_m,
                b_interleaved.len(),
                2 * self.n_orb * m
            )));
        }
        self.b_buf.write(b_interleaved).len(2 * self.n_orb * m).enq().map_err(map_ocl_err)?;
        self.solve_pole_inner(h_dev, s_dev, z_re, z_im, m, tol, max_iter, check_every)
    }

    fn solve_pole_inner(
        &mut self,
        h_dev: &GpuBsrMatrix,
        s_dev: &GpuBsrMatrix,
        z_re: f32,
        z_im: f32,
        m: usize,
        tol: f32,
        max_iter: usize,
        check_every: usize,
    ) -> Result<PoleSolveStats> {
        let check_every = check_every.max(1);
        let tol2 = tol * tol;
        // Initialize active flags = 1 for columns 0..m
        for c in 0..m { self.active_host[c] = 1; }
        self.active_buf.write(&self.active_host[..m]).len(m).enq().map_err(map_ocl_err)?;

        // Build diagonal preconditioner inv_diag = 1 / (z - H_ii[r,r])
        self.k_precond.set_arg(1, z_re).map_err(map_ocl_err)?;
        self.k_precond.set_arg(2, z_im).map_err(map_ocl_err)?;
        self.k_precond.set_arg(3, h_dev.struct_.diag_block()).map_err(map_ocl_err)?;
        self.k_precond.set_arg(4, &h_dev.values).map_err(map_ocl_err)?;
        unsafe { self.k_precond.cmd().global_work_size(self.n_orb).enq().map_err(map_ocl_err)?; }

        // Init X=0, R=B, Z=inv_diag*R, P=Z
        let tot = self.n_orb * m;
        self.k_init.set_arg(1, m as u32).map_err(map_ocl_err)?;
        unsafe { self.k_init.cmd().global_work_size(tot).enq().map_err(map_ocl_err)?; }

        // Initial rho = R^T * Z and b_norm2 = ||B||^2 (coalesced tile reduction)
        let dot_tiles = (m + R_MTILE - 1) / R_MTILE;
        let dot_gws = dot_tiles * R_RED_WG;
        self.k_dots.set_arg(1, m as u32).map_err(map_ocl_err)?;
        self.k_dots.set_arg(2, &self.r_buf).map_err(map_ocl_err)?;
        self.k_dots.set_arg(3, &self.z_buf).map_err(map_ocl_err)?;
        self.k_dots.set_arg(5, &self.rho_buf).map_err(map_ocl_err)?;
        self.k_dots.set_arg(6, &self.b_norm2_buf).map_err(map_ocl_err)?;
        unsafe {
            self.k_dots.cmd()
                .global_work_size(dot_gws)
                .local_work_size(R_RED_WG)
                .enq().map_err(map_ocl_err)?;
        }

        // Bind invariant SpMM and vector-kernel args once for this pole
        let m_tiles = (m + 2 * R_MTILE - 1) / (2 * R_MTILE);
        let spmm_gws = SpatialDims::Two(self.n_atom * 4 * R_MTILE, m_tiles);
        let spmm_lws = SpatialDims::Two(4 * R_MTILE, 1);
        self.k_spmm.set_arg(1, m as u32).map_err(map_ocl_err)?;
        self.k_spmm.set_arg(2, z_re).map_err(map_ocl_err)?;
        self.k_spmm.set_arg(3, z_im).map_err(map_ocl_err)?;
        self.k_spmm.set_arg(4, h_dev.struct_.row_ptr()).map_err(map_ocl_err)?;
        self.k_spmm.set_arg(5, h_dev.struct_.col_idx()).map_err(map_ocl_err)?;
        self.k_spmm.set_arg(6, &h_dev.values).map_err(map_ocl_err)?;
        self.k_spmm.set_arg(7, &s_dev.values).map_err(map_ocl_err)?;

        self.k_alpha.set_arg(0, m as u32).map_err(map_ocl_err)?;
        self.k_xrz.set_arg(1, m as u32).map_err(map_ocl_err)?;
        self.k_beta.set_arg(0, m as u32).map_err(map_ocl_err)?;
        self.k_beta.set_arg(1, tol2).map_err(map_ocl_err)?;
        self.k_p.set_arg(1, m as u32).map_err(map_ocl_err)?;

        // Read initial b_norm2 once (also checks for zero columns -> mark inactive)
        self.b_norm2_buf.read(&mut self.b_norm2_host[..m]).len(m).enq().map_err(map_ocl_err)?;
        let mut any_live = false;
        for c in 0..m {
            if self.b_norm2_host[c] <= 1.0e-30 {
                self.active_host[c] = 0;
            } else {
                any_live = true;
            }
        }
        if !any_live {
            return Ok(PoleSolveStats { iters: 0, max_rel_res: 0.0, converged: true });
        }
        self.active_buf.write(&self.active_host[..m]).len(m).enq().map_err(map_ocl_err)?;

        let mut iters_done = 0usize;
        for it in 1..=max_iter {
            iters_done = it;
            // 1. AP = (z S - H) * P
            unsafe {
                self.k_spmm.cmd().global_work_size(spmm_gws).local_work_size(spmm_lws)
                    .enq().map_err(map_ocl_err)?;
            }
            // 2. denom = P^T * AP
            self.k_dots.set_arg(2, &self.p_buf).map_err(map_ocl_err)?;
            self.k_dots.set_arg(3, &self.ap_buf).map_err(map_ocl_err)?;
            self.k_dots.set_arg(5, &self.denom_buf).map_err(map_ocl_err)?;
            self.k_dots.set_arg(6, &self.res2_buf).map_err(map_ocl_err)?; // scratch
            unsafe {
                self.k_dots.cmd().global_work_size(dot_gws).local_work_size(R_RED_WG)
                    .enq().map_err(map_ocl_err)?;
            }
            // 3. alpha = rho / denom
            unsafe { self.k_alpha.cmd().global_work_size(m).enq().map_err(map_ocl_err)?; }
            // 4. X += alpha*P, R -= alpha*AP, Z = inv_diag * R
            unsafe { self.k_xrz.cmd().global_work_size(tot).enq().map_err(map_ocl_err)?; }
            // 5. rho_new = R^T * Z, res2 = ||R||^2
            self.k_dots.set_arg(2, &self.r_buf).map_err(map_ocl_err)?;
            self.k_dots.set_arg(3, &self.z_buf).map_err(map_ocl_err)?;
            self.k_dots.set_arg(5, &self.rho_new_buf).map_err(map_ocl_err)?;
            self.k_dots.set_arg(6, &self.res2_buf).map_err(map_ocl_err)?;
            unsafe {
                self.k_dots.cmd().global_work_size(dot_gws).local_work_size(R_RED_WG)
                    .enq().map_err(map_ocl_err)?;
            }
            // 6. beta = rho_new / rho; freeze converged columns on device
            unsafe { self.k_beta.cmd().global_work_size(m).enq().map_err(map_ocl_err)?; }
            // 7. P = Z + beta * P
            unsafe { self.k_p.cmd().global_work_size(tot).enq().map_err(map_ocl_err)?; }

            if it % check_every == 0 || it == max_iter {
                self.active_buf.read(&mut self.active_host[..m]).len(m).enq().map_err(map_ocl_err)?;
                if self.active_host[..m].iter().all(|&a| a == 0) {
                    break;
                }
            }
        }

        self.res2_buf.read(&mut self.res2_host[..m]).len(m).enq().map_err(map_ocl_err)?;
        let mut max_rel = 0.0f64;
        for c in 0..m {
            let b2 = self.b_norm2_host[c] as f64;
            if b2 > 1e-30 {
                let rel = ((self.res2_host[c] as f64).max(0.0) / b2).sqrt();
                if !rel.is_finite() {
                    return Err(DftbError::SccNotConverged(format!(
                        "ResolventSolver non-finite residual col={c} z=({z_re},{z_im}) iter={iters_done}"
                    )));
                }
                if rel > max_rel { max_rel = rel; }
            }
        }
        Ok(PoleSolveStats {
            iters: iters_done,
            max_rel_res: max_rel,
            converged: max_rel <= (tol as f64) * 2.0,
        })
    }

    /// Read the current pole solution `X` (`2 * n_orb * m` floats) to host.
    pub fn read_solution(&self, m: usize, out: &mut [f32]) -> Result<()> {
        let len = 2 * self.n_orb * m;
        assert_eq!(out.len(), len);
        self.x_buf.read(out).len(len).enq().map_err(map_ocl_err)?;
        Ok(())
    }

    /// Zero the device `dK_hs` / `dW_hs` accumulators before a contour sum.
    pub fn zero_dk_dw(&self, gpu: &SparseBsr4Gpu) -> Result<()> {
        gpu.zero_dev(self.nblock_hs, &self.dk_hs_buf)?;
        gpu.zero_dev(self.nblock_hs, &self.dw_hs_buf)?;
        Ok(())
    }

    /// Accumulate one pole's rank-`2*m_orb` outer-product contribution into `dK_hs` and `dW_hs`.
    pub fn accum_pole_dk_dw_hs(
        &self,
        h_dev: &GpuBsrMatrix,
        m: usize,
        col_e: usize,
        col_w: usize,
        m_orb: usize,
        pole: ContourPole,
    ) -> Result<()> {
        let wz_re = pole.w_re * pole.z_re - pole.w_im * pole.z_im;
        let wz_im = pole.w_re * pole.z_im + pole.w_im * pole.z_re;
        self.k_accum_hs.set_arg(1, m as u32).map_err(map_ocl_err)?;
        self.k_accum_hs.set_arg(2, col_e as u32).map_err(map_ocl_err)?;
        self.k_accum_hs.set_arg(3, col_w as u32).map_err(map_ocl_err)?;
        self.k_accum_hs.set_arg(4, m_orb as u32).map_err(map_ocl_err)?;
        self.k_accum_hs.set_arg(5, pole.w_re as f32).map_err(map_ocl_err)?;
        self.k_accum_hs.set_arg(6, pole.w_im as f32).map_err(map_ocl_err)?;
        self.k_accum_hs.set_arg(7, wz_re as f32).map_err(map_ocl_err)?;
        self.k_accum_hs.set_arg(8, wz_im as f32).map_err(map_ocl_err)?;
        self.k_accum_hs.set_arg(10, h_dev.struct_.col_idx()).map_err(map_ocl_err)?;
        unsafe {
            self.k_accum_hs.cmd()
                .global_work_size(self.nblock_hs * 16)
                .enq().map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Read accumulated `(dK_hs, dW_hs)` back to host (length `16 * nblock_hs`).
    pub fn read_dk_dw_hs(&self, dk_out: &mut [f32], dw_out: &mut [f32]) -> Result<()> {
        let len = 16 * self.nblock_hs;
        self.dk_hs_buf.read(dk_out).len(len).enq().map_err(map_ocl_err)?;
        self.dw_hs_buf.read(dw_out).len(len).enq().map_err(map_ocl_err)?;
        Ok(())
    }

    /// Device-side buffer zeroing (ZERO host allocation, ZERO PCIe upload!).
    fn zero_buf_dev(&self, buf: &Buffer<f32>, len: usize) -> Result<()> {
        if len == 0 { return Ok(()); }
        self.k_zero_f32.set_arg(0, len as u32).map_err(map_ocl_err)?;
        self.k_zero_f32.set_arg(1, buf).map_err(map_ocl_err)?;
        unsafe { self.k_zero_f32.cmd().global_work_size(len).enq().map_err(map_ocl_err)?; }
        Ok(())
    }

    /// Zero `n_slots` susceptibility columns in `chi_col_buf` completely on GPU.
    pub fn zero_chi_slots(&self, n_slots: usize) -> Result<()> {
        assert!(n_slots <= MAX_CHI_SLOTS);
        self.zero_buf_dev(&self.chi_col_buf, n_slots * self.n_atom)
    }

    /// Zero slot 0 of `chi_col_buf` (backwards-compatible single-atom helper).
    pub fn zero_chi_col(&self) -> Result<()> {
        self.zero_chi_slots(1)
    }

    /// Accumulate one pole's contribution to static susceptibility column slot `chi_slot`.
    pub fn accum_pole_chi_slot(
        &self,
        s_dev: &GpuBsrMatrix,
        m: usize,
        col_e: usize,
        col_s: usize,
        m_orb: usize,
        chi_slot: usize,
        pole: ContourPole,
    ) -> Result<()> {
        assert!(chi_slot < MAX_CHI_SLOTS);
        self.k_accum_chi.set_arg(1, m as u32).map_err(map_ocl_err)?;
        self.k_accum_chi.set_arg(2, col_e as u32).map_err(map_ocl_err)?;
        self.k_accum_chi.set_arg(3, col_s as u32).map_err(map_ocl_err)?;
        self.k_accum_chi.set_arg(4, m_orb as u32).map_err(map_ocl_err)?;
        self.k_accum_chi.set_arg(5, chi_slot as u32).map_err(map_ocl_err)?;
        self.k_accum_chi.set_arg(6, pole.w_re as f32).map_err(map_ocl_err)?;
        self.k_accum_chi.set_arg(7, pole.w_im as f32).map_err(map_ocl_err)?;
        self.k_accum_chi.set_arg(8, s_dev.struct_.row_ptr()).map_err(map_ocl_err)?;
        self.k_accum_chi.set_arg(9, s_dev.struct_.col_idx()).map_err(map_ocl_err)?;
        self.k_accum_chi.set_arg(10, &s_dev.values).map_err(map_ocl_err)?;
        unsafe {
            self.k_accum_chi
                .cmd()
                .global_work_size(self.n_atom * 32)
                .local_work_size(32)
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Accumulate into slot 0 of `chi_col_buf`.
    pub fn accum_pole_chi(
        &self,
        s_dev: &GpuBsrMatrix,
        m: usize,
        col_e: usize,
        col_s: usize,
        m_orb: usize,
        pole: ContourPole,
    ) -> Result<()> {
        self.accum_pole_chi_slot(s_dev, m, col_e, col_s, m_orb, 0, pole)
    }

    /// Read `n_slots` susceptibility columns (`n_slots * n_atom` floats).
    pub fn read_chi_slots(&self, n_slots: usize, out: &mut [f32]) -> Result<()> {
        let len = n_slots * self.n_atom;
        assert_eq!(out.len(), len);
        self.chi_col_buf.read(out).len(len).enq().map_err(map_ocl_err)?;
        Ok(())
    }

    /// Read accumulated susceptibility column 0 (length `n_atom`).
    pub fn read_chi_col(&self, out: &mut [f32]) -> Result<()> {
        self.read_chi_slots(1, out)
    }

    /// Zero `n_cols` batch slots in `phi_el_buf` and `m_dk_buf` completely on GPU.
    pub fn zero_hess_mull_slots(&self, n_cols: usize) -> Result<()> {
        assert!(n_cols <= MAX_COL_SLOTS);
        self.zero_buf_dev(&self.phi_el_buf, n_cols * 3 * self.n_atom)?;
        self.zero_buf_dev(&self.m_dk_buf, n_cols * self.n_atom)?;
        Ok(())
    }

    /// Solve `p_batch <= max_tiles` poles simultaneously (tile-aligned: pole `t` owns 64 cols
    /// `[t*64 .. t*64 + m_batch)`) directly from resident `uh_buf, us_buf` with ZERO RHS PCIe!
    #[allow(clippy::too_many_arguments)]
    pub fn solve_multi_pole_device_rhs(
        &mut self,
        h_dev: &GpuBsrMatrix,
        s_dev: &GpuBsrMatrix,
        poles: &[ContourPole],
        m_batch: usize,
        tol: f32,
        max_iter: usize,
        check_every: usize,
    ) -> Result<PoleSolveStats> {
        let p_batch = poles.len();
        let m_tot = p_batch * R_TILE_W;
        if p_batch == 0 || p_batch > self.max_tiles || m_batch == 0 || m_batch > R_TILE_W || m_tot > self.max_m {
            return Err(DftbError::InvalidInput(format!(
                "ResolventSolver::solve_multi_pole_device_rhs: p_batch={p_batch} max_tiles={} m_batch={m_batch} max_m={}",
                self.max_tiles, self.max_m
            )));
        }
        let check_every = check_every.max(1);
        let tol2 = tol * tol;
        for (t, p) in poles.iter().enumerate() {
            self.z_tiles_host[2 * t] = p.z_re as f32;
            self.z_tiles_host[2 * t + 1] = p.z_im as f32;
        }
        self.z_tiles_buf.write(&self.z_tiles_host[..2 * p_batch]).len(2 * p_batch).enq().map_err(map_ocl_err)?;

        // Build multi-pole RHS B = U_H - z[t]*U_S on GPU (zero PCIe!)
        let tot = self.n_orb * m_tot;
        self.k_build_rhs_multi.set_arg(1, m_batch as u32).map_err(map_ocl_err)?;
        self.k_build_rhs_multi.set_arg(2, p_batch as u32).map_err(map_ocl_err)?;
        unsafe { self.k_build_rhs_multi.cmd().global_work_size(tot).enq().map_err(map_ocl_err)?; }

        // Build per-pole diagonal preconditioners inv_diag_multi[t, orb] = 1/(z[t] - H_ii)
        self.k_precond_multi.set_arg(1, p_batch as u32).map_err(map_ocl_err)?;
        self.k_precond_multi.set_arg(3, h_dev.struct_.diag_block()).map_err(map_ocl_err)?;
        self.k_precond_multi.set_arg(4, &h_dev.values).map_err(map_ocl_err)?;
        unsafe { self.k_precond_multi.cmd().global_work_size(p_batch * self.n_orb).enq().map_err(map_ocl_err)?; }

        // Initialize active flags: 1 for [t*64 .. t*64 + m_batch), 0 for padding [m_batch..64)
        for t in 0..p_batch {
            for c in 0..R_TILE_W {
                self.active_host[t * R_TILE_W + c] = if c < m_batch { 1 } else { 0 };
            }
        }
        self.active_buf.write(&self.active_host[..m_tot]).len(m_tot).enq().map_err(map_ocl_err)?;

        // Init X=0, R=B, Z=inv_diag_multi*R, P=Z
        self.k_init_multi.set_arg(1, p_batch as u32).map_err(map_ocl_err)?;
        unsafe { self.k_init_multi.cmd().global_work_size(tot).enq().map_err(map_ocl_err)?; }

        // Initial rho = R^T * Z and b_norm2 = ||B||^2
        let dot_tiles = (m_tot + R_MTILE - 1) / R_MTILE;
        let dot_gws = dot_tiles * R_RED_WG;
        self.k_dots.set_arg(1, m_tot as u32).map_err(map_ocl_err)?;
        self.k_dots.set_arg(2, &self.r_buf).map_err(map_ocl_err)?;
        self.k_dots.set_arg(3, &self.z_buf).map_err(map_ocl_err)?;
        self.k_dots.set_arg(5, &self.rho_buf).map_err(map_ocl_err)?;
        self.k_dots.set_arg(6, &self.b_norm2_buf).map_err(map_ocl_err)?;
        unsafe { self.k_dots.cmd().global_work_size(dot_gws).local_work_size(R_RED_WG).enq().map_err(map_ocl_err)?; }

        // Bind invariant args once for all PCOCG iterations of this multi-pole batch
        let spmm_gws = SpatialDims::Two(self.n_atom * 4 * R_MTILE, p_batch);
        let spmm_lws = SpatialDims::Two(4 * R_MTILE, 1);
        self.k_spmm_multi.set_arg(1, p_batch as u32).map_err(map_ocl_err)?;
        self.k_spmm_multi.set_arg(3, h_dev.struct_.row_ptr()).map_err(map_ocl_err)?;
        self.k_spmm_multi.set_arg(4, h_dev.struct_.col_idx()).map_err(map_ocl_err)?;
        self.k_spmm_multi.set_arg(5, &h_dev.values).map_err(map_ocl_err)?;
        self.k_spmm_multi.set_arg(6, &s_dev.values).map_err(map_ocl_err)?;

        self.k_alpha.set_arg(0, m_tot as u32).map_err(map_ocl_err)?;
        self.k_xrz_multi.set_arg(1, p_batch as u32).map_err(map_ocl_err)?;
        self.k_beta.set_arg(0, m_tot as u32).map_err(map_ocl_err)?;
        self.k_beta.set_arg(1, tol2).map_err(map_ocl_err)?;
        self.k_p.set_arg(1, m_tot as u32).map_err(map_ocl_err)?;

        // Deactivate any zero RHS columns cleanly
        self.b_norm2_buf.read(&mut self.b_norm2_host[..m_tot]).len(m_tot).enq().map_err(map_ocl_err)?;
        let mut any_live = false;
        for c in 0..m_tot {
            if self.active_host[c] != 0 && self.b_norm2_host[c] <= 1.0e-30 {
                self.active_host[c] = 0;
            }
            if self.active_host[c] != 0 {
                any_live = true;
            }
        }
        if !any_live {
            return Ok(PoleSolveStats { iters: 0, max_rel_res: 0.0, converged: true });
        }
        self.active_buf.write(&self.active_host[..m_tot]).len(m_tot).enq().map_err(map_ocl_err)?;

        let mut iters_done = 0usize;
        for it in 1..=max_iter {
            iters_done = it;
            unsafe { self.k_spmm_multi.cmd().global_work_size(spmm_gws).local_work_size(spmm_lws).enq().map_err(map_ocl_err)?; }
            self.k_dots.set_arg(2, &self.p_buf).map_err(map_ocl_err)?;
            self.k_dots.set_arg(3, &self.ap_buf).map_err(map_ocl_err)?;
            self.k_dots.set_arg(5, &self.denom_buf).map_err(map_ocl_err)?;
            self.k_dots.set_arg(6, &self.res2_buf).map_err(map_ocl_err)?;
            unsafe { self.k_dots.cmd().global_work_size(dot_gws).local_work_size(R_RED_WG).enq().map_err(map_ocl_err)?; }
            unsafe { self.k_alpha.cmd().global_work_size(m_tot).enq().map_err(map_ocl_err)?; }
            unsafe { self.k_xrz_multi.cmd().global_work_size(tot).enq().map_err(map_ocl_err)?; }
            self.k_dots.set_arg(2, &self.r_buf).map_err(map_ocl_err)?;
            self.k_dots.set_arg(3, &self.z_buf).map_err(map_ocl_err)?;
            self.k_dots.set_arg(5, &self.rho_new_buf).map_err(map_ocl_err)?;
            self.k_dots.set_arg(6, &self.res2_buf).map_err(map_ocl_err)?;
            unsafe { self.k_dots.cmd().global_work_size(dot_gws).local_work_size(R_RED_WG).enq().map_err(map_ocl_err)?; }
            unsafe { self.k_beta.cmd().global_work_size(m_tot).enq().map_err(map_ocl_err)?; }
            unsafe { self.k_p.cmd().global_work_size(tot).enq().map_err(map_ocl_err)?; }

            if it % check_every == 0 || it == max_iter {
                self.active_buf.read(&mut self.active_host[..m_tot]).len(m_tot).enq().map_err(map_ocl_err)?;
                if self.active_host[..m_tot].iter().all(|&a| a == 0) {
                    break;
                }
            }
        }

        self.res2_buf.read(&mut self.res2_host[..m_tot]).len(m_tot).enq().map_err(map_ocl_err)?;
        let mut max_rel = 0.0f64;
        for t in 0..p_batch {
            for c_loc in 0..m_batch {
                let c = t * R_TILE_W + c_loc;
                let b2 = self.b_norm2_host[c] as f64;
                if b2 > 1e-30 {
                    let rel = ((self.res2_host[c] as f64).max(0.0) / b2).sqrt();
                    if !rel.is_finite() {
                        return Err(DftbError::SccNotConverged(format!(
                            "ResolventSolver multi-pole non-finite residual tile={t} col={c_loc} iter={iters_done}"
                        )));
                    }
                    if rel > max_rel { max_rel = rel; }
                }
            }
        }
        Ok(PoleSolveStats {
            iters: iters_done,
            max_rel_res: max_rel,
            converged: max_rel <= (tol as f64) * 2.0,
        })
    }

    /// Fused single-launch contraction of ALL `p_batch` poles and ALL 4 channels (`chi + x,y,z`)
    /// for all `n_at` atoms in the batch — reads `S0, dHv0_{x,y,z}, dS_{x,y,z}` ONLY ONCE!
    #[allow(clippy::too_many_arguments)]
    pub fn accum_batch_multi_pole_fused(
        &mut self,
        s_dev: &GpuBsrMatrix,
        dh_x: &Buffer<f32>,
        dh_y: &Buffer<f32>,
        dh_z: &Buffer<f32>,
        ds_x: &Buffer<f32>,
        ds_y: &Buffer<f32>,
        ds_z: &Buffer<f32>,
        n_at: usize,
        m_orb: usize,
        poles: &[ContourPole],
    ) -> Result<()> {
        let p_batch = poles.len();
        assert!(p_batch >= 1 && p_batch <= self.max_tiles && n_at <= MAX_CHI_SLOTS && 3 * n_at <= MAX_COL_SLOTS);
        for (t, pole) in poles.iter().enumerate() {
            let wz_re = pole.w_re * pole.z_re - pole.w_im * pole.z_im;
            let wz_im = pole.w_re * pole.z_im + pole.w_im * pole.z_re;
            self.w_tiles_host[2 * t] = pole.w_re as f32;
            self.w_tiles_host[2 * t + 1] = pole.w_im as f32;
            self.wz_tiles_host[2 * t] = wz_re as f32;
            self.wz_tiles_host[2 * t + 1] = wz_im as f32;
        }
        self.w_tiles_buf.write(&self.w_tiles_host[..2 * p_batch]).len(2 * p_batch).enq().map_err(map_ocl_err)?;
        self.wz_tiles_buf.write(&self.wz_tiles_host[..2 * p_batch]).len(2 * p_batch).enq().map_err(map_ocl_err)?;

        self.k_accum_batch_multi.set_arg(1, n_at as u32).map_err(map_ocl_err)?;
        self.k_accum_batch_multi.set_arg(2, m_orb as u32).map_err(map_ocl_err)?;
        self.k_accum_batch_multi.set_arg(3, p_batch as u32).map_err(map_ocl_err)?;
        self.k_accum_batch_multi.set_arg(6, s_dev.struct_.row_ptr()).map_err(map_ocl_err)?;
        self.k_accum_batch_multi.set_arg(7, s_dev.struct_.col_idx()).map_err(map_ocl_err)?;
        self.k_accum_batch_multi.set_arg(8, &s_dev.values).map_err(map_ocl_err)?;
        self.k_accum_batch_multi.set_arg(9, dh_x).map_err(map_ocl_err)?;
        self.k_accum_batch_multi.set_arg(10, dh_y).map_err(map_ocl_err)?;
        self.k_accum_batch_multi.set_arg(11, dh_z).map_err(map_ocl_err)?;
        self.k_accum_batch_multi.set_arg(12, ds_x).map_err(map_ocl_err)?;
        self.k_accum_batch_multi.set_arg(13, ds_y).map_err(map_ocl_err)?;
        self.k_accum_batch_multi.set_arg(14, ds_z).map_err(map_ocl_err)?;
        unsafe {
            self.k_accum_batch_multi
                .cmd()
                .global_work_size(SpatialDims::Two(self.n_atom * 32, n_at))
                .local_work_size(SpatialDims::Two(32, 1))
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Directly contract pole `(Y_E, Y_W)` with cached GPU `M_HS` derivatives into
    /// `phi_el_buf[col_slot]` and `m_dk_buf[col_slot]` (ZERO `dK/dW` matrix buffers!).
    #[allow(clippy::too_many_arguments)]
    pub fn accum_pole_hess_mull_slot(
        &self,
        s_dev: &GpuBsrMatrix,
        dh_x: &Buffer<f32>,
        dh_y: &Buffer<f32>,
        dh_z: &Buffer<f32>,
        ds_x: &Buffer<f32>,
        ds_y: &Buffer<f32>,
        ds_z: &Buffer<f32>,
        m: usize,
        col_e: usize,
        col_w: usize,
        m_orb: usize,
        col_slot: usize,
        pole: ContourPole,
    ) -> Result<()> {
        assert!(col_slot < MAX_COL_SLOTS);
        let wz_re = pole.w_re * pole.z_re - pole.w_im * pole.z_im;
        let wz_im = pole.w_re * pole.z_im + pole.w_im * pole.z_re;
        self.k_accum_hess_mull.set_arg(1, m as u32).map_err(map_ocl_err)?;
        self.k_accum_hess_mull.set_arg(2, col_e as u32).map_err(map_ocl_err)?;
        self.k_accum_hess_mull.set_arg(3, col_w as u32).map_err(map_ocl_err)?;
        self.k_accum_hess_mull.set_arg(4, m_orb as u32).map_err(map_ocl_err)?;
        self.k_accum_hess_mull.set_arg(5, col_slot as u32).map_err(map_ocl_err)?;
        self.k_accum_hess_mull.set_arg(6, pole.w_re as f32).map_err(map_ocl_err)?;
        self.k_accum_hess_mull.set_arg(7, pole.w_im as f32).map_err(map_ocl_err)?;
        self.k_accum_hess_mull.set_arg(8, wz_re as f32).map_err(map_ocl_err)?;
        self.k_accum_hess_mull.set_arg(9, wz_im as f32).map_err(map_ocl_err)?;
        self.k_accum_hess_mull.set_arg(10, s_dev.struct_.row_ptr()).map_err(map_ocl_err)?;
        self.k_accum_hess_mull.set_arg(11, s_dev.struct_.col_idx()).map_err(map_ocl_err)?;
        self.k_accum_hess_mull.set_arg(12, &s_dev.values).map_err(map_ocl_err)?;
        self.k_accum_hess_mull.set_arg(13, dh_x).map_err(map_ocl_err)?;
        self.k_accum_hess_mull.set_arg(14, dh_y).map_err(map_ocl_err)?;
        self.k_accum_hess_mull.set_arg(15, dh_z).map_err(map_ocl_err)?;
        self.k_accum_hess_mull.set_arg(16, ds_x).map_err(map_ocl_err)?;
        self.k_accum_hess_mull.set_arg(17, ds_y).map_err(map_ocl_err)?;
        self.k_accum_hess_mull.set_arg(18, ds_z).map_err(map_ocl_err)?;
        unsafe {
            self.k_accum_hess_mull
                .cmd()
                .global_work_size(self.n_atom * 32)
                .local_work_size(32)
                .enq()
                .map_err(map_ocl_err)?;
        }
        Ok(())
    }

    /// Read `n_cols` accumulated `(phi_el, m_dk)` slots back to host.
    pub fn read_hess_mull_slots(
        &self,
        n_cols: usize,
        phi_out: &mut [f32],
        m_out: &mut [f32],
    ) -> Result<()> {
        let lp = n_cols * 3 * self.n_atom;
        let lm = n_cols * self.n_atom;
        assert_eq!(phi_out.len(), lp);
        assert_eq!(m_out.len(), lm);
        self.phi_el_buf.read(phi_out).len(lp).enq().map_err(map_ocl_err)?;
        self.m_dk_buf.read(m_out).len(lm).enq().map_err(map_ocl_err)?;
        Ok(())
    }
}

/// Configuration for the end-to-end GPU Full-SCC Schur-Complement Resolvent Hessian.
#[derive(Debug, Clone, Copy)]
pub struct ResolventHessianConfig {
    /// Number of Möbius contour poles (`kt == 0.0`) or `n_arc` nodes per segment (`kt > 0.0`).
    pub n_poles: usize,
    /// Electronic Fermi-Dirac smearing temperature `k_B T` in Hartree (`0.0` = zero-T Möbius;
    /// `> 0.0` = finite-T Matsubara keyhole contour + exact canonical constant-`N_e` `δμ` Schur correction!).
    pub kt: f64,
    /// Relative PCOCG residual tolerance per pole (1e-4 typical, 1e-5 tight).
    pub cocg_tol: f32,
    /// Maximum PCOCG iterations per pole.
    pub max_iter: usize,
    /// Host convergence poll cadence (iterations).
    pub check_every: usize,
    /// Step (Å) of the central difference of the ANALYTIC pair force giving the explicit 2nd derivative.
    pub h_explicit: f64,
    /// Position tolerance (Å) for point-group detection; only inequivalent atoms are displaced. `0.0` disables it.
    pub sym_tol: f64,
}

impl Default for ResolventHessianConfig {
    fn default() -> Self {
        Self {
            n_poles: 12,
            kt: 0.0,
            cocg_tol: 1.0e-4,
            max_iter: 256,
            check_every: 12,
            h_explicit: 1.0e-4,
            sym_tol: 1.0e-4,
        }
    }
}

/// Full end-to-end output & timing breakdown from `compute_full_scc_resolvent_hessian`.
pub struct ResolventHessianResult {
    /// Full `3N × 3N` raw (unsymmetrized) SCC Hessian in Hartree/Å² (row-major).
    pub hess_scc: Vec<f64>,
    /// Fixed-$V_0$ Hessian before Schur-complement SCC screening (Hartree/Å²).
    pub hess_fixv: Vec<f64>,
    /// Static charge susceptibility `chi[B, a] = dq_B / dV_a` (`N × N`, row-major).
    pub chi: Vec<f64>,
    /// Self-consistent charge derivatives `dQ_SCC[B, col]` (`N × 3N`, row-major).
    pub dq_scc: Vec<f64>,
    /// Diagnostic timings (ms).
    pub setup_derivs_ms: f64,
    pub explicit_hess_ms: f64,
    pub gpu_resolvent_ms: f64,
    pub schur_solve_ms: f64,
    pub total_ms: f64,
    pub total_cocg_iters: usize,
    pub worst_pole_res: f64,
    pub chi_asym_rel: f64,
    pub chi_max_col_sum: f64,
    /// Number of symmetry-inequivalent atoms actually displaced.
    pub n_displaced: usize,
}

/// Compute the COMPLETE `3N × 3N` Full-SCC DFTB Hessian end-to-end on GPU using
/// exact ultra-sparse `M_HS` Matrix-Free Contour-Resolvent + Schur-Complement Screening!
///
/// Works from ANY central converged state (from `DftbCpu` or matrix-free GPU `OmmSolver`):
/// - `h_scc_bsr`, `s_bsr`: exact nonzero `M_HS` BSR4 matrices (dummy orbitals padded with `e_dummy > mu`, `S_dummy = 1`)
/// - `d0_bsr`, `w0_bsr`: central spin-summed density `D = 2K` and energy-weighted density `W = 2KHK` on `M_HS`
/// - `dq0`, `v0`, `gamma0`: central excess charges `q - q0`, shifts `V = gamma0 * dq0`, and `N × N` gamma matrix
/// - `e_min`, `mu`, `gap`: spectral bounds (`e_min < e_homo < mu < e_lumo`, `gap = e_lumo - e_homo`)
#[allow(clippy::too_many_arguments)]
pub fn compute_full_scc_resolvent_hessian(
    gpu: &SparseBsr4Gpu,
    ctx: &SystemContextStatic,
    gamma_tbl: &GammaTable,
    repulsive: &[Option<RepulsiveSpline>],
    coords: &[[f64; 3]],
    h_scc_bsr: &Bsr4Matrix,
    s_bsr: &Bsr4Matrix,
    d0_bsr: &Bsr4Matrix,
    w0_bsr: &Bsr4Matrix,
    dq0: &[f64],
    v0: &[f64],
    gamma0: &[f64],
    e_min: f64,
    mu: f64,
    gap: f64,
    cfg: ResolventHessianConfig,
) -> Result<ResolventHessianResult> {
    let t_total = Instant::now();
    let n_atom = coords.len();
    let dim = 3 * n_atom;
    let n_pad = n_atom * BS;

    // Refuse a contour that cannot resolve the gap instead of returning a silently wrong Hessian.
    if cfg.kt == 0.0 {
        let quad_err = |np: usize| contour_response_error(&mobius_contour_poles(e_min, mu, gap, np), e_min, mu - 0.5 * gap, mu + 0.5 * gap, mu + 2.0);
        let err = quad_err(cfg.n_poles);
        if err > MAX_CONTOUR_RESPONSE_ERR {
            let need = (cfg.n_poles + 1..=96).find(|&np| quad_err(np) <= MAX_CONTOUR_RESPONSE_ERR);
            return Err(DftbError::InvalidInput(format!(
                "resolvent Hessian: {} contour poles give occ-virt response error {err:.2e} > {MAX_CONTOUR_RESPONSE_ERR:.0e} at gap={:.3} eV (e_min={e_min:.4} mu={mu:.4} Ha). {}",
                cfg.n_poles, gap * 27.2114,
                match need { Some(np) => format!("Use n_poles >= {np}, or the dense Hessian."), None => "No pole count <= 96 suffices: use the dense Hessian or kT > 0.".to_string() }
            )));
        }
    }

    // ── 1+2. SK derivatives and explicit 2nd-derivative terms (f64, shared with hessian_dense.rs) ──
    let to_f64 = |v: &[f32]| -> Vec<f64> { v.iter().map(|&x| x as f64).collect() };
    let to_f32 = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };
    let HessianGeometryTerms { dhv0, ds, mut hess_fixv, mut m_mat, g_mat, setup_derivs_ms, explicit_hess_ms } =
        hessian_geometry_terms(
            ctx, gamma_tbl, repulsive, coords, &h_scc_bsr.row_ptr, &h_scc_bsr.col_idx,
            &to_f64(&d0_bsr.values), &to_f64(&w0_bsr.values), dq0, v0, cfg.h_explicit,
        )?;
    let [dhv0_x, dhv0_y, dhv0_z] = dhv0.map(|v| to_f32(&v));
    let [ds_x, ds_y, ds_z] = ds.map(|v| to_f32(&v));

    let h_dev = GpuBsrMatrix::from_host(gpu, h_scc_bsr)?;
    let s_dev = GpuBsrMatrix::from_host(gpu, s_bsr)?;
    let dhx_dev = gpu.buf_f32(&dhv0_x)?;
    let dhy_dev = gpu.buf_f32(&dhv0_y)?;
    let dhz_dev = gpu.buf_f32(&dhv0_z)?;
    let dsx_dev = gpu.buf_f32(&ds_x)?;
    let dsy_dev = gpu.buf_f32(&ds_y)?;
    let dsz_dev = gpu.buf_f32(&ds_z)?;

    // ── 3. Batched GPU Multi-Pole (P_BATCH=4) + Fused Contraction Contour-Resolvent ──
    let t_gpu = Instant::now();
    let poles = if cfg.kt > 0.0 {
        fermi_contour_poles(e_min, mu, cfg.kt, cfg.n_poles.max(6))
    } else {
        mobius_contour_poles(e_min, mu, gap, cfg.n_poles)
    };
    let p_chunk_max = MAX_P_BATCH.min(poles.len()).max(1);
    let max_m = p_chunk_max * R_TILE_W;
    let mut solver = ResolventSolver::new(gpu, h_scc_bsr, max_m)?;

    // Only symmetry-inequivalent atoms are displaced; the rest follow by rotation (symmetry.rs).
    let sym = AtomSymmetry::detect(coords, &ctx.atom_species, dq0, cfg.sym_tol)?;
    let is_h1 = |a: &usize| ctx.atom_n_orb[*a] == 1;
    // Partition atoms by orbital count so batches pack tightly (3 heavy -> 60 cols; 12 H -> 60 cols!)
    let heavy_atoms: Vec<usize> = sym.unique.iter().copied().filter(|a| !is_h1(a)).collect();
    let light_atoms: Vec<usize> = sym.unique.iter().copied().filter(is_h1).collect();
    let mut batches: Vec<(usize, Vec<usize>)> = Vec::new();
    for chunk in heavy_atoms.chunks(3) {
        batches.push((4, chunk.to_vec()));
    }
    for chunk in light_atoms.chunks(12) {
        batches.push((1, chunk.to_vec()));
    }

    let mut chi_mat = vec![0.0f64; n_atom * n_atom];
    let mut phi_resp = vec![0.0f64; dim * dim];
    let mut m_resp = vec![0.0f64; n_atom * dim];
    let mut total_cocg_iters = 0usize;
    let mut worst_pole_res = 0.0f64;

    // Persistent host staging buffers (ZERO heap allocations inside the batch loop!)
    let mut uh_batch = vec![0.0f32; n_pad * R_TILE_W];
    let mut us_batch = vec![0.0f32; n_pad * R_TILE_W];
    let mut chi_host = vec![0.0f32; MAX_CHI_SLOTS * n_atom];
    let mut phi_host = vec![0.0f32; MAX_COL_SLOTS * dim];
    let mut m_host = vec![0.0f32; MAX_COL_SLOTS * n_atom];

    for (m_orb, atoms) in batches {
        let n_at = atoms.len();
        let stride_at = 5 * m_orb; // [E_a, S*E_a, W_x, W_y, W_z]
        let m_batch = n_at * stride_at;
        let n_cols = 3 * n_at;
        assert!(m_batch <= R_TILE_W && n_at <= MAX_CHI_SLOTS && n_cols <= MAX_COL_SLOTS);

        // Build real static (U_H, U_S) directly from cached M_HS blocks & analytic derivs (O(deg)!)
        let len = n_pad * m_batch;
        uh_batch[..len].fill(0.0);
        us_batch[..len].fill(0.0);
        for (ai, &a) in atoms.iter().enumerate() {
            let c_e = ai * stride_at;
            let c_s = c_e + m_orb;
            for q in 0..m_orb {
                uh_batch[(a * BS + q) * m_batch + (c_e + q)] = 1.0;
            }
            for b in h_scc_bsr.row_ptr[a] as usize..h_scc_bsr.row_ptr[a + 1] as usize {
                let i = h_scc_bsr.col_idx[b] as usize;
                let ni = ctx.atom_n_orb[i] as usize;
                let base = b * BS2;
                for r in 0..ni {
                    for q in 0..m_orb {
                        uh_batch[(i * BS + r) * m_batch + (c_s + q)] =
                            s_bsr.values[base + q * BS + r];
                    }
                }
                if i == a {
                    continue;
                }
                for dir in 0..3 {
                    let c_w = c_e + (2 + dir) * m_orb;
                    let (dh_arr, ds_arr) = match dir {
                        0 => (&dhv0_x, &ds_x),
                        1 => (&dhv0_y, &ds_y),
                        _ => (&dhv0_z, &ds_z),
                    };
                    for r in 0..ni {
                        for q in 0..m_orb {
                            let idx = (i * BS + r) * m_batch + (c_w + q);
                            uh_batch[idx] = -dh_arr[base + q * BS + r];
                            us_batch[idx] = -ds_arr[base + q * BS + r];
                        }
                    }
                }
            }
        }

        solver.upload_uh_us(m_batch, &uh_batch[..len], &us_batch[..len])?;
        solver.zero_chi_slots(n_at)?;
        solver.zero_hess_mull_slots(n_cols)?;

        // Solve up to 4 adjacent poles simultaneously & fuse (chi + x,y,z + 4 poles) into ONE contraction!
        for (ic, pole_chunk) in poles.chunks(p_chunk_max).enumerate() {
            let st = solver.solve_multi_pole_device_rhs(
                &h_dev,
                &s_dev,
                pole_chunk,
                m_batch,
                cfg.cocg_tol,
                cfg.max_iter,
                cfg.check_every,
            )?;
            if !st.converged {
                return Err(DftbError::SccNotConverged(format!(
                    "resolvent PCOCG: atoms {atoms:?} poles {}..{} stopped at rel. residual {:.2e} > 2*tol={:.1e} after {} iterations (max_iter={}, gap={:.3} eV, kT={})",
                    ic * p_chunk_max, ic * p_chunk_max + pole_chunk.len(), st.max_rel_res, 2.0 * cfg.cocg_tol, st.iters, cfg.max_iter, gap * 27.2114, cfg.kt
                )));
            }
            total_cocg_iters += st.iters;
            worst_pole_res = worst_pole_res.max(st.max_rel_res);

            solver.accum_batch_multi_pole_fused(
                &s_dev,
                &dhx_dev,
                &dhy_dev,
                &dhz_dev,
                &dsx_dev,
                &dsy_dev,
                &dsz_dev,
                n_at,
                m_orb,
                pole_chunk,
            )?;
        }

        // Read back ONLY small O(N) vectors into persistent host staging (NO allocations!)
        let chi_slice = &mut chi_host[..n_at * n_atom];
        let phi_slice = &mut phi_host[..n_cols * dim];
        let m_slice = &mut m_host[..n_cols * n_atom];
        solver.read_chi_slots(n_at, chi_slice)?;
        solver.read_hess_mull_slots(n_cols, phi_slice, m_slice)?;

        for (ai, &a) in atoms.iter().enumerate() {
            for b in 0..n_atom {
                chi_mat[b * n_atom + a] = chi_slice[ai * n_atom + b] as f64;
            }
            for dir in 0..3 {
                let col = 3 * a + dir;
                let slot = ai * 3 + dir;
                for row in 0..dim {
                    phi_resp[row * dim + col] = phi_slice[slot * dim + row] as f64;
                }
                for b in 0..n_atom {
                    m_resp[b * dim + col] = m_slice[slot * n_atom + b] as f64;
                }
            }
        }
    }
    sym.expand_columns(&mut phi_resp, &mut m_resp, &mut chi_mat);
    for (h, p) in hess_fixv.iter_mut().zip(&phi_resp) { *h += p; }
    for (m, r) in m_mat.iter_mut().zip(&m_resp) { *m += r; }
    let gpu_resolvent_ms = t_gpu.elapsed().as_secs_f64() * 1e3;

    // ── 4. f64 Schur-complement SCC screening (shared with hessian_dense.rs) ──
    let t_schur = Instant::now();
    let ScreenedHessian { hess_scc, dq_scc, chi_asym_rel, chi_max_col_sum } =
        schur_screen_hessian(n_atom, &chi_mat, gamma0, &m_mat, &g_mat, &mut hess_fixv, cfg.kt > 0.0)?;
    let schur_solve_ms = t_schur.elapsed().as_secs_f64() * 1e3;
    let total_ms = t_total.elapsed().as_secs_f64() * 1e3;

    Ok(ResolventHessianResult {
        hess_scc,
        hess_fixv,
        chi: chi_mat,
        dq_scc,
        setup_derivs_ms,
        explicit_hess_ms,
        gpu_resolvent_ms,
        schur_solve_ms,
        total_ms,
        total_cocg_iters,
        worst_pole_res,
        chi_asym_rel,
        chi_max_col_sum,
        n_displaced: sym.unique.len(),
    })
}

/// Largest accepted relative quadrature error of the occ–virt response kernel `1/(ε_i − ε_a)`.
/// Worst case over the spectrum; measured dK errors are ~2× smaller.
const MAX_CONTOUR_RESPONSE_ERR: f64 = 5e-3;

/// Worst relative error of `Σ_p Re[w_p /((z_p−ε_i)(z_p−ε_a))]` against `1/(ε_i−ε_a)`
/// for `ε_i ∈ [e_min, e_homo]`, `ε_a ∈ [e_lumo, e_max]`. Scalar, O(64²·N_p), f64.
pub fn contour_response_error(poles: &[ContourPole], e_min: f64, e_homo: f64, e_lumo: f64, e_max: f64) -> f64 {
    const N: usize = 64;
    let grid = |a: f64, b: f64, k: usize| a + (b - a) * (k as f64) / ((N - 1) as f64);
    let mut worst = 0.0f64;
    for i in 0..N {
        let ei = grid(e_min, e_homo, i);
        for k in 0..N {
            let ea = grid(e_lumo, e_max, k);
            let mut s = 0.0;
            for p in poles {
                // 1/((z-ei)(z-ea)) = conj(d)/|d|^2,  d = (z-ei)(z-ea)
                let (x, y) = (p.z_re - ei, p.z_re - ea);
                let (dr, di) = (x * y - p.z_im * p.z_im, p.z_im * (x + y));
                s += (p.w_re * dr + p.w_im * di) / (dr * dr + di * di);
            }
            worst = worst.max((s * (ei - ea) - 1.0).abs());
        }
    }
    worst
}

/// Geometry-only pieces of the SCC Hessian at frozen density: SK derivatives and explicit terms.
pub struct HessianGeometryTerms {
    /// `d(H0 + ½(V_i+V_j)S)/d(r_j − r_i)` and `dS/d(r_j − r_i)` per BSR block (Ha/Å), directions x,y,z.
    pub dhv0: [Vec<f64>; 3],
    pub ds: [Vec<f64>; 3],
    /// Explicit second derivative `3N×3N` (fixed D, W, V, Δq), Ha/Å².
    pub hess_fixv: Vec<f64>,
    /// Explicit part of `∂q_B/∂R` (`N×3N`) from `dS` at fixed D.
    pub m_mat: Vec<f64>,
    /// `Σ_C (∂γ_BC/∂R) Δq_C` (`N×3N`).
    pub g_mat: Vec<f64>,
    pub setup_derivs_ms: f64,
    pub explicit_hess_ms: f64,
}

/// SK derivatives (analytic) and the explicit second-derivative terms. The only numerical derivative
/// is a central difference (`h_explicit`) of the ANALYTIC f64 pair force, i.e. the second derivative
/// of the SK/repulsive splines; no electronic quantity is differentiated numerically.
/// `d0`, `w0` are the spin-summed density and energy-weighted density as `16·nblock` row-major 4×4 blocks.
#[allow(clippy::too_many_arguments)]
pub fn hessian_geometry_terms(
    ctx: &SystemContextStatic,
    gamma_tbl: &GammaTable,
    repulsive: &[Option<RepulsiveSpline>],
    coords: &[[f64; 3]],
    row_ptr: &[u32],
    col_idx: &[u32],
    d0: &[f64],
    w0: &[f64],
    dq0: &[f64],
    v0: &[f64],
    h_explicit: f64,
) -> Result<HessianGeometryTerms> {
    let n_atom = coords.len();
    let dim = 3 * n_atom;
    let nblock = col_idx.len();
    let n_species = ctx.n_species;

    // ── 1. Analytic SK derivatives on M_HS ONCE (dHv0_x/y/z, dS_x/y/z) ──
    let t_setup = Instant::now();
    let mut dhv0_x = vec![0.0f64; nblock * BS2];
    let mut dhv0_y = vec![0.0f64; nblock * BS2];
    let mut dhv0_z = vec![0.0f64; nblock * BS2];
    let mut ds_x = vec![0.0f64; nblock * BS2];
    let mut ds_y = vec![0.0f64; nblock * BS2];
    let mut ds_z = vec![0.0f64; nblock * BS2];

    let mut h_blk = vec![0.0f64; BS2];
    let mut s_blk = vec![0.0f64; BS2];
    let mut dhx_b = vec![0.0f64; BS2];
    let mut dhy_b = vec![0.0f64; BS2];
    let mut dhz_b = vec![0.0f64; BS2];
    let mut dsx_b = vec![0.0f64; BS2];
    let mut dsy_b = vec![0.0f64; BS2];
    let mut dsz_b = vec![0.0f64; BS2];

    for i in 0..n_atom {
        let ni = ctx.atom_n_orb[i] as usize;
        let si = ctx.atom_species[i] as usize;
        for b in row_ptr[i] as usize..row_ptr[i + 1] as usize {
            let j = col_idx[b] as usize;
            if j == i {
                continue;
            }
            let nj = ctx.atom_n_orb[j] as usize;
            let sj = ctx.atom_species[j] as usize;
            let vec_bohr = [
                (coords[j][0] - coords[i][0]) * ANG2BOHR,
                (coords[j][1] - coords[i][1]) * ANG2BOHR,
                (coords[j][2] - coords[i][2]) * ANG2BOHR,
            ];
            let r_bohr = (vec_bohr[0].powi(2) + vec_bohr[1].powi(2) + vec_bohr[2].powi(2)).sqrt();
            let tab_fwd = ctx.pair_lut[si * n_species + sj]
                .map(|idx| &ctx.pair_tables[idx])
                .ok_or_else(|| DftbError::InvalidInput(format!("missing SK fwd ({si},{sj})")))?;
            let tab_rev = ctx.pair_lut[sj * n_species + si]
                .map(|idx| &ctx.pair_tables[idx])
                .ok_or_else(|| DftbError::InvalidInput(format!("missing SK rev ({sj},{si})")))?;
            let dc = DirectionCosines::from_vec(vec_bohr)?;
            let sz = ni * nj;
            Rotation::rotate_block_with_derivs_into(
                tab_fwd,
                tab_rev,
                &ctx.species_ang[si],
                &ctx.species_ang[sj],
                r_bohr,
                dc,
                &mut h_blk[..sz],
                &mut s_blk[..sz],
                &mut dhx_b[..sz],
                &mut dhy_b[..sz],
                &mut dhz_b[..sz],
                &mut dsx_b[..sz],
                &mut dsy_b[..sz],
                &mut dsz_b[..sz],
            )?;
            let avg_v = 0.5 * (v0[i] + v0[j]);
            let base = b * BS2;
            // rotate_block layout: row = c (0..nj), col = r (0..ni) -> index c*ni + r.
            // BSR4 block (i, j): row = r (0..ni), col = c (0..nj) -> index r*4 + c.
            for r in 0..ni {
                for c in 0..nj {
                    let k = c * ni + r;
                    let idx = base + r * BS + c;
                    let sx = dsx_b[k] * ANG2BOHR;
                    let sy = dsy_b[k] * ANG2BOHR;
                    let szv = dsz_b[k] * ANG2BOHR;
                    ds_x[idx] = sx;
                    ds_y[idx] = sy;
                    ds_z[idx] = szv;
                    dhv0_x[idx] = dhx_b[k] * ANG2BOHR + avg_v * sx;
                    dhv0_y[idx] = dhy_b[k] * ANG2BOHR + avg_v * sy;
                    dhv0_z[idx] = dhz_b[k] * ANG2BOHR + avg_v * szv;
                }
            }
        }
    }
    let setup_derivs_ms = t_setup.elapsed().as_secs_f64() * 1e3;

    // ── 2. Explicit 2nd derivative Phi_explicit + G + M_ds (incident O(N*deg) + O(N^2) Coulomb) ──
    let t_expl = Instant::now();
    let mut hess_fixv = vec![0.0f64; dim * dim];
    let mut m_mat = vec![0.0f64; n_atom * dim];
    let mut g_mat = vec![0.0f64; n_atom * dim];
    let h_ex = h_explicit;
    let inv2h = 0.5 / h_ex;

    // Helper: evaluate incident electronic + repulsive pair force on atom `a` from neighbor `j`
    let mut pair_force_a = |a: usize, j: usize, ra: [f64; 3], rj: [f64; 3], b_idx: usize| -> Result<[f64; 3]> {
        let ni = ctx.atom_n_orb[a] as usize;
        let nj = ctx.atom_n_orb[j] as usize;
        let si = ctx.atom_species[a] as usize;
        let sj = ctx.atom_species[j] as usize;
        let dx = rj[0] - ra[0];
        let dy = rj[1] - ra[1];
        let dz = rj[2] - ra[2];
        let r_ang = (dx * dx + dy * dy + dz * dz).sqrt();
        let r_bohr = r_ang * ANG2BOHR;
        let vec_bohr = [dx * ANG2BOHR, dy * ANG2BOHR, dz * ANG2BOHR];
        let tab_fwd = ctx.pair_lut[si * n_species + sj].map(|idx| &ctx.pair_tables[idx]).unwrap();
        let tab_rev = ctx.pair_lut[sj * n_species + si].map(|idx| &ctx.pair_tables[idx]).unwrap();
        let dc = DirectionCosines::from_vec(vec_bohr)?;
        let sz = ni * nj;
        Rotation::rotate_block_with_derivs_into(
            tab_fwd, tab_rev, &ctx.species_ang[si], &ctx.species_ang[sj],
            r_bohr, dc,
            &mut h_blk[..sz], &mut s_blk[..sz],
            &mut dhx_b[..sz], &mut dhy_b[..sz], &mut dhz_b[..sz],
            &mut dsx_b[..sz], &mut dsy_b[..sz], &mut dsz_b[..sz],
        )?;
        let avg_v = 0.5 * (v0[a] + v0[j]);
        let base = b_idx * BS2;
        let mut f = [0.0f64; 3];
        for r in 0..ni {
            for c in 0..nj {
                let k = c * ni + r;
                let dm = d0[base + r * BS + c];
                let edm = w0[base + r * BS + c];
                let d_s_coef = avg_v * dm - edm;
                f[0] += dm * dhx_b[k] + d_s_coef * dsx_b[k];
                f[1] += dm * dhy_b[k] + d_s_coef * dsy_b[k];
                f[2] += dm * dhz_b[k] + d_s_coef * dsz_b[k];
            }
        }
        let scale = 2.0 * ANG2BOHR;
        f[0] *= scale;
        f[1] *= scale;
        f[2] *= scale;
        // Repulsive pair force on atom a
        if let Some(sp) = repulsive[si * n_species + sj].as_ref().or(repulsive[sj * n_species + si].as_ref()) {
            let (_e, de_bohr) = sp.eval(r_bohr);
            if de_bohr != 0.0 {
                let fac = de_bohr * ANG2BOHR / r_ang;
                f[0] += fac * dx;
                f[1] += fac * dy;
                f[2] += fac * dz;
            }
        }
        Ok(f)
    };

    for a in 0..n_atom {
        let sa = ctx.atom_species[a];
        let u_a = gamma_tbl.u(sa);
        for dir in 0..3 {
            let col = 3 * a + dir;
            let mut ra_p = coords[a];
            let mut ra_m = coords[a];
            ra_p[dir] += h_ex;
            ra_m[dir] -= h_ex;

            // (a) Incident SK + repulsive explicit 2nd derivatives & M_ds
            let ds_arr = match dir {
                0 => &ds_x,
                1 => &ds_y,
                _ => &ds_z,
            };
            let mut m_ds_a = 0.0f64;
            for b in row_ptr[a] as usize..row_ptr[a + 1] as usize {
                let j = col_idx[b] as usize;
                if j == a {
                    continue;
                }
                let fp = pair_force_a(a, j, ra_p, coords[j], b)?;
                let fm = pair_force_a(a, j, ra_m, coords[j], b)?;
                for nu in 0..3 {
                    let h_val = -(fp[nu] - fm[nu]) * inv2h;
                    hess_fixv[(3 * a + nu) * dim + col] += h_val;
                    hess_fixv[(3 * j + nu) * dim + col] -= h_val;
                }
                // M_ds[j, col] = sum_{r,c} D0[a,j,r,c] * (-dS_dir[a,j,r,c])
                let base = b * BS2;
                let mut tr_j = 0.0f64;
                for k in 0..BS2 {
                    tr_j -= d0[base + k] * ds_arr[base + k];
                }
                m_mat[j * dim + col] += tr_j;
                m_ds_a += tr_j;
            }
            m_mat[a * dim + col] += m_ds_a;

            // (b) Exact long-range Coulomb DC explicit 2nd derivatives & G[B, col]
            for j in 0..n_atom {
                if j == a {
                    continue;
                }
                let u_j = gamma_tbl.u(ctx.atom_species[j]);
                let dx = coords[a][0] - coords[j][0];
                let dy = coords[a][1] - coords[j][1];
                let dz = coords[a][2] - coords[j][2];
                let r_ang = (dx * dx + dy * dy + dz * dz).sqrt();
                let r_bohr = r_ang * ANG2BOHR;
                let gp = gamma_prime_full(r_bohr, u_a, u_j);
                let dvec = [dx, dy, dz][dir];
                let dgam = gp * ANG2BOHR * dvec / r_ang;
                g_mat[j * dim + col] += dgam * dq0[a];
                g_mat[a * dim + col] += dgam * dq0[j];

                // Explicit DC force on atom a from atom j at ra_p and ra_m:
                // F_a = -dq_a * dq_j * gamma_prime(r_bohr) / r_bohr * (ra - rj) * ANG2BOHR^2
                let dc_force_a = |ra: [f64; 3]| -> [f64; 3] {
                    let vx = ra[0] - coords[j][0];
                    let vy = ra[1] - coords[j][1];
                    let vz = ra[2] - coords[j][2];
                    let rb = (vx * vx + vy * vy + vz * vz).sqrt() * ANG2BOHR;
                    let gpr = gamma_prime_full(rb, u_a, u_j);
                    let c = -dq0[a] * dq0[j] * gpr / rb * ANG2BOHR * ANG2BOHR;
                    [c * vx, c * vy, c * vz]
                };
                let fp = dc_force_a(ra_p);
                let fm = dc_force_a(ra_m);
                for nu in 0..3 {
                    let h_val = -(fp[nu] - fm[nu]) * inv2h;
                    hess_fixv[(3 * a + nu) * dim + col] += h_val;
                    hess_fixv[(3 * j + nu) * dim + col] -= h_val;
                }
            }
        }
    }
    let explicit_hess_ms = t_expl.elapsed().as_secs_f64() * 1e3;
    Ok(HessianGeometryTerms {
        dhv0: [dhv0_x, dhv0_y, dhv0_z],
        ds: [ds_x, ds_y, ds_z],
        hess_fixv,
        m_mat,
        g_mat,
        setup_derivs_ms,
        explicit_hess_ms,
    })
}

/// Output of [`schur_screen_hessian`].
pub struct ScreenedHessian {
    pub hess_scc: Vec<f64>,
    pub dq_scc: Vec<f64>,
    pub chi_asym_rel: f64,
    pub chi_max_col_sum: f64,
}

/// Coupled-perturbed SCC in f64: solve `(I − χγ) dQ = M + χG` and add the screening to the fixed-V
/// Hessian. With `fractional_occ` and DOS(μ) > 0 the constant-N_e `δμ` row is bordered in, and
/// `hess_fixv` receives its canonical rank-1 correction in place.
pub fn schur_screen_hessian(
    n_atom: usize,
    chi_mat: &[f64],
    gamma0: &[f64],
    m_mat: &[f64],
    g_mat: &[f64],
    hess_fixv: &mut Vec<f64>,
    fractional_occ: bool,
) -> Result<ScreenedHessian> {
    let dim = 3 * n_atom;
    let mut chi_asym2 = 0.0f64;
    let mut chi_norm2 = 0.0f64;
    let mut chi_max_col_sum = 0.0f64;
    let mut one_chi_one = 0.0f64;
    for a in 0..n_atom {
        let mut s = 0.0;
        for b in 0..n_atom {
            s += chi_mat[b * n_atom + a];
            chi_asym2 += (chi_mat[b * n_atom + a] - chi_mat[a * n_atom + b]).powi(2);
            chi_norm2 += chi_mat[b * n_atom + a].powi(2);
        }
        one_chi_one += s;
        chi_max_col_sum = chi_max_col_sum.max(s.abs());
    }
    let chi_asym_rel = (chi_asym2 / chi_norm2.max(1e-30)).sqrt();

    let chi_dm = DMatrix::from_row_slice(n_atom, n_atom, chi_mat);
    let gam_dm = DMatrix::from_row_slice(n_atom, n_atom, gamma0);
    let m_dm = DMatrix::from_row_slice(n_atom, dim, m_mat);
    let g_dm = DMatrix::from_row_slice(n_atom, dim, g_mat);

    let dos_mu = -one_chi_one;
    let use_canonical_dmu = fractional_occ && dos_mu > 1e-8;

    let (dq_scc_dm, dv_tilde_dm) = if use_canonical_dmu {
        // Exact canonical constant-Ne bordered (N+1) x (N+1) system:
        //   [ I - chi*gamma0   chi*1 ] [ dQ    ] = [ M + chi*G ]
        //   [ 1^T              0     ] [ dmu^T ]   [ 0         ]
        let lhs_nn = DMatrix::identity(n_atom, n_atom) - &chi_dm * &gam_dm;
        let rhs_n = &m_dm + &chi_dm * &g_dm;
        let mut lhs_b = DMatrix::zeros(n_atom + 1, n_atom + 1);
        let mut rhs_b = DMatrix::zeros(n_atom + 1, dim);
        for i in 0..n_atom {
            let mut chi_row_sum = 0.0;
            for j in 0..n_atom {
                lhs_b[(i, j)] = lhs_nn[(i, j)];
                chi_row_sum += chi_dm[(i, j)];
            }
            lhs_b[(i, n_atom)] = chi_row_sum;
            lhs_b[(n_atom, i)] = 1.0;
            for c in 0..dim {
                rhs_b[(i, c)] = rhs_n[(i, c)];
            }
        }
        let sol_b = lhs_b
            .lu()
            .solve(&rhs_b)
            .ok_or_else(|| DftbError::SccNotConverged("Canonical bordered Schur system singular".into()))?;
        let dq = sol_b.rows(0, n_atom).into_owned();
        let dmu = sol_b.row(n_atom).into_owned();
        let mut dv_tilde = &g_dm + &gam_dm * &dq;
        for i in 0..n_atom {
            for c in 0..dim {
                dv_tilde[(i, c)] -= dmu[(0, c)];
            }
        }
        // Also apply canonical fixed-V0 rank-1 stiffening to hess_fixv:
        //   Phi_can_fixV = Phi_grand_fixV - (1^T M)^T (1^T M) / (1^T chi 1)
        let mut m_col_sum = vec![0.0f64; dim];
        for c in 0..dim {
            let mut s = 0.0;
            for i in 0..n_atom {
                s += m_dm[(i, c)];
            }
            m_col_sum[c] = s;
        }
        // Note: hess_scc starts from grand-canonical hess_fixv BEFORE adding canonical fixV term
        // so we keep grand-canonical hess_fixv for delta_phi, then add canonical fixV afterward!
        let delta_phi = m_dm.transpose() * &dv_tilde + g_dm.transpose() * &dq;
        let mut hess_scc = hess_fixv.clone();
        for r in 0..dim {
            for c in 0..dim {
                hess_scc[r * dim + c] += delta_phi[(r, c)];
                hess_fixv[r * dim + c] -= (m_col_sum[r] * m_col_sum[c]) / one_chi_one;
            }
        }
        let mut dq_scc = vec![0.0f64; n_atom * dim];
        for b in 0..n_atom {
            for c in 0..dim {
                dq_scc[b * dim + c] = dq[(b, c)];
            }
        }
        return Ok(ScreenedHessian { hess_scc, dq_scc, chi_asym_rel, chi_max_col_sum });
    } else {
        let lhs = DMatrix::identity(n_atom, n_atom) - &chi_dm * &gam_dm;
        let rhs = &m_dm + &chi_dm * &g_dm;
        let dq = lhs
            .lu()
            .solve(&rhs)
            .ok_or_else(|| DftbError::SccNotConverged("(I - chi*gamma) singular in Schur screening".into()))?;
        let dv = &g_dm + &gam_dm * &dq;
        (dq, dv)
    };
    let delta_phi = m_dm.transpose() * &dv_tilde_dm + g_dm.transpose() * &dq_scc_dm;

    let mut hess_scc = hess_fixv.clone();
    let mut dq_scc = vec![0.0f64; n_atom * dim];
    for r in 0..dim {
        for c in 0..dim {
            hess_scc[r * dim + c] += delta_phi[(r, c)];
        }
    }
    for b in 0..n_atom {
        for c in 0..dim {
            dq_scc[b * dim + c] = dq_scc_dm[(b, c)];
        }
    }
    Ok(ScreenedHessian { hess_scc, dq_scc, chi_asym_rel, chi_max_col_sum })
}
