//! Dense analytic SCC-DFTB Hessian in f64: sum over states + coupled-perturbed SCC. CPU reference
//! for the GPU contour resolvent. Measured at 279 atoms, all atoms displaced: 1.9 s on 16 threads, 6.6 s on
//! one core, against 6.2 s for the GTX 1650 resolvent (O(N⁴) here, O(N²) there: crossover near 500 atoms).
//!
//! No SCC iteration is differentiated. At the converged point the charges satisfy `q = q_out[V(q), R]`;
//! differentiating that CONDITION gives one linear system `(I − χγ) dQ = M + χG` (`schur_screen_hessian`).
//! By the 2n+1 theorem the energy Hessian needs only the FIRST-order density response, hence only first
//! derivatives of H and S (analytic). `H'', S'', V_rep''` enter once, contracted with the fixed `D, W`
//! (`hessian_geometry_terms`).
//!
//! Perturbations: 3N displacements and N atomic potentials `V_A` (`H^V = ½(P_A S + S P_A)`, `S^V = 0`).
//! With `B_pq = H_pq − ε_p S_pq`, `G_pq = H_pq − ½(ε_p+ε_q) S_pq` in the orbital basis, `ε_p ≤ ε_q`,
//! occupations `0 ≤ f ≤ 1` and pair weight `w` (½ on the diagonal), the band-energy second derivative is
//!   `F2[X,Y] = Σ_{p≤q} w [ 4 φ_pq B^X B^Y − 4 f_q (S^X G^Y + G^X S^Y) ]`,  `φ_pq = (f_p−f_q)/(ε_p−ε_q)`,
//! valid for T = 0 (`φ = −1/(ε_a−ε_i)` for occ–virt) and for Fermi smearing at fixed μ alike; the
//! constant-N_e `δμ` is added by the Schur solve.
//! Then `χ = F2[V,V]`, `M = F2[V,R] + M_dS`, `Φ_fixV = Φ_explicit + F2[R,R]`.
//!
//! Cost: O(N_occ·N_virt·(4N)²/2) flops = O(N⁴), all BLAS-3; memory O((4N)²) plus one pair chunk.

use crate::core::blas::{gemm_tn_add, syrk_t_lower_add};
use crate::core::error::{DftbError, Result};
use crate::core::symmetry::AtomSymmetry;
use crate::methods::dftb::dftb_cpu::{CpuSccResult, DftbCpu, SystemContextStatic};
use crate::methods::dftb::forces::RepulsiveSpline;
use crate::methods::sparse::bsr4::{BS, BS2};
use crate::methods::sparse::resolvent::{hessian_geometry_terms, schur_screen_hessian, HessianGeometryTerms, ScreenedHessian};
use nalgebra::DMatrix;
use std::time::Instant;

#[derive(Debug, Clone, Copy)]
pub struct DenseHessianConfig {
    /// Step (Å) of the central difference of the analytic pair force (explicit term only).
    pub h_explicit: f64,
    /// Point-group position tolerance (Å); `0.0` displaces every atom.
    pub sym_tol: f64,
}

impl Default for DenseHessianConfig {
    fn default() -> Self { Self { h_explicit: 1e-4, sym_tol: 1e-4 } }
}

/// Same conventions as `ResolventHessianResult` (row-major, Ha/Å²).
pub struct DenseHessianResult {
    pub hess_scc: Vec<f64>,
    pub hess_fixv: Vec<f64>,
    pub chi: Vec<f64>,
    pub dq_scc: Vec<f64>,
    pub n_displaced: usize,
    pub gap: f64,
    pub chi_asym_rel: f64,
    pub geometry_ms: f64,
    pub pairs_ms: f64,
    pub blas_ms: f64,
    pub schur_ms: f64,
    pub total_ms: f64,
}

/// Atom-block pattern `(row_ptr, col_idx)` of a CPU neighbour list, diagonal included, sorted.
pub fn block_pattern(cpu: &DftbCpu) -> (Vec<u32>, Vec<u32>) {
    let mut adj: Vec<Vec<u32>> = (0..cpu.n_atoms).map(|i| vec![i as u32]).collect();
    for p in &cpu.neigh.pairs {
        adj[p.i].push(p.j as u32);
        adj[p.j].push(p.i as u32);
    }
    let mut row_ptr = vec![0u32];
    let mut col_idx = Vec::new();
    for mut l in adj {
        l.sort_unstable();
        col_idx.extend(l);
        row_ptr.push(col_idx.len() as u32);
    }
    (row_ptr, col_idx)
}

/// Physical symmetric matrix → padded 4×4 blocks (row-major) on the pattern; `dummy` on unused diagonal slots.
pub fn pack_blocks(mat: &DMatrix<f64>, ctx: &SystemContextStatic, row_ptr: &[u32], col_idx: &[u32], dummy: f64) -> Vec<f64> {
    let mut out = vec![0.0; col_idx.len() * BS2];
    for i in 0..ctx.n_atoms {
        let (ni, oi) = (ctx.atom_n_orb[i] as usize, ctx.atom_orb_off[i] as usize);
        for b in row_ptr[i] as usize..row_ptr[i + 1] as usize {
            let j = col_idx[b] as usize;
            let (nj, oj) = (ctx.atom_n_orb[j] as usize, ctx.atom_orb_off[j] as usize);
            for r in 0..ni { for c in 0..nj { out[b * BS2 + r * BS + c] = mat[(oi + r, oj + c)]; } }
            if i == j { for d in ni..BS { out[b * BS2 + d * BS + d] = dummy; } }
        }
    }
    out
}

/// Pairs per chunk; bounds the pair matrices to ~3·4096·4N·8 B.
const PAIR_CHUNK: usize = 4096;

/// `[start, end)` of partner orbitals q for one orbital p, and where its rows start in the chunk.
struct PairRow { p: usize, q0: usize, q1: usize, row: usize }

/// Analytic Hessian from a converged CPU state (`cpu.solve_scc` + `cpu.build_result`), T = 0 or smeared.
pub fn compute_dense_hessian(cpu: &DftbCpu, res: &CpuSccResult, repulsive: &[Option<RepulsiveSpline>], cfg: DenseHessianConfig) -> Result<DenseHessianResult> {
    let t_total = Instant::now();
    let ctx = &cpu.ctx;
    let (n_at, n) = (cpu.n_atoms, cpu.n_orbs);
    let dim = 3 * n_at;
    let kt = cpu.kT;
    let eps = res.eigenvalues.as_slice();
    if cpu.n_occ == 0 || cpu.n_occ >= n {
        return Err(DftbError::InvalidInput(format!("compute_dense_hessian: n_occ={} of {n} orbitals", cpu.n_occ)));
    }
    let gap = eps[cpu.n_occ] - eps[cpu.n_occ - 1];
    if kt == 0.0 && gap < 1e-5 {
        return Err(DftbError::InvalidInput(format!("compute_dense_hessian: gap={gap:.2e} Ha at T=0, linear response is singular. Use Fermi smearing (set_smearing).")));
    }

    // ── 1. SK derivatives + explicit second-derivative terms ──
    let t0 = Instant::now();
    let (row_ptr, col_idx) = block_pattern(cpu);
    let d0 = pack_blocks(&res.density, ctx, &row_ptr, &col_idx, 0.0);
    let w0 = pack_blocks(&res.edm, ctx, &row_ptr, &col_idx, 0.0);
    let dq0: Vec<f64> = (0..n_at).map(|a| res.charges[a] - res.q0[a]).collect();
    let v0: Vec<f64> = (0..n_at).map(|a| (0..n_at).map(|b| cpu.gamma_mat[a * n_at + b] * dq0[b]).sum()).collect();
    let HessianGeometryTerms { dhv0, ds, mut hess_fixv, mut m_mat, g_mat, .. } =
        hessian_geometry_terms(ctx, &cpu.gamma_table, repulsive, &cpu.coords, &row_ptr, &col_idx, &d0, &w0, &dq0, &v0, cfg.h_explicit)?;
    let geometry_ms = t0.elapsed().as_secs_f64() * 1e3;

    // ── 2. Half-transformed perturbations. Atom order: inequivalent first, so their columns are contiguous ──
    let mut pairs_s = 0.0f64;
    let mut blas_s = 0.0f64;
    let t0 = Instant::now();
    let sym = AtomSymmetry::detect(&cpu.coords, &ctx.atom_species, &dq0, cfg.sym_tol)?;
    let nu = sym.unique.len();
    let mut order = sym.unique.clone();
    order.extend((0..n_at).filter(|&a| sym.source[a].0 != a));
    let ct = res.eigenvectors.transpose(); // column `orb` = C[orb, :], contiguous over orbitals
    let half = half_transform(ctx, &order, &row_ptr, &col_idx, &dhv0, &ds, &res.s, &res.eigenvectors, &ct);
    pairs_s += t0.elapsed().as_secs_f64();

    // ── 3. F2[all, inequivalent] accumulated over chunks of orbital pairs (column-major) ──
    let np = 4 * n_at; // columns: 3N displacements (atom order `order`), then N potentials
    let full = nu == n_at;
    let mut f2 = vec![0.0f64; np * np];
    let occ: Vec<f64> = eps.iter().enumerate().map(|(k, &e)| if kt > 0.0 { fermi((e - res.mu) / kt) } else if k < cpu.n_occ { 1.0 } else { 0.0 }).collect();
    let nf = occ.iter().take_while(|&&f| f > 1e-15).count(); // orbitals with weight
    let phi = |p: usize, q: usize| -> f64 { // -(f_p-f_q)/(ε_p-ε_q) ≥ 0, no cancellation for near-degenerate pairs
        let de = eps[q] - eps[p];
        if kt > 0.0 {
            let x = de / kt;
            occ[p] * fermi(-(eps[q] - res.mu) / kt) * if x > 1e-8 { -(-x).exp_m1() / x } else { 1.0 } / kt
        } else { 1.0 / de }
    };
    let weight = |p: usize, q: usize| if p == q { 0.5 } else { 1.0 };
    let q_start_phi = |p: usize| if kt > 0.0 { p } else { cpu.n_occ };
    let mut a_buf = vec![0.0f64; 0];
    let mut s_buf = vec![0.0f64; 0];

    // (a) φ-weighted part: AᵀA with A = √(4wφ)·B
    for rows in chunk_rows(nf, |p| (q_start_phi(p), n)) {
        let t = Instant::now();
        let k = rows.last().map_or(0, |r| r.row + r.q1 - r.q0);
        a_buf.resize(k * np, 0.0);
        let scale: Vec<f64> = rows.iter().flat_map(|r| (r.q0..r.q1).map(move |q| (r.p, q))).map(|(p, q)| (4.0 * weight(p, q) * phi(p, q)).sqrt()).collect();
        fill_pairs(&half, &ct, eps, &rows, &scale, k, PairKind::B, &mut a_buf);
        pairs_s += t.elapsed().as_secs_f64();
        let t = Instant::now();
        if full {
            syrk_t_lower_add(np, k, -1.0, &a_buf, k, &mut f2, np);
        } else {
            for (c0, nc) in [(0, 3 * nu), (dim, nu)] {
                gemm_tn_add(np, nc, k, -1.0, &a_buf, k, &a_buf[c0 * k..], k, &mut f2[c0 * np..], np);
            }
        }
        blas_s += t.elapsed().as_secs_f64();
    }
    if full { for c in 0..np { for r in 0..c { f2[c * np + r] = f2[r * np + c]; } } }

    // (b) f_q-weighted overlap part: −(SᵀG + GᵀS), rows scaled by √(4wf_q); S has no potential columns
    let mut sg = vec![0.0f64; if full { dim * np } else { 0 }];
    for rows in chunk_rows(nf, |p| (p, nf)) {
        let t = Instant::now();
        let k = rows.last().map_or(0, |r| r.row + r.q1 - r.q0);
        a_buf.resize(k * np, 0.0);
        s_buf.resize(k * dim, 0.0);
        let scale: Vec<f64> = rows.iter().flat_map(|r| (r.q0..r.q1).map(move |q| (r.p, q))).map(|(p, q)| (4.0 * weight(p, q) * occ[q]).sqrt()).collect();
        fill_pairs(&half, &ct, eps, &rows, &scale, k, PairKind::G, &mut a_buf);
        fill_pairs(&half, &ct, eps, &rows, &scale, k, PairKind::S, &mut s_buf);
        pairs_s += t.elapsed().as_secs_f64();
        let t = Instant::now();
        if full {
            gemm_tn_add(dim, np, k, -1.0, &s_buf, k, &a_buf, k, &mut sg, dim);
        } else {
            for (c0, nc) in [(0, 3 * nu), (dim, nu)] {
                gemm_tn_add(dim, nc, k, -1.0, &s_buf, k, &a_buf[c0 * k..], k, &mut f2[c0 * np..], np);
            }
            gemm_tn_add(np, 3 * nu, k, -1.0, &a_buf, k, &s_buf, k, &mut f2, np);
        }
        blas_s += t.elapsed().as_secs_f64();
    }
    if full {
        for c in 0..np { for r in 0..dim { let v = sg[c * dim + r]; f2[c * np + r] += v; f2[r * np + c] += v; } }
    }

    // ── 4. Back to atom order, symmetry expansion, coupled-perturbed SCC ──
    let mut phi_resp = vec![0.0f64; dim * dim];
    let mut m_resp = vec![0.0f64; n_at * dim];
    let mut chi = vec![0.0f64; n_at * n_at];
    for (kc, &a) in order.iter().take(nu).enumerate() {
        for (kr, &b) in order.iter().enumerate() {
            chi[b * n_at + a] = f2[(dim + kc) * np + dim + kr];
            for mu in 0..3 {
                m_resp[b * dim + 3 * a + mu] = f2[(3 * kc + mu) * np + dim + kr];
                for nu_ in 0..3 { phi_resp[(3 * b + nu_) * dim + 3 * a + mu] = f2[(3 * kc + mu) * np + 3 * kr + nu_]; }
            }
        }
    }
    sym.expand_columns(&mut phi_resp, &mut m_resp, &mut chi);
    for (h, p) in hess_fixv.iter_mut().zip(&phi_resp) { *h += p; }
    for (m, r) in m_mat.iter_mut().zip(&m_resp) { *m += r; }
    let t0 = Instant::now();
    let ScreenedHessian { hess_scc, dq_scc, chi_asym_rel, .. } = schur_screen_hessian(n_at, &chi, &cpu.gamma_mat, &m_mat, &g_mat, &mut hess_fixv, kt > 0.0)?;
    let schur_ms = t0.elapsed().as_secs_f64() * 1e3;
    if let Some(i) = hess_scc.iter().position(|v| !v.is_finite()) {
        return Err(DftbError::InvalidInput(format!("compute_dense_hessian: non-finite Hessian element ({},{}) gap={gap:.3e} kT={kt}", i / dim, i % dim)));
    }
    Ok(DenseHessianResult {
        hess_scc, hess_fixv, chi, dq_scc, n_displaced: nu, gap, chi_asym_rel, geometry_ms,
        pairs_ms: pairs_s * 1e3, blas_ms: blas_s * 1e3, schur_ms, total_ms: t_total.elapsed().as_secs_f64() * 1e3,
    })
}

fn fermi(x: f64) -> f64 { if x > 0.0 { let e = (-x).exp(); e / (1.0 + e) } else { 1.0 / (1.0 + x.exp()) } }

/// Split orbitals `p < n_p` with partner ranges into chunks of about `PAIR_CHUNK` pairs.
fn chunk_rows(n_p: usize, range: impl Fn(usize) -> (usize, usize)) -> Vec<Vec<PairRow>> {
    let mut out: Vec<Vec<PairRow>> = Vec::new();
    let mut cur: Vec<PairRow> = Vec::new();
    let mut row = 0;
    for p in 0..n_p {
        let (q0, q1) = range(p);
        if q0 >= q1 { continue; }
        if row > 0 && row + q1 - q0 > PAIR_CHUNK { out.push(std::mem::take(&mut cur)); row = 0; }
        cur.push(PairRow { p, q0, q1, row });
        row += q1 - q0;
    }
    if !cur.is_empty() { out.push(cur); }
    out
}

/// One perturbed atom: `H^α = E_A X^H + (E_A X^H)ᵀ`, same for S, with `X = Uᵀ C` over all orbitals.
struct HalfAtom {
    n_orb: usize,
    off: usize,
    /// `[α·4·n + k·n + q]`, α = x, y, z, V.
    xh: Vec<f64>,
    /// `[α·4·n + k·n + q]`, α = x, y, z.
    xs: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
fn half_transform(ctx: &SystemContextStatic, order: &[usize], row_ptr: &[u32], col_idx: &[u32], dh: &[Vec<f64>; 3], ds: &[Vec<f64>; 3], s: &DMatrix<f64>, c: &DMatrix<f64>, ct: &DMatrix<f64>) -> Vec<HalfAtom> {
    let n = ctx.n_orbs;
    let sct = s * c; // (SC)[orb, q]
    let mut out: Vec<HalfAtom> = order.iter().map(|&a| HalfAtom { n_orb: ctx.atom_n_orb[a] as usize, off: ctx.atom_orb_off[a] as usize, xh: vec![0.0; 16 * n], xs: vec![0.0; 12 * n] }).collect();
    parallel_chunks(&mut out, 1, |i, h| {
        let h = &mut h[0];
        let a = order[i];
        for k in 0..h.n_orb { for q in 0..n { h.xh[(12 + k) * n + q] = 0.5 * sct[(h.off + k, q)]; } }
        for b in row_ptr[a] as usize..row_ptr[a + 1] as usize {
            let j = col_idx[b] as usize;
            if j == a { continue; }
            let oj = ctx.atom_orb_off[j] as usize;
            for al in 0..3 { for k in 0..h.n_orb { for r in 0..ctx.atom_n_orb[j] as usize {
                // blocks hold d/d(r_j − r_a); moving atom a flips the sign
                let (vh, vs) = (-dh[al][b * BS2 + k * BS + r], -ds[al][b * BS2 + k * BS + r]);
                let cr = ct.column(oj + r);
                let at = (4 * al + k) * n;
                for ((xh, xs), &cq) in h.xh[at..at + n].iter_mut().zip(&mut h.xs[at..at + n]).zip(cr.iter()) { *xh += vh * cq; *xs += vs * cq; }
            } } }
        }
    });
    out
}

#[derive(Clone, Copy, PartialEq)]
enum PairKind { B, G, S }

/// Columns `[k × n_pert]` of scaled pair elements; displacements first (3 per atom), then potentials (not for `S`).
#[allow(clippy::too_many_arguments)]
fn fill_pairs(half: &[HalfAtom], ct: &DMatrix<f64>, eps: &[f64], rows: &[PairRow], scale: &[f64], k: usize, kind: PairKind, out: &mut [f64]) {
    let n = eps.len();
    let n_at = half.len();
    parallel_chunks(out, k, |col, dst| {
        let (at, al) = if col < 3 * n_at { (col / 3, col % 3) } else { (col - 3 * n_at, 3) };
        let h = &half[at];
        dst.fill(0.0);
        for r in rows {
            let len = r.q1 - r.q0;
            let d = &mut dst[r.row..r.row + len];
            let sc = &scale[r.row..r.row + len];
            for m in 0..h.n_orb {
                let c_row = ct.column(h.off + m);
                let c_row = &c_row.as_slice()[r.q0..r.q1];
                let cp = ct[(r.p, h.off + m)];
                let base = (4 * al + m) * n;
                let xh = &h.xh[base..base + n];
                let xhq = &xh[r.q0..r.q1];
                if al == 3 { // potential: S^V = 0, B = G = H
                    let xp = xh[r.p];
                    for i in 0..len { d[i] += cp * xhq[i] + xp * c_row[i]; }
                    continue;
                }
                let xs = &h.xs[base..base + n];
                let xsq = &xs[r.q0..r.q1];
                let ep = eps[r.p];
                match kind {
                    PairKind::S => { let xp = xs[r.p]; for i in 0..len { d[i] += cp * xsq[i] + xp * c_row[i]; } }
                    PairKind::B => { let xp = xh[r.p] - ep * xs[r.p]; for i in 0..len { d[i] += cp * (xhq[i] - ep * xsq[i]) + xp * c_row[i]; } }
                    PairKind::G => {
                        let (hp, sp) = (xh[r.p], xs[r.p]);
                        let eq = &eps[r.q0..r.q1];
                        for i in 0..len { let e = 0.5 * (ep + eq[i]); d[i] += cp * (xhq[i] - e * xsq[i]) + (hp - e * sp) * c_row[i]; }
                    }
                }
            }
            for i in 0..len { d[i] *= sc[i]; }
        }
    });
}

/// Run `f(chunk_index, chunk)` over equal chunks of `data` on all cores; chunks are disjoint, no shared writes.
fn parallel_chunks<T: Send>(data: &mut [T], chunk: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    if data.is_empty() || chunk == 0 { return; }
    let n_items = data.len() / chunk;
    let n_thr = std::thread::available_parallelism().map_or(1, |v| v.get()).min(n_items).max(1);
    let per = n_items.div_ceil(n_thr);
    std::thread::scope(|s| {
        for (t, part) in data.chunks_mut(per * chunk).enumerate() {
            let f = &f;
            s.spawn(move || for (i, c) in part.chunks_mut(chunk).enumerate() { f(t * per + i, c) });
        }
    });
}
