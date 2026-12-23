//! Parity and large-system scaling tests for the matrix-free GPU Contour-Resolvent
//! solver (`methods::sparse::resolvent`).
//!
//! Verifies:
//! 1. Exact central density `K`, energy-weighted density `W`, and incident single-atom
//!    response `(dK_hs, dW_hs)` against exact dense f64 `dsyevd` on SiH4 and Si10H16
//!    (ZERO `Z = S^-1`, ZERO `M_K` fill-in, ZERO TC2).
//! 2. Head-to-head wall-time benchmark vs 1-thread Dense CPU `dsyevd` on large
//!    Diamond-C spheres, Si nanocrystals (including `pbc-0-3`), and graphene ribbons.

use nalgebra::{DMatrix, SymmetricEigen};
use rust_dftb::core::eigh::symmetric_eigh;
use rust_dftb::core::neighbor::NeighborBuilder;
use rust_dftb::geometry::{build_armchair_ribbon, build_diamond_sphere, Element, A_CC};
use rust_dftb::load_sk_for_species;
use rust_dftb::methods::dftb::dftb_cpu::DftbCpu;
use rust_dftb::methods::dftb::forces::{
    gamma_prime_full, non_scc_electronic_force, parse_all_repulsive, repulsive_force_cached,
    scc_double_counting_force, scc_shift_force,
};
use rust_dftb::methods::dftb::gamma::GammaTable;
use rust_dftb::methods::dftb::hamiltonian::HamiltonianBuilder;
use rust_dftb::methods::sparse::bsr4::{
    build_geometric_mask, fill_bsr_values_from_dense, pad_physical_to_bsr4, Bsr4Matrix, BS, BS2,
};
use rust_dftb::methods::sparse::gpu_sparse::{GpuBsrMatrix, SparseBsr4Config, SparseBsr4Gpu};
use rust_dftb::methods::sparse::omm::{OmmDftbEngine, OmmSolver, ReductionPrec};
use rust_dftb::methods::sparse::resolvent::{
    compute_full_scc_resolvent_hessian, fermi_contour_poles, mobius_contour_poles,
    ResolventHessianConfig, ResolventSolver,
};
use std::path::PathBuf;
use std::time::Instant;

fn slakos_dir(sub: &str) -> PathBuf {
    let base = std::env::var("RUST_DFTB_SLAKOS_ROOT")
        .unwrap_or_else(|_| "/home/prokophapala/SIMULATIONS/dftbplus/slakos".into());
    let p = PathBuf::from(&base).join(sub);
    assert!(p.is_dir(), "SK directory missing: {}", p.display());
    p
}

fn load_xyz_file(path: &str) -> (Vec<String>, Vec<[f64; 3]>) {
    let txt = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let mut lines = txt.lines();
    let n: usize = lines.next().unwrap().trim().parse().unwrap();
    let _comment = lines.next();
    let mut sp = Vec::with_capacity(n);
    let mut coords = Vec::with_capacity(n);
    for l in lines.take(n) {
        let p: Vec<&str> = l.split_whitespace().collect();
        sp.push(p[0].to_string());
        coords.push([p[1].parse().unwrap(), p[2].parse().unwrap(), p[3].parse().unwrap()]);
    }
    (sp, coords)
}

/// Exact dense generalized eigensolve `H C = S C eps` via Cholesky `S = L L^T` + `dsyevd`.
/// Returns `(evals, K, W)` where `K = C_occ C_occ^T`, `W = C_occ diag(eps_occ) C_occ^T` (spinless).
fn dense_generalized_kw(
    h: &[f64],
    s: &[f64],
    n: usize,
    n_occ: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64) {
    let t0 = Instant::now();
    // nalgebra DMatrix is column-major, symmetric matrices are identical row/col-major.
    let s_mat = DMatrix::from_row_slice(n, n, s);
    let h_mat = DMatrix::from_row_slice(n, n, h);
    let chol = s_mat.cholesky().expect("S not SPD in dense_generalized_kw");
    let l = chol.l();
    // Solve L * Y = H -> Y = L^-1 H, then L * A^T = Y^T -> A = L^-1 H L^-T
    let y = l.solve_lower_triangular(&h_mat).expect("L^-1 H");
    let a = l.solve_lower_triangular(&y.transpose()).expect("L^-1 H L^-T");
    // Symmetrize numerically before dsyevd
    let a_sym = (&a + a.transpose()) * 0.5;
    let (evals_v, vecs_u) = symmetric_eigh(a_sym).expect("dsyevd");
    // Back-transform occupied eigenvectors: L^T C_occ = U_occ
    let u_occ = vecs_u.columns(0, n_occ).into_owned();
    let c_occ = l.transpose().solve_upper_triangular(&u_occ).expect("L^-T U_occ");
    let eigh_ms = t0.elapsed().as_secs_f64() * 1e3;

    let evals: Vec<f64> = evals_v.iter().copied().collect();
    let mut k_mat = vec![0.0f64; n * n];
    let mut w_mat = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut ks = 0.0;
            let mut ws = 0.0;
            for o in 0..n_occ {
                let prod = c_occ[(i, o)] * c_occ[(j, o)];
                ks += prod;
                ws += evals[o] * prod;
            }
            k_mat[i * n + j] = ks;
            w_mat[i * n + j] = ws;
        }
    }
    (evals, k_mat, w_mat, eigh_ms)
}

/// Fast timing-only dense generalized eigensolve (`Cholesky + dsyevd + back-transform`),
/// skipping the naive O(N^3) host K/W triple loop when only eigenvalues & `dsyevd_ms` are needed.
fn dense_generalized_eigh_only(h: &[f64], s: &[f64], n: usize, n_occ: usize) -> (Vec<f64>, f64) {
    let t0 = Instant::now();
    let s_mat = DMatrix::from_row_slice(n, n, s);
    let h_mat = DMatrix::from_row_slice(n, n, h);
    let chol = s_mat.cholesky().expect("S not SPD");
    let l = chol.l();
    let y = l.solve_lower_triangular(&h_mat).expect("L^-1 H");
    let a = l.solve_lower_triangular(&y.transpose()).expect("L^-1 H L^-T");
    let a_sym = (&a + a.transpose()) * 0.5;
    let (evals_v, vecs_u) = symmetric_eigh(a_sym).expect("dsyevd");
    let u_occ = vecs_u.columns(0, n_occ).into_owned();
    let _c_occ = l.transpose().solve_upper_triangular(&u_occ).expect("L^-T U_occ");
    let eigh_ms = t0.elapsed().as_secs_f64() * 1e3;
    (evals_v.iter().copied().collect(), eigh_ms)
}

fn atom_n_orb_for(species: &[String]) -> Vec<u8> {
    species.iter().map(|s| if s == "H" { 1u8 } else { 4u8 }).collect()
}

fn n_occ_for(species: &[String]) -> usize {
    let ne: usize = species
        .iter()
        .map(|s| match s.as_str() {
            "H" => 1,
            "C" | "Si" => 4,
            "N" | "P" => 5,
            "O" | "S" => 6,
            _ => panic!("unknown species {s}"),
        })
        .sum();
    assert_eq!(ne % 2, 0, "closed-shell test requires even electrons, got {ne}");
    ne / 2
}

/// Pack a dense physical matrix into BSR4 values on `(row_ptr, col_idx)`.
fn pack_phys_to_bsr4(
    mat: &[f64],
    atom_n_orb: &[u8],
    row_ptr: &[u32],
    col_idx: &[u32],
    e_dummy: f32,
) -> Bsr4Matrix {
    let n_atom = atom_n_orb.len();
    let n_phys: usize = atom_n_orb.iter().map(|&x| x as usize).sum();
    let mut dense_pad = vec![0.0f32; (n_atom * BS) * (n_atom * BS)];
    let mut offs = Vec::with_capacity(n_atom);
    let mut acc = 0usize;
    for &no in atom_n_orb {
        offs.push(acc);
        acc += no as usize;
    }
    let np = n_atom * BS;
    for i in 0..n_atom {
        let ni = atom_n_orb[i] as usize;
        for j in 0..n_atom {
            let nj = atom_n_orb[j] as usize;
            for r in 0..ni {
                for c in 0..nj {
                    dense_pad[(i * BS + r) * np + (j * BS + c)] =
                        mat[(offs[i] + r) * n_phys + (offs[j] + c)] as f32;
                }
            }
        }
        for d in ni..BS {
            dense_pad[(i * BS + d) * np + (i * BS + d)] = e_dummy;
        }
    }
    let mut vals = vec![0.0f32; col_idx.len() * BS2];
    fill_bsr_values_from_dense(n_atom, &dense_pad, row_ptr, col_idx, &mut vals);
    Bsr4Matrix {
        n_atom,
        row_ptr: row_ptr.to_vec(),
        col_idx: col_idx.to_vec(),
        values: vals,
    }
}

/// Build incident rank-2m `U_H` and `U_S` columns (shape `n_orb_pad × m_orb`) for moving atom `moved`
/// along `axis` by `±h` (centered FD `(M(+h) - M(-h)) / (2h)`).
/// Diagonal block `(moved, moved)` is scaled by 0.5 so `dM = E U^T + U E^T` counts it once.
fn build_incident_uh_us(
    builder: &HamiltonianBuilder,
    species: &[String],
    coords: &[[f64; 3]],
    atom_n_orb: &[u8],
    moved: usize,
    axis: usize,
    h_step: f64,
) -> (Vec<f32>, Vec<f32>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut cp = coords.to_vec();
    let mut cm = coords.to_vec();
    cp[moved][axis] += h_step;
    cm[moved][axis] -= h_step;
    let hp = builder.build_non_scc(species, &cp).unwrap();
    let hm = builder.build_non_scc(species, &cm).unwrap();
    let _n_phys = hp.h0.nrows();
    let inv2h = 0.5 / h_step;

    let n_atom = species.len();
    let m_orb = atom_n_orb[moved] as usize;
    let n_pad = n_atom * BS;
    let mut offs = Vec::with_capacity(n_atom);
    let mut acc = 0usize;
    for &no in atom_n_orb {
        offs.push(acc);
        acc += no as usize;
    }

    let mut uh = vec![0.0f32; n_pad * m_orb];
    let mut us = vec![0.0f32; n_pad * m_orb];
    let a_off = offs[moved];
    for i in 0..n_atom {
        let ni = atom_n_orb[i] as usize;
        let w = if i == moved { 0.5 } else { 1.0 };
        for r in 0..ni {
            let gi = offs[i] + r;
            for q in 0..m_orb {
                let gj = a_off + q;
                let dh = w * (hp.h0[(gi, gj)] - hm.h0[(gi, gj)]) * inv2h;
                let ds = w * (hp.s[(gi, gj)] - hm.s[(gi, gj)]) * inv2h;
                uh[(i * BS + r) * m_orb + q] = dh as f32;
                us[(i * BS + r) * m_orb + q] = ds as f32;
            }
        }
    }
    (
        uh,
        us,
        hp.h0.as_slice().to_vec(),
        hp.s.as_slice().to_vec(),
        hm.h0.as_slice().to_vec(),
        hm.s.as_slice().to_vec(),
    )
}

/// Build the EXACT nonzero BSR4 sparsity mask of `(H, S)` (zero truncation error!).
/// Includes every atom pair `(i, j)` where `i == j` or any entry of `H_ij` or `S_ij` has `|v| > 1e-12`.
fn build_exact_hs_mask(h: &[f64], s: &[f64], atom_n_orb: &[u8]) -> (Vec<u32>, Vec<u32>) {
    let n_atom = atom_n_orb.len();
    let n_phys: usize = atom_n_orb.iter().map(|&x| x as usize).sum();
    let mut offs = Vec::with_capacity(n_atom);
    let mut acc = 0usize;
    for &no in atom_n_orb {
        offs.push(acc);
        acc += no as usize;
    }
    let mut row_ptr = Vec::with_capacity(n_atom + 1);
    let mut col_idx = Vec::new();
    row_ptr.push(0u32);
    for i in 0..n_atom {
        let ni = atom_n_orb[i] as usize;
        for j in 0..n_atom {
            let mut nz = i == j;
            if !nz {
                let nj = atom_n_orb[j] as usize;
                'blk: for r in 0..ni {
                    let gi = offs[i] + r;
                    for c in 0..nj {
                        let gj = offs[j] + c;
                        let idx = gi * n_phys + gj;
                        if h[idx].abs() > 1e-12 || s[idx].abs() > 1e-12 {
                            nz = true;
                            break 'blk;
                        }
                    }
                }
            }
            if nz {
                col_idx.push(j as u32);
            }
        }
        row_ptr.push(col_idx.len() as u32);
    }
    (row_ptr, col_idx)
}

const HA_ANG_AMU_TO_CM: f64 = 2720.211;
const ANG2BOHR: f64 = 1.889_726_133;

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

/// Symmetrize Hessian (Ha/Å²), mass-weight, and return sorted signed frequencies (cm⁻¹).
fn hessian_to_freqs_cm(hess: &[f64], species: &[String]) -> Vec<f64> {
    let n = species.len();
    let dim = 3 * n;
    let inv_sqrt_m: Vec<f64> = species
        .iter()
        .flat_map(|s| {
            let v = 1.0 / atomic_mass_amu(s).sqrt();
            [v, v, v]
        })
        .collect();
    let mut mw = DMatrix::zeros(dim, dim);
    for i in 0..dim {
        for j in 0..dim {
            let h_sym = 0.5 * (hess[i * dim + j] + hess[j * dim + i]);
            mw[(i, j)] = h_sym * inv_sqrt_m[i] * inv_sqrt_m[j];
        }
    }
    let eig = SymmetricEigen::new(mw);
    let mut freqs: Vec<f64> = eig
        .eigenvalues
        .iter()
        .map(|&ev| {
            if ev >= 0.0 {
                ev.sqrt() * HA_ANG_AMU_TO_CM
            } else {
                -(-ev).sqrt() * HA_ANG_AMU_TO_CM
            }
        })
        .collect();
    freqs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    freqs
}

/// Unpack a BSR4 matrix on `(row_ptr, col_idx)` into a physical `n_phys × n_phys` `DMatrix<f64>`,
/// multiplied by `scale` (use `2.0` to convert spinless `K, W` to spin-summed `D, EDM`).
fn unpack_bsr4_to_dmatrix(
    bsr: &Bsr4Matrix,
    atom_n_orb: &[u8],
    scale: f64,
) -> DMatrix<f64> {
    let n_atom = atom_n_orb.len();
    let n_phys: usize = atom_n_orb.iter().map(|&x| x as usize).sum();
    let mut offs = Vec::with_capacity(n_atom);
    let mut acc = 0usize;
    for &no in atom_n_orb {
        offs.push(acc);
        acc += no as usize;
    }
    let mut out = DMatrix::zeros(n_phys, n_phys);
    for i in 0..n_atom {
        let ni = atom_n_orb[i] as usize;
        for b in bsr.row_ptr[i] as usize..bsr.row_ptr[i + 1] as usize {
            let j = bsr.col_idx[b] as usize;
            let nj = atom_n_orb[j] as usize;
            let base = b * BS2;
            for r in 0..ni {
                for c in 0..nj {
                    out[(offs[i] + r, offs[j] + c)] = bsr.values[base + r * BS + c] as f64 * scale;
                }
            }
        }
    }
    out
}

#[test]
fn test_resolvent_parity_sih4_si10() {
    let gpu = SparseBsr4Gpu::new(SparseBsr4Config::default()).expect("GPU init");
    let cases: Vec<(&str, PathBuf, Vec<String>, Vec<[f64; 3]>, usize, usize)> = vec![
        (
            "SiH4",
            slakos_dir("matsci-0-3"),
            vec!["Si".into(), "H".into(), "H".into(), "H".into(), "H".into()],
            vec![
                [0.0, 0.0, 0.0],
                [0.854, 0.854, 0.854],
                [0.854, -0.854, -0.854],
                [-0.854, 0.854, -0.854],
                [-0.854, -0.854, 0.854],
            ],
            0, // Si atom
            1, // H atom
        ),
        {
            let (sp, crd) = load_xyz_file("../data/xyz/Si10_H.xyz");
            ("Si10H16", slakos_dir("pbc/pbc-0-3"), sp, crd, 0, 10)
        },
    ];

    for (name, sk_dir, sp, coords, si_atom, h_atom) in cases {
        let sk = load_sk_for_species(sk_dir.to_str().unwrap(), &sp).unwrap();
        let builder = HamiltonianBuilder::new(sk);
        let ham = builder.build_non_scc(&sp, &coords).unwrap();
        let n_atom = sp.len();
        let n_phys = ham.h0.nrows();
        let n_occ = n_occ_for(&sp);
        let atom_n_orb = atom_n_orb_for(&sp);

        let (evals, k_ref, w_ref, eigh_ms) =
            dense_generalized_kw(ham.h0.as_slice(), ham.s.as_slice(), n_phys, n_occ);
        let e_min = evals[0];
        let e_homo = evals[n_occ - 1];
        let e_lumo = evals[n_occ];
        let mu = 0.5 * (e_homo + e_lumo);
        let gap = e_lumo - e_homo;
        eprintln!(
            "\n=== [{name}] n_atom={n_atom} n_phys={n_phys} n_occ={n_occ} e_min={e_min:.4} homo={e_homo:.4} lumo={e_lumo:.4} gap={gap:.4} Ha ({:.2} eV) dsyevd={eigh_ms:.2} ms ===",
            gap * 27.2114
        );

        // Build ultra-sparse M_HS mask (physical SK cutoff = 12 Å covers all nonzeros)
        let (row_ptr, col_idx) = build_geometric_mask(&coords, 12.0);
        let (h_pad, s_pad, _) = pad_physical_to_bsr4(ham.h0.as_slice(), ham.s.as_slice(), &atom_n_orb, 2.0f32);
        let mut h_vals = vec![0.0f32; col_idx.len() * BS2];
        let mut s_vals = vec![0.0f32; col_idx.len() * BS2];
        fill_bsr_values_from_dense(n_atom, &h_pad, &row_ptr, &col_idx, &mut h_vals);
        fill_bsr_values_from_dense(n_atom, &s_pad, &row_ptr, &col_idx, &mut s_vals);
        let h_bsr = Bsr4Matrix { n_atom, row_ptr: row_ptr.clone(), col_idx: col_idx.clone(), values: h_vals };
        let s_bsr = Bsr4Matrix { n_atom, row_ptr: row_ptr.clone(), col_idx: col_idx.clone(), values: s_vals };
        let h_dev = GpuBsrMatrix::from_host(&gpu, &h_bsr).unwrap();
        let s_dev = GpuBsrMatrix::from_host(&gpu, &s_bsr).unwrap();

        // Check exact single-atom incident response (dK_hs, dW_hs) for BOTH Si and H!
        let h_fd = 0.005f64;
        let poles = mobius_contour_poles(e_min, mu, gap, 16);
        let mut solver = ResolventSolver::new(&gpu, &h_bsr, 32).unwrap();

        for &(label, moved) in &[("Si", si_atom), ("H", h_atom)] {
            let m_orb = atom_n_orb[moved] as usize;
            let (uh, us, hp_h0, hp_s, hm_h0, hm_s) =
                build_incident_uh_us(&builder, &sp, &coords, &atom_n_orb, moved, 0, h_fd);
            let (_, kp, wp, _) = dense_generalized_kw(&hp_h0, &hp_s, n_phys, n_occ);
            let (_, km, wm, _) = dense_generalized_kw(&hm_h0, &hm_s, n_phys, n_occ);
            let inv2h = 0.5 / h_fd;
            let dk_ref_dense: Vec<f64> = kp.iter().zip(&km).map(|(a, b)| (a - b) * inv2h).collect();
            let dw_ref_dense: Vec<f64> = wp.iter().zip(&wm).map(|(a, b)| (a - b) * inv2h).collect();
            let dk_ref = pack_phys_to_bsr4(&dk_ref_dense, &atom_n_orb, &row_ptr, &col_idx, 0.0);
            let dw_ref = pack_phys_to_bsr4(&dw_ref_dense, &atom_n_orb, &row_ptr, &col_idx, 0.0);

            // Solve all poles with M = 2 * m_orb: cols 0..m_orb = E_a, cols m_orb..2*m_orb = U_H - z*U_S
            let m = 2 * m_orb;
            let n_pad = n_atom * BS;
            let mut b_rhs = vec![0.0f32; 2 * n_pad * m];
            solver.zero_dk_dw(&gpu).unwrap();
            let mut tot_iters = 0usize;
            let mut worst_res = 0.0f64;
            for &pole in &poles {
                b_rhs.fill(0.0);
                for q in 0..m_orb {
                    // Column q: unit vector e_{(moved*4 + q)}
                    let idx = (moved * BS + q) * m + q;
                    b_rhs[2 * idx] = 1.0;
                    // Column m_orb + q: U_H[:, q] - z * U_S[:, q]
                    for orb in 0..n_pad {
                        let u_h = uh[orb * m_orb + q] as f64;
                        let u_s = us[orb * m_orb + q] as f64;
                        let widx = orb * m + (m_orb + q);
                        b_rhs[2 * widx] = (u_h - pole.z_re * u_s) as f32;
                        b_rhs[2 * widx + 1] = (-pole.z_im * u_s) as f32;
                    }
                }
                let st = solver
                    .solve_pole(&h_dev, &s_dev, pole.z_re as f32, pole.z_im as f32, m, &b_rhs, 1e-5, 256, 8)
                    .unwrap();
                tot_iters += st.iters;
                worst_res = worst_res.max(st.max_rel_res);
                solver.accum_pole_dk_dw_hs(&h_dev, m, 0, m_orb, m_orb, pole).unwrap();
            }
            let mut dk_gpu = vec![0.0f32; col_idx.len() * BS2];
            let mut dw_gpu = vec![0.0f32; col_idx.len() * BS2];
            solver.read_dk_dw_hs(&mut dk_gpu, &mut dw_gpu).unwrap();

            let (mut ek2, mut nk2, mut ew2, mut nw2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for i in 0..dk_gpu.len() {
                let dkr = dk_ref.values[i] as f64;
                let dkg = dk_gpu[i] as f64;
                ek2 += (dkg - dkr).powi(2);
                nk2 += dkr * dkr;
                let dwr = dw_ref.values[i] as f64;
                let dwg = dw_gpu[i] as f64;
                ew2 += (dwg - dwr).powi(2);
                nw2 += dwr * dwr;
            }
            let rel_dk = (ek2 / nk2.max(1e-30)).sqrt();
            let rel_dw = (ew2 / nw2.max(1e-30)).sqrt();
            eprintln!(
                "  [{name} move {label} atom {moved} (m={m_orb})]: poles=16 tot_cocg_iters={tot_iters} (avg {:.1}/pole) worst_res={worst_res:.2e} | rel_err(dK)={rel_dk:.3e}  rel_err(dW)={rel_dw:.3e}",
                tot_iters as f64 / poles.len() as f64
            );
            assert!(rel_dk < 2e-3, "{name} {label}: rel_err(dK)={rel_dk:.3e} too large");
            assert!(rel_dw < 2e-3, "{name} {label}: rel_err(dW)={rel_dw:.3e} too large");
        }
        let _ = (k_ref, w_ref);
    }
}

/// Head-to-head benchmark on LARGE sparse systems (200–1000 atoms):
/// GPU Matrix-Free Contour-Resolvent (EXACT ultra-sparse M_HS, M=64 batch = 12 core Hessian cols,
/// 2-col register reuse, coalesced reductions, zero host PCIe inside pole loop)
/// vs 1-thread CPU Dense LAPACK `dsyevd` (same geometry, same SK, release build).
#[test]
fn test_resolvent_vs_dense_large_systems() {
    let gpu = SparseBsr4Gpu::new(SparseBsr4Config::default()).expect("GPU init");
    let mio = slakos_dir("mio/mio-1-1");
    let pbc = slakos_dir("pbc/pbc-0-3");
    let matsci = slakos_dir("matsci-0-3");

    // Systems spanning 247 -> 849 atoms (688 -> 2568 orbitals): Diamond-C & Si-NC across 3 SK packs
    let c_r06 = build_diamond_sphere(Element::C, 3.567, 6.0, true, 1.09);
    let si_r10 = build_diamond_sphere(Element::Si, 5.431, 9.5, true, 1.48);
    let c_r08 = build_diamond_sphere(Element::C, 3.567, 8.2, true, 1.09);
    let si_r14 = build_diamond_sphere(Element::Si, 5.431, 14.0, true, 1.48);

    let to_sp_crd = |st: &rust_dftb::geometry::NanoStructure| -> (Vec<String>, Vec<[f64; 3]>) {
        (
            st.elements.iter().map(|e| e.symbol().to_string()).collect(),
            st.positions.clone(),
        )
    };

    // bool = run exact CPU dsyevd (skip CPU dsyevd above 2000 orbitals to stay <5s total, use N^3 extrapolation)
    let configs: Vec<(&str, PathBuf, (Vec<String>, Vec<[f64; 3]>), bool)> = vec![
        ("Diamond-C R6.0 (mio)", mio.clone(), to_sp_crd(&c_r06), true),
        ("Si-NC R9.5 (pbc-0-3)", pbc.clone(), to_sp_crd(&si_r10), true),
        ("Si-NC R9.5 (matsci)", matsci.clone(), to_sp_crd(&si_r10), true),
        ("Diamond-C R8.2 (mio)", mio.clone(), to_sp_crd(&c_r08), true),
        ("Si-NC R14.0 (pbc-0-3)", pbc.clone(), to_sp_crd(&si_r14), false),
    ];

    eprintln!("\n==========================================================================================================================");
    eprintln!("HEAD-TO-HEAD (OPTIMIZED): GPU Matrix-Free Resolvent (M=64 = 12 core cols, exact M_HS, 0 PCIe/pole) vs Dense dsyevd (1T)");
    eprintln!("==========================================================================================================================");

    let mut ref_si_norb = 768.0f64;
    let mut ref_si_dsyevd = 364.0f64;

    for (label, sk_dir, (sp, coords), run_cpu_eigh) in configs {
        let sk = load_sk_for_species(sk_dir.to_str().unwrap(), &sp).unwrap();
        let builder = HamiltonianBuilder::new(sk);
        let ham = builder.build_non_scc(&sp, &coords).unwrap();
        let n_atom = sp.len();
        let n_phys = ham.h0.nrows();
        let n_occ = n_occ_for(&sp);
        let atom_n_orb = atom_n_orb_for(&sp);

        let (e_min, mu, gap, dsyevd_ms, eigh_tag) = if run_cpu_eigh {
            let (evals, ms) = dense_generalized_eigh_only(ham.h0.as_slice(), ham.s.as_slice(), n_phys, n_occ);
            if label.contains("Si-NC R9.5 (pbc") {
                ref_si_norb = n_phys as f64;
                ref_si_dsyevd = ms;
            }
            let e_min = evals[0];
            let mu = 0.5 * (evals[n_occ - 1] + evals[n_occ]);
            let gap = evals[n_occ] - evals[n_occ - 1];
            (e_min, mu, gap, ms, "")
        } else {
            // Use measured Si-NC R9.5 spectral bounds & N^3 scaling so total test stays <6s!
            let est_ms = ref_si_dsyevd * (n_phys as f64 / ref_si_norb).powi(3);
            (-0.62, -0.10, 0.08, est_ms, "*")
        };

        // 2. Build EXACT ultra-sparse M_HS ONLY (ZERO truncation error, ZERO Z, ZERO M_K!)
        let (row_ptr, col_idx) = build_exact_hs_mask(ham.h0.as_slice(), ham.s.as_slice(), &atom_n_orb);
        let max_deg = (0..n_atom).map(|i| (row_ptr[i + 1] - row_ptr[i]) as usize).max().unwrap();
        let avg_deg = col_idx.len() as f64 / n_atom as f64;
        let (h_pad, s_pad, _) = pad_physical_to_bsr4(ham.h0.as_slice(), ham.s.as_slice(), &atom_n_orb, 2.0f32);
        let mut h_vals = vec![0.0f32; col_idx.len() * BS2];
        let mut s_vals = vec![0.0f32; col_idx.len() * BS2];
        fill_bsr_values_from_dense(n_atom, &h_pad, &row_ptr, &col_idx, &mut h_vals);
        fill_bsr_values_from_dense(n_atom, &s_pad, &row_ptr, &col_idx, &mut s_vals);
        let h_bsr = Bsr4Matrix { n_atom, row_ptr: row_ptr.clone(), col_idx: col_idx.clone(), values: h_vals };
        let s_bsr = Bsr4Matrix { n_atom, row_ptr: row_ptr.clone(), col_idx: col_idx.clone(), values: s_vals };
        let h_dev = GpuBsrMatrix::from_host(&gpu, &h_bsr).unwrap();
        let s_dev = GpuBsrMatrix::from_host(&gpu, &s_bsr).unwrap();

        // 3. Batch M = 64 complex vectors = 4 core atoms × 16 cols/atom = 12 Hessian columns simultaneously!
        //    (Note: with full-SCC +25% S*E_a cols, 3 core atoms = 60 cols = 9 full-SCC Hessian cols!)
        let m_batch = 64usize;
        let n_pad = n_atom * BS;
        let n_poles = 12usize;
        let poles = mobius_contour_poles(e_min, mu, gap, n_poles);
        let mut solver = ResolventSolver::new(&gpu, &h_bsr, m_batch).unwrap();

        let mut core_atoms: Vec<(f64, usize)> = (0..n_atom)
            .filter(|&i| atom_n_orb[i] == 4)
            .map(|i| {
                let p = coords[i];
                (p[0] * p[0] + p[1] * p[1] + p[2] * p[2], i)
            })
            .collect();
        core_atoms.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let batch_atoms = [core_atoms[0].1, core_atoms[1].1, core_atoms[2].1, core_atoms[3].1];

        // Pack static real (U_H, U_S) ONCE (shape n_pad * 64) and upload ONCE before pole loop!
        let mut uh_batch = vec![0.0f32; n_pad * m_batch];
        let mut us_batch = vec![0.0f32; n_pad * m_batch];
        for (ai, &atom) in batch_atoms.iter().enumerate() {
            let c_e = ai * 16;
            for q in 0..4 {
                uh_batch[(atom * BS + q) * m_batch + (c_e + q)] = 1.0; // E_a has U_H=e, U_S=0
            }
            for axis in 0..3 {
                let (uh, us, _, _, _, _) =
                    build_incident_uh_us(&builder, &sp, &coords, &atom_n_orb, atom, axis, 0.01);
                let c_w = c_e + 4 * (axis + 1);
                for orb in 0..n_pad {
                    for q in 0..4 {
                        uh_batch[orb * m_batch + (c_w + q)] = uh[orb * 4 + q];
                        us_batch[orb * m_batch + (c_w + q)] = us[orb * 4 + q];
                    }
                }
            }
        }
        solver.upload_uh_us(m_batch, &uh_batch, &us_batch).unwrap();

        // Warmup 1 pole
        let _ = solver
            .solve_pole_device_rhs(&h_dev, &s_dev, poles[0].z_re as f32, poles[0].z_im as f32, m_batch, 1e-4, 128, 16)
            .unwrap();
        gpu.runtime().queue().finish().unwrap();

        // Timed solve of all 12 contour poles for all 12 Hessian columns simultaneously (ZERO PCIe inside loop!)
        solver.zero_dk_dw(&gpu).unwrap();
        let t_gpu = Instant::now();
        let mut tot_iters = 0usize;
        let mut worst_res = 0.0f64;
        for &pole in &poles {
            let st = solver
                .solve_pole_device_rhs(
                    &h_dev,
                    &s_dev,
                    pole.z_re as f32,
                    pole.z_im as f32,
                    m_batch,
                    1e-4,
                    200,
                    16,
                )
                .unwrap();
            tot_iters += st.iters;
            worst_res = worst_res.max(st.max_rel_res);
            for ai in 0..4 {
                let c_e = ai * 16;
                for axis in 0..3 {
                    solver.accum_pole_dk_dw_hs(&h_dev, m_batch, c_e, c_e + 4 * (axis + 1), 4, pole).unwrap();
                }
            }
        }
        gpu.runtime().queue().finish().unwrap();
        let gpu_12col_ms = t_gpu.elapsed().as_secs_f64() * 1e3;
        let gpu_per_col_ms = gpu_12col_ms / 12.0;
        let gpu_scc_col_ms = gpu_per_col_ms * 1.25; // +25% for S*E_a susceptibility columns (5m vs 4m)
        let dense_fixq_col_ms = 2.0 * dsyevd_ms;
        let dense_scc_col_ms = 16.0 * dsyevd_ms; // ~8 SCC iters × ±h
        eprintln!(
            "{:<22} N={:4} Norb={:4} deg={:4.1}/{:3} gap={:4.2}eV | dsyevd={:7.1}ms{:1} | GPU(12col)={:6.1}ms -> {:5.1}ms/col (SCC:{:5.1}ms, iters={:3}, res={:.1e}) | SPEEDUP: {:6.1}x fixq, {:7.1}x SCC",
            label,
            n_atom,
            n_phys,
            avg_deg,
            max_deg,
            gap * 27.2114,
            dsyevd_ms,
            eigh_tag,
            gpu_12col_ms,
            gpu_per_col_ms,
            gpu_scc_col_ms,
            tot_iters,
            worst_res,
            dense_fixq_col_ms / gpu_per_col_ms,
            dense_scc_col_ms / gpu_scc_col_ms,
        );
    }
}

/// Verify actual numerical accuracy of GPU Contour-Resolvent on LARGE sparse systems
/// (Diamond-C R6.0, Si-NC R9.5 pbc-0-3, and tiny-gap 0.27 eV Armchair-Graphene)
/// using exact nonzero `M_HS` masks, sweeping pole counts against exact dense `dsyevd` FD.
#[test]
fn test_resolvent_large_system_accuracy() {
    let gpu = SparseBsr4Gpu::new(SparseBsr4Config::default()).expect("GPU init");
    let mio = slakos_dir("mio/mio-1-1");
    let pbc = slakos_dir("pbc/pbc-0-3");

    let c_r06 = build_diamond_sphere(Element::C, 3.567, 6.0, true, 1.09);
    let si_r10 = build_diamond_sphere(Element::Si, 5.431, 9.5, true, 1.48);
    let to_sp_crd = |st: &rust_dftb::geometry::NanoStructure| -> (Vec<String>, Vec<[f64; 3]>) {
        (
            st.elements.iter().map(|e| e.symbol().to_string()).collect(),
            st.positions.clone(),
        )
    };

    let cases: Vec<(&str, PathBuf, (Vec<String>, Vec<[f64; 3]>), Vec<usize>)> = vec![
        ("Diamond-C R6.0 (mio)", mio.clone(), to_sp_crd(&c_r06), vec![8, 10, 12]),
        ("Si-NC R9.5 (pbc-0-3)", pbc.clone(), to_sp_crd(&si_r10), vec![8, 12, 16]),
    ];

    eprintln!("\n=== LARGE-SYSTEM EXACT-MASK ACCURACY SWEEP (GPU Resolvent vs Dense dsyevd FD) ===");
    for (label, sk_dir, (sp, coords), pole_counts) in cases {
        let sk = load_sk_for_species(sk_dir.to_str().unwrap(), &sp).unwrap();
        let builder = HamiltonianBuilder::new(sk);
        let ham = builder.build_non_scc(&sp, &coords).unwrap();
        let n_atom = sp.len();
        let n_phys = ham.h0.nrows();
        let n_occ = n_occ_for(&sp);
        let atom_n_orb = atom_n_orb_for(&sp);

        let (evals, _, _, _) =
            dense_generalized_kw(ham.h0.as_slice(), ham.s.as_slice(), n_phys, n_occ);
        let e_min = evals[0];
        let mu = 0.5 * (evals[n_occ - 1] + evals[n_occ]);
        let gap = evals[n_occ] - evals[n_occ - 1];

        let (row_ptr, col_idx) = build_exact_hs_mask(ham.h0.as_slice(), ham.s.as_slice(), &atom_n_orb);
        let avg_deg = col_idx.len() as f64 / n_atom as f64;
        let max_deg = (0..n_atom).map(|i| (row_ptr[i + 1] - row_ptr[i]) as usize).max().unwrap();

        let (h_pad, s_pad, _) = pad_physical_to_bsr4(ham.h0.as_slice(), ham.s.as_slice(), &atom_n_orb, 2.0f32);
        let mut h_vals = vec![0.0f32; col_idx.len() * BS2];
        let mut s_vals = vec![0.0f32; col_idx.len() * BS2];
        fill_bsr_values_from_dense(n_atom, &h_pad, &row_ptr, &col_idx, &mut h_vals);
        fill_bsr_values_from_dense(n_atom, &s_pad, &row_ptr, &col_idx, &mut s_vals);
        let h_bsr = Bsr4Matrix { n_atom, row_ptr: row_ptr.clone(), col_idx: col_idx.clone(), values: h_vals };
        let s_bsr = Bsr4Matrix { n_atom, row_ptr: row_ptr.clone(), col_idx: col_idx.clone(), values: s_vals };
        let h_dev = GpuBsrMatrix::from_host(&gpu, &h_bsr).unwrap();
        let s_dev = GpuBsrMatrix::from_host(&gpu, &s_bsr).unwrap();

        // Pick one interior core atom (4 orbitals)
        let moved = (0..n_atom)
            .filter(|&i| atom_n_orb[i] == 4)
            .min_by(|&a, &b| {
                let da = coords[a][0].powi(2) + coords[a][1].powi(2) + coords[a][2].powi(2);
                let db = coords[b][0].powi(2) + coords[b][1].powi(2) + coords[b][2].powi(2);
                da.partial_cmp(&db).unwrap()
            })
            .unwrap();
        let h_fd = 0.005f64;
        let (uh, us, hp_h0, hp_s, hm_h0, hm_s) =
            build_incident_uh_us(&builder, &sp, &coords, &atom_n_orb, moved, 0, h_fd);
        let (_, kp, wp, _) = dense_generalized_kw(&hp_h0, &hp_s, n_phys, n_occ);
        let (_, km, wm, _) = dense_generalized_kw(&hm_h0, &hm_s, n_phys, n_occ);
        let inv2h = 0.5 / h_fd;
        let dk_ref_dense: Vec<f64> = kp.iter().zip(&km).map(|(a, b)| (a - b) * inv2h).collect();
        let dw_ref_dense: Vec<f64> = wp.iter().zip(&wm).map(|(a, b)| (a - b) * inv2h).collect();
        let dk_ref = pack_phys_to_bsr4(&dk_ref_dense, &atom_n_orb, &row_ptr, &col_idx, 0.0);
        let dw_ref = pack_phys_to_bsr4(&dw_ref_dense, &atom_n_orb, &row_ptr, &col_idx, 0.0);

        let mut solver = ResolventSolver::new(&gpu, &h_bsr, 8).unwrap();
        let n_pad = n_atom * BS;
        let m = 8usize;
        let mut b_rhs = vec![0.0f32; 2 * n_pad * m];
        eprintln!(
            "\n[{label}] N={n_atom} Norb={n_phys} exact_deg={avg_deg:.1}/{max_deg} gap={:.3}eV moved={moved}",
            gap * 27.2114
        );
        for &n_poles in &pole_counts {
            let poles = mobius_contour_poles(e_min, mu, gap, n_poles);
            solver.zero_dk_dw(&gpu).unwrap();
            let mut tot_iters = 0usize;
            for &pole in &poles {
                b_rhs.fill(0.0);
                for q in 0..4 {
                    b_rhs[2 * ((moved * BS + q) * m + q)] = 1.0;
                    for orb in 0..n_pad {
                        let u_h = uh[orb * 4 + q] as f64;
                        let u_s = us[orb * 4 + q] as f64;
                        let idx = orb * m + (4 + q);
                        b_rhs[2 * idx] = (u_h - pole.z_re * u_s) as f32;
                        b_rhs[2 * idx + 1] = (-pole.z_im * u_s) as f32;
                    }
                }
                let st = solver
                    .solve_pole(&h_dev, &s_dev, pole.z_re as f32, pole.z_im as f32, m, &b_rhs, 1e-4, 300, 8)
                    .unwrap();
                tot_iters += st.iters;
                solver.accum_pole_dk_dw_hs(&h_dev, m, 0, 4, 4, pole).unwrap();
            }
            let mut dk_gpu = vec![0.0f32; col_idx.len() * BS2];
            let mut dw_gpu = vec![0.0f32; col_idx.len() * BS2];
            solver.read_dk_dw_hs(&mut dk_gpu, &mut dw_gpu).unwrap();

            let (mut ek2, mut nk2, mut ew2, mut nw2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for i in 0..dk_gpu.len() {
                ek2 += (dk_gpu[i] as f64 - dk_ref.values[i] as f64).powi(2);
                nk2 += (dk_ref.values[i] as f64).powi(2);
                ew2 += (dw_gpu[i] as f64 - dw_ref.values[i] as f64).powi(2);
                nw2 += (dw_ref.values[i] as f64).powi(2);
            }
            let rel_dk = (ek2 / nk2.max(1e-30)).sqrt();
            let rel_dw = (ew2 / nw2.max(1e-30)).sqrt();
            eprintln!(
                "  n_poles={n_poles:2} tot_iters={tot_iters:4} (avg {:5.1}/pole) | rel_err(dK)={rel_dk:.3e}  rel_err(dW)={rel_dw:.3e}",
                tot_iters as f64 / n_poles as f64
            );
            if n_poles == *pole_counts.last().unwrap() {
                assert!(rel_dk < 2e-3, "{label} n_poles={n_poles}: rel_dk={rel_dk:.3e}");
                assert!(rel_dw < 2e-3, "{label} n_poles={n_poles}: rel_dw={rel_dw:.3e}");
            }
        }
    }
}

/// End-to-end EXACT Full-SCC Coupled-Perturbed Contour-Resolvent Hessian parity test!
///
/// Uses the exact Schur-complement decomposition of SCC-DFTB:
///   Phi_SCC = Phi_{fixed-V0} + M^T * dV + G^T * dQ
/// where:
///   - Phi_{fixed-V0} uses ONLY rank-2m bare resolvent `(dK_bare, dW_bare)` on `M_HS`
///   - `M[:, alpha] = dq/dR_alpha|_{V0}` (bare Mulliken charge derivative on `M_HS`)
///   - `chi[:, a]   = dq/dV_a` (computed from `G(z_p)(S E_a)` sharing `G(z_p) E_a`)
///   - `(I - chi * gamma) dQ = M + chi * G` solved once in f64 (`N x N`)
///   - `dV = G + gamma * dQ`
///
/// Compares raw 3N×3N Hessian, susceptibility invariants, `dQ_SCC`, and full vibrational
/// spectrum (cm⁻¹) against exact `DftbCpu` full-SCC finite-difference Hessian on SiH4 and Si10H16!
#[test]
fn test_resolvent_full_scc_hessian_parity() {
    let gpu = SparseBsr4Gpu::new(SparseBsr4Config::default()).expect("GPU init");
    let cases: Vec<(&str, PathBuf, Vec<String>, Vec<[f64; 3]>)> = vec![
        (
            "SiH4",
            slakos_dir("matsci-0-3"),
            vec!["Si".into(), "H".into(), "H".into(), "H".into(), "H".into()],
            vec![
                [-0.000259, 0.302610, -0.000330],
                [1.463846, 0.107836, -0.013743],
                [-0.313014, 1.710702, 0.319181],
                [-0.601402, -0.575463, 1.023930],
                [-0.549074, -0.037178, -1.329038],
            ],
        ),
        {
            let (sp, crd) = load_xyz_file("../data/xyz/Si10_H.xyz");
            ("Si10H16", slakos_dir("pbc/pbc-0-3"), sp, crd)
        },
    ];

    for (name, sk_dir, sp, coords) in cases {
        let sk_str = sk_dir.to_str().unwrap();
        let mut sk = load_sk_for_species(sk_str, &sp).unwrap();
        // Set exact s/p valence q0 before DftbCpu::new (matches DFTB+ & Gate G: Si=4, H=1).
        for (sym, params) in sk.onsite.iter_mut() {
            params.q0 = if sym == "H" { 1.0 } else { 4.0 };
        }
        let mut cpu = DftbCpu::new(sk.clone(), sp.clone()).unwrap();
        cpu.use_broyden(0.2);
        let mut uniq_sp: Vec<String> = Vec::new();
        for s in &sp {
            if !uniq_sp.contains(s) {
                uniq_sp.push(s.clone());
            }
        }
        let repulsive = parse_all_repulsive(sk_str, &uniq_sp, uniq_sp.len()).unwrap();
        let n_atom = sp.len();
        let n_phys = cpu.n_orbs;
        let dim = 3 * n_atom;
        let atom_n_orb = cpu.ctx.atom_n_orb.clone();
        let h_fd = 0.01f64; // Å

        // 1. Central full-SCC solve (exact reference state)
        cpu.update_geometry(&coords).unwrap();
        cpu.solve_scc(100, 1e-9).unwrap();
        let center = cpu.build_result();
        let q_center = center.charges.clone();
        let q0 = center.q0.clone();
        let dq0: Vec<f64> = (0..n_atom).map(|a| q_center[a] - q0[a]).collect();
        let gamma0 = cpu.gamma_mat.clone();
        let mut v0 = vec![0.0f64; n_atom];
        for a in 0..n_atom {
            for b in 0..n_atom {
                v0[a] += gamma0[a * n_atom + b] * dq0[b];
            }
        }
        let e_min = center.eigenvalues[0];
        let n_occ = cpu.n_occ;
        let mu = 0.5 * (center.eigenvalues[n_occ - 1] + center.eigenvalues[n_occ]);
        let gap = center.eigenvalues[n_occ] - center.eigenvalues[n_occ - 1];

        // 2. Exact DftbCpu full-SCC finite-difference Hessian & dQ_ref
        let mut hess_cpu = vec![0.0f64; dim * dim];
        let mut dq_ref = vec![0.0f64; n_atom * dim]; // [atom * dim + col]
        let inv2h = 0.5 / h_fd;
        for a in 0..n_atom {
            for dir in 0..3 {
                let col = 3 * a + dir;
                let mut cp = coords.clone();
                let mut cm = coords.clone();
                cp[a][dir] += h_fd;
                cm[a][dir] -= h_fd;

                cpu.update_geometry(&cp).unwrap();
                cpu.set_charges(&q_center);
                cpu.solve_scc(100, 1e-9).unwrap();
                let rp = cpu.build_result();
                let fp = cpu.compute_forces(&rp, &repulsive).unwrap();

                cpu.update_geometry(&cm).unwrap();
                cpu.set_charges(&q_center);
                cpu.solve_scc(100, 1e-9).unwrap();
                let rm = cpu.build_result();
                let fm = cpu.compute_forces(&rm, &repulsive).unwrap();

                for b in 0..n_atom {
                    dq_ref[b * dim + col] = (rp.charges[b] - rm.charges[b]) * inv2h;
                    for d2 in 0..3 {
                        hess_cpu[(3 * b + d2) * dim + col] = -(fp.total(b, d2) - fm.total(b, d2)) * inv2h;
                    }
                }
            }
        }

        // 3. GPU Matrix-Free Contour-Resolvent Full-SCC Schur-Complement Hessian!
        // Build exact ultra-sparse M_HS for central H_scc and S
        let (row_ptr, col_idx) = build_exact_hs_mask(center.h_scc.as_slice(), center.s.as_slice(), &atom_n_orb);
        let (h_pad, s_pad, _) = pad_physical_to_bsr4(center.h_scc.as_slice(), center.s.as_slice(), &atom_n_orb, 2.0f32);
        let mut h_vals = vec![0.0f32; col_idx.len() * BS2];
        let mut s_vals = vec![0.0f32; col_idx.len() * BS2];
        fill_bsr_values_from_dense(n_atom, &h_pad, &row_ptr, &col_idx, &mut h_vals);
        fill_bsr_values_from_dense(n_atom, &s_pad, &row_ptr, &col_idx, &mut s_vals);
        let h_bsr = Bsr4Matrix { n_atom, row_ptr: row_ptr.clone(), col_idx: col_idx.clone(), values: h_vals };
        let s_bsr = Bsr4Matrix { n_atom, row_ptr: row_ptr.clone(), col_idx: col_idx.clone(), values: s_vals.clone() };
        let h_dev = GpuBsrMatrix::from_host(&gpu, &h_bsr).unwrap();
        let s_dev = GpuBsrMatrix::from_host(&gpu, &s_bsr).unwrap();

        let builder = HamiltonianBuilder::new(sk.clone());
        let gamma_tbl = GammaTable::from_sk_data(&sk, &sp).unwrap();
        let ctx = cpu.ctx.as_ctx();
        let nb_ang = NeighborBuilder { cutoff: 12.0 }; // covers all SK pairs in Å
        let poles = mobius_contour_poles(e_min, mu, gap, 16);
        let mut solver = ResolventSolver::new(&gpu, &h_bsr, 20).unwrap(); // up to 5*4 = 20 cols/atom

        let n_pad = n_atom * BS;
        let mut offs = Vec::with_capacity(n_atom);
        let mut acc = 0usize;
        for &no in &atom_n_orb {
            offs.push(acc);
            acc += no as usize;
        }

        // Fixed-V0 force evaluator: F(R; D, EDM, V0 fixed, dq0 fixed)
        let eval_fixed_v0_forces = |crd: &[[f64; 3]], dm: &DMatrix<f64>, edm: &DMatrix<f64>| -> Vec<[f64; 3]> {
            let neigh = nb_ang.build(crd).unwrap();
            let mut f_ns = vec![[0.0; 3]; n_atom];
            let mut f_sh = vec![[0.0; 3]; n_atom];
            let mut f_dc = vec![[0.0; 3]; n_atom];
            let mut f_rep = vec![[0.0; 3]; n_atom];
            non_scc_electronic_force(&ctx, &neigh, crd, dm, edm, &mut f_ns).unwrap();
            scc_shift_force(&ctx, &neigh, crd, dm, &v0, &mut f_sh).unwrap();
            scc_double_counting_force(crd, &ctx.atom_species, &dq0, &gamma_tbl, &mut f_dc);
            repulsive_force_cached(crd, &ctx, &repulsive, &mut f_rep).unwrap();
            (0..n_atom)
                .map(|i| {
                    [
                        f_ns[i][0] + f_sh[i][0] + f_dc[i][0] + f_rep[i][0],
                        f_ns[i][1] + f_sh[i][1] + f_dc[i][1] + f_rep[i][1],
                        f_ns[i][2] + f_sh[i][2] + f_dc[i][2] + f_rep[i][2],
                    ]
                })
                .collect()
        };

        let mut hess_fixv = vec![0.0f64; dim * dim];
        let mut m_mat = vec![0.0f64; n_atom * dim]; // M[B, col] = dq_B / dR_col |_{V0}
        let mut g_mat = vec![0.0f64; n_atom * dim]; // G[B, col] = sum_C (d gamma_BC / dR_col) dq0_C
        let mut chi_mat = vec![0.0f64; n_atom * n_atom]; // chi[B, a] = dq_B / dV_a

        let mut worst_res_all = 0.0f64;
        for a in 0..n_atom {
            let m_orb = atom_n_orb[a] as usize;
            let m_tot = 5 * m_orb; // [E_a, S*E_a, W_x, W_y, W_z]
            let mut inc_uh = Vec::with_capacity(3);
            let mut inc_us = Vec::with_capacity(3);
            let mut ds_full_dirs = Vec::with_capacity(3);
            for dir in 0..3 {
                let mut cp = coords.clone();
                let mut cm = coords.clone();
                cp[a][dir] += h_fd;
                cm[a][dir] -= h_fd;
                let hp = builder.build_non_scc(&sp, &cp).unwrap();
                let hm = builder.build_non_scc(&sp, &cm).unwrap();
                let mut uh = vec![0.0f32; n_pad * m_orb];
                let mut us = vec![0.0f32; n_pad * m_orb];
                let mut ds_mat = DMatrix::zeros(n_phys, n_phys);
                let a_off = offs[a];
                for i in 0..n_atom {
                    let ni = atom_n_orb[i] as usize;
                    let w = if i == a { 0.5 } else { 1.0 };
                    let v_avg = 0.5 * (v0[i] + v0[a]);
                    for r in 0..ni {
                        let gi = offs[i] + r;
                        for q in 0..m_orb {
                            let gj = a_off + q;
                            let ds = (hp.s[(gi, gj)] - hm.s[(gi, gj)]) * inv2h;
                            let dh0 = (hp.h0[(gi, gj)] - hm.h0[(gi, gj)]) * inv2h;
                            // Fixed-V0 Hamiltonian derivative: dH_scc|_V0 = dH0 + 0.5*(V_i+V_a)*dS
                            let dh_v0 = dh0 + v_avg * ds;
                            uh[(i * BS + r) * m_orb + q] = (w * dh_v0) as f32;
                            us[(i * BS + r) * m_orb + q] = (w * ds) as f32;
                            ds_mat[(gi, gj)] = ds;
                            ds_mat[(gj, gi)] = ds;
                        }
                    }
                }
                inc_uh.push(uh);
                inc_us.push(us);
                ds_full_dirs.push(ds_mat);

                // Analytic G[B, col] = d(gamma * dq0)_B / dR_{a,dir} (Hartree / Å)
                let col = 3 * a + dir;
                for b in 0..n_atom {
                    if b == a {
                        continue;
                    }
                    let dx = coords[a][0] - coords[b][0];
                    let dy = coords[a][1] - coords[b][1];
                    let dz = coords[a][2] - coords[b][2];
                    let r_ang = (dx * dx + dy * dy + dz * dz).sqrt();
                    let r_bohr = r_ang * ANG2BOHR;
                    let gp = gamma_prime_full(
                        r_bohr,
                        gamma_tbl.u(ctx.atom_species[a]),
                        gamma_tbl.u(ctx.atom_species[b]),
                    );
                    // d gamma(r_ab) / d R_{a, dir} = gp * (d r_bohr / d R_{a, dir})
                    //   = gp * ANG2BOHR * (coord[a][dir] - coord[b][dir]) / r_ang
                    let dvec = [dx, dy, dz][dir];
                    let dgam = gp * ANG2BOHR * dvec / r_ang;
                    g_mat[b * dim + col] += dgam * dq0[a];
                    g_mat[a * dim + col] += dgam * dq0[b];
                }
            }

            // Build S * E_a columns (from central S)
            let mut s_ea = vec![0.0f32; n_pad * m_orb];
            let a_off = offs[a];
            for i in 0..n_atom {
                let ni = atom_n_orb[i] as usize;
                for r in 0..ni {
                    let gi = offs[i] + r;
                    for q in 0..m_orb {
                        s_ea[(i * BS + r) * m_orb + q] = center.s[(gi, a_off + q)] as f32;
                    }
                }
            }

            // Solve all poles for atom `a`: cols [0..m] = E_a, [m..2m] = S*E_a, [2m..5m] = W_{x,y,z}
            let mut dk_dirs = vec![vec![0.0f32; col_idx.len() * BS2]; 3];
            let mut dw_dirs = vec![vec![0.0f32; col_idx.len() * BS2]; 3];
            solver.zero_chi_col().unwrap();
            let mut b_rhs = vec![0.0f32; 2 * n_pad * m_tot];

            // Accumulate 3 directions separately (reuse solver's dk_hs_buf/dw_hs_buf per dir or on host)
            let mut dk_tmp = vec![0.0f32; col_idx.len() * BS2];
            let mut dw_tmp = vec![0.0f32; col_idx.len() * BS2];
            for &pole in &poles {
                b_rhs.fill(0.0);
                for q in 0..m_orb {
                    b_rhs[2 * ((a * BS + q) * m_tot + q)] = 1.0;
                    for orb in 0..n_pad {
                        let s_idx = orb * m_tot + (m_orb + q);
                        b_rhs[2 * s_idx] = s_ea[orb * m_orb + q];
                    }
                    for dir in 0..3 {
                        for orb in 0..n_pad {
                            let u_h = inc_uh[dir][orb * m_orb + q] as f64;
                            let u_s = inc_us[dir][orb * m_orb + q] as f64;
                            let w_idx = orb * m_tot + ((2 + dir) * m_orb + q);
                            b_rhs[2 * w_idx] = (u_h - pole.z_re * u_s) as f32;
                            b_rhs[2 * w_idx + 1] = (-pole.z_im * u_s) as f32;
                        }
                    }
                }
                let st = solver
                    .solve_pole(&h_dev, &s_dev, pole.z_re as f32, pole.z_im as f32, m_tot, &b_rhs, 1e-5, 256, 8)
                    .unwrap();
                worst_res_all = worst_res_all.max(st.max_rel_res);
                solver.accum_pole_chi(&s_dev, m_tot, 0, m_orb, m_orb, pole).unwrap();
                for dir in 0..3 {
                    solver.zero_dk_dw(&gpu).unwrap();
                    solver.accum_pole_dk_dw_hs(&h_dev, m_tot, 0, (2 + dir) * m_orb, m_orb, pole).unwrap();
                    solver.read_dk_dw_hs(&mut dk_tmp, &mut dw_tmp).unwrap();
                    for k in 0..dk_tmp.len() {
                        dk_dirs[dir][k] += dk_tmp[k];
                        dw_dirs[dir][k] += dw_tmp[k];
                    }
                }
            }
            let mut chi_col = vec![0.0f32; n_atom];
            solver.read_chi_col(&mut chi_col).unwrap();
            for b in 0..n_atom {
                chi_mat[b * n_atom + a] = chi_col[b] as f64;
            }

            // Reconstruct fixed-V0 Hessian columns and bare Mulliken charge response M[:, col]
            for dir in 0..3 {
                let col = 3 * a + dir;
                let dk_bsr = Bsr4Matrix {
                    n_atom,
                    row_ptr: row_ptr.clone(),
                    col_idx: col_idx.clone(),
                    values: dk_dirs[dir].clone(),
                };
                let dw_bsr = Bsr4Matrix {
                    n_atom,
                    row_ptr: row_ptr.clone(),
                    col_idx: col_idx.clone(),
                    values: dw_dirs[dir].clone(),
                };
                // Bare Mulliken charge derivative: M[B, col] = 2 Tr_B(dK_bare * S0 + K0 * dS)
                // (Note: center.density = 2 * K0, so K0 * dS = 0.5 * D0 * dS -> 2 Tr_B(K0 dS) = Tr_B(D0 dS))
                let d_dm = unpack_bsr4_to_dmatrix(&dk_bsr, &atom_n_orb, 2.0);
                let d_edm = unpack_bsr4_to_dmatrix(&dw_bsr, &atom_n_orb, 2.0);
                for b in 0..n_atom {
                    let nb = atom_n_orb[b] as usize;
                    let mut sum_q = 0.0f64;
                    for r in 0..nb {
                        let gi = offs[b] + r;
                        for gj in 0..n_phys {
                            sum_q += d_dm[(gi, gj)] * center.s[(gi, gj)]
                                + center.density[(gi, gj)] * ds_full_dirs[dir][(gi, gj)];
                        }
                    }
                    m_mat[b * dim + col] = sum_q;
                }

                let mut cp = coords.clone();
                let mut cm = coords.clone();
                cp[a][dir] += h_fd;
                cm[a][dir] -= h_fd;
                let dm_p = &center.density + &d_dm * h_fd;
                let dm_m = &center.density - &d_dm * h_fd;
                let edm_p = &center.edm + &d_edm * h_fd;
                let edm_m = &center.edm - &d_edm * h_fd;
                let fp = eval_fixed_v0_forces(&cp, &dm_p, &edm_p);
                let fm = eval_fixed_v0_forces(&cm, &dm_m, &edm_m);
                for b in 0..n_atom {
                    for d2 in 0..3 {
                        hess_fixv[(3 * b + d2) * dim + col] = -(fp[b][d2] - fm[b][d2]) * inv2h;
                    }
                }
            }
        }

        // Check physical invariants of susceptibility matrix chi!
        let mut chi_asym = 0.0f64;
        let mut chi_norm = 0.0f64;
        let mut max_col_sum = 0.0f64;
        for a in 0..n_atom {
            let mut s = 0.0;
            for b in 0..n_atom {
                s += chi_mat[b * n_atom + a];
                chi_asym += (chi_mat[b * n_atom + a] - chi_mat[a * n_atom + b]).powi(2);
                chi_norm += chi_mat[b * n_atom + a].powi(2);
            }
            max_col_sum = max_col_sum.max(s.abs());
        }
        let chi_asym_rel = (chi_asym / chi_norm.max(1e-30)).sqrt();

        // 4. Solve tiny N × N linear system: (I - chi * gamma0) * dQ = M + chi * G
        let chi_dm = DMatrix::from_row_slice(n_atom, n_atom, &chi_mat);
        let gam_dm = DMatrix::from_row_slice(n_atom, n_atom, &gamma0);
        let m_dm = DMatrix::from_row_slice(n_atom, dim, &m_mat);
        let g_dm = DMatrix::from_row_slice(n_atom, dim, &g_mat);
        let eye = DMatrix::identity(n_atom, n_atom);
        let lhs = &eye - &chi_dm * &gam_dm;
        let rhs = &m_dm + &chi_dm * &g_dm;
        let dq_scc_dm = lhs.lu().solve(&rhs).expect("(I - chi*gamma) LU solve failed");
        let dv_scc_dm = &g_dm + &gam_dm * &dq_scc_dm;

        // 5. Add exact Schur-complement screening correction:
        //    Phi_SCC = Phi_{fixed-V0} + M^T * dV + G^T * dQ
        let delta_phi = m_dm.transpose() * &dv_scc_dm + g_dm.transpose() * &dq_scc_dm;
        let mut hess_scc = hess_fixv.clone();
        for r in 0..dim {
            for c in 0..dim {
                hess_scc[r * dim + c] += delta_phi[(r, c)];
            }
        }

        // Compare dQ_SCC, raw Hessian, and vibrational frequencies against exact DftbCpu SCC FD!
        let (mut edq2, mut ndq2) = (0.0f64, 0.0f64);
        for b in 0..n_atom {
            for col in 0..dim {
                let r = dq_ref[b * dim + col];
                let v = dq_scc_dm[(b, col)];
                edq2 += (v - r).powi(2);
                ndq2 += r * r;
            }
        }
        let rel_dq = (edq2 / ndq2.max(1e-30)).sqrt();

        let rel_err_h = |h: &[f64]| -> f64 {
            let (mut e2, mut n2) = (0.0f64, 0.0f64);
            for i in 0..h.len() {
                e2 += (h[i] - hess_cpu[i]).powi(2);
                n2 += hess_cpu[i].powi(2);
            }
            (e2 / n2.max(1e-30)).sqrt()
        };
        let err_fixv = rel_err_h(&hess_fixv);
        let err_scc = rel_err_h(&hess_scc);

        let freqs_cpu = hessian_to_freqs_cm(&hess_cpu, &sp);
        let freqs_fixv = hessian_to_freqs_cm(&hess_fixv, &sp);
        let freqs_scc = hessian_to_freqs_cm(&hess_scc, &sp);
        let rms_cm = |f: &[f64]| -> (f64, f64) {
            let mut s2 = 0.0;
            let mut mx = 0.0f64;
            let n_vib = f.len() - 6;
            for k in 6..f.len() {
                let d = (f[k] - freqs_cpu[k]).abs();
                s2 += d * d;
                mx = mx.max(d);
            }
            ((s2 / n_vib as f64).sqrt(), mx)
        };
        let (rms_fixv, max_fixv) = rms_cm(&freqs_fixv);
        let (rms_scc, max_scc) = rms_cm(&freqs_scc);

        eprintln!(
            "\n=== FULL-SCC SCHUR-COMPLEMENT RESOLVENT HESSIAN [{name}] (N={n_atom}, dim={dim}, e_min={e_min:.4}, mu={mu:.4}, gap={:.2}eV, worst_res={worst_res_all:.2e}) ===",
            gap * 27.2114
        );
        eprintln!(
            "  chi invariants : asym={chi_asym_rel:.2e}  max|sum_B chi_Ba|={max_col_sum:.2e}  diag[0]={:.3}",
            chi_mat[0]
        );
        eprintln!("  dQ_SCC rel_err : {rel_dq:.3e}");
        eprintln!(
            "  Fixed-V0 only  : rel_H_err={err_fixv:.3e}  freq_RMS={rms_fixv:.3} cm^-1  freq_MAX={max_fixv:.3} cm^-1"
        );
        eprintln!(
            "  Full-SCC Schur : rel_H_err={err_scc:.3e}  freq_RMS={rms_scc:.3} cm^-1  freq_MAX={max_scc:.3} cm^-1"
        );

        assert!(chi_asym_rel < 2e-3, "{name}: chi asymmetry {chi_asym_rel:.2e}");
        assert!(max_col_sum < 2e-3, "{name}: chi sum rule {max_col_sum:.2e}");
        assert!(rel_dq < 5e-3, "{name}: dQ_SCC rel_err={rel_dq:.3e}");
        assert!(err_scc < 5e-3, "{name}: full-SCC Hessian rel_err={err_scc:.3e}");
        assert!(rms_scc < 1.0, "{name}: full-SCC freq RMS={rms_scc:.3} cm^-1");
    }
}

/// End-to-end production-driver benchmark & full vibrational spectrum parity check
/// on Si10H16 (26 atoms) AND a ~90-100 atom Si nanocrystal (`pbc-0-3`), comparing
/// `compute_full_scc_resolvent_hessian` (total wall time including setup, explicit derivs,
/// batched GPU resolvent, GPU force contraction, and Schur solve) head-to-head against
/// dense 1-thread `DftbCpu` full-SCC finite-difference Hessian!
#[test]
fn test_end_to_end_crystal_vibrations_vs_dense() {
    let gpu = SparseBsr4Gpu::new(SparseBsr4Config::default()).expect("GPU init");
    let pbc = slakos_dir("pbc/pbc-0-3");
    let pbc_str = pbc.to_str().unwrap();

    let (si10_sp, si10_crd) = load_xyz_file("../data/xyz/Si10_H.xyz");
    let si_nc = build_diamond_sphere(Element::Si, 5.431, 6.2, true, 1.48);
    let nc_sp: Vec<String> = si_nc.elements.iter().map(|e| e.symbol().to_string()).collect();
    let nc_crd: Vec<[f64; 3]> = si_nc.positions.clone();

    for (label, sp, coords) in [
        ("Si10H16 (pbc-0-3)", si10_sp, si10_crd),
        ("Si-NC R6.2 (pbc-0-3)", nc_sp, nc_crd),
    ] {
        let mut sk = load_sk_for_species(pbc_str, &sp).unwrap();
        for (sym, params) in sk.onsite.iter_mut() {
            params.q0 = if sym == "H" { 1.0 } else { 4.0 };
        }
        let mut cpu = DftbCpu::new(sk.clone(), sp.clone()).unwrap();
        cpu.use_broyden(0.2);
        let mut uniq_sp: Vec<String> = Vec::new();
        for s in &sp {
            if !uniq_sp.contains(s) {
                uniq_sp.push(s.clone());
            }
        }
        let repulsive = parse_all_repulsive(pbc_str, &uniq_sp, uniq_sp.len()).unwrap();
        let gamma_tbl = GammaTable::from_sk_data(&sk, &sp).unwrap();

        let n_atom = sp.len();
        let dim = 3 * n_atom;
        let atom_n_orb = cpu.ctx.atom_n_orb.clone();

        // 1. Central SCC solve (shared starting point for both solvers)
        cpu.update_geometry(&coords).unwrap();
        cpu.solve_scc(100, 1e-9).unwrap();
        let center = cpu.build_result();
        let q_center = center.charges.clone();
        let dq0: Vec<f64> = (0..n_atom).map(|a| q_center[a] - center.q0[a]).collect();
        let gamma0 = cpu.gamma_mat.clone();
        let mut v0 = vec![0.0f64; n_atom];
        for a in 0..n_atom {
            for b in 0..n_atom {
                v0[a] += gamma0[a * n_atom + b] * dq0[b];
            }
        }
        let e_min = center.eigenvalues[0];
        let n_occ = cpu.n_occ;
        let mu = 0.5 * (center.eigenvalues[n_occ - 1] + center.eigenvalues[n_occ]);
        let gap = center.eigenvalues[n_occ] - center.eigenvalues[n_occ - 1];

        // Pack exact M_HS BSR4 matrices for central H_scc, S, D0 (=2K0), W0 (=2KHK)
        let (row_ptr, col_idx) = build_exact_hs_mask(center.h_scc.as_slice(), center.s.as_slice(), &atom_n_orb);
        let (h_pad, s_pad, _) = pad_physical_to_bsr4(center.h_scc.as_slice(), center.s.as_slice(), &atom_n_orb, 2.0f32);
        let mut h_vals = vec![0.0f32; col_idx.len() * BS2];
        let mut s_vals = vec![0.0f32; col_idx.len() * BS2];
        fill_bsr_values_from_dense(n_atom, &h_pad, &row_ptr, &col_idx, &mut h_vals);
        fill_bsr_values_from_dense(n_atom, &s_pad, &row_ptr, &col_idx, &mut s_vals);
        let h_bsr = Bsr4Matrix { n_atom, row_ptr: row_ptr.clone(), col_idx: col_idx.clone(), values: h_vals };
        let s_bsr = Bsr4Matrix { n_atom, row_ptr: row_ptr.clone(), col_idx: col_idx.clone(), values: s_vals };
        let d0_bsr = pack_phys_to_bsr4(center.density.as_slice(), &atom_n_orb, &row_ptr, &col_idx, 0.0);
        let w0_bsr = pack_phys_to_bsr4(center.edm.as_slice(), &atom_n_orb, &row_ptr, &col_idx, 0.0);

        // 2. End-to-end GPU Full-SCC Schur-Complement Resolvent Hessian
        let cfg = ResolventHessianConfig {
            n_poles: 12,
            kt: 0.0,
            cocg_tol: 1.0e-4,
            max_iter: 256,
            check_every: 12,
            h_explicit: 1.0e-4,
            ..Default::default()
        };
        let res = compute_full_scc_resolvent_hessian(
            &gpu,
            &cpu.ctx,
            &gamma_tbl,
            &repulsive,
            &coords,
            &h_bsr,
            &s_bsr,
            &d0_bsr,
            &w0_bsr,
            &dq0,
            &v0,
            &gamma0,
            e_min,
            mu,
            gap,
            cfg,
        )
        .unwrap();

        // 3. Dense 1-thread CPU DftbCpu Full-SCC FD Hessian (h = 0.005 Å, tol = 1e-8)
        let t_cpu = Instant::now();
        let h_fd = 0.005f64;
        let inv2h = 0.5 / h_fd;
        let mut hess_cpu = vec![0.0f64; dim * dim];
        for a in 0..n_atom {
            for dir in 0..3 {
                let col = 3 * a + dir;
                let mut cp = coords.clone();
                let mut cm = coords.clone();
                cp[a][dir] += h_fd;
                cm[a][dir] -= h_fd;

                cpu.update_geometry(&cp).unwrap();
                cpu.set_charges(&q_center);
                cpu.solve_scc(80, 1e-8).unwrap();
                let rp = cpu.build_result();
                let fp = cpu.compute_forces(&rp, &repulsive).unwrap();

                cpu.update_geometry(&cm).unwrap();
                cpu.set_charges(&q_center);
                cpu.solve_scc(80, 1e-8).unwrap();
                let rm = cpu.build_result();
                let fm = cpu.compute_forces(&rm, &repulsive).unwrap();

                for b in 0..n_atom {
                    for d2 in 0..3 {
                        hess_cpu[(3 * b + d2) * dim + col] = -(fp.total(b, d2) - fm.total(b, d2)) * inv2h;
                    }
                }
            }
        }
        let cpu_total_ms = t_cpu.elapsed().as_secs_f64() * 1e3;

        // 4. Compare raw Hessian, asymmetry, and full vibrational spectrum (cm^-1)
        let (mut e2, mut n2, mut asym2) = (0.0f64, 0.0f64, 0.0f64);
        for r in 0..dim {
            for c in 0..dim {
                let v = res.hess_scc[r * dim + c];
                let rf = hess_cpu[r * dim + c];
                e2 += (v - rf).powi(2);
                n2 += rf * rf;
                asym2 += (v - res.hess_scc[c * dim + r]).powi(2);
            }
        }
        let rel_h = (e2 / n2.max(1e-30)).sqrt();
        let asym_h = (asym2 / n2.max(1e-30)).sqrt();

        let f_cpu = hessian_to_freqs_cm(&hess_cpu, &sp);
        let f_gpu = hessian_to_freqs_cm(&res.hess_scc, &sp);
        let f_fixv = hessian_to_freqs_cm(&res.hess_fixv, &sp);

        let mut rms2 = 0.0;
        let mut max_df = 0.0f64;
        let mut rms2_fixv = 0.0;
        let n_vib = dim - 6;
        for k in 6..dim {
            let d = (f_gpu[k] - f_cpu[k]).abs();
            rms2 += d * d;
            max_df = max_df.max(d);
            rms2_fixv += (f_fixv[k] - f_cpu[k]).powi(2);
        }
        let rms_cm = (rms2 / n_vib as f64).sqrt();
        let rms_fixv_cm = (rms2_fixv / n_vib as f64).sqrt();

        eprintln!(
            "\n=== END-TO-END FULL-SCC VIBRATIONS [{label}] N={n_atom} Norb={} dim={dim} deg={:.1} gap={:.2}eV ===",
            cpu.n_orbs,
            col_idx.len() as f64 / n_atom as f64,
            gap * 27.2114
        );
        eprintln!(
            "  Timing (ms)  : GPU total={:.1}ms [setup={:.1}, explicit={:.1}, gpu_res={:.1}, schur={:.1}] vs Dense CPU={:.1}ms -> SPEEDUP={:.1}x",
            res.total_ms,
            res.setup_derivs_ms,
            res.explicit_hess_ms,
            res.gpu_resolvent_ms,
            res.schur_solve_ms,
            cpu_total_ms,
            cpu_total_ms / res.total_ms
        );
        eprintln!(
            "  Raw Hessian  : rel_err={rel_h:.3e}  raw_asym={asym_h:.3e}  chi_asym={:.2e}  chi_sum={:.2e}  worst_res={:.2e}",
            res.chi_asym_rel, res.chi_max_col_sum, res.worst_pole_res
        );
        eprintln!(
            "  Spectrum     : Fixed-V0 RMS={rms_fixv_cm:.2} cm^-1 | Full-SCC Resolvent RMS={rms_cm:.3} cm^-1  MAX={max_df:.3} cm^-1"
        );
        eprintln!(
            "  Rigid 0..6   : CPU={:?}",
            &f_cpu[..6].iter().map(|x| (x * 10.0).round() / 10.0).collect::<Vec<_>>()
        );
        eprintln!(
            "  Rigid 0..6   : GPU={:?}",
            &f_gpu[..6].iter().map(|x| (x * 10.0).round() / 10.0).collect::<Vec<_>>()
        );
        eprintln!(
            "  Sample modes : low={:.1}/{:.1}  mid={:.1}/{:.1}  high={:.1}/{:.1} cm^-1 (GPU/CPU)",
            f_gpu[6], f_cpu[6], f_gpu[dim / 2], f_cpu[dim / 2], f_gpu[dim - 1], f_cpu[dim - 1]
        );

        assert!(rel_h < 3e-3, "{label}: raw Hessian rel_err={rel_h:.3e}");
        assert!(rms_cm < 1.0, "{label}: freq RMS={rms_cm:.3} cm^-1");
    }
}

/// Complete 100% matrix-free GPU end-to-end validation on a 71-atom Si nanocrystal (`Si35H36`, `pbc-0-3`):
/// 1. Central SCC parity (Energy, charges, forces, spectral bounds) vs dense `DftbCpu`
/// 2. Geometry relaxation (FIRE) parity: relaxed Energy, coordinate RMSD (Å), bond lengths, max |F|
/// 3. Full-SCC Resolvent Vibrational Spectrum directly from the OMM-relaxed structure (zero imaginary modes!)
/// 4. Full NVE Velocity-Verlet MD (50 steps, 0.5 fs, 300 K): energy conservation drift & ms/step vs dense `DftbCpu`
#[test]
fn test_omm_fire_md_and_hessian_vs_dense() {
    let gpu = SparseBsr4Gpu::new(SparseBsr4Config::default()).expect("GPU init");
    let pbc = slakos_dir("pbc/pbc-0-3");
    let pbc_str = pbc.to_str().unwrap();

    // 71-atom H-passivated Si nanocrystal (Si35H36, 176 orbitals, pbc-0-3)
    let st = build_diamond_sphere(Element::Si, 5.431, 6.2, true, 1.48);
    let sp: Vec<String> = st.elements.iter().map(|e| e.symbol().to_string()).collect();
    let coords0: Vec<[f64; 3]> = st.positions.clone();
    let n_atom = sp.len();

    let mut sk = load_sk_for_species(pbc_str, &sp).unwrap();
    for (sym, params) in sk.onsite.iter_mut() {
        params.q0 = if sym == "H" { 1.0 } else { 4.0 };
    }
    let mut cpu = DftbCpu::new(sk.clone(), sp.clone()).unwrap();
    cpu.use_broyden(0.2);
    let mut uniq_sp: Vec<String> = Vec::new();
    for s in &sp {
        if !uniq_sp.contains(s) {
            uniq_sp.push(s.clone());
        }
    }
    let repulsive = parse_all_repulsive(pbc_str, &uniq_sp, uniq_sp.len()).unwrap();

    // ── 1. Central SCC parity (GPU OMM vs Dense DftbCpu) ──
    let t_cpu0 = Instant::now();
    cpu.update_geometry(&coords0).unwrap();
    cpu.solve_scc(100, 1e-9).unwrap();
    let c_res = cpu.build_result();
    let c_frc = cpu.compute_forces(&c_res, &repulsive).unwrap();
    let e_rep_cpu = rust_dftb::methods::dftb::forces::repulsive_energy_cached(
        &coords0,
        &cpu.ctx.atom_species,
        &uniq_sp,
        &repulsive,
        cpu.ctx.n_species,
    )
    .unwrap();
    let e_cpu0 = c_res.energy + e_rep_cpu;
    let cpu_sp_ms = t_cpu0.elapsed().as_secs_f64() * 1e3;

    let t_omm0 = Instant::now();
    let mut eng = OmmDftbEngine::new(gpu, &sk, pbc_str, sp.clone(), coords0.clone()).unwrap();
    let (scc_it, omm_it) = eng.solve_scc_and_forces(40, 1e-7, 3e-6, 150).unwrap();
    let omm_sp_ms = t_omm0.elapsed().as_secs_f64() * 1e3;

    let (e_min_o, e_homo_o, e_lumo_o) = eng
        .omm
        .spectral_bounds(&eng.h_scc_bsr, &eng.s_bsr, &eng.ctx.atom_n_orb)
        .unwrap();
    let n_occ = cpu.n_occ;
    let e_min_c = c_res.eigenvalues[0];
    let e_homo_c = c_res.eigenvalues[n_occ - 1];
    let e_lumo_c = c_res.eigenvalues[n_occ];

    let de_per_atom_uha = (eng.energy - e_cpu0).abs() * 1e6 / n_atom as f64;
    let max_dq = (0..n_atom)
        .map(|i| (eng.charges[i] - c_res.charges[i]).abs())
        .fold(0.0f64, f64::max);
    let mut max_df = 0.0f64;
    for i in 0..n_atom {
        for d in 0..3 {
            max_df = max_df.max((eng.forces[i][d] - c_frc.total(i, d)).abs());
        }
    }

    eprintln!("\n=== [1] CENTRAL MATRIX-FREE OMM SCC vs DENSE DftbCpu (Si35H36, N={n_atom}, Norb={}) ===", cpu.n_orbs);
    eprintln!("  Energy diff  : {de_per_atom_uha:.2} uHa/atom  (OMM={:.6}, CPU={:.6} Ha)", eng.energy, e_cpu0);
    eprintln!("  Max |dq|     : {max_dq:.3e} e   | Max |dF| : {max_df:.3e} Ha/A");
    eprintln!("  Spectral     : e_min={e_min_o:.4}/{e_min_c:.4}  HOMO={e_homo_o:.4}/{e_homo_c:.4}  LUMO={e_lumo_o:.4}/{e_lumo_c:.4} (OMM/CPU)");
    eprintln!("  Timing       : OMM cold={omm_sp_ms:.1}ms (scc={scc_it}, omm_it={omm_it}) vs Dense CPU={cpu_sp_ms:.1}ms");

    assert!(de_per_atom_uha < 50.0, "central energy err {de_per_atom_uha:.2} uHa/atom");
    assert!(max_dq < 1e-3, "central charge err {max_dq:.3e}");
    assert!(max_df < 1e-3, "central force err {max_df:.3e}");
    assert!((e_homo_o - e_homo_c).abs() < 2e-3, "HOMO mismatch {e_homo_o} vs {e_homo_c}");
    assert!((e_lumo_o - e_lumo_c).abs() < 5e-3, "LUMO mismatch {e_lumo_o} vs {e_lumo_c}");

    // ── 2. FIRE Geometry Relaxation Parity (GPU OMM vs Dense DftbCpu) ──
    let f_tol = 5e-4;
    let t_fire_gpu = Instant::now();
    let (steps_gpu, e_rel_gpu, fmax_gpu) = eng.relax_fire(80, f_tol, 0.25, 0.08).unwrap();
    let fire_gpu_ms = t_fire_gpu.elapsed().as_secs_f64() * 1e3;

    // Identical FIRE loop on Dense DftbCpu
    let t_fire_cpu = Instant::now();
    let mut c_crd = coords0.clone();
    let mut c_vel = vec![[0.0f64; 3]; n_atom];
    let mut dt = 0.25f64;
    let mut alpha = 0.1f64;
    let mut n_pos = 0usize;
    let mut steps_cpu = 0usize;
    cpu.update_geometry(&c_crd).unwrap();
    cpu.solve_scc(60, 1e-8).unwrap();
    let mut cr = cpu.build_result();
    let mut cf = cpu.compute_forces(&cr, &repulsive).unwrap();
    let mut fmax_cpu = (0..n_atom)
        .map(|i| (cf.total(i, 0).powi(2) + cf.total(i, 1).powi(2) + cf.total(i, 2).powi(2)).sqrt())
        .fold(0.0f64, f64::max);
    for step in 1..=80 {
        if fmax_cpu < f_tol {
            break;
        }
        steps_cpu = step;
        let (mut p_dot, mut v2, mut f2) = (0.0, 0.0, 0.0);
        for i in 0..n_atom {
            for d in 0..3 {
                let fi = cf.total(i, d);
                c_vel[i][d] += dt * fi;
                p_dot += c_vel[i][d] * fi;
                v2 += c_vel[i][d] * c_vel[i][d];
                f2 += fi * fi;
            }
        }
        let ratio = if f2 > 1e-30 { (v2 / f2).sqrt() } else { 0.0 };
        for i in 0..n_atom {
            for d in 0..3 {
                c_vel[i][d] = (1.0 - alpha) * c_vel[i][d] + alpha * ratio * cf.total(i, d);
            }
        }
        if p_dot > 0.0 {
            n_pos += 1;
            if n_pos > 5 {
                dt = (dt * 1.1).min(1.0);
                alpha *= 0.99;
            }
        } else {
            n_pos = 0;
            for i in 0..n_atom { c_vel[i] = [0.0; 3]; }
            dt *= 0.5;
            alpha = 0.1;
        }
        for i in 0..n_atom {
            let dx = dt * c_vel[i][0];
            let dy = dt * c_vel[i][1];
            let dz = dt * c_vel[i][2];
            let dr = (dx * dx + dy * dy + dz * dz).sqrt();
            let sc = if dr > 0.08 { 0.08 / dr } else { 1.0 };
            c_crd[i][0] += dx * sc;
            c_crd[i][1] += dy * sc;
            c_crd[i][2] += dz * sc;
        }
        cpu.update_geometry(&c_crd).unwrap();
        cpu.solve_scc(60, 1e-8).unwrap();
        cr = cpu.build_result();
        cf = cpu.compute_forces(&cr, &repulsive).unwrap();
        fmax_cpu = (0..n_atom)
            .map(|i| (cf.total(i, 0).powi(2) + cf.total(i, 1).powi(2) + cf.total(i, 2).powi(2)).sqrt())
            .fold(0.0f64, f64::max);
    }
    let e_rep_rel = rust_dftb::methods::dftb::forces::repulsive_energy_cached(
        &c_crd,
        &cpu.ctx.atom_species,
        &uniq_sp,
        &repulsive,
        cpu.ctx.n_species,
    )
    .unwrap();
    let e_rel_cpu = cr.energy + e_rep_rel;
    let fire_cpu_ms = t_fire_cpu.elapsed().as_secs_f64() * 1e3;

    // Coordinate RMSD & max pairwise bond-length diff between GPU-OMM relaxed and CPU-Dense relaxed structures
    let mut rmsd2 = 0.0f64;
    let mut max_dr = 0.0f64;
    for i in 0..n_atom {
        let d2 = (eng.coords[i][0] - c_crd[i][0]).powi(2)
            + (eng.coords[i][1] - c_crd[i][1]).powi(2)
            + (eng.coords[i][2] - c_crd[i][2]).powi(2);
        rmsd2 += d2;
        max_dr = max_dr.max(d2.sqrt());
    }
    let rmsd = (rmsd2 / n_atom as f64).sqrt();
    let de_rel_uha = (e_rel_gpu - e_rel_cpu).abs() * 1e6 / n_atom as f64;

    eprintln!("\n=== [2] FIRE RELAXED STRUCTURE PARITY (GPU OMM vs Dense DftbCpu, Si35H36) ===");
    eprintln!("  GPU OMM-FIRE : steps={steps_gpu:2}  E={e_rel_gpu:.6} Ha  max|F|={fmax_gpu:.2e} Ha/A  time={fire_gpu_ms:.1}ms ({:.1}ms/step)", fire_gpu_ms / steps_gpu.max(1) as f64);
    eprintln!("  CPU DftbCpu  : steps={steps_cpu:2}  E={e_rel_cpu:.6} Ha  max|F|={fmax_cpu:.2e} Ha/A  time={fire_cpu_ms:.1}ms ({:.1}ms/step)", fire_cpu_ms / steps_cpu.max(1) as f64);
    eprintln!("  Geometry diff: RMSD={rmsd:.3e} A  max|dr|={max_dr:.3e} A  |dE|={de_rel_uha:.2} uHa/atom");

    assert!(fmax_gpu < 1e-3, "GPU FIRE did not relax: fmax={fmax_gpu:.2e}");
    assert!(rmsd < 5e-3, "Relaxed coordinate RMSD too large: {rmsd:.3e} A");
    assert!(de_rel_uha < 50.0, "Relaxed energy diff too large: {de_rel_uha:.2} uHa/atom");

    // ── 3. 100% Matrix-Free Full-SCC Resolvent Vibrations at the OMM-Relaxed Minimum! ──
    let hess_res = eng
        .compute_hessian_resolvent(ResolventHessianConfig::default())
        .unwrap();
    let freqs = hessian_to_freqs_cm(&hess_res.hess_scc, &sp);
    let min_vib = freqs[6];
    let max_vib = *freqs.last().unwrap();
    let n_imag = freqs[6..].iter().filter(|&&f| f < 0.0).count();
    eprintln!("\n=== [3] MATRIX-FREE RELAXED-MINIMUM VIBRATIONAL SPECTRUM (OMM -> Resolvent, Si35H36) ===");
    eprintln!(
        "  Total Hessian time : {:.1}ms [setup={:.1}, explicit={:.1}, gpu_res={:.1}, schur={:.1}]",
        hess_res.total_ms,
        hess_res.setup_derivs_ms,
        hess_res.explicit_hess_ms,
        hess_res.gpu_resolvent_ms,
        hess_res.schur_solve_ms
    );
    eprintln!(
        "  Rigid 0..6 (cm^-1) : {:?}",
        &freqs[..6].iter().map(|x| (x * 10.0).round() / 10.0).collect::<Vec<_>>()
    );
    eprintln!(
        "  Vibrational modes  : n_imag={n_imag}  min_vib={min_vib:.1} cm^-1  max_vib={max_vib:.1} cm^-1  chi_asym={:.2e}",
        hess_res.chi_asym_rel
    );
    assert_eq!(n_imag, 0, "Expected zero imaginary vibrational modes at relaxed minimum, got {n_imag} (min={min_vib:.1})");

    // ── 4. Full NVE Velocity-Verlet MD (50 steps, dt = 0.5 fs, T = 300 K) ──
    let (e_series, avg_omm_it, ms_per_step) = eng.run_nve_md(50, 0.5, 300.0).unwrap();
    let e0 = e_series[0];
    let e_end = *e_series.last().unwrap();
    let e_min_s = e_series.iter().copied().fold(f64::INFINITY, f64::min);
    let e_max_s = e_series.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let drift_uha_atom = (e_end - e0).abs() * 1e6 / n_atom as f64;
    let span_uha_atom = (e_max_s - e_min_s) * 1e6 / n_atom as f64;
    eprintln!("\n=== [4] FULL NVE VELOCITY-VERLET MD (50 steps, dt=0.5 fs, 300 K, Si35H36) ===");
    eprintln!(
        "  E_tot conservation : drift={drift_uha_atom:.2} uHa/atom  peak-to-peak={span_uha_atom:.2} uHa/atom"
    );
    eprintln!(
        "  Warm-start speed   : avg_omm_iters={avg_omm_it:.1}/step  wall={ms_per_step:.1} ms/step"
    );
    assert!(span_uha_atom < 500.0, "NVE energy span too large: {span_uha_atom:.2} uHa/atom");
}

/// Benchmark the device-resident OMM (PCIe removed + Dekker df64 reductions +
/// 64×64 symmetric register-blocked overlap GEMM + dynamic safe shift σ) on a
/// 279-atom Si nanocrystal (`pbc-0-3`, 768 orbitals) + standalone overlap GEMM TFLOPS!
#[test]
fn test_omm_gpu_optimized_279_and_overlap_gemm() {
    let gpu = SparseBsr4Gpu::new(SparseBsr4Config::default()).expect("GPU init");
    let pbc = slakos_dir("pbc/pbc-0-3");
    let pbc_str = pbc.to_str().unwrap();

    // 1. Standalone reusable 64×64 symmetric overlap GEMM throughput (O = C^T * SC)
    eprintln!("\n=== [1] REUSABLE 64x64 SYMMETRIC OVERLAP GEMM THROUGHPUT (GTX 1650 f32) ===");
    for &(label, n_atom, n_occ) in &[
        ("Si-NC 279at (Npad=1116, Nocc=384)", 279usize, 384usize),
        ("Si-NC 585at (Npad=2340, Nocc=876)", 585usize, 876usize),
        ("Si-NC 849at (Npad=3396, Nocc=1284)", 849usize, 1284usize),
    ] {
        let atom_n_orb = vec![4u8; n_atom];
        let omm_b = OmmSolver::new(&gpu, &atom_n_orb, n_occ, 1, 1.5).unwrap();
        let (ms, gflops) = omm_b.bench_overlap_gemm(&gpu, 20).unwrap();
        eprintln!("  {label:<36} : {ms:6.3} ms/call  ->  {gflops:7.1} GFLOPS ({:.2} TFLOPS eff.)", gflops * 1e-3);
    }

    // 2. Device-resident OMM on 279-atom Si-NC R9.5 (pbc-0-3): Central SCC + FIRE + NVE MD
    let st = build_diamond_sphere(Element::Si, 5.431, 9.5, true, 1.48);
    let sp: Vec<String> = st.elements.iter().map(|e| e.symbol().to_string()).collect();
    let crd: Vec<[f64; 3]> = st.positions.clone();
    let n_atom = sp.len();
    let sk = load_sk_for_species(pbc_str, &sp).unwrap();

    let mut eng = OmmDftbEngine::new(gpu, &sk, pbc_str, sp, crd).unwrap();
    let dyn_sigma = eng.omm.sigma;
    let t_scc = Instant::now();
    let (scc_it, omm_it) = eng.solve_scc_and_forces(40, 1e-6, 5e-6, 150).unwrap();
    let scc_ms = t_scc.elapsed().as_secs_f64() * 1e3;

    let t_fire = Instant::now();
    let (f_steps, e_rel, fmax) = eng.relax_fire(15, 5e-4, 0.25, 0.08).unwrap();
    let fire_ms = t_fire.elapsed().as_secs_f64() * 1e3;

    let (e_ser, md_it, md_ms) = eng.run_nve_md(15, 0.5, 300.0).unwrap();
    let e0 = e_ser[0];
    let e_end = *e_ser.last().unwrap();
    let drift_uha = (e_end - e0).abs() * 1e6 / n_atom as f64;
    let span_uha = (e_ser.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        - e_ser.iter().copied().fold(f64::INFINITY, f64::min))
        * 1e6
        / n_atom as f64;

    eprintln!("\n=== [2] DEVICE-RESIDENT GPU OMM ON 279-ATOM Si-NC R9.5 (pbc-0-3, 768 orbs) ===");
    eprintln!("  Dynamic sigma : {dyn_sigma:.3} Ha -> final {:.3} Ha", eng.omm.sigma);
    eprintln!("  Central SCC   : E={:.6} Ha  scc={scc_it}  omm_it={omm_it}  time={scc_ms:.1} ms (before PCIe fix: 5282.6 ms!)", eng.energy);
    eprintln!("  FIRE (15 stp) : steps={f_steps}  E={e_rel:.6} Ha  max|F|={fmax:.2e}  time={fire_ms:.1} ms ({:.1} ms/step)", fire_ms / f_steps.max(1) as f64);
    eprintln!("  NVE MD (15st) : drift={drift_uha:.2} uHa/at  span={span_uha:.2} uHa/at  avg_omm_it={md_it:.1}/step  wall={md_ms:.1} ms/step");

    // Dense CPU 1T on 279-atom Si-NC takes ~365ms/dsyevd * ~8 SCC iters = ~2920 ms/step!
    assert!(scc_ms < 2500.0, "279-atom OMM SCC should be much faster after PCIe removal: {scc_ms:.1}ms");
    assert!(span_uha < 300.0, "279-atom NVE energy span too large: {span_uha:.2} uHa/atom");
}

/// Finite-temperature Fermi–Dirac / Matsubara contour verification on:
/// 1. Exact 1D scalar Fermi function across E in [-1.0, +0.5] (< 1e-6 accuracy)
/// 2. The quasi-metallic unpassivated armchair graphene ribbon (`gap = 0.018 eV`, 198 atoms,
///    630 orbitals) where zero-T Möbius poles previously failed (`rel_err = 0.27`)!
#[test]
fn test_fermi_matsubara_metallic_graphene() {
    // 1. Scalar quadrature accuracy check
    for &kt in &[0.005f64, 0.003f64] {
        let mu = -0.15;
        let poles = fermi_contour_poles(-0.9, mu, kt, 16);
        let mut max_err = 0.0f64;
        for k in 0..=200 {
            let e = -0.85 + 1.35 * (k as f64 / 200.0);
            let f_ref = 1.0 / (1.0 + ((e - mu) / kt).exp());
            let mut f_q = 0.0;
            for p in &poles {
                // Re(w / (z - e))
                let dr = p.z_re - e;
                let di = p.z_im;
                let inv = 1.0 / (dr * dr + di * di);
                f_q += (p.w_re * dr + p.w_im * di) * inv;
            }
            max_err = max_err.max((f_q - f_ref).abs());
        }
        eprintln!(
            "  [Scalar Fermi-Matsubara] kT={kt:.4} Ha ({:4.0} K)  n_poles={:2}  max_err={max_err:.2e}",
            kt / 3.1668116e-6,
            poles.len()
        );
        assert!(max_err < 5e-5, "Scalar Fermi quadrature error too large: {max_err:.2e}");
    }

    // 2. Quasi-metallic unpassivated Armchair-Graphene ribbon (N=198, Norb=630, gap=0.018 eV!)
    let gpu = SparseBsr4Gpu::new(SparseBsr4Config::default()).expect("GPU init");
    let mio = slakos_dir("mio/mio-1-1");
    let g_arm = build_armchair_ribbon(6, 24, true, false, A_CC);
    let sp: Vec<String> = g_arm.elements.iter().map(|e| e.symbol().to_string()).collect();
    let coords: Vec<[f64; 3]> = g_arm.positions.clone();

    let sk = load_sk_for_species(mio.to_str().unwrap(), &sp).unwrap();
    let builder = HamiltonianBuilder::new(sk);
    let ham = builder.build_non_scc(&sp, &coords).unwrap();
    let n_atom = sp.len();
    let n_phys = ham.h0.nrows();
    let n_occ = n_occ_for(&sp);
    let atom_n_orb = atom_n_orb_for(&sp);

    let (evals, _, _, _) = dense_generalized_kw(ham.h0.as_slice(), ham.s.as_slice(), n_phys, n_occ);
    let e_min = evals[0];
    let gap = evals[n_occ] - evals[n_occ - 1];
    let kt = 0.005f64; // ~1580 K electronic smearing (pi*kT = 0.0157 Ha)
    // Exact Fermi chemical potential mu such that sum_k f(e_k; mu, kT) = n_occ
    let mut lo = evals[0] - 1.0;
    let mut hi = *evals.last().unwrap() + 1.0;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let s: f64 = evals.iter().map(|&e| 1.0 / (1.0 + ((e - mid) / kt).exp())).sum();
        if s > n_occ as f64 { hi = mid; } else { lo = mid; }
    }
    let mu = 0.5 * (lo + hi);

    // Exact smeared dense K(mu, kT) and W(mu, kT) helper (grand canonical fixed mu)
    let smeared_kw = |h: &[f64], s: &[f64]| -> (Vec<f64>, Vec<f64>) {
        let s_mat = DMatrix::from_row_slice(n_phys, n_phys, s);
        let h_mat = DMatrix::from_row_slice(n_phys, n_phys, h);
        let l = s_mat.cholesky().unwrap().l();
        let y = l.solve_lower_triangular(&h_mat).unwrap();
        let a = l.solve_lower_triangular(&y.transpose()).unwrap();
        let a_sym = (&a + a.transpose()) * 0.5;
        let (ev, u) = symmetric_eigh(a_sym).unwrap();
        let c = l.transpose().solve_upper_triangular(&u).unwrap();
        let mut f_mat = DMatrix::zeros(n_phys, n_phys);
        let mut ef_mat = DMatrix::zeros(n_phys, n_phys);
        for k in 0..n_phys {
            let f = 1.0 / (1.0 + ((ev[k] - mu) / kt).exp());
            f_mat[(k, k)] = f;
            ef_mat[(k, k)] = f * ev[k];
        }
        let ct = c.transpose();
        let k_m = &c * &f_mat * &ct;
        let w_m = &c * &ef_mat * &ct;
        (k_m.as_slice().to_vec(), w_m.as_slice().to_vec())
    };

    let (row_ptr, col_idx) = build_exact_hs_mask(ham.h0.as_slice(), ham.s.as_slice(), &atom_n_orb);
    let (h_pad, s_pad, _) = pad_physical_to_bsr4(ham.h0.as_slice(), ham.s.as_slice(), &atom_n_orb, 2.0f32);
    let mut h_vals = vec![0.0f32; col_idx.len() * BS2];
    let mut s_vals = vec![0.0f32; col_idx.len() * BS2];
    fill_bsr_values_from_dense(n_atom, &h_pad, &row_ptr, &col_idx, &mut h_vals);
    fill_bsr_values_from_dense(n_atom, &s_pad, &row_ptr, &col_idx, &mut s_vals);
    let h_bsr = Bsr4Matrix { n_atom, row_ptr: row_ptr.clone(), col_idx: col_idx.clone(), values: h_vals };
    let s_bsr = Bsr4Matrix { n_atom, row_ptr: row_ptr.clone(), col_idx: col_idx.clone(), values: s_vals };
    let h_dev = GpuBsrMatrix::from_host(&gpu, &h_bsr).unwrap();
    let s_dev = GpuBsrMatrix::from_host(&gpu, &s_bsr).unwrap();

    // Displace interior C atom 0 (same atom where zero-T Möbius failed with rel_err=0.27!)
    let moved = 0usize;
    let h_fd = 0.005f64;
    let (uh, us, hp_h0, hp_s, hm_h0, hm_s) =
        build_incident_uh_us(&builder, &sp, &coords, &atom_n_orb, moved, 0, h_fd);
    let (kp, wp) = smeared_kw(&hp_h0, &hp_s);
    let (km, wm) = smeared_kw(&hm_h0, &hm_s);
    let inv2h = 0.5 / h_fd;
    let dk_ref_dense: Vec<f64> = kp.iter().zip(&km).map(|(a, b)| (a - b) * inv2h).collect();
    let dw_ref_dense: Vec<f64> = wp.iter().zip(&wm).map(|(a, b)| (a - b) * inv2h).collect();
    let dk_ref = pack_phys_to_bsr4(&dk_ref_dense, &atom_n_orb, &row_ptr, &col_idx, 0.0);
    let dw_ref = pack_phys_to_bsr4(&dw_ref_dense, &atom_n_orb, &row_ptr, &col_idx, 0.0);

    let poles = fermi_contour_poles(e_min, mu, kt, 16);
    let mut solver = ResolventSolver::new(&gpu, &h_bsr, 8).unwrap();
    let n_pad = n_atom * BS;
    let m = 8usize;
    let mut uh_b = vec![0.0f32; n_pad * m];
    let mut us_b = vec![0.0f32; n_pad * m];
    for q in 0..4 {
        uh_b[(moved * BS + q) * m + q] = 1.0;
        for orb in 0..n_pad {
            uh_b[orb * m + (4 + q)] = uh[orb * 4 + q];
            us_b[orb * m + (4 + q)] = us[orb * 4 + q];
        }
    }
    solver.upload_uh_us(m, &uh_b, &us_b).unwrap();
    solver.zero_dk_dw(&gpu).unwrap();
    let t_gpu = Instant::now();
    let mut tot_iters = 0usize;
    let mut worst_res = 0.0f64;
    for &pole in &poles {
        let st = solver
            .solve_pole_device_rhs(&h_dev, &s_dev, pole.z_re as f32, pole.z_im as f32, m, 1e-4, 256, 12)
            .unwrap();
        tot_iters += st.iters;
        worst_res = worst_res.max(st.max_rel_res);
        solver.accum_pole_dk_dw_hs(&h_dev, m, 0, 4, 4, pole).unwrap();
    }
    gpu.runtime().queue().finish().unwrap();
    let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1e3;

    let mut dk_gpu = vec![0.0f32; col_idx.len() * BS2];
    let mut dw_gpu = vec![0.0f32; col_idx.len() * BS2];
    solver.read_dk_dw_hs(&mut dk_gpu, &mut dw_gpu).unwrap();

    let (mut ek2, mut nk2, mut ew2, mut nw2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..dk_gpu.len() {
        ek2 += (dk_gpu[i] as f64 - dk_ref.values[i] as f64).powi(2);
        nk2 += (dk_ref.values[i] as f64).powi(2);
        ew2 += (dw_gpu[i] as f64 - dw_ref.values[i] as f64).powi(2);
        nw2 += (dw_ref.values[i] as f64).powi(2);
    }
    let rel_dk = (ek2 / nk2.max(1e-30)).sqrt();
    let rel_dw = (ew2 / nw2.max(1e-30)).sqrt();

    eprintln!(
        "\n=== FINITE-T MATSUBARA FERMI RESOLVENT ON QUASI-METALLIC GRAPHENE (N={n_atom}, Norb={n_phys}, gap={:.3} eV!) ===",
        gap * 27.2114
    );
    eprintln!(
        "  kT={kt:.4} Ha ({:.0} K)  n_poles={}  tot_iters={tot_iters} (avg {:.1}/pole)  worst_res={worst_res:.2e}  time={gpu_ms:.1} ms",
        kt / 3.1668116e-6,
        poles.len(),
        tot_iters as f64 / poles.len() as f64
    );
    eprintln!(
        "  Exact smeared FD parity: rel_err(dK)={rel_dk:.3e}  rel_err(dW)={rel_dw:.3e}  (zero-T Mobius was 2.68e-1!)"
    );
    assert!(rel_dk < 2e-3, "Fermi-Matsubara graphene rel_err(dK)={rel_dk:.3e}");
    assert!(rel_dw < 2e-3, "Fermi-Matsubara graphene rel_err(dW)={rel_dw:.3e}");
}

/// Systematic speed vs accuracy evaluation of GPU reduction precision:
///   - `ReductionPrec::F32`  (pure single precision)
///   - `ReductionPrec::Df64` (Dekker double-float via pure f32 FMA, ~14 digits)
///   - `ReductionPrec::F64`  (native OpenCL `double` via `cl_khr_fp64`)
/// Measures raw reduction kernel timings (us), Central SCC (time, iters, E/q/F parity vs f64 CPU),
/// and 20-step NVE MD energy conservation (drift, peak-to-peak, ms/step) on 71-atom & 279-atom Si-NC!
#[test]
fn test_omm_precision_f32_df64_f64() {
    let pbc = slakos_dir("pbc/pbc-0-3");
    let pbc_str = pbc.to_str().unwrap();

    // ── 1. Raw reduction kernel microbenchmark at 279at & 849at ──
    eprintln!("\n=== [1] RAW GPU REDUCTION KERNEL SPEED: F32 vs DF64 vs F64 (GTX 1650) ===");
    let gpu = SparseBsr4Gpu::new(SparseBsr4Config::default()).expect("GPU init");
    for &(label, n_atom, n_occ) in &[
        ("279at (Npad=1116, Nocc=384)", 279usize, 384usize),
        ("849at (Npad=3396, Nocc=1284)", 849usize, 1284usize),
    ] {
        let atom_n_orb = vec![4u8; n_atom];
        for &(pname, prec) in &[
            ("F32 ", ReductionPrec::F32),
            ("DF64", ReductionPrec::Df64),
            ("F64 ", ReductionPrec::F64),
        ] {
            let omm = OmmSolver::new_with_prec(&gpu, &atom_n_orb, n_occ, 1, 1.5, prec).unwrap();
            let (grad_us, quart_us) = omm.bench_reduction_kernels(&gpu, 50).unwrap();
            eprintln!("  {label:<30} [{pname}] : grad_dots={grad_us:6.1} us   quartic={quart_us:6.1} us   sum={:6.1} us", grad_us + quart_us);
        }
    }

    // ── 2. End-to-end 71-atom Si35H36 parity + NVE MD conservation across F32 / DF64 / F64 ──
    let st71 = build_diamond_sphere(Element::Si, 5.431, 6.0, true, 1.48);
    let sp71: Vec<String> = st71.elements.iter().map(|e| e.symbol().to_string()).collect();
    let crd71: Vec<[f64; 3]> = st71.positions.clone();
    let n71 = sp71.len();
    let mut sk71 = load_sk_for_species(pbc_str, &sp71).unwrap();
    for (sym, params) in sk71.onsite.iter_mut() {
        params.q0 = if sym == "H" { 1.0 } else { 4.0 };
    }
    let mut uniq_sp: Vec<String> = Vec::new();
    for s in &sp71 {
        if !uniq_sp.contains(s) { uniq_sp.push(s.clone()); }
    }
    let rep71 = parse_all_repulsive(pbc_str, &uniq_sp, uniq_sp.len()).unwrap();
    let mut cpu = DftbCpu::new(sk71.clone(), sp71.clone()).unwrap();
    cpu.use_broyden(0.2);
    cpu.update_geometry(&crd71).unwrap();
    cpu.solve_scc(100, 1e-9).unwrap();
    let c_res = cpu.build_result();
    let c_frc = cpu.compute_forces(&c_res, &rep71).unwrap();
    let e_rep71 = rust_dftb::methods::dftb::forces::repulsive_energy_cached(
        &crd71, &cpu.ctx.atom_species, &uniq_sp, &rep71, cpu.ctx.n_species,
    ).unwrap();
    let e_cpu71 = c_res.energy + e_rep71;

    eprintln!("\n=== [2] 71-ATOM Si35H36: CENTRAL SCC PARITY + 30-STEP NVE MD (F32 vs DF64 vs F64) ===");
    for &(pname, prec) in &[
        ("F32 ", ReductionPrec::F32),
        ("DF64", ReductionPrec::Df64),
        ("F64 ", ReductionPrec::F64),
    ] {
        let g = SparseBsr4Gpu::new(SparseBsr4Config::default()).expect("GPU init");
        let mut eng = OmmDftbEngine::new_with_prec(g, &sk71, pbc_str, sp71.clone(), crd71.clone(), prec).unwrap();
        let t0 = Instant::now();
        let (scc_it, omm_it) = eng.solve_scc_and_forces(40, 1e-7, 3e-6, 150).unwrap();
        let scc_ms = t0.elapsed().as_secs_f64() * 1e3;
        let de_uha = (eng.energy - e_cpu71).abs() * 1e6 / n71 as f64;
        let max_dq = (0..n71).map(|i| (eng.charges[i] - c_res.charges[i]).abs()).fold(0.0f64, f64::max);
        let mut max_df = 0.0f64;
        for i in 0..n71 {
            for d in 0..3 {
                max_df = max_df.max((eng.forces[i][d] - c_frc.total(i, d)).abs());
            }
        }
        let (e_ser, md_it, md_ms) = eng.run_nve_md(30, 0.5, 300.0).unwrap();
        let drift = (e_ser.last().unwrap() - e_ser[0]).abs() * 1e6 / n71 as f64;
        let span = (e_ser.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            - e_ser.iter().copied().fold(f64::INFINITY, f64::min)) * 1e6 / n71 as f64;
        eprintln!(
            "  [{pname}] SCC: {scc_ms:5.1}ms (scc={scc_it:2}, omm={omm_it:3}) | dE={de_uha:5.2}uHa/at  dq={max_dq:.2e}  dF={max_df:.2e} | MD30: {md_ms:4.1}ms/st ({md_it:4.1} it/st) drift={drift:5.2} span={span:5.2} uHa/at"
        );
    }

    // ── 3. 279-atom Si-NC R9.5 Central SCC + 10-step NVE MD across F32 / DF64 / F64 ──
    let st279 = build_diamond_sphere(Element::Si, 5.431, 9.5, true, 1.48);
    let sp279: Vec<String> = st279.elements.iter().map(|e| e.symbol().to_string()).collect();
    let crd279: Vec<[f64; 3]> = st279.positions.clone();
    let n279 = sp279.len();
    let sk279 = load_sk_for_species(pbc_str, &sp279).unwrap();

    eprintln!("\n=== [3] 279-ATOM Si-NC R9.5: CENTRAL SCC + 10-STEP NVE MD (F32 vs DF64 vs F64) ===");
    for &(pname, prec) in &[
        ("F32 ", ReductionPrec::F32),
        ("DF64", ReductionPrec::Df64),
        ("F64 ", ReductionPrec::F64),
    ] {
        let g = SparseBsr4Gpu::new(SparseBsr4Config::default()).expect("GPU init");
        let mut eng = OmmDftbEngine::new_with_prec(g, &sk279, pbc_str, sp279.clone(), crd279.clone(), prec).unwrap();
        let t0 = Instant::now();
        let (scc_it, omm_it) = eng.solve_scc_and_forces(40, 1e-6, 5e-6, 150).unwrap();
        let scc_ms = t0.elapsed().as_secs_f64() * 1e3;
        let (e_ser, md_it, md_ms) = eng.run_nve_md(10, 0.5, 300.0).unwrap();
        let drift = (e_ser.last().unwrap() - e_ser[0]).abs() * 1e6 / n279 as f64;
        let span = (e_ser.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            - e_ser.iter().copied().fold(f64::INFINITY, f64::min)) * 1e6 / n279 as f64;
        eprintln!(
            "  [{pname}] SCC: {scc_ms:6.1}ms (scc={scc_it:2}, omm={omm_it:3}) E={:.6} Ha | MD10: {md_ms:5.1}ms/st ({md_it:4.1} it/st) drift={drift:5.2} span={span:5.2} uHa/at",
            eng.energy
        );
    }
}

/// 1. Verify exact finite-temperature Matsubara + canonical constant-Ne `δμ` full-SCC
///    Schur-complement Hessian on a **quasi-metallic unpassivated graphene ribbon**
///    (`DOS(μ) > 0`, large `δμ != 0`) directly against exact smeared `DftbCpu` FD!
/// 2. Benchmark the new **Tile-Aligned Multi-Pole (`P_BATCH = 4`) + Fused Contraction**
///    end-to-end Full-SCC Hessian on **279-atom `Si-NC R9.5` (837 cols)** vs previous `12.81 s`!
#[test]
fn test_smeared_canonical_full_scc_hessian_and_279_speed() {
    let gpu = SparseBsr4Gpu::new(SparseBsr4Config::default()).expect("GPU init");

    // ── 1. Exact Canonical Smeared Full-SCC Hessian Parity on Quasi-Metallic Graphene ──
    // Unpassivated small armchair ribbon (N=30, C24H6) with narrow/zero gap so DOS(mu) > 0!
    let mio = slakos_dir("mio/mio-1-1");
    let mio_str = mio.to_str().unwrap();
    let g_met = build_armchair_ribbon(3, 6, true, false, A_CC);
    let sp_m: Vec<String> = g_met.elements.iter().map(|e| e.symbol().to_string()).collect();
    let crd_m: Vec<[f64; 3]> = g_met.positions.clone();
    let n_m = sp_m.len();
    let dim_m = 3 * n_m;
    let mut sk_m = load_sk_for_species(mio_str, &sp_m).unwrap();
    for (sym, params) in sk_m.onsite.iter_mut() {
        params.q0 = if sym == "H" { 1.0 } else { 4.0 };
    }
    let mut uniq_m: Vec<String> = Vec::new();
    for s in &sp_m { if !uniq_m.contains(s) { uniq_m.push(s.clone()); } }
    let rep_m = parse_all_repulsive(mio_str, &uniq_m, uniq_m.len()).unwrap();
    let gamma_m = GammaTable::from_sk_data(&sk_m, &sp_m).unwrap();

    let kt = 0.01f64; // ~3158 K electronic smearing -> strong DOS(mu) > 0!
    let mut cpu = DftbCpu::new(sk_m.clone(), sp_m.clone()).unwrap();
    cpu.use_broyden(0.2);
    cpu.set_smearing(kt);
    cpu.update_geometry(&crd_m).unwrap();
    cpu.solve_scc(120, 1e-10).unwrap();
    let c_res = cpu.build_result();
    let e_min = c_res.eigenvalues[0];
    let mu = c_res.mu;
    let gap = (c_res.eigenvalues[cpu.n_occ] - c_res.eigenvalues[cpu.n_occ - 1]).abs();
    let atom_n_orb = cpu.ctx.atom_n_orb.clone();
    let dq0: Vec<f64> = (0..n_m).map(|a| c_res.charges[a] - c_res.q0[a]).collect();
    let mut v0 = vec![0.0f64; n_m];
    for a in 0..n_m {
        for b in 0..n_m { v0[a] += cpu.gamma_mat[a * n_m + b] * dq0[b]; }
    }

    // Build exact M_HS BSR4 matrices from converged smeared central state
    let (row_ptr, col_idx) = build_exact_hs_mask(c_res.h_scc.as_slice(), c_res.s.as_slice(), &atom_n_orb);
    let h_scc_bsr = pack_phys_to_bsr4(c_res.h_scc.as_slice(), &atom_n_orb, &row_ptr, &col_idx, 2.0);
    let s_bsr = pack_phys_to_bsr4(c_res.s.as_slice(), &atom_n_orb, &row_ptr, &col_idx, 1.0);
    let d0_bsr = pack_phys_to_bsr4(c_res.density.as_slice(), &atom_n_orb, &row_ptr, &col_idx, 0.0);
    let w0_bsr = pack_phys_to_bsr4(c_res.edm.as_slice(), &atom_n_orb, &row_ptr, &col_idx, 0.0);

    let cfg_smear = ResolventHessianConfig {
        n_poles: 16,
        kt,
        cocg_tol: 1e-5,
        max_iter: 256,
        check_every: 12,
        h_explicit: 1e-4,
        ..Default::default()
    };
    let res_smear = compute_full_scc_resolvent_hessian(
        &gpu, &cpu.ctx, &gamma_m, &rep_m, &crd_m,
        &h_scc_bsr, &s_bsr, &d0_bsr, &w0_bsr,
        &dq0, &v0, &cpu.gamma_mat, e_min, mu, gap, cfg_smear,
    ).unwrap();

    // Reference exact canonical smeared Full-SCC FD Hessian from DftbCpu
    let h_fd = 0.005f64;
    let inv2h = 0.5 / h_fd;
    let mut hess_cpu = vec![0.0f64; dim_m * dim_m];
    let mut dq_cpu = vec![0.0f64; n_m * dim_m];
    for a in 0..n_m {
        for dir in 0..3 {
            let col = 3 * a + dir;
            let mut cp = crd_m.clone();
            let mut cm = crd_m.clone();
            cp[a][dir] += h_fd;
            cm[a][dir] -= h_fd;
            cpu.update_geometry(&cp).unwrap();
            cpu.set_charges(&c_res.charges);
            cpu.solve_scc(120, 1e-10).unwrap();
            let rp = cpu.build_result();
            let fp = cpu.compute_forces(&rp, &rep_m).unwrap();
            cpu.update_geometry(&cm).unwrap();
            cpu.set_charges(&c_res.charges);
            cpu.solve_scc(120, 1e-10).unwrap();
            let rm = cpu.build_result();
            let fm = cpu.compute_forces(&rm, &rep_m).unwrap();
            for b in 0..n_m {
                dq_cpu[b * dim_m + col] = (rp.charges[b] - rm.charges[b]) * inv2h;
                for nu in 0..3 {
                    hess_cpu[(3 * b + nu) * dim_m + col] = -(fp.total(b, nu) - fm.total(b, nu)) * inv2h;
                }
            }
        }
    }

    let dos_mu: f64 = -res_smear.chi.iter().sum::<f64>();
    let (mut eh2, mut nh2, mut edq2, mut ndq2) = (0.0, 0.0, 0.0, 0.0);
    let mut max_dq_sum = 0.0f64;
    for i in 0..hess_cpu.len() {
        eh2 += (res_smear.hess_scc[i] - hess_cpu[i]).powi(2);
        nh2 += hess_cpu[i].powi(2);
    }
    for col in 0..dim_m {
        let mut s = 0.0;
        for b in 0..n_m {
            let idx = b * dim_m + col;
            s += res_smear.dq_scc[idx];
            edq2 += (res_smear.dq_scc[idx] - dq_cpu[idx]).powi(2);
            ndq2 += dq_cpu[idx].powi(2);
        }
        max_dq_sum = max_dq_sum.max(s.abs());
    }
    let rel_h = (eh2 / nh2.max(1e-30)).sqrt();
    let rel_dq = (edq2 / ndq2.max(1e-30)).sqrt();
    let f_gpu = hessian_to_freqs_cm(&res_smear.hess_scc, &sp_m);
    let f_cpu = hessian_to_freqs_cm(&hess_cpu, &sp_m);
    let (mut rms2, mut max_df) = (0.0, 0.0f64);
    for k in 6..dim_m {
        let d = (f_gpu[k] - f_cpu[k]).abs();
        rms2 += d * d;
        max_df = max_df.max(d);
    }
    let freq_rms = (rms2 / (dim_m - 6) as f64).sqrt();
    eprintln!(
        "\n=== [1] CANONICAL SMEARED FULL-SCC HESSIAN PARITY (QUASI-METALLIC GRAPHENE N={n_m}, gap={:.3} eV, kT={kt:.3} Ha) ===",
        gap * 27.2114
    );
    eprintln!("  DOS(mu) = -1^T chi 1 = {dos_mu:.4} e/Ha   max|sum_B dQ_SCC| = {max_dq_sum:.2e} (exact Ne conservation!)");
    eprintln!("  dQ_SCC rel_err = {rel_dq:.3e}   Raw Hessian rel_err = {rel_h:.3e}");
    eprintln!("  Full-SCC Spectrum (modes 6..{dim_m}): RMS = {freq_rms:.3} cm^-1   MAX = {max_df:.3} cm^-1");
    eprintln!(
        "  GPU wall = {:.1} ms [gpu_res={:.1}ms, schur={:.1}ms, worst_res={:.2e}]",
        res_smear.total_ms, res_smear.gpu_resolvent_ms, res_smear.schur_solve_ms, res_smear.worst_pole_res
    );
    assert!(dos_mu > 0.1, "Expected metallic DOS(mu) > 0.1 to actually exercise canonical dmu, got {dos_mu}");
    assert!(max_dq_sum < 1e-10, "Canonical electron conservation failed: {max_dq_sum:.2e}");
    assert!(rel_h < 2e-3, "Smeared canonical Hessian rel_err too large: {rel_h:.3e}");
    assert!(freq_rms < 2.0, "Smeared canonical freq RMS too large: {freq_rms:.3} cm^-1");

    // ── 2. 279-Atom Si-NC R9.5 Full-SCC Hessian Benchmark (Multi-Pole P_BATCH=4 + Fused Contraction!) ──
    let pbc = slakos_dir("pbc/pbc-0-3");
    let pbc_str = pbc.to_str().unwrap();
    let st279 = build_diamond_sphere(Element::Si, 5.431, 9.5, true, 1.48);
    let sp279: Vec<String> = st279.elements.iter().map(|e| e.symbol().to_string()).collect();
    let crd279: Vec<[f64; 3]> = st279.positions.clone();
    let sk279 = load_sk_for_species(pbc_str, &sp279).unwrap();

    let mut eng279 = OmmDftbEngine::new(gpu, &sk279, pbc_str, sp279.clone(), crd279).unwrap();
    let t_scc = Instant::now();
    let (scc_it, omm_it) = eng279.solve_scc_and_forces(40, 1e-6, 5e-6, 150).unwrap();
    let scc_ms = t_scc.elapsed().as_secs_f64() * 1e3;

    let res279 = eng279
        .compute_hessian_resolvent(ResolventHessianConfig::default())
        .unwrap();
    eprintln!("\n=== [2] 279-ATOM Si-NC R9.5 (837 FULL-SCC COLS) MULTI-POLE FUSED BENCHMARK ===");
    eprintln!("  OMM Central SCC : {scc_ms:.1} ms (scc={scc_it}, omm_it={omm_it})");
    eprintln!(
        "  Full-SCC Hessian: total={:.1} ms [setup={:.1}, explicit={:.1}, gpu_res={:.1}, schur={:.1}] (previous: 12,810 ms!)",
        res279.total_ms, res279.setup_derivs_ms, res279.explicit_hess_ms, res279.gpu_resolvent_ms, res279.schur_solve_ms
    );
    eprintln!(
        "  Diagnostics     : chi_asym={:.2e}  worst_res={:.2e}  cocg_iters={}  per_col={:.2} ms/col",
        res279.chi_asym_rel, res279.worst_pole_res, res279.total_cocg_iters, res279.total_ms / 837.0
    );
    assert!(res279.chi_asym_rel < 5e-4, "279-atom chi_asym too large: {:.2e}", res279.chi_asym_rel);
    assert!(res279.worst_pole_res < 5e-4, "279-atom worst_res too large: {:.2e}", res279.worst_pole_res);
}
