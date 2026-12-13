//! Gate G: same-geometry Hessian parity (manifest §5 / review G1.5 / tasks D4).
//!
//! Frozen coordinates = sparse Gate F minimum (not each method's own min — that is Gate H).
//! Hessian is a **3-point FD of analytic forces**, not FD of energy:
//!   H[:, a] = −(F(R + h e_a) − F(R − h e_a)) / (2h)
//! Columns are independent. Do **not** write H[a, j] = H[j, a] and then claim
//! asymmetry is zero (Gate E tautology). η_asym = ||H − Hᵀ||_F / ||H||_F from H_raw.
//!
//! +h and −h each warm-start from the **same center q**, never −h from +h.
//! h = 0.01 Å (manifest also lists 0.02/0.05/0.10; h_ref is not in a sweep).
//!
//! Dense reference: same valence q0 and `compute_forces_from_dw` as G3.3.
//! Does not touch `qmqm/gpu_forces.cl`. No FIRE.

use nalgebra::{DMatrix, SymmetricEigen};
use rust_dftb::methods::dftb::forces::{compute_forces_from_dw, Forces};
use rust_dftb::methods::dftb::gamma::GammaTable;
use rust_dftb::methods::sparse::bsr4::{build_full_mask, dense_matmul, Bsr4Matrix};
use rust_dftb::methods::sparse::gpu_sparse::GpuBsrMatrix;
use rust_dftb::methods::sparse::harness::{require_sih_sk_dir, require_sparse_gpu};
use rust_dftb::methods::sparse::response::{IncidentResponse, TangentResponse};
use rust_dftb::methods::sparse::{GeomStep, SparseDftb};
use rust_dftb::qmqm::{
    Fragment, FragmentNeighborList, FragmentTemplate, MultiSystemSolver, SimpleMixer,
};
use rust_dftb::{load_sk_for_species, SkData};
use std::io::Write;

/// Sparse Gate F FIRE minimum (NVIDIA, 2026-09-10, **SparseDftb**). Si–H mean 1.477 Å, |F|≈9e-4.
fn gate_f_sih4_coords() -> Vec<[f64; 3]> {
    vec![
        [-0.000259, 0.302610, -0.000330],
        [1.463846, 0.107836, -0.013743],
        [-0.313014, 1.710702, 0.319181],
        [-0.601402, -0.575463, 1.023930],
        [-0.549074, -0.037178, -1.329038],
    ]
}

fn sih_bonds(coords: &[[f64; 3]]) -> Vec<f64> {
    let si = coords[0];
    (1..coords.len())
        .map(|i| {
            let d = [
                coords[i][0] - si[0],
                coords[i][1] - si[1],
                coords[i][2] - si[2],
            ];
            (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
        })
        .collect()
}

fn f_norm(forces: &[[f64; 3]]) -> f64 {
    forces
        .iter()
        .map(|f| f[0] * f[0] + f[1] * f[1] + f[2] * f[2])
        .sum::<f64>()
        .sqrt()
}

fn flatten_f(f: &[[f64; 3]]) -> Vec<f64> {
    f.iter().flat_map(|a| a.iter().copied()).collect()
}

/// cm⁻¹ per √(Ha/Å²/amu). √(E_h / (Å² amu)) / (2πc).
const HA_ANG_AMU_TO_CM: f64 = 2720.211;

struct DenseSccRef {
    q: Vec<f64>,
    density: DMatrix<f64>,
    edm: DMatrix<f64>,
    n_iter: usize,
}

fn dense_scc_valence(
    sk: &SkData,
    species: &[String],
    coords: &[[f64; 3]],
    q0: &[f64],
    q_init: Option<&[f64]>,
    mix: f64,
    tol: f64,
    max_iter: usize,
) -> DenseSccRef {
    let mut tmpl = FragmentTemplate::new(sk, species.to_vec(), coords.to_vec())
        .unwrap_or_else(|e| panic!("Gate G dense template at coords {coords:?}: {e}"));
    tmpl.q0 = q0.to_vec();
    let mut frag = Fragment::from_template(tmpl, coords.to_vec());
    if let Some(q) = q_init {
        assert_eq!(
            q.len(),
            frag.charges.len(),
            "Gate G dense q_init len {} != n_atom {}",
            q.len(),
            frag.charges.len()
        );
        frag.charges.copy_from_slice(q);
    }
    let gamma =
        GammaTable::from_sk_data(sk, species).unwrap_or_else(|e| panic!("Gate G dense gamma: {e}"));
    let n = coords.len() as f64;
    let centroid = coords.iter().fold([0.0; 3], |acc, c| {
        [acc[0] + c[0], acc[1] + c[1], acc[2] + c[2]]
    });
    let frag_neighbors = FragmentNeighborList::build(
        &vec![[centroid[0] / n, centroid[1] / n, centroid[2] / n]],
        10.0,
    );
    let mixer = SimpleMixer::new(mix);
    let mut solver = MultiSystemSolver::new(vec![frag], frag_neighbors, gamma, mixer);
    if let Some(q) = q_init {
        solver.charges.copy_from_slice(q);
        solver.scatter_charges();
    }
    solver.solve_scc(max_iter, tol).unwrap_or_else(|e| {
        panic!(
            "Gate G dense valence SCC failed: {e}  |r| mean={:.4} Å",
            sih_bonds(coords).iter().sum::<f64>() / 4.0
        )
    });
    let frag = &solver.fragments[0];
    let n_occ = (frag.n_electrons / 2.0).round() as usize;
    let c_occ = frag.eigenvectors.columns(0, n_occ);
    let density = &c_occ * c_occ.transpose() * 2.0;
    let mut edm = DMatrix::<f64>::zeros(frag.template.n_orbs, frag.template.n_orbs);
    for k in 0..n_occ {
        let c = frag.eigenvectors.column(k);
        let eps = frag.eigenvalues[k];
        edm += (2.0 * eps) * (&c * c.transpose());
    }
    DenseSccRef {
        q: frag.charges.clone(),
        density,
        edm,
        n_iter: solver.n_scc_iter,
    }
}

fn dense_forces(
    sk: &SkData,
    sk_dir: &str,
    species: &[String],
    coords: &[[f64; 3]],
    q0: &[f64],
    q_init: Option<&[f64]>,
) -> (DenseSccRef, Forces) {
    let scc = dense_scc_valence(sk, species, coords, q0, q_init, 0.5, 1e-5, 80);
    let f = compute_forces_from_dw(
        sk,
        species,
        coords,
        &scc.density,
        &scc.edm,
        &scc.q,
        q0,
        sk_dir,
    )
    .unwrap_or_else(|e| panic!("Gate G dense force failed: {e}"));
    (scc, f)
}

/// Unsymmetrized force Hessian. Column `a` from ±h on dof `a` only. Never copies the triangle.
fn force_hessian<E>(coords: &[[f64; 3]], h: f64, mut eval: E) -> DMatrix<f64>
where
    E: FnMut(&[[f64; 3]], usize) -> Vec<[f64; 3]>,
{
    let n_atom = coords.len();
    let n_dof = 3 * n_atom;
    let mut hess = DMatrix::<f64>::zeros(n_dof, n_dof);
    for a in 0..n_dof {
        let atom = a / 3;
        let xyz = a % 3;
        let mut rp = coords.to_vec();
        let mut rm = coords.to_vec();
        rp[atom][xyz] += h;
        rm[atom][xyz] -= h;
        let fp = eval(&rp, a);
        let fm = eval(&rm, a);
        assert_eq!(fp.len(), n_atom);
        assert_eq!(fm.len(), n_atom);
        let fp_f = flatten_f(&fp);
        let fm_f = flatten_f(&fm);
        for j in 0..n_dof {
            let hij = -(fp_f[j] - fm_f[j]) / (2.0 * h);
            assert!(
                hij.is_finite(),
                "Gate G: non-finite H[{j},{a}]={hij}  atom={atom} xyz={xyz} h={h}"
            );
            hess[(j, a)] = hij;
        }
        let col_rms = (0..n_dof)
            .map(|j| hess[(j, a)] * hess[(j, a)])
            .sum::<f64>()
            .sqrt()
            / (n_dof as f64).sqrt();
        eprintln!(
            "    col {a:2} atom {atom} xyz {xyz}  |F+|={:.3e}  |F-|={:.3e}  H_col_rms={col_rms:.4e}",
            f_norm(&fp), f_norm(&fm)
        );
    }
    hess
}

fn eta_asym(h: &DMatrix<f64>) -> f64 {
    let d = h - h.transpose();
    d.norm() / h.norm().max(1e-30)
}

fn h_sym(h: &DMatrix<f64>) -> DMatrix<f64> {
    0.5 * (h + h.transpose())
}

fn eigs_of(h: &DMatrix<f64>) -> (Vec<f64>, DMatrix<f64>) {
    let se = SymmetricEigen::new(h.clone());
    let mut idx: Vec<usize> = (0..se.eigenvalues.len()).collect();
    idx.sort_by(|&a, &b| se.eigenvalues[a].partial_cmp(&se.eigenvalues[b]).unwrap());
    let evals: Vec<f64> = idx.iter().map(|&i| se.eigenvalues[i]).collect();
    let mut vecs = DMatrix::<f64>::zeros(h.nrows(), h.ncols());
    for (c, &i) in idx.iter().enumerate() {
        vecs.set_column(c, &se.eigenvectors.column(i));
    }
    (evals, vecs)
}

fn mac(v: &DMatrix<f64>, w: &DMatrix<f64>, i: usize, j: usize) -> f64 {
    let a = v.column(i);
    let b = w.column(j);
    let num = a.dot(&b).powi(2);
    let den = a.dot(&a) * b.dot(&b);
    if den < 1e-30 {
        0.0
    } else {
        num / den
    }
}

fn subspace_overlap(v: &DMatrix<f64>, w: &DMatrix<f64>, i0: usize, i1: usize) -> f64 {
    let k = i1 - i0;
    if k == 0 {
        return 0.0;
    }
    let mut s = 0.0f64;
    for i in i0..i1 {
        for j in i0..i1 {
            s += v.column(i).dot(&w.column(j)).powi(2);
        }
    }
    s / k as f64
}

fn lambda_to_cm(l: f64) -> f64 {
    let mag = HA_ANG_AMU_TO_CM * l.abs().sqrt();
    if l < 0.0 {
        -mag
    } else {
        mag
    }
}

fn mass_weighted(h: &DMatrix<f64>, masses: &[f64]) -> DMatrix<f64> {
    let n = h.nrows();
    let mut mw = DMatrix::<f64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            mw[(i, j)] = h[(i, j)] / (masses[i / 3] * masses[j / 3]).sqrt();
        }
    }
    mw
}

fn gate_f_sih4_masses() -> [f64; 5] {
    [28.0855, 1.00784, 1.00784, 1.00784, 1.00784]
}

fn sorted_freqs_cm(h: &DMatrix<f64>, masses: &[f64]) -> Vec<f64> {
    eigs_of(&mass_weighted(&h_sym(h), masses))
        .0
        .into_iter()
        .map(lambda_to_cm)
        .collect()
}

fn write_hess_csv(path: &std::path::Path, h: &DMatrix<f64>, label: &str) {
    let mut f = std::fs::File::create(path)
        .unwrap_or_else(|e| panic!("Gate G: cannot write {}: {e}", path.display()));
    writeln!(
        f,
        "# Gate G {label} unsymmetrized force Hessian (Ha/Å²), row-major, n={}",
        h.nrows()
    )
    .unwrap();
    for i in 0..h.nrows() {
        let row: Vec<String> = (0..h.ncols())
            .map(|j| format!("{:.10e}", h[(i, j)]))
            .collect();
        writeln!(f, "{}", row.join(",")).unwrap();
    }
}

#[test]
fn test_gate_g_sih4_force_hessian_parity() {
    std::env::set_var("RUST_DFTB_SPARSE_ALGEBRA_VERBOSE", "0");
    let Some(_gpu) = require_sparse_gpu() else {
        return;
    };
    let sk_dir = require_sih_sk_dir();
    let species = vec!["Si".into(), "H".into(), "H".into(), "H".into(), "H".into()];
    let coords = gate_f_sih4_coords();
    let q0 = vec![4.0, 1.0, 1.0, 1.0, 1.0];
    let sk = load_sk_for_species(&sk_dir, &species).unwrap();
    let masses = [28.0855, 1.00784, 1.00784, 1.00784, 1.00784];
    let h = 0.01f64;
    let n_atom = species.len();
    let n_dof = 3 * n_atom;

    let bonds = sih_bonds(&coords);
    eprintln!("=== Gate G: unsymmetrized force Hessian at sparse Gate F geometry [SparseDftb] ===");
    eprintln!("  h = {h} Å  (FD of analytic F; not FD of E; H_raw not filled symmetrically)");
    eprintln!(
        "  Si–H = {:.4} {:.4} {:.4} {:.4} Å",
        bonds[0], bonds[1], bonds[2], bonds[3]
    );
    for (k, &r) in bonds.iter().enumerate() {
        assert!(
            (1.40..=1.55).contains(&r),
            "Gate G: frozen Si–H{} = {r:.4} Å is not the Gate F window",
            k + 1
        );
    }

    let mut eng = SparseDftb::new(sk.clone(), &sk_dir, species.clone(), coords.clone())
        .unwrap_or_else(|e| panic!("Gate G SparseDftb::new: {e}"));
    eng.scc(80, 1e-5)
        .unwrap_or_else(|e| panic!("Gate G sparse center SCC: {e}"));
    let e0 = eng.last_energy().clone();
    let f0 = eng
        .forces()
        .unwrap_or_else(|e| panic!("Gate G sparse center forces: {e}"));
    let q_center_sp = e0.q.clone();
    let fn0_sp = f_norm(&f0.forces);
    eprintln!("  sparse center: E_tot={:.10}  E_el={:.10}  E_rep={:.10}  |F|={fn0_sp:.3e}  n_scc={}  Tr(KS)={:.6}  r_scc={:.3e}  R_H={:.3e}",
        e0.e_tot, e0.e_el, e0.e_rep, e0.n_scc, e0.tr_ks, e0.r_scc, e0.r_h);
    assert!(
        e0.e_rep.abs() > 1e-4,
        "Gate G: E_rep={:.3e} ~0 — Spline missing",
        e0.e_rep
    );
    assert!(
        fn0_sp < 2e-3,
        "Gate G: frozen geometry is not near a sparse stationary point: |F|={fn0_sp:.3e}"
    );

    let (d0, fd0) = dense_forces(&sk, &sk_dir, &species, &coords, &q0, None);
    let q_center_dn = d0.q.clone();
    let fn0_dn = f_norm(&fd0.forces);
    eprintln!(
        "  dense  center: |F|={fn0_dn:.3e}  n_scc={}  (same coords; Gate H compares own minima)",
        d0.n_iter
    );
    let mut max_df0 = 0.0f64;
    for i in 0..n_atom {
        for c in 0..3 {
            max_df0 = max_df0.max((f0.forces[i][c] - fd0.forces[i][c]).abs());
        }
    }
    eprintln!("  center max|F_sp − F_dn|={max_df0:.3e}");

    eprintln!(
        "  --- sparse Hessian (30 analytic-F evals, SparseDftb, warm-start from center q) ---"
    );
    let h_sp = force_hessian(&coords, h, |xyz, a| {
        eng.set_q(&q_center_sp)
            .unwrap_or_else(|e| panic!("Gate G set_q dof {a}: {e}"));
        eng.set_coords(xyz)
            .unwrap_or_else(|e| panic!("Gate G set_coords dof {a}: {e}"));
        eng.scc(80, 1e-5)
            .unwrap_or_else(|err| panic!("Gate G sparse SCC at dof {a}: {err}"));
        eng.forces()
            .unwrap_or_else(|err| panic!("Gate G sparse F at dof {a}: {err}"))
            .forces
    });

    eprintln!("  --- dense Hessian (30 analytic-F evals, warm-start from center q) ---");
    let h_dn = force_hessian(&coords, h, |xyz, _a| {
        let (_scc, f) = dense_forces(&sk, &sk_dir, &species, xyz, &q0, Some(&q_center_dn));
        f.forces
    });

    let eta_sp = eta_asym(&h_sp);
    let eta_dn = eta_asym(&h_dn);
    let mut max_abs_sp = 0.0f64;
    let mut max_abs_dn = 0.0f64;
    let mut max_dh = 0.0f64;
    let mut worst = (0usize, 0usize);
    let mut fro_dh = 0.0f64;
    for i in 0..n_dof {
        for j in 0..n_dof {
            let a = h_sp[(i, j)].abs();
            let b = h_dn[(i, j)].abs();
            max_abs_sp = max_abs_sp.max(a);
            max_abs_dn = max_abs_dn.max(b);
            let d = (h_sp[(i, j)] - h_dn[(i, j)]).abs();
            fro_dh += d * d;
            if d > max_dh {
                max_dh = d;
                worst = (i, j);
            }
        }
    }
    let fro_dh = fro_dh.sqrt();
    let rel_f = fro_dh / h_dn.norm().max(1e-30);
    let rel_max = max_dh / max_abs_dn.max(1e-30);
    eprintln!("  η_asym sparse={eta_sp:.4e}  dense={eta_dn:.4e}  (from H_raw; not after filling H[j,i]=H[i,j])");
    eprintln!("  ||H_sp||_F={:.4e}  ||H_dn||_F={:.4e}  max|H_sp|={max_abs_sp:.4e}  max|H_dn|={max_abs_dn:.4e}", h_sp.norm(), h_dn.norm());
    eprintln!("  max|ΔH|={max_dh:.4e}  at ({},{})  rel_max={rel_max:.3e}  ||ΔH||_F/||H_dn||_F={rel_f:.3e}", worst.0, worst.1);
    // Translation null space of H_raw (any geometry). Finite |F| does not excuse ||Ht||.
    let nt = (n_atom as f64).sqrt();
    for axis in 0..3 {
        let mut nsp = 0.0f64;
        let mut ndn = 0.0f64;
        for row in 0..n_dof {
            let mut asp = 0.0f64;
            let mut adn = 0.0f64;
            for i in 0..n_atom {
                asp += h_sp[(row, i * 3 + axis)] / nt;
                adn += h_dn[(row, i * 3 + axis)] / nt;
            }
            nsp += asp * asp;
            ndn += adn * adn;
        }
        eprintln!(
            "  ||H t_{axis}|| sparse={:.4e}  dense={:.4e}  (unit translation; study vs h/SCC)",
            nsp.sqrt(),
            ndn.sqrt()
        );
    }

    let out_dir = {
        let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../debug/sparse_review");
        std::fs::create_dir_all(&p).unwrap_or_else(|e| panic!("Gate G: cannot create {p:?}: {e}"));
        p
    };
    write_hess_csv(&out_dir.join("gate_g_h_sparse.csv"), &h_sp, "sparse");
    write_hess_csv(&out_dir.join("gate_g_h_dense.csv"), &h_dn, "dense");
    eprintln!("REVIEW: {}", out_dir.join("gate_g_h_sparse.csv").display());
    eprintln!("REVIEW: {}", out_dir.join("gate_g_h_dense.csv").display());

    let hs_sp = h_sym(&h_sp);
    let hs_dn = h_sym(&h_dn);
    let (ev_sp, vec_sp) = eigs_of(&hs_sp);
    let (ev_dn, vec_dn) = eigs_of(&hs_dn);
    eprintln!("  Cartesian H_sym eigenvalues (Ha/Å²), sorted — diagnostic, not a pass criterion:");
    eprintln!("    idx        λ_sp          λ_dn         Δλ       MAC");
    for i in 0..n_dof {
        let m = mac(&vec_sp, &vec_dn, i, i);
        eprintln!(
            "    {i:3}  {:+12.4e}  {:+12.4e}  {:+10.2e}  {m:.4}",
            ev_sp[i],
            ev_dn[i],
            ev_sp[i] - ev_dn[i]
        );
    }

    // Degenerate clusters: consecutive |Δλ|/max(|λ|,1e-4) < 0.05
    let mut i0 = 0usize;
    while i0 < n_dof {
        let mut i1 = i0 + 1;
        while i1 < n_dof {
            let scale = ev_dn[i1 - 1].abs().max(ev_dn[i1].abs()).max(1e-4);
            if (ev_dn[i1] - ev_dn[i1 - 1]).abs() / scale < 0.05 {
                i1 += 1;
            } else {
                break;
            }
        }
        if i1 - i0 >= 2 {
            let ov = subspace_overlap(&vec_sp, &vec_dn, i0, i1);
            eprintln!(
                "  subspace [{i0}..{i1}) overlap={ov:.4}  (near-degenerate; do not pair by index)"
            );
        }
        i0 = i1;
    }

    let mw_sp = mass_weighted(&hs_sp, &masses);
    let mw_dn = mass_weighted(&hs_dn, &masses);
    let (lm_sp, _) = eigs_of(&mw_sp);
    let (lm_dn, _) = eigs_of(&mw_dn);
    eprintln!("  mass-weighted frequencies (cm⁻¹; imaginary printed negative):");
    eprintln!("    idx     sparse      dense      Δν");
    for i in 0..n_dof {
        let a = lambda_to_cm(lm_sp[i]);
        let b = lambda_to_cm(lm_dn[i]);
        eprintln!("    {i:3}  {a:9.1}  {b:9.1}  {:+8.1}", a - b);
    }
    eprintln!("  six smallest |λ| of H_sym (rigid leakage diagnostic, not 'n_unstable ≤ 6'):");
    let mut abs_sp: Vec<(usize, f64)> = ev_sp
        .iter()
        .enumerate()
        .map(|(i, l)| (i, l.abs()))
        .collect();
    abs_sp.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    for k in 0..6.min(n_dof) {
        let i = abs_sp[k].0;
        eprintln!(
            "    sparse λ[{i}]={:+.4e}   dense λ[{i}]={:+.4e}",
            ev_sp[i], ev_dn[i]
        );
    }

    // Honest asserts. Keep red if the physics disagrees. Do not symmetrize to kill η_asym.
    assert!(eta_sp.is_finite() && eta_dn.is_finite());
    assert!(
        eta_sp < 0.05,
        "Gate G: sparse η_asym={eta_sp:.3e} — H_raw is not approximately symmetric (analytic F is not a gradient, or FD/SCC noise). Do not fix by copying H[j,i]=H[i,j]."
    );
    assert!(
        eta_dn < 0.05,
        "Gate G: dense η_asym={eta_dn:.3e} — same check on the f64 reference Hessian"
    );
    // Manifest: <5% for ordinary Hessian / modes at identical geometry.
    assert!(
        rel_f < 0.05 || max_dh < 1e-3,
        "Gate G: sparse vs dense Hessian  ||ΔH||_F/||H||_F={rel_f:.3e}  max|ΔH|={max_dh:.3e} (target 5% rel or 1e-3 abs). worst=({},{})",
        worst.0, worst.1
    );
    eprintln!("  Gate G: H_raw unsymmetrized; η_asym and ||ΔH|| printed. Awaiting USER confirmation; not marked done.");
}

fn require_cold_reference_env() {
    for key in [
        "RUST_DFTB_VIB_DMUPD",
        "RUST_DFTB_VIB_LITE",
        "RUST_DFTB_VIB_LINEAR",
        "RUST_DFTB_WARM_K",
    ] {
        assert!(
            std::env::var_os(key).is_none(),
            "unset {key} for cold references"
        );
    }
}

#[test]
fn test_gate_g_independent_response() {
    let dir = require_sih_sk_dir();
    let coords = gate_f_sih4_coords();
    let species = vec!["Si".to_string(), "H".into(), "H".into(), "H".into(), "H".into()];
    require_cold_reference_env();
    let sk = load_sk_for_species(&dir, &species).expect("Gate G SK");
    let mut eng = SparseDftb::new(sk, &dir, species, coords.clone()).expect("Gate G SiH4");
    eng.set_geom_step(GeomStep::BoldXtrDmm);
    eng.scc(80, 1e-5).expect("central SCC");
    let f0 = eng.forces().expect("center forces").forces;
    eng.snapshot_electronic_state().expect("central snapshot");

    let mut previous: Vec<DMatrix<f64>> = Vec::new();
    let mut worst = 0.0f64;
    for h in [0.02, 0.01] {
        let mut matrices = Vec::new();
        for mode in ["cold", "fixed", "bold"] {
            let raw = force_hessian(&coords, h, |xyz, a| {
                eng.restore_central_state().expect("center restore");
                eng.set_coords(xyz).expect("set displacement");
                if mode != "bold" {
                    eng.forget_projector();
                }
                let result = if mode == "fixed" {
                    eng.scc_fixedq()
                } else {
                    eng.scc(80, 1e-5)
                };
                result.unwrap_or_else(|e| panic!("{mode} h={h} col={a}: {e}"));
                eng.forces()
                    .unwrap_or_else(|e| panic!("{mode} h={h} col={a} force: {e}"))
                    .forces
            });
            assert!(
                raw.iter().all(|x| x.is_finite()) && raw.norm() > 0.0,
                "{mode} h={h} invalid response"
            );
            matrices.push(raw);
        }
        let freq = |m: &DMatrix<f64>| sorted_freqs_cm(m, &gate_f_sih4_masses());
        let reference = freq(&matrices[0]);
        for (i, m) in matrices.iter().enumerate() {
            let rel = (m - &matrices[0]).norm() / matrices[0].norm();
            let f = freq(m);
            let rms = (f[6..]
                .iter()
                .zip(&reference[6..])
                .map(|(x, y)| (x - y).powi(2))
                .sum::<f64>()
                / 9.0)
                .sqrt();
            let mode = ["cold", "fixed", "bold"][i];
            for axis in 0..3 {
                let j = (axis + 1) % 3;
                let k = (axis + 2) % 3;
                let mut t = nalgebra::DVector::<f64>::zeros(m.nrows());
                let mut r = t.clone();
                let mut df = t.clone();
                for (a, x) in coords.iter().enumerate() {
                    t[3 * a + axis] = 1.;
                    r[3 * a + j] = -x[k];
                    r[3 * a + k] = x[j];
                    df[3 * a + j] = -f0[a][k];
                    df[3 * a + k] = f0[a][j];
                }
                let tr = (m * &t).norm() / t.norm();
                let rot = (m * &r + df).norm() / r.norm();
                assert!(
                    tr.is_finite() && rot.is_finite(),
                    "{mode} axis={axis} h={h} tr={tr} rot={rot}"
                );
                eprintln!("{mode} axis={axis} h={h} translation={tr:e} rotation={rot:e}");
            }
            eprintln!(
                "{mode} h={h} raw asym={:.5e} rel_vs_cold={rel:.5e} rms_cm={rms:.3} freq={f:.1?}",
                eta_asym(m)
            );
            if !previous.is_empty() {
                eprintln!(
                    "{mode} relative step change={:.5e}",
                    (m - &previous[i]).norm() / m.norm()
                );
            }
            if i == 2 {
                worst = worst.max(rel).max(eta_asym(m));
            }
        }
        previous = matrices;
    }
    assert!(
        worst < 0.05,
        "Gate G bold vs cold raw Frobenius/asymmetry worst={worst:e}"
    );
}

#[test]
#[ignore]
fn test_response_locality() {
    let xyz_path = std::env::var("RUST_DFTB_XYZ").expect("set RUST_DFTB_XYZ for response locality");
    let mol = rust_dftb::parse_xyz(&xyz_path)
        .unwrap_or_else(|e| panic!("response locality parse {xyz_path}: {e}"));
    assert!(
        mol.coords.len() <= 64,
        "response locality n_atom={} > 64",
        mol.coords.len()
    );
    require_cold_reference_env();
    let dir = require_sih_sk_dir();
    let species = mol.species.clone();
    let coords = mol.coords.clone();
    let sk = load_sk_for_species(&dir, &species).expect("response locality SK");
    let mut eng = SparseDftb::new(sk, &dir, species, coords.clone()).expect("response locality engine");
    eng.scc(80, 1e-5).expect("response locality central SCC");
    eng.snapshot_electronic_state()
        .expect("response locality central snapshot");

    let atom_spec = std::env::var("RUST_DFTB_RESPONSE_ATOMS")
        .expect("set comma-separated zero-based RUST_DFTB_RESPONSE_ATOMS");
    let moved_atoms: Vec<usize> = atom_spec
        .split(',')
        .map(|s| {
            s.trim()
                .parse::<usize>()
                .unwrap_or_else(|e| panic!("bad RUST_DFTB_RESPONSE_ATOMS entry '{s}': {e}"))
        })
        .collect();
    assert!(
        !moved_atoms.is_empty(),
        "RUST_DFTB_RESPONSE_ATOMS must not be empty"
    );
    for &moved in &moved_atoms {
        assert!(
            moved < coords.len(),
            "moved atom {moved} outside n_atom={}",
            coords.len()
        );
    }

    for moved in moved_atoms {
        for fixed in [true, false] {
            let mut eval = |sign: f64| {
                let mut xyz = coords.clone();
                xyz[moved][0] += sign * 0.02;
                eng.restore_central_state().unwrap_or_else(|e| {
                    panic!("locality moved={moved} fixed={fixed} sign={sign} restore: {e}")
                });
                eng.set_coords(&xyz).unwrap_or_else(|e| {
                    panic!("locality moved={moved} fixed={fixed} sign={sign} set_coords: {e}")
                });
                eng.forget_projector();
                if fixed {
                    eng.scc_fixedq().unwrap_or_else(|e| {
                        panic!("locality moved={moved} fixed={fixed} sign={sign} fixedq: {e}")
                    });
                } else {
                    eng.scc(80, 1e-5).unwrap_or_else(|e| {
                        panic!("locality moved={moved} fixed={fixed} sign={sign} scc: {e}")
                    });
                }
                let (f, w, q) = eng.response_diagnostics().unwrap_or_else(|e| {
                    panic!("locality moved={moved} fixed={fixed} sign={sign} diagnostics: {e}")
                });
                (
                    [
                        eng.h_bsr()
                            .unwrap_or_else(|e| panic!("locality moved={moved} fixed={fixed} sign={sign} H: {e}"))
                            .clone(),
                        eng.s_bsr()
                            .unwrap_or_else(|e| panic!("locality moved={moved} fixed={fixed} sign={sign} S: {e}"))
                            .clone(),
                        eng.k_bsr().unwrap_or_else(|e| {
                            panic!("locality moved={moved} fixed={fixed} sign={sign} K: {e}")
                        }),
                        w,
                    ],
                    q,
                    f.forces,
                )
            };
            let plus = eval(1.0);
            let minus = eval(-1.0);

            let dist: Vec<f64> = coords
                .iter()
                .map(|x| {
                    (0..3)
                        .map(|c| (x[c] - coords[moved][c]).powi(2))
                        .sum::<f64>()
                        .sqrt()
                })
                .collect();
            let mut bins = vec![
                [0.0f64; 6];
                dist.iter().copied().fold(0., f64::max).ceil() as usize + 1
            ];
            let mut totals = [0.0f64; 6];
            for (l, (p, m)) in plus.0.iter().zip(&minus.0).enumerate() {
                assert_eq!(p.row_ptr, m.row_ptr);
                assert_eq!(p.col_idx, m.col_idx);
                for i in 0..coords.len() {
                    for b in p.row_ptr[i] as usize..p.row_ptr[i + 1] as usize {
                        let j = p.col_idx[b] as usize;
                        for lane in 16 * b..16 * b + 16 {
                            let v = (p.values[lane] as f64 - m.values[lane] as f64) / 0.04;
                            if l < 2 && i != moved && j != moved {
                                assert_eq!(
                                    v, 0.,
                                    "bare perturbation outside incident blocks moved={moved} i={i} j={j} lane={lane}"
                                );
                            }
                            bins[dist[i].max(dist[j]).ceil() as usize][l] += v * v;
                            totals[l] += v * v;
                        }
                    }
                }
            }
            for i in 0..coords.len() {
                let b = dist[i].ceil() as usize;
                let q = (plus.1[i] - minus.1[i]) / 0.04;
                let f = (0..3)
                    .map(|c| ((plus.2[i][c] - minus.2[i][c]) / 0.04).powi(2))
                    .sum::<f64>();
                bins[b][4] += q * q;
                totals[4] += q * q;
                bins[b][5] += f;
                totals[5] += f;
            }
            assert!(
                totals.iter().all(|x| x.is_finite() && *x > 0.),
                "moved={moved} fixed={fixed} totals={totals:?}"
            );
            eprintln!(
                "locality moved={moved} fixed={fixed} norms H0 S K W q_out F {:?}",
                totals.map(f64::sqrt)
            );
            let mut tail = [0.0; 6];
            for (r, bin) in bins.iter().enumerate().rev() {
                let fraction: [f64; 6] = std::array::from_fn(|l| tail[l] / totals[l]);
                eprintln!("outside {r} A: {fraction:.5?}");
                for l in 0..6 {
                    tail[l] += bin[l];
                }
            }
            for l in 0..6 {
                assert!(
                    (tail[l] - totals[l]).abs() <= 1e-12 * totals[l],
                    "binning mismatch {l} {tail:?} {totals:?}"
                );
            }
        }
    }
}

#[test]
fn test_incident_response() {
    require_cold_reference_env();
    let dir = require_sih_sk_dir();
    let coords = gate_f_sih4_coords();
    let species = vec!["Si".to_string(), "H".into(), "H".into(), "H".into(), "H".into()];
    let sk = load_sk_for_species(&dir, &species).expect("incident response SK");
    let mut eng = SparseDftb::new(sk, &dir, species, coords.clone()).expect("incident response SiH4");
    eng.scc(80, 1e-5).expect("incident response central SCC");
    eng.snapshot_electronic_state()
        .expect("incident response central snapshot");

    let n_atom = coords.len();
    let n = 4 * n_atom;
    let mask = build_full_mask(n_atom);
    let z0 = eng.z_bsr().expect("central Z");
    let h0 = eng.h_bsr().expect("central bare H").clone();
    let z0_dense = z0.to_dense();
    let h0_dense = h0.to_dense();
    let b0_dense = dense_matmul(n, &z0_dense, &h0_dense);
    let z0_full = Bsr4Matrix::from_dense(n_atom, &z0_dense, &mask).expect("central Z full BSR");
    let b0_full = Bsr4Matrix::from_dense(n_atom, &b0_dense, &mask).expect("central B full BSR");
    let (ds_dev, dh_dev, out_dev, primitive) = {
        let gpu = eng.gpu();
        let z_dev = GpuBsrMatrix::from_host(gpu, &z0_full).expect("upload Z");
        let b_dev = GpuBsrMatrix::from_host(gpu, &b0_full).expect("upload B");
        let ds_dev = GpuBsrMatrix::zero(gpu, &z_dev.struct_).expect("dS device");
        let dh_dev = GpuBsrMatrix::zero(gpu, &z_dev.struct_).expect("dH device");
        let out_dev = GpuBsrMatrix::zero(gpu, &z_dev.struct_).expect("dB device");
        let primitive = IncidentResponse::new(gpu, &z_dev, &b_dev, &ds_dev, &dh_dev, &out_dev)
            .expect("incident response primitive");
        (ds_dev, dh_dev, out_dev, primitive)
    };

    fn displaced_state(
        eng: &mut SparseDftb,
        coords: &[[f64; 3]],
        moved: usize,
        step: f64,
        sign: f64,
    ) -> (Bsr4Matrix, Bsr4Matrix, Bsr4Matrix) {
        let mut xyz = coords.to_vec();
        xyz[moved][0] += sign * step;
        eng.restore_central_state().unwrap_or_else(|e| {
            panic!("incident moved={moved} h={step} sign={sign} restore: {e}")
        });
        eng.set_coords(&xyz).unwrap_or_else(|e| {
            panic!("incident moved={moved} h={step} sign={sign} set_coords: {e}")
        });
        eng.forget_projector();
        eng.scc_fixedq().unwrap_or_else(|e| {
            panic!("incident moved={moved} h={step} sign={sign} fixedq: {e}")
        });
        let z = eng.z_bsr().unwrap_or_else(|e| {
            panic!("incident moved={moved} h={step} sign={sign} Z: {e}")
        });
        let h = eng
            .h_bsr()
            .unwrap_or_else(|e| panic!("incident moved={moved} h={step} sign={sign} H: {e}"))
            .clone();
        let s = eng
            .s_bsr()
            .unwrap_or_else(|e| panic!("incident moved={moved} h={step} sign={sign} S: {e}"))
            .clone();
        (z, h, s)
    }

    let fd_bare = |plus: &Bsr4Matrix,
                   minus: &Bsr4Matrix,
                   step: f64,
                   moved: usize,
                   label: &str|
     -> (Bsr4Matrix, Vec<f32>) {
        let pd = plus.to_dense();
        let md = minus.to_dense();
        for i in 0..n_atom {
            for j in 0..n_atom {
                if i == moved || j == moved {
                    continue;
                }
                for r in 0..4 {
                    for c in 0..4 {
                        let x = (i * 4 + r) * n + j * 4 + c;
                        assert_eq!(
                            pd[x] - md[x],
                            0.0,
                            "{label} non-incident response moved={moved} i={i} j={j} r={r} c={c}"
                        );
                    }
                }
            }
        }
        let deriv: Vec<f32> = pd
            .iter()
            .zip(&md)
            .map(|(p, m)| (*p - *m) / ((2.0 * step) as f32))
            .collect();
        (
            Bsr4Matrix::from_dense(n_atom, &deriv, &mask)
                .unwrap_or_else(|e| panic!("{label} derivative BSR: {e}")),
            deriv,
        )
    };
    let rel_err = |a: &[f32], b: &[f32]| {
        let num = a
            .iter()
            .zip(b)
            .map(|(x, y)| (*x as f64 - *y as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        let den = b
            .iter()
            .map(|x| (*x as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        num / den
    };

    for moved in [0usize, 1] {
        for step in [0.02f64, 0.01] {
            let (zp, hp, sp) = displaced_state(&mut eng, &coords, moved, step, 1.0);
            let (zm, hm, sm) = displaced_state(&mut eng, &coords, moved, step, -1.0);
            let (ds_bsr, ds_dense) = fd_bare(&sp, &sm, step, moved, "dS");
            let (dh_bsr, dh_dense) = fd_bare(&hp, &hm, step, moved, "dH");
            let gpu_dense = {
                let gpu = eng.gpu();
                ds_dev
                    .upload_values(gpu, &ds_bsr.values)
                    .expect("upload dS derivative");
                dh_dev
                    .upload_values(gpu, &dh_bsr.values)
                    .expect("upload dH derivative");
                primitive.apply(moved).expect("apply incident response");
                out_dev
                    .to_host(gpu)
                    .expect("read incident response")
                    .to_dense()
            };
            assert!(
                gpu_dense.iter().all(|x| x.is_finite()),
                "incident moved={moved} h={step} non-finite GPU response"
            );

            let ds_b = dense_matmul(n, &ds_dense, &b0_dense);
            let mut rhs = dh_dense.clone();
            for (x, v) in rhs.iter_mut().zip(&ds_b) {
                *x -= v;
            }
            let linear = dense_matmul(n, &z0_dense, &rhs);
            let err_linear = rel_err(&gpu_dense, &linear);

            let zp_dense = zp.to_dense();
            let hp_dense = hp.to_dense();
            let zm_dense = zm.to_dense();
            let hm_dense = hm.to_dense();
            let bp = dense_matmul(n, &zp_dense, &hp_dense);
            let bm = dense_matmul(n, &zm_dense, &hm_dense);
            let bfd: Vec<f32> = bp
                .iter()
                .zip(&bm)
                .map(|(p, m)| (*p - *m) / ((2.0 * step) as f32))
                .collect();
            let err_fd = rel_err(&gpu_dense, &bfd);
            eprintln!(
                "incident moved={moved} h={step} linear={err_linear:e} fd={err_fd:e}"
            );
            assert!(
                err_linear < 1e-5,
                "incident moved={moved} h={step} primitive linear error {err_linear:e}"
            );
            assert!(
                err_fd < 0.005,
                "incident moved={moved} h={step} finite-difference error {err_fd:e}"
            );
        }
    }
}

fn check_tangent_response(screened: bool) {
    require_cold_reference_env();
    let dir = require_sih_sk_dir();
    let coords = gate_f_sih4_coords();
    let species = vec!["Si".to_string(), "H".into(), "H".into(), "H".into(), "H".into()];
    let sk = load_sk_for_species(&dir, &species).expect("tangent response SK");
    let mut eng = SparseDftb::new(sk, &dir, species, coords.clone()).expect("tangent response SiH4");
    eng.set_tc2_tol(1e-6);
    eng.set_ns_tol(1e-6);
    eng.scc(80, 1e-5).expect("tangent response central SCC");
    let v0 = eng.last_energy().v.clone();
    let z0 = eng.z_bsr().expect("tangent central Z");
    let s0 = eng.s_bsr().expect("tangent central S").clone();
    let k0 = eng.k_bsr().expect("tangent central K");
    let hscc0 = eng.hscc_bsr().expect("tangent central H_scc");
    let xyzu0 = eng.response_xyzu().to_vec();
    let norb0 = eng.atom_n_orb().to_vec();
    eng.snapshot_electronic_state()
        .expect("tangent response central snapshot");
    let mut tangent = {
        let gpu = eng.gpu();
        TangentResponse::new(gpu, &z0, &s0, &k0, &hscc0).expect("tangent response workspace")
    };

    fn fixedq_state(
        eng: &mut SparseDftb,
        coords: &[[f64; 3]],
        moved: usize,
        sign: f64,
    ) -> (Bsr4Matrix, Bsr4Matrix, Bsr4Matrix, Bsr4Matrix, Bsr4Matrix, Vec<f64>) {
        let mut xyz = coords.to_vec();
        xyz[moved][0] += sign * 0.01;
        eng.restore_central_state().unwrap_or_else(|e| {
            panic!("tangent moved={moved} sign={sign} restore: {e}")
        });
        eng.set_coords(&xyz).unwrap_or_else(|e| {
            panic!("tangent moved={moved} sign={sign} set_coords: {e}")
        });
        eng.forget_projector();
        eng.scc_fixedq().unwrap_or_else(|e| {
            panic!("tangent moved={moved} sign={sign} fixedq: {e}")
        });
        let h0 = eng
            .h_bsr()
            .unwrap_or_else(|e| panic!("tangent moved={moved} sign={sign} H0: {e}"))
            .clone();
        let s = eng
            .s_bsr()
            .unwrap_or_else(|e| panic!("tangent moved={moved} sign={sign} S: {e}"))
            .clone();
        let hscc = eng
            .hscc_bsr()
            .unwrap_or_else(|e| panic!("tangent moved={moved} sign={sign} H_scc: {e}"));
        let k = eng
            .k_bsr()
            .unwrap_or_else(|e| panic!("tangent moved={moved} sign={sign} K: {e}"));
        let (_forces, w, qout) = eng
            .response_diagnostics()
            .unwrap_or_else(|e| panic!("tangent moved={moved} sign={sign} W: {e}"));
        (h0, s, hscc, k, w, qout)
    }

    fn cold_scc_state(
        eng: &mut SparseDftb,
        coords: &[[f64; 3]],
        moved: usize,
        sign: f64,
    ) -> (Bsr4Matrix, Bsr4Matrix, Vec<f64>) {
        let mut xyz = coords.to_vec();
        xyz[moved][0] += sign * 0.01;
        eng.restore_central_state().unwrap_or_else(|e| {
            panic!("screened reference moved={moved} sign={sign} restore: {e}")
        });
        eng.set_coords(&xyz).unwrap_or_else(|e| {
            panic!("screened reference moved={moved} sign={sign} set_coords: {e}")
        });
        eng.forget_projector();
        eng.scc(80, 1e-6).unwrap_or_else(|e| {
            panic!("screened reference moved={moved} sign={sign} SCC: {e}")
        });
        let k = eng
            .k_bsr()
            .unwrap_or_else(|e| panic!("screened reference moved={moved} sign={sign} K: {e}"));
        let (_forces, w, qout) = eng
            .response_diagnostics()
            .unwrap_or_else(|e| panic!("screened reference moved={moved} sign={sign} W: {e}"));
        (k, w, qout)
    }

    fn derivative(plus: &Bsr4Matrix, minus: &Bsr4Matrix, label: &str) -> Bsr4Matrix {
        assert_eq!(plus.row_ptr, minus.row_ptr, "{label} row_ptr mismatch");
        assert_eq!(plus.col_idx, minus.col_idx, "{label} col_idx mismatch");
        assert_eq!(plus.values.len(), minus.values.len(), "{label} values mismatch");
        let mut out = plus.clone();
        for (o, (p, m)) in out.values.iter_mut().zip(plus.values.iter().zip(&minus.values)) {
            *o = (*p - *m) / 0.02;
        }
        assert!(
            out.values.iter().all(|x| x.is_finite()),
            "{label} non-finite derivative"
        );
        out
    }

    fn shifted_incident(dh0: &Bsr4Matrix, ds: &Bsr4Matrix, v0: &[f64]) -> Bsr4Matrix {
        assert_eq!(dh0.row_ptr, ds.row_ptr, "dH0/dS row_ptr mismatch");
        assert_eq!(dh0.col_idx, ds.col_idx, "dH0/dS col_idx mismatch");
        let mut out = dh0.clone();
        for i in 0..dh0.n_atom {
            for b in dh0.row_ptr[i] as usize..dh0.row_ptr[i + 1] as usize {
                let j = dh0.col_idx[b] as usize;
                let shift = (0.5 * (v0[i] + v0[j])) as f32;
                for lane in 16 * b..16 * b + 16 {
                    out.values[lane] = dh0.values[lane] + shift * ds.values[lane];
                }
            }
        }
        out
    }

    fn subtract(a: &Bsr4Matrix, b: &Bsr4Matrix, label: &str) -> Bsr4Matrix {
        assert_eq!(a.row_ptr, b.row_ptr, "{label} row_ptr mismatch");
        assert_eq!(a.col_idx, b.col_idx, "{label} col_idx mismatch");
        let mut out = a.clone();
        for (o, (x, y)) in out.values.iter_mut().zip(a.values.iter().zip(&b.values)) {
            *o = *x - *y;
        }
        out
    }

    fn rel_values(a: &Bsr4Matrix, b: &Bsr4Matrix) -> f64 {
        assert_eq!(a.values.len(), b.values.len(), "relative-norm mask mismatch");
        let num = a
            .values
            .iter()
            .zip(&b.values)
            .map(|(x, y)| (*x as f64 - *y as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        let den = b
            .values
            .iter()
            .map(|x| (*x as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        num / den
    }

    fn atom_charges_bsr(m: &Bsr4Matrix, norb: &[u8]) -> Vec<f64> {
        assert_eq!(m.n_atom, norb.len(), "dP/norb length mismatch");
        let mut out = vec![0.0; m.n_atom];
        for (i, q) in out.iter_mut().enumerate() {
            let row = m.row_ptr[i] as usize..m.row_ptr[i + 1] as usize;
            let b = row
                .clone()
                .find(|&b| m.col_idx[b] as usize == i)
                .unwrap_or_else(|| panic!("atom_charges_bsr missing diagonal atom {i}"));
            let mut tr = 0.0;
            for r in 0..norb[i] as usize {
                tr += m.values[16 * b + r * 4 + r] as f64;
            }
            *q = 2.0 * tr;
        }
        out
    }

    fn vec_derivative(plus: &[f64], minus: &[f64]) -> Vec<f64> {
        assert_eq!(plus.len(), minus.len(), "q_out derivative length mismatch");
        plus.iter().zip(minus).map(|(p, m)| (p - m) / 0.02).collect()
    }

    fn rel_vec(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len(), "relative vector length mismatch");
        let num: f64 = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum();
        let den: f64 = b.iter().map(|x| x.powi(2)).sum();
        num.sqrt() / den.sqrt()
    }

    fn dense_norm(x: &[f32]) -> f64 {
        x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt()
    }

    let n = 4 * coords.len();
    let k0_dense = k0.to_dense();
    let s0_dense = s0.to_dense();
    let p0_dense = dense_matmul(n, &k0_dense, &s0_dense);
    for moved in [0usize, 1] {
        let plus = fixedq_state(&mut eng, &coords, moved, 1.0);
        let minus = fixedq_state(&mut eng, &coords, moved, -1.0);
        let dh0 = derivative(&plus.0, &minus.0, "dH0");
        let ds = derivative(&plus.1, &minus.1, "dS");
        let dhscc = derivative(&plus.2, &minus.2, "dH_scc fixedq input");
        let (dk_ref, dw_ref, dq_ref) = if screened {
            let plus_ref = cold_scc_state(&mut eng, &coords, moved, 1.0);
            let minus_ref = cold_scc_state(&mut eng, &coords, moved, -1.0);
            (
                derivative(&plus_ref.0, &minus_ref.0, "screened dK reference"),
                derivative(&plus_ref.1, &minus_ref.1, "screened dW reference"),
                vec_derivative(&plus_ref.2, &minus_ref.2),
            )
        } else {
            (
                derivative(&plus.3, &minus.3, "fixedq dK reference"),
                derivative(&plus.4, &minus.4, "fixedq dW reference"),
                vec_derivative(&plus.5, &minus.5),
            )
        };
        let dh = shifted_incident(&dh0, &ds, &v0);
        let field = subtract(&dhscc, &dh, "dH field");
        assert!(
            dh.values.iter().all(|x| x.is_finite()) && field.values.iter().all(|x| x.is_finite()),
            "tangent moved={moved} non-finite input derivative"
        );

        let (iterations, dk_pred, dp_pred, dw_pred) = {
            let gpu = eng.gpu();
            let iterations = if screened {
                tangent
                    .solve_screened(gpu, moved, &ds, &dh, &field, &xyzu0, &norb0)
                    .unwrap_or_else(|e| panic!("screened tangent moved={moved} solve: {e}"))
            } else {
                tangent
                    .solve(gpu, moved, &ds, &dh, &field)
                    .unwrap_or_else(|e| panic!("tangent moved={moved} solve: {e}"))
            };
            let dk_pred = tangent.dk().to_host(gpu).expect("read tangent dK");
            let dp_pred = tangent.dp().to_host(gpu).expect("read tangent dP");
            let dw_pred = tangent.dw().to_host(gpu).expect("read tangent dW");
            (iterations, dk_pred, dp_pred, dw_pred)
        };
        for (name, m) in [("dK", &dk_pred), ("dP", &dp_pred), ("dW", &dw_pred)] {
            assert!(
                m.values.iter().all(|x| x.is_finite()),
                "tangent moved={moved} non-finite predicted {name}"
            );
        }
        let err_k = rel_values(&dk_pred, &dk_ref);
        let err_w = rel_values(&dw_pred, &dw_ref);
        let dq_pred = atom_charges_bsr(&dp_pred, &norb0);
        assert!(
            dq_pred.iter().all(|x| x.is_finite()) && dq_ref.iter().all(|x| x.is_finite()),
            "tangent moved={moved} non-finite charge response pred={dq_pred:?} ref={dq_ref:?}"
        );
        let charge: f64 = dq_pred.iter().sum();
        let err_q = rel_vec(&dq_pred, &dq_ref);
        let dp_dense = dp_pred.to_dense();
        let dk_dense = dk_pred.to_dense();
        let dp_k = dense_matmul(n, &dp_dense, &k0_dense);
        let p_dk = dense_matmul(n, &p0_dense, &dk_dense);
        let lin: Vec<f32> = dp_k
            .iter()
            .zip(&p_dk)
            .zip(&dk_dense)
            .map(|((a, b), x)| *a + *b - *x)
            .collect();
        let idem = dense_norm(&lin) / dense_norm(&dk_dense);
        let field_norm = field
            .values
            .iter()
            .map(|x| (*x as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        eprintln!(
            "tangent screened={screened} moved={moved} iterations={iterations} dK={err_k:e} dW={err_w:e} dq={err_q:e} charge={charge:e} idem={idem:e} field_norm={field_norm:e}"
        );
        assert!(
            err_k < 0.01,
            "tangent moved={moved} dK relative error {err_k:e}"
        );
        assert!(
            err_w < 0.01,
            "tangent moved={moved} dW relative error {err_w:e}"
        );
        assert!(
            charge.abs() < 1e-4,
            "tangent moved={moved} charge derivative {charge:e}"
        );
        assert!(
            err_q < 0.01,
            "tangent moved={moved} charge-response relative error {err_q:e} pred={dq_pred:?} ref={dq_ref:?}"
        );
        assert!(
            idem < 1e-4,
            "tangent moved={moved} linearized idempotency {idem:e}"
        );
    }
}

#[test]
fn test_tangent_response() {
    check_tangent_response(false);
}

#[test]
fn test_screened_response() {
    check_tangent_response(true);
}

#[test]
fn test_response_force_columns() {
    require_cold_reference_env();
    let dir = require_sih_sk_dir();
    let coords = gate_f_sih4_coords();
    let species = vec!["Si".to_string(), "H".into(), "H".into(), "H".into(), "H".into()];
    let sk = load_sk_for_species(&dir, &species).expect("response force SK");
    let mut eng = SparseDftb::new(sk, &dir, species, coords.clone()).expect("response force SiH4");
    eng.set_tc2_tol(1e-6);
    eng.set_ns_tol(1e-6);
    eng.scc(80, 1e-5).expect("response force central SCC");
    let n3 = 3 * coords.len();
    let masses = gate_f_sih4_masses();

    fn restore_center(eng: &mut SparseDftb, coords: &[[f64; 3]], mode: &str, when: &str) {
        eng.restore_central_state()
            .unwrap_or_else(|e| panic!("response force {mode} {when} restore: {e}"));
        eng.set_coords(coords)
            .unwrap_or_else(|e| panic!("response force {mode} {when} set_coords: {e}"));
        eng.forget_projector();
        eng.scc(80, 1e-5)
            .unwrap_or_else(|e| panic!("response force {mode} {when} center SCC: {e}"));
    }

    for screened in [true, false] {
        let mode = if screened { "screened" } else { "fixed" };
        let mut out = vec![0.0; n3 * n3];
        eng.response_hessian_into(0.02, n3, screened, &mut out)
            .unwrap_or_else(|e| panic!("response force {mode}: {e}"));
        let raw = DMatrix::from_row_slice(n3, n3, &out);
        assert!(
            raw.iter().all(|x| x.is_finite()) && raw.norm() > 0.0,
            "response force {mode}: invalid raw Hessian"
        );
        restore_center(&mut eng, &coords, mode, "post-response");

        let reference = force_hessian(&coords, 0.02, |xyz, a| {
            eng.restore_central_state()
                .unwrap_or_else(|e| panic!("response force {mode} ref col={a} restore: {e}"));
            eng.set_coords(xyz)
                .unwrap_or_else(|e| panic!("response force {mode} ref col={a} set_coords: {e}"));
            eng.forget_projector();
            let result = if screened {
                eng.scc(80, 1e-5)
            } else {
                eng.scc_fixedq()
            };
            result.unwrap_or_else(|e| panic!("response force {mode} ref col={a} solve: {e}"));
            eng.forces()
                .unwrap_or_else(|e| panic!("response force {mode} ref col={a} forces: {e}"))
                .forces
        });

        restore_center(&mut eng, &coords, mode, "post-reference");

        let rel = (&raw - &reference).norm() / reference.norm();
        let asym = eta_asym(&raw);
        let f_raw = sorted_freqs_cm(&raw, &masses);
        let f_ref = sorted_freqs_cm(&reference, &masses);
        let rms = (f_raw[6..]
            .iter()
            .zip(&f_ref[6..])
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            / (f_raw.len() - 6) as f64)
            .sqrt();
        let maxsoft = f_raw[..6].iter().map(|x| x.abs()).fold(0.0f64, f64::max);
        let maxsoft_ref = f_ref[..6].iter().map(|x| x.abs()).fold(0.0f64, f64::max);
        eprintln!(
            "response force {mode}: rel={rel:.6e} asym={asym:.6e} rms_modes7_15={rms:.6e} cm maxabs_first6={maxsoft:.6e} ref_maxabs_first6={maxsoft_ref:.6e} freq_raw={f_raw:.3?} freq_ref={f_ref:.3?}"
        );
        assert!(
            rel < 0.005,
            "response force {mode}: relative Hessian error {rel:e}"
        );
        assert!(
            asym < 0.005,
            "response force {mode}: Hessian asymmetry {asym:e}"
        );
        assert!(
            rms < 2.0,
            "response force {mode}: modes 7..15 RMS frequency error {rms:e} cm-1"
        );
        assert!(
            maxsoft < 60.0,
            "response force {mode}: maximum first-six frequency magnitude {maxsoft:e} cm-1"
        );
    }
}
