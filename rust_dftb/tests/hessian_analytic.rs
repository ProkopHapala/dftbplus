//! Dense analytic SCC Hessian: parity with finite-difference SCC forces, symmetry reduction, the GPU
//! resolvent against the f64 reference, and "unconverged = error" checks of the OMM/resolvent route.
//! Finite differences use two steps with Richardson extrapolation, so their own O(h²) error is removed.

use rust_dftb::core::eigh::symmetric_eigh;
use rust_dftb::geometry::{build_armchair_ribbon, build_diamond_sphere, build_zigzag_ribbon, Element, NanoStructure, A_CC};
use rust_dftb::load_sk_for_species;
use rust_dftb::methods::dftb::dftb_cpu::{CpuSccResult, DftbCpu};
use rust_dftb::methods::dftb::forces::{parse_all_repulsive, RepulsiveSpline};
use rust_dftb::methods::dftb::hessian_dense::{compute_dense_hessian, DenseHessianConfig, DenseHessianResult};
use rust_dftb::methods::sparse::omm::OmmDftbEngine;
use rust_dftb::methods::sparse::resolvent::{contour_response_error, mobius_contour_poles, ResolventHessianConfig};
use rust_dftb::methods::sparse::{SparseBsr4Config, SparseBsr4Gpu};
use std::time::Instant;

fn slakos(sub: &str) -> String {
    let base = std::env::var("RUST_DFTB_SLAKOS_ROOT").unwrap_or_else(|_| "/home/prokophapala/SIMULATIONS/dftbplus/slakos".into());
    let p = std::path::Path::new(&base).join(sub);
    assert!(p.is_dir(), "SK directory missing: {}", p.display());
    p.to_str().unwrap().to_string()
}

fn split(st: &NanoStructure) -> (Vec<String>, Vec<[f64; 3]>) {
    (st.elements.iter().map(|e| e.symbol().to_string()).collect(), st.positions.clone())
}

/// Reproducible displacement noise (Å): removes symmetry and stationarity.
fn jiggle(crd: &mut [[f64; 3]], amp: f64) {
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    for c in crd.iter_mut() { for v in c.iter_mut() {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        *v += amp * (2.0 * (x >> 11) as f64 / (1u64 << 53) as f64 - 1.0);
    } }
}

/// Å. The FD error is LINEAR in the step (third derivative of the SK splines jumps at knots) and
/// extrapolates to the analytic Hessian: 1e-4 at 8e-3, 2e-5 at 2e-3, 2e-6 at 5e-4 (`diag_step_size_scan`).
const FD_STEP: f64 = 5e-4;

type Rep = Vec<Option<RepulsiveSpline>>;

/// Electron counts come from the SK files themselves: this also exercises the onsite parser.
fn cpu_state(dir: &str, sp: &[String], crd: &[[f64; 3]], kt: f64) -> (DftbCpu, CpuSccResult, Rep) {
    let sk = load_sk_for_species(dir, sp).unwrap();
    let mut uniq: Vec<String> = Vec::new();
    for s in sp { if !uniq.contains(s) { uniq.push(s.clone()); } }
    let rep = parse_all_repulsive(dir, &uniq, uniq.len()).unwrap();
    let mut cpu = DftbCpu::new(sk, sp.to_vec()).unwrap();
    cpu.use_broyden(0.2);
    cpu.set_smearing(kt);
    cpu.update_geometry(crd).unwrap();
    cpu.reset_charges();
    cpu.solve_scc(200, 1e-11).unwrap();
    let res = cpu.build_result();
    (cpu, res, rep)
}

fn fd_hessian(cpu: &mut DftbCpu, res0: &CpuSccResult, rep: &Rep, crd: &[[f64; 3]], h: f64, cols: &[usize]) -> Vec<f64> {
    let (n, dim) = (crd.len(), 3 * crd.len());
    let mut force = |c: &[[f64; 3]]| -> Vec<f64> {
        cpu.update_geometry(c).unwrap();
        cpu.set_charges(&res0.charges);
        cpu.solve_scc(200, 1e-11).unwrap();
        let r = cpu.build_result();
        let f = cpu.compute_forces(&r, rep).unwrap();
        (0..n).flat_map(|i| (0..3).map(move |d| (i, d))).map(|(i, d)| f.total(i, d)).collect()
    };
    let mut out = vec![0.0; dim * dim];
    for &col in cols {
        let mut diff = |s: f64| -> Vec<f64> {
            let (mut p, mut m) = (crd.to_vec(), crd.to_vec());
            p[col / 3][col % 3] += s;
            m[col / 3][col % 3] -= s;
            let (fp, fm) = (force(&p), force(&m));
            fp.iter().zip(&fm).map(|(a, b)| -(a - b) / (2.0 * s)).collect()
        };
        let (d1, d2) = (diff(h), diff(2.0 * h));
        for r in 0..dim { out[r * dim + col] = (4.0 * d1[r] - d2[r]) / 3.0; }
    }
    out
}

fn rel(a: &[f64], b: &[f64]) -> f64 {
    (a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>() / b.iter().map(|y| y * y).sum::<f64>()).sqrt()
}

fn freqs(h: &[f64], sp: &[String]) -> Vec<f64> {
    let dim = 3 * sp.len();
    let m: Vec<f64> = sp.iter().flat_map(|s| { let m: f64 = match s.as_str() { "H" => 1.00794, "C" => 12.0107, "N" => 14.0067, "O" => 15.9994, "Si" => 28.0855, _ => panic!("mass of {s}") }; [m; 3] }).collect();
    let mw = nalgebra::DMatrix::from_fn(dim, dim, |i, j| 0.5 * (h[i * dim + j] + h[j * dim + i]) / (m[i] * m[j]).sqrt());
    symmetric_eigh(mw).unwrap().0.iter().map(|&e| e.signum() * e.abs().sqrt() * 2720.211).collect()
}

fn max_df(a: &[f64], b: &[f64]) -> f64 { a.iter().zip(b).skip(6).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max) }

/// Acoustic sum rule: translating the whole cluster leaves forces unchanged.
fn asr(r: &DenseHessianResult, n: usize) -> f64 {
    let dim = 3 * n;
    (0..dim).flat_map(|i| (0..3).map(move |d| (i, d))).map(|(i, d)| (0..n).map(|a| r.hess_scc[i * dim + 3 * a + d]).sum::<f64>().abs()).fold(0.0, f64::max)
}

fn check_fd(tag: &str, dir: &str, sp: Vec<String>, crd: Vec<[f64; 3]>, kt: f64, tol: f64) {
    let (mut cpu, res, rep) = cpu_state(dir, &sp, &crd, kt);
    let r = compute_dense_hessian(&cpu, &res, &rep, DenseHessianConfig { sym_tol: 0.0, ..Default::default() }).unwrap();
    let t = Instant::now();
    let fd = fd_hessian(&mut cpu, &res, &rep, &crd, FD_STEP, &(0..3 * sp.len()).collect::<Vec<_>>());
    let (e, e_fixv) = (rel(&r.hess_scc, &fd), rel(&r.hess_fixv, &fd));
    let df = max_df(&freqs(&r.hess_scc, &sp), &freqs(&fd, &sp));
    let dqsum = (0..3 * sp.len()).map(|c| (0..sp.len()).map(|b| r.dq_scc[b * 3 * sp.len() + c]).sum::<f64>().abs()).fold(0.0, f64::max);
    eprintln!("[{tag}] N={} kT={kt} gap={:.3} eV | rel err vs FD {e:.2e} (without SCC screening {e_fixv:.2e}) max|dfreq|={df:.4} cm^-1 | sum rule {:.1e} chi_asym {:.1e} |sum dQ| {dqsum:.1e} | analytic {:.1} ms, FD {:.0} ms",
        sp.len(), r.gap * 27.2114, asr(&r, sp.len()), r.chi_asym_rel, r.total_ms, t.elapsed().as_secs_f64() * 1e3);
    assert!(e < tol, "{tag}: rel err {e:.3e} >= {tol:.1e}");
    assert!(e_fixv > 10.0 * e, "{tag}: screening is not exercised (fixV err {e_fixv:.2e})");
    assert!(dqsum < 1e-8, "{tag}: charge not conserved {dqsum:.2e}");
}

#[test]
fn sk_onsite_occupations_from_fixed_columns() {
    for (set, el, q0, us) in [
        ("pbc/pbc-0-3", "Si", 4.0, 0.247609), ("pbc/pbc-0-3", "C", 4.0, 0.364302), ("pbc/pbc-0-3", "H", 1.0, 0.4195),
        ("matsci-0-3", "Si", 4.0, 0.5731), ("matsci-0-3", "H", 1.0, 0.4195), ("matsci-0-3", "O", 6.0, 0.4954),
        ("mio/mio-1-1", "C", 4.0, 0.3647), ("mio/mio-1-1", "N", 5.0, 0.4309), ("mio/mio-1-1", "O", 6.0, 0.4954), ("mio/mio-1-1", "H", 1.0, 0.4195),
    ] {
        let sk = load_sk_for_species(&slakos(set), &[el.to_string()]).unwrap();
        let p = &sk.onsite[el];
        eprintln!("{set} {el}: q0={} U={} e_s={} e_p={}", p.q0, p.u_hubbard, p.e_s, p.e_p);
        assert!((p.q0 - q0).abs() < 1e-12, "{set} {el}: q0={} expected {q0}", p.q0);
        assert!((p.u_hubbard - us).abs() < 2e-3, "{set} {el}: U={} expected {us}", p.u_hubbard);
    }
}

#[test]
fn dense_hessian_vs_fd_formamide() {
    // H, C, N, O with sizable charge transfer; geometry only needs to be sensible, not relaxed
    let sp: Vec<String> = ["C", "O", "N", "H", "H", "H"].iter().map(|s| s.to_string()).collect();
    let crd = vec![[0.0, 0.42, 0.02], [1.20, 0.23, -0.03], [-0.94, -0.56, 0.01], [-0.45, 1.44, 0.05], [-0.65, -1.53, -0.04], [-1.92, -0.33, 0.06]];
    check_fd("formamide", &slakos("mio/mio-1-1"), sp, crd, 0.0, 1e-5);
}

#[test]
fn dense_hessian_vs_fd_disilane() {
    let sp: Vec<String> = ["Si", "Si", "H", "H", "H", "H", "H", "H"].iter().map(|s| s.to_string()).collect();
    let mut crd = vec![[0.0, 0.0, 0.0], [0.0, 0.0, 2.35]];
    for (z, dz, ph) in [(0.0, -0.493, 0.0), (2.35, 0.493, 60.0f64)] {
        for k in 0..3 { let t = (ph + 120.0 * k as f64).to_radians(); crd.push([1.395 * t.cos(), 1.395 * t.sin(), z + dz]); }
    }
    jiggle(&mut crd, 0.05);
    check_fd("disilane", &slakos("pbc/pbc-0-3"), sp, crd, 0.0, 1e-5);
}

/// Diagnostic: which side limits the parity? Scans the FD step and the explicit-term step and prints the worst element.
#[test]
fn diag_step_size_scan() {
    let sp: Vec<String> = ["Si", "Si", "H", "H", "H", "H", "H", "H"].iter().map(|s| s.to_string()).collect();
    let mut crd = vec![[0.0, 0.0, 0.0], [0.0, 0.0, 2.35]];
    for (z, dz, ph) in [(0.0, -0.493, 0.0), (2.35, 0.493, 60.0f64)] {
        for k in 0..3 { let t = (ph + 120.0 * k as f64).to_radians(); crd.push([1.395 * t.cos(), 1.395 * t.sin(), z + dz]); }
    }
    jiggle(&mut crd, 0.05);
    let dim = 3 * sp.len();
    let (mut cpu, res, rep) = cpu_state(&slakos("pbc/pbc-0-3"), &sp, &crd, 0.0);
    let an = |cpu: &DftbCpu, h: f64| compute_dense_hessian(cpu, &res, &rep, DenseHessianConfig { sym_tol: 0.0, h_explicit: h }).unwrap().hess_scc;
    let a: Vec<_> = [1e-3, 1e-4, 1e-5].iter().map(|&h| an(&cpu, h)).collect();
    eprintln!("analytic h_explicit 1e-3 vs 1e-4: {:.2e}   1e-5 vs 1e-4: {:.2e}", rel(&a[0], &a[1]), rel(&a[2], &a[1]));
    let cols: Vec<usize> = (0..dim).collect();
    for h in [5e-4, 1e-3, 2e-3, 4e-3, 8e-3] {
        let fd = fd_hessian(&mut cpu, &res, &rep, &crd, h, &cols);
        let asym = rel(&(0..dim * dim).map(|k| fd[(k % dim) * dim + k / dim]).collect::<Vec<_>>(), &fd);
        let (k, d) = (0..dim * dim).map(|k| (k, (a[1][k] - fd[k]).abs())).fold((0, 0.0), |s, x| if x.1 > s.1 { x } else { s });
        eprintln!("FD h={h:.0e}: rel err {:.2e}  FD asymmetry {asym:.2e}  worst ({},{}) analytic {:.7} FD {:.7} diff {d:.1e}", rel(&a[1], &fd), k / dim, k % dim, a[1][k], fd[k]);
    }
}

/// 279 atoms: above the old 256-atom wrap of the CPU orbital→atom table. A few columns only (cost).
#[test]
fn dense_hessian_vs_fd_columns_si71() {
    fd_columns_nanocrystal(6.2, vec![0, 40, 212]);
}

#[test]
#[ignore = "279 atoms, ~1 min CPU; run explicitly"]
fn dense_hessian_vs_fd_columns_si279() {
    fd_columns_nanocrystal(9.5, vec![836]);
}

fn fd_columns_nanocrystal(r: f64, cols: Vec<usize>) {
    {
        let (sp, mut crd) = split(&build_diamond_sphere(Element::Si, 5.431, r, true, 1.48));
        jiggle(&mut crd, 0.02);
        let (mut cpu, res, rep) = cpu_state(&slakos("pbc/pbc-0-3"), &sp, &crd, 0.0);
        let a = compute_dense_hessian(&cpu, &res, &rep, DenseHessianConfig::default()).unwrap();
        assert_eq!(a.n_displaced, sp.len(), "jiggled cluster must have no symmetry");
        let fd = fd_hessian(&mut cpu, &res, &rep, &crd, FD_STEP, &cols);
        let dim = 3 * sp.len();
        let pick = |h: &[f64]| -> Vec<f64> { cols.iter().flat_map(|&c| (0..dim).map(move |r| (r, c))).map(|(r, c)| h[r * dim + c]).collect() };
        let e = rel(&pick(&a.hess_scc), &pick(&fd));
        eprintln!("[Si-NC N={}] {} FD columns: rel err {e:.2e} | analytic, all {dim} columns: {:.0} ms", sp.len(), cols.len(), a.total_ms);
        assert!(e < 1e-5, "N={}: rel err {e:.3e}", sp.len());
    }
}

#[test]
fn dense_hessian_vs_fd_smeared_ribbon() {
    let (sp, mut crd) = split(&build_armchair_ribbon(3, 4, true, false, A_CC));
    jiggle(&mut crd, 0.02);
    check_fd("smeared ribbon", &slakos("mio/mio-1-1"), sp, crd, 0.01, 1e-5);
}

#[test]
fn dense_hessian_symmetry_reduction_matches_full() {
    let (sp, crd) = split(&build_diamond_sphere(Element::Si, 5.431, 6.2, true, 1.48));
    for kt in [0.0, 0.01] {
        let (cpu, res, rep) = cpu_state(&slakos("pbc/pbc-0-3"), &sp, &crd, kt);
        let full = compute_dense_hessian(&cpu, &res, &rep, DenseHessianConfig { sym_tol: 0.0, ..Default::default() }).unwrap();
        let red = compute_dense_hessian(&cpu, &res, &rep, DenseHessianConfig::default()).unwrap();
        let e = rel(&red.hess_scc, &full.hess_scc);
        eprintln!("[symmetry] N={} kT={kt} displaced {} -> {} | rel diff {e:.2e} | {:.1} -> {:.1} ms", sp.len(), full.n_displaced, red.n_displaced, full.total_ms, red.total_ms);
        assert_eq!((full.n_displaced, red.n_displaced), (71, 8));
        assert!(e < 1e-7, "symmetry-reduced Hessian differs: {e:.2e}");
    }
}

fn omm_engine(dir: &str, sp: &[String], crd: &[[f64; 3]]) -> OmmDftbEngine {
    let gpu = SparseBsr4Gpu::new(SparseBsr4Config::default()).expect("GPU init");
    OmmDftbEngine::new(gpu, &load_sk_for_species(dir, sp).unwrap(), dir, sp.to_vec(), crd.to_vec()).unwrap()
}

/// f32 GPU resolvent against the f64 dense Hessian at 71 and 279 atoms (full spectrum, all columns).
#[test]
fn resolvent_vs_dense_reference_si71() {
    resolvent_vs_dense(6.2);
}

#[test]
#[ignore = "279 atoms, ~30 s of GPU + CPU; run explicitly, on a free GPU"]
fn resolvent_vs_dense_reference_si279() {
    resolvent_vs_dense(9.5);
}

fn resolvent_vs_dense(r: f64) {
    let dir = slakos("pbc/pbc-0-3");
    {
        let (sp, crd) = split(&build_diamond_sphere(Element::Si, 5.431, r, true, 1.48));
        let mut eng = omm_engine(&dir, &sp, &crd);
        eng.solve_scc_and_forces(40, 1e-7, 3e-6, 150).unwrap();
        let t = Instant::now();
        let dense_full = eng.compute_hessian_dense(0.0, DenseHessianConfig { sym_tol: 0.0, ..Default::default() }).unwrap();
        let wall_full = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let dense = eng.compute_hessian_dense(0.0, DenseHessianConfig::default()).unwrap();
        let wall = t.elapsed().as_secs_f64() * 1e3;
        let f_ref = freqs(&dense_full.hess_scc, &sp);
        eprintln!("[N={}] dense f64: all atoms wall {wall_full:.0} ms (Hessian {:.0}: geometry {:.0} pairs {:.0} blas {:.0} schur {:.0}) | {} inequivalent wall {wall:.0} ms (Hessian {:.0}) rel diff {:.1e}",
            sp.len(), dense_full.total_ms, dense_full.geometry_ms, dense_full.pairs_ms, dense_full.blas_ms, dense_full.schur_ms, dense.n_displaced, dense.total_ms, rel(&dense.hess_scc, &dense_full.hess_scc));
        for sym_tol in [0.0, 1e-4] {
            let g = eng.compute_hessian_resolvent(ResolventHessianConfig { sym_tol, ..Default::default() }).unwrap();
            let (e, df) = (rel(&g.hess_scc, &dense_full.hess_scc), max_df(&freqs(&g.hess_scc, &sp), &f_ref));
            eprintln!("    GPU resolvent 12 poles, displaced {:3}: {:.0} ms | rel err {e:.2e} max|dfreq| {df:.3} cm^-1", g.n_displaced, g.total_ms);
            assert!(e < 1e-3 && df < 2.0, "resolvent vs dense N={}: {e:.2e}, {df:.3} cm^-1", sp.len());
        }
    }
}

#[test]
fn smeared_resolvent_uses_consistent_state() {
    let (sp, crd) = split(&build_diamond_sphere(Element::Si, 5.431, 6.2, true, 1.48));
    let mut eng = omm_engine(&slakos("pbc/pbc-0-3"), &sp, &crd);
    eng.solve_scc_and_forces(40, 1e-7, 3e-6, 150).unwrap();
    let kt = 0.01;
    let d = eng.compute_hessian_dense(kt, DenseHessianConfig::default()).unwrap();
    let g = eng.compute_hessian_resolvent(ResolventHessianConfig { kt, n_poles: 16, cocg_tol: 1e-5, ..Default::default() }).unwrap();
    let e = rel(&g.hess_scc, &d.hess_scc);
    eprintln!("[smeared] kT={kt}: resolvent vs dense rel err {e:.2e} | {:.0} ms vs {:.0} ms", g.total_ms, d.total_ms);
    assert!(e < 1e-3, "smeared resolvent vs dense {e:.2e}");
}

/// The f32 OMM ground state against the dense f64 SCC (T=0), started both from the OMM charges and from neutral atoms.
#[test]
fn omm_ground_state_vs_dense() {
    let si71 = split(&build_diamond_sphere(Element::Si, 5.431, 6.2, true, 1.48));
    let ribbon = split(&build_zigzag_ribbon(4, 5, true, false, A_CC));
    for (name, sk, (sp, crd)) in [("Si71", "pbc/pbc-0-3", si71), ("zigzag ribbon", "mio/mio-1-1", ribbon)] {
        let mut eng = omm_engine(&slakos(sk), &sp, &crd);
        let (scc, steps) = eng.solve_scc_and_forces(40, 1e-7, 3e-6, 1000).unwrap();
        let (cpu, res) = eng.cpu_central_state(0.0).unwrap();
        let gap = (res.eigenvalues[cpu.n_occ] - res.eigenvalues[cpu.n_occ - 1]) * 27.2114;
        let mut cold = DftbCpu::new(load_sk_for_species(&slakos(sk), &sp).unwrap(), sp.clone()).unwrap();
        cold.use_broyden(0.2);
        cold.update_geometry(&crd).unwrap();
        let cold_res = cold.solve_scc(150, 1e-9).map(|_| cold.build_result());
        let rms = |a: &[f64], b: &[f64]| (a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f64>() / a.len() as f64).sqrt();
        let dq = rms(&eng.charges, &res.charges);
        eprintln!("[{name} N={}] {scc} charge iterations, {steps} orbital steps | dense gap {gap:.4} eV | charge rms error {dq:.2e} e | dense from neutral atoms: {}", sp.len(),
            match &cold_res { Ok(r) => format!("charges differ {:.1e}, energy differs {:.2e} Ha", rms(&r.charges, &res.charges), r.energy - res.energy), Err(e) => format!("{e}") });
        assert!(dq < 2e-3, "{name}: OMM charges off by {dq:.2e} e rms");
    }
}

#[test]
fn unconverged_is_an_error() {
    // Both limits must be reported: charge iterations (3) and orbital steps (5). They used to return Ok.
    // (A small-gap ribbon used to serve here as "metallic"; it has a 0.28 eV gap and now converges, see omm_ground_state_vs_dense.)
    let (sp, crd) = split(&build_diamond_sphere(Element::Si, 5.431, 6.2, true, 1.48));
    let mut eng = omm_engine(&slakos("pbc/pbc-0-3"), &sp, &crd);
    let e = eng.solve_scc_and_forces(3, 1e-7, 3e-6, 150).expect_err("3 SCC iterations cannot converge");
    eprintln!("Si71, max_scc=3: {e}");
    let mut eng = omm_engine(&slakos("pbc/pbc-0-3"), &sp, &crd);
    let e = eng.solve_scc_and_forces(40, 1e-7, 3e-6, 5).expect_err("5 orbital steps cannot converge");
    eprintln!("Si71, max_iter=5: {e}");
    eng.solve_scc_and_forces(40, 1e-7, 3e-6, 150).unwrap();
    let e = eng.compute_hessian_resolvent(ResolventHessianConfig { max_iter: 12, ..Default::default() }).err().expect("12 PCOCG iterations cannot converge");
    eprintln!("Si71, max_iter=12: {e}");
    let e = eng.compute_hessian_resolvent(ResolventHessianConfig { n_poles: 3, ..Default::default() }).err().expect("3 poles cannot resolve the gap");
    eprintln!("Si71, 3 poles: {e}");

    for gap_ev in [3.1, 1.2, 0.3, 0.1] {
        let gap = gap_ev / 27.2114;
        let err = |np| contour_response_error(&mobius_contour_poles(-0.6, 0.0, gap, np), -0.6, -0.5 * gap, 0.5 * gap, 2.0);
        eprintln!("contour response error, gap {gap_ev} eV: 12 poles {:.1e}  24 poles {:.1e}  48 poles {:.1e}", err(12), err(24), err(48));
    }
}
