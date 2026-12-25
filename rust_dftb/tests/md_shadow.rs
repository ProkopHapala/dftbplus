//! Which cheap electronic step survives molecular dynamics? f64, CPU only (does not touch the GPU).
//! Same start, same velocities, NVE velocity Verlet:
//!   scc    : full SCC every step (reference)
//!   bold   : previous K rotated by 2 commutator steps + McWeeny, then ONE diagonalization at its charges
//!   shadow : charges propagated by a Verlet equation (XL-BOMD), ONE diagonalization, exact forces
//!   refine : shadow, with the diagonalization replaced by ~10 matrix products on the previous orbitals

use nalgebra::DMatrix;
use rust_dftb::geometry::Element;
use rust_dftb::io::parse_xyz;
use rust_dftb::load_sk_for_species;
use rust_dftb::methods::dftb::dftb_cpu::DftbCpu;
use rust_dftb::methods::dftb::forces::{parse_all_repulsive, repulsive_energy, RepulsiveSpline};
use rust_dftb::qmqm::{GpuDftb, XlCharges};

const ACC: f64 = 0.262_549_963_947_555; // Ha/Å/amu -> Å/fs²
const KIN: f64 = 3.808_798_847_133_43; // amu Å²/fs² -> Ha
const MEV: f64 = 27211.386;

struct Sys { dir: String, sp: Vec<String>, crd: Vec<[f64; 3]>, mass: Vec<f64>, rep: Vec<Option<RepulsiveSpline>>, cpu: DftbCpu }

/// `name.xyz` from data/xyz with mio, or "Si:R" / "C:R": H-terminated nanocrystal of radius R Å. Suffix "@m": hydrogen mass m amu; "#k": velocity seed (used by `run`).
fn load(file: &str) -> Sys {
    let file = file.split('#').next().unwrap();
    let (file, mh) = file.split_once('@').map_or((file, None), |(f, m)| (f, Some(m.parse::<f64>().unwrap())));
    let base = std::env::var("RUST_DFTB_SLAKOS_ROOT").unwrap_or_else(|_| "/home/prokophapala/SIMULATIONS/dftbplus/slakos".into());
    let dir = format!("{base}/{}", if file.starts_with("Si:") { "pbc/pbc-0-3" } else { "mio/mio-1-1" });
    let (sp, crd) = match file.split_once(':') {
        Some((e, rad)) => { // an empty crystal (radius too small, all atoms pruned) must not pass as a system
            let (el, a, d) = if e == "Si" { (Element::Si, 5.431, 1.48) } else { (Element::C, 3.567, 1.09) };
            let n = rust_dftb::geometry::build_diamond_sphere(el, a, rad.parse().unwrap(), true, d);
            assert!(!n.positions.is_empty(), "{file}: no atoms left");
            (n.elements.iter().map(|e| e.symbol().to_string()).collect::<Vec<_>>(), n.positions.clone())
        }
        None => { let x = parse_xyz(&format!("{}/../data/xyz/{file}", env!("CARGO_MANIFEST_DIR"))).unwrap(); (x.species.clone(), x.coords.clone()) }
    };
    let mut u: Vec<String> = Vec::new();
    for s in &sp { if !u.contains(s) { u.push(s.clone()); } }
    let rep = parse_all_repulsive(&dir, &u, u.len()).unwrap();
    let cpu = DftbCpu::new(load_sk_for_species(&dir, &sp).unwrap(), sp.clone()).unwrap();
    let all = [Element::H, Element::C, Element::N, Element::O, Element::Si];
    let mass = sp.iter().map(|s| all.iter().find(|e| e.symbol() == s).unwrap_or_else(|| panic!("no mass for {s}")).mass()).zip(&sp).map(|(m, s)| if s == "H" { mh.unwrap_or(m) } else { m }).collect();
    Sys { dir, sp, crd, mass, rep, cpu }
}

/// Reproducible Maxwell-like velocities (Å/fs) at `t` K without net momentum.
fn velocities(mass: &[f64], t: f64, seed: u64) -> Vec<[f64; 3]> {
    let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ seed.wrapping_mul(0x1234_5678_9ABC_DEF1);
    let mut r = || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x >> 11) as f64 / (1u64 << 53) as f64 };
    let mut v: Vec<[f64; 3]> = mass.iter().map(|m| { let mut a = [0.0; 3]; for c in a.iter_mut() { *c = (0..12).map(|_| r()).sum::<f64>() - 6.0; *c /= m.sqrt(); } a }).collect();
    let mt: f64 = mass.iter().sum();
    for c in 0..3 { let p: f64 = v.iter().zip(mass).map(|(v, m)| v[c] * m).sum::<f64>() / mt; for a in v.iter_mut() { a[c] -= p; } }
    let s = (1.5 * mass.len() as f64 * 3.166_811_563e-6 * t / kinetic(&v, mass)).sqrt();
    for a in v.iter_mut() { for c in a.iter_mut() { *c *= s; } }
    v
}

/// Remove rigid rotation: a rotating crystal leaves the orbital frame and the preconditioner of its start orientation behind.
fn stop_rotation(x: &[[f64; 3]], v: &mut [[f64; 3]], mass: &[f64]) {
    use nalgebra::{Matrix3, Vector3};
    let mt: f64 = mass.iter().sum();
    let c = x.iter().zip(mass).fold(Vector3::zeros(), |a, (x, m)| a + Vector3::from(*x) * *m) / mt;
    let (mut l, mut i) = (Vector3::zeros(), Matrix3::zeros());
    for ((x, v), m) in x.iter().zip(v.iter()).zip(mass) { let r = Vector3::from(*x) - c; l += r.cross(&Vector3::from(*v)) * *m; i += (Matrix3::identity() * r.norm_squared() - r * r.transpose()) * *m; }
    let w = i.try_inverse().expect("inertia tensor") * l;
    for (x, v) in x.iter().zip(v.iter_mut()) { let u = w.cross(&(Vector3::from(*x) - c)); for k in 0..3 { v[k] -= u[k]; } }
}

fn kinetic(v: &[[f64; 3]], mass: &[f64]) -> f64 { v.iter().zip(mass).map(|(v, m)| 0.5 * m * KIN * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2])).sum() }

fn rms(a: &[f64], b: &[f64]) -> f64 { (a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f64>() / a.len() as f64).sqrt() }

fn full_scc(s: &mut Sys, q: &[f64]) -> (f64, Vec<[f64; 3]>, Vec<f64>) {
    s.cpu.set_charges(q);
    s.cpu.solve_scc(200, 1e-10).unwrap();
    let r = s.cpu.build_result();
    let f = s.cpu.compute_forces(&r, &s.rep).unwrap().forces.clone();
    (r.energy, f, r.charges)
}

/// −(∂(q[n]−n)/∂n)⁻¹ by central differences: 2 N_atom diagonalizations, once per trajectory.
fn kernel(s: &mut Sys, n: &[f64]) -> DMatrix<f64> {
    let (na, h) = (n.len(), 1e-3);
    let mut j = DMatrix::zeros(na, na);
    for b in 0..na {
        let mut side = |d: f64| { let mut m = n.to_vec(); m[b] += d; s.cpu.eval_carried_charges(&m, &s.rep).unwrap().2 };
        let (p, m) = (side(h), side(-h));
        for a in 0..na { j[(a, b)] = if a == b { 1.0 } else { 0.0 } - (p[a] - m[a]) / (2.0 * h); }
    }
    j.try_inverse().expect("charge Jacobian is singular")
}

/// The dense GPU recipe: η from 8, halved when ‖[K,H']‖ rises; two accepted steps; one McWeeny. Returns Mulliken charges.
fn bold(s: &Sys, k: &mut DMatrix<f64>, q: &[f64]) -> Vec<f64> {
    let (c, na) = (&s.cpu, q.len());
    let at: Vec<usize> = (0..na).flat_map(|a| std::iter::repeat(a).take(c.ctx.atom_n_orb[a] as usize)).collect();
    let v: Vec<f64> = (0..na).map(|a| (0..na).map(|b| c.gamma_mat[a * na + b] * (q[b] - c.q0[b])).sum()).collect();
    let h = DMatrix::from_fn(c.n_orbs, c.n_orbs, |i, j| c.h0[(i, j)] + 0.5 * c.s[(i, j)] * (v[at[i]] + v[at[j]]));
    let l = &c.cholesky_l;
    let hp = l.solve_lower_triangular(&l.solve_lower_triangular(&h).unwrap().transpose()).unwrap();
    let comm = |k: &DMatrix<f64>| { let kh = k * &hp; &kh - kh.transpose() };
    let (mut eta, mut acc, mut cm) = (8.0, 0, comm(k));
    while acc < 2 {
        let kc = &*k * &cm;
        let t = &*k - (&kc + kc.transpose()) * eta; // [K,[K,H]] = KC − CK, C antisymmetric
        let c2 = comm(&t);
        if c2.norm() < cm.norm() { *k = t; cm = c2; acc += 1; } else { eta *= 0.5; assert!(eta > 1e-3, "bold: no step lowers the commutator"); }
    }
    let k2 = &*k * &*k;
    *k = &k2 * 3.0 - &k2 * &*k * 2.0;
    let y = l.transpose().solve_upper_triangular(&*k).unwrap(); // L⁻ᵀ K; D S = 2 L⁻ᵀ K Lᵀ
    let mut out = vec![0.0; na];
    for i in 0..c.n_orbs { for m in 0..c.n_orbs { out[at[i]] += 2.0 * y[(i, m)] * l[(i, m)]; } }
    out
}

/// Turns the previous orbitals into orbitals of the new (H, S) with matrix products only: no rotations, no synchronization.
/// Each pass solves the occupied-virtual decoupling to first order (Newton), so the error goes e -> ~e². In the basis of the
/// previous orbitals: A = UᵀHU, R = 1 − UᵀSU, U <- U(1 + R/2 + X), X antisymmetric. The occupied-virtual block of X solves the
/// Sylvester equation A_oo X − X A_vv = −M; its diagonal part is divided out and `inner` fixed-point iterations treat the rest.
/// Pairs inside one block rotate only when well separated (this keeps A nearly diagonal; it does not change the density).
/// Returns (largest occupied-virtual rotation of the last pass, products n³·2 flop used, counting triangles and blocks).
fn refine(h: &DMatrix<f64>, sm: &DMatrix<f64>, u: &mut DMatrix<f64>, nocc: usize, passes: usize, inner: usize) -> (f64, f64) {
    let n = h.nrows();
    let (nv, fo) = (n - nocc, nocc as f64 / n as f64);
    let (mut worst, mut cost) = (0.0, 0.0);
    for _ in 0..passes {
        let (a, b) = (u.transpose() * (h * &*u), u.transpose() * (sm * &*u));
        cost += 3.0; // HU, SU; two symmetric halves
        let eps: Vec<f64> = (0..n).map(|i| a[(i, i)] / b[(i, i)]).collect();
        let r = DMatrix::identity(n, n) - &b;
        let m = DMatrix::from_fn(n, n, |i, j| a[(i, j)] + 0.5 * (eps[i] + eps[j]) * r[(i, j)]);
        let off = |o: usize, k: usize| DMatrix::from_fn(k, k, |i, j| if i == j { 0.0 } else { m[(o + i, o + j)] });
        let (aoo, avv) = (off(0, nocc), off(nocc, nv));
        let div = |y: DMatrix<f64>| DMatrix::from_fn(nocc, nv, |i, j| y[(i, j)] / (eps[nocc + j] - eps[i]));
        let mov = m.view((0, nocc), (nocc, nv)).into_owned();
        let mut x = div(mov.clone());
        for _ in 0..inner { x = div(&mov + &aoo * &x - &x * &avv); cost += fo * (1.0 - fo); }
        worst = x.amax();
        let e = DMatrix::from_fn(n, n, |i, j| 0.5 * r[(i, j)] + match (i < nocc, j < nocc) {
            (true, false) => x[(i, j - nocc)],
            (false, true) => -x[(j, i - nocc)],
            _ => { let de = eps[j] - eps[i]; if i != j && m[(i, j)].abs() < 0.1 * de.abs() { m[(i, j)] / de } else { 0.0 } }
        });
        *u += &*u * e;
        cost += 1.0;
    }
    // Occupied block: S-orthonormal to second order; the energy is first order in this error
    let c = u.columns(0, nocc).into_owned();
    let o = c.transpose() * (sm * &c);
    u.columns_mut(0, nocc).copy_from(&(&c * (DMatrix::identity(nocc, nocc) * 1.5 - o * 0.5)));
    (worst, cost + fo + 1.5 * fo * fo)
}

/// ONE pass from a guess `g` that is already good to second order in dt (orbitals carried like the charges, `XlOrbitals`).
/// All corrections are done in the frame of the guess, so H and S are applied once: HG, SG, GᵀHG, GᵀSG, one in-frame
/// second-order term, GE: about 5 products. Rotation inside a block is damped, never switched, to keep orbitals smooth in time.
/// Returns the largest occupied-virtual rotation.
fn refine_once<T: nalgebra::RealField + Copy>(h: &DMatrix<T>, sm: &DMatrix<T>, g: &DMatrix<T>, nocc: usize, inner: usize, eta: f64) -> (DMatrix<T>, f64) {
    let (n, half, c) = (h.nrows(), nalgebra::convert::<f64, T>(0.5), |x: f64| nalgebra::convert::<f64, T>(x));
    let (a, b) = (g.transpose() * (h * g), g.transpose() * (sm * g));
    let eps: Vec<T> = (0..n).map(|i| a[(i, i)] / b[(i, i)]).collect();
    let r = DMatrix::<T>::identity(n, n) - &b;
    let m = DMatrix::from_fn(n, n, |i, j| a[(i, j)] + half * (eps[i] + eps[j]) * r[(i, j)]);
    let moff = DMatrix::from_fn(n, n, |i, j| if i == j || (i < nocc) != (j < nocc) { T::zero() } else { m[(i, j)] });
    let k_of = |y: &DMatrix<T>| DMatrix::from_fn(n, n, |i, j| {
        let de = eps[j] - eps[i];
        if i == j { T::zero() } else if (i < nocc) != (j < nocc) { y[(i, j)] / de } else { m[(i, j)] * de / (de * de + c(eta * eta)) }
    });
    let mut k = k_of(&m);
    for _ in 0..inner {
        let kov = DMatrix::from_fn(n, n, |i, j| if (i < nocc) != (j < nocc) { k[(i, j)] } else { T::zero() });
        k = k_of(&(&m + &moff * &kov - &kov * &moff));
    }
    let worst = (0..nocc).flat_map(|i| (nocc..n).map(move |j| (i, j))).fold(0.0f64, |w, ij| w.max(nalgebra::try_convert::<T, f64>(k[ij]).unwrap().abs()));
    let e = &r * half + &k;
    let re = &r * &e;
    let q = (&e.transpose() * &e - &re - re.transpose()) * half; // (1+E)ᵀS(1+E) = 1 + 2q + O(3)
    (g + g * (e - q), worst)
}

/// Orbitals as dynamical variables: the same dissipative Verlet as `XlCharges`, applied to the coefficient matrix.
/// `short` uses the 4-term dissipation (reads 4 matrices per step instead of 7).
struct XlOrbitals { h: Vec<DMatrix<f64>>, last: DMatrix<f64>, short: bool }
impl XlOrbitals {
    fn new(u: &DMatrix<f64>) -> Self { Self { h: vec![u.clone(); 7], last: u.clone(), short: false } }
    fn advance(&mut self) -> DMatrix<f64> {
        let (kappa, alpha, c): (f64, f64, &[f64]) = if self.short { (1.69, 0.150, &[-2.0, 3.0, 0.0, -1.0]) } else { (1.82, 0.018, &[-6.0, 14.0, -8.0, -3.0, 4.0, -1.0]) };
        let mut g = &self.h[0] * 2.0 - &self.h[1] + (&self.last - &self.h[0]) * kappa;
        for (k, c) in c.iter().enumerate() { g += &self.h[k] * (alpha * c); }
        self.h.rotate_right(1); self.h[0] = g.clone(); g
    }
    /// The same purpose as `refresh` with matrix products only: Q = 1 + K + K²/2, K = m Δε/(Δε² + η²) inside the blocks. Q need not
    /// be exactly orthogonal, because the whole history gets it and the next step's R removes the rest.
    fn refresh_products(&mut self, h: &DMatrix<f64>, nocc: usize, eta: f64, north: usize) {
        let a = self.last.transpose() * h * &self.last;
        let n = a.nrows();
        let k = DMatrix::from_fn(n, n, |i, j| if i == j || (i < nocc) != (j < nocc) { 0.0 } else { let de = a[(j, j)] - a[(i, i)]; a[(i, j)] * de / (de * de + eta * eta) });
        let mut q = DMatrix::identity(n, n) + &k + &k * &k * 0.5;
        for _ in 0..north { let o = q.transpose() * &q; q = &q * (DMatrix::identity(n, n) * 1.5 - o * 0.5); } // Newton-Schulz: QᵀQ -> 1
        for m in self.h.iter_mut().chain([&mut self.last]) { *m = &*m * &q; }
    }
    /// Occupied and virtual blocks of UᵀHU made diagonal again; the SAME rotation for the whole history, so the dynamics
    /// does not notice. Rare (every ~25 steps), so its cost does not matter.
    fn refresh(&mut self, h: &DMatrix<f64>, nocc: usize) {
        let a = self.last.transpose() * h * &self.last;
        let n = a.nrows();
        let mut q = DMatrix::<f64>::zeros(n, n);
        for (o, k) in [(0, nocc), (nocc, n - nocc)] {
            let e = nalgebra::SymmetricEigen::new(a.view((o, o), (k, k)).into_owned());
            q.view_mut((o, o), (k, k)).copy_from(&e.eigenvectors);
        }
        for m in self.h.iter_mut().chain([&mut self.last]) { *m = &*m * &q; }
    }
}

/// Occupied orbitals only, for solids. The virtual space enters through ONE fixed matrix, made once per trajectory at the start geometry:
/// P = sum_v u_v u_v^T / (e_v - e_mid), cut to atom pairs closer than `rcut` (0 = no cut). e_mid = middle of the occupied band, so the
/// error of a step contracts by rho = (W/2)/(gap + W/2), W = occupied band width. `nit` Chebyshev-weighted steps per MD step.
/// `mask`: localized orbitals, coefficients farther than `rc` from the bond centre are zero (None = delocalized).
struct OccStep { dom: Vec<(Vec<usize>, DMatrix<f64>)>, edge: [f64; 3], p: DMatrix<f64>, rho: f64, fill: f64, mask: Option<DMatrix<f64>>, cfill: f64 }
/// Occupied space in localized orbitals: one trial orbital per bond (sp3 hybrids pointing at each other), projected and symmetrically
/// orthonormalized. Returns (orbitals, bond centres).
fn bond_orbitals(s: &Sys) -> (DMatrix<f64>, Vec<[f64; 3]>) {
    let (c, no) = (&s.cpu, s.cpu.n_occ);
    let (b, cen) = bond_hybrids(s);
    let occ = c.eigenvectors.columns(0, no);
    let w = occ.transpose() * (&c.s * &b);
    let e = nalgebra::SymmetricEigen::new(w.transpose() * &w);
    assert!(e.eigenvalues.min() > 0.05, "bond orbitals do not span the occupied space: {:.3}", e.eigenvalues.min());
    let m = &e.eigenvectors * DMatrix::from_diagonal(&e.eigenvalues.map(|x| 1.0 / x.sqrt())) * e.eigenvectors.transpose();
    (occ * (w * m), cen)
}
/// The trial orbitals of `bond_orbitals`, before projection. Needs no eigenvectors.
fn bond_hybrids(s: &Sys) -> (DMatrix<f64>, Vec<[f64; 3]>) {
    let (c, no) = (&s.cpu, s.cpu.n_occ);
    let na = s.crd.len();
    let first: Vec<usize> = (0..na).map(|a| c.orb_to_atom_lut.iter().position(|&x| x as usize == a).unwrap()).collect();
    let cov = |e: &str| match e { "H" => 0.4, "C" => 0.8, "Si" => 1.2, _ => panic!("no bond radius for {e}") };
    let (mut b, mut cen) = (Vec::new(), Vec::new());
    for i in 0..na { for j in 0..i {
        if s.sp[i] == "H" && s.sp[j] == "H" { continue; } // crowded surface hydrogens are not bonded
        let d: [f64; 3] = std::array::from_fn(|k| s.crd[j][k] - s.crd[i][k]);
        let l = d.iter().map(|x| x * x).sum::<f64>().sqrt();
        if l < 1.15 * (cov(&s.sp[i]) + cov(&s.sp[j])) {
            let mut v = nalgebra::DVector::<f64>::zeros(c.n_orbs);
            for (a, sg) in [(i, 1.0), (j, -1.0)] {
                v[first[a]] = 0.5;
                if c.ctx.atom_n_orb[a] == 4 { for (o, k) in [(1, 1), (2, 2), (3, 0)] { v[first[a] + o] = sg * 0.866 * d[k] / l; } } // order y, z, x
            }
            b.push(v); cen.push(std::array::from_fn(|k| 0.5 * (s.crd[i][k] + s.crd[j][k])));
        }
    } }
    assert_eq!(b.len(), no, "one orbital per bond expected");
    (DMatrix::from_columns(&b), cen)
}
impl OccStep {
    fn new(s: &Sys, rcut: f64) -> Self {
        let (c, no) = (&s.cpu, s.cpu.n_occ);
        let (e, n) = (&c.eigenvalues, c.n_orbs);
        let mid = 0.5 * (e[0] + e[no - 1]);
        let v = c.eigenvectors.columns(no, n - no).into_owned();
        let vd = DMatrix::from_fn(n, n - no, |i, j| v[(i, j)] / (e[no + j] - mid));
        let mut p = vd * v.transpose();
        let at = &c.orb_to_atom_lut;
        let mut kept = 0;
        for i in 0..n { for j in 0..n {
            let (a, b) = (s.crd[at[i] as usize], s.crd[at[j] as usize]);
            let d = (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt();
            if rcut > 0.0 && d > rcut { p[(i, j)] = 0.0; } else { kept += 1; }
        } }
        OccStep { dom: Vec::new(), edge: [mid, e[no], e[n - 1]], mask: None, cfill: 1.0, p, rho: 0.5 * (e[no - 1] - e[0]) / (e[no] - mid), fill: kept as f64 / (n * n) as f64 }
    }
    /// Cheap variant: only the first `exact` residuals contain the full multipliers L; later ones update the residual with diag(L) alone, i.e.
    /// T -= (H X - S X diag L), a column scaling instead of a dense product. Off-diagonal L then changes convergence, not the fixed point.
    /// Chebyshev weights per orbital: P(H - e_i S) has eigenvalues between f(e_c) and f(e_top), f(e) = (e - e_i)/(e - e_mid).
    /// `l0`: multipliers from outside (carried in time), None = from the guess. Returns (C, L of the result, first residual, largest off-diagonal L).
    fn step_diag<T: nalgebra::RealField + Copy>(&self, p: &DMatrix<T>, h: &DMatrix<T>, sm: &DMatrix<T>, g: &DMatrix<T>, nit: usize, exact: usize, l0: Option<DMatrix<T>>, cheap: bool, frame: Option<&DMatrix<T>>) -> (DMatrix<T>, DMatrix<T>, f64, f64) {
        let t = |x: f64| nalgebra::convert::<f64, T>(x);
        let f = |x: T| nalgebra::try_convert::<T, f64>(x).unwrap();
        let no = g.ncols();
        let one = DMatrix::<T>::identity(no, no);
        let (hc, sc) = (h * g, sm * g);
        let l = l0.unwrap_or_else(|| { let (a, r) = (g.transpose() * &hc, &one - g.transpose() * &sc); if cheap { return DMatrix::from_fn(no, no, |i, j| a[(i, j)] + r[(i, j)] * (a[(i, i)] + a[(j, j)]) * t(0.5)); } let ra = &r * &a; a + (&ra + ra.transpose()) * t(0.5) });
        let mut off = l.clone(); off.fill_diagonal(T::zero());
        let [mid, ec, et] = self.edge;
        let w = |k: usize, i: usize| { let e = f(l[(i, i)]); let (a, b) = ((ec - e) / (ec - mid), (et - e) / (et - mid)); 1.0 / (0.5 * (a + b) - 0.5 * (a - b).abs() * (std::f64::consts::PI * (k as f64 + 0.5) / nit as f64).cos()) };
        let (mut c, mut res, mut first) = (g.clone(), hc - sc * &l, 0.0);
        for k in 0..nit {
            let mut x = p * &res;
            if k == 0 { first = f(x.amax()); }
            for i in 0..no { let wi = t(w(k, i)); x.column_mut(i).scale_mut(wi); }
            c -= &x;
            if k + 1 == nit { break; }
            let sx = sm * &x;
            res -= h * &x;
            if k + 1 < exact { res += sx * &l; } else { for i in 0..no { let e = l[(i, i)]; let y = sx.column(i) * e; let mut q = res.column_mut(i); q += y; } }
        }
        let (a, r) = (c.transpose() * (h * &c), &one - c.transpose() * (sm * &c));
        let m = &one + &r * t(0.5) + &r * &r * t(0.375);
        let m = if cheap { &one + &r * t(0.5) } else { m }; // cheap: no dense product with R
        // frame = S0 C(start): turn the orbitals towards the start orbitals (first order), otherwise rotations inside the occupied block drift freely
        let m = match frame { Some(b) => { let o = c.transpose() * b; m + (&o - o.transpose()) * t(0.5) } None => m };
        let lam = m.transpose() * a * &m;
        (&c * m, lam, first, f(off.amax()))
    }
    /// Localized orbitals: `nit` steps on E = 2 Tr[(2 - O)(CtHC - sg O)] + 2 sg N, O = CtSC (Kim, Mauri, Galli), with C zero outside the mask.
    /// The minimum is well defined under the cut and needs no orthonormalization. `p` = P + C0C0t/(4(sg - e_mid)), sg = lowest virtual level:
    /// the second term corrects the norm and overlap of the orbitals. Returns C and the largest first correction.
    fn step_local(&self, p: &DMatrix<f64>, sg: f64, h: &DMatrix<f64>, sm: &DMatrix<f64>, g: &DMatrix<f64>, nit: usize, frame: Option<(&DMatrix<f64>, f64)>) -> (DMatrix<f64>, f64) {
        let m = self.mask.as_ref().unwrap();
        let one = DMatrix::<f64>::identity(g.ncols(), g.ncols());
        let (mut c, mut first) = (g.clone(), 0.0);
        for k in 0..nit {
            let w = 1.0 / (1.0 - self.rho * (std::f64::consts::PI * (k as f64 + 0.5) / nit as f64).cos());
            let (hc, sc) = (h * &c - sm * &c * sg, sm * &c);
            let (a, o) = (c.transpose() * &hc, c.transpose() * &sc);
            let t = hc * (&one * 2.0 - o) - sc * a;
            let x = if self.dom.is_empty() { (p * t.component_mul(m)).component_mul(m) } else { // each orbital with the inverse of its own region
                let mut x = DMatrix::zeros(t.nrows(), t.ncols());
                for (k, (ix, pk)) in self.dom.iter().enumerate() { let y = pk * nalgebra::DVector::from_iterator(ix.len(), ix.iter().map(|&i| t[(i, k)])); for (y, &i) in y.iter().zip(ix) { x[(i, k)] = *y; } }
                x
            };
            if k == 0 { first = x.amax(); }
            c -= x * w;
        }
        if let Some((b, pull)) = frame { let o = c.transpose() * b; let y = &c * ((&o - o.transpose()) * (0.5 * pull)); c += y.component_mul(m); }
        (c, first)
    }
    /// (D, W, energy beyond Tr DH) of that functional.
    fn local_density(sg: f64, h: &DMatrix<f64>, sm: &DMatrix<f64>, c: &DMatrix<f64>) -> (DMatrix<f64>, DMatrix<f64>, f64) {
        let r = DMatrix::<f64>::identity(c.ncols(), c.ncols()) - c.transpose() * (sm * c);
        let a = c.transpose() * (h * c);
        (c * (c + c * &r).transpose() * 2.0, c * (a + &r * (2.0 * sg)) * c.transpose() * 2.0, 2.0 * sg * r.norm_squared())
    }
    /// Returns S-orthonormal occupied orbitals and the residual norm (largest element of P G) of the first step.
    fn step<T: nalgebra::RealField + Copy>(&self, p: &DMatrix<T>, h: &DMatrix<T>, sm: &DMatrix<T>, g: &DMatrix<T>, nit: usize, frozen: bool) -> (DMatrix<T>, f64) {
        let t = |x: f64| nalgebra::convert::<f64, T>(x);
        let one = DMatrix::<T>::identity(g.ncols(), g.ncols());
        let (mut c, mut first) = (g.clone(), 0.0);
        let mut lam = None;
        let cut = |x: DMatrix<T>| match &self.mask { Some(m) => x.zip_map(m, |x, m| if m == 0.0 { T::zero() } else { x }), None => x };
        for k in 0..nit {
            let w = 1.0 / (1.0 - self.rho * (std::f64::consts::PI * (k as f64 + 0.5) / nit as f64).cos());
            let (hc, sc) = (h * &c, sm * &c);
            if lam.is_none() || !frozen {
                let (a, r) = (c.transpose() * &hc, &one - c.transpose() * &sc);
                let ra = &r * &a;
                lam = Some(a + (&ra + ra.transpose()) * t(0.5));
            }
            let x = cut(p * cut(hc - sc * lam.as_ref().unwrap()));
            if k == 0 { first = nalgebra::try_convert::<T, f64>(x.amax()).unwrap(); }
            c -= x * t(w);
        }
        let r = &one - c.transpose() * (sm * &c);
        let m = &one + &r * t(0.5) + &r * &r * t(0.375);
        (cut(&c * m), first)
    }
}

struct Traj { e: Vec<f64>, res: f64, df: f64, de: f64, crd: Vec<[f64; 3]>, diag: usize, ms: f64, rot: f64, gemm: f64, dead: usize }

fn run(file: &str, mode: &str, steps: usize, dt: f64, k0: Option<&DMatrix<f64>>) -> Traj {
    let mut s = load(file);
    let na = s.crd.len();
    let mut v = velocities(&s.mass, 300.0, file.split_once('#').map_or(0, |(_, k)| k.parse().unwrap()));
    if mode.ends_with("norot") { stop_rotation(&s.crd, &mut v, &s.mass); }
    s.cpu.use_broyden(0.2);
    s.cpu.update_geometry(&s.crd).unwrap();
    let q0 = s.cpu.q0.clone();
    let (_, mut f, mut q) = full_scc(&mut s, &q0);
    let mut kmat = { let r = s.cpu.build_result(); let y = s.cpu.cholesky_l.transpose() * r.eigenvectors.columns(0, s.cpu.n_occ); &y * y.transpose() };
    let mut u = s.cpu.eigenvectors.clone();
    let mut u_old = u.clone();
    let mut xo = XlOrbitals::new(&u);
    let mut occ: Option<OccStep> = None;
    let mut xlam: Option<XlOrbitals> = None;
    let mut turn: Option<DMatrix<f64>> = None;
    let mut turned = 0.0f64;
    let mut frame32: Option<DMatrix<f32>> = None;
    let mut frame_loc = DMatrix::<f64>::zeros(0, 0);
    let mut xl = XlCharges::new(na, &q, k0.map(|k| k.transpose().as_slice().to_vec())).unwrap();
    let mut out = Traj { e: vec![], res: 0.0, df: 0.0, de: 0.0, crd: vec![], diag: 0, ms: 0.0, rot: 0.0, gemm: 0.0, dead: usize::MAX };
    for step in 0..steps {
        for i in 0..na { for c in 0..3 { let a = ACC * f[i][c] / s.mass[i]; v[i][c] += 0.5 * dt * a; s.crd[i][c] += dt * v[i][c]; } }
        let t = std::time::Instant::now();
        s.cpu.update_geometry(&s.crd).unwrap();
        let e;
        match mode {
            "scc" => { let r = full_scc(&mut s, &q); e = r.0; f = r.1; q = r.2; out.diag += s.cpu.n_scc_iter; }
            "bold" => {
                let n = bold(&s, &mut kmat, &q);
                let r = s.cpu.eval_carried_charges(&n, &s.rep).unwrap();
                out.res = f64::max(out.res, rms(&r.2, &n)); e = r.0; f = r.1.forces.clone(); q = n; out.diag += 1;
            }
            "shadow" => {
                let r = s.cpu.eval_carried_charges(xl.advance(), &s.rep).unwrap();
                match xl.feed(|i| r.2[i]) { Ok(x) => out.res = out.res.max(x), Err(_) => { out.dead = step; break; } }
                e = r.0; f = r.1.forces.clone(); q = r.2; out.diag += 1;
            }
            m if m.starts_with("refine") => { // "refine <passes> <inner> <extrapolate 0|1>"
                let p: Vec<usize> = m.split(' ').skip(1).map(|x| x.parse().unwrap()).collect();
                let n = xl.advance().to_vec();
                let h = s.cpu.hamiltonian_at(&n);
                let sm = s.cpu.s.clone();
                let guess = if p[2] == 1 { &u * 2.0 - &u_old } else { u.clone() };
                u_old = std::mem::replace(&mut u, guess);
                let (r, c) = refine(&h, &sm, &mut u, s.cpu.n_occ, p[0], p[1]);
                if !(r < 1.0) { out.dead = step; break; }
                out.rot = out.rot.max(r); out.gemm = c;
                let r = s.cpu.eval_carried_orbitals(&n, &h, &u, &s.rep).unwrap();
                match xl.feed(|i| r.2[i]) { Ok(x) => out.res = out.res.max(x), Err(_) => { out.dead = step; break; } }
                e = r.0; f = r.1.forces.clone(); q = r.2;
            }
            m if m.starts_with("occ") => { // "occ64|occ32 <Chebyshev steps> <rcut of P, A> <short 0|1> [<Lambda once per step 0|1> [<localization radius, A>]]"
                let p: Vec<f64> = m.split(' ').skip(1).filter(|&x| x != "norot").map(|x| x.parse().unwrap()).collect();
                let no = s.cpu.n_occ;
                if step == 0 {
                    let x = s.crd.clone(); // P belongs to the converged state at the start geometry
                    let x0: Vec<[f64; 3]> = (0..na).map(|i| std::array::from_fn(|c| x[i][c] - dt * v[i][c])).collect();
                    s.crd = x0; s.cpu.update_geometry(&s.crd).unwrap(); full_scc(&mut s, &q);
                    occ = Some(OccStep::new(&s, p[1]));
                    frame32 = Some((&s.cpu.s * s.cpu.eigenvectors.columns(0, no)).map(|x| x as f32));
                    if p.len() > 4 && !m.starts_with("occd") {
                        let (mut c, cen) = bond_orbitals(&s);
                        let at = s.cpu.orb_to_atom_lut.clone();
                        let m = DMatrix::from_fn(c.nrows(), no, |i, k| { let a = s.crd[at[i] as usize]; if (0..3).map(|d| (a[d] - cen[k][d]).powi(2)).sum::<f64>().sqrt() < p[4] { 1.0 } else { 0.0 } });
                        c.zip_apply(&m, |c, m| *c *= m);
                        let o = occ.as_mut().unwrap(); o.cfill = m.mean(); o.mask = Some(m);
                        xo = XlOrbitals::new(&c);
                    } else { xo = XlOrbitals::new(&s.cpu.eigenvectors.columns(0, no).into_owned()); }
                    s.crd = x; s.cpu.update_geometry(&s.crd).unwrap();
                    out.gemm = occ.as_ref().unwrap().fill; out.diag = (occ.as_ref().unwrap().cfill * 100.0 * steps as f64) as usize; // reported as diag/step = % of C kept
                }
                let o = occ.as_ref().unwrap();
                let n = xl.advance().to_vec();
                let h = s.cpu.hamiltonian_at(&n);
                xo.short = p[2] == 1.0;
                let g = xo.advance();
                let (c, r) = if m.starts_with("occd32") { // "occd32 <steps> <rcut> 0 <exact residuals> <L: 0 from guess, 1 carried>"
                    let f = |m: &DMatrix<f64>| m.map(|x| x as f32);
                    let l0 = if p[4] == 1.0 { xlam.as_mut().map(|x| f(&x.advance())) } else { None };
                    let (c, l, r, off) = o.step_diag::<f32>(&f(&o.p), &f(&h), &f(&s.cpu.s), &f(&g), p[0] as usize, p[3] as usize, l0, p.get(5) == Some(&1.0), frame32.as_ref().filter(|_| p.get(7).is_some_and(|&k| k > 0.0 && step % k as usize == 0)));
                    let l = l.map(|x| x as f64);
                    match xlam.as_mut() { Some(x) => x.last = l, None => xlam = Some(XlOrbitals::new(&l)) }
                    if p.get(6).is_some_and(|&k| k > 0.0 && step % k as usize == k as usize - 1) { // rotate the whole history so that L is diagonal again
                        let q = nalgebra::SymmetricEigen::new(xlam.as_ref().unwrap().last.clone()).eigenvectors;
                        for m in xo.h.iter_mut() { *m = &*m * &q; }
                        turn = Some(q);
                    }
                    if step % 400 == 399 { eprintln!("   off-diagonal L at step {step}: {off:.1e} Ha"); }
                    (c.map(|x| x as f64), r)
                } else if m.starts_with("occ32") {
                    let f = |m: &DMatrix<f64>| m.map(|x| x as f32);
                    let (c, r) = o.step::<f32>(&f(&o.p), &f(&h), &f(&s.cpu.s), &f(&g), p[0] as usize, p.get(3) == Some(&1.0));
                    (c.map(|x| x as f64), r)
                } else { o.step::<f64>(&o.p, &h, &s.cpu.s, &g, p[0] as usize, p.get(3) == Some(&1.0)) };
                if !(r < 1.0) { out.dead = step; break; }
                xo.last = c.clone(); if let Some(q) = turn.take() { xo.last = &c * q; }
                if let Some(k) = p.get(7).filter(|&&k| k < 0.0 && m.starts_with("occd")) { if step % (-k) as usize == (-k) as usize - 1 { // every matrix of the history turned to the frame on its own
                    let b = frame32.as_ref().unwrap().map(|x| x as f64);
                    for h in xo.h.iter_mut().chain([&mut xo.last]) { let o = h.transpose() * &b; let t = (&o - o.transpose()) * 0.5; turned = turned.max(t.amax()); let y = &*h * &t; *h += &y + &y * &t * 0.5; }
                    if step % 400 == 399 { eprintln!("   largest rotation removed so far {turned:.1e}"); }
                } } if step > 5 { out.rot = out.rot.max(r); }
                let mut u = DMatrix::zeros(s.cpu.n_orbs, s.cpu.n_orbs);
                u.columns_mut(0, no).copy_from(&c);
                let r = s.cpu.eval_carried_orbitals(&n, &h, &u, &s.rep).unwrap();
                match xl.feed(|i| r.2[i]) { Ok(x) => out.res = out.res.max(x), Err(_) => { out.dead = step; break; } }
                e = r.0; f = r.1.forces.clone(); q = r.2;
            }
            m if m.starts_with("loc") => { // "loc <steps> <range of P, A (0 = all)> <localization radius, A> <pull towards the start frame, 0..1>"
                let p: Vec<f64> = m.split(' ').skip(1).filter(|&x| x != "norot").map(|x| x.parse().unwrap()).collect();
                let no = s.cpu.n_occ;
                if step == 0 {
                    let mut o = OccStep::new(&s, 0.0);
                    let sg = o.edge[1];
                    let occ_c = s.cpu.eigenvectors.columns(0, no).into_owned();
                    o.p += &occ_c * occ_c.transpose() / (4.0 * (sg - o.edge[0]));
                    let at = s.cpu.orb_to_atom_lut.clone();
                    let near = |i: usize, y: &[f64; 3], rc: f64| { let a = s.crd[at[i] as usize]; (0..3).map(|d| (a[d] - y[d]).powi(2)).sum::<f64>().sqrt() < rc };
                    if p[1] > 0.0 { let pm = DMatrix::from_fn(at.len(), at.len(), |i, j| if near(i, &s.crd[at[j] as usize], p[1]) { o.p[(i, j)] } else { 0.0 }); o.p = pm; }
                    let (mut c, cen) = bond_orbitals(&s);
                    let mk = DMatrix::from_fn(c.nrows(), no, |i, k| if near(i, &cen[k], p[2]) { 1.0 } else { 0.0 });
                    c.component_mul_assign(&mk);
                    if p[1] == 0.0 { // Q = inverse of the full P, cut to the region of each orbital, then inverted there: M Q^-1 M is NOT the inverse of M Q M and overshoots
                        let qm = o.p.clone().try_inverse().unwrap();
                        o.dom = (0..no).map(|k| { let ix: Vec<usize> = (0..mk.nrows()).filter(|&i| mk[(i, k)] > 0.0).collect(); let m = DMatrix::from_fn(ix.len(), ix.len(), |a, b| qm[(ix[a], ix[b])]); let y = m.try_inverse().unwrap(); (ix, y) }).collect();
                    }
                    o.cfill = mk.mean(); o.mask = Some(mk);
                    let h = s.cpu.hamiltonian_at(&q);
                    let mut r = 0.0;
                    for _ in 0..30 { (c, r) = o.step_local(&o.p, sg, &h, &s.cpu.s, &c, 4, None); }
                    eprintln!("   [{file} {mode}] start: largest correction left {r:.1e}, 1 - CtSC up to {:.1e}, {:.0} % of C kept", (DMatrix::<f64>::identity(no, no) - c.transpose() * &s.cpu.s * &c).amax(), o.cfill * 100.0);
                    frame_loc = &s.cpu.s * &c; xo = XlOrbitals::new(&c); occ = Some(o);
                    out.gemm = occ.as_ref().unwrap().cfill;
                }
                let o = occ.as_ref().unwrap();
                let sg = o.edge[1];
                let n = xl.advance().to_vec();
                let h = s.cpu.hamiltonian_at(&n);
                let (c, r) = o.step_local(&o.p, sg, &h, &s.cpu.s, &xo.advance(), p[0] as usize, if p[3] > 0.0 { Some((&frame_loc, p[3])) } else { None });
                if !(r < 1.0) { out.dead = step; break; }
                if step > 5 { out.rot = out.rot.max(r); }
                let (d, w, de) = OccStep::local_density(sg, &h, &s.cpu.s, &c);
                xo.last = c;
                let r = s.cpu.eval_carried_density(&n, d, w, &s.rep).unwrap();
                match xl.feed(|i| r.2[i]) { Ok(x) => out.res = out.res.max(x), Err(_) => { out.dead = step; break; } }
                e = r.0 + de; f = r.1.forces.clone(); q = r.2;
            }
            m if m.starts_with("xl64") || m.starts_with("xl32") => { // "xl32 <inner> <eta mHa> <refresh period> <short 0|1> [<products-only refresh, eta mHa> [<orthogonalization passes>]]"
                let p: Vec<f64> = m.split(' ').skip(1).map(|x| x.parse().unwrap()).collect();
                let n = xl.advance().to_vec();
                let h = s.cpu.hamiltonian_at(&n);
                xo.short = p[3] == 1.0;
                if step > 0 && step % p[2] as usize == 0 { if p.len() > 4 { xo.refresh_products(&h, s.cpu.n_occ, p[4] * 1e-3, p.get(5).map_or(0, |&x| x as usize)); } else { xo.refresh(&h, s.cpu.n_occ); } }
                let (sm, g) = (s.cpu.s.clone(), xo.advance());
                let (nu, r) = if m.starts_with("xl32") {
                    let (nu, r) = refine_once::<f32>(&h.map(|x| x as f32), &sm.map(|x| x as f32), &g.map(|x| x as f32), s.cpu.n_occ, p[0] as usize, p[1] * 1e-3);
                    (nu.map(|x| x as f64), r)
                } else { refine_once::<f64>(&h, &sm, &g, s.cpu.n_occ, p[0] as usize, p[1] * 1e-3) };
                if !(r < 1.0) { out.dead = step; break; }
                xo.last = nu.clone(); out.rot = out.rot.max(r); out.gemm = 4.5 + 0.25 * p[0];
                let r = s.cpu.eval_carried_orbitals(&n, &h, &nu, &s.rep).unwrap();
                match xl.feed(|i| r.2[i]) { Ok(x) => out.res = out.res.max(x), Err(_) => { out.dead = step; break; } }
                e = r.0; f = r.1.forces.clone(); q = r.2;
            }
            _ => unreachable!(),
        }
        out.ms += t.elapsed().as_secs_f64() * 1e3;
        if std::env::var("MD_TRACE").is_ok() && step % 50 == 0 {
            let g = if mode == "scc" { (s.cpu.eigenvalues[s.cpu.n_occ] - s.cpu.eigenvalues[s.cpu.n_occ - 1]) * 27.2114 } else { f64::NAN };
            eprintln!("  trace {mode} step {step} gap {g:.2} eV, rotation so far {:.1e}, rms(q-n) so far {:.1e}, T {:.0} K", out.rot, out.res, kinetic(&v, &s.mass) / (1.5 * na as f64 * 3.166_811_563e-6));
        }
        for i in 0..na { for c in 0..3 { v[i][c] += 0.5 * dt * ACC * f[i][c] / s.mass[i]; } }
        out.e.push(e + repulsive_energy(&s.dir, &s.sp, &s.crd).unwrap() + kinetic(&v, &s.mass));
        if mode != "scc" && step % (steps / 10) == steps / 10 - 1 { // same geometry, converged SCC: error of energy and force
            let r = full_scc(&mut s, &q);
            let fm = r.1.iter().flatten().fold(0.0f64, |m, x| m.max(x.abs()));
            let d = r.1.iter().flatten().zip(f.iter().flatten()).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
            out.df = out.df.max(d / fm); out.de = out.de.max((e - r.0).abs());
        }
    }
    out.crd = s.crd;
    out
}

fn report(name: &str, mode: &str, t: &Traj, dt: f64, reference: Option<&Traj>) {
    if t.dead != usize::MAX { eprintln!("[{name:7}] {mode:15} FAILED at step {}", t.dead); return; }
    let n = t.e.len() as f64;
    let (mt, me) = ((n - 1.0) / 2.0, t.e.iter().sum::<f64>() / n);
    let (mut a, mut b) = (0.0, 0.0);
    for (i, e) in t.e.iter().enumerate() { a += (i as f64 - mt) * (e - me); b += (i as f64 - mt).powi(2); }
    let slope = a / b;
    let noise = (t.e.iter().enumerate().map(|(i, e)| (e - me - slope * (i as f64 - mt)).powi(2)).sum::<f64>() / n).sqrt();
    let dev = reference.map_or(0.0, |r| (r.crd.iter().flatten().zip(t.crd.iter().flatten()).map(|(x, y)| (x - y) * (x - y)).sum::<f64>() / r.crd.len() as f64).sqrt());
    eprintln!("[{name:7}] {mode:15} diag/step {:4.1} | drift {:+9.3} meV/atom/ps  fluctuation {:7.3} meV | vs SCC at same geometry: dE {:.1e} meV  dF {:6.3} % | max rms(q-n) {:.1e} | final RMSD {dev:.1e} A | max o-v rotation {:.1e}, {:.1} products | {:.2} ms/step on one core",
        t.diag as f64 / n, slope / dt * 1e3 * MEV / t.crd.len() as f64, noise * MEV, t.de * MEV, t.df * 100.0, t.res, t.rot, t.gemm, t.ms / n);
}

/// The carried-charge forces are the exact derivative of the carried-charge energy, far from self-consistency too.
#[test]
fn carried_charge_forces_match_finite_difference() {
    let mut s = load("formic_dimer.xyz");
    let n: Vec<f64> = s.cpu.q0.iter().enumerate().map(|(i, q)| q + 0.1 * ((i * 7 % 5) as f64 - 2.0) / 2.0).collect();
    s.cpu.update_geometry(&s.crd).unwrap();
    let (_, f, q) = s.cpu.eval_carried_charges(&n, &s.rep).unwrap();
    let (h, mut worst) = (1e-4, 0.0f64);
    for (i, c) in [(0, 0), (3, 1), (7, 2), (9, 0)] {
        let mut e = [0.0; 2];
        for (k, d) in [h, -h].into_iter().enumerate() {
            let mut x = s.crd.clone(); x[i][c] += d;
            s.cpu.update_geometry(&x).unwrap();
            e[k] = s.cpu.eval_carried_charges(&n, &s.rep).unwrap().0 + repulsive_energy(&s.dir, &s.sp, &x).unwrap();
        }
        worst = worst.max((f.forces[i][c] + (e[0] - e[1]) / (2.0 * h)).abs());
    }
    eprintln!("carried charges, rms(q-n)={:.2e}: worst |F - FD| {worst:.2e} Ha/A", rms(&q, &n));
    assert!(worst < 1e-5, "shadow force is not the derivative of the shadow energy: {worst:.2e} Ha/A");
}

fn compare(name: &str, file: &str, steps: usize, dt: f64) -> (f64, f64) {
    let k = { let mut s = load(file); s.cpu.use_broyden(0.2); s.cpu.update_geometry(&s.crd).unwrap(); let q0 = s.cpu.q0.clone(); let q = full_scc(&mut s, &q0).2; kernel(&mut s, &q) };
    let r = std::thread::scope(|sc| {
        let h: Vec<_> = [("scc", None), ("bold", None), ("shadow", None), ("shadow", Some(&k)), ("refine 2 1 0", Some(&k)), ("refine 3 1 0", Some(&k)), ("xl32 2 1e9 25 0", Some(&k)), ("xl32 2 1e9 25 1", Some(&k))].map(|(m, k)| sc.spawn(move || run(file, m, steps, dt, k))).into_iter().collect();
        h.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>()
    });
    for (t, l) in r.iter().zip(["scc", "bold+1diag", "shadow scalar", "shadow kernel", "refine 2 1 0", "refine 3 1 0", "xl32 2 1e9 25 0", "xl32 2 1e9 25 1"]) { report(name, l, t, dt, Some(&r[0])); }
    let span = |t: &Traj| t.e.iter().fold(f64::MIN, |a, &b| a.max(b)) - t.e.iter().fold(f64::MAX, |a, &b| a.min(b));
    (span(&r[0]), span(&r[3]).max(span(&r[4])))
}

#[test]
fn md_formic_dimer() {
    let (scc, shadow) = compare("formic", "formic_dimer.xyz", 400, 0.5);
    assert!(shadow < 2.0 * scc, "shadow MD energy span {shadow:.2e} Ha vs SCC {scc:.2e} Ha");
}

#[test]
#[ignore = "86 orbitals, run explicitly"]
fn md_guanine_cytosine() { compare("GC", "guanine-cytosine.xyz", 150, 0.5); }

/// f32 GPU: the same dynamics for a batch of replicas with different velocities. Short; prints cost against SCC.
fn gpu_md(name: &str, file: &str, batch: usize, steps: usize, dt: f64, products: bool) {
    let mut s = load(file);
    let na = s.crd.len();
    s.cpu.use_broyden(0.2);
    s.cpu.update_geometry(&s.crd).unwrap();
    let q0 = s.cpu.q0.clone();
    let q = full_scc(&mut s, &q0).2;
    let k = kernel(&mut s, &q).transpose().as_slice().to_vec();
    let mut x: Vec<[f64; 3]> = (0..batch).flat_map(|_| s.crd.clone()).collect();
    let mut v: Vec<[f64; 3]> = (0..batch).flat_map(|b| velocities(&s.mass, 300.0, b as u64)).collect();
    let mut eng = GpuDftb::new(load_sk_for_species(&s.dir, &s.sp).unwrap(), &s.dir, s.sp.clone(), x.clone(), batch).unwrap();
    eng.set_smearing(0.0);
    let qb: Vec<f64> = (0..batch).flat_map(|_| q.clone()).collect();
    eng.set_charges(&qb.iter().map(|&a| a as f32).collect::<Vec<_>>()).unwrap();
    let mut f = eng.eval(true).unwrap().forces.unwrap();
    let mut xl = XlCharges::new(na, &qb, Some(k)).unwrap();
    if products { eng.shadow_start().unwrap(); }
    eng.prof_reset();
    let (mut etot, mut ms, mut res) = (vec![Vec::new(); batch], 0.0, 0.0f64);
    for _ in 0..steps {
        for i in 0..batch * na { for c in 0..3 { v[i][c] += 0.5 * dt * ACC * f[3 * i + c] as f64 / s.mass[i % na]; x[i][c] += dt * v[i][c]; } }
        let t = std::time::Instant::now();
        let n: Vec<f32> = xl.advance().iter().map(|&a| a as f32).collect();
        let (en, fo, qn) = if products { eng.shadow_step(&x, &n).unwrap() } else {
        eng.set_coords(&x).unwrap(); // the purified K is not used here; keeping it costs an extra orthogonalization
        eng.set_charges(&n).unwrap();
        let ev = eng.eval(true).unwrap();
        (ev.energy, ev.forces.unwrap(), eng.read_q_new().unwrap()) };
        res = res.max(xl.feed(|i| qn[i] as f64).unwrap());
        ms += t.elapsed().as_secs_f64() * 1e3;
        f = fo;
        for i in 0..batch * na { for c in 0..3 { v[i][c] += 0.5 * dt * ACC * f[3 * i + c] as f64 / s.mass[i % na]; } }
        for b in 0..batch { etot[b].push(en[b] + kinetic(&v[b * na..(b + 1) * na], &s.mass)); }
    }
    // Last frame of the last replica against f64 at the same carried charges, and against SCC
    let b = batch - 1;
    let xb = x[b * na..].to_vec();
    s.cpu.update_geometry(&xb).unwrap();
    let last: Vec<f64> = { let mut q32 = vec![0.0; na]; let qn = eng.read_q_new().unwrap(); for a in 0..na { q32[a] = qn[b * na + a] as f64; } q32 };
    let r = full_scc(&mut s, &last);
    let fm = r.1.iter().flatten().fold(0.0f64, |m, x| m.max(x.abs()));
    let df = r.1.iter().flatten().zip(&f[3 * b * na..]).fold(0.0f64, |m, (a, b)| m.max((a - *b as f64).abs())) / fm;
    let t = std::time::Instant::now();
    eng.prof_report(&format!("shadow MD {name}, {steps} steps")); // RUST_DFTB_PROF=evt
    eng.set_coords(&x).unwrap();
    let scc = eng.scc(40, 1e-6).unwrap();
    eng.eval(true).unwrap();
    let ms_scc = t.elapsed().as_secs_f64() * 1e3;
    let (mut drift, mut noise) = (0.0f64, 0.0f64);
    for e in &etot {
        let w = steps / 5;
        let m = |r: &[f64]| r.iter().sum::<f64>() / r.len() as f64;
        drift = drift.max((m(&e[steps - w..]) - m(&e[..w])).abs() / ((steps - w) as f64 * dt * 1e-3));
        noise = noise.max(e.iter().fold(f64::MIN, |a, &b| a.max(b)) - e.iter().fold(f64::MAX, |a, &b| a.min(b)));
    }
    let name = if products { format!("{name} products") } else { name.to_string() };
    eprintln!("[GPU {name}] batch {batch}, {steps} steps of {dt} fs | worst replica: drift {:.3} meV/atom/ps, energy span {:.2} meV | dF vs f64 SCC {:.2} % | max rms(q-n) {res:.1e} | {:.2} ms/step shadow, {ms_scc:.2} ms/step SCC ({} iterations, warm) = {:.1}x",
        drift * MEV / na as f64, noise * MEV, df * 100.0, ms / steps as f64, scc.n_iters, ms_scc * steps as f64 / ms);
    // Below ~25 fs the window averages follow bond vibrations, not a drift; such runs only measure cost.
    assert!(steps as f64 * dt < 25.0 || drift * MEV / (na as f64) < 2.0, "GPU shadow MD drifts {:.2} meV/atom/ps", drift * MEV / na as f64);
}

#[test]
#[ignore = "uses the GPU for a few seconds"]
fn gpu_md_formic() { gpu_md("formic", "formic_dimer.xyz", 64, 200, 0.5, false); }

#[test]
#[ignore = "uses the GPU for a few seconds"]
fn gpu_md_gc() { gpu_md("GC", "guanine-cytosine.xyz", 32, 60, 0.5, false); }

#[test]
#[ignore = "GPU throughput, a few seconds"]
fn gpu_md_gc_batch256() { gpu_md("GC", "guanine-cytosine.xyz", 256, 10, 0.5, false); }

/// Same batches as the `_products` runs, with the eigensolver: reference for their drift.
#[test]
#[ignore = "uses the GPU for a few seconds"]
fn gpu_md_products_reference() { gpu_md("GC", "guanine-cytosine.xyz", 128, 60, 0.5, false); gpu_md("formic", "formic_dimer.xyz", 512, 200, 0.5, false); }

#[test]
#[ignore = "uses the GPU for a few seconds"]
fn gpu_md_gc_products() { gpu_md("GC", "guanine-cytosine.xyz", 128, 60, 0.5, true); }

#[test]
#[ignore = "uses the GPU for a few seconds"]
fn gpu_md_formic_products() { gpu_md("formic", "formic_dimer.xyz", 512, 200, 0.5, true); }

/// Longer than the orbital frame survives without refresh (~220 fs).
#[test]
#[ignore = "uses the GPU for a few seconds"]
fn gpu_md_formic_long() { gpu_md("formic", "formic_dimer.xyz", 64, 1500, 0.5, true); }

// ─── Coupled fragments: each water is its own quantum system and feels the carried charges of the other ───

struct Pair { s: [Sys; 2] }

impl Pair {
    /// Hydrogen-bonded pair, O–O 2.9 Å.
    fn new() -> Self {
        let (mut a, mut b) = (load("H2O.xyz"), load("H2O.xyz"));
        a.crd = vec![[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]];
        b.crd = vec![[2.9, 0.0, 0.0], [3.2, -0.55, 0.75], [3.2, -0.55, -0.75]];
        Pair { s: [a, b] }
    }

    fn gamma(&self, i: usize, j: usize) -> (f64, f64) { // γ [Ha/e²] and dγ/dR [Ha/e²/Å] between atom i of A and j of B
        const B: f64 = 1.889_726_133;
        let (a, b) = (&self.s[0], &self.s[1]);
        let r = (0..3).map(|c| (a.crd[i][c] - b.crd[j][c]).powi(2)).sum::<f64>().sqrt();
        let g = |r: f64| a.cpu.gamma_table.gamma(r * B, a.cpu.ctx.atom_species[i], b.cpu.ctx.atom_species[j]);
        (g(r), (g(r + 1e-4) - g(r - 1e-4)) / 2e-4)
    }

    fn set_v_ext(&mut self, n: &[f64]) {
        for i in 0..3 { self.s[0].cpu.v_ext[i] = (0..3).map(|j| self.gamma(i, j).0 * (n[3 + j] - self.s[1].cpu.q0[j])).sum(); }
        for j in 0..3 { self.s[1].cpu.v_ext[j] = (0..3).map(|i| self.gamma(i, j).0 * (n[i] - self.s[0].cpu.q0[i])).sum(); }
    }

    /// Total energy, forces and output charges at carried charges n of BOTH fragments: one diagonalization each.
    fn eval(&mut self, n: &[f64]) -> (f64, Vec<[f64; 3]>, Vec<f64>) {
        for s in self.s.iter_mut() { let c = s.crd.clone(); s.cpu.update_geometry(&c).unwrap(); }
        self.set_v_ext(n);
        let (mut e, mut f, mut q) = (0.0, vec![], vec![]);
        for (k, s) in self.s.iter_mut().enumerate() {
            let r = s.cpu.eval_carried_charges(&n[3 * k..3 * k + 3], &s.rep).unwrap();
            e += r.0 + repulsive_energy(&s.dir, &s.sp, &s.crd).unwrap(); f.extend(r.1.forces.clone()); q.extend(r.2);
        }
        let q0: Vec<f64> = self.s.iter().flat_map(|s| s.cpu.q0.clone()).collect();
        for i in 0..3 { for j in 0..3 {
            let d: Vec<f64> = (0..3).map(|c| self.s[0].crd[i][c] - self.s[1].crd[j][c]).collect();
            let r = d.iter().map(|x| x * x).sum::<f64>().sqrt();
            let (a, b) = (i, 3 + j);
            let (qi, qj, ni, nj) = (q[a] - q0[a], q[b] - q0[b], n[a] - q0[a], n[b] - q0[b]);
            let mut g = -(qi * nj + qj * ni - ni * nj) * self.gamma(i, j).1 / r;
            if i == 0 && j == 0 { // O–O Lennard-Jones of TIP3P: the fragments have no Pauli repulsion of their own
                let (eps, x) = (2.424e-4, (3.1506 / r).powi(6));
                e += 4.0 * eps * (x * x - x);
                g += 4.0 * eps * (12.0 * x * x - 6.0 * x) / (r * r);
            }
            for c in 0..3 { f[a][c] += g * d[c]; f[b][c] -= g * d[c]; }
        } }
        (e, f, q)
    }

    /// Self-consistent charges of both fragments together (reference).
    fn scc(&mut self) -> Vec<f64> {
        let mut n: Vec<f64> = self.s.iter().flat_map(|s| s.cpu.q0.clone()).collect();
        for _ in 0..500 {
            let q = self.eval(&n).2;
            let r = rms(&q, &n);
            for (n, q) in n.iter_mut().zip(&q) { *n += 0.3 * (q - *n); }
            if r < 1e-10 { return n; }
        }
        panic!("coupled SCC of two waters did not converge")
    }
}

#[test]
fn coupled_waters_shadow_md() {
    let mut p = Pair::new();
    let n = p.scc();
    let free = { let mut s = load("H2O.xyz"); s.crd = p.s[0].crd.clone(); s.cpu.use_broyden(0.2); s.cpu.update_geometry(&s.crd).unwrap(); let q0 = s.cpu.q0.clone(); full_scc(&mut s, &q0).2 };
    eprintln!("donor water: O charge {:.4} alone, {:.4} polarized; bridging H {:.4} -> {:.4} (electrons)", free[0], n[0], free[1], n[1]);
    assert!((n[0] - free[0]).abs() > 1e-3, "the neighbour does not polarize the donor");

    // Forces = −dE/dR of the whole pair, at charges that are NOT self-consistent
    let m: Vec<f64> = n.iter().enumerate().map(|(i, q)| q + 0.03 * (i as f64 - 2.5)).collect();
    let f = p.eval(&m).1;
    let mut worst = 0.0f64;
    for a in 0..6 { for c in 0..3 {
        let mut side = |d: f64| { p.s[a / 3].crd[a % 3][c] += d; let e = p.eval(&m).0; p.s[a / 3].crd[a % 3][c] -= d; e };
        let g = (side(1e-4) - side(-1e-4)) / 2e-4;
        worst = worst.max((f[a][c] + g).abs());
    } }
    eprintln!("coupled forces vs finite difference: worst {worst:.2e} Ha/A");
    assert!(worst < 1e-5, "coupled shadow force is not the energy derivative: {worst:.2e} Ha/A");

    // NVE: no coupled SCC, one diagonalization per fragment and step
    let mass: Vec<f64> = p.s.iter().flat_map(|s| s.mass.clone()).collect();
    let (dt, steps) = (0.5, 300usize); // 1000 steps: drift +0.003 (SCC), +0.045 (shadow) meV/atom/ps
    for mode in ["coupled SCC", "shadow"] {
        let mut p = Pair::new();
        let mut v = velocities(&mass, 150.0, 1);
        let mut n = p.scc();
        let mut f = p.eval(&n).1;
        let mut xl = XlCharges::new(6, &n, None).unwrap();
        let (mut e, mut res) = (vec![], 0.0f64);
        for _ in 0..steps {
            for a in 0..6 { for c in 0..3 { v[a][c] += 0.5 * dt * ACC * f[a][c] / mass[a]; p.s[a / 3].crd[a % 3][c] += dt * v[a][c]; } }
            n = if mode == "shadow" { xl.advance().to_vec() } else { p.scc() };
            let r = p.eval(&n);
            if mode == "shadow" { res = res.max(xl.feed(|i| r.2[i]).unwrap()); }
            f = r.1;
            for a in 0..6 { for c in 0..3 { v[a][c] += 0.5 * dt * ACC * f[a][c] / mass[a]; } }
            e.push(r.0 + kinetic(&v, &mass));
        }
        let t = Traj { e, res, df: 0.0, de: 0.0, crd: vec![[0.0; 3]; 6], diag: 0, ms: 0.0, rot: 0.0, gemm: 0.0, dead: usize::MAX };
        let (n, me) = (steps as f64, t.e.iter().sum::<f64>() / steps as f64);
        let (mut a, mut b) = (0.0, 0.0);
        for (i, e) in t.e.iter().enumerate() { let x = i as f64 - (n - 1.0) / 2.0; a += x * (e - me); b += x * x; }
        let drift = a / b / dt * 1e3 * MEV / 6.0;
        let span = t.e.iter().fold(f64::MIN, |a, &b| a.max(b)) - t.e.iter().fold(f64::MAX, |a, &b| a.min(b));
        let oo = (0..3).map(|c| (p.s[0].crd[0][c] - p.s[1].crd[0][c]).powi(2)).sum::<f64>().sqrt();
        eprintln!("[2 waters, {mode:11}] {} fs: drift {drift:+.4} meV/atom/ps, energy span {:.3} meV, max rms(q-n) {:.1e}, final O-O {oo:.3} A", n * dt, span * MEV, t.res);
        assert!(drift.abs() < 0.5, "{mode}: drift {drift:.3} meV/atom/ps");
    }
}

/// The fused orbital kernel alone: result against the f64 reference, and time per molecule.
fn gpu_orbitals(file: &str, batch: usize) {
    use rust_dftb::qmqm::{gpu_runtime::GpuRuntime, gpu_shadow::ShadowOrbitals};
    let mut s = load(file);
    s.cpu.use_broyden(0.2);
    s.cpu.update_geometry(&s.crd).unwrap();
    let q0 = s.cpu.q0.clone();
    let q = full_scc(&mut s, &q0).2;
    let (n, no, u) = (s.cpu.n_orbs, s.cpu.n_occ, s.cpu.eigenvectors.clone());
    let v = velocities(&s.mass, 300.0, 1);
    let x: Vec<[f64; 3]> = s.crd.iter().zip(&v).map(|(x, v)| [x[0] + 0.5 * v[0], x[1] + 0.5 * v[1], x[2] + 0.5 * v[2]]).collect();
    s.cpu.update_geometry(&x).unwrap();
    let (h, sm) = (s.cpu.hamiltonian_at(&q), s.cpu.s.clone());
    let (nu, rot) = refine_once::<f64>(&h, &sm, &u, no, 2, 1e6);
    let c = nu.columns(0, no).into_owned();
    let d = &c * c.transpose() * 2.0;
    let w = &d * &h * &d * 0.5;
    let row = |m: &DMatrix<f64>| -> Vec<f32> { let t = m.transpose(); (0..batch).flat_map(|_| t.as_slice().iter().map(|&x| x as f32).collect::<Vec<_>>()).collect() };
    let mut rt = GpuRuntime::new().unwrap();
    let nn = n * n;
    let (hb, sb) = (rt.buffer_from_slice(&row(&h)).unwrap(), rt.buffer_from_slice(&row(&sm)).unwrap());
    let (db, wb, qb) = (rt.zero_buffer::<f32>(batch * nn).unwrap(), rt.zero_buffer::<f32>(batch * nn).unwrap(), rt.zero_buffer::<f32>(batch * s.crd.len()).unwrap());
    let oa: Vec<i32> = s.cpu.orb_to_atom_lut.iter().map(|&a| a as i32).collect();
    let mut o = ShadowOrbitals::new(&mut rt, n, no, &oa, batch, 2, &row(&u), &hb, &sb, &db, &wb, &qb).unwrap();
    o.enqueue().unwrap();
    let (mut dg, mut wg, mut qg, mut st) = (vec![0f32; batch * nn], vec![0f32; batch * nn], vec![0f32; batch * s.crd.len()], vec![0f32; 2 * batch]);
    rt.read_buffer(&db, &mut dg).unwrap(); rt.read_buffer(&wb, &mut wg).unwrap(); rt.read_buffer(&qb, &mut qg).unwrap(); rt.read_buffer(&o.stat, &mut st).unwrap();
    let err = |g: &[f32], m: &DMatrix<f64>| (0..batch * nn).fold(0.0f64, |a, e| a.max((g[e] as f64 - m[((e % nn) / n, e % n)]).abs()));
    let (ed, ew) = (err(&dg, &d), err(&wg, &w));
    let qr: Vec<f64> = (0..s.crd.len()).map(|a| (0..n).filter(|&i| oa[i] as usize == a).map(|i| (0..n).map(|j| d[(i, j)] * sm[(i, j)]).sum::<f64>()).sum()).collect();
    let eq = qg.iter().enumerate().fold(0.0f64, |a, (i, &x)| a.max((x as f64 - qr[i % qr.len()]).abs()));
    let eb = st[0] as f64 - (&d * &h).trace();
    let reps = 20;
    let t = std::time::Instant::now();
    for _ in 0..reps { o.enqueue().unwrap(); }
    rt.finish().unwrap();
    let us = t.elapsed().as_secs_f64() * 1e6 / (reps * batch) as f64;
    // Same work on one CPU core
    let mut u2 = u.clone();
    let t = std::time::Instant::now();
    for _ in 0..20 { s.cpu.set_charges(&q); s.cpu.eval_carried_charges(&q, &s.rep).unwrap(); }
    let diag = t.elapsed().as_secs_f64() * 1e6 / 20.0;
    let t = std::time::Instant::now();
    for _ in 0..20 { u2 = refine_once::<f64>(&h, &sm, &u, no, 2, 1e6).0; let c = u2.columns(0, no); std::hint::black_box(&c * c.transpose()); }
    let prod = t.elapsed().as_secs_f64() * 1e6 / 20.0;
    std::hint::black_box(&u2);
    eprintln!("[orbital kernel {file}] n={n} batch={batch}: {us:.1} us per molecule | one CPU core: diagonalization step incl. forces {diag:.0} us, products only {prod:.0} us | max error D {ed:.1e}, W {ew:.1e}, q {eq:.1e}, band energy {eb:.1e} Ha | rotation {:.1e} (f64 {rot:.1e})", st[1]);
    assert!(ed < 1e-4 && ew < 1e-4 && eq < 1e-4, "GPU orbital step differs from the f64 reference");
}

#[test]
#[ignore = "uses the GPU for about a second"]
fn gpu_orbital_kernel() { for b in [32, 128, 256] { gpu_orbitals("guanine-cytosine.xyz", b); } gpu_orbitals("formic_dimer.xyz", 1024); }

/// Variants given as (system, mode, steps, dt), at most 5 threads at a time.
fn table(jobs: &[(&str, &str, usize, f64)]) {
    for c in jobs.chunks(5) {
        std::thread::scope(|sc| {
            let h: Vec<_> = c.iter().map(|&(f, m, n, dt)| sc.spawn(move || {
                let k = if f.contains(':') { None } else { let mut s = load(f); s.cpu.use_broyden(0.2); s.cpu.update_geometry(&s.crd).unwrap(); let q0 = s.cpu.q0.clone(); let q = full_scc(&mut s, &q0).2; Some(kernel(&mut s, &q)) };
                run(f, m, n, dt, k.as_ref())
            })).collect();
            for (h, &(f, m, _, dt)) in h.into_iter().zip(c) { report(f, &format!("{m}, {dt} fs"), &h.join().unwrap(), dt, None); }
        });
    }
}

#[test]
#[ignore = "exploration, CPU, below a minute"]
fn md_refresh_without_eigensolver() {
    let f = "formic_dimer.xyz";
    table(&[(f, "xl32 2 1e9 5 1 30", 600, 0.5), (f, "xl32 2 1e9 5 1 100", 600, 0.5), (f, "xl32 2 1e9 10 1 50", 600, 0.5), (f, "xl32 2 1e9 10 1 100", 600, 0.5), (f, "xl32 2 1e9 20 1 100", 600, 0.5),
            (f, "xl32 2 1e9 20 1 200", 600, 0.5), (f, "xl32 3 1e9 10 1 100", 600, 0.5), ("guanine-cytosine.xyz", "xl32 2 1e9 10 1 100", 100, 0.5)]);
}

#[test]
#[ignore = "exploration, CPU, below a minute"]
fn md_larger_time_step() {
    let h = "formic_dimer.xyz@4";
    table(&[(h, "shadow", 600, 1.0), (h, "xl32 2 1e9 20 1 200", 600, 1.0), (h, "xl32 4 1e9 10 1 200", 600, 1.0), (h, "xl32 4 1e9 10 1", 600, 1.0), (h, "xl32 2 1e9 20 1 200", 800, 0.75)]);
}

#[test]
#[ignore = "exploration, CPU, below a minute"]
fn md_nanocrystals() {
    let m = "xl32 2 1e9 20 1 100";
    table(&[("Si:6.2", "shadow", 60, 0.5), ("Si:6.2", m, 60, 0.5), ("C:4.1", "shadow", 60, 0.5), ("C:4.1", m, 60, 0.5), ("Si:6.2@4", m, 60, 1.0)]);
}

#[test]
#[ignore = "diagnostic"]
fn nanocrystal_start() {
    for f in ["Si:6.2", "C:4.1"] {
        let mut s = load(f);
        let n = s.crd.len();
        let dmin = (0..n).flat_map(|i| (0..i).map(move |j| (i, j))).map(|(i, j)| (0..3).map(|c| (s.crd[i][c] - s.crd[j][c]).powi(2)).sum::<f64>().sqrt()).fold(f64::MAX, f64::min);
        s.cpu.use_broyden(0.2);
        s.cpu.update_geometry(&s.crd).unwrap();
        let q0 = s.cpu.q0.clone();
        s.cpu.set_charges(&q0);
        let r = s.cpu.solve_scc(200, 1e-10);
        let g = s.cpu.eigenvalues[s.cpu.n_occ] - s.cpu.eigenvalues[s.cpu.n_occ - 1];
        eprintln!("[{f}] {n} atoms, {} orbitals, {} occupied, shortest distance {dmin:.2} A, gap {:.2} eV, SCC iterations {}, ok={:?}", s.cpu.n_orbs, s.cpu.n_occ, g * 27.2114, s.cpu.n_scc_iter, r.err());
        s.cpu.set_charges(&q0);
        eprintln!("   tolerance 1e-8: iterations ok={:?} {}", s.cpu.solve_scc(200, 1e-8).err(), s.cpu.n_scc_iter);
    }
}

/// One orbital step of a whole nanocrystal on the GPU: error against f64 products, and time.
fn gpu_large(file: &str, reps: usize) {
    use rust_dftb::qmqm::{gpu_runtime::GpuRuntime, gpu_shadow::ShadowOrbitalsLarge};
    let mut s = load(file);
    let q = s.cpu.q0.clone();
    s.cpu.update_geometry(&s.crd).unwrap();
    s.cpu.set_charges(&q);
    let t = std::time::Instant::now();
    s.cpu.solve_scc(1, f64::INFINITY).unwrap();
    let ms_diag = t.elapsed().as_secs_f64() * 1e3;
    let (n, no, u) = (s.cpu.n_orbs, s.cpu.n_occ, s.cpu.eigenvectors.clone());
    let v = velocities(&s.mass, 300.0, 1);
    let x: Vec<[f64; 3]> = s.crd.iter().zip(&v).map(|(x, v)| [x[0] + 0.5 * v[0], x[1] + 0.5 * v[1], x[2] + 0.5 * v[2]]).collect();
    s.cpu.update_geometry(&x).unwrap();
    let (h, sm) = (s.cpu.hamiltonian_at(&q), s.cpu.s.clone());
    let nz = h.iter().zip(sm.iter()).filter(|(a, b)| a.abs() + b.abs() > 1e-10).count() as f64 / (n * n) as f64;
    let t = std::time::Instant::now();
    let nu = refine_once::<f64>(&h, &sm, &u, no, 2, 1e6).0;
    let c = nu.columns(0, no).into_owned();
    let d = &c * c.transpose() * 2.0;
    let ms_prod = t.elapsed().as_secs_f64() * 1e3;
    let hc = &c.transpose() * (&h * &c);
    let w = &c * &hc * c.transpose() * 2.0;
    let f32s = |m: &DMatrix<f64>| m.transpose().as_slice().iter().map(|&x| x as f32).collect::<Vec<_>>();
    let mut rt = GpuRuntime::new().unwrap();
    let (hb, sb) = (rt.buffer_from_slice(&f32s(&h)).unwrap(), rt.buffer_from_slice(&f32s(&sm)).unwrap());
    let mut o = ShadowOrbitalsLarge::new(&mut rt, n, no, 2, &f32s(&u), &hb, &sb).unwrap();
    o.enqueue().unwrap();
    let mut g = vec![0f32; n * n];
    let mut err = |b: &ocl::Buffer<f32>, m: &DMatrix<f64>| { rt.read_buffer(b, &mut g).unwrap(); g.iter().enumerate().fold(0.0f64, |a, (e, &x)| a.max((x as f64 - m[(e / n, e % n)]).abs())) };
    let (ed, ew) = (err(&o.d, &d), err(&o.w, &w));
    let (_, eb, rot) = o.read(&rt).unwrap();
    let de = eb - 2.0 * hc.trace();
    let t = std::time::Instant::now();
    for _ in 0..reps { o.enqueue().unwrap(); }
    o.read(&rt).unwrap();
    let ms = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
    eprintln!("[large {file}] {} atoms, {n} orbitals, {:.0} % nonzero | GPU {ms:.1} ms per step | one CPU core f64: diagonalization {ms_diag:.0} ms, same products {ms_prod:.0} ms | max error D {ed:.1e}, W {ew:.1e}, band energy {de:.1e} Ha | rotation {rot:.1e}", s.crd.len(), nz * 100.0);
    assert!(ed < 1e-4 && ew < 1e-4, "GPU step of the large system differs from f64");
}

#[test]
#[ignore = "uses the GPU for a few seconds"]
fn gpu_large_279() { gpu_large("Si:9.5", 10); }

#[test]
#[ignore = "uses the GPU for a few seconds; CPU reference ~20 s"]
fn gpu_large_849() { gpu_large("Si:14.0", 3); }

/// The trajectory (seed 58) that the GPU run of 64 formic dimers lost: which part of the method fails?
#[test]
#[ignore = "diagnostic, CPU, below a minute"]
fn lost_replica() {
    let f = "formic_dimer.xyz#58";
    table(&[(f, "scc", 1500, 0.5), (f, "shadow", 1500, 0.5), (f, "xl32 2 1e9 20 1 100", 1500, 0.5), (f, "xl32 2 1e9 10 1 100 2", 1500, 0.5), (f, "xl32 2 1e9 10 0 100 2", 1500, 0.5)]);
}

/// How sparse can the preconditioner of the occupied-only step be? "products" in the output = nonzero fraction of P here.
#[test]
#[ignore = "exploration, CPU, below a minute"]
fn md_occupied_only() {
    let mut j = Vec::new();
    for (f, m) in [("Si:6.2", ["occ32 3 4 0 0", "occ32 3 4 0 1", "occ32 3 2.6 0 1", "occ32 4 2.6 0 1", "occ32 3 4 0 1 99", "occ32 3 4 0 1 8", "occ32 3 4 0 1 7", "occ32 3 4 0 1 6", "occ32 3 4 0 1 5"]),
                   ("C:4.1", ["occ32 2 2.6 0 0", "occ32 2 2.6 0 1", "occ32 3 2.6 0 1", "occ32 2 1.7 0 1", "occ32 2 2.6 0 1 99", "occ32 2 2.6 0 1 6", "occ32 2 2.6 0 1 5", "occ32 2 2.6 0 1 4", "occ32 2 2.6 0 1 3"])] {
        for m in m { j.push((f, m, 200, 0.5)); }
    }
    table(&j);
}

/// How local are the bond orbitals of a larger crystal? Weight outside a radius, worst orbital.
#[test]
#[ignore = "exploration, CPU, a few seconds"]
fn bond_orbital_decay() {
    for f in ["Si:9.5", "C:6.0"] {
        let mut s = load(f);
        s.cpu.update_geometry(&s.crd).unwrap();
        let q = s.cpu.q0.clone();
        s.cpu.set_charges(&q);
        s.cpu.solve_scc(1, f64::INFINITY).unwrap();
        let (c, cen) = bond_orbitals(&s);
        let at = &s.cpu.orb_to_atom_lut;
        let p = OccStep::new(&s, 0.0).p;
        let line: Vec<String> = [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0].iter().map(|&rc| {
            let (mut worst, mut kept) = (0.0f64, 0);
            for k in 0..c.ncols() {
                let mut w = 0.0;
                for i in 0..c.nrows() { let a = s.crd[at[i] as usize]; if (0..3).map(|d| (a[d] - cen[k][d]).powi(2)).sum::<f64>().sqrt() < rc { kept += 1; } else { w += c[(i, k)].powi(2); } }
                worst = worst.max(w);
            }
            let mut pm = 0.0f64;
            for i in 0..p.nrows() { for j in 0..i { let (a, b) = (s.crd[at[i] as usize], s.crd[at[j] as usize]); if (0..3).map(|d| (a[d] - b[d]).powi(2)).sum::<f64>().sqrt() > rc { pm = pm.max(p[(i, j)].abs()); } } }
            format!("{rc} A: kept {:.0} %, weight outside {worst:.1e}, max P outside {:.1e}", kept as f64 / (c.len() as f64) * 100.0, pm / p.amax())
        }).collect();
        eprintln!("[{f}] {} atoms\n   {}", s.crd.len(), line.join("\n   "));
    }
}

/// Settings of the occupied-only step over a longer time.
#[test]
#[ignore = "exploration, CPU, below a minute"]
fn md_occupied_only_long() {
    let (a, b) = ("Si:6.2", "C:4.1");
    table(&[(a, "shadow", 800, 0.5), (a, "occ32 3 4 0 1", 800, 0.5), (a, "occ32 4 4 0 1", 800, 0.5), (a, "occ32 3 5 0 1", 800, 0.5), (a, "occ32 4 5 0 1", 800, 0.5),
            (b, "shadow", 800, 0.5), (b, "occ32 2 2.6 0 1", 800, 0.5), (b, "occ32 3 2.6 0 1", 800, 0.5), ("Si:6.2@4", "occ32 4 4 0 1", 400, 1.0), ("C:4.1@4", "occ32 3 2.6 0 1", 400, 1.0)]);
}

/// Nanocrystal on the GPU: settle, then NVE. `md` = steps of 0.5 fs (1 fs with heavy H, "@4") at 300 K; `check`: compare one step with the f64 code.
fn gpu_solid(file: &str, inner: usize, rp: f64, md: usize, check: bool, matrix_kernel: bool) {
    use rust_dftb::methods::sparse::{gpu_sparse::{SparseBsr4Config, SparseBsr4Gpu}, shadow_solid::{ShadowSolid, ShadowSolidConfig}};
    let mut s = load(file);
    let (na, q0) = (s.crd.len(), s.cpu.q0.clone());
    let from_bonds = std::env::var_os("FROM_BONDS").is_some(); // start without diagonalization
    s.cpu.matrices_only = from_bonds && !check;
    let t = std::time::Instant::now();
    s.cpu.update_geometry(&s.crd).unwrap();
    s.cpu.set_charges(&q0);
    if !from_bonds || check { s.cpu.solve_scc(1, f64::INFINITY).unwrap(); }
    let ms_diag = t.elapsed().as_secs_f64() * 1e3;
    let mut names: Vec<String> = Vec::new();
    for x in &s.sp { if !names.contains(x) { names.push(x.clone()); } }
    let cfg = ShadowSolidConfig { n_inner: inner, n_exact: std::env::var("EXACT").map_or(2, |x| x.parse().unwrap()), r_precond: rp, skin: 0.5 };
    let gpu = SparseBsr4Gpu::new(SparseBsr4Config::default()).unwrap();
    let mut x = s.crd.clone();
    let t = std::time::Instant::now();
    let (mut g, r, n, it) = if from_bonds {
        let b = bond_hybrids(&s).0;
        ShadowSolid::from_guess(gpu, &mut s.cpu, &s.rep, &names, cfg, &b, &q0, 6.0, 1e-5).unwrap()
    } else {
        let mut g = ShadowSolid::new(gpu, &s.cpu, &s.rep, &names, cfg).unwrap();
        let (r, n, it) = g.settle(&x, &q0, 1e-5, 60).unwrap();
        (g, r, n, it)
    };
    eprintln!("[solid {file}] energy at the start {:.6} Ha, largest off-diagonal multiplier {:.1e} Ha", r.energy, g.off_diagonal().unwrap());
    let (nb, full) = g.fill();
    eprintln!("[solid {file}] {na} atoms, {} orbitals, H {:.0} % of blocks | settled in {it} steps, {:.0} ms, residual {:.1e} | before that, on one core: {ms_diag:.0} ms for the matrices and, unless FROM_BONDS, the diagonalization", s.cpu.n_orbs, 100.0 * nb as f64 / full as f64, t.elapsed().as_secs_f64() * 1e3, r.residual);
    if check { // displaced atoms and unconverged charges: all shadow terms are nonzero
        let v = velocities(&s.mass, 300.0, 1);
        for (x, v) in x.iter_mut().zip(&v) { for c in 0..3 { x[c] += 0.5 * v[c]; } }
        let m: Vec<f64> = n.iter().enumerate().map(|(i, n)| n + if i % 2 == 0 { 2e-3 } else { -2e-3 }).collect();
        for _ in 0..6 { g.step(&x, &m).unwrap(); g.restart_history().unwrap(); }
        let r = g.step(&x, &m).unwrap();
        s.cpu.update_geometry(&x).unwrap();
        let (e, f, q) = s.cpu.eval_carried_charges(&m, &s.rep).unwrap();
        let e = e + repulsive_energy(&s.dir, &s.sp, &x).unwrap();
        let df = r.forces.iter().flatten().zip(f.forces.iter().flatten()).fold(0.0f64, |a, (x, y)| a.max((x - y).abs()));
        let fm = f.forces.iter().flatten().fold(0.0f64, |a, x| a.max(x.abs()));
        eprintln!("[solid {file}] against f64 at the same n: dE {:.1e} meV/atom, max dF {df:.1e} of {fm:.1e} Ha/A, rms dq {:.1e}, residual {:.1e}", (r.energy - e) / na as f64 * MEV, rms(&r.charges, &q), r.residual);
        assert!((r.energy - e).abs() / (na as f64) * MEV < 0.05 && df < 2e-4 && rms(&r.charges, &q) < 1e-4, "GPU shadow step differs from f64");
        g.settle(&s.crd, &n, 1e-5, 60).unwrap();
        x = s.crd.clone();
    }
    let (dt, mut v) = (if file.contains('@') { 1.0 } else { 0.5 }, velocities(&s.mass, 300.0, 1)); // 1 fs only with heavy hydrogens
    let t = std::time::Instant::now();
    let k = g.charge_kernel(&x, &n).unwrap();
    eprintln!("[solid {file}] charge response: largest eigenvalue {:.1}, bond constants {:.2?}, misfit of the bond model (dipole, random probe) {:.2?} | {:.0} ms", k.lambda, k.bond, k.misfit, t.elapsed().as_secs_f64() * 1e3);
    stop_rotation(&x, &mut v, &s.mass);
    let mut xl = XlCharges::new(na, &n, if matrix_kernel { Some(k.kernel) } else { None }).unwrap();
    g.restart_history().unwrap();
    let mut f = r.forces;
    let mut r_last = r.charges;
    let (mut et, mut rm, mut rq) = (Vec::new(), 0.0f32, 0.0f64);
    let acc = |v: &mut Vec<[f64; 3]>, f: &[[f64; 3]]| for i in 0..na { for c in 0..3 { v[i][c] += 0.5 * dt * f[i][c] / (s.mass[i] * KIN); } };
    g.runtime().prof_reset();
    let t = std::time::Instant::now();
    for step in 0..md {
        acc(&mut v, &f);
        for i in 0..na { for c in 0..3 { x[i][c] += dt * v[i][c]; } }
        let n = xl.advance().to_vec();
        let r = g.step(&x, &n).unwrap_or_else(|e| panic!("step {step}: {e}"));
        rq = rq.max(xl.feed(|i| r.charges[i]).unwrap());
        r_last = r.charges; f = r.forces; rm = rm.max(r.residual);
        if std::env::var_os("MD_TRACE").is_some() && step % 25 == 24 { eprintln!("  step {step}: residual {:.1e}, rms(q-n) so far {rq:.1e}", r.residual); }
        acc(&mut v, &f);
        et.push(r.energy + kinetic(&v, &s.mass));
    }
    let ms = t.elapsed().as_secs_f64() * 1e3 / md as f64;
    g.runtime().prof_report("solid");
    let w = md / 4; let mean = |a: &[f64]| a.iter().sum::<f64>() / a.len() as f64;
    let span = (md - w) as f64 * dt * 1e-3;
    let drift = (mean(&et[md - w..]) - mean(&et[..w])) / na as f64 * MEV / span;
    let m = mean(&et); let fl = (et.iter().map(|e| (e - m).powi(2)).sum::<f64>() / md as f64).sqrt() * MEV;
    eprintln!("[solid {file}] {:.0} fs: {ms:.1} ms/step | drift {drift:+.3} meV/atom/ps, fluctuation {fl:.2} meV | max residual {rm:.1e}, max rms(q-n) {rq:.1e}", md as f64 * dt);
    if check && na < 400 { // self-consistent f64 forces at the last geometry; 1e-7 e: this SCC stalls near 2e-9 e
        s.cpu.update_geometry(&x).unwrap();
        s.cpu.set_charges(&r_last);
        s.cpu.solve_scc(40, 1e-7).unwrap();
        let res = s.cpu.build_result();
        let fr = s.cpu.compute_forces(&res, &s.rep).unwrap().forces.clone();
        let (a, b) = f.iter().flatten().zip(fr.iter().flatten()).fold((0.0, 0.0), |(a, b), (x, y)| (a + (x - y).powi(2), b + y * y));
        eprintln!("[solid {file}] force error after {md} steps: {:.2} %", (a / b as f64).sqrt() * 100.0);
        assert!((a / b).sqrt() < 0.02, "forces left the ground state");
    }
    assert!(md < 50 || drift.abs() < 2.0, "energy drift {drift} meV/atom/ps");
}

#[test]
#[ignore = "uses the GPU for a few seconds"]
fn gpu_solid_71() { gpu_solid("Si:6.2", 3, 4.0, 200, true, true); gpu_solid("C:4.1", 2, 2.6, 200, true, true); }

#[test]
#[ignore = "uses the GPU for ~10 s"]
fn gpu_solid_279() { gpu_solid("Si:9.5", 3, 4.0, 200, true, true); }

#[test]
#[ignore = "uses the GPU for ~20 s; one CPU diagonalization ~13 s"]
fn gpu_solid_849() { gpu_solid("Si:14.0", 3, 4.0, 60, false, true); }

#[test]
#[ignore = "uses the GPU for a few seconds"]
fn gpu_solid_scalar_kernel() { gpu_solid("Si:6.2", 3, 4.0, 200, true, false); gpu_solid("Si:9.5", 3, 4.0, 200, true, false); }

/// Is the preconditioner made at the start geometry still good after 1 ps?
#[test]
#[ignore = "uses the GPU for ~15 s"]
fn gpu_solid_long_si() { gpu_solid("Si:9.5", 4, 4.0, 2000, true, true); }
#[test]
#[ignore = "uses the GPU for ~15 s"]
fn gpu_solid_long_si3() { gpu_solid("Si:9.5", 3, 4.0, 2000, true, true); }
#[test]
#[ignore = "uses the GPU for ~15 s"]
fn gpu_solid_long_c() { gpu_solid("C:6.0", 2, 2.6, 2000, true, true); }
/// Forces of the large crystal against f64 (two CPU diagonalizations; give it 4 threads).
#[test]
#[ignore = "uses the GPU for a few seconds; CPU reference ~30 s"]
fn gpu_solid_849_check() { gpu_solid("Si:14.0", 3, 4.0, 4, true, true); }

/// 1 fs step with hydrogen mass 4.
#[test]
#[ignore = "uses the GPU for ~15 s"]
fn gpu_solid_1fs() { gpu_solid("Si:9.5@4", 3, 4.0, 1000, true, true); gpu_solid("C:6.0@4", 2, 2.6, 1000, true, true); }

/// Fewer dense products in the occupied-only step: diagonal multipliers after the first residual, weights per orbital, carried L.
#[test]
#[ignore = "exploration, CPU, below a minute"]
fn md_occupied_diag_si() { let a = "Si:6.2"; table(&[(a, "occ32 4 4 0 1", 800, 0.5), (a, "occd32 4 4 0 4 0", 800, 0.5), (a, "occd32 4 4 0 1 0", 800, 0.5), (a, "occd32 3 4 0 1 0", 800, 0.5), (a, "occd32 2 4 0 1 0", 800, 0.5), (a, "occd32 4 4 0 1 1", 800, 0.5), (a, "occd32 3 4 0 1 1", 800, 0.5)]); }
#[test]
#[ignore = "exploration, CPU, below a minute"]
fn md_occupied_diag_c() { let b = "C:4.1"; table(&[(b, "occ32 3 2.6 0 1", 800, 0.5), (b, "occd32 3 2.6 0 1 0", 800, 0.5), (b, "occd32 2 2.6 0 1 0", 800, 0.5), (b, "occd32 1 2.6 0 1 0", 800, 0.5), (b, "occd32 3 2.6 0 1 1", 800, 0.5), (b, "occd32 2 2.6 0 1 1", 800, 0.5)]); }

/// 1.5 ps: "occd32 <steps> <rcut> 0 <exact residuals> <carried L> <elementwise corrections> <rotate every> <k: frame tied to the start orbitals every k steps; -k: whole history turned to it every k steps>"
#[test]
#[ignore = "exploration, CPU, about a minute"]
fn md_occupied_long_si() { let a = "Si:6.2"; table(&[(a, "occ32 4 4 0 1", 3000, 0.5), (a, "occd32 3 4 0 1 0 0 0 1", 3000, 0.5), (a, "occd32 3 4 0 1 0 1 0 1", 3000, 0.5)]); }
#[test]
#[ignore = "exploration, CPU, about a minute"]
fn md_occupied_long_si2() { let a = "Si:6.2"; table(&[(a, "occd32 2 4 0 1 0 0 0 1", 3000, 0.5), (a, "occd32 4 4 0 1 0 0 0 1", 3000, 0.5)]); }
#[test]
#[ignore = "exploration, CPU, about a minute"]
fn md_occupied_long_c() { let b = "C:4.1"; table(&[(b, "occ32 3 2.6 0 1", 3000, 0.5), (b, "occd32 2 2.6 0 1 0 0 0 1", 3000, 0.5), (b, "occd32 2 2.6 0 1 0 1 0 1", 3000, 0.5)]); }

#[test]
#[ignore = "exploration, CPU, about a minute"]
fn md_frame_period_si() { let a = "Si:6.2"; table(&[(a, "occd32 3 4 0 1 0 1 0 -25", 3000, 0.5), (a, "occd32 3 4 0 1 0 1 0 -100", 3000, 0.5), (a, "occd32 3 4 0 1 0 1 0 -200", 3000, 0.5)]); }
#[test]
#[ignore = "exploration, CPU, about a minute"]
fn md_frame_period_c() { let b = "C:4.1"; table(&[(b, "occd32 2 2.6 0 1 0 1 0 -100 norot", 3000, 0.5), (b, "occd32 2 2.6 0 1 0 1 0 -100", 3000, 0.5), (b, "occd32 2 2.6 0 1 0 1 0 -200", 3000, 0.5)]); }

/// CPU, same crystal and settings as `gpu_solid_long_si`: does a failure there come from the method or from the GPU code?
#[test]
#[ignore = "exploration, CPU, about a minute"]
fn md_occupied_279() { table(&[("Si:9.5", "occd32 3 4 0 1 0 1 0 -100 norot", 260, 0.5)]); }

/// Response of the inner steps with a cut preconditioner: orbital i, error along each mode of P(H - e_i S) with eigenvalue x is multiplied by
/// prod_k (1 - w_k x). Propagation needs 1 - this factor well above 0. `lo..hi` is the interval assumed by the weights, its lower end reduced by the margin.
#[test]
#[ignore = "exploration, CPU, below a minute"]
fn precond_spectrum() {
    for (f, cuts) in [("Si:6.2", [4.0, 5.0, 6.0, 0.0]), ("Si:9.5", [4.0, 5.0, 6.0, 0.0]), ("C:6.0", [2.6, 3.2, 4.0, 0.0])] {
        let mut s = load(f);
        s.cpu.update_geometry(&s.crd).unwrap();
        let q = s.cpu.q0.clone(); s.cpu.set_charges(&q);
        s.cpu.solve_scc(1, f64::INFINITY).unwrap();
        let (n, no) = (s.cpu.n_orbs, s.cpu.n_occ);
        let (h, e) = (s.cpu.hamiltonian_at(&q), s.cpu.eigenvalues.clone());
        let v = s.cpu.eigenvectors.columns(no, n - no).into_owned();
        for rc in cuts {
            let o = OccStep::new(&s, rc);
            let [mid, ec, et] = o.edge;
            let line: Vec<String> = [0, no - 1].iter().map(|&i| {
                // inside the virtual space: X = V a -> Vt S P (H - e S) V a = Vt S P S V (E_v - e) a, symmetrized
                let g = v.transpose() * &s.cpu.s * &o.p * &s.cpu.s * &v;
                let m = DMatrix::from_fn(n - no, n - no, |a, b| ((e[no + a] - e[i]) * (e[no + b] - e[i])).sqrt() * 0.5 * (g[(a, b)] + g[(b, a)]));
                let x = nalgebra::SymmetricEigen::new(m).eigenvalues;
                let (a, b) = ((ec - e[i]) / (ec - mid), (et - e[i]) / (et - mid)); let (lo, hi) = (a.min(b), a.max(b));
                let worst = |nit: usize, mg: f64| { let (l, u) = (lo * (1.0 - mg), hi * if mg > 0.0 { 1.03 } else { 1.0 }); x.iter().fold((0.0f64, 0.0f64), |w, &x| {
                    let p: f64 = (0..nit).map(|k| 1.0 - x / (0.5 * (l + u) - 0.5 * (u - l) * (std::f64::consts::PI * (k as f64 + 0.5) / nit as f64).cos())).product(); (w.0.min(p), w.1.max(p)) }) };
                let t: Vec<String> = [(2, 0.0), (3, 0.0), (4, 0.0), (2, 0.28), (3, 0.28), (4, 0.28)].iter().map(|&(k, m)| { let w = worst(k, m); format!("{k}/{m}: {:+.2} {:+.2}", w.0, w.1) }).collect();
                format!("e_{i}: true {:.2}..{:.2}, assumed {lo:.2}..{hi:.2}; factors steps/margin {}", x.min(), x.max(), t.join(", "))
            }).collect();
            eprintln!("[{f}] P cut {rc} A (gap {:.3} Ha)\n   {}", e[no] - e[no - 1], line.join("\n   "));
        }
    }
}

/// Failures of too cheap a step depend on size and show up only after hundreds of steps.
#[test]
#[ignore = "uses the GPU for ~40 s"]
fn gpu_solid_849_long() { gpu_solid("Si:14.0", 3, 4.0, 450, false, true); }

/// Localized orbitals again, now with a functional that is variational under the cut, with and without the frame. "products" = fraction of C kept.
#[test]
#[ignore = "exploration, CPU, below a minute"]
fn md_localized_si() { let a = "Si:6.2"; table(&[(a, "loc 4 0 99 0 norot", 300, 0.5), (a, "loc 4 0 8 0 norot", 300, 0.5), (a, "loc 4 0 8 1 norot", 300, 0.5), (a, "loc 4 0 6 1 norot", 300, 0.5), (a, "loc 4 4 6 1 norot", 300, 0.5), (a, "loc 4 0 5 1 norot", 300, 0.5)]); }
#[test]
#[ignore = "exploration, CPU, below a minute"]
fn md_localized_c() { let a = "C:4.1"; table(&[(a, "loc 4 0 99 0 norot", 300, 0.5), (a, "loc 4 0 5 0 norot", 300, 0.5), (a, "loc 4 0 5 1 norot", 300, 0.5), (a, "loc 4 0 4 1 norot", 300, 0.5), (a, "loc 4 2.6 4 1 norot", 300, 0.5), (a, "loc 4 0 3 1 norot", 300, 0.5)]); }

#[test]
#[ignore = "exploration, CPU, about a minute"]
fn md_localized_pull_si() { let a = "Si:6.2"; table(&[(a, "loc 4 0 8 0.1 norot", 800, 0.5), (a, "loc 4 0 8 0.3 norot", 800, 0.5), (a, "loc 4 0 6 0.1 norot", 800, 0.5)]); }
#[test]
#[ignore = "exploration, CPU, about a minute"]
fn md_localized_pull_c() { let a = "C:4.1"; table(&[(a, "loc 4 0 5 0.1 norot", 800, 0.5), (a, "loc 4 0 5 0.3 norot", 800, 0.5), (a, "loc 4 0 4 0.1 norot", 800, 0.5)]); }
/// The size check: smaller gap, regions that are a real fraction of the crystal.
#[test]
#[ignore = "exploration, CPU, below a minute"]
fn md_localized_279() { table(&[("Si:9.5", "loc 4 0 8 0.1 norot", 30, 0.5)]); }

/// Start of a crystal without any diagonalization of the whole matrix. Orbitals: bond hybrids, orthonormalized. Preconditioner: row block of atom i
/// from the inverse of H - e_mid S + SHIFT S D S (occupied levels pushed far up) restricted to atoms within `region` of i, D from the current orbitals.
/// `rounds` = orbital steps after each rebuild of P; the charges follow by Broyden mixing from the second round on.
fn start_without_diagonalization(file: &str, region: f64, rp: f64, rounds: &[usize]) {
    const SHIFT: f64 = 5.0;
    use rust_dftb::qmqm::mixer::Mixer;
    let mut s = load(file);
    let (na, no, q0) = (s.crd.len(), s.cpu.n_occ, s.cpu.q0.clone());
    s.cpu.use_broyden(0.2);
    s.cpu.update_geometry(&s.crd).unwrap();
    let h0 = s.cpu.hamiltonian_at(&q0);
    let sm = s.cpu.s.clone();
    let n = h0.nrows();
    let at: Vec<usize> = s.cpu.orb_to_atom_lut.iter().map(|&a| a as usize).collect();
    let dist = |a: usize, b: usize| (0..3).map(|d| (s.crd[a][d] - s.crd[b][d]).powi(2)).sum::<f64>().sqrt();
    let near: Vec<Vec<usize>> = (0..na).map(|a| (0..n).filter(|&i| dist(a, at[i]) < region).collect()).collect();
    let (b, _) = bond_hybrids(&s);
    let ortho = |b: DMatrix<f64>| { let e = nalgebra::SymmetricEigen::new(b.transpose() * (&sm * &b)); let w = &e.eigenvectors * DMatrix::from_diagonal(&e.eigenvalues.map(|x| { assert!(x > 1e-3, "bond hybrids are linearly dependent: {x}"); 1.0 / x.sqrt() })) * e.eigenvectors.transpose(); b * w };
    let mut c = ortho(b);
    let (mut q, mut h, mut total) = (q0.clone(), h0, 0);
    let mut mix = rust_dftb::qmqm::mixer::BroydenMixer::new(na, 0.25);
    for (round, &steps) in rounds.iter().enumerate() {
        let a = nalgebra::SymmetricEigen::new(c.transpose() * (&h * &c)).eigenvalues; // only its two ends are used
        let mid = 0.5 * (a.min() + a.max());
        let sc = &sm * &c;
        let x = &h - &sm * mid + &sc * sc.transpose() * SHIFT;
        let t = std::time::Instant::now();
        let mut p = DMatrix::<f64>::zeros(n, n);
        for ia in 0..na {
            let ix = &near[ia];
            let m = DMatrix::from_fn(ix.len(), ix.len(), |i, j| x[(ix[i], ix[j])]);
            let ch = m.cholesky().unwrap_or_else(|| panic!("region of atom {ia} is not positive definite in round {round}: the orbitals are too far from the occupied space"));
            for (k, &i) in ix.iter().enumerate().filter(|(_, &i)| at[i] == ia) {
                let mut e = nalgebra::DVector::zeros(ix.len()); e[k] = 1.0;
                ch.solve_mut(&mut e);
                for (l, &j) in ix.iter().enumerate() { if dist(ia, at[j]) < rp { p[(i, j)] = e[l]; } }
            }
        }
        let ms = t.elapsed().as_secs_f64() * 1e3;
        p = (&p + p.transpose()) * 0.5;
        let mut y = nalgebra::DVector::from_fn(n, |i, _| ((i * 7919 % 101) as f64 - 50.0) / 50.0); // power iteration: largest eigenvalue of P S = 1/(e_c - e_mid)
        let mut top = 0.0;
        for _ in 0..40 { y = &p * (&sm * &y); top = y.norm(); y /= top; }
        let o = OccStep { dom: Vec::new(), edge: [mid, mid + 1.0 / top, mid + 1e3], mask: None, cfill: 1.0, p, rho: 0.0, fill: 1.0 };
        eprintln!("[start {file}] round {round}: P from {na} regions of {:.0} orbitals (mean), {ms:.0} ms on one core; e_c estimate {:.4}", near.iter().map(|x| x.len()).sum::<usize>() as f64 / na as f64, mid + 1.0 / top);
        for k in 0..steps {
            let (cn, _, r, _) = o.step_diag::<f64>(&o.p, &h, &sm, &c, 3, 3, None, false, None);
            c = cn; total += 1;
            let d = &c * c.transpose() * 2.0;
            let mut out = vec![0.0; na];
            for i in 0..n { out[at[i]] += d.column(i).dot(&sm.column(i)); }
            let dq: Vec<f64> = out.iter().zip(&q).map(|(a, b)| a - b).collect();
            let rq = rms(&out, &q);
            eprintln!("   step {total}: residual {r:.1e}, rms(q-n) {rq:.1e}");
            assert!(r.is_finite() && r < 1e3, "the start diverges");
            if rq < 1e-5 && r < 1e-4 && round + 1 == rounds.len() { break; }
            if round > 0 || k + 1 == steps { mix.mix(&mut q, &out, &dq); h = s.cpu.hamiltonian_at(&q); }
        }
    }
    let t = std::time::Instant::now(); // compare with the diagonalization at the same charges
    s.cpu.set_charges(&q); s.cpu.solve_scc(1, f64::INFINITY).unwrap();
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let e: f64 = 2.0 * (0..no).map(|k| s.cpu.eigenvalues[k]).sum::<f64>();
    let band = 2.0 * (c.transpose() * (&h * &c)).trace();
    eprintln!("[start {file}] {total} steps, band energy {:+.1e} meV/atom against diagonalization ({ms:.0} ms), exact e_c {:.4}, gap {:.4}", (band - e) / na as f64 * MEV, s.cpu.eigenvalues[no], s.cpu.eigenvalues[no] - s.cpu.eigenvalues[no - 1]);
    assert!((band - e).abs() / na as f64 * MEV < 0.01, "the start did not reach the ground state");
}
#[test]
#[ignore = "exploration, CPU, seconds"]
fn start_si71() { start_without_diagonalization("Si:6.2", 6.0, 4.0, &[3, 3, 20]); }
#[test]
#[ignore = "exploration, CPU, seconds"]
fn start_c71() { start_without_diagonalization("C:4.1", 4.0, 2.6, &[3, 3, 20]); }
#[test]
#[ignore = "exploration, CPU, below a minute"]
fn start_si279() { start_without_diagonalization("Si:9.5", 6.0, 4.0, &[3, 3, 20]); }

const TIP3P_OO: (&str, &str, f64, f64) = ("O", "O", 2.424e-4, 3.1506);

/// Two waters on the GPU against the f64 pair at the same carried charges, away from self-consistency.
#[test]
#[ignore = "uses the GPU for a second"]
fn gpu_coupled_pair() {
    let mut p = Pair::new();
    let n: Vec<f64> = p.scc().iter().enumerate().map(|(i, q)| q + 0.01 * (i as f64 - 2.5)).collect();
    let (e, f, q) = p.eval(&n);
    let x: Vec<[f64; 3]> = p.s.iter().flat_map(|s| s.crd.clone()).collect();
    let mut g = GpuDftb::new(load_sk_for_species(&p.s[0].dir, &p.s[0].sp).unwrap(), &p.s[0].dir, p.s[0].sp.clone(), x.clone(), 2).unwrap();
    g.set_smearing(0.0);
    g.set_charges(&n.iter().map(|&a| a as f32).collect::<Vec<_>>()).unwrap();
    g.eval(true).unwrap();
    g.shadow_start().unwrap();
    g.couple_replicas(&[TIP3P_OO]).unwrap();
    let nf: Vec<f32> = n.iter().map(|&a| a as f32).collect();
    for _ in 0..30 { g.shadow_step(&x, &nf).unwrap(); }
    let (eg, fg, qg) = g.shadow_step(&x, &nf).unwrap();
    let df = f.iter().flatten().zip(&fg).fold(0.0f64, |a, (x, y)| a.max((x - *y as f64).abs()));
    let dq = q.iter().zip(&qg).fold(0.0f64, |a, (x, y)| a.max((x - *y as f64).abs()));
    let de = eg.iter().sum::<f64>() - e;
    eprintln!("[2 waters, GPU against f64] dE {:.1e} meV, max dF {df:.1e} Ha/A, max dq {dq:.1e}", de * MEV);
    assert!(de.abs() * MEV < 0.5 && df < 5e-5 && dq < 2e-5, "coupled GPU step differs from f64");
}

/// Droplet of `m`^3 waters, each its own quantum system in the field of all others: no SCC, no diagonalization during MD.
fn gpu_droplet(m: usize, steps: usize) {
    let mut s = load("H2O.xyz");
    s.crd = vec![[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]];
    let (batch, dt) = (m * m * m, 0.5);
    let rnd = velocities(&vec![1.0; batch], 300.0, 7); // random directions
    let rnd2 = velocities(&vec![1.0; batch], 300.0, 8);
    let mut x = Vec::new();
    for b in 0..batch {
        let u = nalgebra::Vector3::from(rnd[b]).normalize(); let w = nalgebra::Vector3::from(rnd2[b]); let w = (w - u * u.dot(&w)).normalize(); let t = u.cross(&w);
        let o = [b / (m * m), b / m % m, b % m];
        for c in &s.crd { let y = u * c[0] + w * c[1] + t * c[2]; x.push(std::array::from_fn(|k| 3.3 * o[k] as f64 + y[k])); }
    }
    s.cpu.use_broyden(0.2); s.cpu.update_geometry(&s.crd).unwrap();
    let q0 = s.cpu.q0.clone();
    let q = full_scc(&mut s, &q0).2;
    let k = kernel(&mut s, &q).transpose().as_slice().to_vec();
    let mut g = GpuDftb::new(load_sk_for_species(&s.dir, &s.sp).unwrap(), &s.dir, s.sp.clone(), x.clone(), batch).unwrap();
    g.set_smearing(0.0);
    let mut n: Vec<f64> = (0..batch).flat_map(|_| q.clone()).collect();
    let f32s = |n: &[f64]| n.iter().map(|&a| a as f32).collect::<Vec<_>>();
    g.set_charges(&f32s(&n)).unwrap();
    g.eval(true).unwrap();
    g.shadow_start().unwrap();
    g.couple_replicas(&[TIP3P_OO]).unwrap();
    let mut r = g.shadow_step(&x, &f32s(&n)).unwrap();
    let mut res = f64::INFINITY;
    for _ in 0..80 { for (n, q) in n.iter_mut().zip(&r.2) { *n += 0.3 * (*q as f64 - *n); } r = g.shadow_step(&x, &f32s(&n)).unwrap(); res = rms(&r.2.iter().map(|&a| a as f64).collect::<Vec<_>>(), &n); }
    eprintln!("[{batch} waters] coupled charges settled to rms(q-n) {res:.1e}; O charge {:.3} alone, {:.3} on average in the droplet", q[0], n.iter().step_by(3).sum::<f64>() / batch as f64);
    let mass: Vec<f64> = (0..batch).flat_map(|_| s.mass.clone()).collect();
    let mut v = velocities(&mass, 150.0, 1);
    let mut xl = XlCharges::new(3, &n, Some(k)).unwrap();
    let (mut et, mut rq, mut ms) = (vec![], 0.0f64, 0.0);
    g.prof_reset();
    for _ in 0..steps {
        for i in 0..3 * batch { for c in 0..3 { v[i][c] += 0.5 * dt * ACC * r.1[3 * i + c] as f64 / mass[i]; x[i][c] += dt * v[i][c]; } }
        let t = std::time::Instant::now();
        let n = f32s(xl.advance());
        r = g.shadow_step(&x, &n).unwrap();
        rq = rq.max(xl.feed(|i| r.2[i] as f64).unwrap());
        ms += t.elapsed().as_secs_f64() * 1e3;
        for i in 0..3 * batch { for c in 0..3 { v[i][c] += 0.5 * dt * ACC * r.1[3 * i + c] as f64 / mass[i]; } }
        et.push(r.0.iter().sum::<f64>() + kinetic(&v, &mass));
    }
    g.prof_report("droplet");
    let na = 3.0 * batch as f64;
    let w = steps / 4; let mean = |a: &[f64]| a.iter().sum::<f64>() / a.len() as f64;
    let drift = (mean(&et[steps - w..]) - mean(&et[..w])) / na * MEV / ((steps - w) as f64 * dt * 1e-3);
    eprintln!("[{batch} waters] {} fs: {:.2} ms/step = {:.2} us per molecule | drift {drift:+.3} meV/atom/ps, max rms(q-n) {rq:.1e}, final T {:.0} K", steps as f64 * dt, ms / steps as f64, ms / steps as f64 * 1e3 / batch as f64, 2.0 * kinetic(&v, &mass) / (3.0 * na) * 315775.0);
}
#[test]
#[ignore = "uses the GPU for seconds"]
fn gpu_droplet_512() { gpu_droplet(8, 400); }
/// 1 ps: the first ~50 fs carry a start transient that spoils the drift of short runs.
#[test]
#[ignore = "uses the GPU for seconds"]
fn gpu_droplet_512_long() { gpu_droplet(8, 2000); }
/// Direct sum over all atom pairs on one CPU core, for the time of the coupling alone (f32, plain 1/r, vectorized by the compiler).
#[test]
#[ignore = "CPU, a second"]
fn cpu_pair_time() {
    let n = 12288usize;
    let x: Vec<f32> = (0..4 * n).map(|i| ((i * 7919) % 10007) as f32 * 0.01).collect();
    let (px, py, pz, w): (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) = ((0..n).map(|i| x[4 * i]).collect(), (0..n).map(|i| x[4 * i + 1]).collect(), (0..n).map(|i| x[4 * i + 2]).collect(), (0..n).map(|i| x[4 * i + 3]).collect());
    let t = std::time::Instant::now();
    let mut tot = 0.0f32;
    for i in 0..n / 4 {
        let mut s = [0.0f32; 16];
        for j0 in (0..n).step_by(16) { for k in 0..16 { let j = j0 + k; let r2 = (px[i] - px[j]).powi(2) + (py[i] - py[j]).powi(2) + (pz[i] - pz[j]).powi(2) + 1.0; s[k] += w[j] / r2.sqrt(); } }
        tot += s.iter().sum::<f32>();
    }
    let ms = t.elapsed().as_secs_f64() * 4e3;
    eprintln!("[water pairs, one core, f32] potential of {n} atoms by direct sum: {ms:.0} ms ({tot:.1e})");
}
/// The other way round, for the time: all waters one after another on one CPU core, without the coupling.
#[test]
#[ignore = "CPU, a second"]
fn cpu_water_time() {
    let mut p = Pair::new();
    let n = p.scc();
    let t = std::time::Instant::now();
    for _ in 0..2000 { for (k, s) in p.s.iter_mut().enumerate() { let c = s.crd.clone(); s.cpu.update_geometry(&c).unwrap(); s.cpu.eval_carried_charges(&n[3 * k..3 * k + 3], &s.rep).unwrap(); } }
    eprintln!("[water, one core, f64] {:.1} us per molecule: geometry, one diagonalization, forces", t.elapsed().as_secs_f64() * 1e6 / 4000.0);
}
#[test]
#[ignore = "uses the GPU for seconds"]
fn gpu_droplet_4096() { gpu_droplet(16, 60); }

/// Shadow method on a GIVEN path of geometries, for the comparison with localized orbitals (scripts/LBO_ML/shadow_compare.py). SHADOW_PATH = text file: "atoms frames measured_from", species line, coordinates [Å] of all frames.
/// SHADOW_CFG = "mol": the engine for molecules (GpuDftb::shadow_step, dense, batch 1), one step per geometry. Otherwise ShadowSolid with "inner r_precond steps": steps = 0: one shadow step per geometry with extrapolated charges and orbitals; k > 0: k steps per geometry from the last orbitals, no history (for jumps), charges improved with the response kernel in between.
/// Writes the forces [Ha/Å] of all frames to SHADOW_PATH.f; a frame after a failure is written as NaN.
#[test]
#[ignore = "driven by scripts/LBO_ML/shadow_compare.py"]
fn shadow_on_path() {
    use rust_dftb::methods::sparse::{gpu_sparse::{SparseBsr4Config, SparseBsr4Gpu}, shadow_solid::{ShadowSolid, ShadowSolidConfig}};
    let file = std::env::var("SHADOW_PATH").expect("SHADOW_PATH");
    let cfg = std::env::var("SHADOW_CFG").expect("SHADOW_CFG");
    let mol = cfg == "mol";
    let cfg: Vec<f64> = if mol { vec![1.0, 1.0, 0.0] } else { cfg.split_whitespace().map(|x| x.parse().unwrap()).collect() };
    let (inner, rp, sub) = (cfg[0] as usize, cfg[1], cfg[2] as usize);
    let text = std::fs::read_to_string(&file).unwrap();
    let mut l = text.lines();
    let h: Vec<usize> = l.next().unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect();
    let (na, nf, from) = (h[0], h[1], h[2]);
    let sp: Vec<String> = l.next().unwrap().split_whitespace().map(|x| x.to_string()).collect();
    let v: Vec<f64> = l.flat_map(|x| x.split_whitespace()).map(|x| x.parse().unwrap()).collect();
    assert_eq!((sp.len(), v.len()), (na, 3 * na * nf), "{file}: wrong size");
    let frame = |k: usize| -> Vec<[f64; 3]> { (0..na).map(|i| std::array::from_fn(|c| v[3 * (k * na + i) + c])).collect() };
    let base = std::env::var("RUST_DFTB_SLAKOS_ROOT").unwrap_or_else(|_| "/home/prokophapala/SIMULATIONS/dftbplus/slakos".into());
    let dir = format!("{base}/mio/mio-1-1");
    let mut names: Vec<String> = Vec::new();
    for s in &sp { if !names.contains(s) { names.push(s.clone()); } }
    let rep = parse_all_repulsive(&dir, &names, names.len()).unwrap();
    let mut cpu = DftbCpu::new(load_sk_for_species(&dir, &sp).unwrap(), sp.clone()).unwrap();
    let (q0, x0) = (cpu.q0.clone(), frame(0));
    if mol {
        let mut s = Sys { dir: dir.clone(), sp: sp.clone(), crd: x0.clone(), mass: Vec::new(), rep, cpu };
        s.cpu.use_broyden(0.2);
        s.cpu.update_geometry(&x0).unwrap();
        let q = full_scc(&mut s, &q0).2;
        let k = kernel(&mut s, &q).transpose().as_slice().to_vec();
        let mut e = GpuDftb::new(load_sk_for_species(&dir, &sp).unwrap(), &dir, sp.clone(), x0, 1).unwrap();
        e.set_smearing(0.0);
        e.set_charges(&q.iter().map(|&a| a as f32).collect::<Vec<_>>()).unwrap();
        let mut out = e.eval(true).unwrap().forces.unwrap();
        e.shadow_start().unwrap();
        let mut xl = XlCharges::new(na, &q, Some(k)).unwrap();
        let (mut ms, mut fail) = (Vec::new(), "ok".to_string());
        for f in 1..nf {
            let x = frame(f);
            let t = std::time::Instant::now();
            let n: Vec<f32> = xl.advance().iter().map(|&a| a as f32).collect();
            match e.shadow_step(&x, &n) { Ok((_, fo, q)) => { xl.feed(|i| q[i] as f64).unwrap(); out.extend(fo); } Err(er) => { fail = format!("FAILED frame {f}: {er}"); break; } }
            if f >= from { ms.push(t.elapsed().as_secs_f64() * 1e3); }
        }
        e.prof_report("shadow_on_path"); // RUST_DFTB_PROF=evt
        out.resize(3 * na * nf, f32::NAN);
        std::fs::write(format!("{file}.f"), out.chunks(3).map(|f| format!("{:.9e} {:.9e} {:.9e}\n", f[0], f[1], f[2])).collect::<String>()).unwrap();
        ms.sort_by(f64::total_cmp);
        println!("SHADOW settled 0 ms {:.3} median {:.3} {fail}", ms.first().copied().unwrap_or(f64::NAN), ms.get(ms.len() / 2).copied().unwrap_or(f64::NAN));
        return;
    }
    cpu.update_geometry(&x0).unwrap(); cpu.set_charges(&q0); cpu.solve_scc(1, f64::INFINITY).unwrap();
    let mut g = ShadowSolid::new(SparseBsr4Gpu::new(SparseBsr4Config::default()).unwrap(), &cpu, &rep, &names, ShadowSolidConfig { n_inner: inner, n_exact: 2, r_precond: rp, skin: 0.5 }).unwrap();
    let (r, n, it) = g.settle(&x0, &q0, 1e-5, 100).unwrap();
    let k = g.charge_kernel(&x0, &n).unwrap().kernel;
    let mut xl = XlCharges::new(na, &n, Some(k.clone())).unwrap();
    g.restart_history().unwrap();
    g.runtime().prof_reset();
    let (mut out, mut ms, mut fail, mut nq) = (vec![r.forces], Vec::new(), String::new(), n);
    for f in 1..nf {
        let x = frame(f);
        let t = std::time::Instant::now();
        let res = if sub == 0 {
            let n = xl.advance().to_vec();
            g.step(&x, &n).map(|r| { xl.feed(|i| r.charges[i]).unwrap(); r })
        } else {
            let mut last = None;
            for _ in 0..sub {
                g.restart_history().unwrap();
                let r = g.step(&x, &nq);
                if let Ok(r) = &r { let d: Vec<f64> = r.charges.iter().zip(&nq).map(|(q, n)| q - n).collect(); for i in 0..na { nq[i] += (0..na).map(|j| k[i * na + j] * d[j]).sum::<f64>(); } }
                let bad = r.is_err(); last = Some(r); if bad { break; }
            }
            last.unwrap()
        };
        if f >= from { ms.push(t.elapsed().as_secs_f64() * 1e3); }
        match res { Ok(r) => out.push(r.forces), Err(e) => { fail = format!("frame {f}: {e}"); break; } }
    }
    g.runtime().prof_report("shadow_on_path"); // RUST_DFTB_PROF=evt
    out.resize(nf, vec![[f64::NAN; 3]; na]);
    std::fs::write(format!("{file}.f"), out.iter().flatten().map(|f| format!("{:.9e} {:.9e} {:.9e}\n", f[0], f[1], f[2])).collect::<String>()).unwrap();
    ms.sort_by(f64::total_cmp);
    println!("SHADOW settled {it} ms {:.3} median {:.3} {}", ms.first().copied().unwrap_or(f64::NAN), ms.get(ms.len() / 2).copied().unwrap_or(f64::NAN), if fail.is_empty() { "ok".into() } else { format!("FAILED {fail}") });
}
