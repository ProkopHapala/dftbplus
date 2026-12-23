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

fn load(file: &str) -> Sys {
    let base = std::env::var("RUST_DFTB_SLAKOS_ROOT").unwrap_or_else(|_| "/home/prokophapala/SIMULATIONS/dftbplus/slakos".into());
    let dir = format!("{base}/mio/mio-1-1");
    let x = parse_xyz(&format!("{}/../data/xyz/{file}", env!("CARGO_MANIFEST_DIR"))).unwrap();
    let sp = x.species.clone();
    let mut u: Vec<String> = Vec::new();
    for s in &sp { if !u.contains(s) { u.push(s.clone()); } }
    let rep = parse_all_repulsive(&dir, &u, u.len()).unwrap();
    let cpu = DftbCpu::new(load_sk_for_species(&dir, &sp).unwrap(), sp.clone()).unwrap();
    let all = [Element::H, Element::C, Element::N, Element::O];
    let mass = sp.iter().map(|s| all.iter().find(|e| e.symbol() == s).unwrap_or_else(|| panic!("no mass for {s}")).mass()).collect();
    Sys { dir, sp, crd: x.coords.clone(), mass, rep, cpu }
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

struct Traj { e: Vec<f64>, res: f64, df: f64, de: f64, crd: Vec<[f64; 3]>, diag: usize, ms: f64, rot: f64, gemm: f64, dead: usize }

fn run(file: &str, mode: &str, steps: usize, dt: f64, k0: Option<&DMatrix<f64>>) -> Traj {
    let mut s = load(file);
    let na = s.crd.len();
    let mut v = velocities(&s.mass, 300.0, 0);
    s.cpu.use_broyden(0.2);
    s.cpu.update_geometry(&s.crd).unwrap();
    let q0 = s.cpu.q0.clone();
    let (_, mut f, mut q) = full_scc(&mut s, &q0);
    let mut kmat = { let r = s.cpu.build_result(); let y = s.cpu.cholesky_l.transpose() * r.eigenvectors.columns(0, s.cpu.n_occ); &y * y.transpose() };
    let mut u = s.cpu.eigenvectors.clone();
    let mut u_old = u.clone();
    let mut xo = XlOrbitals::new(&u);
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
                out.res = out.res.max(xl.feed(|i| r.2[i]).unwrap()); e = r.0; f = r.1.forces.clone(); q = r.2; out.diag += 1;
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
            m if m.starts_with("xl64") || m.starts_with("xl32") => { // "xl32 <inner> <eta mHa> <refresh period> <short 0|1>"
                let p: Vec<f64> = m.split(' ').skip(1).map(|x| x.parse().unwrap()).collect();
                let n = xl.advance().to_vec();
                let h = s.cpu.hamiltonian_at(&n);
                xo.short = p[3] == 1.0;
                if step > 0 && step % p[2] as usize == 0 { xo.refresh(&h, s.cpu.n_occ); }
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
