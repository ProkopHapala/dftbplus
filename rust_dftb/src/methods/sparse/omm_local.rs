//! Localized occupied orbitals on top of `OmmDftbEngine`: Lewis start, supports, and the measurement of the truncation error.
//!
//! C stays dense on the device and a 0/1 mask (`OmmSolver::set_support`) confines it, so this measures the PHYSICS of the
//! truncation with the f32 solver we already have; it does not yet save time.
//! Guess and support are plain data (`write_c`, `set_support`), so a learned model can replace either one.
//! Lewis structure after `scripts/LBO_ML/lmo_relax.py::lewis_orbitals`; p order here is (py, pz, px).

use super::bsr4::{Bsr4Matrix, BS, BS2};
use super::omm::OmmDftbEngine;
use crate::core::error::{DftbError, Result};
use nalgebra::{DMatrix, SymmetricEigen, Vector3};
use std::time::Instant;

const HA_EV: f64 = 27.211_386;
type V3 = Vector3<f64>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrbKind { Sigma, Pi, Lone }

/// A bond orbital or lone pair: coefficients (s, vector p) on its home atoms.
pub struct LewisOrbital { pub kind: OrbKind, pub parts: Vec<(usize, f64, V3)> }

// before E84: fn lewis_params(...), private; the fragments of lmo_spheres.rs use the same covalent radii
pub(super) fn lewis_params(sym: &str) -> Result<(f64, i32, i32)> { // covalent radius Å, bonds wanted, valence electrons
    Ok(match sym { "H" => (0.31, 1, 1), "C" => (0.76, 4, 4), "Si" => (1.11, 4, 4), "N" => (0.71, 3, 5), "O" => (0.66, 2, 6), "S" => (1.05, 2, 6),
        _ => return Err(DftbError::InvalidInput(format!("lewis_orbitals: element {sym} not supported"))) })
}

/// Double bonds: one more for atom `u` along an alternating path (Kuhn). Every atom is visited once.
fn augment(u: usize, nb: &[Vec<usize>], need: &mut [i32], pis: &mut Vec<(usize, usize)>, seen: &mut [bool]) -> bool {
    seen[u] = true;
    for &j in &nb[u] {
        if !seen[j] && need[j] > 0 { need[j] -= 1; pis.push((u, j)); return true; }
    }
    for &j in &nb[u] {
        if seen[j] { continue; }
        for e in 0..pis.len() {
            let (a, b) = pis[e];
            let k = if a == j { b } else if b == j { a } else { continue };
            if seen[k] || k == u { continue; }
            seen[j] = true;
            if augment(k, nb, need, pis, seen) { pis[e] = (u, j); return true; }
        }
    }
    false
}

/// Sigma bonds, pi bonds and lone pairs of a closed-shell Lewis structure. For conjugated systems any Kekulé structure will do: it is a start.
pub fn lewis_orbitals(species: &[String], x: &[[f64; 3]]) -> Result<Vec<LewisOrbital>> {
    let n = species.len();
    let par = species.iter().map(|s| lewis_params(s)).collect::<Result<Vec<_>>>()?;
    let r: Vec<V3> = x.iter().map(|p| V3::new(p[0], p[1], p[2])).collect();
    let nb: Vec<Vec<usize>> = (0..n).map(|i| (0..n).filter(|&j| j != i && (r[i] - r[j]).norm() < 1.25 * (par[i].0 + par[j].0)).collect()).collect();
    let mut need: Vec<i32> = (0..n).map(|i| par[i].1 - nb[i].len() as i32).collect();
    if let Some(i) = need.iter().position(|&k| k < 0) { return Err(DftbError::InvalidInput(format!("lewis_orbitals: atom {i} ({}) has {} neighbours", species[i], nb[i].len()))); }
    let mut pis: Vec<(usize, usize)> = Vec::new();
    loop { // greedy: the atom with the fewest choices first
        let open = |i: usize, need: &[i32]| nb[i].iter().filter(|&&j| need[j] > 0).count();
        let Some(i) = (0..n).filter(|&i| need[i] > 0 && open(i, &need) > 0).min_by_key(|&i| open(i, &need)) else { break };
        let j = *nb[i].iter().filter(|&&j| need[j] > 0).min_by_key(|&&j| open(j, &need)).unwrap();
        pis.push((i, j)); need[i] -= 1; need[j] -= 1;
    }
    for i in 0..n { while need[i] > 0 {
        need[i] -= 1;
        if !augment(i, &nb, &mut need, &mut pis, &mut vec![false; n]) { return Err(DftbError::InvalidInput(format!("lewis_orbitals: no closed-shell structure, atom {i} ({}) at {:?} lacks a bond", species[i], x[i]))); }
    } }
    let hyb = |a: usize, v: V3| -> (usize, f64, V3) {
        if species[a] == "H" { return (a, 1.0, V3::zeros()); }
        let l = if nb[a].len() > 1 { (nb[a].len() - 1) as f64 } else { 2.0 };
        (a, (1.0 / (1.0 + l)).sqrt(), v.normalize() * (l / (1.0 + l)).sqrt())
    };
    // Normal of the local plane: first direction and the first one not parallel to it, from neighbours, then second neighbours, then a fixed vector.
    let normal = |a: usize| -> V3 {
        let mut d: Vec<V3> = nb[a].iter().map(|&j| (r[j] - r[a]).normalize()).collect();
        for &j in &nb[a] { for &k in &nb[j] { if k != a { d.push((r[k] - r[j]).normalize()); } } }
        d.push(V3::new(0.31, 0.79, 0.52).normalize());
        d.iter().skip(1).map(|e| d[0].cross(e)).find(|c| c.norm() > 0.2).expect("fixed vectors are not all parallel").normalize()
    };
    let mut out = Vec::new();
    for i in 0..n { for &j in &nb[i] { if i < j { out.push(LewisOrbital { kind: OrbKind::Sigma, parts: vec![hyb(i, r[j] - r[i]), hyb(j, r[i] - r[j])] }); } } }
    let mut npi = vec![0usize; n];
    for &(i, j) in &pis {
        let ax = (r[j] - r[i]).normalize();
        let mut z = if npi[i] <= npi[j] { normal(i) } else { normal(j) };
        if npi[i].max(npi[j]) > 0 { z = ax.cross(&z); }
        z = (z - ax * ax.dot(&z)).normalize();
        out.push(LewisOrbital { kind: OrbKind::Pi, parts: vec![(i, 0.0, z), (j, 0.0, z)] });
        npi[i] += 1; npi[j] += 1;
    }
    for a in 0..n {
        for l in 0..(par[a].2 as usize - nb[a].len() - npi[a]) / 2 {
            let z = normal(a);
            let s: V3 = -nb[a].iter().map(|&j| (r[j] - r[a]).normalize()).sum::<V3>();
            let (kind, p) = if nb[a].len() == 1 { if l == 0 { (OrbKind::Lone, hyb(a, s)) } else { (OrbKind::Lone, (a, 0.0, z.cross(&s).normalize())) } }
                else if nb[a].len() == 2 && npi[a] == 0 { (OrbKind::Lone, hyb(a, s + z * if l == 0 { -1.2 } else { 1.2 })) }
                else if s.norm() > 0.3 { (OrbKind::Lone, hyb(a, s)) } else { (OrbKind::Pi, (a, 0.0, z)) };
            out.push(LewisOrbital { kind, parts: vec![p] });
        }
    }
    Ok(out)
}

/// Sparse (BSR4) times dense, f64.
fn spmm(a: &Bsr4Matrix, x: &DMatrix<f64>) -> DMatrix<f64> {
    let mut y = DMatrix::zeros(x.nrows(), x.ncols());
    for k in 0..x.ncols() {
        let (xk, mut yk) = (x.column(k), y.column_mut(k));
        let xk = xk.as_slice();
        for i in 0..a.n_atom { for b in a.row_ptr[i] as usize..a.row_ptr[i + 1] as usize {
            let (v, j) = (&a.values[b * BS2..], a.col_idx[b] as usize * BS);
            for r in 0..BS { for c in 0..BS { yk[i * BS + r] += v[r * BS + c] as f64 * xk[j + c]; } }
        } }
    }
    y
}

/// Converged untruncated state and its localized orbitals.
pub struct LocalReference {
    pub c: DMatrix<f64>, // [n_atom*4, m], CᵀSC = 1
    pub kind: Vec<OrbKind>,
    pub home: Vec<Vec<usize>>,
    pub e: Vec<f64>, // orbital energies <i|H|i> [Ha]
    hdiag: Vec<f64>,
    pub energy: f64,
    pub forces: Vec<[f64; 3]>,
    pub charges: Vec<f64>,
    pub gap_ev: f64,
    pub guess_quality: f64, // smallest singular value of <occupied|Lewis>
    ms: f64,
}

const TOL_G: f64 = 3e-6;
const E_TOL_MEV: f64 = 0.02; // per atom, gain of the last 10 steps
const MAX_STEPS: usize = 1000;

/// Full solve, then localize: project the Lewis orbitals on the occupied space and orthonormalize them symmetrically.
pub fn reference(eng: &mut OmmDftbEngine) -> Result<LocalReference> {
    let t0 = Instant::now();
    eng.omm.set_support(None)?;
    eng.solve_scc_and_forces(40, 1e-6, TOL_G, 300)?;
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    let (n, m) = (eng.species.len() * BS, eng.omm.n_occ());
    let c0 = DMatrix::from_row_slice(n, m, &eng.omm.read_c()?).map(|x| x as f64);
    let lew = lewis_orbitals(&eng.species, &eng.coords)?;
    if lew.len() != m { return Err(DftbError::InvalidInput(format!("localize: {} Lewis orbitals, {m} occupied", lew.len()))); }
    let mut g = DMatrix::zeros(n, m);
    for (k, o) in lew.iter().enumerate() { for &(a, s, p) in &o.parts {
        g[(a * BS, k)] += s;
        if eng.ctx.atom_n_orb[a] == 4 { for (r, d) in [(1, p.y), (2, p.z), (3, p.x)] { g[(a * BS + r, k)] += d; } }
    } }
    let sc = spmm(&eng.s_bsr, &c0);
    let o = c0.transpose() * &sc;
    let l = o.cholesky().ok_or_else(|| DftbError::SccNotConverged("localize: occupied orbitals are linearly dependent".into()))?.l();
    let q = l.solve_lower_triangular(&c0.transpose()).unwrap().transpose(); // S-orthonormal
    let a = q.transpose() * spmm(&eng.s_bsr, &g);
    let ev = SymmetricEigen::new(a.transpose() * &a); // Löwdin
    let smin = ev.eigenvalues.min().max(0.0).sqrt();
    if smin < 1e-3 { return Err(DftbError::InvalidInput(format!("localize: Lewis orbitals miss part of the occupied space (smallest singular value {smin:.1e})"))); }
    let inv = &ev.eigenvectors * DMatrix::from_diagonal(&ev.eigenvalues.map(|x| 1.0 / x.sqrt())) * ev.eigenvectors.transpose();
    let c = q * (a * inv);
    let hc = spmm(&eng.h_scc_bsr, &c);
    let e = (0..m).map(|k| c.column(k).dot(&hc.column(k))).collect();
    let hdiag = (0..n).map(|i| { let a = i / BS; let b = (eng.h_scc_bsr.row_ptr[a]..eng.h_scc_bsr.row_ptr[a + 1]).find(|&b| eng.h_scc_bsr.col_idx[b as usize] as usize == a).unwrap() as usize; eng.h_scc_bsr.values[b * BS2 + (i % BS) * (BS + 1)] as f64 }).collect();
    let (_, homo, lumo) = eng.omm.spectral_bounds(&eng.h_scc_bsr, &eng.s_bsr, &eng.ctx.atom_n_orb)?;
    Ok(LocalReference { c, kind: lew.iter().map(|o| o.kind).collect(), home: lew.iter().map(|o| o.parts.iter().map(|p| p.0).collect()).collect(), e, hdiag,
        energy: eng.energy, forces: eng.forces.clone(), charges: eng.charges.clone(), gap_ev: (lumo - homo) * HA_EV, guess_quality: smin, ms })
}

impl LocalReference {
    pub fn summary(&self, name: &str) -> String {
        let mut s = format!("[local '{name}'] {} atoms, {} orbitals, gap {:.2} eV, smallest singular value of the Lewis guess {:.2}, full solve {:.0} ms", self.forces.len(), self.e.len(), self.gap_ev, self.guess_quality, self.ms);
        for k in [OrbKind::Sigma, OrbKind::Pi, OrbKind::Lone] {
            let e: Vec<f64> = self.e.iter().zip(&self.kind).filter(|x| *x.1 == k).map(|x| x.0 * HA_EV).collect();
            if !e.is_empty() { s += &format!("\n    {k:?}: {} orbitals, energy {:.1} .. {:.1} eV", e.len(), e.iter().cloned().fold(f64::MAX, f64::min), e.iter().cloned().fold(f64::MIN, f64::max)); }
        }
        s
    }

    /// atoms x orbitals: is atom `a` in the support of orbital `k`? Home atoms always are.
    fn support(&self, x: &[[f64; 3]], rule: &str) -> Result<Vec<Vec<bool>>> {
        let w: Vec<&str> = rule.split_whitespace().collect();
        let bad = || DftbError::InvalidInput(format!("support rule '{rule}': use 'radii <sigma> <pi> [<lone>]', 'energy <Rmin> <Rmax>' or 'weight <eps>'"));
        let p = w.iter().skip(1).map(|t| t.parse::<f64>().map_err(|_| bad())).collect::<Result<Vec<f64>>>()?;
        let na = x.len();
        let dist = |a: usize, k: usize| self.home[k].iter().map(|&h| (0..3).map(|d| (x[a][d] - x[h][d]).powi(2)).sum::<f64>().sqrt()).fold(f64::MAX, f64::min);
        let (lo, hi) = self.e.iter().fold((f64::MAX, f64::MIN), |(l, h), &e| (l.min(e), h.max(e)));
        let by_radius = |rad: &dyn Fn(usize) -> f64| (0..self.e.len()).map(|k| { let r = rad(k); (0..na).map(|a| r < 0.0 || dist(a, k) <= r.max(1e-6)).collect() }).collect();
        match (w.first().copied(), p.as_slice()) {
            (Some("radii"), [s, q]) => Ok(by_radius(&|k| if self.kind[k] == OrbKind::Pi { *q } else { *s })),
            (Some("radii"), [s, q, l]) => Ok(by_radius(&|k| match self.kind[k] { OrbKind::Sigma => *s, OrbKind::Pi => *q, OrbKind::Lone => *l })),
            (Some("energy"), [r0, r1]) => Ok(by_radius(&|k| r0 + (r1 - r0) * (self.e[k] - lo) / (hi - lo))),
            // second-order loss 2 Σ C²(H_μμ - e) on the atom, eV; needs the untruncated orbital, so it is a bound for what a good rule can do
            (Some("weight"), [eps]) => Ok((0..self.e.len()).map(|k| (0..na).map(|a| self.home[k].contains(&a) || (a * BS..a * BS + BS).map(|i| 2.0 * self.c[(i, k)].powi(2) * (self.hdiag[i] - self.e[k]).max(0.15)).sum::<f64>() * HA_EV > *eps).collect()).collect()),
            _ => Err(bad()),
        }
    }
}

/// 0/1 mask and the cut reference orbitals, in the layout of `OmmSolver`.
fn cut_reference(eng: &OmmDftbEngine, r: &LocalReference, sup: &[Vec<bool>]) -> (Vec<u8>, Vec<f32>) {
    let (na, m) = (eng.species.len(), r.e.len());
    let (mut mask, mut c) = (vec![0u8; na * BS * m], vec![0.0f32; na * BS * m]);
    for k in 0..m { for a in 0..na { if sup[k][a] { for i in a * BS..a * BS + eng.ctx.atom_n_orb[a] as usize { mask[i * m + k] = 1; c[i * m + k] = r.c[(i, k)] as f32; } } } }
    (mask, c)
}

/// Force of the truncated solution along the direction of its error, against the finite difference of the truncated energy at fixed supports.
pub fn force_check(eng: &mut OmmDftbEngine, r: &LocalReference, rule: &str) -> Result<String> {
    const H: f64 = 0.01; // Å
    let (mask, c) = cut_reference(eng, r, &r.support(&eng.coords, rule)?);
    let x0 = eng.coords.clone();
    eng.charges.copy_from_slice(&r.charges);
    eng.omm.write_c(&c)?;
    eng.omm.set_support(Some(&mask))?;
    let e_tol = 0.05 * E_TOL_MEV * 1e-3 / HA_EV * x0.len() as f64;
    let mut run = |eng: &mut OmmDftbEngine| -> Result<f64> { eng.minimize_total_energy(0.25 * TOL_G, e_tol, 2000)?; eng.energy_and_forces()?; Ok(eng.energy) };
    let res = (|| {
        run(eng)?;
        let d: Vec<[f64; 3]> = eng.forces.iter().zip(&r.forces).map(|(f, g)| std::array::from_fn(|k| f[k] - g[k])).collect();
        let norm = d.iter().flatten().map(|x| x * x).sum::<f64>().sqrt();
        let along = |f: &[[f64; 3]]| f.iter().zip(&d).map(|(f, d)| (0..3).map(|k| f[k] * d[k]).sum::<f64>()).sum::<f64>() / norm * HA_EV;
        let (f_an, f_full) = (along(&eng.forces), along(&r.forces));
        let mut e = [0.0; 2];
        for (e, s) in e.iter_mut().zip([H, -H]) {
            let x: Vec<[f64; 3]> = x0.iter().zip(&d).map(|(x, d)| std::array::from_fn(|k| x[k] + s * d[k] / norm)).collect();
            eng.update_geometry(&x)?;
            *e = run(eng)?;
        }
        Ok(format!("  {rule:<18} force along its error [eV/A]: analytic {f_an:.4}, finite difference of the truncated energy {:.4}, full solve {f_full:.4}", (e[1] - e[0]) / (2.0 * H) * HA_EV))
    })();
    eng.omm.set_support(None)?;
    eng.update_geometry(&x0)?;
    res
}

/// Solve with supports from `rule`, starting from the cut reference orbitals; errors against the full solve by the same solver.
pub fn test_rule(eng: &mut OmmDftbEngine, r: &LocalReference, rule: &str) -> Result<String> {
    let (na, m) = (eng.species.len(), r.e.len());
    let sup = r.support(&eng.coords, rule)?;
    let (mask, c) = cut_reference(eng, r, &sup);
    let mut size = String::new();
    for kd in [OrbKind::Sigma, OrbKind::Pi, OrbKind::Lone] {
        let v: Vec<usize> = (0..m).filter(|&k| r.kind[k] == kd).map(|k| sup[k].iter().filter(|x| **x).count()).collect();
        size += &if v.is_empty() { "    - ".into() } else { format!("{:>6.1}", v.iter().sum::<usize>() as f64 / v.len() as f64) };
    }
    let fill = mask.iter().map(|&x| x as usize).sum::<usize>() as f64 / (m * eng.ctx.atom_n_orb.iter().map(|&x| x as usize).sum::<usize>()) as f64;
    eng.charges.copy_from_slice(&r.charges);
    eng.omm.write_c(&c)?;
    eng.omm.set_support(Some(&mask))?;
    let t0 = Instant::now();
    let res = eng.minimize_total_energy(0.25 * TOL_G, E_TOL_MEV * 1e-3 / HA_EV * na as f64, MAX_STEPS);
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    if res.is_ok() { eng.energy_and_forces()?; }
    eng.omm.set_support(None)?;
    let head = format!("  {rule:<18} atoms/orb s,pi,lone {size}  C kept {:>5.1}%", fill * 100.0);
    let it = match res { Ok(x) => x, Err(e) => return Ok(format!("{head}  FAILED: {e}")) };
    let df: Vec<f64> = eng.forces.iter().zip(&r.forces).map(|(f, g)| (0..3).map(|d| (f[d] - g[d]).powi(2)).sum::<f64>().sqrt() * HA_EV).collect();
    let dq = eng.charges.iter().zip(&r.charges).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    let ne = eng.charges.iter().sum::<f64>() - r.charges.iter().sum::<f64>();
    Ok(format!("{head}  dE {:>8.3} meV/at  dF max {:.4} rms {:.4} eV/A  dq max {dq:.1e} (sum {ne:+.0e})  {it} it {ms:.0} ms",
        (eng.energy - r.energy) * HA_EV * 1e3 / na as f64, df.iter().cloned().fold(0.0, f64::max), (df.iter().map(|x| x * x).sum::<f64>() / na as f64).sqrt()))
}

fn write_npy<T: Copy>(path: &std::path::Path, descr: &str, shape: &str, v: &[T]) -> Result<()> {
    let mut h = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': ({shape},), }}");
    while (h.len() + 11) % 64 != 0 { h.push(' '); }
    h.push('\n');
    let mut b = b"\x93NUMPY\x01\x00".to_vec();
    b.extend((h.len() as u16).to_le_bytes());
    b.extend(h.as_bytes());
    // SAFETY: T is f32, f64 or u32 here: plain numbers without padding.
    b.extend(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) });
    std::fs::write(path, b).map_err(|e| DftbError::InvalidInput(format!("export: cannot write {}: {e}", path.display())))
}

/// Matrices of the present geometry as .npy for the Python prototypes in `scripts/LBO_ML`: H0, S (BSR4), gamma, charges, coordinates and
/// Lewis orbitals. Charges are those of the last solve. Units Ha, coordinates Å, p order (py, pz, px).
pub fn export(eng: &OmmDftbEngine, dir: &str) -> Result<()> {
    let d = std::path::Path::new(dir);
    std::fs::create_dir_all(d).map_err(|e| DftbError::InvalidInput(format!("export: cannot create {dir}: {e}")))?;
    let (na, nb) = (eng.species.len(), eng.s_bsr.col_idx.len());
    let lew = lewis_orbitals(&eng.species, &eng.coords)?;
    let m = lew.len();
    if m != eng.omm.n_occ() { return Err(DftbError::InvalidInput(format!("export: {m} Lewis orbitals, {} occupied", eng.omm.n_occ()))); }
    let (mut g, mut home) = (vec![0.0f64; na * BS * m], vec![0u32; 2 * m]);
    for (k, o) in lew.iter().enumerate() {
        home[2 * k] = o.parts[0].0 as u32; home[2 * k + 1] = o.parts[o.parts.len() - 1].0 as u32;
        for &(a, s, p) in &o.parts {
            let norb = eng.ctx.atom_n_orb[a] as usize;
            for (r, x) in [s, p.y, p.z, p.x].into_iter().enumerate().take(norb) { g[(a * BS + r) * m + k] += x; }
        }
    }
    let kind: Vec<u32> = lew.iter().map(|o| o.kind as u32).collect();
    let norb: Vec<u32> = eng.ctx.atom_n_orb.iter().map(|&x| x as u32).collect();
    let x: Vec<f64> = eng.coords.iter().flatten().copied().collect();
    write_npy(&d.join("row_ptr.npy"), "<u4", &format!("{}", na + 1), &eng.s_bsr.row_ptr)?;
    write_npy(&d.join("col_idx.npy"), "<u4", &format!("{nb}"), &eng.s_bsr.col_idx)?;
    write_npy(&d.join("h0.npy"), "<f4", &format!("{nb}, 4, 4"), &eng.h0_bsr.values[..nb * BS2])?;
    write_npy(&d.join("s.npy"), "<f4", &format!("{nb}, 4, 4"), &eng.s_bsr.values[..nb * BS2])?;
    write_npy(&d.join("gamma.npy"), "<f8", &format!("{na}, {na}"), &eng.gamma_mat)?;
    write_npy(&d.join("q.npy"), "<f8", &format!("{na}"), &eng.charges)?;
    write_npy(&d.join("q0.npy"), "<f8", &format!("{na}"), &eng.q0)?;
    write_npy(&d.join("x.npy"), "<f8", &format!("{na}, 3"), &x)?;
    write_npy(&d.join("norb.npy"), "<u4", &format!("{na}"), &norb)?;
    write_npy(&d.join("lewis.npy"), "<f8", &format!("{}, {m}", na * BS), &g)?;
    write_npy(&d.join("kind.npy"), "<u4", &format!("{m}"), &kind)?;
    write_npy(&d.join("home.npy"), "<u4", &format!("{m}, 2"), &home)?;
    std::fs::write(d.join("species.txt"), eng.species.join(" ")).map_err(|e| DftbError::InvalidInput(format!("export: {e}")))
}

/// Independent check of orbitals made elsewhere (`scripts/LBO_ML/sparse_step.py`): `dir` holds x.f64 [atoms, 3] and, for k = 0.., C<k>.f32 [atoms*4, orbitals]
/// and q<k>.f32. Prints energy and force errors of each against the converged solve, and how many steps the present solver needs from C0.
pub fn check_orbitals(eng: &mut OmmDftbEngine, dir: &str) -> Result<()> {
    let read = |f: &str| std::fs::read(format!("{dir}/{f}")).map_err(|e| DftbError::InvalidInput(format!("check_orbitals: {dir}/{f}: {e}")));
    let f32s = |b: Vec<u8>| -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
    let x: Vec<f64> = read("x.f64")?.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    let (na, m) = (eng.species.len(), eng.omm.n_occ());
    if x.len() != 3 * na { return Err(DftbError::InvalidInput(format!("check_orbitals: {} coordinates for {na} atoms", x.len()))); }
    let load = |eng: &mut OmmDftbEngine, k: usize| -> Result<()> {
        let (c, q) = (f32s(read(&format!("C{k}.f32"))?), f32s(read(&format!("q{k}.f32"))?));
        if c.len() != na * BS * m || q.len() != na { return Err(DftbError::InvalidInput(format!("check_orbitals: C{k} has {} numbers, q{k} {}; {na} atoms, {m} orbitals", c.len(), q.len()))); }
        for a in 0..na { eng.charges[a] = q[a] as f64; }
        eng.omm.write_c(&c)
    };
    eng.omm.set_support(None)?;
    eng.update_geometry(&x.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect::<Vec<_>>())?;
    load(eng, 0)?;
    let t0 = Instant::now();
    let loose = eng.minimize_total_energy(0.25 * TOL_G, E_TOL_MEV * 1e-3 / HA_EV * na as f64, MAX_STEPS)?;
    let (ms_loose, e_loose) = (t0.elapsed().as_secs_f64() * 1e3, { eng.energy_and_forces()?; eng.energy });
    let t0 = Instant::now();
    eng.solve_scc_and_forces(40, 1e-6, TOL_G, 300)?;
    let (e, f) = (eng.energy, eng.forces.clone());
    let mev = |de: f64| de * HA_EV * 1e3 / na as f64;
    eprintln!("  present solver from the same start: {loose} steps, {ms_loose:.0} ms to {:.3} meV/atom (then {:.0} ms to full convergence)", mev(e_loose - e), t0.elapsed().as_secs_f64() * 1e3);
    for k in 0.. {
        if !std::path::Path::new(&format!("{dir}/C{k}.f32")).exists() { break; }
        load(eng, k)?;
        eng.minimize_total_energy(1e9, 0.0, 1)?; // the first gradient passes: orbitals unchanged, only H, D and the occupied block are built
        eng.energy_and_forces()?;
        let d: Vec<f64> = eng.forces.iter().zip(&f).map(|(a, b)| (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f64>().sqrt() * HA_EV).collect();
        eprintln!("  after {k} learned steps: dE {:>8.4} meV/atom   dF max {:.4} rms {:.4} eV/A", mev(eng.energy - e), d.iter().cloned().fold(0.0, f64::max), (d.iter().map(|x| x * x).sum::<f64>() / na as f64).sqrt());
    }
    Ok(())
}
