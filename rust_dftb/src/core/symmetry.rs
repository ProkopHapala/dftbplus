//! Point-group detection for finite clusters, used to displace only symmetry-inequivalent atoms.
//!
//! An operation `R` (3×3 orthogonal, about the centroid) with permutation `p` maps atom `i` onto
//! `p(i)`. Response columns of atom `p(a)` follow from those of `a`:
//!   `Φ[p(i)ν, p(a)μ] = Σ R_νν' R_μμ' Φ[iν', aμ']`,  `M[p(B), p(a)μ] = Σ R_μμ' M[B, aμ']`,  `χ[p(B), p(a)] = χ[B, a]`.
//!
//! Every operation is accepted only if it maps ALL atoms within `tol` onto atoms of the same species
//! (and same net charge), so a broken symmetry just yields fewer operations, never a wrong mapping.
//! Linear clusters (no two non-collinear radius vectors) fall back to "no symmetry".

use crate::core::error::{DftbError, Result};
use nalgebra::{Matrix3, Vector3};

const DQ_TOL: f64 = 1e-4; // e; net charges of equivalent atoms must agree this well

pub struct SymOp {
    pub rot: Matrix3<f64>,
    pub perm: Vec<usize>,
}

pub struct AtomSymmetry {
    pub ops: Vec<SymOp>,
    /// Representative atoms, ascending. Only these need explicit displacement.
    pub unique: Vec<usize>,
    /// For every atom: `(representative, index into ops)`; representatives map to themselves by `ops[0]` = identity.
    pub source: Vec<(usize, usize)>,
}

impl AtomSymmetry {
    pub fn detect(coords: &[[f64; 3]], species: &[u8], dq: &[f64], tol: f64) -> Result<Self> {
        let n = coords.len();
        if species.len() != n || dq.len() != n || !tol.is_finite() || tol < 0.0 {
            return Err(DftbError::InvalidInput(format!("AtomSymmetry::detect: n={n} species={} dq={} tol={tol}", species.len(), dq.len())));
        }
        let mut ops = vec![SymOp { rot: Matrix3::identity(), perm: (0..n).collect() }];
        if tol > 0.0 && n > 2 {
            find_ops(coords, species, dq, tol, &mut ops);
        }
        let mut source = vec![(usize::MAX, 0usize); n];
        let mut unique = Vec::new();
        for a in 0..n {
            if source[a].0 != usize::MAX { continue; }
            unique.push(a);
            for (k, op) in ops.iter().enumerate() {
                let b = op.perm[a];
                if source[b].0 == usize::MAX { source[b] = (a, k); }
            }
        }
        Ok(Self { ops, unique, source })
    }

    /// Fill the columns of all non-representative atoms. Row-major `phi` (3N×3N), `m` (N×3N), `chi` (N×N).
    pub fn expand_columns(&self, phi: &mut [f64], m: &mut [f64], chi: &mut [f64]) {
        let n = self.source.len();
        let dim = 3 * n;
        assert!(phi.len() == dim * dim && m.len() == n * dim && chi.len() == n * n, "expand_columns: sizes {} {} {} for n={n}", phi.len(), m.len(), chi.len());
        for b in 0..n {
            let (a, k) = self.source[b];
            if a == b { continue; }
            let SymOp { rot: r, perm } = &self.ops[k];
            for i in 0..n {
                let j = perm[i];
                chi[j * n + b] = chi[i * n + a];
                let mi = Vector3::new(m[i * dim + 3 * a], m[i * dim + 3 * a + 1], m[i * dim + 3 * a + 2]);
                let mr = r * mi;
                let p = r * Matrix3::from_fn(|u, v| phi[(3 * i + u) * dim + 3 * a + v]) * r.transpose();
                for v in 0..3 {
                    m[j * dim + 3 * b + v] = mr[v];
                    for u in 0..3 { phi[(3 * j + u) * dim + 3 * b + v] = p[(u, v)]; }
                }
            }
        }
    }
}

fn find_ops(coords: &[[f64; 3]], species: &[u8], dq: &[f64], tol: f64, ops: &mut Vec<SymOp>) {
    let n = coords.len();
    let c0 = coords.iter().fold(Vector3::zeros(), |s, c| s + Vector3::from(*c)) / n as f64;
    let x: Vec<Vector3<f64>> = coords.iter().map(|c| Vector3::from(*c) - c0).collect();
    let rad: Vec<f64> = x.iter().map(|v| v.norm()).collect();
    let same = |i: usize, j: usize| species[i] == species[j] && (rad[i] - rad[j]).abs() < 2.0 * tol && (dq[i] - dq[j]).abs() < DQ_TOL;
    let shell = |i: usize| -> Vec<usize> { (0..n).filter(|&j| same(i, j)).collect() };

    // Reference pair (i, j): smallest shells, radius vectors well away from collinear.
    let mut order: Vec<(usize, usize)> = (0..n).filter(|&i| rad[i] > 0.5).map(|i| (shell(i).len(), i)).collect();
    order.sort_unstable();
    let Some(&(_, i0)) = order.first() else { return };
    let Some(&(_, j0)) = order.iter().find(|&&(_, j)| x[i0].cross(&x[j]).norm() > 0.2 * rad[i0] * rad[j]) else { return };

    let frame = |u: &Vector3<f64>, v: &Vector3<f64>| -> Matrix3<f64> {
        let e1 = u.normalize();
        let e3 = u.cross(v).normalize();
        Matrix3::from_columns(&[e1, e3.cross(&e1), e3])
    };
    let f0 = frame(&x[i0], &x[j0]);
    let d0 = x[i0].dot(&x[j0]);
    let find_perm = |r: &Matrix3<f64>, tol: f64| -> Option<Vec<usize>> {
        let mut used = vec![false; n];
        let mut perm = Vec::with_capacity(n);
        for i in 0..n {
            let y = r * x[i];
            let j = (0..n).find(|&j| !used[j] && same(i, j) && (x[j] - y).norm() < tol)?;
            used[j] = true;
            perm.push(j);
        }
        Some(perm)
    };
    let shell_j = shell(j0);
    for &i1 in &shell(i0) {
        for &j1 in &shell_j {
            if i1 == j1 || (x[i1].dot(&x[j1]) - d0).abs() > 4.0 * tol * (rad[i0] + rad[j0]) { continue; }
            let f1 = frame(&x[i1], &x[j1]);
            for sign in [1.0, -1.0] {
                let r0 = f1 * Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, sign)) * f0.transpose();
                // The frame of two atoms carries their position noise over the whole cluster: match loosely,
                // then least-squares refine R over all atoms (polar factor) and apply the real tolerance.
                let Some(perm) = find_perm(&r0, (20.0 * tol).min(0.1)) else { continue };
                let cov = (0..n).fold(Matrix3::zeros(), |s, i| s + x[perm[i]] * x[i].transpose());
                let svd = cov.svd(true, true);
                let (Some(u), Some(vt)) = (svd.u, svd.v_t) else { continue };
                let mut rot = u * vt;
                if rot.determinant() * sign < 0.0 {
                    // planar cluster: the out-of-plane direction is undetermined by the covariance
                    let mut uf = u;
                    let k = svd.singular_values.imin();
                    uf.column_mut(k).neg_mut();
                    rot = uf * vt;
                }
                if (0..n).any(|i| (x[perm[i]] - rot * x[i]).norm() > tol) { continue; }
                if (rot - Matrix3::identity()).norm() < 1e-6 { continue; } // already ops[0]
                ops.push(SymOp { rot, perm });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{build_diamond_sphere, Element};

    fn sym_of(coords: &[[f64; 3]], species: &[u8], tol: f64) -> AtomSymmetry {
        AtomSymmetry::detect(coords, species, &vec![0.0; coords.len()], tol).unwrap()
    }

    #[test]
    fn td_nanocrystal_has_24_ops_and_expands_a_symmetric_tensor() {
        let st = build_diamond_sphere(Element::Si, 5.431, 6.2, true, 1.48);
        let n = st.positions.len();
        let sp: Vec<u8> = st.elements.iter().map(|e| if e.symbol() == "H" { 0 } else { 1 }).collect();
        let sym = sym_of(&st.positions, &sp, 1e-4);
        eprintln!("Si-NC N={n}: ops={} unique={}", sym.ops.len(), sym.unique.len());
        assert_eq!(sym.ops.len(), 24, "Td order");
        assert_eq!(sym.unique.len(), 8);
        // Pair-additive model tensor: exactly covariant, so expansion must reproduce it to round-off.
        let dim = 3 * n;
        let (mut phi, mut m, mut chi) = (vec![0.0; dim * dim], vec![0.0; n * dim], vec![0.0; n * n]);
        for i in 0..n { for a in 0..n {
            let d = Vector3::from(st.positions[i]) - Vector3::from(st.positions[a]);
            let w = (-d.norm_squared() / 9.0).exp() * (1.0 + sp[i] as f64 + 2.0 * sp[a] as f64);
            chi[i * n + a] = w;
            for v in 0..3 { m[i * dim + 3 * a + v] = w * d[v]; for u in 0..3 { phi[(3 * i + u) * dim + 3 * a + v] = w * (d[u] * d[v] + if u == v { 0.3 } else { 0.0 }); } }
        } }
        let (p0, m0, c0) = (phi.clone(), m.clone(), chi.clone());
        for a in (0..n).filter(|a| !sym.unique.contains(a)) { for i in 0..n {
            chi[i * n + a] = f64::NAN;
            for v in 0..3 { m[i * dim + 3 * a + v] = f64::NAN; for u in 0..3 { phi[(3 * i + u) * dim + 3 * a + v] = f64::NAN; } }
        } }
        sym.expand_columns(&mut phi, &mut m, &mut chi);
        let err = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f64, |s, d| if d.is_nan() { f64::INFINITY } else { s.max(d) });
        let e = (err(&phi, &p0), err(&m, &m0), err(&chi, &c0));
        eprintln!("expansion max error phi={:.2e} m={:.2e} chi={:.2e}", e.0, e.1, e.2);
        assert!(e.0 < 1e-9 && e.1 < 1e-9 && e.2 < 1e-9, "{e:?}");
    }

    #[test]
    fn broken_symmetry_and_special_shapes() {
        let st = build_diamond_sphere(Element::Si, 5.431, 6.2, true, 1.48);
        let sp: Vec<u8> = st.elements.iter().map(|e| if e.symbol() == "H" { 0 } else { 1 }).collect();
        let mut crd = st.positions.clone();
        crd[7] = [crd[7][0] + 0.013, crd[7][1] - 0.021, crd[7][2] + 0.008];
        assert_eq!(sym_of(&crd, &sp, 1e-4).unique.len(), crd.len(), "a displaced atom must kill all operations");
        // planar hexagon D6h (24 ops, 1 inequivalent atom), linear chain (identity only)
        let hex: Vec<[f64; 3]> = (0..6).map(|k| { let t = std::f64::consts::PI / 3.0 * k as f64; [1.4 * t.cos(), 1.4 * t.sin(), 0.0] }).collect();
        let h = sym_of(&hex, &[1; 6], 1e-4);
        assert_eq!((h.ops.len(), h.unique.len()), (24, 1));
        let lin = [[0.0; 3], [1.1, 0.0, 0.0], [2.2, 0.0, 0.0]];
        assert_eq!(sym_of(&lin, &[1; 3], 1e-4).unique.len(), 3);
    }
}
