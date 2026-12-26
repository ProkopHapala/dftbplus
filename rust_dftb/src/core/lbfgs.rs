//! L-BFGS steps for a geometry, one force evaluation per step, no line search. Port of `lbfgs` in `scripts/LBO_ML/relax_cl.py`.
//! The displacement of the atom that moves most is limited to `step`. Pairs (step, change of force) without positive curvature are not stored: they come from errors of the forces or negative modes.

type V = Vec<[f64; 3]>;
fn dot(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 { a.iter().zip(b).map(|(a, b)| a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).sum() }
/// Length of the longest vector.
pub fn largest(a: &[[f64; 3]]) -> f64 { a.iter().map(|v| v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).fold(0.0, f64::max).sqrt() }

pub struct Lbfgs { k0: f64, step: f64, s: Vec<V>, y: Vec<V>, rho: Vec<f64>, al: Vec<f64>, n: usize, head: usize, d: V, f: V, moved: bool }

impl Lbfgs {
    /// `k0`: start value of the force constant [eV/Å^2]; `step`: largest displacement of an atom [Å]; `mem`: stored pairs.
    pub fn new(n_atom: usize, k0: f64, step: f64, mem: usize) -> Self { let z = || vec![[0.0; 3]; n_atom]; Self { k0, step, s: (0..mem).map(|_| z()).collect(), y: (0..mem).map(|_| z()).collect(), rho: vec![0.0; mem], al: vec![0.0; mem], n: 0, head: 0, d: z(), f: z(), moved: false } }
    /// Moves `x`, whose forces are `f`.
    pub fn next(&mut self, x: &mut [[f64; 3]], f: &[[f64; 3]]) {
        let m = self.s.len();
        if self.moved { // pair of the last step
            let h = self.head; for i in 0..f.len() { for k in 0..3 { self.y[h][i][k] = self.f[i][k] - f[i][k]; } } let sy = dot(&self.d, &self.y[h]);
            if sy > 1e-4 * (dot(&self.d, &self.d) * dot(&self.y[h], &self.y[h])).sqrt() { self.s[h].copy_from_slice(&self.d); self.rho[h] = 1.0 / sy; self.head = (h + 1) % m; self.n = (self.n + 1).min(m); }
        }
        self.f.copy_from_slice(f); self.d.copy_from_slice(f); let at = |j: usize| (self.head + m - 1 - j) % m; // j-th newest
        for j in 0..self.n { let p = at(j); let a = self.rho[p] * dot(&self.s[p], &self.d); self.al[p] = a; for (d, y) in self.d.iter_mut().zip(&self.y[p]) { for k in 0..3 { d[k] -= a * y[k]; } } }
        self.d.iter_mut().flatten().for_each(|v| *v /= self.k0);
        for j in (0..self.n).rev() { let p = at(j); let b = self.al[p] - self.rho[p] * dot(&self.y[p], &self.d); for (d, s) in self.d.iter_mut().zip(&self.s[p]) { for k in 0..3 { d[k] += b * s[k]; } } }
        let c = (self.step / largest(&self.d).max(1e-30)).min(1.0); for (x, d) in x.iter_mut().zip(&mut self.d) { for k in 0..3 { d[k] *= c; x[k] += d[k]; } } self.moved = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Chain of springs between fixed ends with force constants 1 - 40 eV/Å^2 and a weak quartic term.
    #[test]
    fn relaxes_a_chain() {
        let n = 20; let mut x: V = (0..n).map(|i| [i as f64 + 0.3 * (1.7 * i as f64).sin(), 0.4 * (i as f64).cos(), 0.2]).collect(); let force = |x: &V| -> V { let mut f = vec![[0.0; 3]; n]; for i in 0..=n { let k0 = 1.0 + 39.0 * ((i * 7) % 11) as f64 / 10.0; for k in 0..3 { let e = |j: isize| if j < 0 { [-1.0, 0.0, 0.0][k] } else if j as usize >= n { [n as f64, 0.0, 0.0][k] } else { x[j as usize][k] }; let d = e(i as isize) - e(i as isize - 1) - if k == 0 { 1.0 } else { 0.0 }; let g = k0 * (d + d * d * d); if i < n { f[i][k] -= g; } if i > 0 { f[i - 1][k] += g; } } } f };
        let mut o = Lbfgs::new(n, 70.0, 0.1, 30); let mut it = 0; loop { let f = force(&x); if largest(&f) < 1e-6 { break; } it += 1; assert!(it < 300, "force {:.1e} after {it} steps", largest(&f)); o.next(&mut x, &f); }
        let e = x.iter().enumerate().map(|(i, p)| (p[0] - i as f64).abs() + p[1].abs() + p[2].abs()).fold(0.0, f64::max); println!("{it} steps, largest distance from the minimum {e:.1e}"); assert!(e < 1e-4);
    }
}
