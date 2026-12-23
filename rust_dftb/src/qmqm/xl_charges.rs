//! Charges as dynamical variables for molecular dynamics with ONE diagonalization per step (XL-BOMD).
//!
//! `n` follows a Verlet equation around the electronic ground state, `n̈ = ω²·K(q[n] − n)`, with the weak
//! dissipation of Niklasson et al., J. Chem. Phys. 130, 214109 (2009), K = 5. The energy and forces must be those
//! of the shadow functional at carried charges (`DftbCpu::eval_carried_charges`, `GpuDftb::eval` after
//! `set_charges(n)`), otherwise the total energy drifts.
//! `K` is the inverse charge Jacobian (one matrix for the trajectory), or a scalar when none is given.

use crate::{DftbError, Result};

const KAPPA: f64 = 1.82;
const ALPHA: f64 = 0.018;
const C: [f64; 6] = [-6.0, 14.0, -8.0, -3.0, 4.0, -1.0];
/// Stand-in for the kernel: small enough to be stable for the charge responses of molecules.
const SCALAR_KERNEL: f64 = 0.3;

/// Charge history of `batch` replicas of `n_atoms` atoms. O(N) host work per step (O(N²) with a kernel).
pub struct XlCharges {
    n_atoms: usize,
    hist: [Vec<f64>; 6], // newest first
    step: Vec<f64>,      // K(q − n) of the newest n
    kernel: Option<Vec<f64>>, // row-major n_atoms²
}

impl XlCharges {
    /// Start from self-consistent charges `q` of all replicas.
    pub fn new(n_atoms: usize, q: &[f64], kernel: Option<Vec<f64>>) -> Result<Self> {
        if n_atoms == 0 || q.len() % n_atoms != 0 || kernel.as_ref().is_some_and(|k| k.len() != n_atoms * n_atoms) {
            return Err(DftbError::InvalidInput(format!("XlCharges: {} charges, kernel {:?}, n_atoms={n_atoms}", q.len(), kernel.map(|k| k.len()))));
        }
        Ok(Self { n_atoms, hist: std::array::from_fn(|_| q.to_vec()), step: vec![0.0; q.len()], kernel })
    }

    /// Charges for the next geometry.
    pub fn advance(&mut self) -> &[f64] {
        for i in 0..self.step.len() {
            let h = &self.hist;
            let n = 2.0 * h[0][i] - h[1][i] + KAPPA * self.step[i] + ALPHA * (0..6).map(|k| C[k] * h[k][i]).sum::<f64>();
            self.hist[5][i] = n; // the oldest value has been used
        }
        self.hist.rotate_right(1);
        &self.hist[0]
    }

    /// Report the charges `q[n]` of the density at the newest `n`. Returns the rms residual of the worst replica.
    pub fn feed(&mut self, q: impl Fn(usize) -> f64) -> Result<f64> {
        let (na, mut worst) = (self.n_atoms, 0.0f64);
        for b in 0..self.step.len() / na {
            let d: Vec<f64> = (0..na).map(|a| q(b * na + a) - self.hist[0][b * na + a]).collect();
            let r = (d.iter().map(|x| x * x).sum::<f64>() / na as f64).sqrt();
            if !(r < 0.1) {
                return Err(DftbError::SccNotConverged(format!("XL-BOMD: replica {b} rms(q-n)={r:.2e} e > 0.1: the carried charges left the ground state; use a smaller time step or a charge kernel")));
            }
            worst = worst.max(r);
            for a in 0..na {
                self.step[b * na + a] = match &self.kernel {
                    Some(k) => k[a * na..(a + 1) * na].iter().zip(&d).map(|(k, d)| k * d).sum(),
                    None => SCALAR_KERNEL * d[a],
                };
            }
        }
        Ok(worst)
    }
}
