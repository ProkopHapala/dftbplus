//! Orbital step of shadow MD in one GPU launch: matrix products only (see `gpu_shadow.cl`).

use crate::core::error::{DftbError, Result};
use crate::qmqm::gpu_runtime::{map_ocl_err, GpuRuntime};
use ocl::{Buffer, Kernel};

pub struct ShadowOrbitals {
    pub hist: Buffer<f32>, // [batch*4*n²] ring of carried orbitals
    pub u: Buffer<f32>,    // [batch*n²] refined orbitals (row = AO, column = orbital)
    pub stat: Buffer<f32>, // [batch*2] 2·Tr(CᵀHC), largest occupied-virtual rotation
    k: Kernel,
    head: i32,
}

impl ShadowOrbitals {
    /// `u0`: S-orthonormal orbitals of the start geometry, occupied first, [batch*n²]. Buffers `h, s, d, w` [batch*n²], `q` [batch*n_atoms].
    #[allow(clippy::too_many_arguments)]
    pub fn new(rt: &mut GpuRuntime, n: usize, n_occ: usize, orb_atom: &[i32], batch: usize, n_inner: usize, u0: &[f32], h: &Buffer<f32>, s: &Buffer<f32>, d: &Buffer<f32>, w: &Buffer<f32>, q: &Buffer<f32>) -> Result<Self> {
        let (nn, na) = (n * n, orb_atom.iter().max().map_or(0, |&a| a as usize + 1));
        if n_occ == 0 || n_occ >= n || u0.len() != batch * nn || orb_atom.len() != n {
            return Err(DftbError::InvalidInput(format!("ShadowOrbitals: n={n} n_occ={n_occ} batch={batch} u0.len()={} orb_atom.len()={}", u0.len(), orb_atom.len())));
        }
        let nb = n.div_ceil(8);
        let wg = (nb * nb).max(nb * (nb + 1)).max(n_occ.div_ceil(4) * (n - n_occ).div_ceil(4)).max(na);
        let max = rt.device().max_wg_size().map_err(map_ocl_err)?;
        if wg > max {
            return Err(DftbError::InvalidInput(format!("ShadowOrbitals: n={n} needs a work-group of {wg}, the device allows {max}")));
        }
        let env = |k: &str, d: usize| -> Result<usize> { std::env::var(k).map_or(Ok(d), |v| v.parse().map_err(|e| DftbError::InvalidInput(format!("{k}={v}: {e}")))) };
        let (tk, share) = (env("RUST_DFTB_SHADOW_TK", 16)?, env("RUST_DFTB_SHADOW_SHARE", 0)?);
        let prog = rt.build_program(&format!("#define N {n}\n#define NO {n_occ}\n#define NINNER {n_inner}\n#define LSZ {wg}\n#define TK {tk}\n#define SHARE_G {share}\n{}", include_str!("gpu_shadow.cl")))?;
        let h4: Vec<f32> = u0.chunks(nn).flat_map(|c| [c; 4].concat()).collect();
        let (hist, u, stat) = (rt.buffer_from_slice(&h4)?, rt.buffer_from_slice(u0)?, rt.zero_buffer::<f32>(2 * batch)?);
        let (wrk, oa) = (rt.zero_buffer::<f32>(5 * batch * nn)?, rt.buffer_from_slice(orb_atom)?);
        let k = Kernel::builder().program(&prog).name("shadow_orbital_step").queue(rt.queue().clone()).global_work_size(batch * wg).local_work_size(wg)
            .arg(h).arg(s).arg(&hist).arg(&u).arg(&wrk).arg(d).arg(w).arg(q).arg(&stat).arg(&oa).arg(na as i32).arg(0i32).build().map_err(map_ocl_err)?;
        Ok(Self { hist, u, stat, k, head: 0 })
    }

    /// Enqueue one step: propagate the orbitals, refine them for the current H and S, write D, W, q and `stat`.
    pub fn enqueue(&mut self) -> Result<()> {
        self.k.set_arg(11u32, self.head).map_err(map_ocl_err)?;
        unsafe { self.k.enq().map_err(map_ocl_err)? };
        self.head = (self.head + 1) & 3;
        Ok(())
    }
}
