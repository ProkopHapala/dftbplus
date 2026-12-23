//! Coupling of the replicas of one batch into one cluster of molecules (see `gpu_couple.cl`): electrostatics of the carried charges plus
//! Lennard-Jones. Each molecule stays its own small quantum system.

use crate::core::error::Result;
use crate::qmqm::gpu_runtime::{map_ocl_err, GpuRuntime};
use ocl::{Buffer, Kernel, Program};

const WG: usize = 128;

pub struct Couple {
    k_pack: Kernel,
    k_pot: Kernel,
    k_force: Kernel,
    f: Buffer<f32>, // [4*batch*n_atoms] force, half LJ energy
    host: Vec<f32>,
}

/// Device buffers of the engine that the coupling reads; `v_ext` is written.
pub struct CoupleBuffers<'a> { pub coords_bohr: &'a Buffer<f32>, pub species: &'a Buffer<i32>, pub n: &'a Buffer<f32>, pub q: &'a Buffer<f32>, pub q0: &'a Buffer<f32>, pub spline: &'a Buffer<f32>, pub v_ext: &'a Buffer<f32> }

impl Couple {
    /// `lj`: [ns*ns*2] 4 eps [Ha], sigma^2 [Bohr^2]. `spline` = (nk, dr, r_max) of the gamma table.
    pub fn new(rt: &GpuRuntime, prog: &Program, na: usize, batch: usize, ns: usize, spline: (usize, f64, f64), lj: &[f32], b: CoupleBuffers) -> Result<Self> {
        let nt = na * batch;
        let pad = nt.div_ceil(8) * 8; // UJ of the kernels
        let mut far = vec![0f32; 4 * pad]; // padding atoms: no charge, far away, species 0
        for i in nt..pad { far[4 * i] = 1e6; }
        let (xq, p, f, lj) = (rt.buffer_from_slice(&far)?, rt.zero_buffer::<f32>(pad)?, rt.zero_buffer::<f32>(4 * nt)?, rt.buffer_from_slice(lj)?);
        let build = |name: &str| { let mut k = Kernel::builder(); k.program(prog).name(name).queue(rt.queue().clone()); k };
        let k_pack = build("couple_pack").global_work_size(nt).arg(b.coords_bohr).arg(b.n).arg(b.q).arg(b.q0).arg(&xq).arg(&p).build().map_err(map_ocl_err)?;
        let k_pot = build("couple_potential").global_work_size(nt.div_ceil(WG) * WG).local_work_size(WG).arg(na as i32).arg(nt as i32).arg(&xq).arg(b.species).arg(b.spline).arg(ns as i32).arg(spline.0 as i32).arg(spline.1 as f32).arg(spline.2 as f32).arg(b.v_ext).build().map_err(map_ocl_err)?;
        let k_force = build("couple_force").global_work_size(nt.div_ceil(WG) * WG).local_work_size(WG).arg(na as i32).arg(nt as i32).arg(&xq).arg(b.species).arg(b.spline).arg(ns as i32).arg(spline.0 as i32).arg(spline.1 as f32).arg(spline.2 as f32).arg(&p).arg(&lj).arg(&f).build().map_err(map_ocl_err)?;
        Ok(Self { k_pack, k_pot, k_force, f, host: vec![0.0; 4 * nt] })
    }
    /// Before the Hamiltonian: v_ext from the carried charges.
    pub fn enqueue_potential(&self) -> Result<()> { unsafe { self.k_pack.enq().map_err(map_ocl_err)?; self.k_pot.enq().map_err(map_ocl_err)?; } Ok(()) }
    /// After the orbital step (needs the output charges).
    pub fn enqueue_force(&self) -> Result<()> { unsafe { self.k_pack.enq().map_err(map_ocl_err)?; self.k_force.enq().map_err(map_ocl_err)?; } Ok(()) }
    /// Adds the forces to `forces` [3*nt] and the Lennard-Jones energy to the energy of each molecule.
    pub fn add(&mut self, rt: &GpuRuntime, forces: &mut [f32], e: &mut [f64]) -> Result<()> {
        rt.read_buffer(&self.f, &mut self.host)?;
        let na = forces.len() / 3 / e.len();
        for (i, f) in self.host.chunks_exact(4).enumerate() { for c in 0..3 { forces[3 * i + c] += f[c]; } e[i / na] += f[3] as f64; }
        Ok(())
    }
}
