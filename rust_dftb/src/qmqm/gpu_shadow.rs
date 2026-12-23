//! Orbital step of shadow MD in one GPU launch: matrix products only (see `gpu_shadow.cl`).

use crate::core::error::{DftbError, Result};
use crate::qmqm::gpu_runtime::{map_ocl_err, GpuRuntime};
use ocl::{Buffer, Kernel};

/// Length of the orbital history: 6 = 5th-order dissipation, 4 = 3rd-order (less traffic, more drift).
const HK: usize = 6;

pub struct ShadowOrbitals {
    pub hist: Buffer<f32>, // [batch*HK*n²] ring of carried orbitals
    pub u: Buffer<f32>,    // [batch*n²] refined orbitals (row = AO, column = orbital)
    pub stat: Buffer<f32>, // [batch*2] 2·Tr(CᵀHC), largest occupied-virtual rotation
    k: Kernel,
    k_refresh: Kernel,
    head: i32,
    step: usize,
    hk: i32,
    /// Steps between two frame refreshes (~10 products each). Without it runs fail after ~200 fs.
    pub refresh_period: usize,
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
        let (hk, refresh_period) = (env("RUST_DFTB_SHADOW_HK", HK)?, env("RUST_DFTB_SHADOW_REFRESH", 20)?);
        let prog = rt.build_program(&format!("#define N {n}\n#define NO {n_occ}\n#define NINNER {n_inner}\n#define LSZ {wg}\n#define TK {tk}\n#define HK {hk}\n#define SHARE_G {share}\n{}{}", include_str!("gpu_shadow_common.cl"), include_str!("gpu_shadow.cl")))?;
        let h4: Vec<f32> = u0.chunks(nn).flat_map(|c| c.repeat(hk)).collect();
        let (hist, u, stat) = (rt.buffer_from_slice(&h4)?, rt.buffer_from_slice(u0)?, rt.zero_buffer::<f32>(2 * batch)?);
        let (wrk, oa) = (rt.zero_buffer::<f32>(5 * batch * nn)?, rt.buffer_from_slice(orb_atom)?);
        let k = Kernel::builder().program(&prog).name("shadow_orbital_step").queue(rt.queue().clone()).global_work_size(batch * wg).local_work_size(wg)
            .arg(h).arg(s).arg(&hist).arg(&u).arg(&wrk).arg(d).arg(w).arg(q).arg(&stat).arg(&oa).arg(na as i32).arg(0i32).build().map_err(map_ocl_err)?;
        let k_refresh = Kernel::builder().program(&prog).name("shadow_refresh").queue(rt.queue().clone()).global_work_size(batch * wg).local_work_size(wg).arg(&hist).arg(&u).arg(&wrk).build().map_err(map_ocl_err)?;
        Ok(Self { hist, u, stat, k, k_refresh, head: 0, step: 0, hk: hk as i32, refresh_period })
    }

    /// Enqueue one step: propagate the orbitals, refine them for the current H and S, write D, W, q and `stat`.
    pub fn enqueue(&mut self) -> Result<()> {
        if self.step > 0 && self.step % self.refresh_period == 0 { unsafe { self.k_refresh.enq().map_err(map_ocl_err)? }; }
        self.step += 1;
        self.k.set_arg(11u32, self.head).map_err(map_ocl_err)?;
        unsafe { self.k.enq().map_err(map_ocl_err)? };
        self.head = (self.head + 1) % self.hk;
        Ok(())
    }
}

/// The same step for one large system (nanocrystal): one work-group per 88x88 tile, one launch per product (`gpu_shadow_large.cl`).
pub struct ShadowOrbitalsLarge {
    pub n: usize,
    pub u: Buffer<f32>,
    pub d: Buffer<f32>,
    pub w: Buffer<f32>,
    rows: Buffer<f32>, // [3n] orbital populations, band-energy terms, largest rotation per row
    rows_h: Vec<f32>,
    seq: Vec<Kernel>,      // one step after the guess, in order
    slot_args: Vec<usize>, // kernels of `seq` whose argument 2 (apply) or 1 (project, right) is the history slot
    k_guess: Kernel,
    head: i32,
}

impl ShadowOrbitalsLarge {
    /// `h`, `s`: [n²] buffers, refilled by the caller before each `enqueue`; `u0`: orbitals of the start geometry, occupied first.
    pub fn new(rt: &mut GpuRuntime, n: usize, n_occ: usize, n_inner: usize, u0: &[f32], h: &Buffer<f32>, s: &Buffer<f32>) -> Result<Self> {
        if n % 2 != 0 || n_occ == 0 || n_occ >= n || u0.len() != n * n || n_inner == 0 {
            return Err(DftbError::InvalidInput(format!("ShadowOrbitalsLarge: n={n} (must be even) n_occ={n_occ} n_inner={n_inner} u0.len()={}", u0.len())));
        }
        let (nn, no, nv) = (n * n, n_occ, n - n_occ);
        let prog = rt.build_program(&format!("#define N {n}\n#define NO {n_occ}\n#define LN 88\n#define LSZ 121\n#define TK 16\n#define HK {HK}\n{}{}", include_str!("gpu_shadow_common.cl"), include_str!("gpu_shadow_large.cl")))?;
        let hist = rt.zero_buffer::<f32>(HK * nn)?;
        for i in 0..HK { hist.write(u0).offset(i * nn).enq().map_err(map_ocl_err)?; }
        let u = rt.buffer_from_slice(u0)?;
        let mut z = || rt.zero_buffer::<f32>(nn);
        let (t, a, r, k1, k2, f, d, w) = (z()?, z()?, z()?, z()?, z()?, z()?, z()?, z()?);
        let (eps, rows) = (rt.zero_buffer::<f32>(n + 4)?, rt.zero_buffer::<f32>(3 * n)?);
        let q = rt.queue().clone();
        let kb = |name: &str| { let mut b = Kernel::builder(); b.program(&prog).name(name.to_string()).queue(q.clone()); b };
        let tiles = |name: &str, i: usize, j: usize| { let mut b = kb(name); b.global_work_size([121, i.div_ceil(88), j.div_ceil(88)]).local_work_size([121, 1, 1]); b };
        let fin = |b: &ocl::builders::KernelBuilder| b.build().map_err(map_ocl_err);
        let (mut seq, mut slot_args) = (Vec::new(), Vec::new());
        slot_args.push(seq.len()); seq.push(fin(tiles("lg_apply", n, n).arg(h).arg(&hist).arg(0i32).arg(&t))?);
        slot_args.push(seq.len()); seq.push(fin(tiles("lg_project", n, n).arg(&hist).arg(0i32).arg(&t).arg(&a).arg(0i32))?);
        slot_args.push(seq.len()); seq.push(fin(tiles("lg_apply", n, n).arg(s).arg(&hist).arg(0i32).arg(&t))?);
        slot_args.push(seq.len()); seq.push(fin(tiles("lg_project", n, n).arg(&hist).arg(0i32).arg(&t).arg(&r).arg(1i32))?);
        seq.push(fin(kb("lg_eps").global_work_size(n + 4).arg(&a).arg(&r).arg(&eps))?);
        seq.push(fin(kb("lg_first").global_work_size([n, n]).arg(&a).arg(&r).arg(&eps).arg(&k1))?);
        let (mut kin, mut kout) = (&k1, &k2);
        for _ in 0..n_inner {
            seq.push(fin(tiles("lg_inner", no, nv).arg(&a).arg(&r).arg(&eps).arg(kin).arg(kout))?);
            std::mem::swap(&mut kin, &mut kout);
        }
        seq.push(fin(tiles("lg_second", n, n).arg(&r).arg(kin).arg(&f))?);
        slot_args.push(seq.len()); seq.push(fin(tiles("lg_right", n, n).arg(&hist).arg(0i32).arg(&f).arg(&u).arg(1i32))?);
        seq.push(fin(tiles("lg_lambda", no, no).arg(&a).arg(&f).arg(&eps).arg(kout))?);
        seq.push(fin(tiles("lg_cl", n, no).arg(&u).arg(kout).arg(&t))?);
        seq.push(fin(tiles("lg_density", n, n).arg(&u).arg(&u).arg(&d))?);
        seq.push(fin(tiles("lg_density", n, n).arg(&u).arg(&t).arg(&w))?);
        seq.push(fin(kb("lg_rows").global_work_size(n).arg(&d).arg(s).arg(kout).arg(kin).arg(&rows))?);
        let k_guess = fin(kb("lg_guess").global_work_size(nn / 4).arg(&hist).arg(&u).arg(0i32))?;
        // `kin` ends as the rotation K; its diagonal blocks are zero (k1: reset by lg_first, k2: never written). `kout` is reused for L.
        Ok(Self { n, u, d, w, rows, rows_h: vec![0.0; 3 * n], seq, slot_args, k_guess, head: 0 })
    }

    pub fn enqueue(&mut self) -> Result<()> {
        self.k_guess.set_arg(2u32, self.head).map_err(map_ocl_err)?;
        self.head = (self.head + 1) % HK as i32; // the guess replaced the oldest entry
        for &i in &self.slot_args {
            let a = if self.seq[i].name().map_err(map_ocl_err)? == "lg_apply" { 2u32 } else { 1u32 };
            self.seq[i].set_arg(a, self.head).map_err(map_ocl_err)?;
        }
        unsafe { self.k_guess.enq().map_err(map_ocl_err)?; for k in &self.seq { k.enq().map_err(map_ocl_err)?; } }
        Ok(())
    }

    /// Orbital populations, 2·Tr(CᵀHC), largest occupied-virtual rotation. Blocks until the step is finished.
    pub fn read(&mut self, rt: &GpuRuntime) -> Result<(&[f32], f64, f32)> {
        rt.read_buffer(&self.rows, &mut self.rows_h)?;
        let n = self.n;
        let e = self.rows_h[n..2 * n].iter().map(|&x| x as f64).sum();
        let w = self.rows_h[2 * n..].iter().fold(0.0f32, |a, &b| a.max(b));
        Ok((&self.rows_h[..n], e, w))
    }
}
