//! Shadow MD of large gapped systems (nanocrystals) on the GPU: carried charges, carried occupied orbitals, no eigensolver, no SCC loop.
//!
//! One step at new coordinates: H0, S on the pair pattern; H from the carried charges; guess G of the occupied orbitals from their history;
//! residual `T = H G - S G L`; `n_inner` steps `X = P T w, C -= X, T -= H X - S X L`, with the full L in the first `n_exact` residuals and
//! diag(L), i.e. sparse products only, in the others;
//! orthonormalization; K, W on the pair pattern; charges, energy, forces. Dense products: `n_exact` with L, 2 x 2 symmetric projections, 2 final.
//!
//! The virtual space enters only through P = sum_v u_v u_v^T/(e_v - e_mid), cut to atom pairs within `r_precond` and made ONCE from the
//! orbitals of the start geometry. P stays valid while the atoms stay near their sites and the gap stays open: not for melting or bond
//! breaking, and not for a crystal that rotates as a whole (remove the angular momentum of the start velocities).
//! `residual` in the result monitors this; the step fails when it exceeds `MAX_RESIDUAL`.
//!
//! Frame: the step relies on L being nearly diagonal. A rotation inside the occupied block costs no energy, so nothing damps it and L would
//! drift away from diagonal (CPU runs with one full residual fail after 0.4-1.2 ps). Every `ALIGN` steps each history matrix is turned to the start orbitals.
//! Turning only the newest orbitals now and then acts as a kick and fails within 50 steps.

use crate::core::error::{DftbError, Result};
use crate::methods::dftb::dftb_cpu::DftbCpu;
use crate::methods::dftb::forces::{pack_repulsive_gpu, RepulsiveSpline};
use crate::methods::sparse::gpu_sparse::SparseBsr4Gpu;
use crate::methods::sparse::sparse_forces::{build_rep_pairs, pack_sk_gpu, pair_gather_adj, SkGpuPack};
use crate::qmqm::gpu_runtime::map_ocl_err;
use crate::qmqm::mixer::{BroydenMixer, Mixer};
use nalgebra::DMatrix;
use ocl::{builders::ProgramBuilder, Buffer, Kernel, Program};

const HK: usize = 6;
const LN: usize = 96;
const RB: usize = 12;
const ANG2BOHR: f64 = 1.889_726_133;
/// Largest element of P(HC - SCL) allowed at the first inner step; in stable runs it is about 1e-3.
const MAX_RESIDUAL: f32 = 0.1;
/// Steps between two alignments of the orbital history (25-200 tested over 1.5 ps).
const ALIGN: usize = 100;

#[derive(Debug, Clone, Copy)]
pub struct ShadowSolidConfig {
    /// Inner steps. Tested over 1.5 ps at 300 K: 3 for Si (2 fails after 160 fs), 2 for diamond (1 fails after 60 fs).
    pub n_inner: usize,
    /// Residuals computed with the full multipliers L (one dense product each); the others use diag(L). Use 2: with 1, Si279 fails after
    /// ~200 fs although Si71 runs, because off-diagonal L is not small against the gap (0.114 Ha there).
    pub n_exact: usize,
    /// Range of the preconditioner, Angstrom. Tested: 4.0 for Si, 2.6 for diamond.
    pub r_precond: f64,
    /// Pairs up to cutoff + skin are listed; the lists are rebuilt when an atom has moved by skin/2.
    pub skin: f64,
}

pub struct ShadowSolidResult {
    pub energy: f64,
    pub forces: Vec<[f64; 3]>,
    pub charges: Vec<f64>,
    pub residual: f32,
}

pub struct ChargeKernel {
    /// Row-major [n_atom²], for `XlCharges::new`.
    pub kernel: Vec<f64>,
    /// Fitted charge flow per bond and potential difference, e²/Ha, by bond type.
    pub bond: Vec<f64>,
    /// Relative error of the model for the two probes.
    pub misfit: Vec<f64>,
    /// Largest eigenvalue of the charge response 1 - dq/dn in the model.
    pub lambda: f64,
}

/// Pair lists of one neighbourhood; rebuilt rarely, outside the per-step work.
struct Lists {
    coords: Vec<[f64; 3]>,
    row_h: Vec<u32>, col_h: Vec<u32>,
    n_block: usize,
    n_pairs: usize,
    n_rep: usize,
    row: Buffer<u32>, col: Buffer<u32>, brow: Buffer<u32>, diag: Buffer<u32>,
    pairs: Buffer<i32>,   // int4 {i, j, b_ij, b_ji}, i < j, followed by the diagonal blocks (i, i, b, b)
    pairs_k: Buffer<i32>, // b_ij
    rpairs: Buffer<i32>,
    fp_ptr: Buffer<u32>, fp_list: Buffer<i32>, rp_ptr: Buffer<u32>, rp_list: Buffer<i32>,
    h0: Buffer<f32>, s: Buffer<f32>, h: Buffer<f32>, k: Buffer<f32>, w: Buffer<f32>,
    pf: Buffer<f32>, pf_rep: Buffer<f32>, pe_rep: Buffer<f32>,
    pe_host: Vec<f32>,
}

/// Pattern of blocks (i, j) with |r_ij| < cut(i, j), rows sorted, diagonal included: (row_ptr, col_idx).
fn pattern(x: &[[f64; 3]], cut: impl Fn(usize, usize) -> f64) -> (Vec<u32>, Vec<u32>) {
    let (mut row, mut col) = (vec![0u32], Vec::new());
    for i in 0..x.len() {
        for j in 0..x.len() {
            let d2: f64 = (0..3).map(|c| (x[i][c] - x[j][c]).powi(2)).sum();
            if i == j || d2 < cut(i, j).powi(2) { col.push(j as u32); }
        }
        row.push(col.len() as u32);
    }
    (row, col)
}

pub struct ShadowSolid {
    gpu: SparseBsr4Gpu,
    prog: Program,
    cfg: ShadowSolidConfig,
    n_atom: usize,
    n: usize,
    ld: usize,
    q0: Vec<f64>,
    gamma: Vec<f64>, // [n_atom²] at the start geometry, for `charge_kernel`
    species: Vec<u8>,
    sk: SkGpuPack,
    repulsive: Vec<Option<RepulsiveSpline>>,
    rep_max_int: usize,
    // static device data
    norb: Buffer<u32>, orb0: Buffer<i32>, sp: Buffer<u32>, onsite: Buffer<f32>, q0b: Buffer<f32>,
    sk_meta: Buffer<i32>, sk_parm: Buffer<f32>, sk_ctrl: Buffer<f32>, rep_off: Buffer<i32>, rep_data: Buffer<f32>,
    p_row: Buffer<u32>, p_col: Buffer<u32>, p_val: Buffer<f32>,
    // per step
    xyzu: Buffer<f32>, dn: Buffer<f32>, dq: Buffer<f32>, dd: Buffer<f32>, v: Buffer<f32>, gf: Buffer<f32>, gf2: Buffer<f32>, f: [Buffer<f32>; 5],
    hist: Buffer<f32>, u: Buffer<f32>, c: Buffer<f32>, hc: Buffer<f32>, sc: Buffer<f32>, t: Buffer<f32>,
    a: Buffer<f32>, r: Buffer<f32>, m: Buffer<f32>, l: Buffer<f32>, band: Buffer<f32>, res: Buffer<f32>,
    lists: Lists,
    k_guess: Kernel,
    seq: Vec<(&'static str, Kernel)>, // orbital step after the guess, up to the charges, in order
    k_band: Kernel,
    k_frame: Kernel, // rotation of one history matrix towards the frame -> m
    k_turn: Kernel,
    /// [band energy, repulsion, charge terms] of the last step, Ha
    pub energy_parts: [f64; 3],
    head: i32,
    edge: [f32; 3],
    n_step: usize,
    eps: Buffer<f32>,
    hx: Vec<f32>, hf: Vec<f32>, hg: Vec<f32>, hv: Vec<f32>, hn: Vec<f32>, hq: Vec<f32>, hb: Vec<f32>, hr: Vec<f32>,
}

impl ShadowSolid {
    /// `cpu` holds a diagonalization (orbitals and energies) at `cpu.coords`, for any reasonable charges; `settle` makes it self-consistent.
    pub fn new(gpu: SparseBsr4Gpu, cpu: &DftbCpu, repulsive: &[Option<RepulsiveSpline>], species_names: &[String], cfg: ShadowSolidConfig) -> Result<Self> {
        let (na, n, no) = (cpu.n_atoms, cpu.n_orbs, cpu.n_occ);
        if n % 2 != 0 || no == 0 || no >= n || cfg.n_inner == 0 || cfg.n_exact == 0 || !(cfg.skin > 0.0) || cpu.ctx.atom_n_orb.iter().any(|&k| k != 1 && k != 4) {
            return Err(DftbError::InvalidInput(format!("ShadowSolid: n={n} (must be even) n_occ={no} {cfg:?}; atoms must have 1 or 4 orbitals")));
        }
        let ld = no.div_ceil(8) * 8;
        if ld * ld < na * ld.div_ceil(128) { return Err(DftbError::InvalidInput(format!("ShadowSolid: n_occ={no} too small for {na} atoms"))); }
        let ctx = cpu.ctx.as_ctx();
        let species = cpu.ctx.atom_species.clone();
        let mut needed: Vec<(u8, u8)> = Vec::new();
        for &a in &species { for b in 0..cpu.ctx.n_species as u8 { if !needed.contains(&(a, b)) { needed.push((a, b)); } } }
        let sk = pack_sk_gpu(&ctx, &needed)?;
        let rep = pack_repulsive_gpu(repulsive, cpu.ctx.n_species, species_names)?;
        let onsite: Vec<f32> = species.iter().flat_map(|&s| { let o = &cpu.ctx.species_onsite[s as usize]; [o.e_s as f32, o.e_p as f32, o.e_p as f32, o.e_p as f32] }).collect();
        let orb0: Vec<i32> = cpu.ctx.atom_n_orb.iter().scan(0, |o, &k| { let x = *o; *o += k as i32; Some(x) }).collect();

        // Preconditioner from the virtual orbitals, f64, once.
        let (e, v) = (&cpu.eigenvalues, cpu.eigenvectors.columns(no, n - no));
        let mid = 0.5 * (e[0] + e[no - 1]);
        if !(e[no] - e[no - 1] > 0.02) { return Err(DftbError::InvalidInput(format!("ShadowSolid: gap {:.4} Ha; integer occupations need a gap (> 0.02 Ha)", e[no] - e[no - 1]))); }
        let vd = DMatrix::from_fn(n, n - no, |i, j| v[(i, j)] / (e[no + j] - mid));
        let p = vd * v.transpose();
        let (p_row, p_col) = pattern(&cpu.coords, |_, _| cfg.r_precond);
        let mut p_val = vec![0.0f32; p_col.len() * 16];
        for i in 0..na { for b in p_row[i] as usize..p_row[i + 1] as usize { let j = p_col[b] as usize;
            for r in 0..cpu.ctx.atom_n_orb[i] as usize { for c in 0..cpu.ctx.atom_n_orb[j] as usize { p_val[b * 16 + r * 4 + c] = p[(orb0[i] as usize + r, orb0[j] as usize + c)] as f32; } } } }
        let edge = [mid as f32, (1.0 / (e[no] - mid)) as f32, (1.0 / (e[n - 1] - mid)) as f32];
        let b = &cpu.s * cpu.eigenvectors.columns(0, no);
        let mut b0 = vec![0.0f32; (n + 3) * ld];
        for i in 0..n { for k in 0..no { b0[i * ld + k] = b[(i, k)] as f32; } }

        let mut u0 = vec![0.0f32; (n + 3) * ld];
        for i in 0..n { for k in 0..no { u0[i * ld + k] = cpu.eigenvectors[(i, k)] as f32; } }

        let queue = gpu.runtime().queue().clone();
        let src = format!("#define N {n}\n#define NO {ld}\n#define LN {LN}\n#define RB {RB}\n#define LSZ {}\n#define TK 16\n#define HK {HK}\n{}{}", (LN / RB) * (LN / RB), include_str!("../../qmqm/gpu_shadow_common.cl"), include_str!("shadow_solid.cl"));
        let mut b = ProgramBuilder::new();
        b.devices(gpu.runtime().device().clone()).src(src);
        let prog = b.build(gpu.runtime().context()).map_err(map_ocl_err)?;
        let orb = || gpu.zero_f32((n + 3) * ld);
        let occ = || gpu.zero_f32(ld * ld);
        let at4 = || gpu.zero_f32(4 * na);
        let (u, c, hc, sc, t, a, r, m, l) = (gpu.buf_f32(&u0)?, orb()?, orb()?, orb()?, orb()?, occ()?, occ()?, occ()?, occ()?);
        let hist = gpu.zero_f32(HK * n * ld)?;
        let frame = gpu.buf_f32(&b0)?;
        let n_res = na * ld.div_ceil(128);
        let lists = Self::make_lists(&gpu, &cpu.coords, &species, &sk, repulsive, cfg.skin)?;
        let k_guess = Kernel::builder().program(&prog).name("sg_guess").queue(queue.clone()).global_work_size(n * ld / 4).arg(&hist).arg(&u).arg(0i32).arg(&c).build().map_err(map_ocl_err)?;
        let k_band = Kernel::builder().program(&prog).name("sg_band").queue(queue.clone()).global_work_size(ld).arg(&a).arg(&r).arg(&m).arg(&gpu.zero_f32(ld)?).build().map_err(map_ocl_err)?;
        let w = (LN / RB) * (LN / RB);
        let k_frame = Kernel::builder().program(&prog).name("sg_frame").queue(queue.clone()).global_work_size([w, ld.div_ceil(LN), ld.div_ceil(LN)]).local_work_size([w, 1, 1]).arg(&hist).arg(0i32).arg(&frame).arg(&m).build().map_err(map_ocl_err)?;
        let k_turn = Kernel::builder().program(&prog).name("sg_turn").queue(queue.clone()).global_work_size([w, n.div_ceil(LN), ld.div_ceil(LN)]).local_work_size([w, 1, 1]).arg(&hist).arg(0i32).arg(&hist).arg(0i32).arg(&m).arg(0.5f32).arg(&hc).arg(0i32).build().map_err(map_ocl_err)?;
        let mut s = Self {
            norb: gpu.buf_u32(&cpu.ctx.atom_n_orb.iter().map(|&x| x as u32).collect::<Vec<_>>())?, orb0: gpu.buf_i32(&orb0)?, sp: gpu.buf_u32(&species.iter().map(|&x| x as u32).collect::<Vec<_>>())?,
            onsite: gpu.buf_f32(&onsite)?, q0b: gpu.buf_f32(&cpu.q0.iter().map(|&x| x as f32).collect::<Vec<_>>())?,
            sk_meta: gpu.buf_i32(&sk.meta)?, sk_parm: gpu.buf_f32(&sk.parm)?, sk_ctrl: gpu.buf_f32(&sk.ctrl)?, rep_off: gpu.buf_i32(&rep.0)?, rep_data: gpu.buf_f32(&rep.1)?,
            p_row: gpu.buf_u32(&p_row)?, p_col: gpu.buf_u32(&p_col)?, p_val: gpu.buf_f32(&p_val)?,
            xyzu: at4()?, dn: gpu.zero_f32(na)?, dq: gpu.zero_f32(na)?, dd: gpu.zero_f32(na)?, v: gpu.zero_f32(na)?, gf: at4()?, gf2: at4()?, f: [at4()?, at4()?, at4()?, at4()?, at4()?],
            hist, u, c, hc, sc, t, a, r, m, l, band: gpu.zero_f32(ld)?, res: gpu.zero_f32(n_res)?,
            hx: species.iter().flat_map(|&s| [0.0, 0.0, 0.0, cpu.gamma_table.hubbard_u[s as usize] as f32]).collect(),
            hf: vec![0.0; 4 * na], hg: vec![0.0; 4 * na], hv: vec![0.0; na], hn: vec![0.0; na], hq: vec![0.0; na], hb: vec![0.0; ld], hr: vec![0.0; n_res],
            lists, k_guess, k_band, k_frame, k_turn, seq: Vec::new(), energy_parts: [0.0; 3], head: 0, edge, n_step: 0, eps: gpu.zero_f32(ld)?, prog, cfg, n_atom: na, n, ld, q0: cpu.q0.clone(), gamma: cpu.gamma_mat.clone(), species, sk, repulsive: repulsive.to_vec(), rep_max_int: rep.2, gpu,
        };
        s.k_band.set_arg(2, &s.eps).map_err(map_ocl_err)?;
        s.k_band.set_arg(3, &s.band).map_err(map_ocl_err)?;
        s.bind()?;
        s.restart_history()?;
        Ok(s)
    }

    fn make_lists(gpu: &SparseBsr4Gpu, x: &[[f64; 3]], species: &[u8], sk: &SkGpuPack, repulsive: &[Option<RepulsiveSpline>], skin: f64) -> Result<Lists> {
        let (na, ns) = (x.len(), sk.n_species);
        // the kernels skip pairs beyond the shorter of the two tables
        let cut = |i: usize, j: usize| { let (a, b) = (species[i] as usize, species[j] as usize); (sk.parm[4 * (a * ns + b) + 1].min(sk.parm[4 * (b * ns + a) + 1])) as f64 / ANG2BOHR + skin };
        let (row, col) = pattern(x, cut);
        let nb = col.len();
        let find = |i: usize, j: usize| (row[i] as usize..row[i + 1] as usize).find(|&b| col[b] as usize == j).map(|b| b as i32);
        let (mut brow, mut diag, mut pairs, mut pk, mut ij) = (vec![0u32; nb], vec![0u32; na], Vec::new(), Vec::new(), Vec::new());
        for i in 0..na { for b in row[i] as usize..row[i + 1] as usize {
            let j = col[b] as usize; brow[b] = i as u32;
            if j == i { diag[i] = b as u32; }
            if j > i {
                let t = find(j, i).ok_or_else(|| DftbError::InvalidInput(format!("ShadowSolid: pair ({i},{j}) has no mirror block")))?;
                pairs.extend([i as i32, j as i32, b as i32, t]); pk.push(b as i32); ij.push((i as u32, j as u32));
            }
        } }
        let np = pk.len();
        for i in 0..na { pairs.extend([i as i32, i as i32, diag[i] as i32, diag[i] as i32]); }
        let rp = build_rep_pairs(x, species, repulsive, ns, skin);
        if np == 0 || rp.is_empty() { return Err(DftbError::InvalidInput(format!("ShadowSolid: {np} orbital pairs, {} repulsive pairs", rp.len()))); }
        let (fp_ptr, fp_list) = pair_gather_adj(ij.iter().copied(), na);
        let (rp_ptr, rp_list) = pair_gather_adj(rp.iter().copied(), na);
        let val = || gpu.zero_f32(nb * 16);
        Ok(Lists {
            row_h: row.clone(), col_h: col.clone(), coords: x.to_vec(), n_block: nb, n_pairs: np, n_rep: rp.len(),
            row: gpu.buf_u32(&row)?, col: gpu.buf_u32(&col)?, brow: gpu.buf_u32(&brow)?, diag: gpu.buf_u32(&diag)?,
            pairs: gpu.buf_i32(&pairs)?, pairs_k: gpu.buf_i32(&pk)?, rpairs: gpu.buf_i32(&rp.iter().flat_map(|&(i, j)| [i as i32, j as i32]).collect::<Vec<_>>())?,
            fp_ptr: gpu.buf_u32(&fp_ptr)?, fp_list: gpu.buf_i32(&fp_list)?, rp_ptr: gpu.buf_u32(&rp_ptr)?, rp_list: gpu.buf_i32(&rp_list)?,
            h0: val()?, s: val()?, h: val()?, k: val()?, w: val()?, pf: gpu.zero_f32(8 * np)?, pf_rep: gpu.zero_f32(4 * rp.len())?, pe_rep: gpu.zero_f32(rp.len())?, pe_host: vec![0.0; rp.len()],
        })
    }

    /// Build the kernel sequence for the current lists.
    fn bind(&mut self) -> Result<()> {
        let q = self.gpu.runtime().queue().clone();
        let (l, na, n, ld) = (&self.lists, self.n_atom, self.n, self.ld);
        let kb = |name: &'static str| { let mut b = Kernel::builder(); b.program(&self.prog).name(name).queue(q.clone()); b };
        let tiles = |name: &'static str, i: usize, j: usize| { let mut b = kb(name); let w = (LN / RB) * (LN / RB); b.global_work_size([w, i.div_ceil(LN), j.div_ceil(LN)]).local_work_size([w, 1, 1]); b };
        let atoms = |name: &'static str| { let mut b = kb(name); b.global_work_size([ld.div_ceil(128) * 32, na]).local_work_size([32, 1]); b };
        let mut seq = Vec::new();
        macro_rules! add { ($n:literal, $b:expr) => { seq.push(($n, $b.build().map_err(map_ocl_err)?)) } }
        macro_rules! apply { () => { add!("sparse H,S x C", atoms("sg_apply").arg(&l.row).arg(&l.col).arg(&self.orb0).arg(&self.norb).arg(&l.h).arg(&l.s).arg(&self.c).arg(&self.hc).arg(&self.sc)) } }
        macro_rules! project { () => { add!("CtHC, CtSC", tiles("sg_project", ld, ld).arg(&self.c).arg(&self.hc).arg(&self.a).arg(0i32)); add!("CtHC, CtSC", tiles("sg_project", ld, ld).arg(&self.c).arg(&self.sc).arg(&self.r).arg(1i32)) } }
        add!("H of charges", kb("sg_hscc").global_work_size(l.n_block).arg(&l.brow).arg(&l.col).arg(&l.h0).arg(&l.s).arg(&self.v).arg(&l.h));
        macro_rules! multipliers { ($last:expr) => {
            add!("multipliers", kb("sg_eps").global_work_size(ld).arg(&self.a).arg(&self.eps));
            add!("multipliers", kb("sg_multipliers").global_work_size([ld / 4, ld]).arg(&self.a).arg(&self.r).arg(&self.eps).arg(&self.m).arg(&self.l).arg($last as i32))
        } }
        apply!(); project!(); multipliers!(0);
        add!("HC - SC L", tiles("sg_resid", n, ld).arg(&self.hc).arg(&self.sc).arg(&self.l).arg(&self.t).arg(0i32));
        for k in 0..self.cfg.n_inner {
            let e = ocl::prm::Float4::new(self.edge[0], self.edge[1], self.edge[2], (std::f64::consts::PI * (k as f64 + 0.5) / self.cfg.n_inner as f64).cos() as f32);
            // X overwrites HC. The residual of the first step is reported; those of later steps land in `m`, scratch until the last multipliers
            add!("sparse P x", atoms("sg_precond").arg(&self.p_row).arg(&self.p_col).arg(&self.orb0).arg(&self.norb).arg(&self.p_val).arg(&self.t).arg(e).arg(&self.eps).arg(&self.c).arg(&self.hc).arg(if k == 0 { &self.res } else { &self.m }));
            if k + 1 == self.cfg.n_inner { break; }
            if k + 1 < self.cfg.n_exact { // `u` is free between the guess and the end of the step
                add!("sparse H,S x X", atoms("sg_apply").arg(&l.row).arg(&l.col).arg(&self.orb0).arg(&self.norb).arg(&l.h).arg(&l.s).arg(&self.hc).arg(&self.u).arg(&self.sc));
                add!("HC - SC L", tiles("sg_resid", n, ld).arg(&self.u).arg(&self.sc).arg(&self.l).arg(&self.t).arg(1i32));
            } else { add!("sparse H,S x X", atoms("sg_update").arg(&l.row).arg(&l.col).arg(&self.orb0).arg(&self.norb).arg(&l.h).arg(&l.s).arg(&self.hc).arg(&self.eps).arg(&self.t)); }
        }
        apply!(); project!(); multipliers!(1);
        add!("C M, C L", tiles("sg_right", n, ld).arg(&self.c).arg(&self.m).arg(&self.u));
        add!("C M, C L", tiles("sg_right", n, ld).arg(&self.c).arg(&self.l).arg(&self.t));
        add!("K, W on pattern", kb("sg_density").global_work_size((l.n_pairs + na) * 32).local_work_size(32).arg(&l.pairs).arg(&self.orb0).arg(&self.norb).arg(&self.u).arg(&self.t).arg(&l.k).arg(&l.w));
        add!("charges", kb("sg_charges").global_work_size(na).arg(&l.row).arg(&l.k).arg(&l.s).arg(&self.q0b).arg(&self.dn).arg(&self.dq).arg(&self.dd));
        self.seq = seq;
        Ok(())
    }

    /// Forget the past: all history entries = current orbitals (the next guess is then the current orbitals).
    pub fn restart_history(&mut self) -> Result<()> {
        let nn = self.n * self.ld;
        for k in 0..HK { self.u.cmd().copy(&self.hist, Some(k * nn), Some(nn)).enq().map_err(map_ocl_err)?; }
        Ok(())
    }

    /// Turn every history matrix and the newest orbitals to the start orbitals: X <- X (1 + T + T T/2), T = antisymmetric part of Xt S0 C0.
    fn align(&self) -> Result<()> {
        let set = |k: &Kernel, i: u32, v: i32| k.set_arg(i, v).map_err(map_ocl_err);
        for slot in 0..=HK {
            let (x, at) = if slot < HK { (&self.hist, slot as i32) } else { (&self.u, 0) };
            let (f, t) = (&self.k_frame, &self.k_turn);
            f.set_arg(0, x).map_err(map_ocl_err)?; set(f, 1, at)?;
            unsafe { f.enq().map_err(map_ocl_err)?; }
            t.set_arg(0, x).map_err(map_ocl_err)?; set(t, 1, at)?;
            for (y, yat, w, o, oat) in [(x, at, 0.5f32, &self.hc, 0), (&self.hc, 0, 1.0, x, at)] {
                t.set_arg(2, y).map_err(map_ocl_err)?; set(t, 3, yat)?;
                t.set_arg(5, w).map_err(map_ocl_err)?;
                t.set_arg(6, o).map_err(map_ocl_err)?; set(t, 7, oat)?;
                unsafe { t.enq().map_err(map_ocl_err)?; }
            }
        }
        Ok(())
    }

    /// Energy, forces and charges of the shadow functional at coordinates `x` (Angstrom) and carried charges `n`. One host sync.
    pub fn step(&mut self, x: &[[f64; 3]], n: &[f64]) -> Result<ShadowSolidResult> {
        let na = self.n_atom;
        if x.len() != na || n.len() != na { return Err(DftbError::InvalidInput(format!("ShadowSolid::step: {} coordinates, {} charges, {na} atoms", x.len(), n.len()))); }
        let moved = x.iter().zip(&self.lists.coords).map(|(a, b)| (0..3).map(|c| (a[c] - b[c]).powi(2)).sum::<f64>()).fold(0.0, f64::max).sqrt();
        if !(moved < 0.5 * self.cfg.skin) {
            if !moved.is_finite() { return Err(DftbError::InvalidInput("ShadowSolid::step: coordinates are not finite".into())); }
            self.lists = Self::make_lists(&self.gpu, x, &self.species, &self.sk, &self.repulsive, self.cfg.skin)?;
            self.bind()?;
        }
        for i in 0..na { for c in 0..3 { self.hx[4 * i + c] = x[i][c] as f32; } self.hn[i] = (n[i] - self.q0[i]) as f32; }
        let (g, l, rt) = (&self.gpu, &self.lists, self.gpu.runtime());
        let ns = self.sk.n_species as u32;
        let mc = self.sk.max_ctrl as u32;
        g.write_f32(&self.xyzu, &self.hx)?;
        g.write_f32(&self.dn, &self.hn)?;
        g.zero_dev(l.n_block, &l.h0)?;
        g.zero_dev(l.n_block, &l.s)?;
        g.hs_diag_dev(na, &l.diag, &self.norb, &self.onsite, &l.h0, &l.s, 0, 1)?;
        g.hs_assemble_dev(l.n_pairs, &l.pairs, &self.xyzu, &self.sp, &self.norb, ns, &self.sk_meta, &self.sk_parm, &self.sk_ctrl, mc, [0.0; 4], &l.h0, &l.s, na as u32, 0, 1)?;
        g.gamma_v_dev(na, &self.xyzu, &self.dn, &self.v, 1)?;
        rt.prof_tick("H0, S, V");
        self.k_guess.set_arg(2, self.head).map_err(map_ocl_err)?;
        unsafe { self.k_guess.enq().map_err(map_ocl_err)?; }
        self.head = (self.head + 1) % HK as i32;
        rt.prof_tick("guess");
        for (name, k) in &self.seq { unsafe { k.enq().map_err(map_ocl_err)?; } rt.prof_tick(name); }
        unsafe { self.k_band.enq().map_err(map_ocl_err)?; }
        // dE/dR of the charge terms: pair weight q_i q_j - d_i d_j with q = q - q0, d = q - n
        g.gamma_f_dev(na, &self.xyzu, &self.dq, &self.gf, 1)?;
        g.gamma_f_dev(na, &self.xyzu, &self.dd, &self.gf2, 1)?;
        g.rep_eval_dev(l.n_rep, na, &l.rpairs, &self.xyzu, &self.sp, ns, &self.rep_off, self.rep_max_int as u32, &self.rep_data, &l.pf_rep, &l.pe_rep, 1)?;
        g.hs_contract_dev(l.n_pairs, na, &l.pairs, &l.pairs_k, &self.xyzu, &self.sp, &self.norb, ns, &self.sk_meta, &self.sk_parm, &self.sk_ctrl, mc, [0.0; 4], &l.k, &l.w, &self.v, &l.pf, 1, 0, 0)?;
        g.force_gather_dev(na, &l.fp_ptr, &l.fp_list, &l.pf, &l.rp_ptr, &l.rp_list, &l.pf_rep, &self.gf, &self.f[0], &self.f[1], &self.f[2], &self.f[3], &self.f[4], l.n_pairs, l.n_rep, 1)?;
        rt.prof_tick("forces");
        self.n_step += 1;
        if self.n_step % ALIGN == 0 { self.align()?; rt.prof_tick("align"); }
        let l = &mut self.lists;
        g.read_f32(&self.f[4], &mut self.hf)?;
        g.read_f32(&self.gf2, &mut self.hg)?;
        g.read_f32(&self.v, &mut self.hv)?;
        g.read_f32(&self.dq, &mut self.hq)?;
        g.read_f32(&self.band, &mut self.hb)?;
        g.read_f32(&self.res, &mut self.hr)?;
        g.read_f32(&l.pe_rep, &mut l.pe_host)?;
        rt.prof_tick("read");
        let residual = self.hr.iter().fold(0.0f32, |a, &b| if b.is_nan() || a.is_nan() { f32::NAN } else { a.max(b) });
        if !(residual < MAX_RESIDUAL) {
            return Err(DftbError::SccNotConverged(format!("ShadowSolid: orbital residual {residual:.2e} > {MAX_RESIDUAL}: the carried orbitals left the ground state; use more inner steps, a longer preconditioner range or a smaller time step ({:?})", self.cfg)));
        }
        // E = Tr D H[n] - sum q0 V - 1/2 sum (n - q0) V + E_rep
        let charge: f64 = (0..na).map(|i| -(self.hv[i] as f64) * (self.q0[i] + 0.5 * (n[i] - self.q0[i]))).sum();
        self.energy_parts = [2.0 * self.hb.iter().map(|&x| x as f64).sum::<f64>(), l.pe_host.iter().map(|&x| x as f64).sum(), charge];
        let e: f64 = self.energy_parts.iter().sum();
        let forces: Vec<[f64; 3]> = (0..na).map(|i| std::array::from_fn(|c| self.hf[4 * i + c] as f64 - self.hg[4 * i + c] as f64)).collect();
        let charges: Vec<f64> = (0..na).map(|i| self.q0[i] + self.hq[i] as f64).collect();
        if !e.is_finite() || forces.iter().flatten().any(|f| !f.is_finite()) { return Err(DftbError::SccNotConverged(format!("ShadowSolid: energy {e} or a force is not finite, residual {residual:.2e}"))); }
        Ok(ShadowSolidResult { energy: e, forces, charges, residual })
    }

    /// Ground state at fixed coordinates: Broyden mixing of the charges, one orbital step per iteration. Returns the last result and its charges `n`.
    pub fn settle(&mut self, x: &[[f64; 3]], n: &[f64], tol: f64, max_iter: usize) -> Result<(ShadowSolidResult, Vec<f64>, usize)> {
        let (mut n, mut mix, mut rms) = (n.to_vec(), BroydenMixer::new(self.n_atom, 0.25), f64::INFINITY);
        for it in 1..=max_iter {
            let r = self.step(x, &n)?;
            self.restart_history()?;
            let d: Vec<f64> = r.charges.iter().zip(&n).map(|(q, n)| q - n).collect();
            rms = (d.iter().map(|x| x * x).sum::<f64>() / n.len() as f64).sqrt();
            if rms < tol && (r.residual as f64) < 10.0 * tol { return Ok((r, n, it)); }
            mix.mix(&mut n, &r.charges, &d);
        }
        Err(DftbError::SccNotConverged(format!("ShadowSolid::settle: rms(q-n)={rms:.2e} e after {max_iter} iterations (tol {tol:.1e})")))
    }

    /// Kernel for `XlCharges` from a bond-flow model of the charge response. In a gapped solid charge moves between bonded atoms in
    /// proportion to their potential difference: dq = -(sum_t b_t L_t) V, L_t = graph Laplacian of the bonds of type t (pair of species).
    /// Then K = (1 + sum_t b_t L_t gamma)^-1. The constants b_t are fitted to two probes (dipole-like and alternating random charges) at the
    /// settled state (`x`, `n`). A scalar kernel c is unstable when 1.82 c lambda > ~4, where lambda, the largest eigenvalue of
    /// 1 + b L gamma, grows with the size of the crystal towards its dielectric constant.
    pub fn charge_kernel(&mut self, x: &[[f64; 3]], n: &[f64]) -> Result<ChargeKernel> {
        let (na, ns) = (self.n_atom, self.sk.n_species);
        let mut kv = vec![0.0f32; self.lists.n_block * 16];
        let eval = |s: &mut Self, m: &[f64]| -> Result<Vec<f64>> { let mut q = Vec::new(); for _ in 0..4 { q = s.step(x, m)?.charges; s.restart_history()?; } Ok(q) };
        let q = eval(self, n)?;
        self.gpu.read_f32(&self.lists.k, &mut kv)?;
        let mut bonds: Vec<(usize, usize, usize)> = Vec::new(); // i < j, type
        let l = &self.lists;
        for i in 0..na { for b in l.row_h[i] as usize..l.row_h[i + 1] as usize { let j = l.col_h[b] as usize;
            let order: f32 = kv[b * 16..b * 16 + 16].iter().map(|k| 4.0 * k * k).sum();
            if j > i && order > 0.3 { let (a, c) = (self.species[i].min(self.species[j]) as usize, self.species[i].max(self.species[j]) as usize); bonds.push((i, j, a * ns + c)); }
        } }
        let mut types: Vec<usize> = bonds.iter().map(|b| b.2).collect(); types.sort(); types.dedup();
        if types.is_empty() { return Err(DftbError::InvalidInput("ShadowSolid::charge_kernel: no bonds (bond order > 0.3) found".into())); }
        let flow = |t: usize, v: &[f64]| { let mut y = vec![0.0; na]; for &(i, j, bt) in &bonds { if bt == t { let d = v[i] - v[j]; y[i] -= d; y[j] += d; } } y };
        let gam = |d: &[f64]| -> Vec<f64> { (0..na).map(|i| (0..na).map(|j| self.gamma[i * na + j] * d[j]).sum()).collect() };
        let neutral = |mut d: Vec<f64>| { let m = d.iter().sum::<f64>() / na as f64; for a in d.iter_mut() { *a -= m; } let r = (d.iter().map(|a| a * a).sum::<f64>() / na as f64).sqrt(); for a in d.iter_mut() { *a *= 3e-3 / r; } d };
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let random = neutral((0..na).map(|_| { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; (rng >> 11) as f64 / (1u64 << 53) as f64 }).collect());
        let probes = [neutral(x.iter().map(|r| r[2]).collect()), random];
        let nt = types.len();
        let (mut ata, mut atb, mut data) = (DMatrix::<f64>::zeros(nt, nt), nalgebra::DVector::<f64>::zeros(nt), Vec::new());
        let basis: Vec<Vec<Vec<f64>>> = probes.iter().map(|d| { let v = gam(d); types.iter().map(|&t| flow(t, &v)).collect() }).collect();
        for (d, y) in probes.iter().zip(&basis) {
            let m: Vec<f64> = n.iter().zip(d).map(|(n, d)| n + d).collect();
            let dq: Vec<f64> = eval(self, &m)?.iter().zip(&q).map(|(a, b)| a - b).collect();
            let w = 1.0 / dq.iter().map(|a| a * a).sum::<f64>(); // equal weight for both probes
            for a in 0..nt { atb[a] += w * y[a].iter().zip(&dq).map(|(p, q)| p * q).sum::<f64>(); for b in 0..nt { ata[(a, b)] += w * y[a].iter().zip(&y[b]).map(|(p, q)| p * q).sum::<f64>(); } }
            data.push(dq);
        }
        let b = ata.lu().solve(&atb).ok_or_else(|| DftbError::InvalidInput("ShadowSolid::charge_kernel: singular fit".into()))?;
        if b.iter().any(|&b| !(b > 0.0)) { return Err(DftbError::InvalidInput(format!("ShadowSolid::charge_kernel: bond constants {:?} must be positive (types {types:?}, {ns} species)", b.as_slice()))); }
        let misfit: Vec<f64> = data.iter().zip(&basis).map(|(dq, y)| { let (mut e, mut s) = (0.0, 0.0); for i in 0..na { let p: f64 = (0..nt).map(|t| b[t] * y[t][i]).sum(); e += (p - dq[i]).powi(2); s += dq[i] * dq[i]; } (e / s).sqrt() }).collect();
        let mut j = DMatrix::<f64>::identity(na, na); // 1 + b L gamma
        for &(i, k, t) in &bonds { let c = b[types.iter().position(|&x| x == t).unwrap()]; for a in 0..na { let d = c * (self.gamma[i * na + a] - self.gamma[k * na + a]); j[(i, a)] += d; j[(k, a)] -= d; } }
        let mut v = nalgebra::DVector::from_vec(probes[0].iter().zip(&probes[1]).map(|(a, b)| a + b).collect::<Vec<_>>());
        let mut lambda = 0.0;
        for _ in 0..100 { v = &j * v; lambda = v.norm(); v /= lambda; }
        let k = j.lu().try_inverse().ok_or_else(|| DftbError::InvalidInput("ShadowSolid::charge_kernel: singular response".into()))?;
        eval(self, n)?; // back to the settled orbitals
        Ok(ChargeKernel { kernel: k.transpose().as_slice().to_vec(), bond: b.as_slice().to_vec(), misfit, lambda })
    }

    pub fn runtime(&self) -> &crate::qmqm::gpu_runtime::GpuRuntime { self.gpu.runtime() }
    /// (blocks of H and S, blocks of a full matrix)
    pub fn fill(&self) -> (usize, usize) { (self.lists.n_block, self.n_atom * self.n_atom) }
}
