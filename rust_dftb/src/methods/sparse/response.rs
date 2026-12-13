//! Opt-in GPU incident-response primitive (research diagnostic).
//!
//! Computes `dB = Z·(dH − dS·B)` in the factored form valid when `dS` and
//! `dH` are symmetric perturbations incident to one moved atom. This module
//! is not called by the production solver loop.

use crate::core::error::{DftbError, Result};
use crate::methods::sparse::bsr4::{build_spgemm_plan, Bsr4Matrix, BS2};
use crate::methods::sparse::gpu_sparse::{GpuBsrMatrix, SparseBsr4Gpu, SpgemmPlanGpu};
use crate::qmqm::gpu_runtime::map_ocl_err;
use ocl::{Buffer, Kernel, Program};

/// Persistent GPU primitive for single-atom incident metric response.
///
/// Input contract: `z` is symmetric, `b = Z·H` is general, `ds`/`dh` are
/// symmetric single-atom incident perturbations sharing one HS CSR structure
/// (`dh` contains only the incident part), and `out` is the desired BSR mask.
/// Matrix masks define the supported products; there is no additional silent
/// truncation beyond those input/output masks.
pub struct IncidentResponse {
    n_atom: usize,
    _factors: Buffer<f32>,
    k_factors: Kernel,
    k_output: Kernel,
    _program: Program,
}

fn same_buffer(a: &Buffer<f32>, b: &Buffer<f32>) -> bool {
    a.as_core().as_ptr() == b.as_core().as_ptr()
}

impl IncidentResponse {
    /// Bind the two kernels once on the existing sparse runtime. The kernel
    /// argument keeper retains the input/output buffer objects; `apply` only
    /// updates the moved-atom scalar and enqueues work.
    pub fn new(
        gpu: &SparseBsr4Gpu,
        z: &GpuBsrMatrix,
        b: &GpuBsrMatrix,
        ds: &GpuBsrMatrix,
        dh: &GpuBsrMatrix,
        out: &GpuBsrMatrix,
    ) -> Result<Self> {
        let n = z.struct_.n_atom;
        for (name, m) in [("B", b), ("dS", ds), ("dH", dh), ("out", out)] {
            if m.struct_.n_atom != n {
                return Err(DftbError::InvalidInput(format!(
                    "IncidentResponse {name} n_atom={} != Z n_atom={n}",
                    m.struct_.n_atom
                )));
            }
        }
        if !std::sync::Arc::ptr_eq(&ds.struct_, &dh.struct_) {
            return Err(DftbError::InvalidInput(
                "IncidentResponse dS/dH must share one HS CSR structure".into(),
            ));
        }
        for (name, m) in [("Z", z), ("B", b), ("dS", ds), ("dH", dh)] {
            if same_buffer(&m.values, &out.values) {
                return Err(DftbError::InvalidInput(format!(
                    "IncidentResponse output aliases {name} values"
                )));
            }
        }

        let program = Program::builder()
            .src(include_str!("response.cl"))
            .devices(gpu.runtime().device().clone())
            .build(gpu.runtime().context())
            .map_err(map_ocl_err)?;
        let factors = gpu.zero_f32(5 * n * 16)?;
        let total = n * 16;
        let queue = gpu.runtime().queue().clone();
        let k_factors = Kernel::builder()
            .program(&program)
            .name("response_factors")
            .queue(queue.clone())
            .global_work_size(total)
            .arg(n as u32)
            .arg(0u32)
            .arg(z.struct_.row_ptr())
            .arg(z.struct_.col_idx())
            .arg(&z.values)
            .arg(b.struct_.row_ptr())
            .arg(b.struct_.col_idx())
            .arg(&b.values)
            .arg(ds.struct_.row_ptr())
            .arg(ds.struct_.col_idx())
            .arg(&ds.values)
            .arg(dh.struct_.row_ptr())
            .arg(dh.struct_.col_idx())
            .arg(&dh.values)
            .arg(&factors)
            .build()
            .map_err(map_ocl_err)?;
        let k_output = Kernel::builder()
            .program(&program)
            .name("response_output")
            .queue(queue)
            .global_work_size(total)
            .arg(n as u32)
            .arg(0u32)
            .arg(out.struct_.row_ptr())
            .arg(out.struct_.col_idx())
            .arg(&out.values)
            .arg(&factors)
            .build()
            .map_err(map_ocl_err)?;
        Ok(Self {
            n_atom: n,
            _factors: factors,
            k_factors,
            k_output,
            _program: program,
        })
    }

    /// Enqueue the factor and output kernels for `moved`; no readbacks or
    /// host synchronization are performed here.
    pub fn apply(&self, moved: usize) -> Result<()> {
        if moved >= self.n_atom {
            return Err(DftbError::InvalidInput(format!(
                "IncidentResponse moved={moved} outside n_atom={}",
                self.n_atom
            )));
        }
        self.k_factors
            .set_arg(1, moved as u32)
            .map_err(map_ocl_err)?;
        self.k_output
            .set_arg(1, moved as u32)
            .map_err(map_ocl_err)?;
        unsafe {
            self.k_factors.enq().map_err(map_ocl_err)?;
            self.k_output.enq().map_err(map_ocl_err)?;
        }
        Ok(())
    }
}

fn spgemm(
    gpu: &SparseBsr4Gpu,
    plan: &SpgemmPlanGpu,
    a: &GpuBsrMatrix,
    b: &GpuBsrMatrix,
    c: &GpuBsrMatrix,
) -> Result<()> {
    gpu.spgemm_plan_dev(a, b, plan, c)
}

fn axpby(
    gpu: &SparseBsr4Gpu,
    nblock: usize,
    alpha: f32,
    a: &GpuBsrMatrix,
    beta: f32,
    b: &GpuBsrMatrix,
    c: &GpuBsrMatrix,
) -> Result<()> {
    gpu.axpby_dev(nblock, alpha, &a.values, beta, &b.values, &c.values)
}

fn symmetrize(gpu: &SparseBsr4Gpu, nblock: usize, a: &GpuBsrMatrix) -> Result<()> {
    gpu.symmetrize_dev(nblock, a.struct_.transpose_block(), &a.values)
}

fn check_complete(name: &str, m: &Bsr4Matrix, n_atom: usize) -> Result<()> {
    if n_atom > 64 {
        return Err(DftbError::InvalidInput(format!(
            "TangentResponse {name}: complete-mask response limited to <=64 atoms, got {n_atom}"
        )));
    }
    if m.n_atom != n_atom {
        return Err(DftbError::InvalidInput(format!(
            "TangentResponse {name}: n_atom={} != {n_atom}",
            m.n_atom
        )));
    }
    if n_atom == 0
        || m.row_ptr.len() != n_atom + 1
        || m.col_idx.len() != n_atom * n_atom
        || m.row_ptr.iter().enumerate().any(|(i, &p)| p as usize != i * n_atom)
        || m.col_idx.iter().enumerate().any(|(i, &j)| j as usize != i % n_atom)
    {
        return Err(DftbError::InvalidInput(format!(
            "TangentResponse {name}: only canonical complete square CSR masks are supported"
        )));
    }
    if m.values.len() != m.col_idx.len() * BS2 {
        return Err(DftbError::InvalidInput(format!(
            "TangentResponse {name}: values len {} != nblock {} * 16",
            m.values.len(),
            m.col_idx.len()
        )));
    }
    if let Some((i, x)) = m.values.iter().enumerate().find(|(_, x)| !x.is_finite()) {
        return Err(DftbError::InvalidInput(format!(
            "TangentResponse {name}: non-finite value at flat index {i}: {x}"
        )));
    }
    Ok(())
}

fn check_incident(name: &str, m: &Bsr4Matrix, moved: usize) -> Result<()> {
    for i in 0..m.n_atom {
        for b in m.row_ptr[i] as usize..m.row_ptr[i + 1] as usize {
            let j = m.col_idx[b] as usize;
            if i == moved || j == moved {
                continue;
            }
            for lane in 16 * b..16 * b + 16 {
                if m.values[lane] != 0.0 {
                    return Err(DftbError::InvalidInput(format!(
                        "TangentResponse {name}: non-incident entry moved={moved} block=({i},{j}) lane={} value={}",
                        lane - 16 * b,
                        m.values[lane]
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Opt-in complete-mask GPU tangent-response workspace (research diagnostic).
/// Central matrices and all scratch are device-resident; `solve` performs no
/// host matrix arithmetic, allocation, or production-loop state changes.
pub struct TangentResponse {
    context: usize,
    queue: usize,
    n_atom: usize,
    nblock: usize,
    z: GpuBsrMatrix,
    s: GpuBsrMatrix,
    k: GpuBsrMatrix,
    b: GpuBsrMatrix,
    bt: GpuBsrMatrix,
    p: GpuBsrMatrix,
    pt: GpuBsrMatrix,
    _h: GpuBsrMatrix,
    ds: GpuBsrMatrix,
    dh: GpuBsrMatrix,
    field: GpuBsrMatrix,
    db_inc: GpuBsrMatrix,
    db: GpuBsrMatrix,
    metric: GpuBsrMatrix,
    rhs: GpuBsrMatrix,
    x: GpuBsrMatrix,
    prev_x: GpuBsrMatrix,
    r: GpuBsrMatrix,
    a: GpuBsrMatrix,
    t1: GpuBsrMatrix,
    t2: GpuBsrMatrix,
    dk: GpuBsrMatrix,
    dp: GpuBsrMatrix,
    dw: GpuBsrMatrix,
    zero: GpuBsrMatrix,
    plan: SpgemmPlanGpu,
    incident: IncidentResponse,
    partial: Buffer<f32>,
    reduce_a: Buffer<f32>,
    reduce_b: Buffer<f32>,
    tail: Vec<f32>,
    xyzu: Buffer<f32>,
    norb: Buffer<u32>,
    norb_host: Vec<u32>,
    v0: Buffer<f32>,
    dv_explicit: Buffer<f32>,
    dq: Buffer<f32>,
    dv: Buffer<f32>,
    k_charge: Kernel,
    valid: bool,
    valid_screened: bool,
}

impl TangentResponse {
    /// Construct the persistent workspace from converged central matrices.
    /// `h` is H_scc. All inputs must share the canonical complete square CSR
    /// mask and are limited to at most 64 atoms.
    pub fn new(
        gpu: &SparseBsr4Gpu,
        z: &Bsr4Matrix,
        s: &Bsr4Matrix,
        k: &Bsr4Matrix,
        h: &Bsr4Matrix,
    ) -> Result<Self> {
        let n_atom = z.n_atom;
        for (name, m) in [("Z", z), ("S", s), ("K", k), ("H_scc", h)] {
            check_complete(name, m, n_atom)?;
        }
        let mask = (k.row_ptr.clone(), k.col_idx.clone());
        let plan = gpu.upload_plan(&build_spgemm_plan(k, k, &mask)?)?;
        let k_dev = GpuBsrMatrix::from_host(gpu, k)?;
        let struct_ = k_dev.struct_.clone();
        let upload = |m: &Bsr4Matrix| -> Result<GpuBsrMatrix> {
            let out = GpuBsrMatrix::zero(gpu, &struct_)?;
            out.upload_values(gpu, &m.values)?;
            Ok(out)
        };
        let z_dev = upload(z)?;
        let s_dev = upload(s)?;
        let h_dev = upload(h)?;
        let zero = GpuBsrMatrix::zero(gpu, &struct_)?;
        let b = GpuBsrMatrix::zero(gpu, &struct_)?;
        let bt = GpuBsrMatrix::zero(gpu, &struct_)?;
        let p = GpuBsrMatrix::zero(gpu, &struct_)?;
        let pt = GpuBsrMatrix::zero(gpu, &struct_)?;
        spgemm(gpu, &plan, &z_dev, &h_dev, &b)?;
        spgemm(gpu, &plan, &h_dev, &z_dev, &bt)?;
        spgemm(gpu, &plan, &k_dev, &s_dev, &p)?;
        spgemm(gpu, &plan, &s_dev, &k_dev, &pt)?;

        let ds = GpuBsrMatrix::zero(gpu, &struct_)?;
        let dh = GpuBsrMatrix::zero(gpu, &struct_)?;
        let field = GpuBsrMatrix::zero(gpu, &struct_)?;
        let db_inc = GpuBsrMatrix::zero(gpu, &struct_)?;
        let db = GpuBsrMatrix::zero(gpu, &struct_)?;
        let metric = GpuBsrMatrix::zero(gpu, &struct_)?;
        let rhs = GpuBsrMatrix::zero(gpu, &struct_)?;
        let x = GpuBsrMatrix::zero(gpu, &struct_)?;
        let prev_x = GpuBsrMatrix::zero(gpu, &struct_)?;
        let r = GpuBsrMatrix::zero(gpu, &struct_)?;
        let a = GpuBsrMatrix::zero(gpu, &struct_)?;
        let t1 = GpuBsrMatrix::zero(gpu, &struct_)?;
        let t2 = GpuBsrMatrix::zero(gpu, &struct_)?;
        let dk = GpuBsrMatrix::zero(gpu, &struct_)?;
        let dp = GpuBsrMatrix::zero(gpu, &struct_)?;
        let dw = GpuBsrMatrix::zero(gpu, &struct_)?;
        let xyzu = gpu.zero_f32(4 * n_atom)?;
        let norb_host = vec![0u32; n_atom];
        let norb = gpu.buf_u32(&norb_host)?;
        let v0 = gpu.zero_f32(n_atom)?;
        let dv_explicit = gpu.zero_f32(n_atom)?;
        let dq = gpu.zero_f32(n_atom)?;
        let dv = gpu.zero_f32(n_atom)?;
        let incident = IncidentResponse::new(gpu, &z_dev, &b, &ds, &dh, &db_inc)?;
        let k_charge = Kernel::builder()
            .program(&incident._program)
            .name("response_charge")
            .queue(gpu.runtime().queue().clone())
            .global_work_size(n_atom)
            .arg(dp.struct_.diag_block())
            .arg(&dp.values)
            .arg(&norb)
            .arg(&dq)
            .build()
            .map_err(map_ocl_err)?;
        let nblock = struct_.nblock;
        let reduce_len = (nblock * BS2 + gpu.config().reduce_wg as usize - 1)
            / gpu.config().reduce_wg as usize;
        let partial = gpu.zero_f32(reduce_len)?;
        let reduce_a = gpu.zero_f32(reduce_len)?;
        let reduce_b = gpu.zero_f32(reduce_len)?;
        Ok(Self {
            context: gpu.runtime().context().as_core().as_ptr() as usize,
            queue: gpu.runtime().queue().as_core().as_ptr() as usize,
            n_atom,
            nblock,
            z: z_dev,
            s: s_dev,
            k: k_dev,
            b,
            bt,
            p,
            pt,
            _h: h_dev,
            ds,
            dh,
            field,
            db_inc,
            db,
            metric,
            rhs,
            x,
            prev_x,
            r,
            a,
            t1,
            t2,
            dk,
            dp,
            dw,
            zero,
            plan,
            incident,
            partial,
            reduce_a,
            reduce_b,
            tail: vec![0.0; SparseBsr4Gpu::REDUCE_TAIL],
            xyzu,
            norb,
            norb_host,
            v0,
            dv_explicit,
            dq,
            dv,
            k_charge,
            valid: false,
            valid_screened: false,
        })
    }

    pub fn dk(&self) -> &GpuBsrMatrix {
        assert!(self.valid, "TangentResponse dk: no successful solve");
        &self.dk
    }
    pub fn dp(&self) -> &GpuBsrMatrix {
        assert!(self.valid, "TangentResponse dp: no successful solve");
        &self.dp
    }
    pub fn dw(&self) -> &GpuBsrMatrix {
        assert!(self.valid, "TangentResponse dw: no successful solve");
        &self.dw
    }

    /// Reconstruct dK and dP from the current virtual-occupied response X.
    fn update_dp(&self, gpu: &SparseBsr4Gpu) -> Result<()> {
        axpby(gpu, self.nblock, 1.0, &self.x, 0.0, &self.zero, &self.dk)?;
        symmetrize(gpu, self.nblock, &self.dk)?;
        axpby(gpu, self.nblock, 2.0, &self.dk, 1.0, &self.metric, &self.dk)?;
        symmetrize(gpu, self.nblock, &self.dk)?;
        spgemm(gpu, &self.plan, &self.dk, &self.s, &self.t1)?;
        spgemm(gpu, &self.plan, &self.k, &self.ds, &self.t2)?;
        axpby(gpu, self.nblock, 1.0, &self.t1, 1.0, &self.t2, &self.dp)
    }

    /// Reconstruct dB and the projected Sylvester right-hand side for one
    /// effective Hamiltonian field.
    fn update_db_rhs(&self, gpu: &SparseBsr4Gpu, field: &GpuBsrMatrix) -> Result<()> {
        spgemm(gpu, &self.plan, &self.z, field, &self.t1)?;
        axpby(gpu, self.nblock, 1.0, &self.db_inc, 1.0, &self.t1, &self.db)?;
        spgemm(gpu, &self.plan, &self.db, &self.k, &self.rhs)?;
        spgemm(gpu, &self.plan, &self.p, &self.rhs, &self.t1)?;
        axpby(gpu, self.nblock, 1.0, &self.rhs, -1.0, &self.t1, &self.rhs)
    }

    fn check_gpu(&self, gpu: &SparseBsr4Gpu) -> Result<()> {
        if gpu.runtime().context().as_core().as_ptr() as usize != self.context
            || gpu.runtime().queue().as_core().as_ptr() as usize != self.queue
        {
            return Err(DftbError::InvalidInput(
                "TangentResponse solve called with a different GPU context/queue".into(),
            ));
        }
        Ok(())
    }

    fn validate_screen(&self, xyzu: &[f32], norb: &[u8]) -> Result<()> {
        if xyzu.len() != 4 * self.n_atom || norb.len() != self.n_atom {
            return Err(DftbError::InvalidInput(format!(
                "TangentResponse screened xyzu len {} != {} or norb len {} != {}",
                xyzu.len(),
                4 * self.n_atom,
                norb.len(),
                self.n_atom
            )));
        }
        for i in 0..self.n_atom {
            let u = xyzu[4 * i + 3];
            if !xyzu[4 * i..4 * i + 4].iter().all(|x| x.is_finite()) || u <= 0.0 {
                return Err(DftbError::InvalidInput(format!(
                    "TangentResponse screened xyzu atom {i} invalid xyzu={:?}",
                    &xyzu[4 * i..4 * i + 4]
                )));
            }
            if !matches!(norb[i], 1 | 4) {
                return Err(DftbError::InvalidInput(format!(
                    "TangentResponse screened norb[{i}]={} is not 1 or 4",
                    norb[i]
                )));
            }
        }
        Ok(())
    }

    fn bind_screen(&mut self, xyzu: &[f32], norb: &[u8]) -> Result<()> {
        self.validate_screen(xyzu, norb)?;
        for (dst, &src) in self.norb_host.iter_mut().zip(norb.iter()) {
            *dst = src as u32;
        }
        self.xyzu.write(xyzu).enq().map_err(map_ocl_err)?;
        self.norb.write(&self.norb_host).enq().map_err(map_ocl_err)?;
        Ok(())
    }

    /// Bind the center geometry, orbital counts, and central atom potentials
    /// once for a sequence of displacement solves.
    pub(super) fn bind_center(
        &mut self,
        gpu: &SparseBsr4Gpu,
        xyzu: &[f32],
        norb: &[u8],
        v0: &[f32],
    ) -> Result<()> {
        self.check_gpu(gpu)?;
        self.bind_screen(xyzu, norb)?;
        if v0.len() != self.n_atom || v0.iter().any(|x| !x.is_finite()) {
            return Err(DftbError::InvalidInput(format!(
                "TangentResponse bind_center v0 len {} != {} or non-finite value",
                v0.len(),
                self.n_atom
            )));
        }
        self.v0.write(v0).enq().map_err(map_ocl_err)?;
        Ok(())
    }

    /// Build device-side incident dS and shifted incident dH from displaced
    /// bare H0/S pairs. `t1` carries bare dH0 into the elementwise H_scc
    /// construction so no input buffer aliases the output.
    pub(super) fn prepare_incident(
        &self,
        gpu: &SparseBsr4Gpu,
        plus_s: &GpuBsrMatrix,
        plus_h: &GpuBsrMatrix,
        minus_s: &GpuBsrMatrix,
        minus_h: &GpuBsrMatrix,
        h: f32,
    ) -> Result<()> {
        if !(h.is_finite() && h > 0.0) {
            return Err(DftbError::InvalidInput(format!(
                "TangentResponse prepare_incident h={h} must be finite and positive"
            )));
        }
        for (name, m) in [
            ("plus_s", plus_s),
            ("plus_h", plus_h),
            ("minus_s", minus_s),
            ("minus_h", minus_h),
        ] {
            if m.struct_.n_atom != self.n_atom || m.struct_.nblock != self.nblock {
                return Err(DftbError::InvalidInput(format!(
                    "TangentResponse prepare_incident {name} shape ({},{}) != ({},{})",
                    m.struct_.n_atom, m.struct_.nblock, self.n_atom, self.nblock
                )));
            }
        }
        let c = 0.5 / h;
        axpby(gpu, self.nblock, 1.0, plus_s, -1.0, minus_s, &self.ds)?;
        gpu.scale_dev(self.nblock, c, &self.ds.values)?;
        axpby(gpu, self.nblock, 1.0, plus_h, -1.0, minus_h, &self.t1)?;
        gpu.scale_dev(self.nblock, c, &self.t1.values)?;
        gpu.build_hscc_dev(
            &self.s.struct_,
            &self.t1.values,
            &self.ds.values,
            &self.v0,
            &self.norb,
            &self.dh.values,
            0,
            1,
        )
    }

    /// Build the explicit frozen-charge geometry field
    /// ½S0·(dV_i+dV_j) from a finite-difference atom-potential derivative.
    fn prepare_field(&self, gpu: &SparseBsr4Gpu, dv_explicit: &[f32]) -> Result<()> {
        if dv_explicit.len() != self.n_atom || dv_explicit.iter().any(|x| !x.is_finite()) {
            return Err(DftbError::InvalidInput(format!(
                "TangentResponse explicit dv len {} != {} or non-finite value",
                dv_explicit.len(),
                self.n_atom
            )));
        }
        self.dv_explicit
            .write(dv_explicit)
            .enq()
            .map_err(map_ocl_err)?;
        gpu.build_hscc_dev(
            &self.s.struct_,
            &self.zero.values,
            &self.s.values,
            &self.dv_explicit,
            &self.norb,
            &self.field.values,
            0,
            1,
        )
    }

    /// Solve one fixed-charge single-atom tangent response. `ds`/`dh` are
    /// symmetric incident derivatives; `dh_field` is the full non-incident
    /// field part. Returns the number of tangent updates completed.
    pub fn solve(
        &mut self,
        gpu: &SparseBsr4Gpu,
        moved: usize,
        ds: &Bsr4Matrix,
        dh: &Bsr4Matrix,
        dh_field: &Bsr4Matrix,
    ) -> Result<usize> {
        self.solve_inner(gpu, moved, ds, dh, dh_field, None)
    }

    /// Solve one single-atom tangent response with simultaneous Hubbard
    /// charge feedback. At every iteration the current dP diagonal generates
    /// dq, the corresponding gamma potential, and an SCC-shifted effective
    /// field; this is a linear response iteration, not repeated nonlinear SCC.
    pub fn solve_screened(
        &mut self,
        gpu: &SparseBsr4Gpu,
        moved: usize,
        ds: &Bsr4Matrix,
        dh: &Bsr4Matrix,
        dh_field: &Bsr4Matrix,
        xyzu: &[f32],
        norb: &[u8],
    ) -> Result<usize> {
        self.solve_inner(gpu, moved, ds, dh, dh_field, Some((xyzu, norb)))
    }

    fn solve_inner(
        &mut self,
        gpu: &SparseBsr4Gpu,
        moved: usize,
        ds: &Bsr4Matrix,
        dh: &Bsr4Matrix,
        dh_field: &Bsr4Matrix,
        screen: Option<(&[f32], &[u8])>,
    ) -> Result<usize> {
        let screened = screen.is_some();
        self.valid = false;
        self.valid_screened = false;
        self.check_gpu(gpu)?;
        if moved >= self.n_atom {
            return Err(DftbError::InvalidInput(format!(
                "TangentResponse moved={moved} outside n_atom={}",
                self.n_atom
            )));
        }
        for (name, m) in [("dS", ds), ("dH", dh), ("dH_field", dh_field)] {
            check_complete(name, m, self.n_atom)?;
        }
        check_incident("dS", ds, moved)?;
        check_incident("dH", dh, moved)?;
        if let Some((xyzu, norb)) = screen {
            self.bind_screen(xyzu, norb)?;
        }

        self.ds.upload_values(gpu, &ds.values)?;
        self.dh.upload_values(gpu, &dh.values)?;
        self.field.upload_values(gpu, &dh_field.values)?;
        self.start_iteration(gpu, moved, screened)
    }

    /// Shared solve start once all input matrices/fields are present on
    /// device: incident response, metric, optional explicit fixed RHS, and a
    /// zero heavy-ball history.
    fn start_iteration(&mut self, gpu: &SparseBsr4Gpu, moved: usize, screened: bool) -> Result<usize> {
        self.incident.apply(moved)?;
        spgemm(gpu, &self.plan, &self.k, &self.ds, &self.t1)?;
        spgemm(gpu, &self.plan, &self.t1, &self.k, &self.t2)?;
        axpby(gpu, self.nblock, -1.0, &self.t2, 0.0, &self.zero, &self.metric)?;
        if !screened {
            self.update_db_rhs(gpu, &self.field)?;
        }
        gpu.zero_dev(self.nblock, &self.x.values)?;
        gpu.zero_dev(self.nblock, &self.prev_x.values)?;
        self.iterate(gpu, moved, screened)
    }

    /// Run the prepared tangent iteration. The incident response, metric,
    /// explicit field, and zero initial X must already be present; fixed mode
    /// must also have its initial RHS prepared.
    fn iterate(&mut self, gpu: &SparseBsr4Gpu, moved: usize, screened: bool) -> Result<usize> {
        let mut initial = f64::NAN;
        let mut rhs_norm = f64::NAN;
        let mut last_residual = f64::NAN;
        let mut residual_hist = [(0usize, f64::NAN); 17];
        let mut converged_iter = None;
        for iter in 0..=128usize {
            if screened {
                self.update_dp(gpu)?;
                unsafe {
                    self.k_charge.enq().map_err(map_ocl_err)?;
                }
                gpu.gamma_v_dev(self.n_atom, &self.xyzu, &self.dq, &self.dv, 1)?;
                gpu.build_hscc_dev(
                    &self.s.struct_,
                    &self.field.values,
                    &self.s.values,
                    &self.dv,
                    &self.norb,
                    &self.a.values,
                    0,
                    1,
                )?;
                self.update_db_rhs(gpu, &self.a)?;
            }

            spgemm(gpu, &self.plan, &self.b, &self.x, &self.t1)?;
            spgemm(gpu, &self.plan, &self.x, &self.bt, &self.t2)?;
            axpby(gpu, self.nblock, 1.0, &self.t1, -1.0, &self.t2, &self.r)?;
            axpby(gpu, self.nblock, 1.0, &self.r, 1.0, &self.rhs, &self.r)?;

            if iter % 8 == 0 {
                let r2 = gpu.idempotency_to_f64(
                    self.nblock,
                    &self.r.values,
                    &self.zero.values,
                    &self.partial,
                    &self.reduce_a,
                    &self.reduce_b,
                    &mut self.tail,
                )?;
                let rnorm = r2.sqrt();
                last_residual = rnorm;
                residual_hist[iter / 8] = (iter, rnorm);
                if iter == 0 {
                    initial = rnorm;
                    rhs_norm = rnorm;
                }
                if !rnorm.is_finite() {
                    return Err(DftbError::SccNotConverged(format!(
                        "TangentResponse moved={moved} iter={iter}: non-finite residual {rnorm:e} initial={initial:e} history={:?}",
                        &residual_hist[..iter / 8 + 1]
                    )));
                }
                if rnorm > 10.0 * initial {
                    return Err(DftbError::SccNotConverged(format!(
                        "TangentResponse moved={moved} iter={iter}: residual {rnorm:e} exceeds 10x initial {initial:e} history={:?}",
                        &residual_hist[..iter / 8 + 1]
                    )));
                }
                if rnorm <= 2e-5 * rhs_norm + 1e-7 {
                    converged_iter = Some(iter);
                    break;
                }
                if iter >= 24
                    && rnorm >= residual_hist[iter / 8 - 1].1
                    && residual_hist[iter / 8 - 1].1 >= residual_hist[iter / 8 - 2].1
                {
                    return Err(DftbError::SccNotConverged(format!(
                        "TangentResponse moved={moved} iter={iter}: residual plateau {rnorm:e} previous={:e} earlier={:e} initial={initial:e} rhs_norm={rhs_norm:e} history={:?}",
                        residual_hist[iter / 8 - 1].1,
                        residual_hist[iter / 8 - 2].1,
                        &residual_hist[..iter / 8 + 1]
                    )));
                }
            }
            if iter == 128 {
                break;
            }

            let step = if screened { 0.25 } else { 0.5 };
            axpby(gpu, self.nblock, 1.0, &self.x, -step, &self.r, &self.a)?;
            if screened {
                axpby(gpu, self.nblock, 1.0, &self.x, -1.0, &self.prev_x, &self.t2)?;
                axpby(gpu, self.nblock, 1.0, &self.a, 0.5, &self.t2, &self.a)?;
                gpu.copy_f32(&self.x.values, &self.prev_x.values, self.nblock * BS2)?;
            }
            spgemm(gpu, &self.plan, &self.p, &self.a, &self.t1)?;
            axpby(gpu, self.nblock, 1.0, &self.a, -1.0, &self.t1, &self.r)?;
            spgemm(gpu, &self.plan, &self.r, &self.pt, &self.x)?;
        }
        let iterations = converged_iter.ok_or_else(|| {
            DftbError::SccNotConverged(format!(
                "TangentResponse moved={moved}: exhausted 128 updates final_residual={last_residual:e} initial={initial:e} rhs_norm={rhs_norm:e} history={residual_hist:?}"
            ))
        })?;

        if !screened {
            self.update_dp(gpu)?;
        }
        spgemm(gpu, &self.plan, &self.db, &self.k, &self.t1)?;
        spgemm(gpu, &self.plan, &self.b, &self.dk, &self.t2)?;
        axpby(gpu, self.nblock, 1.0, &self.t1, 1.0, &self.t2, &self.dw)?;
        symmetrize(gpu, self.nblock, &self.dw)?;
        axpby(gpu, self.nblock, 2.0, &self.dw, 0.0, &self.zero, &self.dw)?;
        self.valid = true;
        self.valid_screened = screened;
        Ok(iterations)
    }

    /// Solve one Cartesian displacement directly from device-resident ±h
    /// bare H0/S values and the explicit fixed-center-charge potential
    /// derivative. This is the allocation-free Hessian path; no displaced
    /// electronic solve or host matrix algebra is performed.
    pub(super) fn solve_displacement(
        &mut self,
        gpu: &SparseBsr4Gpu,
        plus_s: &GpuBsrMatrix,
        plus_h: &GpuBsrMatrix,
        minus_s: &GpuBsrMatrix,
        minus_h: &GpuBsrMatrix,
        moved: usize,
        h: f32,
        dv_explicit: &[f32],
        screened: bool,
    ) -> Result<usize> {
        self.valid = false;
        self.valid_screened = false;
        self.check_gpu(gpu)?;
        if moved >= self.n_atom {
            return Err(DftbError::InvalidInput(format!(
                "TangentResponse solve_displacement moved={moved} outside n_atom={}",
                self.n_atom
            )));
        }
        self.prepare_incident(gpu, plus_s, plus_h, minus_s, minus_h, h)?;
        self.prepare_field(gpu, dv_explicit)?;
        self.start_iteration(gpu, moved, screened)
    }

    /// Read the screened Mulliken charge response after a successful screened
    /// solve. Fixed-charge solves and failed solves expose no dq.
    pub(super) fn read_dq(&self, gpu: &SparseBsr4Gpu, dq: &mut [f32]) -> Result<()> {
        if !self.valid || !self.valid_screened {
            return Err(DftbError::InvalidInput(
                "TangentResponse read_dq: no successful screened solve".into(),
            ));
        }
        if dq.len() != self.n_atom {
            return Err(DftbError::InvalidInput(format!(
                "TangentResponse read_dq len {} != n_atom {}",
                dq.len(),
                self.n_atom
            )));
        }
        gpu.read_f32(&self.dq, dq)
    }
}
