//! Persistent sparse DFTB engine — production run loop (manifest §0.4,
//! Phase F rewrite: second GPT-5.6 review R1–R19).
//!
//! GPU analogue of `DftbCpu` / `GpuDftb`. One object owns the OpenCL runtime,
//! compiled BSR4 kernels, SK tables, masks, and every buffer. Tests and MD/FIRE
//! drive this; do not construct a throwaway `SparseBsr4Gpu` per geometry.
//!
//! ```text
//! INIT (once)     SparseDftb::new  — runtime, kernels, SK, masks M_HS/M_K/M_Z,
//!                                    BSR workspace, repulsive tables, host scratch
//! PER GEOMETRY    set_coords       — direct atom-pair→BSR H0/S assembly
//!                                    (no dense matrices), Verlet-skin check,
//!                                    dense f64 γ matrix, cached E_rep
//! SCC             scc              — V upload + device Hscc, K0+TC2 on device;
//!                                    q + scalars only to host
//! ENERGY/FORCES   energy / forces  — 2·Tr(K·H0) sparse masked + ½Δq·V + E_rep;
//!                                    D=2K on M_K, W=2KHK on M_HS → pair contraction
//! MD / FIRE       fire_step / md_step / relax
//! ```
//!
//! **Frozen topology:** masks M_HS (H/S = SK cutoff + Verlet skin), M_K
//! (density kernel), M_Z (inverse overlap) are fixed at `new`. A geometry
//! that moves any atom by more than `skin/2` fails loud — rebuild `new`,
//! do not silently grow CSR in the MD loop. OpenCL `Program`/`Kernel`/
//! `Buffer` are never created in `scc` / `forces` / `fire_step`.
//!
//! **No dense orbital matrices in production** (F2/F3): H0/S are assembled
//! straight into BSR values from atom pairs (`assemble_hs_bsr`); H_scc is
//! built on the device from `V[N]`; the band energy is `2·Tr(K·H0)` as a
//! masked contraction over M_HS — no `k_to_dense`/`trace_ab`. The dense
//! `HamiltonianBuilder` path remains the small-system parity reference.
//!
//! Dense `k_pad`/`h_scc_pad` buffers are materialized only when
//! `cfg.dense_diag` (default: on for n_atom ≤ 64 — test-scale) for the
//! G3 parity test; they are diagnostic, never used by the production path.
//!
//! Direct γ evaluation is O(N²) per geometry — explicit transitional
//! limitation until a long-range accelerator lands (F6/R16).
//!
//! Drive from **`dftb_engine`** (`sparse_new` / `sparse_scc` / `sparse_eval`),
//! not a new `src/bin` or `tests/*.rs` per molecule.
//!
//! `compute_z` uses the device `||I−T||_F` residual (corrected contract —
//! `identity_residual_to_dev` writes the *squared* norm, sqrt on host).
//! Host `newton_schulz_inverse` (allocating) stays in `scc.rs` for G3
//! diagnostics.

use crate::core::error::{DftbError, Result};
use crate::methods::dftb::forces::{
    build_pair_block, pack_repulsive_gpu, parse_all_repulsive, repulsive_energy_cached, Forces,
    RepulsiveSpline,
};
use crate::methods::dftb::gamma::GammaTable;
use crate::methods::dftb::hamiltonian::{HamiltonianBuilder, SystemContext};
use crate::methods::dftb::sk_data::SkData;
use crate::methods::sparse::bsr4::{build_full_mask, build_geometric_mask, Bsr4Matrix, BS, BS2};
use crate::methods::sparse::gpu_sparse::{
    tc2_trace_tol, GpuBsrMatrix, PurifyStatus, SparseBsr4Config, SparseBsr4Gpu,
};
use crate::methods::sparse::response::TangentResponse;
use crate::methods::sparse::scc::{SparseDftbEnergy, E_DUMMY};
use crate::methods::sparse::sparse_forces::{
    build_rep_pairs, hs_pairs_from_mask, hs_taper, pack_sk_gpu, pair_gather_adj, sparse_forces_bsr,
    HsPair, SparseDWWorkspace,
};
use crate::methods::sparse::sparse_system::SparseSystemWorkspace;
use crate::qmqm::mixer::{DiisMixer, Mixer};
use ocl::Buffer;

const ANG2BOHR: f64 = 1.889_726_133;
const SCC_MAX: usize = 100;
const FULL_MASK_ATOMS: usize = 64;
const MAX_FIRE_DISP: f64 = 0.1; // Å
/// Max rollback+damped-retry rescues per scc() call before hard fail.
const MAX_SCC_RESCUES: usize = 8;

/// Result of one `scc` call.
#[derive(Debug, Clone)]
pub struct SparseDftbScc {
    pub n_iters: usize,
    pub rms: f64,
    /// Stationarity gap: rms(q_out − q_in) at the reported state (F4 — the
    /// residual of the *returned* charges, not a stale iterate).
    pub r_scc: f64,
    pub tr_ks: f32,
    /// Relative idempotency residual ‖KSK−K‖/‖K‖ (R12).
    pub r_i: f32,
    /// Hamiltonian stationarity ‖HKS−SKH‖_F/(2‖HKS‖_F) on the final state (R11).
    pub r_h: f32,
    /// Purification outcome of the last TC2 — `NumericalFloor` means R_I<tol
    /// was NOT reached and the energy/forces are NOT validated (GPT-5.6 #3).
    pub purify_status: PurifyStatus,
}

/// Converged electronic state at one geometry — the Hessian "central
/// state" every ±h FD column restores before solving (manifest §4.12,
/// tasks Phase G1). Host copies of `q` and the device `K`/`Z`/`K0`
/// value arrays; `h_scc`/`b_zh` are NOT snapshotted — they are rebuilt
/// per displacement from the restored state. `k0` = the cold-start
/// matrix (emax·Z − ZHZ)/Δ at the center — enables the δK0 first-order
/// subspace-rotation seed `K_conv + (K0_new − K0_center)` (Phase G3).
/// `w0` = host W₀ = 2(Z₀H_scc,0)K₀ on M_HS — the frozen energy-weighted
/// density for the clamped-electron (frozen-orbital) force: the SCF
/// Lagrangian differentiated with BOTH the occupied projector AND its
/// Lagrange multipliers held at the center (GPT-5.6 §6). Freezing only
/// K while rebuilding W=Z(R)H(R)K₀ keeps half a cancelling response —
/// measured 86% column error vs ~2.5% for the consistent freeze.
pub struct SparseElectronicState {
    pub q: Vec<f64>,
    pub k: Vec<f32>,
    pub z: Vec<f32>,
    pub k0: Vec<f32>,
    pub w0: Vec<f32>,
    /// P₀ = K₀·S₀ on M_TKS and X₀ = (Z₀H₀)·K₀ on M_K — the central
    /// metric/gradient references for the stripped first-order
    /// response tier (GPT-5.6 linear1): X = B₁K₀ − X₀ = (δB)K₀ and
    /// Y = P₀X are evaluated against the CENTRAL metric so all
    /// products act on the O(h) perturbation directly (no X+Xᵀ≈2Y
    /// cancellation between full matrices).
    pub p0: Vec<f32>,
    pub x0: Vec<f32>,
    /// Central Gershgorin bounds — η scale for the DMM update so the
    /// seedless tier (VIB_SEED=0) needs no displaced K0/Gershgorin.
    pub emin: f32,
    pub emax: f32,
}

/// Device-resident mirror of `SparseElectronicState` (manifest §F
/// residency contract): the same state that `central` keeps on host,
/// held as device value buffers so `restore_central_state` is a
/// device→device copy and `forces_frozen` contracts against the
/// snapshot with ZERO PCIe traffic. Built once inside
/// `snapshot_electronic_state` — `central` and `central_dev` are
/// always Some/None together.
pub struct GpuCentralState {
    /// Converged K on M_K (what `s.k` holds on host).
    pub k: Buffer<f32>,
    /// Converged Z on M_Z.
    pub z: Buffer<f32>,
    /// K₀ = f(Z₀, H_scc₀) on M_K — frozen projector.
    pub k0: Buffer<f32>,
    /// W₀ = 2(Z₀H₀)K₀ on M_HS — frozen Lagrangian.
    pub w0: Buffer<f32>,
}

/// Tunables. `new` uses `Default`. Changing n_atom or mask requires a new engine.
#[derive(Debug, Clone)]
pub struct SparseDftbConfig {
    pub mix: f64,
    pub scc_tol: f64,
    pub max_scc: usize,
    pub ns_max: usize,
    /// Absolute ‖I−Z·S‖_F/√N_orb Newton–Schulz tolerance.
    pub ns_tol: f32,
    pub tc2_max: usize,
    /// Relative ‖KSK−K‖/‖K‖ TC2 tolerance (R12).
    pub tc2_tol: f32,
    /// `None` = full mask if n_atom ≤ 64, else geometric SK cutoff + `r_skin_ang`.
    pub full_mask: Option<bool>,
    /// One-step Verlet margin on the H/S mask (Å). A FIRE step is capped at
    /// 0.1 Å, and two atoms can close by twice that, so 0.2 Å is the margin
    /// that covers one step. `set_coords` measures the displacement from the
    /// previous accepted geometry and fails if any atom moved more than
    /// `r_skin_ang/2`. The pair list itself stays the one built at `new`.
    pub r_skin_ang: f64,
    /// Density-kernel mask radius (Å, same convention as M_HS: this is the
    /// *mask radius*, not a physical cutoff). `None` = same as M_HS (full
    /// structural support — the current-truncation default).
    pub r_k_ang: Option<f64>,
    /// Inverse-overlap mask radius (Å). `None` = same as M_HS.
    pub r_z_ang: Option<f64>,
    /// Physical H/S truncation radius (Å). `None` = full SK table range
    /// (~10.6 Å for matsci — table *end*, not decay). When set, every pair
    /// block is multiplied by a cosine taper going 1→0 over
    /// [r_trunc − taper_w, r_trunc]; the mask radius becomes
    /// r_trunc + r_skin_ang so moving atoms never pop nonzero interactions
    /// into existence outside M_HS. Measured decay (1e-4 Ha on H, s+p):
    /// matsci Si-Si ~7 Å, pbc Si-Si ~5.4 Å, mio/3ob C-C ~4.7-5.1 Å.
    pub r_trunc_ang: Option<f64>,
    /// Taper window width (Å) ending exactly at r_trunc_ang. Default 1.0.
    pub taper_w_ang: f64,
    /// Materialize dense padded `k_pad`/`h_scc_pad` after each SCC for
    /// diagnostics/tests (G3 parity). `None` = on iff n_atom ≤ 64.
    /// Never used by the production force/energy path.
    pub dense_diag: Option<bool>,
    /// DIIS history depth for charge mixing (0 = pure linear `mix`). The
    /// fixed-point map on larger systems is unstable under linear mixing
    /// (Si10H16 oscillates at rms~1.4 under α=0.5 — charge sloshing);
    /// DIIS with linear fallback is required for real nanocrystals.
    pub diis_hist: usize,
    /// Accept `PurifyStatus::NumericalFloor` as a usable SCC state
    /// (GPT-5.6 #3). `None` = true — fast screening may run at the floor.
    /// A vibrational Hessian should set this to `Some(false)`.
    pub accept_numerical_floor: Option<bool>,
    /// EXPERIMENTAL (GPT-5.6 #4): use the P=KS purifier instead of legacy
    /// K-TC2. `None` → env `RUST_DFTB_P_TC2` (default off). Kept switchable
    /// for A/B measurement — do not remove the legacy path.
    pub purifier_p: Option<bool>,
    /// EXPERIMENTAL (GPT-5.6 #5): TRS4 trace-resetting purification on P
    /// (implies the P machinery). `None` → env `RUST_DFTB_TRS` (default off).
    /// Takes precedence over `purifier_p`.
    pub purifier_trs: Option<bool>,
    /// GPT-5.6 #6: build W = 2(Z·H_scc)·K in ONE SpGEMM (reuses the ZH
    /// product that P0/K0 already computes, removes the truncated KH
    /// intermediate). Exact since Z=S⁻¹ — identity locked by
    /// test_w_zhk_vs_khk_parity. `None` → env `RUST_DFTB_W_ZK`
    /// (default on — the parity was verified; set 0 to A/B the legacy
    /// 2KHK path).
    pub force_w_zk: Option<bool>,
    /// Hard degree ceilings (max blocks/row) per mask — manifest §15.9 SC1.
    /// Enforced on the MEASURED degree at init: exceeding it fails loudly,
    /// it never silently gets a bigger kernel. `None` → env
    /// `RUST_DFTB_MAX_DEG_{HS,K,Z}` → defaults 512 / 128 / 256. The iterate
    /// masks (M_K, M_P, M_TKS, M_TZS — all the hot left operands) share the
    /// M_K budget; M_Z may be wider (built once per geometry); M_HS follows
    /// r_trunc + skin and only needs to stay under kernel sanity.
    pub max_deg_hs: Option<u32>,
    pub max_deg_k: Option<u32>,
    pub max_deg_z: Option<u32>,
    /// SC7 (manifest §15.9): modest fixed halo for the NS intermediate
    /// M_TZS = geometric(r_z + halo). T=Z·S on the wider mask improves the
    /// in-mask values of the later T·Z product (dropped boundary terms are
    /// real contributions). Default 0.0 → M_TZS = M_Z (legacy). This is
    /// the ONLY intermediate allowed a halo — bounded by the M_Z budget.
    pub r_zs_halo_ang: f64,
    /// L4 (manifest §15.10): inject an explicit CSR mask used for BOTH M_K
    /// and M_Z (e.g. a magnitude-aware top-k mask built from a wide
    /// reference run). Skips the geometric build; still validated for
    /// diagonals/symmetry and measured against the degree budgets.
    pub mask_kz: Option<(Vec<u32>, Vec<u32>)>,
    /// Production hi-accuracy purification (manifest §4.12.2
    /// consolidated): after the f32 TC2 phase, run the terminal FF32
    /// McWeeny polish (1–5 steps, residual-gated early exit). `None` →
    /// false; `RUST_DFTB_TC2_FF=1` still force-enables for studies.
    pub tc2_hiacc: Option<bool>,
    /// R17: explicit CPU reference for the pair physics — H/S assembly,
    /// force contraction, γ/γ′, repulsive. `None` → env
    /// `RUST_DFTB_SPARSE_CPU` (default off = GPU `sparse_hs.cl` kernels).
    /// This is a deliberate debug/reference mode, NOT a failure
    /// fallback: GPU errors propagate, nothing silently downgrades.
    pub cpu_pair: Option<bool>,
}

impl Default for SparseDftbConfig {
    fn default() -> Self {
        Self {
            mix: 0.5,
            scc_tol: 1e-5,
            max_scc: 80,
            // tc2_max=30: the production f32 budget (manifest §4.12.2
            // consolidated) — floor-stop/hiacc make more iters useless.
            ns_max: 50,
            ns_tol: 1e-5,
            tc2_max: 30,
            tc2_tol: 1e-4,
            full_mask: None,
            r_skin_ang: 1.0,
            r_k_ang: None,
            r_z_ang: None,
            r_trunc_ang: None,
            taper_w_ang: 1.0,
            dense_diag: None,
            diis_hist: 8,
            accept_numerical_floor: None,
            purifier_p: None,
            purifier_trs: None,
            force_w_zk: None,
            max_deg_hs: None,
            max_deg_k: None,
            max_deg_z: None,
            r_zs_halo_ang: 0.0,
            mask_kz: None,
            tc2_hiacc: None,
            cpu_pair: None,
        }
    }
}

/// s/p DFTB valence electrons. SK onsite `q0` is a trailing-field parser bug — do not use it.
pub fn valence_q0(species: &[String]) -> Result<Vec<f64>> {
    species.iter().map(|sp| {
        let v = match sp.as_str() {
            "H" | "h" => 1.0,
            "C" | "c" => 4.0,
            "N" | "n" => 5.0,
            "O" | "o" => 6.0,
            "F" | "f" => 7.0,
            "Si" | "si" => 4.0,
            "P" | "p" => 5.0,
            "S" | "s" => 6.0,
            "Cl" | "cl" => 7.0,
            _ => return Err(DftbError::InvalidInput(format!(
                "valence_q0: no s/p DFTB valence for '{sp}'. Pass explicit q0 or extend the table. Do not use SK onsite q0 (parser reads trailing fields)."
            ))),
        };
        Ok(v)
    }).collect()
}

/// Persistent sparse DFTB (init once, then only update coordinates).
pub struct SparseDftb {
    builder: HamiltonianBuilder,
    species: Vec<String>,
    species_names: Vec<String>, // unique species, ctx order (repulsive indexing)
    species_code: Vec<u8>,
    atom_n_orb: Vec<u8>,
    onsite_orb: Vec<[f64; 4]>, // onsite energies expanded to lanes (physical only)
    q0: Vec<f64>,
    nocc: f32,
    n_atom: usize,
    n_orbs: usize,
    n_species: usize,
    gamma: GammaTable,
    /// Packed (x,y,z Å, u Ha) per atom — uploaded once per geometry for the
    /// tiled n-body γ/γ′ kernels (replaces the dense f64 gmat, R16 done).
    xyzu_f32: Vec<f32>,
    /// Δq scratch for the γ kernels (f32 upload).
    dq_f32: Vec<f32>,
    /// γ′ force readback [4·N] and converted scc_dc [N].
    gf_f32: Vec<f32>,
    scc_dc_host: Vec<[f64; 3]>,
    /// Pre-parsed repulsive splines (once at `new` — F6).
    repulsive: Vec<Option<RepulsiveSpline>>,
    cfg: SparseDftbConfig,

    // Frozen topology
    m_hs: (Vec<u32>, Vec<u32>),
    full_mask: bool,
    /// Cosine taper (r_start_ang, width_ang) on every H/S pair block, from
    /// cfg.r_trunc_ang/taper_w_ang. None = untruncated (full SK range).
    hs_taper: Option<(f64, f64)>,
    /// Coordinates at mask construction (Verlet reference).
    coords_build: Vec<[f64; 3]>,
    /// Unique off-diagonal pairs of M_HS (i<j) with BSR block indices —
    /// built once, used by H/S assembly AND the force contraction.
    hs_pairs: Vec<HsPair>,
    hs_diag: Vec<u32>, // m_hs block index of (i,i)
    k_diag: Vec<u32>,  // m_k block index of (i,i)
    /// R17: repulsive-range pair list for the GPU `rep_eval` kernel (and
    /// the GPU-mode coincident-atom guard). Empty under `cpu_pair`.
    rep_pairs: Vec<(u32, u32)>,
    /// R17: pair physics on host (CPU reference) vs `sparse_hs.cl`
    /// kernels. Resolved once at `new` from cfg/env — never a fallback.
    cpu_pair: bool,

    ws: SparseSystemWorkspace,
    dw_ws: SparseDWWorkspace,
    h_bsr: Bsr4Matrix,
    s_bsr: Bsr4Matrix,

    coords: Vec<[f64; 3]>,
    /// Downloaded K values on M_K / W values on M_HS (per-force scratch).
    k_vals: Vec<f32>,
    w_vals: Vec<f32>,
    /// Diagnostic dense pads — only filled when `dense_diag` (test-scale).
    k_pad: Vec<f32>,
    h_scc_pad: Vec<f32>,
    q: Vec<f64>,     // state charges (consistent with `last` energy/forces)
    v: Vec<f64>,     // atom potentials V(q_state)
    v_f32: Vec<f32>, // upload scratch
    /// DIIS charge mixer (None when cfg.diis_hist == 0 → pure linear `mix`).
    /// Linear mixing is unstable on real nanocrystals (Si10H16 oscillates at
    /// rms~1.4 under α=0.5 — charge sloshing); DIIS is the default for a
    /// reason. Preallocated at `new`; reset on set_coords/set_q (the
    /// fixed-point map changed → stale history extrapolates wrongly).
    mixer: Option<DiisMixer>,
    q_res: Vec<f64>,    // mixer residual scratch q_out − q_in
    q_snap: Vec<f64>,   // last accepted q_in — SCC rescue restore point
    res_snap: Vec<f64>, // residual at q_snap — damped retry direction
    e_rep: f64,
    last: SparseDftbEnergy,
    /// Z is a converged inverse of the *current* S.
    z_valid: bool,
    /// The Z buffer holds a usable inverse from a *previous* geometry —
    /// warm-start NS with cold fallback (R6 physics: Z changes slowly).
    z_warm: bool,
    /// The device K buffer holds a converged projector from a previous
    /// purify. A geometry step (Z invalidated by `set_coords`) updates it
    /// with a short DMM descent instead of rebuilding K0 and running TC2.
    /// False until the first successful K-path purify.
    k_warm: bool,
    /// Geometry-step recipe. Default is the fixed four-step DMM, which
    /// failed as a relaxation. The Warm_Geometry_DM variants are opt-in.
    geom_step: GeomStep,
    /// Extrapolations since the last R_H sample of `2K₁−K₀`.
    geom_since_rh: u32,
    /// The next extrapolant is sampled even if the interval has not elapsed
    /// (the previous sample was above the ceiling).
    geom_force_rh: bool,
    /// False until the first extrapolant has been sampled.
    geom_rh_seen: bool,
    /// How the last `scc` obtained K. A restart is a cold TC2 after the
    /// variant's certificate failed.
    geom_outcome: GeomOutcome,
    /// Central electronic state snapshot (Phase G1) — set by
    /// `snapshot_electronic_state`, used by `restore_central_state` and
    /// the δK0 seed in `scc_fixedq`/`scc` (Phase G3).
    central: Option<SparseElectronicState>,
    /// Device-resident copy of `central` (manifest §F residency
    /// contract) — set/cleared together with `central`.
    central_dev: Option<GpuCentralState>,
    dense_diag: bool,
    /// F1 (manifest §F.1): host per-atom pair adjacency for the batched
    /// frozen-eval coincidence guard — CSR over the frozen pair lists,
    /// built lazily on first `forces_frozen_batch` call.
    hs_adj: Option<(Vec<u32>, Vec<i32>)>,
    rep_adj: Option<(Vec<u32>, Vec<i32>)>,
    /// Packed per-replica (x,y,z,u) staging for `forces_frozen_batch` —
    /// B·4·n f32, resized lazily.
    xyzu_batch: Vec<f32>,
    /// GPU path: device h0/s are the source of truth; the host `h_bsr`/
    /// `s_bsr` mirrors are refreshed lazily by `refresh_hs_mirrors`
    /// instead of a ~25 MB readback inside every `set_coords`.
    hs_mirror_stale: bool,

    fire_v: Vec<[f64; 3]>,
    fire_dt: f64,
    fire_alpha: f64,
    fire_n_pos: usize,
}

/// Geometry-step density update. `LegacyDmm` is the fixed four-step
/// commutator that lost orbital count when chained. The other four are
/// `Warm_Geometry_DM.md` V1–V4.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeomStep {
    LegacyDmm,
    /// V1: `K ← 2K₁−K₀`, one McWeeny, certificate.
    XtrMcWeeny,
    /// V2: `K ← 2K₁−K₀`, certificate, no purification.
    Xtr,
    /// V3: trust-region commutator from K₁, then one checkpointed McWeeny.
    TrustDmm,
    /// V4: V1's predictor; V3 only if that predictor fails the certificate.
    XtrThenTrust,
    /// 0.1 Å step: `2K₁−K₀`, one McWeeny, keep it. No cold restart.
    BoldXtr,
    /// 0.1 Å step: two commutator steps at η = 8, one McWeeny, keep it.
    BoldDmm,
    /// 0.1 Å step: extrapolate, then the two big commutator steps, one McWeeny.
    BoldXtrDmm,
}

#[derive(Clone, Copy, Debug)]
struct GeomCert {
    tr: f64,
    tau: f64,
    r_h: f64,
    r_i: f32,
}

/// How the last successful `scc` produced the stored kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeomOutcome {
    /// Cold TC2, including the first geometry.
    Cold,
    /// Variant certificate passed. The previous kernel was reused.
    Accept,
    /// Variant certificate failed. K was discarded and cold TC2 ran.
    Restart,
}

impl SparseDftb {
    /// Build the engine. Compiles OpenCL and allocates every BSR buffer once.
    pub fn new(
        sk: SkData,
        sk_dir: &str,
        species: Vec<String>,
        coords: Vec<[f64; 3]>,
    ) -> Result<Self> {
        Self::with_config(sk, sk_dir, species, coords, SparseDftbConfig::default())
    }

    pub fn with_config(
        sk: SkData,
        sk_dir: &str,
        species: Vec<String>,
        coords: Vec<[f64; 3]>,
        cfg: SparseDftbConfig,
    ) -> Result<Self> {
        let n_atom = species.len();
        if n_atom == 0 {
            return Err(DftbError::InvalidInput("SparseDftb: no atoms".into()));
        }
        if coords.len() != n_atom {
            return Err(DftbError::InvalidInput(format!(
                "SparseDftb::new: coords.len()={} != n_atom {n_atom}",
                coords.len()
            )));
        }
        for (i, c) in coords.iter().enumerate() {
            if !c[0].is_finite() || !c[1].is_finite() || !c[2].is_finite() {
                return Err(DftbError::InvalidInput(format!(
                    "SparseDftb: non-finite coord atom {i} {c:?}"
                )));
            }
        }
        let q0 = valence_q0(&species)?;
        let n_elec: f64 = q0.iter().sum();
        let nocc = (n_elec / 2.0).round() as f32;
        if nocc < 0.5 {
            return Err(DftbError::InvalidInput(format!(
                "SparseDftb: nocc={nocc} from q0={q0:?}"
            )));
        }
        let builder = HamiltonianBuilder::new(sk);
        for sp in &species {
            builder.sk.onsite(sp).map_err(|e| {
                DftbError::InvalidInput(format!("SparseDftb: SK onsite '{sp}': {e}"))
            })?;
        }
        let ctx = SystemContext::from_sk_data(&builder.sk, &species)?;
        if ctx.n_atoms != n_atom {
            return Err(DftbError::InvalidInput(format!(
                "SparseDftb: ctx.n_atoms={} != {n_atom}",
                ctx.n_atoms
            )));
        }
        for (i, &n) in ctx.atom_n_orb.iter().enumerate() {
            if n != 1 && n != 4 {
                return Err(DftbError::InvalidInput(format!(
                    "SparseDftb: atom {i} n_orb={n} — BSR4 path is s/p only (1 or 4)"
                )));
            }
        }
        let n_species = ctx.n_species;
        let atom_n_orb = ctx.atom_n_orb.clone();
        let species_code = ctx.atom_species.clone();
        let n_orbs = ctx.n_orbs;
        // Unique species names in ctx index order (for repulsive tables).
        let mut species_names: Vec<String> = Vec::new();
        for sp in &species {
            if !species_names.iter().any(|s| s == sp) {
                species_names.push(sp.clone());
            }
        }
        if species_names.len() != n_species {
            return Err(DftbError::InvalidInput(format!(
                "SparseDftb: unique species count {} != ctx.n_species {n_species}",
                species_names.len()
            )));
        }
        // Onsite energies expanded to padded lanes (physical lanes only).
        let mut onsite_orb = vec![[0.0f64; 4]; n_atom];
        for i in 0..n_atom {
            let si = ctx.atom_species[i] as usize;
            let p = ctx.species_onsite[si];
            let mut off = 0usize;
            for &l in ctx.species_ang[si] {
                let e = match l {
                    0 => p.e_s,
                    1 => p.e_p,
                    _ => 0.0,
                };
                for k in 0..(2 * l + 1) as usize {
                    onsite_orb[i][off + k] = e;
                }
                off += (2 * l + 1) as usize;
            }
        }
        let gamma = GammaTable::from_sk_data(&builder.sk, &species)?;
        let repulsive = parse_all_repulsive(sk_dir, &species_names, n_species)?;

        // ── Frozen topology (R3): M_HS = SK cutoff + skin; M_K/M_Z default
        // to the same support (config can shrink them). All in Å units here
        // (mask built on Å coords with an Å radius; SK eval converts to Bohr).
        // Max over pairs ACTUALLY PRESENT in the system — load_sk_folder loads
        // the whole directory, so an unrelated long table (e.g. pbc-0-3's
        // F-O at 620 pts = 6.6 Å) must not inflate M_K/M_Z for an Si+H system
        // (observed: deg_k=95 instead of the true ~56 at the Si/H 5.5 Å range).
        let cut_bohr = builder
            .sk
            .pairs
            .iter()
            .filter(|((a, b), _)| {
                species_names.iter().any(|s| s == a) && species_names.iter().any(|s| s == b)
            })
            .map(|(_, t)| t.cutoff())
            .fold(0.0_f64, f64::max);
        if !(cut_bohr > 0.0) {
            return Err(DftbError::InvalidInput(format!(
                "SparseDftb: SK cutoff {cut_bohr}"
            )));
        }
        // M_HS shrinks with r_trunc (H/S physics); M_K/M_Z default to the
        // FULL SK-table radius — K/Z decay is set by the gap, not by the
        // Hamiltonian range, so truncating their support along with H/S
        // puts a floor on TC2 convergence (observed: R_I limit-cycle ~1e-4
        // on cube_si65 when M_K was cut to 10 Å).
        let r_full_ang = cut_bohr / ANG2BOHR + cfg.r_skin_ang;
        let r_hs_ang = cfg.r_trunc_ang.unwrap_or(cut_bohr / ANG2BOHR) + cfg.r_skin_ang;
        if cfg.r_trunc_ang.is_some() && !(cfg.taper_w_ang > 0.0) {
            return Err(DftbError::InvalidInput(format!(
                "SparseDftb: taper_w_ang must be > 0 when r_trunc_ang is set (got {})",
                cfg.taper_w_ang
            )));
        }
        let hs_taper = cfg
            .r_trunc_ang
            .map(|rt| (rt - cfg.taper_w_ang, cfg.taper_w_ang));
        let full_mask = cfg.full_mask.unwrap_or(n_atom <= FULL_MASK_ATOMS);
        let m_hs = if full_mask {
            build_full_mask(n_atom)
        } else {
            build_geometric_mask(&coords, r_hs_ang)
        };
        let m_k = if let Some(m) = &cfg.mask_kz {
            m.clone()
        } else if full_mask {
            build_full_mask(n_atom)
        } else {
            build_geometric_mask(&coords, cfg.r_k_ang.unwrap_or(r_full_ang))
        };
        let m_z = if let Some(m) = &cfg.mask_kz {
            m.clone()
        } else if full_mask {
            build_full_mask(n_atom)
        } else {
            build_geometric_mask(&coords, cfg.r_z_ang.unwrap_or(r_full_ang))
        };
        // SC7 (§15.9): modest fixed halo for the NS intermediate T=Z·S.
        // The ONLY intermediate allowed wider than its result mask — still
        // bounded, still measured against a budget, never product support.
        // (Injected masks (L4) carry no halo — M_TZS = M_Z there.)
        let m_tzs = if cfg.mask_kz.is_none() && !full_mask && cfg.r_zs_halo_ang > 0.0 {
            Some(build_geometric_mask(
                &coords,
                cfg.r_z_ang.unwrap_or(r_full_ang) + cfg.r_zs_halo_ang,
            ))
        } else {
            None
        };
        // Injected mask contract: CSR shape + symmetry (plans assume it).
        if let Some(m) = &cfg.mask_kz {
            if m.0.len() != n_atom + 1 || m.0[0] != 0 || m.0[n_atom] as usize != m.1.len() {
                return Err(DftbError::InvalidInput(format!(
                    "SparseDftb: mask_kz malformed CSR (rows {} vs n_atom+1={}, nnz {})",
                    m.0.len(),
                    n_atom + 1,
                    m.1.len()
                )));
            }
        }
        // SC5 (§15.9): a geometric run on ALL-default radii is the
        // permissive regime — say so loudly (it still runs; the degree
        // budgets below are the hard contract).
        if !full_mask
            && (cfg.r_trunc_ang.is_none()
                || (cfg.mask_kz.is_none() && (cfg.r_k_ang.is_none() || cfg.r_z_ang.is_none())))
        {
            eprintln!("[SparseDftb] WARNING: all sparsity radii defaulted (r_trunc/r_k/r_z=None → full SK radius + skin). This is the permissive wide-mask regime — pass explicit radii for production runs (manifest §15.9 SC5).");
        }
        for (name, m) in [
            ("m_hs", &m_hs),
            ("m_k", &m_k),
            ("m_z", &m_z),
            ("m_tzs", m_tzs.as_ref().unwrap_or(&m_z)),
        ] {
            if m.1.is_empty() {
                return Err(DftbError::InvalidInput(format!(
                    "SparseDftb: empty BSR mask {name}"
                )));
            }
            for i in 0..n_atom {
                let (a, b) = (m.0[i] as usize, m.0[i + 1] as usize);
                if !(a..b).any(|blk| m.1[blk] as usize == i) {
                    return Err(DftbError::InvalidInput(format!(
                        "SparseDftb: mask {name} missing diagonal block atom {i}"
                    )));
                }
            }
        }
        // Diagonal block indices + pair list (built once — frozen topology).
        let hs_diag: Vec<u32> = (0..n_atom)
            .map(|i| {
                let (a, b) = (m_hs.0[i] as usize, m_hs.0[i + 1] as usize);
                (a..b)
                    .find(|&blk| m_hs.1[blk] as usize == i)
                    .map(|b| b as u32)
                    .expect("checked above")
            })
            .collect();
        let k_diag: Vec<u32> = (0..n_atom)
            .map(|i| {
                let (a, b) = (m_k.0[i] as usize, m_k.0[i + 1] as usize);
                (a..b)
                    .find(|&blk| m_k.1[blk] as usize == i)
                    .map(|b| b as u32)
                    .expect("checked above")
            })
            .collect();
        let hs_pairs = hs_pairs_from_mask(&m_hs, &m_k, n_atom);
        for p in &hs_pairs {
            if p.b_ji < 0 {
                return Err(DftbError::InvalidInput(format!(
                    "SparseDftb: M_HS not symmetric — ({},{}) present, transpose missing",
                    p.i, p.j
                )));
            }
        }

        // SC1/SC2 (manifest §15.9): measure the real row degree of every
        // mask, enforce the degree budgets, and compile MAX_LEFT_BLOCKS
        // from the measured maximum — the kernel's local row-cache must be
        // sized by the masks, not by a historical 512 default. Frozen
        // topology ⇒ the degree cannot grow during a run. The max covers
        // every structure: all derived masks are clones of these three,
        // and build_hscc additionally caches an M_HS row (V_j/n_orb_j).
        let deg = |m: &(Vec<u32>, Vec<u32>)| -> u32 {
            (0..n_atom).map(|i| m.0[i + 1] - m.0[i]).max().unwrap_or(0)
        };
        let deg_hs = deg(&m_hs);
        let deg_k = deg(&m_k);
        let deg_z = deg(&m_z);
        let deg_tzs = m_tzs.as_ref().map(|m| deg(m)).unwrap_or(deg_z);
        let env_deg = |name: &str, dflt: u32| -> u32 {
            std::env::var(name)
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(dflt)
        };
        let bud_hs = cfg
            .max_deg_hs
            .unwrap_or_else(|| env_deg("RUST_DFTB_MAX_DEG_HS", 512));
        let bud_k = cfg
            .max_deg_k
            .unwrap_or_else(|| env_deg("RUST_DFTB_MAX_DEG_K", 128));
        let bud_z = cfg
            .max_deg_z
            .unwrap_or_else(|| env_deg("RUST_DFTB_MAX_DEG_Z", 256));
        for (name, d, bud) in [
            ("M_HS", deg_hs, bud_hs),
            ("M_K/M_P", deg_k, bud_k),
            ("M_Z", deg_z, bud_z),
            ("M_TZS(halo)", deg_tzs, bud_z),
        ] {
            if d > bud {
                return Err(DftbError::InvalidInput(format!(
                    "SparseDftb: {name} max row degree {d} > budget {bud} (manifest §15.9 SC1 — the sparse solver only wins if masks stay narrow). \
                     Shrink the mask radius (r_trunc_ang / r_k_ang / r_z_ang / r_skin_ang) or raise the budget via cfg.max_deg_* / RUST_DFTB_MAX_DEG_*."
                )));
            }
        }
        let max_left = deg_hs.max(deg_k).max(deg_z).max(deg_tzs).max(16);
        let max_left_blocks = ((max_left + 15) / 16 * 16) as i32;
        let t_init0 = std::time::Instant::now();
        let gpu = SparseBsr4Gpu::new(SparseBsr4Config {
            max_left_blocks,
            ..Default::default()
        })?;
        let t_init1 = std::time::Instant::now();
        let h_bsr = Bsr4Matrix::from_structure(n_atom, m_hs.0.clone(), m_hs.1.clone())?;
        let s_bsr = Bsr4Matrix::from_structure(n_atom, m_hs.0.clone(), m_hs.1.clone())?;
        let ws = SparseSystemWorkspace::new(
            gpu,
            &h_bsr,
            &s_bsr,
            &m_k,
            &m_z,
            m_tzs.as_ref(),
            &atom_n_orb,
            nocc,
        )?;
        let dw_ws =
            SparseDWWorkspace::new(ws.gpu(), ws.k_struct(), ws.hs_struct(), ws.t_zs_struct())?;
        if std::env::var("RUST_DFTB_PROF")
            .map(|v| !v.is_empty() && v != "0")
            .unwrap_or(false)
        {
            eprintln!(
                "[init] gpu_new(program compile)={:.1} ms  ws_new(plans+alloc)={:.1} ms",
                t_init1.duration_since(t_init0).as_secs_f64() * 1e3,
                t_init1.elapsed().as_secs_f64() * 1e3
            );
        }

        let n_pad = n_atom * BS;
        let n_scc = SparseDftbEnergy {
            e_h0: 0.0,
            e_scc: 0.0,
            e_el: 0.0,
            e_rep: 0.0,
            e_tot: 0.0,
            q: q0.clone(),
            tr_ks: 0.0,
            r_i: 0.0,
            n_scc: 0,
            tc2_iters: 0,
            k_pad: vec![],
            h_scc_pad: vec![],
            v: vec![0.0; n_atom],
            r_scc: 0.0,
            r_h: f32::NAN,
            purify_status: PurifyStatus::Failed,
        };
        let dense_diag = cfg.dense_diag.unwrap_or(n_atom <= FULL_MASK_ATOMS);
        let diis_hist = cfg.diis_hist;
        let mix_alpha = cfg.mix;
        eprintln!(
            "[SparseDftb] n_atom={n_atom} n_orbs={n_orbs} nocc={nocc} nnz_hs={} nnz_k={} nnz_z={} full_mask={full_mask} r_hs={r_hs_ang:.3} Å r_full={r_full_ang:.3} Å taper={:?} dense_diag={dense_diag}  valence_q0={q0:?}\n             deg_hs={deg_hs}/{bud_hs} deg_k={deg_k}/{bud_k} deg_z={deg_z}/{bud_z} deg_tzs={deg_tzs} MAX_LEFT_BLOCKS={max_left_blocks} (~{:.1} KiB local/WG)",
            m_hs.1.len(), m_k.1.len(), m_z.1.len(), hs_taper,
            max_left_blocks as f64 * 64.0 / 1024.0
        );
        // R17: pair-physics backend — explicit selection, never a
        // fallback. `cpu_pair` → the f64 host reference path
        // (assemble_hs_bsr / sparse_forces_bsr / scc_double_counting_force
        // / repulsive_*_cached); otherwise the sparse_hs.cl GPU kernels
        // and any device error propagates.
        let cpu_pair = cfg.cpu_pair.unwrap_or_else(|| {
            std::env::var("RUST_DFTB_SPARSE_CPU")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false)
        });
        let (pair_pack, rep_pairs) = if cpu_pair {
            (None, Vec::new())
        } else {
            let mut needed = Vec::new();
            for p in &hs_pairs {
                let (si, sj) = (species_code[p.i as usize], species_code[p.j as usize]);
                needed.push((si, sj));
                needed.push((sj, si));
            }
            needed.sort_unstable();
            needed.dedup();
            let sk_pack = pack_sk_gpu(&ctx, &needed)?;
            let rep_pack = pack_repulsive_gpu(&repulsive, n_species, &species_names)?;
            let rp = build_rep_pairs(
                &coords,
                &species_code,
                &repulsive,
                n_species,
                cfg.r_skin_ang,
            );
            (Some((sk_pack, rep_pack)), rp)
        };
        let mut eng = Self {
            builder,
            species,
            species_names,
            species_code,
            atom_n_orb,
            onsite_orb,
            q0: q0.clone(),
            nocc,
            n_atom,
            n_orbs,
            n_species,
            gamma,
            xyzu_f32: vec![0.0; 4 * n_atom],
            dq_f32: vec![0.0; n_atom],
            gf_f32: vec![0.0; 4 * n_atom],
            scc_dc_host: vec![[0.0; 3]; n_atom],
            repulsive,
            cfg,
            m_hs,
            full_mask,
            hs_taper,
            coords_build: coords.clone(),
            hs_pairs,
            hs_diag,
            k_diag,
            rep_pairs,
            cpu_pair,
            ws,
            dw_ws,
            h_bsr,
            s_bsr,
            coords: coords.clone(),
            k_vals: vec![0.0; 0],
            w_vals: vec![0.0; 0],
            k_pad: if dense_diag {
                vec![0.0; n_pad * n_pad]
            } else {
                Vec::new()
            },
            h_scc_pad: if dense_diag {
                vec![0.0; n_pad * n_pad]
            } else {
                Vec::new()
            },
            q: q0,
            v: vec![0.0; n_atom],
            v_f32: vec![0.0; n_atom],
            mixer: if diis_hist > 0 {
                let mut m = DiisMixer::new(diis_hist, n_atom);
                m.alpha = mix_alpha; // linear fallback α = cfg.mix
                Some(m)
            } else {
                None
            },
            q_res: vec![0.0; n_atom],
            q_snap: vec![0.0; n_atom],
            res_snap: vec![0.0; n_atom],
            e_rep: 0.0,
            last: n_scc,
            z_valid: false,
            z_warm: false,
            k_warm: false,
            geom_step: GeomStep::LegacyDmm,
            geom_since_rh: 0,
            geom_force_rh: false,
            geom_rh_seen: false,
            geom_outcome: GeomOutcome::Cold,
            central: None,
            central_dev: None,
            dense_diag,
            hs_mirror_stale: false,
            hs_adj: None,
            rep_adj: None,
            xyzu_batch: Vec::new(),
            fire_v: vec![[0.0; 3]; n_atom],
            fire_dt: 0.1,
            fire_alpha: 0.1,
            fire_n_pos: 0,
        };
        eng.k_vals = vec![0.0; eng.ws.k_struct().nblock * BS2];
        eng.w_vals = vec![0.0; eng.ws.hs_struct().nblock * BS2];
        if let Some((sk_pack, rep_pack)) = pair_pack {
            eng.ws.init_pair_data(
                &eng.hs_pairs,
                &eng.rep_pairs,
                &eng.onsite_orb,
                &eng.species_code,
                &sk_pack,
                &rep_pack,
                eng.hs_taper,
            )?;
        }
        eprintln!(
            "[SparseDftb] pair physics: {}",
            if cpu_pair {
                "CPU reference (explicit)"
            } else {
                "GPU sparse_hs.cl"
            }
        );
        eng.set_coords(&coords)?;
        Ok(eng)
    }

    pub fn n_atom(&self) -> usize {
        self.n_atom
    }
    /// Off-diagonal H/S pairs (i < j) of the frozen mask.
    pub fn hs_pairs(&self) -> Vec<(usize, usize)> {
        self.hs_pairs.iter().map(|p| (p.i as usize, p.j as usize)).collect()
    }
    pub fn n_orbs(&self) -> usize {
        self.n_orbs
    }
    /// Physical orbitals per atom (before BSR4 4-lane padding).
    pub fn atom_n_orb(&self) -> &[u8] {
        &self.atom_n_orb
    }
    /// Diagnostic packed center geometry/Hubbard data `(x,y,z,u)` per atom.
    pub fn response_xyzu(&self) -> &[f32] {
        &self.xyzu_f32
    }
    /// Relative TC2 tolerance ‖KSK−K‖/‖K‖. The achieved r_I sets the Mulliken
    /// charge noise floor — SCC rms cannot converge below ~r_I (Si10H16:
    /// tc2_tol=1e-4 gives r_I~2e-5 → SCC floor ~3e-6; a 1e-6 SCC target needs
    /// tc2_tol≲1e-6). Cheap to tighten: TC2 converges geometrically.
    /// Set the Newton–Schulz Z residual tolerance at runtime (f32 floor /
    /// mask-truncation plateau ~1e-5..1e-4 on truncated M_Z).
    pub fn set_ns_tol(&mut self, tol: f32) {
        if !(tol > 0.0) || !tol.is_finite() {
            panic!("set_ns_tol: tol={tol}");
        }
        self.cfg.ns_tol = tol;
    }

    pub fn set_tc2_tol(&mut self, tol: f32) {
        if !(tol > 0.0) || !tol.is_finite() {
            panic!("set_tc2_tol: tol={tol}");
        }
        self.cfg.tc2_tol = tol;
    }

    /// Select the purifier for subsequent SCC calls (AL1 A/B): "k" = legacy
    /// K-TC2, "p" = P=KS purifier, "trs" = TRS4 on P. Explicit cfg beats env.
    pub fn set_purifier(&mut self, mode: &str) {
        match mode {
            "k" => {
                self.cfg.purifier_trs = Some(false);
                self.cfg.purifier_p = Some(false);
            }
            "p" => {
                self.cfg.purifier_trs = Some(false);
                self.cfg.purifier_p = Some(true);
            }
            "trs" => {
                self.cfg.purifier_trs = Some(true);
                self.cfg.purifier_p = Some(true);
            }
            _ => panic!("set_purifier: mode '{mode}' — expected \"k\"|\"p\"|\"trs\""),
        }
    }

    /// L3 (manifest §15.10): `2·Tr(P·Z·H_scc)` — band energy from P
    /// directly, no K=PZ recovery. Err if the last purifier wasn't P-based.
    pub fn band_energy_p(&mut self) -> Result<f64> {
        self.ws.band_energy_from_p()
    }
    /// Diagnostic dense padded K (only when `dense_diag`; else empty).
    pub fn k_pad(&self) -> &[f32] {
        &self.k_pad
    }
    /// Diagnostic dense padded H_scc (only when `dense_diag`; else empty).
    pub fn h_scc_pad(&self) -> &[f32] {
        &self.h_scc_pad
    }
    pub fn coords(&self) -> &[[f64; 3]] {
        &self.coords
    }
    pub fn last_energy(&self) -> &SparseDftbEnergy {
        &self.last
    }
    pub fn q0(&self) -> &[f64] {
        &self.q0
    }
    pub fn gpu(&self) -> &SparseBsr4Gpu {
        self.ws.gpu()
    }
    /// Refresh the host H0/S mirrors from the device (manifest §F:
    /// mirrors are LAZY — the GPU hot path never pays the ~25 MB
    /// readback per geometry). No-op when the mirrors are current
    /// (cpu_pair assembles them on host; GPU `set_coords` marks stale).
    pub fn refresh_hs_mirrors(&mut self) -> Result<()> {
        if !self.hs_mirror_stale {
            return Ok(());
        }
        self.ws
            .gpu()
            .read_f32(&self.ws.h0().values, &mut self.h_bsr.values)?;
        self.ws
            .gpu()
            .read_f32(&self.ws.s().values, &mut self.s_bsr.values)?;
        self.hs_mirror_stale = false;
        Ok(())
    }

    /// Host H0 on M_HS (diagnostic/parity — the same values as the
    /// device copy; lazily refreshed from device on the GPU path).
    pub fn h_bsr(&mut self) -> Result<&Bsr4Matrix> {
        self.refresh_hs_mirrors()?;
        Ok(&self.h_bsr)
    }
    /// Host S on M_HS — same lazy-mirror contract as `h_bsr`.
    pub fn s_bsr(&mut self) -> Result<&Bsr4Matrix> {
        self.refresh_hs_mirrors()?;
        Ok(&self.s_bsr)
    }
    /// Host copy of the device K on its BSR structure (diagnostics /
    /// mask screening — not a hot path).
    pub fn k_bsr(&self) -> Result<Bsr4Matrix> {
        self.ws.k().to_host(self.ws.gpu())
    }
    /// Host Z ≈ S⁻¹ (diagnostics).
    pub fn z_bsr(&self) -> Result<Bsr4Matrix> {
        self.ws.z().to_host(self.ws.gpu())
    }

    /// Host H_scc on M_HS (diagnostic readback).
    pub fn hscc_bsr(&self) -> Result<Bsr4Matrix> {
        self.ws.h_scc().to_host(self.ws.gpu())
    }

    /// Diagnostic readback, not a solver step. Returns forces and their matching W plus populations from the current K (not the input charges).
    pub fn response_diagnostics(&mut self) -> Result<(Forces, Bsr4Matrix, Vec<f64>)> {
        let f = self.forces()?;
        let w = self.dw_ws.w().to_host(self.ws.gpu())?;
        let q = self.mulliken_checked(self.last.tr_ks as f64, 0)?;
        Ok((f, w, q))
    }

    /// Experimental complete-mask tangent-response Hessian columns. This is
    /// an opt-in research diagnostic, not a production solver path. It uses
    /// one linear response solve per column and evaluates both force signs at
    /// the explicitly displaced geometry; `contract_forces` still returns an
    /// allocated `Forces`, so the path is not allocation-free end-to-end.
    /// The current accepted center is snapshotted internally before use. The
    /// engine is deliberately left without a valid accepted state for the
    /// final displaced geometry; the caller must restore the central state,
    /// restore the central coordinates, and reconverge the center before
    /// further ordinary solver use.
    pub fn response_hessian_into(
        &mut self,
        h: f64,
        ncol: usize,
        screened: bool,
        out: &mut [f64],
    ) -> Result<()> {
        let n = self.n_atom;
        let n3 = 3 * n;
        if self.cpu_pair {
            return Err(DftbError::InvalidInput(
                "response_hessian_into: CPU pair path is unsupported".into(),
            ));
        }
        if n == 0 || n > 64 || !self.full_mask {
            return Err(DftbError::InvalidInput(format!(
                "response_hessian_into: requires a complete mask with 1..=64 atoms, got n_atom={n} full_mask={}",
                self.full_mask
            )));
        }
        if !(h.is_finite() && h > 0.0) {
            return Err(DftbError::InvalidInput(format!(
                "response_hessian_into: h={h} must be finite and positive"
            )));
        }
        if ncol > n3 || out.len() != n3 * n3 {
            return Err(DftbError::InvalidInput(format!(
                "response_hessian_into: ncol={ncol} n3={n3} out len {} != {}",
                out.len(),
                n3 * n3
            )));
        }
        if self.last.n_scc == 0 || self.last.v.len() != n {
            return Err(DftbError::InvalidInput(format!(
                "response_hessian_into: invalid center n_scc={} v len {} != {n}",
                self.last.n_scc,
                self.last.v.len()
            )));
        }
        // Always snapshot the current accepted center here so direct library
        // callers cannot accidentally use a stale snapshot from earlier work.
        self.snapshot_electronic_state()?;
        let (center_q, center_k, center_w) = {
            let central = self.central.as_ref().ok_or_else(|| {
                DftbError::InvalidInput(
                    "response_hessian_into: no central snapshot — call snapshot_electronic_state first".into(),
                )
            })?;
            let central_dev = self.central_dev.as_ref().ok_or_else(|| {
                DftbError::InvalidInput(
                    "response_hessian_into: device central snapshot missing".into(),
                )
            })?;
            if central.q.len() != n || central.q.iter().any(|x| !x.is_finite()) {
                return Err(DftbError::InvalidInput(format!(
                    "response_hessian_into: invalid central q len {} for n_atom={n}",
                    central.q.len()
                )));
            }
            (central.q.clone(), central_dev.k.clone(), central_dev.w0.clone())
        };
        let nb_k = self.ws.nblock_k() * BS2;
        let nb_hs = self.ws.nblock_hs() * BS2;
        if nb_k != n * n * BS2 || nb_hs != nb_k {
            return Err(DftbError::InvalidInput(format!(
                "response_hessian_into: non-complete device shapes nblock_k={} nblock_hs={} expected={}",
                self.ws.nblock_k(),
                self.ws.nblock_hs(),
                n * n
            )));
        }

        // One diagnostic host upload of each central matrix, before the
        // column loop. The response iteration itself uses no host matrices.
        let z0 = self.z_bsr()?;
        let s0 = self.s_bsr()?.clone();
        let k0 = self.k_bsr()?;
        let h0 = self.hscc_bsr()?;
        let v0: Vec<f32> = self.last.v.iter().map(|x| *x as f32).collect();
        if v0.iter().any(|x| !x.is_finite()) {
            return Err(DftbError::InvalidInput(
                "response_hessian_into: non-finite central potential".into(),
            ));
        }
        let mut tangent = {
            let gpu = self.ws.gpu();
            TangentResponse::new(gpu, &z0, &s0, &k0, &h0)?
        };
        {
            let gpu = self.ws.gpu();
            tangent.bind_center(gpu, &self.xyzu_f32, &self.atom_n_orb, &v0)?;
        }

        let (plus_h, plus_s, force_k, force_w) = {
            let gpu = self.ws.gpu();
            let plus_h = GpuBsrMatrix::zero(gpu, &self.ws.h0().struct_.clone())?;
            let plus_s = GpuBsrMatrix::zero(gpu, &self.ws.s().struct_.clone())?;
            let force_k = gpu.zero_f32(nb_k)?;
            let force_w = gpu.zero_f32(nb_hs)?;
            (plus_h, plus_s, force_k, force_w)
        };
        out.fill(0.0);
        let x0 = self.coords.clone();
        let mut work = x0.clone();
        let mut v_plus = vec![0.0f32; n];
        let mut dv_exp = vec![0.0f32; n];
        let mut dq = vec![0.0f32; n];
        let h32 = h as f32;
        if !(h32.is_finite() && h32 > 0.0) {
            return Err(DftbError::InvalidInput(format!(
                "response_hessian_into: h={h} is not representable as positive finite f32"
            )));
        }

        for col in 0..ncol {
            let moved = col / 3;
            let axis = col % 3;
            self.q.copy_from_slice(&center_q);
            // Geometry/potential input pass. The plus H0/S values are cached
            // device-to-device; the minus values are used directly from the
            // live workspace views. q remains the central snapshot throughout.
            for sign in [1.0f64, -1.0] {
                work[moved][axis] = x0[moved][axis] + sign * h;
                self.set_coords(&work)?;
                self.compute_v()?;
                if sign > 0.0 {
                    let gpu = self.ws.gpu();
                    gpu.copy_f32(&self.ws.h0().values, &plus_h.values, nb_hs)?;
                    gpu.copy_f32(&self.ws.s().values, &plus_s.values, nb_hs)?;
                    v_plus.copy_from_slice(&self.v_f32);
                } else {
                    for i in 0..n {
                        dv_exp[i] = (v_plus[i] - self.v_f32[i]) / (2.0 * h32);
                        if !dv_exp[i].is_finite() {
                            return Err(DftbError::InvalidInput(format!(
                                "response_hessian_into col {col}: non-finite explicit dv[{i}]={}",
                                dv_exp[i]
                            )));
                        }
                    }
                }
                work[moved][axis] = x0[moved][axis];
            }
            let iters = {
                let gpu = self.ws.gpu();
                tangent.solve_displacement(
                    gpu,
                    &plus_s,
                    &plus_h,
                    self.ws.s(),
                    self.ws.h0(),
                    moved,
                    h32,
                    &dv_exp,
                    screened,
                )?
            };
            let sumdq = if screened {
                {
                    let gpu = self.ws.gpu();
                    tangent.read_dq(gpu, &mut dq)?;
                }
                if dq.iter().any(|x| !x.is_finite()) {
                    return Err(DftbError::SccNotConverged(format!(
                        "response_hessian_into col {col}: non-finite dq {dq:?}"
                    )));
                }
                let s: f64 = dq.iter().map(|x| *x as f64).sum();
                if s.abs() > 1e-4 {
                    return Err(DftbError::SccNotConverged(format!(
                        "response_hessian_into col {col}: charge response sum {s:e} > 1e-4 dq={dq:?}"
                    )));
                }
                s
            } else {
                dq.fill(0.0);
                0.0
            };

            // Linear-response force pair. K/W variations are sign-symmetric
            // around the central device snapshot; q and V carry the screened
            // charge response only when enabled.
            for sign in [1.0f64, -1.0] {
                work[moved][axis] = x0[moved][axis] + sign * h;
                self.set_coords(&work)?;
                for i in 0..n {
                    self.q[i] = center_q[i]
                        + if screened { sign * h * dq[i] as f64 } else { 0.0 };
                    if !self.q[i].is_finite() {
                        return Err(DftbError::InvalidInput(format!(
                            "response_hessian_into col {col} sign {sign:+}: non-finite q[{i}]={}",
                            self.q[i]
                        )));
                    }
                }
                self.compute_v()?;
                {
                    let gpu = self.ws.gpu();
                    gpu.axpby_dev(
                        self.ws.nblock_k(),
                        1.0,
                        &center_k,
                        (sign * h) as f32,
                        &tangent.dk().values,
                        &force_k,
                    )?;
                    gpu.axpby_dev(
                        self.ws.nblock_hs(),
                        1.0,
                        &center_w,
                        (sign * h) as f32,
                        &tangent.dw().values,
                        &force_w,
                    )?;
                }
                let f = self.contract_forces(Some((force_k.clone(), force_w.clone())))?;
                for j in 0..n {
                    for b in 0..3 {
                        let x = f.forces[j][b];
                        if !x.is_finite() {
                            return Err(DftbError::InvalidInput(format!(
                                "response_hessian_into col {col} sign {sign:+}: non-finite force atom {j} axis {b}"
                            )));
                        }
                        let row = 3 * j + b;
                        let contrib = -sign * x / (2.0 * h);
                        if sign > 0.0 {
                            out[row * n3 + col] = contrib;
                        } else {
                            out[row * n3 + col] += contrib;
                        }
                    }
                }
                self.q.copy_from_slice(&center_q);
                work[moved][axis] = x0[moved][axis];
            }
            eprintln!(
                "[sparse] response col {col}/{ncol}: moved={moved} axis={axis} iters={iters} sumdq={sumdq:.3e}"
            );
        }
        Ok(())
    }

    /// Stage-profiler report (`RUST_DFTB_PROF` gated — no-op when unset).
    pub fn prof_report(&self, ctx: &str) {
        self.ws
            .gpu()
            .prof_report(&format!("SparseDftb {ctx} n={}", self.n_atom));
    }
    /// Restart the stage clock (e.g. before a measured region).
    pub fn prof_reset(&self) {
        self.ws.gpu().prof_reset();
    }

    /// `scc` / `set_coords` restart the stage clock so one call stays one
    /// report. `RUST_DFTB_PROF_ACCUM=1` keeps the sum across a relaxation.
    fn prof_restart_unless_accum(&self) {
        let accum = std::env::var("RUST_DFTB_PROF_ACCUM")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        if !accum {
            self.ws.gpu().prof_reset();
        }
    }

    /// DIAGNOSTIC: inject host K values (structure must be exactly M_K) —
    /// for frozen-input experiments (§15.12 A3). Mutating K invalidates the
    /// accepted `last` state: energy()/forces() refuse until a fresh scc().
    pub fn inject_k_bsr(&mut self, k: &Bsr4Matrix) -> Result<()> {
        let (rp, ci) = self.m_k()?;
        if k.n_atom != self.n_atom || k.row_ptr != rp || k.col_idx != ci {
            return Err(DftbError::InvalidInput(format!(
                "inject_k_bsr: supplied structure (n_atom={} nnz={}) != M_K (n_atom={} nnz={}) — injection must carry the exact CSR",
                k.n_atom, k.col_idx.len(), self.n_atom, ci.len()
            )));
        }
        self.last.n_scc = 0;
        self.last.purify_status = PurifyStatus::Failed;
        self.ws.inject_k_values(&k.values)
    }
    /// DIAGNOSTIC: run the masked TC2 fixed-point iteration on the *current*
    /// device K (no K0 rebuild; the map uses K,S only — no H-dependent
    /// correction). For frozen-input experiments. K mutates → the accepted
    /// `last` state is invalidated; a failed purify also leaves no state.
    pub fn purify_current(&mut self) -> Result<(PurifyStatus, f32, f64, usize)> {
        self.last.n_scc = 0;
        self.last.purify_status = PurifyStatus::Failed;
        self.ws.set_tc2_hiacc(self.cfg.tc2_hiacc.unwrap_or(false));
        self.ws.tc2_purify(self.cfg.tc2_max, self.cfg.tc2_tol, 1)
    }
    /// DIAGNOSTIC (TC2 convergence study): rebuild K0/P0 from the CURRENT
    /// H_scc (identical cold seed every call — Z is reused, H_scc is not
    /// touched) and run one purify in the SELECTED mode (sparse_purifier
    /// "k"|"p"|"trs" — defaults to "k"). Used to A/B purifier variants
    /// (ACC4/8/16/Kahan, McWeeny endgame, stopping rules) on exactly the
    /// same input.
    pub fn purify_cold(
        &mut self,
        max_iter: usize,
        tol: f32,
    ) -> Result<(PurifyStatus, f32, f64, usize)> {
        self.last.n_scc = 0;
        self.last.purify_status = PurifyStatus::Failed;
        let env_flag = |name: &str| {
            std::env::var(name)
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false)
        };
        let use_trs = self
            .cfg
            .purifier_trs
            .unwrap_or_else(|| env_flag("RUST_DFTB_TRS"));
        let use_p = self
            .cfg
            .purifier_p
            .unwrap_or_else(|| env_flag("RUST_DFTB_P_TC2"));
        self.ws.set_tc2_hiacc(self.cfg.tc2_hiacc.unwrap_or(false));
        if use_trs {
            self.ws.purify_hscc_trs(max_iter, tol)
        } else if use_p {
            self.ws.purify_hscc_p(max_iter, tol)
        } else {
            self.ws.compute_k0_from_hscc(0.1)?;
            self.ws.tc2_purify(max_iter, tol, 1)
        }
    }
    /// F64-DIAG + DUMMY-DECOMP (manifest §4.12.2): download the device K
    /// and host S, compute R_I = ‖KSK−K‖_F/‖K‖_F in dense f64 — separates
    /// "the stored state is at the floor" from "the f32 product noise is
    /// being measured". Decomposes ‖KSK−K‖² into physical-lane vs
    /// dummy-lane contributions (R14: padding contamination vs genuine
    /// floor). Returns (r_i_f64, r_i_phys, r_i_dummy, tr_ks_f64).
    /// One-shot diagnostic only — O(n³) host f64, never in a hot path.
    pub fn ri_f64_diag(&mut self) -> Result<(f64, f64, f64, f64)> {
        use nalgebra::DMatrix;
        self.refresh_hs_mirrors()?;
        let n4 = self.n_atom * 4;
        let mut kd = vec![0.0f32; n4 * n4];
        self.ws.k_to_dense_into(&mut kd)?;
        let mut sd = vec![0.0f32; n4 * n4];
        crate::methods::sparse::bsr4::bsr_values_to_dense(
            self.n_atom,
            &self.s_bsr.row_ptr,
            &self.s_bsr.col_idx,
            &self.s_bsr.values,
            &mut sd,
        );
        let k = DMatrix::<f64>::from_fn(n4, n4, |i, j| kd[i * n4 + j] as f64);
        let s = DMatrix::<f64>::from_fn(n4, n4, |i, j| sd[i * n4 + j] as f64);
        let ks = &k * &s;
        let ksk = &ks * &k;
        let r = &ksk - &k;
        let mut num = 0.0f64;
        let mut num_pp = 0.0f64; // physical×physical block
        let mut num_dx = 0.0f64; // any dummy lane involved
        let mut den = 0.0f64;
        for a in 0..n4 {
            let pa = (a % 4) < self.atom_n_orb[a / 4] as usize;
            for b in 0..n4 {
                let pb = (b % 4) < self.atom_n_orb[b / 4] as usize;
                let v = r[(a, b)];
                num += v * v;
                if pa && pb {
                    num_pp += v * v;
                } else {
                    num_dx += v * v;
                }
                den += k[(a, b)] * k[(a, b)];
            }
        }
        let kn = den.sqrt().max(1e-30);
        let tr: f64 = (0..n4).map(|a| ks[(a, a)]).sum();
        Ok((num.sqrt() / kn, num_pp.sqrt() / kn, num_dx.sqrt() / kn, tr))
    }
    /// FF32-POLISH (manifest §4.12.2 r2): `n` float-float McWeeny steps
    /// on the CURRENT device K — all-f32 FMA, ~46-bit intermediates.
    /// Expect ~1e-5 → ~1e-8 per step on a trace-locked state.
    pub fn mcw_ff(&mut self, n: usize) -> Result<()> {
        for _ in 0..n {
            self.ws.mcweeny_ff_step()?;
        }
        // Debug probe (verbose only — it costs a host round-trip): are
        // the float-float LO parts live? ‖lo‖ ~ eps·‖hi‖ (~1e-7 rel);
        // all-zero means the compensation was optimized away.
        if crate::methods::sparse::gpu_sparse::algebra_verbose() {
            let (lq, lt) = self.ws.ff_lo_norms()?;
            eprintln!("[mcw_ff] ff_lo norms: ‖U_lo‖={lt:.3e}  ‖Q_lo‖={lq:.3e}");
        }
        Ok(())
    }
    /// FF32 unit check: ff K·S and ff×f32 (KS)·K products vs host-f64
    /// dense references. Returns (e1_hi, e1_ff, e2_hi, e2_ff).
    pub fn ws_ff_test_ks(&mut self) -> Result<(f64, f64, f64, f64)> {
        self.ws.ff_test_ks()
    }
    /// F64-MCW decisive test + A/B storage split (manifest §4.12.2 round
    /// 2, GPT-5.6): downloads the stored device K once, then runs
    /// `n_steps` McWeeny iterations ENTIRELY in host f64:
    ///   Q = K·S·K,  V = Q·S·K,  K' = 3Q − 2V
    /// reporting (R_I⁶⁴, R_H⁶⁴, Tr(KS)) per step.
    ///   store_f32=false → variant B (all-f64 state): quadratic collapse
    ///     (1e-5→1e-9→1e-14) means f32 precision IS the floor — design a
    ///     minimal mixed-precision polish, not a new map.
    ///   store_f32=true  → variant A (f32 STORAGE, f64 products): K'
    ///     rounded to f32 each step. A stalling ~1e-5 while B collapses
    ///     ⇒ f32 storage is the limiter; both collapsing ⇒ product
    ///     arithmetic was the limiter. Picks the cheapest production form.
    /// R_H⁶⁴ = ‖H·KS − KS·H‖/(2‖H·KS‖) is the subspace-stationarity leg
    /// of the R_I/R_H 2×2 diagnosis — needed for the warm-DM question.
    /// Rows are appended to RUST_DFTB_MCW_F64_HIST (csv) when set.
    /// Diagnostic only: O(n³) host f64, never in a hot path.
    pub fn mcw_f64_diag(&mut self, n_steps: usize, store_f32: bool) -> Result<()> {
        self.refresh_hs_mirrors()?;
        let n4 = self.n_atom * 4;
        let mut kd = vec![0.0f32; n4 * n4];
        self.ws.k_to_dense_into(&mut kd)?;
        let mut sd = vec![0.0f32; n4 * n4];
        crate::methods::sparse::bsr4::bsr_values_to_dense(
            self.n_atom,
            &self.s_bsr.row_ptr,
            &self.s_bsr.col_idx,
            &self.s_bsr.values,
            &mut sd,
        );
        let h_bsr = self.ws.h_scc().to_host(self.ws.gpu())?;
        let mut hd = vec![0.0f32; n4 * n4];
        crate::methods::sparse::bsr4::bsr_values_to_dense(
            self.n_atom,
            &h_bsr.row_ptr,
            &h_bsr.col_idx,
            &h_bsr.values,
            &mut hd,
        );
        let k: Vec<f64> = kd.iter().map(|&x| x as f64).collect();
        let s: Vec<f64> = sd.iter().map(|&x| x as f64).collect();
        let h: Vec<f64> = hd.iter().map(|&x| x as f64).collect();
        let nocc64 = self.nocc as f64;

        let hist_path = std::env::var("RUST_DFTB_MCW_F64_HIST")
            .ok()
            .filter(|p| !p.is_empty());
        if let Some(p) = &hist_path {
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(p)
            {
                let _ = writeln!(
                    f,
                    "# call variant={} n_steps={n_steps} nocc={nocc64}",
                    if store_f32 { "A_f32store" } else { "B_allf64" }
                );
            }
        }
        let hist_rec = |step: isize, r_i: f64, r_h: f64, tr: f64| {
            if let Some(p) = &hist_path {
                use std::io::Write;
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(p)
                {
                    let _ = writeln!(
                        f,
                        "{step},{r_i:.6e},{r_h:.6e},{:.6e}",
                        (tr - nocc64).abs() / nocc64
                    );
                }
            }
        };

        // Report (R_I, R_H, Tr) of a state k; R_I reuses the caller's
        // Q=KSK when Some — returns the reused products so the caller
        // needn't recompute. matmuls: KS, KSK, H·KS, KS·H.
        let eval = |k: &[f64]| -> (f64, f64, f64, Vec<f64>, Vec<f64>) {
            let t = crate::methods::sparse::bsr4::matmul_f64_mt(n4, k, &s);
            let q = crate::methods::sparse::bsr4::matmul_f64_mt(n4, &t, k);
            let ht = crate::methods::sparse::bsr4::matmul_f64_mt(n4, &h, &t);
            let th = crate::methods::sparse::bsr4::matmul_f64_mt(n4, &t, &h);
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            let mut num_h = 0.0f64;
            let mut den_h = 0.0f64;
            for i in 0..n4 * n4 {
                let r = q[i] - k[i];
                num += r * r;
                den += k[i] * k[i];
                let c = ht[i] - th[i];
                num_h += c * c;
                den_h += ht[i] * ht[i];
            }
            let tr: f64 = (0..n4).map(|a| t[a * n4 + a]).sum();
            (
                num.sqrt() / den.sqrt().max(1e-30),
                num_h.sqrt() / (2.0 * den_h.sqrt().max(1e-30)),
                tr,
                t,
                q,
            )
        };

        let mut k = k;
        for step in 0..n_steps {
            let (r_i, r_h, tr, _t, q) = eval(&k);
            eprintln!(
                "[mcw_f64] variant={} step {step}: R_I={r_i:.3e} R_H={r_h:.3e} Tr(KS)={tr:.6}",
                if store_f32 { "A_f32store" } else { "B_allf64" }
            );
            hist_rec(step as isize, r_i, r_h, tr);
            // V = Q·S·K, K' = 3Q − 2V  (2 matmuls)
            let u = crate::methods::sparse::bsr4::matmul_f64_mt(n4, &q, &s);
            let v = crate::methods::sparse::bsr4::matmul_f64_mt(n4, &u, &k);
            let mut kn = vec![0.0f64; n4 * n4];
            for i in 0..n4 * n4 {
                kn[i] = 3.0 * q[i] - 2.0 * v[i];
            }
            if store_f32 {
                for x in kn.iter_mut() {
                    *x = *x as f32 as f64;
                }
            }
            // FF32-POLISH r3: how much of the exact McWeeny update lives
            // OUTSIDE M_K? That's the storage-truncation floor for any
            // M_K-resident K (device ff path can never beat it).
            if step == 0 {
                let (mk_rp, mk_ci) = self.m_k()?;
                let mut in_mk = vec![false; self.n_atom * self.n_atom];
                for i in 0..self.n_atom {
                    for b in mk_rp[i] as usize..mk_rp[i + 1] as usize {
                        in_mk[i * self.n_atom + mk_ci[b] as usize] = true;
                    }
                }
                let mut tail = 0.0f64;
                let mut tot = 0.0f64;
                for i in 0..self.n_atom {
                    for j in 0..self.n_atom {
                        let m = !in_mk[i * self.n_atom + j];
                        for r in 0..4 {
                            for c in 0..4 {
                                let x = kn[(i * 4 + r) * n4 + j * 4 + c];
                                tot += x * x;
                                if m {
                                    tail += x * x;
                                }
                            }
                        }
                    }
                }
                eprintln!(
                    "[mcw_f64]   K' tail OUTSIDE M_K: ‖tail‖/‖K'‖={:.3e}",
                    tail.sqrt() / tot.sqrt().max(1e-30)
                );
            }
            k = kn;
        }
        let (r_i, r_h, tr, _t, _q) = eval(&k);
        eprintln!(
            "[mcw_f64] variant={} FINAL: R_I={r_i:.3e} R_H={r_h:.3e} Tr(KS)={tr:.6}",
            if store_f32 { "A_f32store" } else { "B_allf64" }
        );
        hist_rec(n_steps as isize, r_i, r_h, tr);
        if let Some(p) = &hist_path {
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(p)
            {
                let _ = writeln!(f, "# end");
            }
        }
        Ok(())
    }
    /// Host M_K mask (row_ptr, col_idx) — pairs with `k_bsr` ordering.
    pub fn m_k(&self) -> Result<(Vec<u32>, Vec<u32>)> {
        let g = self.ws.gpu();
        Ok((
            self.ws.k_struct().row_ptr_host(g)?,
            self.ws.k_struct().col_idx_host(g)?,
        ))
    }
    /// Per-geometry update: direct atom-pair→BSR H0/S assembly (no dense
    /// matrices — F2). Fails loud when the frozen topology no longer covers
    /// the geometry (Verlet skin exhausted) — rebuild the engine instead of
    /// silently mutating CSR.
    pub fn set_coords(&mut self, coords: &[[f64; 3]]) -> Result<()> {
        if coords.len() != self.n_atom {
            return Err(DftbError::InvalidInput(format!(
                "set_coords: len {} != n_atom {}",
                coords.len(),
                self.n_atom
            )));
        }
        for (i, c) in coords.iter().enumerate() {
            if !c[0].is_finite() || !c[1].is_finite() || !c[2].is_finite() {
                return Err(DftbError::InvalidInput(format!(
                    "set_coords: non-finite atom {i} {c:?}"
                )));
            }
        }
        // Verlet-skin check: one step may move an atom by at most skin/2
        // from the previous accepted geometry. The pair list stays the one
        // built at construction.
        // S1: the bound is on the EUCLIDEAN per-atom displacement — a
        // diagonal move has |ΔR| = √3·(max component), so checking the max
        // Cartesian component underestimates it by up to √3.
        if !self.full_mask {
            let mut dmax2 = 0.0f64;
            for i in 0..self.n_atom {
                let dx = coords[i][0] - self.coords_build[i][0];
                let dy = coords[i][1] - self.coords_build[i][1];
                let dz = coords[i][2] - self.coords_build[i][2];
                dmax2 = dmax2.max(dx * dx + dy * dy + dz * dz);
            }
            let dmax = dmax2.sqrt();
            if 2.0 * dmax > self.cfg.r_skin_ang {
                return Err(DftbError::InvalidInput(format!(
                    "set_coords: Verlet skin exhausted — max |ΔR|={dmax:.4} Å vs skin/2={:.4} Å. \
                     Topology is frozen at SparseDftb::new; rebuild the engine.",
                    self.cfg.r_skin_ang / 2.0
                )));
            }
        }
        self.coords.copy_from_slice(coords);
        self.prof_restart_unless_accum();
        // Packed (x,y,z,u) FIRST — the tiled n-body γ/γ′ kernels AND the
        // R17 pair kernels (H/S assembly, repulsive) all read xyzu_buf.
        for i in 0..self.n_atom {
            self.xyzu_f32[4 * i] = self.coords[i][0] as f32;
            self.xyzu_f32[4 * i + 1] = self.coords[i][1] as f32;
            self.xyzu_f32[4 * i + 2] = self.coords[i][2] as f32;
            self.xyzu_f32[4 * i + 3] = self.gamma.u(self.species_code[i]) as f32;
        }
        self.ws.gamma_upload_geometry(&self.xyzu_f32)?;
        self.ws.gpu().prof_tick("geom.xyzu");
        if self.cpu_pair {
            // CPU reference path (explicit cfg.cpu_pair /
            // RUST_DFTB_SPARSE_CPU): host f64 assembly + upload.
            // SystemContext is O(n_atom + n_species²) per geometry —
            // cheap vs the O(nnz) assembly, and not storable in self
            // (borrows &'a SkData → self-referential).
            let ctx = SystemContext::from_sk_data(&self.builder.sk, &self.species)?;
            assemble_hs_bsr(
                &ctx,
                &self.coords,
                &self.hs_pairs,
                &self.hs_diag,
                &self.onsite_orb,
                self.hs_taper,
                &mut self.h_bsr.values,
                &mut self.s_bsr.values,
            )?;
            self.ws.gpu().prof_tick("geom.hs");
            self.ws.upload_h0(&self.h_bsr)?;
            self.ws.upload_s(&self.s_bsr)?;
            self.ws.gpu().prof_tick("geom.ul");
            self.e_rep = repulsive_energy_cached(
                &self.coords,
                &self.species_code,
                &self.species_names,
                &self.repulsive,
                self.n_species,
            )?;
        } else {
            // R17 GPU pair path (sparse_hs.cl). Coincident-atom guards
            // mirror the CPU hard errors — the kernels zero such pairs
            // instead: r²==0 in hs_pairs (DirectionCosines), r²<1e-4 Å²
            // in rep_pairs (MIN_NEIGH_DIST in repulsive_energy_cached).
            for p in &self.hs_pairs {
                let (i, j) = (p.i as usize, p.j as usize);
                let dx = self.coords[j][0] - self.coords[i][0];
                let dy = self.coords[j][1] - self.coords[i][1];
                let dz = self.coords[j][2] - self.coords[i][2];
                if dx * dx + dy * dy + dz * dz == 0.0 {
                    return Err(DftbError::InvalidInput(format!(
                        "set_coords: atoms {i} and {j} coincide (M_HS pair) — DirectionCosines undefined"
                    )));
                }
            }
            for &(i, j) in &self.rep_pairs {
                let (i, j) = (i as usize, j as usize);
                let dx = self.coords[j][0] - self.coords[i][0];
                let dy = self.coords[j][1] - self.coords[i][1];
                let dz = self.coords[j][2] - self.coords[i][2];
                if dx * dx + dy * dy + dz * dz < 1e-4 {
                    return Err(DftbError::InvalidInput(format!(
                        "set_coords: atoms {i} and {j} closer than MIN_NEIGH_DIST=0.01 Å (repulsive pair)"
                    )));
                }
            }
            self.ws.assemble_hs_dev()?;
            self.ws.gpu().prof_tick("geom.hs");
            // Residency contract (manifest §F): device h0/s are the source
            // of truth — host mirrors refresh lazily via
            // refresh_hs_mirrors instead of a ~25 MB readback per eval.
            self.hs_mirror_stale = true;
            self.e_rep = self.ws.rep_eval_dev()?;
        }
        self.ws.gpu().prof_tick("geom.rep");
        if !self.e_rep.is_finite() {
            panic!(
                "set_coords: non-finite E_rep={} n_atom={}",
                self.e_rep, self.n_atom
            );
        }
        // One-step margin: the next call is measured from here, not from
        // the geometry at which the pair list was built.
        self.coords_build.copy_from_slice(&self.coords);
        self.z_valid = false;
        // S1 state contract: the stored energy/forces describe the OLD
        // geometry — no accepted state exists for the new one until scc()
        // finalizes. energy()/forces() gate on last.n_scc.
        self.last.n_scc = 0;
        self.last.purify_status = PurifyStatus::Failed;
        // Geometry changes the fixed-point map only smoothly; keep the DIIS
        // subspace (reset_iter_only) — warm-started FD/relax columns converge
        // in a few iters instead of re-fighting the unstable sloshing mode.
        if let Some(m) = &mut self.mixer {
            m.reset_iter_only();
        }
        Ok(())
    }

    /// Warm-start charges (Hessian ±h columns). Length must match n_atom.
    pub fn set_q(&mut self, q: &[f64]) -> Result<()> {
        if q.len() != self.n_atom {
            return Err(DftbError::InvalidInput(format!(
                "set_q: len {} != n_atom {}",
                q.len(),
                self.n_atom
            )));
        }
        for (i, &qi) in q.iter().enumerate() {
            if !qi.is_finite() {
                return Err(DftbError::InvalidInput(format!(
                    "set_q: non-finite q[{i}]={qi}"
                )));
            }
        }
        self.q.copy_from_slice(q);
        // S1 state contract: `last` was accepted for the previous q_in.
        self.last.n_scc = 0;
        self.last.purify_status = PurifyStatus::Failed;
        if let Some(m) = &mut self.mixer {
            m.reset_iter_only();
        } // same map, new point
        Ok(())
    }

    /// V = γ·Δq via the tiled n-body GPU kernel (sparse_gamma.cl) — f32
    /// gather over staged __local tiles, no dense γ matrix. `cpu_pair`
    /// runs the f64 host reference `GammaTable::gamma` (gamma_full).
    fn compute_v(&mut self) -> Result<()> {
        if self.cpu_pair {
            // CPU reference: V_i = Σ_j γ(r_ij, s_i, s_j)·Δq_j, r in Bohr;
            // j==i gives γ(0,u,u)=u.
            for i in 0..self.n_atom {
                let si = self.species_code[i];
                let mut v = 0.0f64;
                for j in 0..self.n_atom {
                    let dx = self.coords[i][0] - self.coords[j][0];
                    let dy = self.coords[i][1] - self.coords[j][1];
                    let dz = self.coords[i][2] - self.coords[j][2];
                    let r = (dx * dx + dy * dy + dz * dz).sqrt() * ANG2BOHR;
                    v += self.gamma.gamma(r, si, self.species_code[j]) * (self.q[j] - self.q0[j]);
                }
                self.v[i] = v;
                self.v_f32[i] = v as f32;
            }
            return Ok(());
        }
        for i in 0..self.n_atom {
            self.dq_f32[i] = (self.q[i] - self.q0[i]) as f32;
        }
        // Kernel writes v_buf on device; readback feeds v_f32 (Hscc upload)
        // and v (f64: E_scc dot + force v_shift).
        self.ws.gamma_v(&self.dq_f32, &mut self.v_f32)?;
        for i in 0..self.n_atom {
            self.v[i] = self.v_f32[i] as f64;
        }
        Ok(())
    }

    /// Self-consistent charges. Warm-starts from the previous `q`. Z is
    /// computed (or NS-corrected) once per geometry; H_scc is built on the
    /// device from V[N]; K and charges return to host only as scalars + q.
    ///
    /// S1 state contract: a FAILED solve leaves no usable accepted state —
    /// `store_energy` writes intermediate `last` values inside the loop, so
    /// any Err path invalidates `last` (energy()/forces() then refuse to
    /// serve a non-converged or mixed-provenance state).
    pub fn scc(&mut self, max_iter: usize, rms_tol: f64) -> Result<SparseDftbScc> {
        let r = self.scc_inner(max_iter, rms_tol);
        match r {
            Ok(info) => {
                self.ws.commit_k_history()?;
                Ok(info)
            }
            Err(e) => {
                self.last.n_scc = 0;
                self.last.purify_status = PurifyStatus::Failed;
                Err(e)
            }
        }
    }

    /// Select the geometry-step recipe. The first `scc` of a run is always
    /// cold: there is no previous kernel.
    pub fn set_geom_step(&mut self, step: GeomStep) {
        self.geom_step = step;
    }

    pub fn geom_outcome(&self) -> GeomOutcome {
        self.geom_outcome
    }

    /// Next `scc` rebuilds K from K0 even if a projector is stored.
    /// The cold reference engine uses this so it does not take the warm path.
    pub fn forget_projector(&mut self) {
        self.k_warm = false;
    }

    fn scc_inner(&mut self, max_iter: usize, rms_tol: f64) -> Result<SparseDftbScc> {
        let cap = max_iter.min(self.cfg.max_scc).min(SCC_MAX);
        self.prof_restart_unless_accum();
        let env_flag = |name: &str| {
            std::env::var(name)
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false)
        };
        let use_trs = self
            .cfg
            .purifier_trs
            .unwrap_or_else(|| env_flag("RUST_DFTB_TRS"));
        let use_p = self
            .cfg
            .purifier_p
            .unwrap_or_else(|| env_flag("RUST_DFTB_P_TC2"));
        let warm_k_tc2 = env_flag("RUST_DFTB_WARM_K");
        // Captured before NS sets z_valid. A geometry change with a stored
        // projector takes the short DMM update, not a fresh TC2.
        let geom_moved = !self.z_valid;
        self.geom_outcome = GeomOutcome::Cold;
        if geom_moved {
            // A few Newton updates of Z. The cold path keeps ns_max (50).
            // Four was not enough once a carbon particle had moved: R_Z was
            // still 1.6e-4. Eight stays a geometry-step budget.
            let warm_step = self.z_warm && self.k_warm && !use_trs && !use_p;
            let (ns_max, ns_tol) = if warm_step {
                (8usize, 1e-4)
            } else {
                (self.cfg.ns_max, self.cfg.ns_tol)
            };
            let (rz, z_iters) = self.ws.compute_z(ns_max, ns_tol, 5, self.z_warm)?;
            eprintln!("  [SparseDftb] NS (once per geometry, warm={}): {z_iters} iters, R_Z={rz:.3e} (device ||I−T||_F/√N)", self.z_warm);
            self.z_valid = true;
            self.z_warm = true;
            if warm_step {
                self.ws.gpu().prof_tick("ns");
                match self.geom_step {
                    GeomStep::LegacyDmm => return self.scc_warm_geometry(rms_tol),
                    step => {
                        if let Some(info) = self.try_geom_step(step)? {
                            return Ok(info);
                        }
                        self.geom_outcome = GeomOutcome::Restart;
                        self.ws.mark_k_stale();
                        eprintln!("  [geom] RESTART cold TC2 — certificate rejected the warm kernel");
                    }
                }
            }
        }
        self.ws.gpu().prof_tick("ns");
        let mix = self.cfg.mix;
        let mut rms_prev = f64::INFINITY;
        let mut n_rescue = 0usize;
        let mut last_info = SparseDftbScc {
            n_iters: 0,
            rms: f64::INFINITY,
            r_scc: 0.0,
            tr_ks: 0.0,
            r_i: 0.0,
            r_h: f32::NAN,
            purify_status: PurifyStatus::Failed,
        };
        for it in 0..cap {
            self.compute_v()?;
            self.ws.gpu().prof_tick("scc.v");
            self.ws.build_hscc_from_v(&self.v_f32)?;
            self.ws.gpu().prof_tick("scc.hscc");
            // Warm-K TC2 is opt-in and refuted as a geometry update (the
            // masked fixed point is repelling). Kept for the study flag.
            // A geometry change with a stored K does not reach this loop.
            let warm = warm_k_tc2 && self.k_warm && !use_trs && !use_p;
            self.ws.set_tc2_hiacc(self.cfg.tc2_hiacc.unwrap_or(false));
            let r = if warm {
                self.ws.purify_hscc_warm(self.cfg.tc2_max, self.cfg.tc2_tol)
            } else if use_trs {
                self.ws.purify_hscc_trs(self.cfg.tc2_max, self.cfg.tc2_tol)
            } else if use_p {
                self.ws.purify_hscc_p(self.cfg.tc2_max, self.cfg.tc2_tol)
            } else {
                self.ws.purify_hscc(self.cfg.tc2_max, self.cfg.tc2_tol)
            };
            let (pstat, r_i, tr, tc2_iters) = r?;
            if pstat != PurifyStatus::Failed {
                self.k_warm = true; // device K is a usable warm-start seed
            }
            self.ws.gpu().prof_tick("scc.purify");
            if pstat == PurifyStatus::NumericalFloor
                && !self.cfg.accept_numerical_floor.unwrap_or(true)
            {
                return Err(DftbError::InvalidInput(format!(
                    "SparseDftb SCC iter {it}: TC2 reached NumericalFloor (R_I={r_i:e} > tol={}) — energies/forces NOT validated; accept_numerical_floor=false", self.cfg.tc2_tol
                )));
            }
            let tol_tr = tc2_trace_tol(self.nocc as f64);
            if (tr - self.nocc as f64).abs() > tol_tr {
                return Err(DftbError::InvalidInput(format!(
                    "SparseDftb SCC iter {it}: Tr(KS)={tr} far from Nocc={} (tol={tol_tr})",
                    self.nocc
                )));
            }
            let q_new = self.mulliken_checked(tr, it)?;
            self.ws.gpu().prof_tick("scc.mull");
            let mut rms = 0.0f64;
            let mut max_dq = 0.0f64;
            for a in 0..self.n_atom {
                let d = q_new[a] - self.q[a];
                rms += d * d;
                max_dq = max_dq.max(d.abs());
            }
            rms = (rms / self.n_atom as f64).sqrt();
            if !rms.is_finite() || !max_dq.is_finite() {
                return Err(DftbError::InvalidInput(format!(
                    "SparseDftb SCC iter {it}: non-finite residual rms={rms} max|dq|={max_dq} — no rescue for NaN/Inf"
                )));
            }
            // Energy of the CURRENT state (q_in, K(q_in), V(q_in)) — consistent.
            // PR4 (manifest §15.9): E is diagnostic-only — SCC convergence
            // runs on charge residuals, so the Tr(K·H0) reduction + host
            // sync is computed only on the converged iteration (needed by
            // finalize_scc → last) or in verbose mode, not every iter.
            if rms < rms_tol || crate::methods::sparse::gpu_sparse::algebra_verbose() {
                self.store_energy(tr, r_i, it + 1, tc2_iters, rms, f32::NAN, pstat)?;
            }
            if crate::methods::sparse::gpu_sparse::algebra_verbose() {
                eprintln!(
                    "  [SparseDftb SCC] iter {it:3}  rms={rms:.3e}  max|dq|={max_dq:.3e}  E_el={:.8}  E_tot={:.8}  r_I={r_i:.3e}  Tr(KS)={tr:.6}",
                    self.last.e_el, self.last.e_tot
                );
            }
            last_info = SparseDftbScc {
                n_iters: it + 1,
                rms,
                r_scc: rms,
                tr_ks: tr as f32,
                r_i,
                r_h: f32::NAN,
                purify_status: pstat,
            };
            if rms < rms_tol {
                return self.finalize_scc(&q_new, last_info);
            }
            // CLOSED-LOOP RESCUE (GPT-5.6 item 1): DIIS residuals are not
            // monotone — one measured explosion means the last mixer
            // proposal left the basin, NOT that no fixed point exists.
            // Roll back to the last accepted input, drop the suspect DIIS
            // history, retry with a damped linear step; fail only after
            // repeated rescue failure.
            if it > 2 && rms > rms_prev * 2.0 && rms > 1e-2 {
                n_rescue += 1;
                if n_rescue > MAX_SCC_RESCUES {
                    return Err(DftbError::InvalidInput(format!(
                        "SparseDftb SCC diverging at iter {it}: rms={rms:.3e} (prev {rms_prev:.3e}) after {n_rescue} rescues"
                    )));
                }
                eprintln!(
                    "  [SparseDftb SCC] iter {it}: rms {rms:.3e} >> accepted {rms_prev:.3e} — rescue {n_rescue}/{MAX_SCC_RESCUES}: restore last q, reset mixer, damped retry"
                );
                self.q.copy_from_slice(&self.q_snap);
                if let Some(m) = &mut self.mixer {
                    m.reset();
                }
                for a in 0..self.n_atom {
                    self.q[a] += mix * self.res_snap[a];
                }
                continue; // rms_prev keeps the last accepted level
            }
            // Snapshot the accepted (q_in, residual) BEFORE the mixer
            // overwrites q — rescue restores this point.
            for a in 0..self.n_atom {
                self.q_res[a] = q_new[a] - self.q[a];
            }
            self.q_snap.copy_from_slice(&self.q);
            self.res_snap.copy_from_slice(&self.q_res);
            if let Some(m) = &mut self.mixer {
                m.mix(&mut self.q, &q_new, &self.q_res);
            } else {
                for a in 0..self.n_atom {
                    self.q[a] = (1.0 - mix) * self.q[a] + mix * q_new[a];
                }
            }
            self.ws.gpu().prof_tick("scc.mix");
            rms_prev = rms;
        }
        Err(DftbError::InvalidInput(format!(
            "SparseDftb SCC did not converge in {cap} iters, last rms={:.3e} E_tot={:.8}",
            last_info.rms, self.last.e_tot
        )))
    }

    fn rh_gate() -> f64 {
        std::env::var("RUST_DFTB_SCC_RHGATE")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(5e-4)
    }

    /// Full Tr / R_I / R_H after every commutator and after McWeeny, plus the
    /// log lines. Default off. Those calls do not change the bold update.
    fn geom_diag() -> bool {
        match std::env::var("RUST_DFTB_GEOM_CERT") {
            Ok(v) => !v.is_empty() && v != "0",
            Err(_) => false,
        }
    }

    /// Extrapolations between single R_H samples. 0 never samples.
    /// Default 8. The first extrapolant is always sampled.
    fn geom_rh_every() -> u32 {
        std::env::var("RUST_DFTB_GEOM_RH_EVERY")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8)
    }

    /// Drop `2K₁−K₀` when its R_H exceeds this. A correct truncated projector
    /// sits near a few 10⁻³; a reversed FIRE step was measured at 0.04–0.06.
    fn geom_rh_max() -> f64 {
        std::env::var("RUST_DFTB_GEOM_RH_MAX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1e-2)
    }

    fn geom_pass(c: &GeomCert) -> bool {
        c.tau < 0.02 && c.r_h < Self::rh_gate()
    }

    fn geom_log(&self, tag: &str, what: &str, c: &GeomCert, extra: &str) {
        eprintln!(
            "  [geom {tag}] {what}  Tr={:.6} τ={:.4e} R_H={:.3e} R_I={:.3e} hist={} {extra}",
            c.tr,
            c.tau,
            c.r_h,
            c.r_i,
            self.ws.n_k_hist()
        );
    }

    fn prepare_hscc(&mut self) -> Result<()> {
        self.compute_v()?;
        self.ws.build_hscc_from_v(&self.v_f32)?;
        self.ws.refresh_b_zh()?;
        Ok(())
    }

    fn geom_cert(&mut self) -> Result<GeomCert> {
        let (r_i, tr) = self.ws.measure_projector_state()?;
        let r_h = self.ws.rh_stationarity()?;
        if !tr.is_finite() || !r_h.is_finite() || !r_i.is_finite() {
            return Err(DftbError::InvalidInput(format!(
                "geom certificate non-finite: Tr={tr} R_H={r_h} R_I={r_i}"
            )));
        }
        self.ws.gpu().prof_tick("cert");
        Ok(GeomCert {
            tr,
            tau: (tr - self.nocc as f64).abs(),
            r_h,
            r_i,
        })
    }

    /// One McWeeny, kept only when it does not increase τ or R_H.
    fn checkpointed_mcweeny(&mut self, before: GeomCert) -> Result<GeomCert> {
        self.ws.checkpoint_k()?;
        self.ws.mcweeny_polish_planned(1)?;
        let c = self.geom_cert()?;
        if c.tau > before.tau || c.r_h > before.r_h {
            self.ws.restore_k()?;
            eprintln!(
                "  [geom] McWeeny worsened the certificate (τ {:.4e}→{:.4e}, R_H {:.3e}→{:.3e}) — restored",
                before.tau, c.tau, before.r_h, c.r_h
            );
            return Ok(before);
        }
        Ok(c)
    }

    /// At most four commutator steps. A step that moves the raw trace by
    /// ≥ 0.02 or increases R_H is restored and η is halved. η starts at 1
    /// and is the dimensionless scale (`dmm_descend` divides by Δε).
    fn trust_dmm(&mut self, tag: &str) -> Result<(Option<GeomCert>, usize, usize)> {
        let (emin, emax) = self.ws.spectral_bounds()?;
        let mut eta = 1.0f32;
        let mut before = self.geom_cert()?;
        self.geom_log(tag, "trust-seed", &before, &format!("η={eta:.3}"));
        let mut accepted: Option<GeomCert> = None;
        let mut n_dmm = 0usize;
        for _ in 0..4 {
            self.ws.checkpoint_k()?;
            self.ws.dmm_descend(emin, emax, 1, eta, 0)?;
            n_dmm += 1;
            let c = self.geom_cert()?;
            self.geom_log(tag, "trust-step", &c, &format!("η={eta:.3}"));
            if c.tau >= 0.02 || c.r_h > before.r_h {
                self.ws.restore_k()?;
                eta *= 0.5;
                eprintln!("  [geom {tag}] reject step  η→{eta:.4}");
                if eta < 1.0 / 16.0 {
                    return Ok((None, n_dmm, 0));
                }
            } else {
                accepted = Some(c);
                before = c;
                eta = (eta * 2.0).min(4.0);
            }
        }
        let Some(c) = accepted else {
            return Ok((None, n_dmm, 0));
        };
        if !Self::geom_pass(&c) {
            eprintln!(
                "  [geom {tag}] trust improved the step but R_H={:.3e} is still above the gate {:.3e}",
                c.r_h,
                Self::rh_gate()
            );
            return Ok((None, n_dmm, 0));
        }
        let c2 = self.checkpointed_mcweeny(c)?;
        if Self::geom_pass(&c2) {
            Ok((Some(c2), n_dmm, 1))
        } else {
            Ok((None, n_dmm, 1))
        }
    }

    /// One geometry step of V1–V4. `None` means the certificate failed and
    /// the caller must run cold TC2. Does not rescale K.
    fn try_geom_step(&mut self, step: GeomStep) -> Result<Option<SparseDftbScc>> {
        if matches!(step, GeomStep::BoldXtr | GeomStep::BoldDmm | GeomStep::BoldXtrDmm) {
            return Ok(Some(self.bold_geom(step)?));
        }
        self.prepare_hscc()?;
        let tag = match step {
            GeomStep::XtrMcWeeny => "V1",
            GeomStep::Xtr => "V2",
            GeomStep::TrustDmm => "V3",
            GeomStep::XtrThenTrust => "V4",
            GeomStep::BoldXtr | GeomStep::BoldDmm | GeomStep::BoldXtrDmm => unreachable!(),
            GeomStep::LegacyDmm => {
                return Err(DftbError::InvalidInput(
                    "try_geom_step called on LegacyDmm".into(),
                ));
            }
        };
        let extrapolated = match step {
            GeomStep::XtrMcWeeny | GeomStep::Xtr | GeomStep::XtrThenTrust => {
                self.ws.extrapolate_k_hist()?
            }
            GeomStep::TrustDmm | GeomStep::LegacyDmm | GeomStep::BoldXtr | GeomStep::BoldDmm | GeomStep::BoldXtrDmm => false,
        };
        let (cert, n_dmm, n_mcw) = match step {
            GeomStep::Xtr => {
                let c = self.geom_cert()?;
                self.geom_log(tag, if extrapolated { "xtr" } else { "K1" }, &c, "no McWeeny");
                if Self::geom_pass(&c) {
                    (Some(c), 0, 0)
                } else {
                    (None, 0, 0)
                }
            }
            GeomStep::XtrMcWeeny => {
                self.ws.mcweeny_polish_planned(1)?;
                let c = self.geom_cert()?;
                self.geom_log(
                    tag,
                    if extrapolated { "xtr+McW" } else { "K1+McW" },
                    &c,
                    "",
                );
                if Self::geom_pass(&c) {
                    (Some(c), 0, 1)
                } else {
                    (None, 0, 1)
                }
            }
            GeomStep::TrustDmm => self.trust_dmm(tag)?,
            GeomStep::XtrThenTrust => {
                let c = self.geom_cert()?;
                self.geom_log(tag, if extrapolated { "xtr" } else { "K1" }, &c, "");
                if Self::geom_pass(&c) {
                    let c2 = self.checkpointed_mcweeny(c)?;
                    if Self::geom_pass(&c2) {
                        (Some(c2), 0, 1)
                    } else {
                        (None, 0, 1)
                    }
                } else {
                    self.ws.load_k_hist1()?;
                    eprintln!("  [geom V4] predictor rejected — trust region from K₁");
                    self.trust_dmm(tag)?
                }
            }
            GeomStep::LegacyDmm | GeomStep::BoldXtr | GeomStep::BoldDmm | GeomStep::BoldXtrDmm => (None, 0, 0),
        };
        match cert {
            Some(c) => Ok(Some(self.accept_geom(tag, c, n_dmm, n_mcw)?)),
            None => Ok(None),
        }
    }

    fn accept_geom(
        &mut self,
        tag: &str,
        c: GeomCert,
        n_dmm: usize,
        n_mcw: usize,
    ) -> Result<SparseDftbScc> {
        let q_new = self.mulliken_checked(c.tr, 0)?;
        let mut rms = 0.0;
        for a in 0..self.n_atom {
            let d = q_new[a] - self.q[a];
            rms += d * d;
        }
        rms = (rms / self.n_atom as f64).sqrt();
        self.k_warm = true;
        self.geom_outcome = GeomOutcome::Accept;
        // Energy at q_in, the charges that built H. Mulliken q is carried
        // afterwards for the next geometry.
        self.store_energy(
            c.tr,
            c.r_i,
            1,
            n_dmm,
            rms,
            c.r_h as f32,
            PurifyStatus::Converged,
        )?;
        let info = SparseDftbScc {
            n_iters: 1,
            rms,
            r_scc: rms,
            tr_ks: c.tr as f32,
            r_i: c.r_i,
            r_h: c.r_h as f32,
            purify_status: PurifyStatus::Converged,
        };
        let info = self.finalize_scc(&q_new, info)?;
        self.q.copy_from_slice(&q_new);
        eprintln!(
            "  [geom {tag}] ACCEPT  dmm={n_dmm} mcw={n_mcw} rms={rms:.3e} Tr={:.6} R_H={:.3e}",
            c.tr, c.r_h
        );
        Ok(info)
    }

    /// Tr(KS) only. Mulliken reads the same K·S. No R_H, no R_I.
    fn geom_trace(&mut self) -> Result<GeomCert> {
        let tr = self.ws.trace_of_ks()?;
        if !tr.is_finite() {
            return Err(DftbError::InvalidInput(format!(
                "geom trace non-finite: Tr={tr}"
            )));
        }
        self.ws.gpu().prof_tick("tr");
        Ok(GeomCert {
            tr,
            tau: (tr - self.nocc as f64).abs(),
            r_h: f64::NAN,
            r_i: f32::NAN,
        })
    }

    /// Apply `K ← 2K₁−K₀` when two kernels exist. Sample R_H of that
    /// predictor on the first extrapolant and then every `geom_rh_every`
    /// extrapolations — one product, not a before/after pair. A sample
    /// above the ceiling restores K₁ and arms the next extrapolant.
    fn extrapolate_sampled(&mut self) -> Result<()> {
        if !self.ws.extrapolate_k_hist()? {
            return Ok(());
        }
        let every = Self::geom_rh_every();
        self.geom_since_rh = self.geom_since_rh.saturating_add(1);
        let due = every > 0
            && (!self.geom_rh_seen || self.geom_force_rh || self.geom_since_rh >= every);
        if !due {
            return Ok(());
        }
        self.geom_rh_seen = true;
        self.geom_since_rh = 0;
        self.geom_force_rh = false;
        let r_h = self.ws.rh_stationarity()?;
        self.ws.gpu().prof_tick("cert");
        if !r_h.is_finite() {
            return Err(DftbError::InvalidInput(format!(
                "extrapolant R_H non-finite: {r_h}"
            )));
        }
        let max = Self::geom_rh_max();
        if r_h > max {
            self.ws.load_k_hist1()?;
            self.geom_force_rh = true;
            eprintln!(
                "  [geom B3] extrapolation R_H={r_h:.3e} > {max:.3e} — staying on K₁"
            );
        }
        Ok(())
    }

    /// A 0.1 Å geometry step that keeps the kernel. Two products-worth of
    /// rotation at most, then one McWeeny to pull occupations back. No
    /// reject, no trace rescaling, no cold restart. `η = 8` is the
    /// coefficient in `K ← K − (η/Δε) G`.
    ///
    /// Production (`RUST_DFTB_GEOM_CERT` unset) measures Tr(KS) once at the
    /// end and samples the extrapolant's R_H every few steps. The per-step
    /// certificates are the diagnostic gate.
    fn bold_geom(&mut self, step: GeomStep) -> Result<SparseDftbScc> {
        self.prepare_hscc()?;
        self.ws.gpu().prof_tick("hscc");
        let (emin, emax) = self.ws.spectral_bounds()?;
        let diag = Self::geom_diag();
        let (tag, n_dmm) = match step {
            GeomStep::BoldXtr => {
                let x = self.ws.extrapolate_k_hist()?;
                if diag {
                    let raw = self.geom_cert()?;
                    self.geom_log("B1", if x { "xtr raw" } else { "K1 raw" }, &raw, "");
                }
                ("B1", 0)
            }
            GeomStep::BoldDmm => {
                if diag {
                    let raw = self.geom_cert()?;
                    self.geom_log("B2", "K1 raw", &raw, "");
                }
                for i in 0..2 {
                    self.ws.dmm_descend(emin, emax, 1, 8.0, 0)?;
                    if diag {
                        let c = self.geom_cert()?;
                        self.geom_log("B2", "dmm", &c, &format!("step {i} η=8"));
                    }
                }
                ("B2", 2)
            }
            GeomStep::BoldXtrDmm => {
                if diag {
                    let raw = self.geom_cert()?;
                    self.geom_log("B3", "K1 raw", &raw, "");
                    if self.ws.extrapolate_k_hist()? {
                        let xp = self.geom_cert()?;
                        self.geom_log("B3", "xtr raw", &xp, "");
                        // A reversed FIRE step makes 2K₁−K₀ point the wrong way.
                        // Keep K₁. Still a warm step, not a cold solve.
                        if xp.r_h > raw.r_h {
                            self.ws.load_k_hist1()?;
                            eprintln!("  [geom B3] extrapolation raised R_H — staying on K₁");
                        }
                    }
                } else {
                    self.extrapolate_sampled()?;
                }
                for i in 0..2 {
                    self.ws.dmm_descend(emin, emax, 1, 8.0, 0)?;
                    if diag {
                        let c = self.geom_cert()?;
                        self.geom_log("B3", "dmm", &c, &format!("step {i} η=8"));
                    }
                }
                ("B3", 2)
            }
            _ => {
                return Err(DftbError::InvalidInput(
                    "bold_geom called on a certified variant".into(),
                ));
            }
        };
        self.ws.mcweeny_polish_planned(1)?;
        let c = if diag {
            let c = self.geom_cert()?;
            self.geom_log(tag, "McW", &c, "");
            c
        } else {
            self.geom_trace()?
        };
        if !c.tr.is_finite() || (diag && !c.r_h.is_finite()) {
            return Err(DftbError::InvalidInput(format!(
                "{tag}: non-finite after McWeeny Tr={} R_H={}",
                c.tr, c.r_h
            )));
        }
        self.accept_geom_keep(tag, c, n_dmm, 1)
    }

    /// Same bookkeeping as `accept_geom`, without the R_H gate. The gate
    /// was turning a 0.02 Å step into a cold solve.
    fn accept_geom_keep(
        &mut self,
        tag: &str,
        c: GeomCert,
        n_dmm: usize,
        n_mcw: usize,
    ) -> Result<SparseDftbScc> {
        let q_new = self.mulliken_checked(c.tr, 0)?;
        self.ws.gpu().prof_tick("mull");
        let mut rms = 0.0;
        for a in 0..self.n_atom {
            let d = q_new[a] - self.q[a];
            rms += d * d;
        }
        rms = (rms / self.n_atom as f64).sqrt();
        self.k_warm = true;
        self.geom_outcome = GeomOutcome::Accept;
        self.store_energy(
            c.tr,
            c.r_i,
            1,
            n_dmm,
            rms,
            c.r_h as f32,
            PurifyStatus::Converged,
        )?;
        // One damped charge step. α = 1 rewrites H from a Mulliken
        // distribution the kernel was not self-consistent with, and on a
        // truncated mask that residual runs away. α = 0.2 tracks the
        // charge without feeding the slosh.
        for a in 0..self.n_atom {
            self.q[a] += 0.2 * (q_new[a] - self.q[a]);
        }
        if c.r_h.is_finite() {
            eprintln!(
                "  [geom {tag}] KEEP  dmm={n_dmm} mcw={n_mcw} rms={rms:.3e} Tr={:.6} τ={:.4e} R_H={:.3e}",
                c.tr, c.tau, c.r_h
            );
        } else {
            eprintln!(
                "  [geom {tag}] KEEP  dmm={n_dmm} mcw={n_mcw} rms={rms:.3e} Tr={:.6} τ={:.4e}",
                c.tr, c.tau
            );
        }
        Ok(SparseDftbScc {
            n_iters: 1,
            rms,
            r_scc: rms,
            tr_ks: c.tr as f32,
            r_i: c.r_i,
            r_h: c.r_h as f32,
            purify_status: PurifyStatus::Converged,
        })
    }

    /// Geometry step that already holds a projector. One short Newton update
    /// of Z was done by the caller. Then commutator steps at the incoming
    /// charges, the electron count restored, and a damped charge mix.
    /// Replacing `q` by the raw Mulliken output each geometry (α = 1) sloshed
    /// on R10: the residual grew ~4× per step until one commutator created
    /// several electrons. Does not fall back to TC2.
    fn scc_warm_geometry(&mut self, rms_tol: f64) -> Result<SparseDftbScc> {
        const N_DMM: usize = 4;
        // eta_scale = 8 is the single-displacement column recipe. Chained
        // across a relaxation it makes η ≈ 1.7 on this spectrum, and each
        // block then creates ~0.5 e⁻. Scaling them back moves E_band by
        // ~0.3 Ha, so the reported energy climbs while the nuclei follow
        // the force. Cap the step at half a Lipschitz step.
        const ETA_CAP: f32 = 0.5;
        const MAX_MIX: usize = 3;
        // Qualitative charge agreement for a geometry step. Tighter than a
        // slosh, looser than a cold SCF.
        const RMS_OK: f64 = 1e-3;
        let (emin, emax) = self.ws.spectral_bounds()?;
        let width = (emax - emin).max(1e-6);
        let eta = ETA_CAP * width;
        let nocc = self.nocc as f64;
        let t0 = std::time::Instant::now();
        eprintln!(
            "  [SparseDftb] warm DMM bounds emin={emin:.4} emax={emax:.4} η={ETA_CAP:.2} (scale {eta:.3})"
        );
        let mut tr = 0.0f64;
        let mut tr_raw = 0.0f64;
        let mut rms = f64::MAX;
        let mut q_new = vec![0.0; self.n_atom];
        let mut n_mix = 0usize;
        for it in 0..MAX_MIX {
            self.compute_v()?;
            self.ws.build_hscc_from_v(&self.v_f32)?;
            self.ws.refresh_b_zh()?;
            let n_step = if it == 0 { N_DMM } else { 2 };
            self.ws.dmm_descend(emin, emax, n_step, eta, 0)?;
            tr_raw = self.ws.trace_of_ks()?;
            tr = self.ws.restore_trace()?;
            q_new = self.mulliken_checked(tr, it)?;
            rms = 0.0;
            for a in 0..self.n_atom {
                let d = q_new[a] - self.q[a];
                self.q_res[a] = d;
                rms += d * d;
            }
            rms = (rms / self.n_atom as f64).sqrt();
            n_mix = it + 1;
            if !rms.is_finite() {
                return Err(DftbError::InvalidInput(format!(
                    "warm DMM mix {it}: non-finite charge rms={rms}"
                )));
            }
            if rms < RMS_OK || rms < rms_tol {
                self.q.copy_from_slice(&q_new);
                break;
            }
            if it + 1 == MAX_MIX {
                if rms > 2e-2 {
                    return Err(DftbError::InvalidInput(format!(
                        "warm DMM: charge rms={rms:.3e} after {MAX_MIX} mixes (Tr {tr_raw:.4}→{tr:.4}, Nocc={nocc}) — density is not following the charges"
                    )));
                }
                // Still a fraction of an electron off. Take the damped step
                // and let the next geometry continue; do not replace q outright.
            }
            if let Some(m) = &mut self.mixer {
                m.mix(&mut self.q, &q_new, &self.q_res);
            } else {
                for a in 0..self.n_atom {
                    self.q[a] += 0.5 * self.q_res[a];
                }
            }
        }
        self.k_warm = true;
        self.store_energy(tr, 0.0, n_mix, N_DMM, rms, f32::NAN, PurifyStatus::Converged)?;
        let info = SparseDftbScc {
            n_iters: n_mix,
            rms,
            r_scc: rms,
            tr_ks: tr as f32,
            r_i: 0.0,
            r_h: f32::NAN,
            purify_status: PurifyStatus::Converged,
        };
        let info = self.finalize_scc(&q_new, info)?;
        eprintln!(
            "  [SparseDftb] warm DMM: {n_mix} mixes  rms={:.3e} (asked {rms_tol:.1e})  Tr {tr_raw:.6}→{tr:.6} (Nocc={nocc})  R_H={:.3e}  {:.1} ms",
            info.rms,
            info.r_h,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(info)
    }

    /// Stationary finalization (F4): the reported state is
    /// `(q_in, K(q_in), H_scc(q_in), V(q_in))` — every stored quantity is
    /// self-consistent with the SAME q_in. `r_scc` is the in/out gap
    /// rms(q_out−q_in) of that state; `r_h` is the sparse Hamiltonian
    /// residual ‖HKS−SKH‖ via one extra SpGEMM (R11).
    fn finalize_scc(&mut self, q_out: &[f64], mut info: SparseDftbScc) -> Result<SparseDftbScc> {
        // State = q_in (self.q) — K, H_scc, V all built from it this iter.
        let r_h = self.ws.rh_stationarity()?;
        self.ws.gpu().prof_tick("scc.fin");
        // Stationarity gate — R_H measures whether K is the occupied
        // projector of H_scc, not merely idempotent. A wrong-subspace
        // state still shows r_scc=0 and small r_I (measured: WARM_K
        // gives R_H=1.4e-2, E_tot off 0.13 Ha). Fail loud —
        // `RUST_DFTB_SCC_RHGATE` overrides, =0 disables (study only).
        let scc_rh_gate = std::env::var("RUST_DFTB_SCC_RHGATE")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(5e-4);
        if scc_rh_gate > 0.0 && r_h > scc_rh_gate {
            return Err(DftbError::InvalidInput(format!(
                "SparseDftb SCC converged (r_scc={:.3e}) but R_H={r_h:e} > gate={scc_rh_gate:e} — K is idempotent yet NOT the occupied projector of H_scc (wrong subspace). Energies/forces from this state are not valid; see manifest §4.12.1.",
                info.rms
            )));
        }
        if self.dense_diag {
            self.materialize_dense_diag()?;
        }
        info.r_scc = info.rms; // rms(q_out − q_in) of the final state
        info.r_h = r_h as f32;
        self.last.r_h = r_h as f32;
        self.last.q = self.q.clone();
        eprintln!(
            "  [SparseDftb] converged  r_scc={:.3e}  Tr(KS)={:.6}  r_I={:.3e}  R_H={:.3e}  E_band={:.6}  E_scc={:.6}  E_rep={:.6}  E_tot={:.8}  (q_out len {})",
            info.r_scc, info.tr_ks, info.r_i, r_h, self.last.e_h0, self.last.e_scc, self.last.e_rep, self.last.e_tot, q_out.len()
        );
        self.ws.kern_time_report(); // no-op unless RUST_DFTB_KTIME
        Ok(info)
    }

    /// Diagnostic dense materialization (test-scale only): BSR K → padded
    /// dense, and H_scc rebuilt on host as H0 + ½S·(V_i+V_j) → padded dense.
    /// Never on the production path (cfg.dense_diag).
    fn materialize_dense_diag(&mut self) -> Result<()> {
        self.refresh_hs_mirrors()?;
        self.ws.k_to_dense_into(&mut self.k_pad)?;
        // H_scc BSR on host: h_scc[l] = h0[l] + ½·s[l]·(v_i+v_j) on physical
        // lanes — mirrors the device kernel (R13 mask).
        let nb = self.m_hs.1.len();
        let mut hscc = vec![0.0f32; nb * BS2];
        for i in 0..self.n_atom {
            let ni = self.atom_n_orb[i] as usize;
            for b in (self.m_hs.0[i] as usize)..(self.m_hs.0[i + 1] as usize) {
                let j = self.m_hs.1[b] as usize;
                let nj = self.atom_n_orb[j] as usize;
                let dv = 0.5 * (self.v[i] + self.v[j]) as f32;
                for r in 0..BS {
                    for c in 0..BS {
                        let l = b * BS2 + r * BS + c;
                        hscc[l] = if r < ni && c < nj {
                            self.h_bsr.values[l] + self.s_bsr.values[l] * dv
                        } else {
                            self.h_bsr.values[l]
                        };
                    }
                }
            }
        }
        crate::methods::sparse::bsr4::bsr_values_to_dense(
            self.n_atom,
            &self.m_hs.0,
            &self.m_hs.1,
            &hscc,
            &mut self.h_scc_pad,
        );
        Ok(())
    }

    fn mulliken_checked(&mut self, tr: f64, it: usize) -> Result<Vec<f64>> {
        let (q_f32, q_dum) = self.ws.mulliken_charges()?;
        if q_f32.len() != self.n_atom {
            return Err(DftbError::InvalidInput(format!(
                "Mulliken len {} != n_atom {}",
                q_f32.len(),
                self.n_atom
            )));
        }
        let qd_max: f32 = q_dum.iter().map(|x| x.abs()).fold(0.0, f32::max);
        if qd_max > 1e-4 {
            return Err(DftbError::InvalidInput(format!(
                "SCC iter {it}: dummy-orbital occupation {qd_max:.3e} > 1e-4 — K leaked into padded lanes (R14)"
            )));
        }
        let q: Vec<f64> = q_f32.iter().map(|&x| x as f64).collect();
        let qsum: f64 = q.iter().sum();
        // S1 consistency: q_out must come from the SAME K·S whose trace was
        // measured. q_A = 2·Tr((KS)_AA) per atom → sum(q) = 2·Tr(KS) up to
        // f32 per-atom rounding (~ulp·√N). A mismatch means the charge read
        // and the trace read saw different matrices (stale t_ks class bug).
        let tol_consistent = 1e-6 * self.n_atom as f64 + 1e-5;
        if (qsum - 2.0 * tr).abs() > tol_consistent {
            return Err(DftbError::InvalidInput(format!(
                "SCC iter {it}: sum(q)={qsum:.6} != 2·Tr(KS)={:.6} — charges and measured trace came from different states",
                2.0 * tr
            )));
        }
        let n_elec = 2.0 * self.nocc as f64;
        if (qsum - n_elec).abs() > 0.5 {
            return Err(DftbError::InvalidInput(format!(
                "SCC iter {it}: sum(q)={qsum:.6} != N_elec={n_elec} (Tr(KS)={tr})"
            )));
        }
        Ok(q)
    }

    /// Energy of the consistent state (q, K, V) — sparse masked band energy
    /// `2·Tr(K·H0)` over M_HS on device (R7); no k_to_dense/trace_ab.
    fn store_energy(
        &mut self,
        tr: f64,
        r_i: f32,
        n_scc: usize,
        tc2_iters: usize,
        r_scc: f64,
        r_h: f32,
        pstat: PurifyStatus,
    ) -> Result<()> {
        let tr_kh0 = self.ws.trace_kh0_dev()?;
        let e_h0 = 2.0 * tr_kh0;
        let e_scc = 0.5
            * self
                .q
                .iter()
                .zip(self.q0.iter())
                .zip(self.v.iter())
                .map(|((a, b), vi)| (a - b) * vi)
                .sum::<f64>();
        let e_el = e_h0 + e_scc;
        if !e_el.is_finite() || !self.e_rep.is_finite() {
            panic!(
                "SparseDftb energy non-finite: E_el={e_el} E_rep={} n_scc={n_scc}",
                self.e_rep
            );
        }
        self.last = SparseDftbEnergy {
            e_h0,
            e_scc,
            e_el,
            e_rep: self.e_rep,
            e_tot: e_el + self.e_rep,
            q: self.q.clone(),
            tr_ks: tr as f32,
            r_i,
            n_scc,
            tc2_iters,
            k_pad: vec![],
            h_scc_pad: vec![],
            v: self.v.clone(),
            r_scc,
            r_h,
            purify_status: pstat,
        };
        Ok(())
    }

    pub fn energy(&self) -> Result<f64> {
        if self.last.n_scc == 0 {
            return Err(DftbError::InvalidInput(
                "energy: no SCC yet — call scc first".into(),
            ));
        }
        if !self.last.e_tot.is_finite() {
            return Err(DftbError::InvalidInput(format!(
                "energy: last E_tot={} — call scc first",
                self.last.e_tot
            )));
        }
        Ok(self.last.e_tot)
    }

    /// Analytic forces, Hartree/Å — F5 sparse path: device `T=K·H_scc`,
    /// `W=2·T·K` on M_HS via `SparseDWWorkspace`, download only `W[M_HS]` +
    /// `K[M_K]`, then a CPU pair contraction (`sparse_forces_bsr`). No dense
    /// orbital matrices, no O(N³) dense product.
    /// Frozen-orbital (clamped-electron) force — the cheap FD-Hessian
    /// path. The SCF Lagrangian is differentiated with the ENTIRE
    /// electronic state frozen at the central snapshot: D=D₀, W=W₀,
    /// q=q₀. Only the EXPLICIT geometry dependence is evaluated at the
    /// displaced position: current dH/dR and dS/dR (inside the pair
    /// contraction), γ(R)/γ′(R), repulsion. δq=δK=δW=0 — no NS, no
    /// purify, no device products at all (GPT-5.6 §6: the consistent
    /// freeze keeps the δW=(δF)K₀+F₀δK cancellation; a partially
    /// relaxed non-stationary W is catastrophically worse — 86% vs
    /// ~2.5% measured column error). Requires the central snapshot.
    pub fn forces_frozen(&mut self) -> Result<Forces> {
        if self.central.is_none() {
            return Err(DftbError::InvalidInput(
                "forces_frozen: no snapshot — call snapshot_electronic_state first".into(),
            ));
        }
        self.compute_v()?; // V = γ(R)·Δq₀ — xyzu_buf rebuilt by set_coords
        let s = self.central.as_ref().unwrap();
        if self.cpu_pair {
            self.k_vals.copy_from_slice(&s.k);
            self.w_vals.copy_from_slice(&s.w0);
        }
        self.last.n_scc = 1;
        self.last.purify_status = PurifyStatus::Converged;
        // GPU path: contract directly against the device-resident
        // snapshot buffers — zero PCIe, zero buffer mutation (manifest §F).
        let kw = self
            .central_dev
            .as_ref()
            .map(|cd| (cd.k.clone(), cd.w0.clone()));
        self.contract_forces(kw)
    }

    /// True when the explicit CPU reference pair path is active
    /// (cfg.cpu_pair / RUST_DFTB_SPARSE_CPU). `forces_frozen_batch`
    /// requires the GPU pair path — the CPU reference stays scalar.
    pub fn cpu_pair(&self) -> bool {
        self.cpu_pair
    }

    /// Batched frozen-orbital forces (manifest §F.1, F1): `evals[b] =
    /// (atom, axis, sign)` — geometry_b is `x0` with
    /// `x0[atom][axis] += sign·h` (single-atom Cartesian FD
    /// displacement). `x0` is the EXPLICIT undisplaced base — intended
    /// use is the central-snapshot geometry; deliberately NOT
    /// `self.coords`, which the scalar ±h loop leaves at the last
    /// displaced geometry. All replicas share the central K0/W0/dq0
    /// snapshot (read-only) — ONE launch per stage over all replicas
    /// (kernel dim1 = eval slot). No SCC, no H/S assembly, no
    /// set_coords — engine state is not mutated. Results are indexed by
    /// eval slot (JobId), never by physical launch index; bit-identical
    /// to the scalar `forces_frozen` chain. GPU-pair path only.
    pub fn forces_frozen_batch(
        &mut self,
        x0: &[[f64; 3]],
        evals: &[(usize, usize, f64)],
        h: f64,
    ) -> Result<Vec<Forces>> {
        let batch = self.pack_displacement_batch(x0, evals, h, "forces_frozen_batch")?;
        if self.central.is_none() {
            return Err(DftbError::InvalidInput(
                "forces_frozen_batch: no snapshot — call snapshot_electronic_state first".into(),
            ));
        }
        let (kb, wb) = {
            let cd = self.central_dev.as_ref().ok_or_else(|| {
                DftbError::InvalidInput(
                    "forces_frozen_batch: device snapshot missing — snapshot_electronic_state did not complete".into(),
                )
            })?;
            (cd.k.clone(), cd.w0.clone())
        };
        // Shared central dq — the frozen Lagrangian's charge state, NOT
        // self.q (batch is self-contained: no restore_central_state
        // ordering dependency).
        {
            let n = self.n_atom;
            let s = self.central.as_ref().unwrap();
            for i in 0..n {
                self.dq_f32[i] = (s.q[i] - self.q0[i]) as f32;
            }
        }
        self.ws
            .forces_frozen_batch_dev(&self.xyzu_batch, &self.dq_f32, &kb, &wb, batch)
    }

    /// Shared batch preamble (F1/F5a): validates x0/evals/h, packs the
    /// per-replica displaced geometries into `self.xyzu_batch` (one
    /// upload per batch), builds the pair-adjacency guards once. Same
    /// physics contract as `set_coords` localized to the moved atom.
    /// Returns the batch size.
    fn pack_displacement_batch(
        &mut self,
        x0: &[[f64; 3]],
        evals: &[(usize, usize, f64)],
        h: f64,
        tag: &str,
    ) -> Result<usize> {
        let n = self.n_atom;
        if x0.len() != n {
            return Err(DftbError::InvalidInput(format!(
                "{tag}: x0 len {} != n_atom {n}",
                x0.len()
            )));
        }
        for (i, c) in x0.iter().enumerate() {
            if !c[0].is_finite() || !c[1].is_finite() || !c[2].is_finite() {
                return Err(DftbError::InvalidInput(format!(
                    "{tag}: non-finite x0 atom {i} {c:?}"
                )));
            }
        }
        // Global skin bound on the base geometry — unmoved atoms keep
        // x0 distances, so x0 itself must satisfy the frozen topology.
        if !self.full_mask {
            let mut dmax2 = 0.0f64;
            for i in 0..n {
                let dx = x0[i][0] - self.coords_build[i][0];
                let dy = x0[i][1] - self.coords_build[i][1];
                let dz = x0[i][2] - self.coords_build[i][2];
                dmax2 = dmax2.max(dx * dx + dy * dy + dz * dz);
            }
            let dmax = dmax2.sqrt();
            if 2.0 * dmax > self.cfg.r_skin_ang {
                return Err(DftbError::InvalidInput(format!(
                    "{tag}: x0 Verlet skin exhausted — max |ΔR|={dmax:.4} Å \
                     vs skin/2={:.4} Å. Topology is frozen at SparseDftb::new; rebuild the engine.",
                    self.cfg.r_skin_ang / 2.0
                )));
            }
        }
        if self.cpu_pair {
            return Err(DftbError::InvalidInput(format!(
                "{tag}: batched path requires the GPU pair kernels — \
                 cpu_pair is active (RUST_DFTB_SPARSE_CPU=1); use the scalar path"
            )));
        }
        if evals.is_empty() {
            return Err(DftbError::InvalidInput(format!("{tag}: empty eval list")));
        }
        if !h.is_finite() || h <= 0.0 {
            return Err(DftbError::InvalidInput(format!(
                "{tag}: h={h} must be finite and > 0"
            )));
        }
        // Host per-atom pair adjacency for the localized coincidence
        // guard — frozen topology, built once.
        if self.hs_adj.is_none() {
            self.hs_adj = Some(pair_gather_adj(self.hs_pairs.iter().map(|p| (p.i, p.j)), n));
            self.rep_adj = Some(pair_gather_adj(self.rep_pairs.iter().copied(), n));
        }
        // Per-eval guards — the SAME physics contract as set_coords,
        // localized to the single displaced atom: skin bound and
        // coincident-pair checks only need pairs touching `atom` (every
        // other pair is unchanged from the validated base geometry).
        for (b, &(a, ax, sign)) in evals.iter().enumerate() {
            if a >= n {
                return Err(DftbError::InvalidInput(format!(
                    "{tag}: eval {b} atom {a} >= n_atom {n}"
                )));
            }
            if ax >= 3 {
                return Err(DftbError::InvalidInput(format!(
                    "{tag}: eval {b} axis {ax} >= 3"
                )));
            }
            if !sign.is_finite() || sign == 0.0 {
                return Err(DftbError::InvalidInput(format!(
                    "{tag}: eval {b} sign={sign} must be finite and non-zero"
                )));
            }
            // Verlet skin: |x0[a] + sign·h·e_ax − coords_build[a]| ≤ skin/2.
            let mut d2 = 0.0f64;
            for c in 0..3 {
                let d = x0[a][c] + if c == ax { sign * h } else { 0.0 } - self.coords_build[a][c];
                d2 += d * d;
            }
            if !self.full_mask && 4.0 * d2 > self.cfg.r_skin_ang * self.cfg.r_skin_ang {
                return Err(DftbError::InvalidInput(format!(
                    "{tag}: eval {b} Verlet skin exhausted — atom {a} |ΔR|={:.4} Å \
                     vs skin/2={:.4} Å. Topology is frozen at SparseDftb::new; rebuild the engine.",
                    d2.sqrt(),
                    self.cfg.r_skin_ang / 2.0
                )));
            }
            // Coincident-atom guard on the moved atom's pairs only.
            let (ptr, list) = self.hs_adj.as_ref().unwrap();
            for e in ptr[a]..ptr[a + 1] {
                let p = (list[e as usize] >> 1) as usize;
                let hp = &self.hs_pairs[p];
                let j = if hp.i as usize == a { hp.j } else { hp.i } as usize;
                let dx = x0[a][0] + if ax == 0 { sign * h } else { 0.0 } - x0[j][0];
                let dy = x0[a][1] + if ax == 1 { sign * h } else { 0.0 } - x0[j][1];
                let dz = x0[a][2] + if ax == 2 { sign * h } else { 0.0 } - x0[j][2];
                if dx * dx + dy * dy + dz * dz == 0.0 {
                    return Err(DftbError::InvalidInput(format!(
                        "{tag}: eval {b} atoms {a} and {j} coincide (M_HS pair) — \
                         DirectionCosines undefined"
                    )));
                }
            }
            let (rptr, rlist) = self.rep_adj.as_ref().unwrap();
            for e in rptr[a]..rptr[a + 1] {
                let p = (rlist[e as usize] >> 1) as usize;
                let (ri, rj) = self.rep_pairs[p];
                let j = if ri as usize == a { rj } else { ri } as usize;
                let dx = x0[a][0] + if ax == 0 { sign * h } else { 0.0 } - x0[j][0];
                let dy = x0[a][1] + if ax == 1 { sign * h } else { 0.0 } - x0[j][1];
                let dz = x0[a][2] + if ax == 2 { sign * h } else { 0.0 } - x0[j][2];
                if dx * dx + dy * dy + dz * dz < 1e-4 {
                    return Err(DftbError::InvalidInput(format!(
                        "{tag}: eval {b} atoms {a} and {j} closer than \
                         MIN_NEIGH_DIST=0.01 Å (repulsive pair)"
                    )));
                }
            }
        }
        // Pack per-replica (x,y,z,u): displaced coords + per-atom Hubbard
        // u — one contiguous host staging, one device upload.
        let batch = evals.len();
        self.xyzu_batch.resize(batch * 4 * n, 0.0);
        for (b, &(a, ax, sign)) in evals.iter().enumerate() {
            let base = b * 4 * n;
            for i in 0..n {
                let o = base + 4 * i;
                // f64 displacement THEN cast — matches the scalar path's
                // (x0+sign·h) as f32 rounding bit-for-bit.
                self.xyzu_batch[o] =
                    (x0[i][0] + if i == a && ax == 0 { sign * h } else { 0.0 }) as f32;
                self.xyzu_batch[o + 1] =
                    (x0[i][1] + if i == a && ax == 1 { sign * h } else { 0.0 }) as f32;
                self.xyzu_batch[o + 2] =
                    (x0[i][2] + if i == a && ax == 2 { sign * h } else { 0.0 }) as f32;
                self.xyzu_batch[o + 3] = self.gamma.u(self.species_code[i]) as f32;
            }
        }
        Ok(batch)
    }

    /// F5a batched fixed-iteration DMM-lite column path (manifest §F.1
    /// F5a): `evals.len()` displaced geometries evaluated in ONE launch
    /// wave, each running the same predetermined recipe (assemble H/S →
    /// V → H_scc → [n_ns warm NS] → B=Z·H → n_dmm DMM steps → W →
    /// contract). K/Z seed from the device central snapshot. `eta_scale`
    /// maps to the scalar path's RUST_DFTB_VIB_DMM_ETA (step = −η/Δε).
    /// No residual gates — caller validates post-hoc.
    pub fn forces_dmm_batch(
        &mut self,
        x0: &[[f64; 3]],
        evals: &[(usize, usize, f64)],
        h: f64,
        n_ns: usize,
        n_dmm: usize,
        eta_scale: f32,
    ) -> Result<Vec<Forces>> {
        let batch = self.pack_displacement_batch(x0, evals, h, "forces_dmm_batch")?;
        let (emin, emax) = {
            let s = self.central.as_ref().ok_or_else(|| {
                DftbError::InvalidInput(
                    "forces_dmm_batch: no snapshot — call snapshot_electronic_state first".into(),
                )
            })?;
            (s.emin, s.emax)
        };
        let (kb, zb) = {
            let cd = self.central_dev.as_ref().ok_or_else(|| {
                DftbError::InvalidInput(
                    "forces_dmm_batch: device snapshot missing — snapshot_electronic_state did not complete".into(),
                )
            })?;
            (cd.k.clone(), cd.z.clone())
        };
        let step = -eta_scale / (emax - emin).max(1e-6);
        // fixq charge state — dq = q − q0 shared across replicas (the
        // lite path never iterates charges).
        {
            let n = self.n_atom;
            for i in 0..n {
                self.dq_f32[i] = (self.q[i] - self.q0[i]) as f32;
            }
        }
        self.ws.forces_dmm_batch_dev(
            &self.xyzu_batch,
            &self.dq_f32,
            n_ns,
            n_dmm,
            step,
            self.dw_ws.plan_zk(),
            &kb,
            &zb,
            batch,
        )
    }

    /// Snapshot the converged electronic state (q, K, Z, K0) into
    /// `self.central` — the Hessian central-state reference of manifest
    /// §4.12. Call AFTER `scc` has converged at the reference geometry.
    /// Side effect: briefly rebuilds K0 in the device `k` buffer to
    /// capture it, then restores the converged K.
    pub fn snapshot_electronic_state(&mut self) -> Result<()> {
        let nb_k = self.ws.k().struct_.nblock * BS2;
        let nb_z = self.ws.z().struct_.nblock * BS2;
        // Device-resident captures BEFORE any readback — manifest §F:
        // restore/contract consume these buffers directly, no PCIe.
        let k_dev = self.ws.gpu().zero_f32(nb_k)?;
        self.ws.gpu().copy_f32(&self.ws.k().values, &k_dev, nb_k)?;
        let z_dev = self.ws.gpu().zero_f32(nb_z)?;
        self.ws.gpu().copy_f32(&self.ws.z().values, &z_dev, nb_z)?;
        let mut k = vec![0.0f32; nb_k];
        self.ws.gpu().read_f32(&self.ws.k().values, &mut k)?;
        let mut z = vec![0.0f32; nb_z];
        self.ws.gpu().read_f32(&self.ws.z().values, &mut z)?;
        // K0_center = f(Z_center, H_scc_center) — rebuild in `k`, read
        // to host, restore the converged K.
        let (emin, emax) = self.ws.compute_k0_from_hscc(0.1)?;
        let k0_dev = self.ws.gpu().zero_f32(nb_k)?;
        self.ws.gpu().copy_f32(&self.ws.k().values, &k0_dev, nb_k)?;
        let mut k0 = vec![0.0f32; nb_k];
        self.ws.gpu().read_f32(&self.ws.k().values, &mut k0)?;
        // Restore converged K — device→device, no host round-trip
        // (inject_k_values equivalent: values + T=K·S invalidation).
        self.ws.gpu().copy_f32(&k_dev, &self.ws.k().values, nb_k)?;
        self.ws.invalidate_ks();
        // W₀ = 2(Z₀H₀)K₀ on M_HS — explicit frozen-orbital snapshot
        // (b_zh here is central Z·H_scc, just rebuilt by compute_k0).
        let w_zk = self.cfg.force_w_zk.unwrap_or_else(|| {
            std::env::var("RUST_DFTB_W_ZK")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(true)
        });
        self.dw_ws.build_dw_into(
            self.ws.gpu(),
            self.ws.k(),
            self.ws.h_scc(),
            self.ws.b_zh(),
            w_zk,
        )?;
        let nb_hs = self.ws.hs_struct().nblock * BS2;
        let w0_dev = self.ws.gpu().zero_f32(nb_hs)?;
        self.ws
            .gpu()
            .copy_f32(&self.dw_ws.w().values, &w0_dev, nb_hs)?;
        let mut w0 = vec![0.0f32; nb_hs];
        self.ws.gpu().read_f32(&self.dw_ws.w().values, &mut w0)?;
        // Central metric/gradient snapshots for the linear1 tier —
        // 2 products, once per Hessian.
        let (p0, x0) = self.ws.snapshot_p0_x0()?;
        self.central = Some(SparseElectronicState {
            q: self.q.clone(),
            k,
            z,
            k0,
            w0,
            p0,
            x0,
            emin,
            emax,
        });
        self.central_dev = Some(GpuCentralState {
            k: k_dev,
            z: z_dev,
            k0: k0_dev,
            w0: w0_dev,
        });
        Ok(())
    }

    /// Restore the stored central state as the seed for the NEXT solve
    /// at a NEW geometry. Every ±h Hessian column starts from the same
    /// central state instead of inheriting the previous column's solver
    /// history (manifest §4.12). Z is invalidated for the new S but kept
    /// as the NS warm seed; K stays the central projector; the DIIS
    /// history is fully reset so columns are interchangeable.
    pub fn restore_central_state(&mut self) -> Result<()> {
        let s = self.central.as_ref().ok_or_else(|| {
            DftbError::InvalidInput(
                "restore_central_state: no snapshot — call snapshot_electronic_state first".into(),
            )
        })?;
        if s.q.len() != self.n_atom {
            return Err(DftbError::InvalidInput(format!(
                "restore_central_state: q len {} != n_atom {}",
                s.q.len(),
                self.n_atom
            )));
        }
        self.q.copy_from_slice(&s.q);
        let cd = self.central_dev.as_ref().ok_or_else(|| {
            DftbError::InvalidInput(
                "restore_central_state: device snapshot missing — snapshot_electronic_state did not complete".into(),
            )
        })?;
        // Device→device restore (manifest §F residency contract) — the
        // snapshot buffers never left the GPU, ~52 MB stays off PCIe.
        self.ws
            .gpu()
            .copy_f32(&cd.k, &self.ws.k().values, s.k.len())?;
        self.ws
            .gpu()
            .copy_f32(&cd.z, &self.ws.z().values, s.z.len())?;
        self.ws.invalidate_ks();
        self.ws.reset_k_history();
        self.geom_since_rh = 0;
        self.geom_rh_seen = false;
        self.geom_force_rh = false;
        self.z_valid = false; // Z was built for the old S — re-NS warm
        self.z_warm = true;
        self.k_warm = true; // device K is a converged projector seed
        self.last.n_scc = 0;
        self.last.purify_status = PurifyStatus::Failed;
        if let Some(m) = &mut self.mixer {
            m.reset(); // identical DIIS start for every column
        }
        Ok(())
    }

    /// Mode-B displaced solve (manifest §4.12.1 / tasks G2): charges
    /// FROZEN at their current values (restore the central snapshot
    /// first), one cold purify of H_scc(R; q_frozen), then `forces()`.
    /// Includes orbital (projector) relaxation, excludes charge
    /// response. No DIIS loop — ~1 purify instead of 9–17.
    pub fn scc_fixedq(&mut self) -> Result<SparseDftbScc> {
        // Stripped calibrated tiers (GPT-5.6 §"four ideas"): LINEAR = one
        // perturbative response on the central metric (~4 products/eval);
        // LITE = central Z + N raw DMM steps (1+3N+1 products). BOTH skip
        // NS, the δK0 seed, retractions, and ALL per-eval residual gates/
        // measurements — fixed predetermined arithmetic → force. Use only
        // for recipes already validated against cold columns.
        let linear = std::env::var("RUST_DFTB_VIB_LINEAR")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0)
            != 0;
        let lite = linear
            || std::env::var("RUST_DFTB_VIB_LITE")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0)
                != 0;
        if !self.z_valid {
            if lite && self.z_warm {
                // lite tiers default to the central Z as-is (NSMAX=0);
                // an explicit VIB_NSMAX runs that many warm NS updates
                // (loose tol — a count cap, not a convergence target).
                let ns_cap = std::env::var("RUST_DFTB_VIB_NSMAX")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(0);
                if ns_cap == 0 {
                    self.z_valid = true;
                } else {
                    let ns_tol = std::env::var("RUST_DFTB_VIB_NSTOL")
                        .ok()
                        .and_then(|v| v.parse::<f32>().ok())
                        .unwrap_or(1e-3);
                    let (rz, z_iters) = self.ws.compute_z(ns_cap, ns_tol, 5, true)?;
                    eprintln!("  [SparseDftb] NS (lite): {z_iters} iters, R_Z={rz:.3e}");
                    self.z_valid = true;
                    self.z_warm = true;
                }
            } else {
                // RUST_DFTB_VIB_NSMAX caps warm NS iters for the cheap
                // response tiers: 1 = exactly the first-order correction
                // Z₁ = 2Z₀−Z₀S₁Z₀ (R_Z~8.5e-5 on R10 — ample for the DMM
                // direction); 0 = keep the restored central Z entirely.
                let ns_cap = std::env::var("RUST_DFTB_VIB_NSMAX")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(self.cfg.ns_max);
                if ns_cap == 0 && self.z_warm {
                    self.z_valid = true; // keep central Z (first-order tier)
                } else {
                    // VIB_NSTOL loosens the NS tolerance for the response
                    // tier — 1 warm step is the first-order inverse
                    // correction; demanding 1e-5 reconvergence wastes ~4
                    // products (GPT-5.6 §4).
                    let ns_tol = std::env::var("RUST_DFTB_VIB_NSTOL")
                        .ok()
                        .and_then(|v| v.parse::<f32>().ok())
                        .unwrap_or(self.cfg.ns_tol);
                    let (rz, z_iters) = self.ws.compute_z(ns_cap, ns_tol, 5, self.z_warm)?;
                    eprintln!(
                        "  [SparseDftb] NS (fixedq, warm={}): {z_iters} iters, R_Z={rz:.3e}",
                        self.z_warm
                    );
                    self.z_valid = true;
                    self.z_warm = true;
                }
            }
        }
        self.compute_v()?;
        self.ws.build_hscc_from_v(&self.v_f32)?;
        // Phase G3 δK0 seed: K_seed = K_conv + (K0_new − K0_center)
        // rotates the occupied subspace to first order; TC2 only
        // polishes. Opt-in via RUST_DFTB_VIB_DMUPD; needs the central
        // snapshot. NO cold fallback: a seed that fails the R_H gate
        // below is a hard error — fix the warm update (tasks G3:
        // ‖[K,H]‖ commutator descent), don't silently re-solve.
        let dmupd = std::env::var("RUST_DFTB_VIB_DMUPD")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        // tc2_tol override: at the measured mask floor (r_I~2.2e-5 on
        // R10/deg330), tol=1e-5 is unreachable and every purify churns
        // to the cap/plateau. Setting tol just above the floor (e.g.
        // 5e-5) converges at ~30 iters — the accepted residual anyway.
        let tc2_tol = std::env::var("RUST_DFTB_VIB_TC2TOL")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(self.cfg.tc2_tol);
        self.ws.set_tc2_hiacc(self.cfg.tc2_hiacc.unwrap_or(false));
        let seeded = dmupd && self.central.is_some();
        let r = if seeded {
            let (k0c, kc, emin_c, emax_c) = {
                let s = self.central.as_ref().unwrap();
                (s.k0.clone(), s.k.clone(), s.emin, s.emax)
            };
            // δK0 seed lands at R_I~1e-3 with the first-order subspace
            // rotation, then DMM commutator descent (δK =
            // −η·Sym[(S⁻¹−K)HK]) fixes the O(h²) residual — the
            // subspace-rotation mechanism purification lacks — then
            // McWeeny restores idempotency and TC2 walks the floor /
            // fixes trace drift. `RUST_DFTB_VIB_DMM` = descent steps
            // (0 = seed only, refuted), `RUST_DFTB_VIB_DMM_ETA` = step
            // scale (η = scale/(emax−emin), ~2 at the stability edge).
            // Tuned on R10/330Si (measured, don't guess): η=8/Δε,
            // 6 steps, McWeeny retract every 2 (ret=3 lets K drift far
            // enough off-manifold to occupy dummy lanes → loud fail),
            // no post-DMM McWeeny/TC2 — both degrade R_H; DMM's own
            // retracts hold r_I~3e-4, Tr(KS)=Nocc.
            let n_mcw = std::env::var("RUST_DFTB_VIB_MCPOL")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0);
            let n_dmm = std::env::var("RUST_DFTB_VIB_DMM")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(6);
            let eta_sc = std::env::var("RUST_DFTB_VIB_DMM_ETA")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(8.0);
            let n_ret = std::env::var("RUST_DFTB_VIB_DMM_RET")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(2);
            // Post-DMM TC2 fixes r_I/trace drift but its masked f32 map
            // degrades R_H (measured: 5.2e-5→7.8e-5 on R10 col0). Keep
            // it bounded: RUST_DFTB_VIB_TC2MAX=0 skips it entirely —
            // the retraction McWeeny already holds idempotency.
            let tc2_max = std::env::var("RUST_DFTB_VIB_TC2MAX")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0);
            // GPT-5.6 tier-1 experiment: VIB_SEED=0 removes the δK0 seed
            // entirely — it is the first-order change of the spectral
            // INITIALIZER (bounds+normalization included), not of the
            // occupied projector, and pushes the good central K
            // off-manifold. Seedless = descent starts from the exact
            // converged projector; b_zh is still refreshed (needed by
            // the DMM X product AND the W=2(ZH)K force), bounds come
            // from the snapshot. VIB_METRIC=1 applies the first-order
            // overlap correction K←2K−KS₁K before the H response.
            let seed_mode = std::env::var("RUST_DFTB_VIB_SEED")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(1);
            let metric = std::env::var("RUST_DFTB_VIB_METRIC")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0)
                != 0;
            (|| -> Result<(PurifyStatus, f32, f64, usize)> {
                let dbg = crate::methods::sparse::gpu_sparse::algebra_verbose();
                // Stripped tiers — fixed arithmetic, NO residual
                // measurements in the timed path (they belong in the
                // validation benchmark, ~4 products + host syncs each
                // eval otherwise).
                if lite {
                    self.ws.refresh_b_zh()?; // B₁ = Z₀·H₁      (1)
                    if linear {
                        let s = self.central.as_ref().unwrap();
                        let eta = eta_sc / (s.emax - s.emin).max(1e-6);
                        self.ws.linear_response(eta, &s.x0, &s.p0)?; // X,Y,update (3)
                    } else if n_dmm > 0 {
                        let (emin, emax) = {
                            let s = self.central.as_ref().unwrap();
                            (s.emin, s.emax)
                        };
                        self.ws.dmm_descend(emin, emax, n_dmm, eta_sc, 0)?; // 3/step
                    }
                    return Ok((PurifyStatus::Converged, f32::NAN, f64::NAN, 0));
                }
                let (emin, emax) = if seed_mode != 0 {
                    let b = self.ws.compute_k0_from_hscc(0.1)?;
                    self.ws.k_seed_shift(&k0c, &kc)?;
                    b
                } else {
                    self.ws.refresh_b_zh()?;
                    (emin_c, emax_c)
                };
                if dbg {
                    eprintln!(
                        "    [vib] after seed:   R_H={:.3e}",
                        self.ws.rh_stationarity()?
                    );
                }
                if metric {
                    self.ws.metric_transport()?;
                    if dbg {
                        eprintln!(
                            "    [vib] after metric: R_H={:.3e}",
                            self.ws.rh_stationarity()?
                        );
                    }
                }
                if n_dmm > 0 {
                    self.ws.dmm_descend(emin, emax, n_dmm, eta_sc, n_ret)?;
                    if dbg {
                        eprintln!(
                            "    [vib] after DMM:    R_H={:.3e}",
                            self.ws.rh_stationarity()?
                        );
                    }
                }
                self.ws.mcweeny_polish_planned(n_mcw)?;
                if dbg {
                    eprintln!(
                        "    [vib] after McW:    R_H={:.3e}",
                        self.ws.rh_stationarity()?
                    );
                }
                if tc2_max == 0 {
                    let (r_i, tr) = self.ws.measure_projector_state()?;
                    if dbg {
                        eprintln!(
                            "    [vib] no TC2:     R_H={:.3e} r_I={r_i:.3e} Tr={tr:.6}",
                            self.ws.rh_stationarity()?
                        );
                    }
                    return Ok((PurifyStatus::Converged, r_i, tr, 0));
                }
                let out = self.ws.tc2_purify(tc2_max, tc2_tol, 1);
                if dbg {
                    eprintln!(
                        "    [vib] after TC2:    R_H={:.3e}",
                        self.ws.rh_stationarity()?
                    );
                }
                out
            })()
        } else {
            self.ws.purify_hscc(self.cfg.tc2_max, tc2_tol)
        };
        let (pstat, r_i, tr, tc2_iters) = r?;
        if lite {
            // No certification in the timed path (calibrated recipe).
            // e_tot=NaN → energy() refuses loudly; forces() only needs
            // n_scc>0 plus the K/W buffers.
            self.last = SparseDftbEnergy {
                e_h0: f64::NAN,
                e_scc: f64::NAN,
                e_el: f64::NAN,
                e_rep: self.e_rep,
                e_tot: f64::NAN,
                q: self.q.clone(),
                tr_ks: f32::NAN,
                r_i: f32::NAN,
                n_scc: 1,
                tc2_iters: 0,
                k_pad: vec![],
                h_scc_pad: vec![],
                v: self.v.clone(),
                r_scc: 0.0,
                r_h: f32::NAN,
                purify_status: PurifyStatus::Converged,
            };
            self.k_warm = true;
            return Ok(SparseDftbScc {
                n_iters: 1,
                rms: 0.0,
                r_scc: 0.0,
                tr_ks: f32::NAN,
                r_i: f32::NAN,
                r_h: f32::NAN,
                purify_status: PurifyStatus::Converged,
            });
        }
        if pstat == PurifyStatus::NumericalFloor && !self.cfg.accept_numerical_floor.unwrap_or(true)
        {
            return Err(DftbError::InvalidInput(format!(
                "scc_fixedq: TC2 NumericalFloor (R_I={r_i:e} > tol={}) — forces not validated",
                tc2_tol
            )));
        }
        let tol_tr = tc2_trace_tol(self.nocc as f64);
        if (tr - self.nocc as f64).abs() > tol_tr {
            return Err(DftbError::InvalidInput(format!(
                "scc_fixedq: Tr(KS)={tr} far from Nocc={} (tol={tol_tr})",
                self.nocc
            )));
        }
        // R_H gate: a warm seed can produce an idempotent matrix that is
        // NOT the occupied projector of H_scc (wrong subspace — measured
        // on si10h16: r_I fine, R_H wrong, spectrum shifted ~300 cm⁻¹;
        // on R10: an accepted seed at R_H=2.9e-4 gave ~85% force error).
        // Gate on stationarity ‖HKS−SKH‖/(2‖HKS‖). HARD ERROR on
        // failure — no silent cold restart. Warm seeds must land at the
        // cold-path floor (~1e-4 on R10): subspace error poisons forces
        // far below the gross-error gate, so the seeded default is
        // stricter. `RUST_DFTB_VIB_RHGATE` overrides both.
        // RUST_DFTB_VIB_GATES=0 = calibrated production recipe: skip the
        // per-column R_H certification (~2 SpGEMMs + host norm). Only for
        // a recipe already validated against cold columns — the gate is
        // the safeguard that catches wrong-subspace states (see above).
        let gates_on = std::env::var("RUST_DFTB_VIB_GATES")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1)
            != 0;
        let rh_gate = std::env::var("RUST_DFTB_VIB_RHGATE")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(if seeded { 1e-4 } else { 5e-4 });
        let r_h = if gates_on {
            self.ws.rh_stationarity()?
        } else {
            f64::NAN
        };
        if r_h > rh_gate {
            return Err(DftbError::InvalidInput(format!(
                "scc_fixedq: R_H={r_h:e} > gate={rh_gate:e} (seeded={seeded}, r_I={r_i:e}, Tr(KS)={tr:.6}, tc2_iters={tc2_iters}) — K is idempotent on a wrong occupied subspace; density reuse FAILED. Fix the warm update (‖[K,H]‖ descent, tasks G3) — silent cold re-solve removed."
            )));
        }
        self.store_energy(tr, r_i, 1, tc2_iters, 0.0, r_h as f32, pstat)?;
        self.k_warm = true;
        eprintln!("  [SparseDftb] fixedq  Tr(KS)={tr:.6}  r_I={r_i:.3e}  R_H={r_h:.3e}  tc2_iters={tc2_iters}");
        Ok(SparseDftbScc {
            n_iters: 1,
            rms: 0.0,
            r_scc: 0.0,
            tr_ks: tr as f32,
            r_i,
            r_h: r_h as f32,
            purify_status: pstat,
        })
    }

    pub fn forces(&mut self) -> Result<Forces> {
        if self.last.n_scc == 0 {
            return Err(DftbError::InvalidInput(
                "forces: no SCC yet — call scc first".into(),
            ));
        }
        let gpu = self.ws.gpu();
        let w_zk = self.cfg.force_w_zk.unwrap_or_else(|| {
            std::env::var("RUST_DFTB_W_ZK")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(true) // identity verified — on unless disabled
        });
        self.dw_ws
            .build_dw_into(gpu, self.ws.k(), self.ws.h_scc(), self.ws.b_zh(), w_zk)?;
        gpu.prof_tick("f.dw");
        if self.cpu_pair {
            gpu.read_f32(&self.dw_ws.w().values, &mut self.w_vals)?;
            gpu.read_f32(&self.ws.k().values, &mut self.k_vals)?;
            gpu.prof_tick("f.dl");
        }
        let r = self.contract_forces(None);
        self.ws.gpu().prof_tick("f.contract");
        r
    }

    /// Force contraction from the current `k_vals`/`w_vals`/`v` —
    /// shared tail of `forces()` (relaxed state) and `forces_frozen`
    /// (snapshot state). `kw` optionally supplies device K/W buffers to
    /// contract against (frozen: the resident central snapshot); `None`
    /// uses the live `ws.k()`/`dw_ws.w()` values.
    fn contract_forces(&mut self, kw: Option<(Buffer<f32>, Buffer<f32>)>) -> Result<Forces> {
        if self.cpu_pair {
            // CPU reference: host γ′ n-body inside sparse_forces_bsr
            // (scc_dc_override=None → scc_double_counting_force).
            let ctx = SystemContext::from_sk_data(&self.builder.sk, &self.species)?;
            return sparse_forces_bsr(
                &ctx,
                &self.coords,
                &self.hs_pairs,
                &self.k_diag,
                &self.k_vals,
                &self.w_vals,
                &self.v,
                &self.q,
                &self.q0,
                &self.gamma,
                &self.repulsive,
                self.hs_taper,
                None,
            );
        }
        for i in 0..self.n_atom {
            self.dq_f32[i] = (self.q[i] - self.q0[i]) as f32;
        }
        // γ′ on device into gf_buf — force_gather consumes it directly.
        self.ws.gamma_forces_dev(&self.dq_f32)?;
        self.ws.gpu().prof_tick("f.gamma");
        // K/W stay on device — clone the Buffer handles (cheap Arc bump)
        // to split the borrow across ws/dw_ws. `kw` override = the
        // resident central snapshot (frozen path, zero transfer).
        let (kb, wb) =
            kw.unwrap_or_else(|| (self.ws.k().values.clone(), self.dw_ws.w().values.clone()));
        self.ws.pair_forces_dev(&kb, &wb)
    }

    /// Initial FIRE timestep (Å, mass = 1). The default 0.1 overshoots a
    /// stiff Si–H well in a few steps.
    pub fn set_fire_dt(&mut self, dt: f64) {
        self.fire_dt = dt;
    }

    /// One FIRE step. Call `scc` first. Returns max |F|.
    pub fn fire_step(&mut self, f_tol: f64) -> Result<f64> {
        let f = self.forces()?;
        let mut max_f = 0.0f64;
        let mut p = 0.0f64;
        for i in 0..self.n_atom {
            for c in 0..3 {
                let fi = f.forces[i][c];
                max_f = max_f.max(fi.abs());
                p += fi * self.fire_v[i][c];
            }
        }
        if p > 0.0 {
            self.fire_n_pos += 1;
            if self.fire_n_pos > 10 {
                self.fire_dt = (self.fire_dt * 1.1).min(5.0);
                self.fire_alpha *= 0.95;
            }
        } else {
            self.fire_n_pos = 0;
            self.fire_dt *= 0.7;
            self.fire_alpha = 0.1;
            for v in &mut self.fire_v {
                *v = [0.0; 3];
            }
        }
        if max_f < f_tol {
            return Ok(max_f);
        }
        for i in 0..self.n_atom {
            let fx = f.forces[i][0];
            let fy = f.forces[i][1];
            let fz = f.forces[i][2];
            let fnorm = (fx * fx + fy * fy + fz * fz).sqrt();
            let (hx, hy, hz) = if fnorm > 1e-12 {
                (fx / fnorm, fy / fnorm, fz / fnorm)
            } else {
                (0.0, 0.0, 0.0)
            };
            for (c, h) in [hx, hy, hz].iter().enumerate() {
                self.fire_v[i][c] =
                    (1.0 - self.fire_alpha) * self.fire_v[i][c] + self.fire_alpha * fnorm * h;
            }
            apply_disp(
                &mut self.coords[i],
                &self.fire_v[i],
                fx,
                fy,
                fz,
                self.fire_dt,
            );
            self.fire_v[i][0] += fx * self.fire_dt;
            self.fire_v[i][1] += fy * self.fire_dt;
            self.fire_v[i][2] += fz * self.fire_dt;
        }
        let c = self.coords.clone();
        self.set_coords(&c)?;
        Ok(max_f)
    }

    /// Velocity-Verlet (mass=1). Call `scc` after. Displacement capped at 0.1 Å.
    pub fn md_step(&mut self, dt: f64) -> Result<f64> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(DftbError::InvalidInput(format!(
                "md_step: dt={dt} must be finite and > 0"
            )));
        }
        let f = self.forces()?;
        let mut max_f = 0.0f64;
        for i in 0..self.n_atom {
            let fx = f.forces[i][0];
            let fy = f.forces[i][1];
            let fz = f.forces[i][2];
            max_f = max_f.max(fx.abs()).max(fy.abs()).max(fz.abs());
            apply_disp(&mut self.coords[i], &self.fire_v[i], fx, fy, fz, dt);
            self.fire_v[i][0] += fx * dt;
            self.fire_v[i][1] += fy * dt;
            self.fire_v[i][2] += fz * dt;
        }
        let c = self.coords.clone();
        self.set_coords(&c)?;
        Ok(max_f)
    }

    /// SCC + FIRE until max|F|<f_tol or `max_steps`. Prints unbuffered progress.
    pub fn relax(
        &mut self,
        max_steps: usize,
        f_tol: f64,
        scc_tol: f64,
    ) -> Result<(usize, f64, f64)> {
        let scc0 = self.scc(SCC_MAX, scc_tol)?;
        eprintln!(
            "[SparseDftb] relax start rms={:.3e} iters={} E={:.8}",
            scc0.rms, scc0.n_iters, self.last.e_tot
        );
        let mut max_f = f64::INFINITY;
        let mut step = 0;
        for s in 0..max_steps {
            step = s + 1;
            max_f = self.fire_step(f_tol)?;
            let scc = self.scc(SCC_MAX, scc_tol)?;
            eprintln!(
                "[SparseDftb] FIRE {step}/{max_steps} max|F|={max_f:.4e} E={:.8} rms={:.3e} scc_iters={}",
                self.last.e_tot, scc.rms, scc.n_iters
            );
            if max_f < f_tol {
                break;
            }
        }
        Ok((step, max_f, scc0.rms))
    }
}

/// Direct atom-pair→BSR4 assembly of H0 and S on M_HS — F2.
///
/// Physically identical to `HamiltonianBuilder::build_non_scc` +
/// `pad_physical_to_bsr4` + `fill_bsr_values_from_dense` but writes each
/// rotated pair block straight into the two BSR orientations — no dense
/// orbital matrix is ever allocated.
///
/// Layout convention (same as the dense fill): the rotation writes
/// `out[a*ni+b]` = element (j-orb a, i-orb b) → BSR block (j,i) lane
/// `[a*4+b]`, and the symmetric block (i,j) lane `[b*4+a]`. Physical lanes
/// only; all other structural entries (dummy lanes, skin pairs outside the
/// SK table range) remain exactly zero — matching the padded dense result.
fn assemble_hs_bsr(
    ctx: &SystemContext<'_>,
    coords: &[[f64; 3]],
    pairs: &[HsPair],
    hs_diag: &[u32],
    onsite_orb: &[[f64; 4]],
    taper: Option<(f64, f64)>, // (r_start_ang, width_ang) — see hs_taper
    h_vals: &mut [f32],
    s_vals: &mut [f32],
) -> Result<()> {
    h_vals.fill(0.0);
    s_vals.fill(0.0);
    // Diagonal blocks: onsite energies on physical lanes, E_DUMMY on padded
    // lanes (H0); S diagonal is identity on all four lanes.
    for i in 0..ctx.n_atoms {
        let b = hs_diag[i] as usize;
        let ni = ctx.atom_n_orb[i] as usize;
        for d in 0..BS {
            h_vals[b * BS2 + d * BS + d] = if d < ni {
                onsite_orb[i][d] as f32
            } else {
                E_DUMMY
            };
            s_vals[b * BS2 + d * BS + d] = 1.0;
        }
    }
    // Off-diagonal pairs — one rotation per (i<j) pair fills both orientations.
    let mut hb = [0.0f64; 16];
    let mut sb = [0.0f64; 16];
    for p in pairs {
        let i = p.i as usize;
        let j = p.j as usize;
        let ni = ctx.atom_n_orb[i] as usize;
        let nj = ctx.atom_n_orb[j] as usize;
        let d = [
            coords[j][0] - coords[i][0],
            coords[j][1] - coords[i][1],
            coords[j][2] - coords[i][2],
        ];
        let (w, _) = hs_taper(taper, (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt());
        if w == 0.0 {
            continue;
        } // beyond taper: block stays exactly zero
          // Same helper as the dense force path (pub(crate) in forces.rs).
        build_pair_block(
            ctx,
            coords[i],
            coords[j],
            i,
            j,
            &mut hb[..ni * nj],
            &mut sb[..ni * nj],
        )?;
        let bji = p.b_ji as usize;
        let bij = p.b_ij as usize;
        for a in 0..nj {
            for b in 0..ni {
                let v_h = (hb[a * ni + b] * w) as f32;
                let v_s = (sb[a * ni + b] * w) as f32;
                h_vals[bji * BS2 + a * BS + b] = v_h;
                s_vals[bji * BS2 + a * BS + b] = v_s;
                h_vals[bij * BS2 + b * BS + a] = v_h;
                s_vals[bij * BS2 + b * BS + a] = v_s;
            }
        }
    }
    Ok(())
}

fn apply_disp(xyz: &mut [f64; 3], v: &[f64; 3], fx: f64, fy: f64, fz: f64, dt: f64) {
    let mut dx = v[0] * dt + 0.5 * fx * dt * dt;
    let mut dy = v[1] * dt + 0.5 * fy * dt * dt;
    let mut dz = v[2] * dt + 0.5 * fz * dt * dt;
    let d = (dx * dx + dy * dy + dz * dz).sqrt();
    if d > MAX_FIRE_DISP {
        let s = MAX_FIRE_DISP / d;
        dx *= s;
        dy *= s;
        dz *= s;
    }
    xyz[0] += dx;
    xyz[1] += dy;
    xyz[2] += dz;
}
