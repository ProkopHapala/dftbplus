//! Localized orbitals with ONE learned electronic step per geometry: energy forces for relaxation without diagonalization, inverse overlap or O(N^3) work.
//!
//! Port of `scripts/LBO_ML/lmo_cl.py` (`LMO2`); kernels `omm_learned.cl`, `omm_sparse.cl`, `sparse_hs.cl`. Units eV, Å. H, C, N, O, closed shell, known bonds.
//! `LmoEngine::new(params, sk_dir, species, x)` starts from Lewis orbitals; `forces_at(x)` moves to a geometry, makes one electronic step and returns the forces.
//!
//! Life of the objects: program and kernels are created once. Buffers have capacity; only `reserve` creates them (lists or supports outgrew the reserve), `stats` counts all of it.
//! A geometry within the lists: one write (positions), one synchronization with three reads (forces, charges after and before the step).
//! Stability: first-order orthogonalization (`push`) before every step restores C^T S C = 1; pull to the start orbitals and shorter steps on orbital tails (E45, E46); charge factor `cf` follows the correlation of successive charge errors (E48).
//! Failure is an error with its values, never a silent restart. Design: `doc/prokop/tasts/Localized_Orbitals/Rust_Engine_Design.md`.

use super::lmo_topology::{group, remap, AtomLists, Rows, Supports};
use super::omm_local::lewis_orbitals;
use super::sparse_forces::pack_sk_gpu;
use crate::core::error::{DftbError, Result};
use crate::io::load_sk_for_species;
use crate::methods::dftb::forces::{pack_repulsive_gpu, parse_all_repulsive};
use crate::methods::dftb::hamiltonian::SystemContext;
use crate::qmqm::gpu_runtime::{map_ocl_err, GpuRuntime};
use ocl::core::{self, ArgVal, Kernel, Mem};
use ocl::prm::Float4;
use ocl::OclPrm;
use std::time::Instant;

const HA: f64 = 27.211386;
const BOHR: f64 = 0.529177210903;
const ELEMS: [&str; 4] = ["H", "C", "N", "O"];
const VALENCE: [f32; 4] = [1.0, 4.0, 5.0, 6.0];
const FIVE: [f64; 5] = [1.65, -0.08, -0.77, 0.04, 0.16]; // weights of the last five geometries, same numbers in ol_start and ol_charge_start
const SCREEN: f32 = 0.341 * 1.3; // strength of the charge prediction in a jump step (E42)
const PARTS: usize = 256; // work-items of the dot products
const FROM_Y: u32 = 0x8000_0000;
const NO_WAIT: Option<&core::Event> = None;
const NO_EVENT: Option<&mut core::Event> = None;

fn ce(e: core::Error) -> DftbError { map_ocl_err(e.into()) }
fn bad<T>(m: String) -> Result<T> { Err(DftbError::InvalidInput(m)) }

macro_rules! names { ($(#[$m:meta])* $e:ident: $($n:ident),* $(,)?) => { $(#[$m])* #[derive(Debug, Clone, Copy, PartialEq, Eq)] pub enum $e { $($n),* } impl $e { const ALL: &'static [$e] = &[$($e::$n),*]; } } }
names!(/// Counts that set the size of buffers and launches.
    Cnt: N, Nb, Np, Nr, Npr, Nx, Ny, No, Nu, G, Job);
names!(/// Device buffers (names as in lmo_cl.py).
    B: Xyz, Xold, Species, Norb, Onsite, Q0, Zero, Th, Meta, Parm, Ctrl, Roff, Rec, Gtab,
    Row, Col, Brow, Hdiag, Pairs, PairsK, Rpairs, Fp, Fl, Gp, Gl, Nrow, Ncol, Prs, Prow,
    Xrow, Xblk, Yblk, Orow, Oblk, Up, Mir, PosX, PosY, PosO, PosA, Arow, Ablk, Job, Ywork, Nog, From,
    H0, S, H, D, W, Gam, Pf, Pfr, Per, Gf, Fn, Fs, Fr, Fd, Ft, Rot, Pan, Pbn, Oan, Tb, Gp10, Pm,
    C, C2, Cref, Cref2, Hist, Hist2, Xa, Qb, HC3, HF3, Res, X, Rm, Lm, M, Wx, SC, HC, U, SX, E, Wy,
    R, A, L, T, K, Bc, Eg, Sh, Hd, Nrm, Dq, Dq1, Nq, Qs, Dv, V, Qh, Part, Mix, Dummy);
/// Work buffers: 32-bit words per item. Everything else is sized by the data put into it.
const WORK: &[(B, Cnt, usize)] = &[(B::Xyz, Cnt::N, 4), (B::Xold, Cnt::N, 4), (B::Zero, Cnt::N, 1), (B::Gf, Cnt::N, 4), (B::Fn, Cnt::N, 4), (B::Fs, Cnt::N, 4), (B::Fr, Cnt::N, 4), (B::Fd, Cnt::N, 4), (B::Ft, Cnt::N, 4), (B::Rot, Cnt::N, 12), (B::Pan, Cnt::N, 32), (B::Pbn, Cnt::N, 32), (B::Oan, Cnt::N, 8), (B::Tb, Cnt::N, 8), (B::Hd, Cnt::N, 4),
    (B::Dq, Cnt::N, 1), (B::Dq1, Cnt::N, 1), (B::Nq, Cnt::N, 1), (B::Qs, Cnt::N, 1), (B::Dv, Cnt::N, 1), (B::V, Cnt::N, 1), (B::Qh, Cnt::N, 5), (B::H0, Cnt::Nb, 16), (B::S, Cnt::Nb, 16), (B::H, Cnt::Nb, 16), (B::D, Cnt::Nb, 16), (B::W, Cnt::Nb, 16), (B::Nrm, Cnt::Nb, 2), (B::Pf, Cnt::Np, 8), (B::Pfr, Cnt::Nr, 4), (B::Per, Cnt::Nr, 1), (B::Gp10, Cnt::Npr, 10), (B::Pm, Cnt::Npr, 32),
    (B::C, Cnt::Nx, 16), (B::Cref, Cnt::Nx, 16), (B::Hist, Cnt::Nx, 80), (B::Xa, Cnt::Nx, 16), (B::Qb, Cnt::Nx, 1), (B::HC3, Cnt::Nx, 48), (B::HF3, Cnt::Nx, 48), (B::Res, Cnt::Nx, 16), (B::X, Cnt::Nx, 16), (B::Rm, Cnt::Nx, 16), (B::Lm, Cnt::Nx, 16), (B::M, Cnt::Nx, 8), (B::Wx, Cnt::Nx, 8),
    (B::SC, Cnt::Ny, 16), (B::HC, Cnt::Ny, 16), (B::U, Cnt::Ny, 16), (B::SX, Cnt::Ny, 16), (B::E, Cnt::Ny, 16), (B::Wy, Cnt::Ny, 8), (B::R, Cnt::No, 16), (B::A, Cnt::No, 16), (B::L, Cnt::No, 16), (B::T, Cnt::No, 16), (B::K, Cnt::No, 16), (B::Bc, Cnt::No, 16), (B::Eg, Cnt::G, 4), (B::Sh, Cnt::G, 4)];

names!(/// Arrays of the network, in the order of the parameter file: (name in PyTorch, length) in NET.
    Wt: Emb, Inp0w, Inp0b, Inp2w, Inp2b, Pair0w, Pair0b, Pair2w, Pair2b, Pair4w, Pair4b, Orb0w, Orb0b, Orb2w, Orb2b, Orb4w, Orb4b, Bnet0w, Bnet0b, Bnet2w, Bnet2b, Bnet4w, Bnet4b);
const NET: [(&str, usize); 23] = [("emb", 128), ("inp.0.weight", 1088), ("inp.0.bias", 32), ("inp.2.weight", 1024), ("inp.2.bias", 32), ("pair.0.weight", 2688), ("pair.0.bias", 32), ("pair.2.weight", 1024), ("pair.2.bias", 32), ("pair.4.weight", 320), ("pair.4.bias", 10),
    ("orb.0.weight", 296), ("orb.0.bias", 8), ("orb.2.weight", 64), ("orb.2.bias", 8), ("orb.4.weight", 16), ("orb.4.bias", 2), ("bnet.0.weight", 80), ("bnet.0.bias", 16), ("bnet.2.weight", 256), ("bnet.2.bias", 16), ("bnet.4.weight", 32), ("bnet.4.bias", 2)];

/// The 14 numbers (element x {s, p} x {constant, slope}) and two networks of the same shape: near the solution, cold start (E50). Written by `scripts/LBO_ML/export_lmo.py params`.
pub struct LmoParams { theta: [f32; 16], near: Vec<f32>, cold: Vec<f32> }

impl LmoParams {
    pub fn load(path: &str) -> Result<Self> {
        let raw = std::fs::read(path).map_err(|e| DftbError::InvalidInput(format!("LmoParams::load {path}: {e}")))?; let n: usize = NET.iter().map(|e| e.1).sum();
        if raw.len() != 4 * (16 + 2 * n) { return bad(format!("LmoParams::load {path}: {} bytes, expected {} (16 numbers and two networks of {n})", raw.len(), 4 * (16 + 2 * n))); }
        let v: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        if let Some(i) = v.iter().position(|x| !x.is_finite()) { return bad(format!("LmoParams::load {path}: number {i} is {}", v[i])); }
        let mut theta = [0.0; 16]; theta.copy_from_slice(&v[..16]); Ok(Self { theta, near: v[16..16 + n].to_vec(), cold: v[16 + n..].to_vec() })
    }
}

/// Settings; the defaults are those of E46 - E50.
#[derive(Debug, Clone)]
pub struct LmoConfig {
    /// Energy limit of the supports [eV]: an atom enters an orbital above `eps`, leaves below `leave * eps`.
    pub eps: f32, pub leave: f32,
    /// Limit of overlap (and coupling / 10 eV) of the kept orbital pairs.
    pub pair_tol: f32,
    /// Reach of H0 and S and extra length of all lists [Å].
    pub rcut: f64, pub skin: f64,
    /// Pull to the start orbitals per geometry; shortening of the step on orbital tails; start value of the charge factor, its change per geometry and its limits.
    pub pull: f32, pub tail: f32, pub cf: f64, pub adapt: f64, pub cf_range: (f64, f64),
    /// Cold start: radius of the first supports [Å], pushes before the first step and before every step, steps that begin with new supports, least and largest number of steps, largest residual block at the end [eV].
    /// No growth in step 1: the residual of the raw Lewis orbitals adds a third more blocks (stacks) that never leave, at the same accuracy.
    pub r_start: f64, pub push_first: usize, pub push_cold: usize, pub grow: Vec<usize>, pub steps: (usize, usize), pub stop: f32,
    pub threads: usize,
    /// Work-group size of the kernels with one item per block, pair or atom. Small groups spread small systems over all compute units.
    pub group: usize,
}
impl Default for LmoConfig { fn default() -> Self { Self { eps: 1e-5, leave: 0.25, pair_tol: 3e-4, rcut: 5.35, skin: 0.4, pull: 0.01, tail: 0.35, cf: 0.6, adapt: 0.1, cf_range: (0.2, 0.6), r_start: 3.0, push_first: 6, push_cold: 3, grow: vec![2, 3, 5, 8], steps: (5, 10), stop: 0.02, threads: 8, group: 32 } } }

/// What was created and done so far. `buffers` must not change between geometries unless `rebuilds` does.
#[derive(Debug, Clone, Default)]
pub struct LmoStats { pub buffers: usize, pub kernels: usize, pub launches: usize, pub syncs: usize, pub geometries: usize, pub predicted: usize, pub rebuilds: usize, pub ms_lists: f64, pub ms_supports: f64, pub cold_steps: usize, pub cold_ms: f64, pub residual: f32,
    /// Last geometry: host time until everything is launched, and all of it [ms].
    pub ms_launch: f64, pub ms_all: f64 }

/// Kernel argument: buffer, network array, count, or a number. Numbers that change from launch to launch are given to `run`.
#[derive(Debug, Clone, Copy)]
enum Ar { B(B), W(Wt), C(Cnt), U(u32), I(i32), F(f32), V([f32; 4]) }
/// Launch: count x work-group size; 32 work-items per job; fixed; the square of the atoms.
#[derive(Debug, Clone, Copy)]
enum Size { Items(Cnt, usize), Jobs, Fixed(usize, usize), Square }

names!(/// Launches. The same kernel with other buffers is another kernel object, so nothing but changing numbers is set in the loop.
    K: Diag, Assemble, Gamma, Turn, Start, Pull, ChargeStart, OrderC, OrderX, ApplySC, ApplyHC, ApplySX, OverlapR, ProjectA, MixPush, Push, PotNq, PotDq, Ham, Apply2, Project2, MulRA, LinK, Residual, ResidualY,
    AtomsNq, AtomsDq, NetPairs, NetBlocks, Groups, Orbitals, Couple, MixStep, Step, Dots, Solve, Mix, ChargeBlocks, Charges, ChargeNext, Shift, RightU, RightE, Density, GammaForce, Contract, Repulsion, Gather,
    Pauli, Predict, OverlapChange, Moved, ChargesMoved, PotAdd, ChargeSum, Levels, NormsH0, NormsH, WeighX, WeighY, CarryC, CarryCref, CarryHist, Largest);

use self::B as Bu; // inside `launches` B is the argument kind
fn launches(nc: u32, max_int: u32, tail: f32, pull: f32, wg: usize) -> Vec<(K, &'static str, Size, Vec<Ar>)> {
    use {Ar::*, Cnt::*, Size::*, Bu as b, Wt as w}; let en = V([-8.0, 1.0 / 8.0, 0.01, 0.0]); let tap = V([0.0; 4]);
    let it = |c| Items(c, wg); let net = |v: &[Wt]| v.iter().map(|&x| W(x)).collect::<Vec<_>>(); let cat = |a: Vec<Ar>, m: Vec<Ar>, z: Vec<Ar>| [a, m, z].concat();
    let apply = |v, y| vec![C(G), B(b::Job), B(b::Ywork), B(b::PosA), B(b::Row), B(b::Col), B(v), B(b::Xa), B(y)]; let project = |y, p, one| vec![C(Nu), C(N), B(b::Up), B(b::Xrow), B(b::Xblk), B(b::PosY), B(b::C), B(y), B(p), I(one), B(b::Nog)];
    let resid = |c, blk, k, o| vec![C(c), C(N), B(blk), B(b::Orow), B(b::Oblk), B(b::PosY), B(b::HC), B(b::SC), B(b::R), B(k), B(o)]; let mix = |net| vec![C(Nx), C(N), B(b::Xblk), B(b::Orow), B(b::Oblk), B(b::PosX), B(b::Res), B(b::Bc), I(net), B(b::C), B(b::R), B(b::Rm), B(b::Lm)];
    let right = |k, f, o| vec![C(Ny), C(N), B(b::Yblk), B(b::Orow), B(b::Oblk), B(b::PosX), B(b::C), B(k), F(f), B(o)]; let pot = |q| vec![C(N), B(b::Gam), B(q), B(b::V)]; let charges = |q0, o| vec![C(N), B(b::Arow), B(b::Ablk), B(b::Qb), B(q0), B(o)];
    let atoms = |q| cat(vec![C(N), B(b::Species), B(q), B(b::V), B(b::Xyz), B(b::Row), B(b::Col)], net(&[w::Emb, w::Inp0w, w::Inp0b, w::Inp2w, w::Inp2b, w::Pair0w, w::Orb0w]), vec![B(b::Pan), B(b::Pbn), B(b::Oan), B(b::Tb)]);
    let weigh = |c, blk, p, ask, x, o| vec![C(c), B(blk), B(b::Norb), B(b::Nog), B(b::Hd), B(b::Eg), B(p), I(ask), B(x), B(o)]; let carry = |s, p, q| vec![C(Nx), U(0), U(s), B(b::From), B(p), B(b::U), B(q)]; // argument 1 = number of blocks before
    vec![
        // geometry
        (K::Diag, "hs_diag", Items(N, 32), vec![C(N), B(b::Hdiag), B(b::Norb), B(b::Onsite), B(b::H0), B(b::S), U(0)]),
        (K::Assemble, "hs_assemble", Items(Np, 32), vec![C(Np), B(b::Pairs), B(b::Xyz), B(b::Species), B(b::Norb), U(4), B(b::Meta), B(b::Parm), B(b::Ctrl), U(nc), tap, B(b::H0), B(b::S), U(0), U(0)]),
        (K::Gamma, "ol_gamma", Square, vec![C(N), B(b::Xyz), B(b::Species), B(b::Gtab), B(b::Gam)]),
        (K::Turn, "ol_turn", it(N), vec![C(N), B(b::Nrow), B(b::Ncol), B(b::Xold), B(b::Xyz), B(b::Rot)]),
        (K::Start, "ol_start", it(Nx), vec![C(Nx), B(b::Xblk), B(b::Rot), U(0), I(0), B(b::Hist), B(b::C)]), // 3 slot, 4 five frames
        (K::Pull, "ol_pull", it(Nx), vec![C(Nx), B(b::Xblk), B(b::Rot), F(pull), B(b::Cref), B(b::C)]),
        (K::ChargeStart, "ol_charge_start", it(N), vec![C(N), U(0), I(0), B(b::Qs), B(b::Qh), B(b::Nq)]), // 1 slot, 2 five frames
        // products, orthogonalization, Hamiltonian
        (K::OrderC, "os_atom_order", it(Nx), vec![C(Nx), B(b::Ablk), B(b::C), B(b::Xa)]), (K::OrderX, "os_atom_order", it(Nx), vec![C(Nx), B(b::Ablk), B(b::X), B(b::Xa)]),
        (K::ApplySC, "os_apply", Jobs, apply(b::S, b::SC)), (K::ApplyHC, "os_apply", Jobs, apply(b::H, b::HC)), (K::ApplySX, "os_apply", Jobs, apply(b::S, b::SX)),
        (K::OverlapR, "os_project", it(Nu), project(b::SC, b::R, 1)), (K::ProjectA, "os_project", it(Nu), project(b::HC, b::A, 0)),
        (K::MixPush, "ol_mix", it(Nx), mix(0)), (K::Push, "ol_push", it(Nx), vec![C(Nx), B(b::Lm), B(b::C)]),
        (K::PotNq, "os_potential", it(N), pot(b::Nq)), (K::PotDq, "os_potential", it(N), pot(b::Dq)), (K::Ham, "os_hamiltonian", it(Nb), vec![C(Nb), B(b::Brow), B(b::Col), B(b::H0), B(b::S), B(b::V), B(b::H)]),
        (K::Apply2, "ol_apply2", Jobs, vec![C(G), B(b::Job), B(b::Ywork), B(b::PosA), B(b::Row), B(b::Col), B(b::H), B(b::S), B(b::Xa), B(b::HC), B(b::SC)]),
        (K::Project2, "ol_project2", it(Nu), vec![C(Nu), C(N), B(b::Up), B(b::Xrow), B(b::Xblk), B(b::PosY), B(b::C), B(b::HC), B(b::SC), B(b::Nog), B(b::A), B(b::R)]),
        (K::MulRA, "os_multiply", it(No), vec![C(No), C(G), B(b::Oblk), B(b::Orow), B(b::PosO), B(b::R), B(b::A), B(b::A), B(b::L)]), (K::LinK, "os_lin", it(No), vec![C(No), B(b::Mir), F(2.0), B(b::L), F(-1.0), B(b::A), I(1), B(b::K)]), // K = A + R A + A R
        (K::Residual, "os_residual", it(Nx), resid(Nx, b::Xblk, b::K, b::Res)), (K::ResidualY, "os_residual", it(Ny), resid(Ny, b::Yblk, b::K, b::E)),
        // network and step
        (K::AtomsNq, "ol_atoms", it(N), atoms(b::Nq)), (K::AtomsDq, "ol_atoms", it(N), atoms(b::Dq)),
        (K::NetPairs, "ol_pairs", it(Npr), cat(vec![C(Npr), B(b::Prs), B(b::Xyz), B(b::H0), B(b::S), B(b::Pan), B(b::Pbn)], net(&[w::Pair0w, w::Pair0b, w::Pair2w, w::Pair2b, w::Pair4w, w::Pair4b]), vec![B(b::Gp10)])),
        (K::NetBlocks, "ol_pair_blocks", it(Npr), vec![C(Npr), B(b::Prs), B(b::Xyz), B(b::Norb), B(b::Gp10), B(b::Pm)]),
        (K::Groups, "ol_groups", it(G), vec![C(G), B(b::Xrow), B(b::PosO), B(b::C), B(b::A), B(b::Eg), B(b::Sh)]),
        (K::Orbitals, "ol_orbitals", it(Nx), cat(vec![C(Nx), B(b::Xblk), B(b::C), B(b::Eg), B(b::Sh), B(b::Th), en, I(1), B(b::Oan), B(b::Tb)], net(&[w::Orb0w, w::Orb0b, w::Orb2w, w::Orb2b, w::Orb4w, w::Orb4b]), vec![B(b::M)])),
        (K::Couple, "ol_couple", it(No), cat(vec![C(No), B(b::Oblk), B(b::A), B(b::R), B(b::Eg)], net(&[w::Bnet0w, w::Bnet0b, w::Bnet2w, w::Bnet2b, w::Bnet4w, w::Bnet4b]), vec![B(b::Bc)])),
        (K::MixStep, "ol_mix", it(Nx), mix(1)),
        (K::Step, "ol_apply", it(Nx), vec![C(Nx), C(N), B(b::Xblk), B(b::Prow), B(b::Prs), B(b::PosX), B(b::Eg), B(b::M), B(b::Pm), B(b::Rm), B(b::Lm), B(b::C), I(1), U(0), B(b::HC3), B(b::HF3), I(0), B(b::Dummy), B(b::Dummy), F(tail)]), // 13 slot
        (K::Dots, "os_mix_dots", Fixed(PARTS, 64), vec![U(PARTS as u32), C(Nx), I(0), I(0), B(b::HC3), B(b::HF3), B(b::Part)]), (K::Solve, "os_mix_solve", Fixed(1, 1), vec![U(PARTS as u32), I(0), B(b::Part), B(b::Mix)]), (K::Mix, "os_mix", it(Nx), vec![C(Nx), I(0), I(0), B(b::HF3), B(b::Mix), B(b::C)]),
        // charges, density, forces
        (K::ChargeBlocks, "os_charge_blocks", it(Nx), vec![C(Nx), C(N), B(b::Xblk), B(b::Orow), B(b::Oblk), B(b::PosY), B(b::C), B(b::SC), B(b::R), B(b::Qb)]), (K::Charges, "os_charges", it(N), charges(b::Q0, b::Dq)),
        (K::ChargeNext, "ol_charge_next", it(N), vec![C(N), B(b::Gam), B(b::Dq), B(b::Nq), F(0.0), B(b::Qs), B(b::Dv), B(b::V)]), // 4 charge factor
        (K::Shift, "ol_project_shift", it(Nu), vec![C(Nu), C(N), B(b::Up), B(b::Xrow), B(b::Xblk), B(b::PosY), B(b::C), B(b::HC), B(b::SC), B(b::Dv), B(b::A)]),
        (K::RightU, "os_right", it(Ny), right(b::R, 1.0, b::U)), (K::RightE, "os_right", it(Ny), right(b::K, 0.0, b::E)),
        (K::Density, "os_density", it(Nb), vec![C(Nb), C(N), B(b::Brow), B(b::Col), B(b::Arow), B(b::Ablk), B(b::PosY), B(b::C), B(b::U), B(b::E), B(b::D), B(b::W)]),
        (K::GammaForce, "ol_gamma_force", it(N), vec![C(N), B(b::Xyz), B(b::Species), B(b::Gtab), B(b::Dq), B(b::Gf)]),
        (K::Contract, "hs_contract", Items(Np, 32), vec![C(Np), B(b::Pairs), B(b::PairsK), B(b::Xyz), B(b::Species), B(b::Norb), U(4), B(b::Meta), B(b::Parm), B(b::Ctrl), U(nc), tap, B(b::D), B(b::W), B(b::V), B(b::Pf), U(0), U(0), U(0)]),
        (K::Repulsion, "rep_eval", Items(Nr, 32), vec![C(Nr), B(b::Rpairs), B(b::Xyz), B(b::Species), U(4), B(b::Roff), U(max_int), B(b::Rec), B(b::Pfr), B(b::Per), U(0)]),
        (K::Gather, "force_gather", Items(N, 32), vec![C(N), B(b::Fp), B(b::Fl), B(b::Pf), B(b::Gp), B(b::Gl), B(b::Pfr), B(b::Gf), B(b::Fn), B(b::Fs), B(b::Fr), B(b::Fd), B(b::Ft), C(Np), C(Nr)]),
        // jump step: charges from the orbitals and their predicted change (E42, E46)
        (K::Pauli, "ol_pauli", it(No), vec![C(No), C(G), B(b::Oblk), B(b::PosO), B(b::A), B(b::R), B(b::K)]),
        (K::Predict, "os_diag_step", it(Nx), vec![C(Nx), C(G), B(b::Xblk), B(b::PosO), B(b::C), B(b::R), B(b::A), B(b::Res), B(b::Th), en, F(0.0), F(0.0), B(b::X)]),
        (K::OverlapChange, "os_overlap_change", it(Nu), vec![C(Nu), C(N), B(b::Up), B(b::Xrow), B(b::Xblk), B(b::PosY), B(b::X), B(b::SC), B(b::T)]),
        (K::Moved, "os_moved_blocks", it(Nx), vec![C(Nx), C(N), B(b::Xblk), B(b::Orow), B(b::Oblk), B(b::PosY), B(b::C), B(b::X), B(b::SC), B(b::SX), B(b::R), B(b::T), B(b::Qb)]),
        (K::ChargesMoved, "os_charges", it(N), charges(b::Zero, b::Dq1)), (K::PotAdd, "os_potential_add", it(N), vec![C(N), B(b::Gam), B(b::Dq1), F(SCREEN), B(b::V)]), (K::ChargeSum, "ol_charge_sum", it(N), vec![C(N), B(b::Dq), B(b::Dq1), F(SCREEN), B(b::Nq)]),
        // new supports, cold start
        (K::Levels, "ol_levels", it(N), vec![C(N), B(b::Hdiag), B(b::H), B(b::Hd)]), (K::NormsH0, "ol_norms", it(Nb), vec![C(Nb), B(b::S), B(b::H0), B(b::Nrm)]), (K::NormsH, "ol_norms", it(Nb), vec![C(Nb), B(b::S), B(b::H), B(b::Nrm)]),
        (K::WeighX, "ol_weigh", it(Nx), weigh(Nx, b::Xblk, b::C, 0, b::Dummy, b::Wx)), (K::WeighY, "ol_weigh", it(Ny), weigh(Ny, b::Yblk, b::E, 1, b::U, b::Wy)),
        (K::CarryC, "ol_carry", it(Nx), carry(1, b::C, b::C2)), (K::CarryCref, "ol_carry", it(Nx), carry(1, b::Cref, b::Cref2)), (K::CarryHist, "ol_carry", it(Nx), carry(5, b::Hist, b::Hist2)),
        (K::Largest, "ol_largest", Fixed(PARTS, 64), vec![U(PARTS as u32), C(Nx), B(b::Res), B(b::Part)]),
    ]
}

/// s(r) = 1 - r gamma(r), short-range part of the charge interaction; a, b = 3.2 U [Ha], r [Bohr].
fn gamma_short(a: f64, b: f64, r: f64) -> f64 {
    if (a - b).abs() < 1e-4 { let t = 0.5 * (a + b) * r; return (-t).exp() * (1.0 + 0.6875 * t + 0.1875 * t * t + t.powi(3) / 48.0); }
    let d = a * a - b * b; let f = |a: f64, b: f64, d: f64| (-a * r).exp() * (0.5 * b.powi(4) * a / (d * d) * r - (b.powi(6) - 3.0 * b.powi(4) * a * a) / d.powi(3)); f(a, b, d) + f(b, a, -d)
}

struct Call { k: Kernel, name: &'static str, size: Size, args: Vec<Ar>, global: usize, local: usize }

pub struct LmoEngine {
    rt: GpuRuntime, cfg: LmoConfig, buf: Vec<(Mem, usize)>, net: [Vec<Mem>; 2], cold_net: bool, calls: Vec<Call>, cnt: [usize; 11], dmax: usize, n: usize,
    sp: Vec<usize>, rrep: [[f64; 4]; 4], lists: AtomLists, sup: Supports, homes: Vec<Vec<u32>>, orbs: Vec<Vec<usize>>,
    xs: [Vec<[f64; 3]>; 5], n_xs: usize, slot: usize, good: bool, it: usize, fresh_geometry: bool, cf: f64, rho: Vec<f64>, have_rho: bool, ready: bool,
    prof: Option<Vec<(f64, usize)>>, t0: Instant, h_xyz: Vec<f32>, h_f: Vec<f32>, h_dq: Vec<f32>, h_nq: Vec<f32>, f: Vec<[f64; 3]>, pub stats: LmoStats,
}

impl LmoEngine {
    pub fn new(rt: GpuRuntime, p: &LmoParams, sk_dir: &str, species: &[String], x: &[[f64; 3]], cfg: LmoConfig) -> Result<Self> {
        let t = Instant::now(); let lap = |w: &str| log::info!("lmo_engine: {w} ready after {:.0} ms", t.elapsed().as_secs_f64() * 1e3); rt.require_nvidia()?; let n = species.len(); if n == 0 || x.len() != n { return bad(format!("LmoEngine::new: {n} species, {} positions", x.len())); }
        let sp = species.iter().enumerate().map(|(i, s)| ELEMS.iter().position(|e| e == s).ok_or_else(|| DftbError::InvalidInput(format!("LmoEngine::new: atom {i} is {s}, the network knows {ELEMS:?}")))).collect::<Result<Vec<_>>>()?;
        // tables of all four elements in the order the network knows, energies in eV
        let el: Vec<String> = ELEMS.iter().map(|s| s.to_string()).collect(); let sk = load_sk_for_species(sk_dir, &el)?; let ctx = SystemContext::from_sk_data(&sk, &el)?; let need: Vec<(u8, u8)> = (0..4).flat_map(|a| (a..4).map(move |b| (a, b))).collect();
        let mut pk = pack_sk_gpu(&ctx, &need)?; let nc = pk.max_ctrl; for q in 0..16 { for v in &mut pk.ctrl[q * 8 * nc..(q * 8 + 4) * nc] { *v = (*v as f64 * HA) as f32; } }
        let mut rep = parse_all_repulsive(sk_dir, &el, 4)?; let mut rrep = [[0.0; 4]; 4];
        for (q, r) in rep.iter_mut().enumerate() { if let Some(r) = r { r.exp_coeffs[1] += HA.ln(); r.exp_coeffs[2] *= HA; r.sp_coeffs.iter_mut().flatten().for_each(|v| *v *= HA); r.sp_last_coeffs.iter_mut().for_each(|v| *v *= HA); rrep[q / 4][q % 4] = r.cutoff * BOHR; } }
        for a in 0..4 { for b in 0..4 { if rrep[a][b] == 0.0 { rrep[a][b] = rrep[b][a]; } } }
        let (roff, rec, max_int) = pack_repulsive_gpu(&rep, 4, &el)?; let u: Vec<f64> = ctx.species_onsite.iter().map(|o| o.u_hubbard).collect(); let on = |k: usize| { let o = ctx.species_onsite[k]; let p = if k == 0 { 0.0 } else { o.e_p * HA } as f32; [(o.e_s * HA) as f32, p, p, p] };
        let mut gtab = vec![0f32; 16 * 512 * 2]; for q in 0..16 { let s = |r| gamma_short(3.2 * u[q / 4], 3.2 * u[q % 4], r); for i in 0..512 { let r = 0.05 * i as f64; gtab[(q * 512 + i) * 2] = s(r) as f32; gtab[(q * 512 + i) * 2 + 1] = ((s(r + 1e-4) - s(r - 1e-4)) / 2e-4 * 0.05) as f32; } }

        lap("tables"); let lists = AtomLists::new(&sp, x, cfg.rcut, &rrep, cfg.skin)?; let dmax = lists.max_neighbours() + 12;
        let src = [include_str!("sparse_hs.cl"), include_str!("sparse_gamma.cl"), include_str!("omm_sparse.cl"), include_str!("omm_learned.cl")].concat();
        let prog = ocl::Program::builder().devices(rt.device().clone()).src(src).cmplr_opt(format!("-DDFAC=1.0f -DPUSH=1.0f -DDEAD=0.0f -DSTEP=1.0f -DDMAX={dmax} -cl-mad-enable -cl-fast-relaxed-math")).build(rt.context()).map_err(map_ocl_err)?; lap("program");
        let table = launches(nc as u32, max_int as u32, cfg.tail, cfg.pull, cfg.group); if table.len() != K::ALL.len() { return bad(format!("LmoEngine::new: {} launches defined, {} names", table.len(), K::ALL.len())); }
        let mut calls: Vec<Option<Call>> = K::ALL.iter().map(|_| None).collect(); for (k, name, size, args) in table { calls[k as usize] = Some(Call { k: core::create_kernel(prog.as_core(), name).map_err(ce)?, name, size, args, global: 0, local: 0 }); }
        let calls = calls.into_iter().zip(K::ALL).map(|(c, k)| c.ok_or_else(|| DftbError::InvalidInput(format!("LmoEngine::new: launch {k:?} is not defined")))).collect::<Result<Vec<_>>>()?;
        let new_buf = |words: usize| unsafe { core::create_buffer::<_, u32>(rt.context().as_core(), core::MEM_READ_WRITE, words, None) }.map_err(ce);
        let buf = B::ALL.iter().map(|_| Ok((new_buf(1)?, 1))).collect::<Result<Vec<_>>>()?;
        let put_net = |w: &[f32]| { let mut o = 0; NET.iter().map(|&(_, l)| { o += l; unsafe { core::create_buffer(rt.context().as_core(), core::MEM_READ_WRITE | core::MEM_COPY_HOST_PTR, l, Some(&w[o - l..o])) }.map_err(ce) }).collect::<Result<Vec<_>>>() }; let net = [put_net(&p.near)?, put_net(&p.cold)?];
        let stats = LmoStats { buffers: buf.len() + 2 * NET.len(), kernels: calls.len(), ..Default::default() };
        let mut s = Self { rt, cfg, buf, net, cold_net: false, calls, cnt: [1; 11], dmax, n, sp, rrep, lists: AtomLists::default(), sup: Supports::default(), homes: vec![], orbs: vec![], xs: Default::default(), n_xs: 0, slot: 0, good: false, it: 0, fresh_geometry: true, cf: 0.0, rho: vec![0.0; n], have_rho: false, ready: false, prof: None, t0: Instant::now(), h_xyz: vec![0.0; 4 * n], h_f: vec![0.0; 4 * n], h_dq: vec![0.0; n], h_nq: vec![0.0; n], f: vec![[0.0; 3]; n], stats };
        s.xs = std::array::from_fn(|_| x.to_vec()); s.cnt[Cnt::N as usize] = n; for i in 0..n { s.h_xyz[4 * i + 3] = u[s.sp[i]] as f32; }
        let at = |f: &dyn Fn(usize) -> f32| -> Vec<f32> { s.sp.iter().map(|&k| f(k)).collect() }; let (q0, onsite) = (at(&|k| VALENCE[k]), s.sp.iter().flat_map(|&k| on(k)).collect::<Vec<f32>>()); let th: Vec<f32> = s.sp.iter().flat_map(|&k| p.theta[4 * k..4 * k + 4].to_vec()).collect(); let (z, no): (Vec<u32>, Vec<u32>) = s.sp.iter().map(|&k| (k as u32, if k == 0 { 1 } else { 4 })).unzip();
        s.put(B::Q0, &q0)?; s.put(B::Onsite, &onsite)?; s.put(B::Th, &th)?; s.put(B::Species, &z)?; s.put(B::Norb, &no)?; s.put(B::Meta, &pk.meta)?; s.put(B::Parm, &pk.parm)?; s.put(B::Ctrl, &pk.ctrl)?; s.put(B::Roff, &roff)?; s.put(B::Rec, &rec)?; s.put(B::Gtab, &gtab)?;
        s.reserve(B::Gam, n * n)?; s.reserve(B::Part, 8 * PARTS)?; s.reserve(B::Mix, 2)?; s.set_lists(lists)?; s.cold_start(species, x)?; Ok(s)
    }

    // ---- device ----
    fn mem(&self, b: B) -> &Mem { &self.buf[b as usize].0 }
    fn c(&self, c: Cnt) -> usize { self.cnt[c as usize] }
    /// Room for `words` 32-bit words, with 25 % reserve if a new buffer is needed. The contents are lost then.
    fn reserve(&mut self, b: B, words: usize) -> Result<()> {
        if self.buf[b as usize].1 >= words { return Ok(()); }
        let w = words + words / 4 + 16; log::debug!("lmo_engine: buffer {b:?} {} -> {w} words", self.buf[b as usize].1); self.buf[b as usize] = (unsafe { core::create_buffer::<_, u32>(self.rt.context().as_core(), core::MEM_READ_WRITE, w, None) }.map_err(ce)?, w); self.stats.buffers += 1; Ok(())
    }
    fn write<T: OclPrm>(&self, b: B, v: &[T]) -> Result<()> { if v.is_empty() { return Ok(()); } unsafe { core::enqueue_write_buffer(self.rt.queue().as_core(), self.mem(b), true, 0, v, NO_WAIT, NO_EVENT) }.map_err(ce) }
    fn put<T: OclPrm>(&mut self, b: B, v: &[T]) -> Result<()> { self.reserve(b, std::mem::size_of_val(v) / 4)?; self.write(b, v) }
    fn read<T: OclPrm>(&mut self, b: B, n: usize) -> Result<Vec<T>> { let mut v = vec![T::default(); n]; if n > 0 { unsafe { core::enqueue_read_buffer(self.rt.queue().as_core(), self.mem(b), true, 0, &mut v, NO_WAIT, NO_EVENT) }.map_err(ce)?; } self.stats.syncs += 1; Ok(v) }
    fn copy(&self, from: B, to: B, words: usize) -> Result<()> { core::enqueue_copy_buffer::<u32, _, _, _>(self.rt.queue().as_core(), self.mem(from), self.mem(to), 0, 0, words, NO_WAIT, NO_EVENT).map_err(ce) }
    fn fill(&self, b: B, words: usize) -> Result<()> { core::enqueue_fill_buffer(self.rt.queue().as_core(), self.mem(b), 0f32, 0, words, NO_WAIT, NO_EVENT, None).map_err(ce) }
    fn set(&self, k: &Kernel, i: u32, a: Ar) -> Result<()> {
        match a { Ar::B(b) => core::set_kernel_arg(k, i, ArgVal::mem(self.mem(b))), Ar::W(w) => core::set_kernel_arg(k, i, ArgVal::mem(&self.net[self.cold_net as usize][w as usize])), Ar::C(c) => core::set_kernel_arg(k, i, ArgVal::scalar(&(self.c(c) as u32))), Ar::U(v) => core::set_kernel_arg(k, i, ArgVal::scalar(&v)), Ar::I(v) => core::set_kernel_arg(k, i, ArgVal::scalar(&v)), Ar::F(v) => core::set_kernel_arg(k, i, ArgVal::scalar(&v)), Ar::V(v) => core::set_kernel_arg(k, i, ArgVal::vector(&Float4::from(v))) }.map_err(ce)
    }
    /// All arguments and sizes of all kernels, after buffers or counts have changed. Creates nothing.
    fn bind(&mut self) -> Result<()> {
        for c in &self.calls { for (i, &a) in c.args.iter().enumerate() { self.set(&c.k, i as u32, a).map_err(|e| DftbError::InvalidInput(format!("lmo_engine::bind: {} argument {i} = {a:?}: {e}", c.name)))?; } }
        let cnt = self.cnt; for c in &mut self.calls { (c.global, c.local) = match c.size { Size::Items(k, w) => (cnt[k as usize].div_ceil(w) * w, w), Size::Jobs => (cnt[Cnt::Job as usize] * 32, 32), Size::Fixed(g, l) => (g, l), Size::Square => (cnt[Cnt::N as usize].div_ceil(32) * 32, 32) }; }
        Ok(())
    }
    /// Launch with the changing numbers `v` = (argument, value).
    fn run(&mut self, k: K, v: &[(u32, Ar)]) -> Result<()> {
        let c = &self.calls[k as usize]; for &(i, a) in v { self.set(&c.k, i, a)?; } if c.global == 0 { return Ok(()); }
        let (d, g, l) = if let Size::Square = c.size { (2, [c.global, c.global, 1], [32, 8, 1]) } else { (1, [c.global, 1, 1], [c.local, 1, 1]) };
        let t = if self.prof.is_some() { core::finish(self.rt.queue().as_core()).map_err(ce)?; Some(Instant::now()) } else { None };
        unsafe { core::enqueue_kernel(self.rt.queue().as_core(), &c.k, d, None, &g, Some(l), NO_WAIT, NO_EVENT) }.map_err(|e| DftbError::InvalidInput(format!("lmo_engine: launch {k:?} ({}, {g:?} / {l:?}): {}", c.name, ce(e))))?; self.stats.launches += 1;
        if let (Some(p), Some(t)) = (&mut self.prof, t) { core::finish(self.rt.queue().as_core()).map_err(ce)?; let e = &mut p[k as usize]; e.0 += t.elapsed().as_secs_f64() * 1e3; e.1 += 1; } Ok(())
    }
    fn go(&mut self, ks: &[K]) -> Result<()> { for &k in ks { self.run(k, &[])?; } Ok(()) }

    // ---- lists and supports ----
    fn size_work(&mut self) -> Result<()> { for &(b, c, w) in WORK { self.reserve(b, w * self.c(c).max(1))?; } self.bind() }
    fn set_lists(&mut self, l: AtomLists) -> Result<()> {
        if l.max_neighbours() > self.dmax { return bad(format!("lmo_engine: {} neighbours of one atom within {} Å, kernels compiled for {}: build a new engine at this geometry", l.max_neighbours(), self.cfg.rcut + self.cfg.skin, self.dmax)); }
        let k: Vec<i32> = l.pairs.iter().map(|p| p[2]).collect(); for (c, v) in [(Cnt::Nb, l.h.col.len()), (Cnt::Np, l.pairs.len()), (Cnt::Nr, l.rpairs.len()), (Cnt::Npr, l.prs.len())] { self.cnt[c as usize] = v; }
        self.put(B::Row, &l.h.ptr)?; self.put(B::Col, &l.h.col)?; self.put(B::Brow, &l.brow)?; self.put(B::Hdiag, &l.hdiag)?; self.put(B::Pairs, l.pairs.as_flattened())?; self.put(B::PairsK, &k)?; self.put(B::Rpairs, l.rpairs.as_flattened())?; self.put(B::Fp, &l.fp)?; self.put(B::Fl, &l.fl)?; self.put(B::Gp, &l.gp)?; self.put(B::Gl, &l.gl)?;
        self.put(B::Nrow, &l.turn.ptr)?; self.put(B::Ncol, &l.turn.col)?; self.put(B::Prs, l.prs.as_flattened())?; self.put(B::Prow, &l.prow)?; self.lists = l; Ok(())
    }
    fn set_supports(&mut self, s: Supports) -> Result<()> {
        let blk = |r: &Rows| -> Vec<u32> { (0..r.n()).flat_map(|i| r.row(i).iter().flat_map(move |&c| [i as u32, c])).collect() }; for (c, v) in [(Cnt::G, s.x.n()), (Cnt::Nx, s.x.col.len()), (Cnt::Ny, s.y.col.len()), (Cnt::No, s.o.col.len()), (Cnt::Nu, s.up.len()), (Cnt::Job, s.job.len())] { self.cnt[c as usize] = v; }
        self.put(B::Xrow, &s.x.ptr)?; self.put(B::Xblk, &blk(&s.x))?; self.put(B::Yblk, &blk(&s.y))?; self.put(B::Orow, &s.o.ptr)?; self.put(B::Oblk, &blk(&s.o))?; self.put(B::Up, s.up.as_flattened())?; self.put(B::Mir, &s.mir)?; self.put(B::PosX, &s.pos_x)?; self.put(B::PosY, &s.pos_y)?; self.put(B::PosO, &s.pos_o)?; self.put(B::PosA, &s.pos_a)?;
        self.put(B::Arow, &s.a.ptr)?; self.put(B::Ablk, s.ablk.as_flattened())?; self.put(B::Job, s.job.as_flattened())?; self.put(B::Ywork, s.ywork.as_flattened())?; self.sup = s; self.size_work()
    }
    /// Norms of the blocks of S and H on the host.
    fn norms(&mut self, k: K) -> Result<(Vec<f32>, Vec<f32>)> { self.run(k, &[])?; let v: Vec<f32> = self.read(B::Nrm, 2 * self.c(Cnt::Nb))?; Ok(v.chunks_exact(2).map(|q| (q[0], q[1])).unzip()) }

    /// New supports from the residual, and new lists around `x` if given; orbitals, start orbitals and (`history`) the last five geometries are carried over on the device.
    /// An atom enters an orbital if the coefficient that the residual asks for would lower the energy by more than `eps`; it leaves below `leave * eps`. Groups of orbitals stay.
    fn rebuild(&mut self, x: Option<&[[f64; 3]]>, leave: f32, history: bool) -> Result<()> {
        let t = Instant::now(); let eps = self.cfg.eps; self.go(&[K::ResidualY, K::Levels, K::Groups, K::WeighX, K::WeighY])?; let (nx0, ny0) = (self.c(Cnt::Nx), self.c(Cnt::Ny)); let (s, h) = self.norms(K::NormsH)?; let wx: Vec<f32> = self.read(B::Wx, 8 * nx0)?; let wy: Vec<f32> = self.read(B::Wy, 8 * ny0)?;
        if let Some(i) = wx.iter().chain(&wy).position(|v| !v.is_finite()) { return bad(format!("lmo_engine::rebuild {} at geometry {}: weight {i} of {} orbital and {} residual blocks not finite, the run had failed before", self.stats.rebuilds, self.stats.geometries, nx0, ny0)); }
        let (mut from, mut c, mut rows) = (Vec::with_capacity(nx0 + nx0 / 4), Vec::with_capacity(nx0 + nx0 / 4), Vec::with_capacity(self.sup.x.n()));
        for g in 0..self.sup.x.n() { // both supports are sorted, x is contained in y except for pairs without kept partner
            let mut v: Vec<(u32, u32)> = self.sup.x.range(g).filter(|&k| wx[8 * k + 4] > leave * eps || self.homes[g].contains(&self.sup.x.col[k])).map(|k| (self.sup.x.col[k], k as u32)).collect();
            v.extend(self.sup.y.range(g).filter(|&k| wy[8 * k + 4] > eps && self.sup.pos_x[g * self.n + self.sup.y.col[k] as usize] == super::lmo_topology::NONE).map(|k| (self.sup.y.col[k], k as u32 | FROM_Y))); v.sort_unstable();
            for &(_, f) in &v { let (w, k) = if f & FROM_Y != 0 { (&wy, (f & !FROM_Y) as usize) } else { (&wx, f as usize) }; c.push([wx_at(w, k, 0), wx_at(w, k, 1), wx_at(w, k, 2), wx_at(w, k, 3)]); from.push(f); }
            rows.push(v.into_iter().map(|e| e.0).collect::<Vec<u32>>());
        }
        let (mut s, mut h) = (s, h);
        if let Some(x) = x { let tl = Instant::now(); let l = AtomLists::new(&self.sp, x, self.cfg.rcut, &self.rrep, self.cfg.skin)?; (s, h) = (remap(&self.lists.h, &s, &l.h), remap(&self.lists.h, &h, &l.h)); self.stats.ms_lists += tl.elapsed().as_secs_f64() * 1e3; self.set_lists(l)?; }
        let sup = Supports::new(Rows::from_lists(&rows), &c, &self.lists.h, &s, &h, self.cfg.pair_tol, self.cfg.threads)?; let nx = sup.x.col.len(); self.put(B::From, &from)?;
        let mut mv = vec![(K::CarryC, B::C, B::C2, 16)]; if history { mv.extend([(K::CarryCref, B::Cref, B::Cref2, 16), (K::CarryHist, B::Hist, B::Hist2, 80)]); }
        for &(_, _, q, w) in &mv { self.reserve(q, w * nx)?; } self.cnt[Cnt::Nx as usize] = nx; self.bind()?; for &(k, ..) in &mv { self.run(k, &[(1, Ar::U(nx0 as u32))])?; }
        self.rt.queue().finish().map_err(map_ocl_err)?; for (_, p, q, _) in mv { self.buf.swap(p as usize, q as usize); } self.set_supports(sup)?; self.stats.rebuilds += 1; self.stats.ms_supports += t.elapsed().as_secs_f64() * 1e3; Ok(())
    }

    /// Orbitals `c0` [16 numbers per block of `x`] with their supports and groups, history empty.
    fn install(&mut self, x: Rows, c0: &[f32], nog: &[u32], s: &[f32], h: &[f32]) -> Result<()> {
        let c: Vec<[f32; 4]> = c0.chunks_exact(16).map(|b| std::array::from_fn(|j| (0..4).map(|r| b[4 * r + j] * b[4 * r + j]).sum::<f32>().sqrt())).collect(); let sup = Supports::new(x, &c, &self.lists.h, s, h, self.cfg.pair_tol, self.cfg.threads)?; self.put(B::Nog, nog)?; self.set_supports(sup)?;
        self.write(B::C, c0)?; self.write(B::Cref, c0)?; self.fill(B::Hist, 80 * self.c(Cnt::Nx))?; self.fill(B::Qh, 5 * self.n)?; self.fill(B::Zero, self.n)
    }

    // ---- electronic structure ----
    fn assemble(&mut self) -> Result<()> { let w = 16 * self.c(Cnt::Nb); self.fill(B::H0, w)?; self.fill(B::S, w)?; self.go(&[K::Diag, K::Assemble, K::Gamma]) } // pairs beyond the tables are not written, hence the fill
    /// C += 1/2 C (1 - C^T S C), first-order orthogonalization inside the supports.
    fn push(&mut self, n: usize) -> Result<()> { for _ in 0..n { self.go(&[K::OrderC, K::ApplySC, K::OverlapR, K::MixPush, K::Push])?; } Ok(()) }
    fn charges(&mut self) -> Result<()> { self.go(&[K::OrderC, K::ApplySC, K::OverlapR, K::ChargeBlocks, K::Charges]) }
    fn upload_x(&mut self, x: &[[f64; 3]]) -> Result<()> { for (i, p) in x.iter().enumerate() { if !(p[0] + p[1] + p[2]).is_finite() { return bad(format!("lmo_engine: position of atom {i} is {p:?} at geometry {}", self.stats.geometries)); } for k in 0..3 { self.h_xyz[4 * i + k] = p[k] as f32; } } self.write(B::Xyz, &self.h_xyz) }

    /// Learned step from Res, A, R; `couple` = false: coupling and orbital part are there already. From the second step at a geometry on mixed with up to two older ones.
    fn update(&mut self) -> Result<()> {
        let (k, nh) = ((self.it % 3) as i32, self.it.min(2) as i32); self.run(K::MixStep, &[])?; self.run(K::Step, &[(13, Ar::U(k as u32))])?; self.it += 1;
        if nh > 0 { self.run(K::Dots, &[(2, Ar::I(k)), (3, Ar::I(nh))])?; self.run(K::Solve, &[(1, Ar::I(nh))])?; } self.run(K::Mix, &[(1, Ar::I(k)), (2, Ar::I(nh))])
    }
    /// One electronic step. A geometry that the last five do not predict takes the longer way with predicted charges.
    fn estep(&mut self, pushes: usize) -> Result<()> {
        let first = std::mem::replace(&mut self.fresh_geometry, false); self.push(pushes)?;
        if first && !self.good {
            self.charges()?; self.go(&[K::PotDq, K::Ham, K::ApplyHC, K::ProjectA, K::Pauli, K::Residual, K::AtomsDq, K::NetPairs, K::NetBlocks, K::Groups, K::Orbitals, K::Couple])?;
            self.go(&[K::Predict, K::OverlapChange, K::OrderX, K::ApplySX, K::Moved, K::ChargesMoved, K::PotAdd, K::OrderC, K::Ham, K::ApplyHC, K::ProjectA, K::MulRA, K::LinK, K::Residual])?; self.update()?; return self.run(K::ChargeSum, &[]);
        }
        if !first { self.charges()?; let cf = self.cfg.cf as f32; self.run(K::PotNq, &[])?; self.run(K::ChargeNext, &[(4, Ar::F(cf))])?; self.copy(B::Qs, B::Nq, self.n)?; }
        self.go(&[K::PotNq, K::Ham, K::OrderC, K::Apply2, K::Project2, K::MulRA, K::LinK, K::Residual, K::AtomsNq, K::NetPairs, K::NetBlocks, K::Groups, K::Orbitals, K::Couple])?; self.update()
    }
    /// Charges, residual quantities A, K and the products of the present orbitals, consistent with their own charges.
    fn finish_electrons(&mut self) -> Result<()> { self.go(&[K::OrderC, K::Apply2, K::OverlapR, K::ChargeBlocks, K::Charges])?; let cf = self.cf as f32; self.run(K::ChargeNext, &[(4, Ar::F(cf))])?; self.go(&[K::Shift, K::MulRA, K::LinK]) }
    fn density_and_forces(&mut self) -> Result<()> { self.go(&[K::RightU, K::RightE, K::Density, K::GammaForce, K::Contract, K::Repulsion, K::Gather]) }

    /// Lewis orbitals -> orbitals of the geometry `x`, without diagonalization (E49, E50); then supports trimmed to `eps` and new groups.
    fn cold_start(&mut self, species: &[String], x: &[[f64; 3]]) -> Result<()> {
        let t = Instant::now(); let (n, b2) = (self.n, self.cfg.r_start.powi(2)); let lw = lewis_orbitals(species, x)?; let m = lw.len(); let ne: f32 = self.sp.iter().map(|&k| VALENCE[k]).sum(); if 2 * m != ne as usize { return bad(format!("LmoEngine: {m} Lewis orbitals for {ne} electrons: not a closed-shell molecule with these bonds")); }
        let own: Vec<Vec<u32>> = lw.iter().map(|o| { let mut v: Vec<u32> = o.parts.iter().map(|p| p.0 as u32).collect(); v.sort_unstable(); v.dedup(); v }).collect(); let d2 = |a: usize, b: usize| (0..3).map(|k| (x[a][k] - x[b][k]).powi(2)).sum::<f64>();
        let keep: Vec<Vec<u32>> = own.iter().map(|h| { let mut v: Vec<u32> = h.iter().flat_map(|&a| self.lists.h.row(a as usize).iter().copied().filter(move |&b| d2(a as usize, b as usize) < b2)).collect(); v.sort_unstable(); v.dedup(); v }).collect();
        self.size_work()?; self.reserve(B::Dummy, 1)?; self.upload_x(x)?; self.assemble()?; let (sn, hn) = self.norms(K::NormsH0)?; let s: Vec<f32> = self.read(B::S, 16 * self.c(Cnt::Nb))?;
        // coefficients in the order s, y, z, x, norm 1 with the true overlap
        let mut orb: Vec<Vec<(u32, [f64; 4])>> = lw.iter().map(|o| o.parts.iter().map(|&(a, cs, p)| (a as u32, [cs, p.y, p.z, p.x])).collect()).collect();
        for (i, o) in orb.iter_mut().enumerate() { let mut q = 0.0; for (a, ca) in o.iter() { for (b, cb) in o.iter() { let k = self.lists.h.find(*a as usize, *b as usize).ok_or_else(|| DftbError::InvalidInput(format!("LmoEngine: Lewis orbital {i} spans atoms {a} and {b}, which are not neighbours")))?; for r in 0..4 { for c in 0..4 { q += ca[r] * s[16 * k + 4 * r + c] as f64 * cb[c]; } } } } if q < 0.1 { return bad(format!("LmoEngine: Lewis orbital {i} on atoms {:?} is empty (norm {q:.1e}): wrong Lewis structure", own[i])); } o.iter_mut().for_each(|e| e.1.iter_mut().for_each(|v| *v /= q.sqrt())); }
        self.set_groups(group(&keep, n), &own); let (rows, c0, nog) = self.blocks(&keep, |i, a| orb[i].iter().filter(|e| e.0 == a).fold([0.0f32; 4], |s, e| std::array::from_fn(|r| s[r] + e.1[r] as f32))); self.install(rows, &c0, &nog, &sn, &hn)?;
        self.cold_net = true; self.bind()?; self.push(self.cfg.push_first)?; self.charges()?; self.copy(B::Dq, B::Nq, n)?; self.copy(B::Dq, B::Qs, n)?; self.cf = self.cfg.cf; self.good = true; self.go(&[K::PotNq, K::Ham])?; self.finish_electrons()?;
        for k in 1..=self.cfg.steps.1 {
            if self.cfg.grow.contains(&k) { self.rebuild(None, self.cfg.leave, false)?; self.fresh_geometry = true; self.it = 0; self.copy(B::Qs, B::Nq, n)?; }
            self.estep(self.cfg.push_cold)?; self.finish_electrons()?; self.run(K::Largest, &[])?; let r: Vec<f32> = self.read(B::Part, PARTS)?; let r = r.iter().fold(0.0f32, |a, &b| a.max(b)).sqrt(); self.stats.cold_steps = k; self.stats.residual = r; log::debug!("lmo_engine: cold start step {k}, largest residual block {r:.4} eV, {} blocks", self.c(Cnt::Nx));
            if !r.is_finite() { return bad(format!("LmoEngine: cold start failed in step {k}, residual not finite ({} atoms, {m} orbitals)", n)); } if k >= self.cfg.steps.0 && r < self.cfg.stop { break; }
        }
        if self.stats.residual >= self.cfg.stop { log::warn!("lmo_engine: cold start ends after {} steps with a residual of {:.3} eV (limit {})", self.stats.cold_steps, self.stats.residual, self.cfg.stop); }
        self.rebuild(None, 1.0, false)?; let (nx, g) = (self.c(Cnt::Nx), self.c(Cnt::G)); let c: Vec<f32> = self.read(B::C, 16 * nx)?; let e: Vec<f32> = self.read(B::Eg, 4 * g)?; let hd: Vec<f32> = self.read(B::Hd, 4 * n)?; // Eg, Hd: from the weights of this rebuild, the groups are the same
        let mut place = vec![(0, 0); m]; for (g, o) in self.orbs.iter().enumerate() { for (j, &i) in o.iter().enumerate() { place[i] = (g, j); } } let old = self.sup.x.clone(); let coef = |i: usize, a: u32| { let (g, j) = place[i]; old.find(g, a as usize).map_or([0.0; 4], |k| std::array::from_fn(|r| c[16 * k + 4 * r + j])) };
        let keep: Vec<Vec<u32>> = (0..m).map(|i| { let (g, j) = place[i]; old.row(g).iter().copied().filter(|&a| own[i].contains(&a) || { let v = coef(i, a); (0..4).map(|r| 2.0 * v[r] * v[r] * (hd[4 * a as usize + r] - e[4 * g + j]).max(2.0)).sum::<f32>() > self.cfg.eps }).collect() }).collect();
        self.set_groups(group(&keep, n), &own); log::info!("lmo_engine: supports after the cold start: {} blocks of single orbitals / 4, {} blocks before trimming", keep.iter().map(Vec::len).sum::<usize>() / 4, nx); let (rows, c0, nog) = self.blocks(&keep, |i, a| if keep[i].binary_search(&a).is_ok() { coef(i, a) } else { [0.0; 4] }); self.install(rows, &c0, &nog, &sn, &hn)?; self.cold_net = false; self.bind()?;
        self.charges()?; self.copy(B::Dq, B::Nq, n)?; self.copy(B::Dq, B::Qs, n)?; for v in &mut self.xs { v.copy_from_slice(x); } self.n_xs = 1; self.slot = 0; self.good = true; self.fresh_geometry = true; self.it = 0; self.have_rho = false; self.ready = true; self.rt.queue().finish().map_err(map_ocl_err)?; self.stats.cold_ms = t.elapsed().as_secs_f64() * 1e3; Ok(())
    }
    fn set_groups(&mut self, g: Vec<Vec<usize>>, own: &[Vec<u32>]) { self.homes = g.iter().map(|o| { let mut v: Vec<u32> = o.iter().flat_map(|&i| own[i].iter().copied()).collect(); v.sort_unstable(); v.dedup(); v }).collect(); self.orbs = g; }
    /// Supports of the groups (union of their orbitals), blocks [AO][orbital] and number of orbitals of each group.
    fn blocks(&self, keep: &[Vec<u32>], coef: impl Fn(usize, u32) -> [f32; 4]) -> (Rows, Vec<f32>, Vec<u32>) {
        let rows = Rows::from_lists(&self.orbs.iter().map(|o| { let mut v: Vec<u32> = o.iter().flat_map(|&i| keep[i].iter().copied()).collect(); v.sort_unstable(); v.dedup(); v }).collect::<Vec<_>>()); let mut c = vec![0.0; 16 * rows.col.len()];
        for (g, o) in self.orbs.iter().enumerate() { for k in rows.range(g) { for (j, &i) in o.iter().enumerate() { let v = coef(i, rows.col[k]); for r in 0..4 { c[16 * k + 4 * r + j] = v[r]; } } } } (rows, c, self.orbs.iter().map(|o| o.len() as u32).collect())
    }

    // ---- geometries ----
    /// Turned and extrapolated orbitals and charges, H0, S and gamma at `x`. The five last geometries are used only if they predict the positions twice as well as the last one alone.
    fn move_to(&mut self, x: &[[f64; 3]]) -> Result<()> {
        if !self.lists.complete(x) { self.rebuild(Some(x), self.cfg.leave, true)?; }
        let (mut a, mut b) = (0.0, 0.0); for i in 0..self.n { for k in 0..3 { let p: f64 = (0..5).map(|j| FIVE[j] * self.xs[j][i][k]).sum(); a += (x[i][k] - p).powi(2); b += (x[i][k] - self.xs[0][i][k]).powi(2); } }
        self.good = self.n_xs >= 5 && a < 0.25 * b; self.xs.rotate_right(1); self.xs[0].copy_from_slice(x); self.n_xs = (self.n_xs + 1).min(5); self.slot = (self.slot + 1) % 5; self.stats.predicted += self.good as usize;
        let v = [Ar::U(self.slot as u32), Ar::I(self.good as i32)]; self.copy(B::Xyz, B::Xold, 4 * self.n)?; self.upload_x(x)?; self.run(K::Turn, &[])?; self.run(K::Start, &[(3, v[0]), (4, v[1])])?; self.run(K::Pull, &[])?; self.run(K::ChargeStart, &[(1, v[0]), (2, v[1])])?; self.it = 0; self.fresh_geometry = true; self.assemble()
    }
    /// Forces [eV/Å] of the present geometry after one electronic step.
    pub fn step(&mut self) -> Result<&[[f64; 3]]> {
        if !self.ready { return bad("LmoEngine::step: no converged start, the engine failed before".into()); }
        let first = self.fresh_geometry; self.estep(if first { 1 } else { 0 })?; self.finish_electrons()?; self.density_and_forces()?;
        self.stats.ms_launch = self.t0.elapsed().as_secs_f64() * 1e3; let q = self.rt.queue().as_core(); unsafe { core::enqueue_read_buffer(q, &self.buf[B::Ft as usize].0, false, 0, &mut self.h_f, NO_WAIT, NO_EVENT).map_err(ce)?; core::enqueue_read_buffer(q, &self.buf[B::Dq as usize].0, false, 0, &mut self.h_dq, NO_WAIT, NO_EVENT).map_err(ce)?; core::enqueue_read_buffer(q, &self.buf[B::Nq as usize].0, false, 0, &mut self.h_nq, NO_WAIT, NO_EVENT).map_err(ce)?; } core::finish(q).map_err(ce)?; self.stats.syncs += 1; self.stats.ms_all = self.t0.elapsed().as_secs_f64() * 1e3;
        for i in 0..self.n { for k in 0..3 { self.f[i][k] = self.h_f[4 * i + k] as f64; } if !(self.f[i][0] + self.f[i][1] + self.f[i][2] + self.h_dq[i] as f64).is_finite() { self.ready = false; return bad(format!("LmoEngine: geometry {}: force on atom {i} is {:?}, charge {}, charge factor {:.2}, geometry predicted by the last five: {}", self.stats.geometries, self.f[i], self.h_dq[i], self.cf, self.good)); } }
        // charge factor: errors q - n that alternate from geometry to geometry mean too much, errors that stay mean too little (E48)
        let (mut rr, mut oo, mut ro) = (0.0, 0.0, 0.0); for i in 0..self.n { let r = (self.h_dq[i] - self.h_nq[i]) as f64; rr += r * r; oo += self.rho[i] * self.rho[i]; ro += r * self.rho[i]; self.rho[i] = r; }
        if self.have_rho && self.good && self.cfg.adapt > 0.0 { self.cf = (self.cf * (1.0 + self.cfg.adapt * ro / (rr * oo).sqrt().max(1e-30))).clamp(self.cfg.cf_range.0, self.cfg.cf_range.1); } self.have_rho = self.good; Ok(&self.f)
    }
    /// Next geometry, one electronic step, forces [eV/Å].
    pub fn forces_at(&mut self, x: &[[f64; 3]]) -> Result<&[[f64; 3]]> { if x.len() != self.n { return bad(format!("LmoEngine::forces_at: {} positions for {} atoms", x.len(), self.n)); } if !self.ready { return bad("LmoEngine::forces_at: the engine failed before, make a new one".into()); } self.t0 = Instant::now(); if let Err(e) = self.move_to(x) { self.ready = false; return Err(e); } self.stats.geometries += 1; self.step() }
    /// Energy [eV] of the last forces, from their density matrix. Reads matrices back, not for every geometry.
    pub fn energy(&mut self) -> Result<f64> {
        let (nb, n, nr) = (self.c(Cnt::Nb), self.n, self.c(Cnt::Nr)); let d: Vec<f32> = self.read(B::D, 16 * nb)?; let h: Vec<f32> = self.read(B::H0, 16 * nb)?; let g: Vec<f32> = self.read(B::Gam, n * n)?; let r: Vec<f32> = self.read(B::Per, nr)?; let q = &self.h_dq;
        Ok(2.0 * d.iter().zip(&h).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() + 0.5 * (0..n).map(|i| q[i] as f64 * (0..n).map(|j| g[i * n + j] as f64 * q[j] as f64).sum::<f64>()).sum::<f64>() + r.iter().map(|&v| v as f64).sum::<f64>())
    }
    /// Wall time [ms] of each launch at the present geometry path, with a synchronization after each one: where a geometry spends its time. Diagnostic only.
    pub fn profile(&mut self, xs: &[Vec<[f64; 3]>]) -> Result<Vec<(String, f64, usize)>> {
        self.prof = Some(vec![(0.0, 0); K::ALL.len()]); for x in xs { self.forces_at(x)?; } let p = self.prof.take().unwrap_or_default();
        let mut o: Vec<_> = p.iter().zip(K::ALL).filter(|(e, _)| e.1 > 0).map(|(e, k)| (format!("{k:?}"), e.0 / xs.len().max(1) as f64, e.1)).collect(); o.sort_by(|a, b| b.1.total_cmp(&a.1)); Ok(o)
    }
    pub fn charge_factor(&self) -> f64 { self.cf }
}

#[inline] fn wx_at(w: &[f32], k: usize, j: usize) -> f32 { w[8 * k + j] }

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn real(p: String) -> Vec<f64> { fs::read(&p).unwrap_or_else(|e| panic!("{p}: {e}")).chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect() }
    fn points(v: &[f64]) -> Vec<[f64; 3]> { v.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect() }
    fn rms(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 { (a.iter().zip(b).map(|(a, b)| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>()).sum::<f64>() / a.len() as f64).sqrt() }

    /// Cold start and a path against exact electrons and against lmo_cl.py: `python3 scripts/LBO_ML/export_lmo.py params`, `... path <molecule>`, then LMO_EXPORT=<dir>[,<dir>], SK_DIR=<mio-1-1>
    #[test]
    #[ignore = "needs a GPU and LMO_EXPORT"]
    fn follows_a_path() {
        let _ = env_logger::builder().is_test(true).try_init(); let sk = std::env::var("SK_DIR").expect("SK_DIR: directory of mio-1-1");
        for d in std::env::var("LMO_EXPORT").expect("LMO_EXPORT: directories written by export_lmo.py").split(',') {
            let p = LmoParams::load(&format!("{d}/../lmo_params.bin")).unwrap(); let sp: Vec<String> = fs::read_to_string(format!("{d}/path_species.txt")).unwrap().split_whitespace().map(String::from).collect(); let n = sp.len(); let rd = |f: &str| real(format!("{d}/{f}.bin")).chunks_exact(3 * n).map(points).collect::<Vec<_>>(); let (xs, fx, fp) = (rd("path_x"), rd("path_exact"), rd("path_python")); let ex = real(format!("{d}/path_energy.bin")); let known = xs.len() == fx.iter().filter(|f| f[0][0].is_finite()).count(); if !known { println!("{d}: no exact forces after the start, the numbers of `rust` are differences from python, `python` 0"); } let fx: Vec<_> = fx.into_iter().zip(&fp).map(|(f, p)| if f[0][0].is_finite() { f } else { p.clone() }).collect();
            let mut cfg = LmoConfig::default(); if let Ok(g) = std::env::var("LMO_GROUP") { cfg.group = g.parse().unwrap(); }
            if let Ok(g) = std::env::var("LMO_GROW") { cfg.grow = g.split_whitespace().map(|v| v.parse().unwrap()).collect(); }
            let t = Instant::now(); let mut e = LmoEngine::new(GpuRuntime::new().unwrap(), &p, &sk, &sp, &xs[0], cfg).unwrap(); let tn = t.elapsed().as_secs_f64();
            println!("{d}: {n} atoms, engine with cold start {tn:.2} s (cold start {:.0} ms in {} steps, {} rebuilds {:.0} ms, last residual {:.4} eV)", e.stats.cold_ms, e.stats.cold_steps, e.stats.rebuilds, e.stats.ms_supports, e.stats.residual);
            let f0 = rms(e.step().unwrap(), &fx[0]); let en = e.energy().unwrap(); println!("  start: force error {f0:.4} (python {:.4}) eV/Å, energy above exact {:.3} meV/atom", rms(&fp[0], &fx[0]), (en - ex[0]) / n as f64 * 1e3); let (mut a, mut b, mut ms, mut kind) = (vec![], vec![], vec![], vec![]);
            for k in 1..xs.len() {
                let s0 = e.stats.clone(); let t = Instant::now(); let f = e.forces_at(&xs[k]).unwrap().to_vec(); let dt = t.elapsed().as_secs_f64() * 1e3; let s = &e.stats; if s.rebuilds == s0.rebuilds { assert_eq!((s.buffers, s.kernels), (s0.buffers, s0.kernels), "geometry {k}: something was created without a rebuild"); assert_eq!(s.syncs, s0.syncs + 1); }
                a.push(rms(&f, &fx[k])); b.push(rms(&fp[k], &fx[k])); ms.push(dt); kind.push(if s.rebuilds > s0.rebuilds { "lists" } else if s.predicted > s0.predicted { "smooth" } else { "jump" }); println!("  {k:3} rust {:.4} python {:.4}  {dt:6.2} ms (host {:.2})  {} launches{}{}", a[k - 1], b[k - 1], s.ms_launch, s.launches - s0.launches, if s.predicted > s0.predicted { "" } else { "  jump step" }, if s.rebuilds > s0.rebuilds { "  new lists" } else { "" });
            }
            if let Ok(q) = std::env::var("LMO_PROFILE") { let k: usize = q.parse().unwrap(); let y = |j: usize| -> Vec<[f64; 3]> { (0..n).map(|i| std::array::from_fn(|c| xs[k][i][c] + (j as f64) * 0.02 * (xs[k + 1][i][c] - xs[k][i][c]))).collect() }; for j in 0..6 { e.forces_at(&y(j)).unwrap(); } let p = e.profile(&(6..16).map(y).collect::<Vec<_>>()).unwrap(); println!("  each launch with its own synchronization [ms per geometry], sum {:.2}: {}", p.iter().map(|e| e.1).sum::<f64>(), p.iter().map(|e| format!("{} {:.3}", e.0, e.1)).collect::<Vec<_>>().join(", ")); }
            let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64; let med = |o: &str| { let mut v: Vec<f64> = kind.iter().zip(&ms).filter(|e| *e.0 == o).map(|e| *e.1).collect(); v.sort_by(f64::total_cmp); v.get(v.len() / 2).copied().unwrap_or(f64::NAN) }; println!("  median ms per geometry: smooth {:.2}, jump step {:.2}, with new lists {:.2}; mean force error: rust {:.4}, python {:.4}; {} rebuilds, {} buffers created, blocks of C, H C, orbital pairs, H {:?}, charge factor {:.2}", med("smooth"), med("jump"), med("lists"), mean(&a), mean(&b), e.stats.rebuilds, e.stats.buffers, [Cnt::Nx, Cnt::Ny, Cnt::No, Cnt::Nb].map(|c| e.c(c)), e.charge_factor()); assert!(f0 < 2.0 * rms(&fp[0], &fx[0]) + 2e-3 && mean(&a) < 1.5 * mean(&b) + if known { 1e-3 } else { 1e-2 }, "{d}: larger errors than lmo_cl.py");
        }
    }
}
