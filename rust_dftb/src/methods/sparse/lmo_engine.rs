//! Localized orbitals with ONE learned electronic step per geometry: energy forces for relaxation without diagonalization, inverse overlap or O(N^3) work.
//!
//! Port of `scripts/LBO_ML/lmo_cl.py` (`LMO2`); kernels `omm_learned.cl`, `omm_sparse.cl`, `sparse_hs.cl`. Units eV, Å. H, C, N, O, closed shell, known bonds.
//! `LmoEngine::new(params, sk_dir, species, x)` starts from Lewis orbitals; `forces_at(x)` moves to a geometry, makes one electronic step and returns the forces.
//!
//! Life of the objects: program and kernels are created once. Buffers have capacity; only `reserve` creates them (lists or supports outgrew the reserve), `stats` counts all of it.
//! A geometry within the lists: one write (positions), one synchronization with three reads (forces, charges after and before the step).
//! Stability: first-order orthogonalization (`push`) before every step restores C^T S C = 1; pull to the start orbitals and shorter steps on orbital tails (E45, E46); charge factor `cf` follows the correlation of successive charge errors (E48).
//! Failure is an error with its values, never a silent restart. Design: `doc/prokop/tasts/Localized_Orbitals/Rust_Engine_Design.md`.

use super::lmo_lists::{self, Order, Pack, Plan};
use super::lmo_topology::{group, group_near, remap, AtomLists, Guard, Rows, Supports};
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

#[path = "lmo_rebuild.rs"]
mod rebuild;
#[path = "lmo_cells.rs"]
mod cells;
#[path = "lmo_diag.rs"]
mod diag;
#[path = "lmo_lab.rs"]
mod lab;
#[path = "lmo_index.rs"]
mod index;
pub use index::Index;
#[path = "lmo_spheres.rs"]
mod spheres;
pub use spheres::Support;
#[path = "lmo_masks.rs"]
mod masks;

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
    Cnt: N, Nb, Np, Nr, Npr, Nx, Ny, No, Nu, G, Job, LP, LF, LM, LX, LU, LH, LD, LN, LR, Nup); // L*: work-groups of the term lists; Nup: learned pairs a < b
names!(/// Device buffers (names as in lmo_cl.py).
    B: Xyz, Xold, Species, Norb, Onsite, Q0, Zero, Th, Meta, Parm, Ctrl, Roff, Rec, Gtab,
    Row, Col, Brow, Hdiag, Pairs, PairsK, Rpairs, Fp, Fl, Gp, Gl, Nrow, Ncol, Prs, Prow,
    Xrow, Xblk, Yblk, Orow, Oblk, Up, Mir, PosX, PosY, PosO, PosA, Arow, Ablk, Job, Ywork, Nog, From,
    H0, S, H, D, W, Gam, Pf, Pfr, Per, Gf, Fn, Fs, Fr, Fd, Ft, Rot, Pan, Pbn, Oan, Tb, Gp10, Pm,
    C, C2, Cref, Cref2, Hist, Hist2, Xa, Qb, HC3, HF3, Res, X, Rm, Lm, M, Wx, SC, HC, U, SX, E, Wy,
    R, A, L, T, K, Bc, Eg, Sh, Hd, Nrm, Dq, Dq1, Nq, Qs, Dv, V, Qh, Part, Mix, Dummy,
    // flow Terms: lists (Ou = outputs, Tm = terms, Wg, It, Un = their division among work-groups, see omm_terms.cl), residual (R*), arrays for building them
    OuP, OuF, OuX, OuU, OuD, WgP, ItP, UnP, TmP, WgF, ItF, UnF, TmF, WgM, ItM, UnM, TmM, WgX, ItX, UnX, TmX, WgU, ItU, UnU, TmU, WgH, ItH, UnH, TmH, WgD, ItD, UnD, TmD, WgN, ItN, UnN, TmN,
    Rwg, Rstage, Rit, Rct, Run, Rout, Unit, Cat, Yrow, YrowA, Hblk, Gdiag, Odiag, Num, First, Slot, Qy,
    // flow Net: pushed orbitals, (position, charge), interleaved spline table and its parameters, learned pairs a < b
    Cp, Xq, Skt, Skp, Upr,
    // rebuild on the GPU (omm_rebuild.cl): positions of the lists, cutoffs, counts, starts, new tables that are swapped with the old ones, pairs to watch, norms and home atoms, bit matrices, order of the outputs, division
    Xl, Xd, Cuts, Na, At, Nc, Nc2, Nc3, Row2, Col2, Nrm2, Xrow2, Xblk2, Hmir, Watch, Slack, Cnorm, HomeR, HomeC, Bx, By, Bo, Bf, Gord, Tg, Aord, Ta, Gst, Ast, Ust, Rfirst, Seg, Segat, Nfar, Cand, Rkx, Rky, Rko,
    // rebuild through cells (omm_cells.cl): sums, grid, first atom and group of each cell, positions and groups in this order, cell of each atom; what becomes of the old blocks of H C, counts, boxes of the supports, starts, partners and atoms of H C before they are counted, headers of the lookup tables, pieces of the division
    Tot, Scan8, Grid, Cst, Gst0, Xs, Gin, Ac, Keep, N4, Nup4, Gbox, Qat, Wat, Wrow, Upl, Ytl, Hdx, Hdy, Hdo, Pc, Xp, Hp, Pl, Nlg, Lg0, Lg, Pla, Plg, Odx, Ody, Odo, Sph, Brd,
    // confinement: weight f of every block of C; lists by geometry: spheres, fragment of every atom, fragments of every group
    Fc, Ball, Mol, Frow, Fcol,
    // `index` (lmo_index.rs): words per row and their starts
    // Ixn, Ixs); before E82
    Ixn, Ixs,
    // `support` = Spheres (lmo_spheres.rs): radii, corner and axes of the grid, atoms of every group before they are packed, moves since the last rebuild
    Rad, Org, Stl, Moved, Lacks);
/// Term lists and what they join (omm_lists.cl): name, work-groups, outputs, table block -> rows, swapped?, rows A and B = (first entry, keys, their stride and offset, values, their stride; 0 = the entry itself), then wg, it, un, tm. Host version: `lmo_lists::sides`.
struct Join { q: char, c: Cnt, out: B, blk: B, swap: bool, a: Side, b: Side, to: [B; 4] }
type Side = (B, B, u32, u32, B, u32);
const JOINS: [Join; 8] = { use B::*; const X: Side = (Xrow, Xblk, 2, 1, Dummy, 0); const O: Side = (Orow, Oblk, 2, 1, Dummy, 0); const A: Side = (Arow, Ablk, 2, 1, Ablk, 2); [
    Join { q: 'P', c: Cnt::LP, out: OuP, blk: Oblk, swap: false, a: X, b: (Yrow, Yblk, 2, 1, Dummy, 0), to: [WgP, ItP, UnP, TmP] }, Join { q: 'F', c: Cnt::LF, out: OuF, blk: Oblk, swap: false, a: X, b: (Yrow, Yblk, 2, 1, Dummy, 0), to: [WgF, ItF, UnF, TmF] },
    Join { q: 'M', c: Cnt::LM, out: OuF, blk: Oblk, swap: false, a: O, b: (Orow, Oblk, 2, 1, Mir, 1), to: [WgM, ItM, UnM, TmM] }, Join { q: 'X', c: Cnt::LX, out: OuX, blk: Xblk, swap: true, a: O, b: A, to: [WgX, ItX, UnX, TmX] },
    Join { q: 'U', c: Cnt::LU, out: OuU, blk: Yblk, swap: true, a: O, b: A, to: [WgU, ItU, UnU, TmU] }, Join { q: 'H', c: Cnt::LH, out: OuU, blk: Yblk, swap: true, a: X, b: (Row, Col, 1, 0, Dummy, 0), to: [WgH, ItH, UnH, TmH] },
    Join { q: 'D', c: Cnt::LD, out: OuD, blk: Hblk, swap: false, a: A, b: (YrowA, Ywork, 2, 1, Ywork, 2), to: [WgD, ItD, UnD, TmD] }, Join { q: 'N', c: Cnt::LN, out: OuX, blk: Xblk, swap: true, a: X, b: (Prow, Prs, 4, 1, Dummy, 0), to: [WgN, ItN, UnN, TmN] }] };
/// Flow Net: K = A + R A + A R once per symmetric pair takes the place of the product over all pairs. The buffers of list M hold list K then.
const JOINS_NET: [Join; 8] = { let mut j = JOINS; j[2] = Join { q: 'K', c: Cnt::LM, out: B::OuP, blk: B::Oblk, swap: false, a: (B::Orow, B::Oblk, 2, 1, B::Dummy, 0), b: (B::Orow, B::Oblk, 2, 1, B::Mir, 1), to: [B::WgM, B::ItM, B::UnM, B::TmM] }; j };
/// Buffers that the flow Net does not have: tables groups x atoms and atoms x atoms, buffers per atom pair of the old force kernels. A launch that reads one does not exist there either.
const GONE: &[B] = &[B::PosX, B::PosY, B::PosO, B::PosA, B::Gam, B::Pf, B::Pfr, B::Per, B::Fn, B::Fs, B::Fr, B::Fd, B::Gp10];
const WORK_NET: &[(B, Cnt, usize)] = &[(B::Cp, Cnt::Nx, 16), (B::Xq, Cnt::N, 4)];
/// Up to so many atoms 1 and 2 atoms per work-group of the Coulomb kernels, 4 beyond (both passes at 2042 atoms: 55 us with 2, 64 with 4; at 3066 atoms 131 and 96; `Net.BLOCK` in lmo_net.py has 4000); from how many atoms and pairs a < b on the network runs with one work-item each (`Net.WIDE`).
const BLOCK: [usize; 2] = [1000, 2500];
const WIDE: (usize, usize) = (5000, 6500);
const HIT: f64 = 0.4; // H C, S C by the list if fewer than this part of the (neighbour, group) pairs exist, or if the list is short; else the row of H staged for 32 groups is faster (lmo_terms.py)
const SHORT: usize = 65536;
/// vload4 on a float pointer promises 4-byte alignment only: NVIDIA compiles it to four scalar loads. All our buffers hold whole float4.
const ALIGNED: &str = "#define vload4(i, p) (((__global const float4*)(p))[i])\n#define vstore4(v, i, p) (((__global float4*)(p))[i] = (v))\n#define vload16(i, p) (((__global const float16*)(p))[i])\n#define vstore16(v, i, p) (((__global float16*)(p))[i] = (v))\n";
/// Work buffers: 32-bit words per item. Everything else is sized by the data put into it.
const WORK: &[(B, Cnt, usize)] = &[(B::Xyz, Cnt::N, 4), (B::Xold, Cnt::N, 4), (B::Zero, Cnt::N, 1), (B::Gf, Cnt::N, 4), (B::Fn, Cnt::N, 4), (B::Fs, Cnt::N, 4), (B::Fr, Cnt::N, 4), (B::Fd, Cnt::N, 4), (B::Ft, Cnt::N, 4), (B::Rot, Cnt::N, 12), (B::Pan, Cnt::N, 32), (B::Pbn, Cnt::N, 32), (B::Oan, Cnt::N, 8), (B::Tb, Cnt::N, 8), (B::Hd, Cnt::N, 4),
    (B::Dq, Cnt::N, 1), (B::Dq1, Cnt::N, 1), (B::Nq, Cnt::N, 1), (B::Qs, Cnt::N, 1), (B::Dv, Cnt::N, 1), (B::V, Cnt::N, 1), (B::Qh, Cnt::N, 5), (B::H0, Cnt::Nb, 16), (B::S, Cnt::Nb, 16), (B::H, Cnt::Nb, 16), (B::D, Cnt::Nb, 16), (B::W, Cnt::Nb, 16), (B::Nrm, Cnt::Nb, 2), (B::Pf, Cnt::Np, 8), (B::Pfr, Cnt::Nr, 4), (B::Per, Cnt::Nr, 1), (B::Gp10, Cnt::Npr, 10), (B::Pm, Cnt::Npr, 32),
    (B::C, Cnt::Nx, 16), (B::Cref, Cnt::Nx, 16), (B::Hist, Cnt::Nx, 80), (B::Xa, Cnt::Nx, 16), (B::Qb, Cnt::Nx, 1), (B::HC3, Cnt::Nx, 48), (B::HF3, Cnt::Nx, 48), (B::Res, Cnt::Nx, 16), (B::X, Cnt::Nx, 16), (B::Rm, Cnt::Nx, 16), (B::Lm, Cnt::Nx, 16), (B::M, Cnt::Nx, 8), (B::Wx, Cnt::Nx, 8),
    (B::SC, Cnt::Ny, 16), (B::HC, Cnt::Ny, 16), (B::U, Cnt::Ny, 16), (B::SX, Cnt::Ny, 16), (B::E, Cnt::Ny, 16), (B::Wy, Cnt::Ny, 8), (B::Qy, Cnt::Ny, 1), (B::R, Cnt::No, 16), (B::A, Cnt::No, 16), (B::L, Cnt::No, 16), (B::T, Cnt::No, 16), (B::K, Cnt::No, 16), (B::Bc, Cnt::No, 16), (B::Eg, Cnt::G, 4), (B::Sh, Cnt::G, 4)];

names!(/// Arrays of the network, in the order of the parameter file: (name in PyTorch, length) in NET.
    Wt: Emb, Inp0w, Inp0b, Inp2w, Inp2b, Pair0w, Pair0b, Pair2w, Pair2b, Pair4w, Pair4b, Orb0w, Orb0b, Orb2w, Orb2b, Orb4w, Orb4b, Bnet0w, Bnet0b, Bnet2w, Bnet2b, Bnet4w, Bnet4b, /* made from the others by `merged` */ Ma0, Ma1, Ma2, Ma3, Mwf);
const NET: [(&str, usize); 23] = [("emb", 128), ("inp.0.weight", 1088), ("inp.0.bias", 32), ("inp.2.weight", 1024), ("inp.2.bias", 32), ("pair.0.weight", 2688), ("pair.0.bias", 32), ("pair.2.weight", 1024), ("pair.2.bias", 32), ("pair.4.weight", 320), ("pair.4.bias", 10),
    ("orb.0.weight", 296), ("orb.0.bias", 8), ("orb.2.weight", 64), ("orb.2.bias", 8), ("orb.4.weight", 16), ("orb.4.bias", 2), ("bnet.0.weight", 80), ("bnet.0.bias", 16), ("bnet.2.weight", 256), ("bnet.2.bias", 16), ("bnet.4.weight", 32), ("bnet.4.bias", 2)];

/// Weights in the layout of omm_net.cl (`network` in lmo_net.py): the matrices behind the only nonlinearity of the atom part multiplied into one, in f64, and the columns of the first pair layer that act on the pair. `w` = one network of the parameter file.
fn merged(w: &[f32]) -> [Vec<f32>; 5] {
    let get = |k: Wt| { let o: usize = NET[..k as usize].iter().map(|e| e.1).sum(); w[o..o + NET[k as usize].1].iter().map(|&v| v as f64).collect::<Vec<f64>>() }; const N: usize = 32;
    let (emb, w0, b0, w1, b1, wp, wo) = (get(Wt::Emb), get(Wt::Inp0w), get(Wt::Inp0b), get(Wt::Inp2w), get(Wt::Inp2b), get(Wt::Pair0w), get(Wt::Orb0w)); let (cp, co, c0) = (wp.len() / N, wo.len() / 8, N + 2); // columns
    let a0 = (0..4 * N).map(|k| { let (e, l) = (k / N, k % N); (b0[l] + (0..N).map(|j| emb[e * N + j] * w0[l * c0 + j]).sum::<f64>()) as f32 }).collect(); let a1 = (0..N).flat_map(|l| [2.0 * w0[l * c0 + N], 0.25 * w0[l * c0 + N + 1]]).map(|v| v as f32).collect();
    let out: Vec<&[f64]> = (0..N).map(|i| &wp[i * cp..i * cp + N]).chain((0..N).map(|i| &wp[i * cp + N..i * cp + 2 * N])).chain((0..8).map(|i| &wo[i * co..i * co + N])).collect();
    let a2 = out.iter().flat_map(|o| (0..N).map(|j| (0..N).map(|k| o[k] * w1[k * N + j]).sum::<f64>() as f32).collect::<Vec<_>>()).collect(); let a3 = out.iter().map(|o| (0..N).map(|k| o[k] * b1[k]).sum::<f64>() as f32).collect(); let wf = (0..N).flat_map(|i| wp[i * cp + 2 * N..(i + 1) * cp].iter().map(|&v| v as f32)).collect(); [a0, a1, a2, a3, wf]
}
/// Spline controls of H and S interleaved (8 numbers per knot), with the linear continuation at both ends, and (step, end, knots, 0) per element pair (`sk_table` in lmo_net.py). Entries per pair: `nc` + 2.
fn sk_table(ctrl: &[f32], meta: &[i32], parm: &[f32], nc: usize) -> (Vec<f32>, Vec<f32>) {
    let row = nc + 2; let mut t = vec![0f32; 16 * row * 8]; let mut par = vec![0f32; 64];
    for p in 0..16 { let n = meta[4 * p] as usize; par[4 * p] = parm[4 * p]; par[4 * p + 1] = n as f32 * parm[4 * p]; par[4 * p + 2] = n as f32; for q in 0..8 { let c = &ctrl[(p * 8 + q) * nc..(p * 8 + q + 1) * nc]; let mut put = |i: usize, v: f32| t[(p * row + i) * 8 + q] = v; for i in 0..nc { put(i + 1, c[i]); } put(0, 2.0 * c[0] - c[1]); put(n + 1, 2.0 * c[n - 1] - c[n - 2]); } } (t, par)
}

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
    pub flow: Flow,
    /// Flow Terms: find the terms on the host instead of the GPU. Same lists, slower; for comparisons.
    pub host_lists: bool,
    /// Files for the supports, groups and orbitals after the cold start: written to `save`; read from `start` in place of the cold start (same positions only). For comparisons: two flows can end the cold start with a few different groups.
    pub save: Option<String>, pub start: Option<String>,
    /// Print for every rebuild on a path what caused it and how much of the lists it changed. Diagnostic, slow.
    pub rebuild_stats: bool,
    /// Flows Terms and Net: make the lists of a rebuild on a path on the host instead of the GPU. Same lists, slower; for comparisons. The cold start always uses the host.
    pub host_rebuild: bool,
    /// On the GPU with searches through cells (`rebuild_cells`) instead of all pairs of atoms and dense bit tables (`rebuild_gpu`). Same lists, less time at all sizes tested (762 - 10 234 atoms) and no table that grows as groups x atoms; default. A group whose orbitals lie far apart needs local memory for all atoms between them: error from about 80 000 atoms on, then use `rebuild_gpu` or the host.
    pub cell_rebuild: bool,
    /// Compact groups (`group_near`): largest distance [Å] of the centre of an orbital from that of the first one of its group, 0 = off (`group`: always four orbitals, leftover ones from anywhere). `alike`: preference for orbitals of the same length.
    pub near: f64, pub alike: f64,
    /// Which rebuilds on a path choose the atoms of the orbitals anew: every one (1, default), every k-th, none (0). The others keep them and renew only what follows from the geometry: neighbour lists, pairs of groups, blocks of H C, terms. Needs `cell_rebuild`.
    pub members: usize,
    /// Keep every pair of groups with an atom of one within reach of H of an atom of the other, without the test against `pair_tol`.
    pub all_pairs: bool,
    /// New supports as soon as an orbital would gain more than this on an atom outside its support [eV], looked at every `gain_every` geometries after the last rebuild (E74). Without it supports change only when atoms have moved by `skin`; an orbital that has to grow before that runs away. 0 = off. Flows Terms and Net. Such a rebuild chooses the atoms anew whatever `members` says.
    pub gain: f32, pub gain_every: usize,
    /// Settle the supports after the cold start (E75): up to so many rounds of `settle_steps` electronic steps at the first geometry and a rebuild. The cold start leaves atoms out that the orbitals of the path need. 0 = off. Flows Terms and Net.
    pub settle: usize, pub settle_steps: usize,
    /// Experiment (E76): potential [eV] that an electron of a group feels on the atoms at the edge of the group's atom list, E = 2 confine sum f |C|^2 (two electrons per orbital), so that nothing wants to leave the list. f per block (`fence`) is made when the path starts and when a rebuild chooses the atoms anew. 0 = off. Flow Net with `cell_rebuild`. Not in `energy`; the forces have no term for f moving with the atoms.
    /// `fence_spare`: f = 0 on the home atoms of the group. `fence_own`: the confinement also enters the energies A_gg of the group, in the step and in the forces.
    pub confine: f32, pub fence: Fence, pub fence_spare: bool, pub fence_own: bool,
    /// Experiment (E77): atom lists by geometry alone. After the cold start and settling the list of a group is every atom within `fill` x (distance of the farthest atom of its numeric list) from the mean of its home atoms, renewed from positions at every rebuild; new blocks start at zero, no residual, no `gain`. `fill_near`: only atoms of the bonded fragments that the numeric list touched. 0 = off. Flow Net with `cell_rebuild`.
    pub fill: f64, pub fill_near: bool,
    /// E78: an atom enters the list at the radius and leaves only this much [Å] beyond it. `fill_class`: radii rounded up to `CLASSES`. `report_drops`: log the weight of the blocks of C that a rebuild drops, and how many it adds (diagnostic, one more read).
    pub fill_margin: f64, pub fill_class: bool, pub report_drops: bool,
    /// For experiments (E74): pushes to orthogonality after the move of the atoms (1); length of the learned step (1.0, E45).
    pub pushes: usize, pub step_len: f32,
    /// Compare everything a rebuild on the GPU makes with a full rebuild on the host; a difference is an error. Diagnostic, slow.
    pub check_lists: bool,
    /// How the projections, the shift and the contraction over shared atoms find their blocks (E81, lmo_index.rs). Terms: lists of block pairs. Others: flow Net, rebuild through cells or on the host.
    pub index: Index,
    /// Who decides on atoms and pairs in a rebuild on a path (E82, lmo_spheres.rs). Numeric: limits on energies and overlaps, or the options above. Spheres: geometry alone; `LmoConfig::spheres` sets everything that belongs to it, a contradicting setting is an error. `pair_reach`: two groups form a pair when the gap between their spheres is smaller than this [Å]; None = 0, they overlap.
    pub support: Support, pub pair_reach: Option<f64>,
    /// Spheres: the test for the next rebuild looks this many times the last move ahead (1). `late_at` = k: diagnostic, geometry k is treated as if it had been computed with lists that were too short (0 = off).
    pub look_ahead: f32, pub late_at: usize,
    /// Spheres with masks: the rebuild waits for every read as the numeric one does (lmo_cells.rs), instead of launching other work meanwhile (lmo_resident.rs). For comparisons, the lists are the same.
    pub waits: bool,
    /// Spheres: an atom belongs to a group only if it is in the same fragment as one of the group's home atoms (E84). Fragments = atoms joined by covalent bonds and by hydrogen bonds shorter than this [Å] (2.3), found at the start of the path and kept. None = no limit. Pairs of groups do not depend on it.
    pub fragment: Option<f64>,
}
/// Old: kernels that look up blocks in tables groups x atoms. Aligned: the same with aligned loads. Terms: kernels of omm_terms.cl on lists of terms, no such tables. The equations are the same.
/// Net: Terms with the kernels of omm_net.cl for the network, the Coulomb sums, H0, S, H and the forces. Nothing in it needs the matrix gamma, it is not allocated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flow { Old, Aligned, Terms, Net }
/// Shape of the confinement. Radial: ((d - R0) / (R - R0))^2 beyond R0 = R - width, d = distance from the centroid of the group's weight, R = that of the farthest atom of the list. Border: 1 on atoms of the list with an atom outside it within `reach` [Å], `second` on their neighbours within the same reach, 0 elsewhere.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Fence { Radial { width: f64 }, Border { reach: f64, second: f32 } }
// impl Default for LmoConfig { fn default() -> Self { Self { index: Index::Terms, before E82
impl Default for LmoConfig { fn default() -> Self { Self { index: Index::Terms, support: Support::Numeric, pair_reach: None, look_ahead: 1.0, late_at: 0,
    // before E84: waits: false,
    waits: false, fragment: None,
    eps: 1e-5, leave: 0.25, pair_tol: 3e-4, rcut: 5.35, skin: 0.4, pull: 0.01, tail: 0.35, cf: 0.6, adapt: 0.1, cf_range: (0.2, 0.6), r_start: 3.0, push_first: 6, push_cold: 3, grow: vec![2, 3, 5, 8], steps: (5, 10), stop: 0.02, threads: 8, group: 32, flow: Flow::Old, host_lists: false, save: None, start: None, rebuild_stats: false, host_rebuild: false, cell_rebuild: true, near: 0.0, alike: 0.0, members: 1, all_pairs: false, gain: 0.0, gain_every: 2, settle: 0, settle_steps: 4, confine: 0.0, fence: Fence::Radial { width: 1.5 }, fence_spare: false, fence_own: false, fill: 0.0, fill_near: false, fill_margin: 0.0, fill_class: false, report_drops: false, pushes: 1, step_len: 1.0, check_lists: false } } }

/// What was created and done so far. `buffers` must not change between geometries unless `rebuilds` does.
#[derive(Debug, Clone, Default)]
pub struct LmoStats { pub buffers: usize, pub kernels: usize, pub launches: usize, pub syncs: usize, pub geometries: usize, pub predicted: usize, pub rebuilds: usize, pub ms_lists: f64, pub ms_supports: f64, pub cold_steps: usize, pub cold_ms: f64, pub residual: f32,
    /// `gain`: how often it was looked at, rebuilds it caused, last value [eV]; geometry of the last rebuild on the path.
    pub gain_checks: usize, pub gain_rebuilds: usize, pub gain: f32, pub rebuilt_at: usize,
    /// `settle`: rounds used, part of the blocks changed by the last one, blocks of C before and after, time [ms] (part of `cold_ms`).
    pub settle_rounds: usize, pub settle_changed: f64, pub settle_blocks: (usize, usize), pub settle_ms: f64,
    /// Last geometry: host time until everything is launched, and all of it [ms].
    pub ms_launch: f64, pub ms_all: f64,
    /// Rebuilds and starts: time of each part [ms], summed over all of them so far. Flow Terms: terms in all lists, H C by the list or by staged rows, how often the order of the outputs was made.
    // pub parts: Vec<(&'static str, f64)>, pub terms: usize, pub h_by_list: bool, pub orders: usize } before E82
    pub parts: Vec<(&'static str, f64)>, pub terms: usize, pub h_by_list: bool, pub orders: usize,
    /// `support` = Spheres: geometries that got new lists after they had been computed; largest move of an atom and of a centre since the last rebuild [Å].
    pub late: usize, pub moved: (f32, f32) }
impl LmoStats { fn part(&mut self, name: &'static str, t: &mut Instant) { let ms = t.elapsed().as_secs_f64() * 1e3; *t = Instant::now(); match self.parts.iter_mut().find(|p| p.0 == name) { Some(p) => p.1 += ms, None => self.parts.push((name, ms)) } } }

/// Kernel argument: buffer, network array, count, or a number. Numbers that change from launch to launch are given to `run`.
#[derive(Debug, Clone, Copy)]
enum Ar { B(B), W(Wt), C(Cnt), /* multiple of a count */ X(Cnt, u32), U(u32), I(i32), F(f32), V([f32; 4]), D(f64), /* local memory, 32-bit words */ L(usize) }
/// Launch: count x work-group size; 32 work-items per job; fixed; the square of the atoms.
#[derive(Debug, Clone, Copy)]
enum Size { Items(Cnt, usize), Jobs, Fixed(usize, usize), Square, /* work-groups x size */ Groups(Cnt, usize), /* several items per count: count, items, work-group size */ Times(Cnt, usize, usize), /* one work-group of 32 for so many of the count */ Share(Cnt, usize) }

names!(/// Launches. The same kernel with other buffers is another kernel object, so nothing but changing numbers is set in the loop.
    K: Diag, Assemble, Gamma, Turn, Start, Pull, ChargeStart, OrderC, OrderX, ApplySC, ApplyHC, ApplySX, OverlapR, ProjectA, MixPush, Push, PotNq, PotDq, Ham, Apply2, Project2, MulRA, LinK, Residual, ResidualY,
    AtomsNq, AtomsDq, NetPairs, NetBlocks, Groups, Orbitals, Couple, MixStep, Step, Dots, Solve, Mix, ChargeBlocks, Charges, ChargeNext, Shift, RightU, RightE, Density, GammaForce, Contract, Repulsion, Gather,
    Pauli, Predict, OverlapChange, Moved, ChargesMoved, PotAdd, ChargeSum, Levels, NormsH0, NormsH, WeighX, WeighY, CarryC, CarryCref, CarryHist, Largest,
    TApplySC, TApplySX, TApply2, RowsSC, RowsSX, Rows2, TOverlapR, TPush, TMulRA, TResidual, TResidualY, TGroups, TPauli, TPredict, TStep, TRightCharge, TCharges, TShift, TShiftAdd, TRightE, TContract, TContractSym, TMoved, TChargesMoved, TProjectA, TMixRes, TDensityD, TDensityW, ListJoin, ListResidual, ListSlots,
    RbResidualY, RbFar, RbNear, RbRemap, RbMirror, RbReverse, RbTurn, RbIncident, RbChoose, RbFrom, RbReach, RbTranspose, RbPairs, RbClose, RbRank, RbList, RbMir, RbOutGroups, RbOutAtoms, RbUnits, RbJoin, RbSame, RbPack,
    CeScan, CeScan8, CeFar, CeChoose, CeSupports, CeAtoms, CeQuery, CePairs, CeClose, CeYa, CeRows, CeWindows, CeRank, CeJoin, CeOutGroups, CeOutAtoms, CeUnits, CePack, CePlace, CeFill, CeLong, CeSphere, CeTouch, CeGain, CeGain64, CeConfine, CeConfineCp, CeConfineOwn, CeConfineOwnCp, CeBall,
    // flow Net; Cp: with the pushed orbitals Cp in the place of C
    NTurn, NStart, NAssemble, NPot1, NPot2, NPot4, NCoul1, NCoul2, NCoul4, NSumMoved, NSumMix, NCharges, OrderCp, NList2Cp, NPush, NOverlapCp, NProjectCp, NFirstOrder,
    NAtomsNq, NAtomsDq, NAtomsWideNq, NAtomsWideDq, NPairs, NPairsWide, NGroups, NGroupsCp, NCouple, NPushCp, NStep, NForces,
    // `index` other than terms (omm_index.cl)
    // IxFill, IxBound, IxMasksMerge, IxMasksLook, IxPairsMerge, IxPairsLook, IxLengths, IxWords, IxTable); before E82
    IxFill, IxBound, IxMasksMerge, IxMasksLook, IxPairsMerge, IxPairsLook, IxLengths, IxWords, IxTable,
    // `support` = Spheres (omm_spheres.cl)
    SpCentres, SpAtoms, SpRows, SpColumns, SpPairs, SpMoved, SpInside,
    // and no term lists (omm_masks.cl)
    MkMerge, MkLook, MkResidualMerge, MkResidualLook, MkFill, MkFillResidual);
impl K {
    /// What takes the place of a launch of the old flow; empty: it stays. Products that the old flow fuses are apart here: with one partial sum per launch a work-group needs half the local memory and more of them run at once (A and R at 10 000 atoms 0.72 instead of 1.75 ms, equal at 203 atoms).
    fn terms(self) -> &'static [K] { match self { K::OverlapR => &[K::TOverlapR], K::Project2 => &[K::TOverlapR, K::TProjectA], K::MixPush => &[K::TPush], K::MixStep => &[K::TPush, K::TMixRes], K::MulRA => &[K::TMulRA], K::Residual => &[K::TResidual], K::ResidualY => &[K::TResidualY], K::Groups => &[K::TGroups], K::Pauli => &[K::TPauli], K::Predict => &[K::TPredict], K::Step => &[K::TStep], K::Density => &[K::TDensityD, K::TDensityW], _ => &[] } }
}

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

/// Launches of the flow Terms that the old flow does not have. The arguments of the last three are set when the lists are built.
fn launches_terms(tail: f32, wg: usize) -> Vec<(K, &'static str, Size, Vec<Ar>)> {
    use {Ar::*, Cnt::*, Size::*, Bu as b}; let it = |c| Items(c, wg); let en = V([-8.0, 1.0 / 8.0, 0.01, 0.0]); let flat = |c| Groups(c, lmo_lists::WF);
    let l = |q: char, m: &[Bu]| -> Vec<Ar> { let j = JOINS.iter().find(|j| j.q == q).unwrap_or_else(|| panic!("lmo_engine: no list {q}")); [j.to[0], j.to[1], j.to[2], j.out, j.to[3]].iter().chain(m).map(|&v| B(v)).collect() };
    let rows = |m: &[Bu]| -> Vec<Ar> { [b::Job, b::Ywork, b::Row, b::Col, b::Arow, b::Slot].iter().chain(m).map(|&v| B(v)).collect() }; let charges = |q0, o| vec![C(N), B(b::YrowA), B(b::Ywork), B(b::Qy), B(q0), B(o)];
    vec![
        (K::TApplySC, "ot_apply", flat(LH), l('H', &[b::S, b::C, b::SC])), (K::TApplySX, "ot_apply", flat(LH), l('H', &[b::S, b::X, b::SX])), (K::TApply2, "ot_apply2", flat(LH), l('H', &[b::H, b::S, b::C, b::HC, b::SC])),
        (K::RowsSC, "ot_rows", Jobs, rows(&[b::S, b::Xa, b::SC])), (K::RowsSX, "ot_rows", Jobs, rows(&[b::S, b::Xa, b::SX])), (K::Rows2, "ot_rows2", Jobs, rows(&[b::H, b::S, b::Xa, b::HC, b::SC])),
        (K::TOverlapR, "ot_project", flat(LP), l('P', &[b::C, b::SC, b::R])), (K::TProjectA, "ot_project_a", flat(LP), l('P', &[b::C, b::HC, b::A])),
        (K::TPush, "ot_push", flat(LX), l('X', &[b::Odiag, b::C, b::R, b::Lm])), (K::TMixRes, "ot_mix_res", flat(LX), l('X', &[b::Res, b::Bc, b::Rm])), (K::TMulRA, "ot_multiply", flat(LM), l('M', &[b::R, b::A, b::A, b::L])),
        (K::TResidual, "ot_residual", Groups(LR, lmo_lists::WR), [b::Rwg, b::Rstage, b::Rit, b::Rct, b::Run, b::Rout, b::HC, b::SC, b::R, b::K, b::Res].map(B).to_vec()), (K::TResidualY, "ot_residual_y", it(Ny), vec![C(Ny), B(b::Yblk), B(b::Orow), B(b::Oblk), B(b::YrowA), B(b::Ywork), B(b::HC), B(b::SC), B(b::R), B(b::K), B(b::E)]),
        (K::TGroups, "ot_groups", it(G), vec![C(G), B(b::Xrow), B(b::Gdiag), B(b::C), B(b::A), B(b::Eg), B(b::Sh)]), (K::TPauli, "ol_pauli", it(No), vec![C(No), U(0), B(b::Oblk), B(b::Gdiag), B(b::A), B(b::R), B(b::K)]),
        (K::TPredict, "os_diag_step", it(Nx), vec![C(Nx), U(0), B(b::Xblk), B(b::Gdiag), B(b::C), B(b::R), B(b::A), B(b::Res), B(b::Th), en, F(0.0), F(0.0), B(b::X)]),
        (K::TStep, "ot_step", flat(LN), [l('N', &[b::Xblk, b::Eg, b::M, b::Pm, b::Rm, b::Lm, b::C]), vec![C(Nx), U(0), B(b::HC3), B(b::HF3), F(tail)]].concat()), // 13 slot, as in Step
        (K::TRightCharge, "ot_right_charge", flat(LU), l('U', &[b::C, b::R, b::SC, b::U, b::Qy])), (K::TCharges, "ot_charges", it(N), charges(b::Q0, b::Dq)), (K::TShift, "ot_shift", flat(LF), l('F', &[b::Xblk, b::C, b::SC, b::Dv, b::T])), (K::TShiftAdd, "ot_shift_add", it(No), vec![C(No), B(b::Mir), B(b::T), B(b::A)]),
        (K::TRightE, "ot_right", flat(LU), l('U', &[b::C, b::K, b::E])), (K::TDensityD, "ot_density_one", flat(LD), [l('D', &[b::C, b::U]), vec![F(1.0), B(b::D)]].concat()), (K::TDensityW, "ot_density_one", flat(LD), [l('D', &[b::C, b::E]), vec![F(2.0), B(b::W)]].concat()),
        (K::TContract, "ot_contract", flat(LF), l('F', &[b::X, b::SC, b::L])), (K::TContractSym, "os_lin", it(No), vec![C(No), B(b::Mir), F(2.0), B(b::L), F(0.0), B(b::L), I(1), B(b::T)]), (K::TMoved, "ot_moved", flat(LU), l('U', &[b::C, b::X, b::SC, b::SX, b::R, b::T, b::Qy])), (K::TChargesMoved, "ot_charges", it(N), charges(b::Zero, b::Dq1)),
        (K::ListJoin, "tl_join", Fixed(0, 64), vec![]), (K::ListResidual, "tl_residual", Fixed(0, 64), vec![]), (K::ListSlots, "tl_slots", Fixed(0, 64), vec![]),
        // rebuild on the GPU, arguments set there
        (K::RbResidualY, "rb_residual_y", it(Ny), [b::OuU, b::Yblk, b::Orow, b::Oblk, b::YrowA, b::Ywork, b::HC, b::SC, b::R, b::K, b::E].iter().fold(vec![C(Ny)], |mut v, &q| { v.push(B(q)); v })), (K::RbFar, "rb_far", Fixed(0, 64), vec![]), (K::RbNear, "rb_near", Fixed(0, 64), vec![]), (K::RbRemap, "rb_remap", Fixed(0, 64), vec![]), (K::RbMirror, "rb_mirror", Fixed(0, 64), vec![]), (K::RbReverse, "rb_reverse", Fixed(0, 64), vec![]), (K::RbTurn, "rb_turn", Fixed(0, 64), vec![]), (K::RbIncident, "rb_incident", Fixed(0, 64), vec![]), (K::RbChoose, "rb_choose", Fixed(0, 32), vec![]), (K::RbFrom, "rb_from", Fixed(0, 64), vec![]), (K::RbReach, "rb_reach", Fixed(0, 32), vec![]), (K::RbTranspose, "rb_transpose", Fixed(0, 64), vec![]),
        (K::RbPairs, "rb_pairs", Fixed(0, 32), vec![]), (K::RbClose, "rb_close", Fixed(0, 32), vec![]), (K::RbRank, "rb_rank", Fixed(0, 64), vec![]), (K::RbList, "rb_list", Fixed(0, 64), vec![]), (K::RbMir, "rb_mir", Fixed(0, 64), vec![]), (K::RbOutGroups, "rb_out_groups", Fixed(0, 64), vec![]), (K::RbOutAtoms, "rb_out_atoms", Fixed(0, 64), vec![]), (K::RbUnits, "rb_units", Fixed(0, 64), vec![]), (K::RbJoin, "rb_join", Fixed(0, 64), vec![]), (K::RbSame, "rb_same", Fixed(0, 64), vec![]), (K::RbPack, "rb_pack", Fixed(0, 32), vec![]),
        // the same through cells
        (K::CeScan, "ce_scan", Fixed(0, 256), vec![]), (K::CeScan8, "ce_scan8", Fixed(0, 256), vec![]), (K::CeFar, "ce_far", Fixed(0, 32), vec![]), (K::CeChoose, "ce_choose", Fixed(0, 32), vec![]), (K::CeSupports, "ce_supports", Fixed(0, 32), vec![]), (K::CeAtoms, "ce_atoms", Fixed(0, 64), vec![]), (K::CeQuery, "ce_query", Fixed(0, 64), vec![]), (K::CePairs, "ce_pairs", Fixed(0, 32), vec![]), (K::CeClose, "ce_close", Fixed(0, 32), vec![]), (K::CeYa, "ce_ya", Fixed(0, 32), vec![]), (K::CeRows, "ce_rows", Fixed(0, 32), vec![]), (K::CeWindows, "ce_windows", Fixed(0, 64), vec![]),
        (K::CeRank, "ce_rank", Fixed(0, 64), vec![]), (K::CeJoin, "ce_join", Fixed(0, 64), vec![]), (K::CeOutGroups, "ce_out_groups", Fixed(0, 64), vec![]), (K::CeOutAtoms, "ce_out_atoms", Fixed(0, 64), vec![]), (K::CeUnits, "ce_units", Fixed(0, 64), vec![]), (K::CePack, "ce_pack", Fixed(0, 32), vec![]), (K::CePlace, "ce_place", Fixed(0, 64), vec![]), (K::CeFill, "ce_fill", Fixed(0, 64), vec![]), (K::CeLong, "ce_long", Fixed(0, 64), vec![]), (K::CeSphere, "ce_sphere", Fixed(0, 32), vec![]), (K::CeTouch, "ce_touch", Fixed(0, 32), vec![]),
        (K::CeGain, "ce_gain", Fixed(PARTS, 64), vec![U(PARTS as u32), C(Ny), B(b::Yblk), B(b::Xrow), B(b::Xblk), B(b::Wy), B(b::Part)]), (K::CeGain64, "ce_gain64", Items(Ny, 64), vec![C(Ny), B(b::Yblk), B(b::Xrow), B(b::Xblk), B(b::Wy), B(b::U)]),
        (K::CeConfine, "ce_confine", it(Nx), vec![C(Nx), F(0.0), B(b::Fc), B(b::C), B(b::Res)]), (K::CeConfineCp, "ce_confine", it(Nx), vec![C(Nx), F(0.0), B(b::Fc), B(b::Cp), B(b::Res)]),
        (K::CeConfineOwn, "ce_confine_own", it(G), vec![C(G), F(0.0), B(b::Xrow), B(b::Gdiag), B(b::Fc), B(b::C), B(b::A)]), (K::CeConfineOwnCp, "ce_confine_own", it(G), vec![C(G), F(0.0), B(b::Xrow), B(b::Gdiag), B(b::Fc), B(b::Cp), B(b::A)]), (K::CeBall, "ce_ball", Fixed(0, 64), vec![]),
    ]
}
/// Arguments of `tl_join` for one list: count of the terms (fill = 0) or writing them; o0 = place of its outputs in Num and First.
fn join_args(j: &Join, o0: usize, fill: i32) -> Vec<Ar> { let side = |s: &Side| vec![Ar::B(s.0), Ar::B(s.1), Ar::U(s.2), Ar::U(s.3), Ar::B(s.4), Ar::U(s.5)]; [vec![Ar::U(o0 as u32), Ar::I(fill), Ar::I(j.swap as i32), Ar::B(j.out), Ar::B(j.blk)], side(&j.a), side(&j.b), vec![Ar::B(B::Num), Ar::B(B::First), Ar::B(if fill == 1 { j.to[3] } else { B::Dummy })]].concat() }
/// The same for `tl_residual`.
fn residual_args(o0: usize, fill: i32) -> Vec<Ar> { vec![Ar::U(o0 as u32), Ar::I(fill), Ar::B(B::Unit), Ar::B(B::Rout), Ar::B(B::Cat), Ar::B(B::Orow), Ar::B(B::Oblk), Ar::B(B::Mir), Ar::B(B::YrowA), Ar::B(B::Ywork), Ar::B(B::Num), Ar::B(B::First), Ar::B(if fill == 1 { B::Rct } else { B::Dummy })] }

/// Launches of the flow Net that the flow Terms does not have.
fn launches_net(tail: f32, pull: f32, wg: usize) -> Vec<(K, &'static str, Size, Vec<Ar>)> {
    use {Ar::*, Cnt::*, Size::*, Bu as b, Wt as w}; let it = |c| Items(c, wg); let flat = |c| Groups(c, lmo_lists::WF); let en = V([-8.0, 1.0 / 8.0, 0.01, 0.0]); let bufs = |m: &[Bu]| -> Vec<Ar> { m.iter().map(|&v| B(v)).collect() }; let net = |v: &[Wt]| v.iter().map(|&x| W(x)).collect::<Vec<_>>();
    let l = |q: char, m: &[Bu]| -> Vec<Ar> { let j = JOINS_NET.iter().find(|j| j.q == q).unwrap_or_else(|| panic!("lmo_engine: no list {q}")); [j.to[0], j.to[1], j.to[2], j.out, j.to[3]].iter().chain(m).map(|&v| B(v)).collect() };
    let pot = || [vec![C(N)], bufs(&[b::Xyz, b::Xq, b::Species, b::Gtab, b::V])].concat(); let coul = || [vec![C(N)], bufs(&[b::Xyz, b::Xq, b::Species, b::Gtab, b::Dq, b::Nq]), vec![F(0.0)], bufs(&[b::Qs, b::Dv, b::V, b::Gf])].concat(); // 7 charge factor
    let groups = |c| [vec![C(G)], bufs(&[b::Xrow, b::Gdiag, c, b::A, b::Eg, b::Sh])].concat();
    let atoms = |q| [vec![C(N)], bufs(&[b::Species, q, b::V, b::Xyz, b::Row, b::Col]), net(&[w::Ma0, w::Ma1, w::Ma2, w::Ma3]), bufs(&[b::Pan, b::Pbn, b::Oan, b::Tb])].concat();
    let pairs = [bufs(&[b::Upr, b::Prs, b::Xyz, b::Norb, b::H0, b::S, b::Pan, b::Pbn]), net(&[w::Mwf, w::Pair0b, w::Pair2w, w::Pair2b, w::Pair4w, w::Pair4b]), bufs(&[b::Pm])].concat();
    vec![
        (K::NTurn, "nt_turn", it(N), [vec![C(N)], bufs(&[b::Nrow, b::Ncol, b::Xold, b::Xyz, b::Rot]), vec![U(0), I(0)], bufs(&[b::Qs, b::Qh, b::Nq, b::Xq])].concat()), (K::NStart, "nt_start", it(Nx), [vec![C(Nx), B(b::Xblk), B(b::Rot), U(0), I(0), F(pull)], bufs(&[b::Hist, b::Cref, b::C])].concat()), // slot and five frames: 6, 7 and 3, 4
        (K::NAssemble, "nt_assemble", it(Nb), [vec![C(Nb)], bufs(&[b::Brow, b::Col, b::Xyz, b::Species, b::Norb, b::Onsite, b::Skt, b::Skp, b::V, b::H0, b::S, b::H])].concat()),
        (K::NPot1, "nt_potential1", Share(N, 1), pot()), (K::NPot2, "nt_potential2", Share(N, 2), pot()), (K::NPot4, "nt_potential4", Share(N, 4), pot()), (K::NCoul1, "nt_coulomb1", Share(N, 1), coul()), (K::NCoul2, "nt_coulomb2", Share(N, 2), coul()), (K::NCoul4, "nt_coulomb4", Share(N, 4), coul()),
        (K::NSumMoved, "nt_charge_sum", it(N), vec![C(N), B(b::Dq), F(1.0), B(b::Dq1), F(SCREEN), B(b::Xyz), B(b::Nq), B(b::Xq)]), (K::NSumMix, "nt_charge_sum", it(N), vec![C(N), B(b::Nq), F(0.0), B(b::Dq), F(0.0), B(b::Xyz), B(b::Nq), B(b::Xq)]), // 2, 4 factors
        (K::NCharges, "nt_charges", flat(N), [vec![C(N)], bufs(&[b::YrowA, b::Ywork, b::Qy, b::Q0, b::Xyz, b::Dq, b::Xq])].concat()),
        (K::OrderCp, "os_atom_order", it(Nx), vec![C(Nx), B(b::Ablk), B(b::Cp), B(b::Xa)]), (K::NList2Cp, "ot_apply2", flat(LH), l('H', &[b::H, b::S, b::Cp, b::HC, b::SC])),
        (K::NPush, "nt_push", flat(LX), l('X', &[b::Odiag, b::C, b::R, b::Cp])), (K::NPushCp, "ot_push", flat(LX), l('X', &[b::Odiag, b::Cp, b::R, b::Lm])), (K::NOverlapCp, "ot_project", flat(LP), l('P', &[b::Cp, b::SC, b::R])), (K::NProjectCp, "ot_project_a", flat(LP), l('P', &[b::Cp, b::HC, b::A])), (K::NFirstOrder, "nt_first_order", flat(LM), l('K', &[b::R, b::A, b::K])),
        (K::NAtomsNq, "nt_atoms", flat(N), atoms(b::Nq)), (K::NAtomsDq, "nt_atoms", flat(N), atoms(b::Dq)), (K::NAtomsWideNq, "nt_atoms_wide", it(N), atoms(b::Nq)), (K::NAtomsWideDq, "nt_atoms_wide", it(N), atoms(b::Dq)), (K::NPairs, "nt_pairs", flat(Nup), pairs.clone()), (K::NPairsWide, "nt_pairs_wide", it(Nup), [vec![C(Nup)], pairs].concat()),
        (K::NGroups, "nt_groups", flat(G), groups(b::C)), (K::NGroupsCp, "nt_groups", flat(G), groups(b::Cp)), (K::NCouple, "nt_couple", Times(No, 4, wg), [vec![X(No, 4)], bufs(&[b::Oblk, b::A, b::R, b::Eg]), net(&[w::Bnet0w, w::Bnet0b, w::Bnet2w, w::Bnet2b, w::Bnet4w, w::Bnet4b]), bufs(&[b::Bc])].concat()),
        (K::NStep, "nt_apply", flat(LN), [l('N', &[b::Pm, b::Rm, b::Lm, b::Cp, b::Eg, b::Sh, b::Th]), vec![en], bufs(&[b::Oan, b::Tb]), net(&[w::Orb0w, w::Orb0b, w::Orb2w, w::Orb2b, w::Orb4w, w::Orb4b]), vec![F(tail), B(b::C)]].concat()),
        (K::NForces, "nt_forces", flat(N), bufs(&[b::Row, b::Col, b::Xyz, b::Species, b::Norb, b::Skt, b::Skp, b::Roff, b::Rec, b::D, b::W, b::V, b::Gf, b::Ft])),
    ]
}

/// s(r) = 1 - r gamma(r), short-range part of the charge interaction; a, b = 3.2 U [Ha], r [Bohr].
fn gamma_short(a: f64, b: f64, r: f64) -> f64 {
    if (a - b).abs() < 1e-4 { let t = 0.5 * (a + b) * r; return (-t).exp() * (1.0 + 0.6875 * t + 0.1875 * t * t + t.powi(3) / 48.0); }
    let d = a * a - b * b; let f = |a: f64, b: f64, d: f64| (-a * r).exp() * (0.5 * b.powi(4) * a / (d * d) * r - (b.powi(6) - 3.0 * b.powi(4) * a * a) / d.powi(3)); f(a, b, d) + f(b, a, -d)
}

struct Call { k: Kernel, name: &'static str, size: Size, args: Vec<Ar>, global: usize, local: usize }

pub struct LmoEngine {
    rt: GpuRuntime, cfg: LmoConfig, buf: Vec<(Mem, usize)>, net: [Vec<Mem>; 2], cold_net: bool, calls: Vec<Option<Call>>, order: Order, cnt: [usize; Cnt::ALL.len()], dmax: usize, n: usize,
    sp: Vec<usize>, rrep: [[f64; 4]; 4], lists: AtomLists, sup: Supports, /* after a rebuild on the GPU: pairs outside the lists; `lists` and `sup` stay those of the last host rebuild then */ guard: Option<Guard>, kt: [u32; 9], room: usize, /* rebuild_cells: room for the atoms within reach of a group and for its partners, 0 = not known yet; usual = 1.5 times the mean number of atoms within reach */ top: usize, part: usize, usual: usize, /* rebuilds on the path so far */ nren: usize, /* the next rebuild chooses the atoms anew (`gain`) */ grow: bool, homes: Vec<Vec<u32>>, orbs: Vec<Vec<usize>>,
    xs: [Vec<[f64; 3]>; 5], n_xs: usize, slot: usize, good: bool, it: usize, fresh_geometry: bool, cf: f64, rho: Vec<f64>, have_rho: bool, ready: bool, /* `index`: words per pair (masks) or in all (pairs), words in TmF */ ixroom: usize, ixwords: usize, /* flow Net: v and H of this geometry are there; the ring of `update` holds the first step */ h_ready: bool, ring: bool,
    prof: Option<Vec<(f64, usize)>>, t0: Instant, h_xyz: Vec<f32>, h_f: Vec<f32>, h_dq: Vec<f32>, h_nq: Vec<f32>, f: Vec<[f64; 3]>, pub stats: LmoStats,
    /// Confinement: is it on (not during the cold start and settling), f and |df/dd| [1/Å] of every block.
    fenced: bool, fence: Vec<f32>, slope: Vec<f32>,
    /// Lists by geometry (`fill`): in use, radius of every group [Å].
    full: bool, radius: Vec<f64>, frags: (Vec<u32>, Vec<Vec<u32>>),
    /// `support` = Spheres: room for the atoms of a sphere, 0 = not known yet; new lists before the next geometry; this one was computed with lists that had become too short; what `sp_moved` and `sp_inside` answered.
    sroom: usize, due: bool, late: bool, h_moved: Vec<f32>, h_lacks: Vec<u32>,
    /// No term lists (lmo_masks.rs): words of the index data per output of every list, words of the two masks of the residual.
    mroom: [usize; 9], mwords: [usize; 2],
    /// Uploads that may still be under way (lmo_resident.rs): their arrays live until a later read has come back.
    stash: Vec<Box<dyn std::any::Any + Send>>,
}
/// Classes of radii [Å] for `fill_class`.
const CLASSES: [f64; 7] = [4.0, 6.0, 8.0, 11.0, 16.0, 22.0, 32.0];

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

        lap("tables"); let lists = AtomLists::new(&sp, x, cfg.rcut, &rrep, cfg.skin, cfg.threads)?; let dmax = lists.max_neighbours() + 12;
        let net_flow = cfg.flow == Flow::Net; let (skt, skp) = sk_table(&pk.ctrl, &pk.meta, &pk.parm, nc); let far = rrep.iter().flatten().fold(0.0, |a: f64, &b| a.max(b)); if net_flow && far > cfg.rcut { return bad(format!("LmoEngine::new: repulsion reaches {far:.2} Å, the forces of the flow Net are summed over the neighbours within rcut {} Å", cfg.rcut)); }
        let terms = matches!(cfg.flow, Flow::Terms | Flow::Net); if cfg.gain > 0.0 && (!terms || cfg.gain_every == 0) { return bad(format!("LmoEngine::new: gain = {} needs the flow Terms or Net and gain_every > 0, got {:?} and {}", cfg.gain, cfg.flow, cfg.gain_every)); } if cfg.settle > 0 && (!terms || cfg.settle_steps == 0) { return bad(format!("LmoEngine::new: settle = {} needs the flow Terms or Net and settle_steps > 0, got {:?} and {}", cfg.settle, cfg.flow, cfg.settle_steps)); } if cfg.confine != 0.0 && !(cfg.confine > 0.0 && cfg.confine.is_finite() && cfg.flow == Flow::Net && cfg.cell_rebuild && !cfg.host_rebuild && cfg.settle_steps > 0) { return bad(format!("LmoEngine::new: confine = {} needs a positive number, the flow Net, rebuilds through cells and settle_steps > 0, got {:?} and {}", cfg.confine, cfg.flow, cfg.settle_steps)); } if cfg.fill != 0.0 && !(cfg.fill > 0.0 && cfg.fill.is_finite() && cfg.flow == Flow::Net && cfg.cell_rebuild && !cfg.host_rebuild && cfg.settle_steps > 0 && cfg.gain == 0.0) { return bad(format!("LmoEngine::new: fill = {} needs a positive number, the flow Net, rebuilds through cells, settle_steps > 0 and no gain, got {:?}, {} and {}", cfg.fill, cfg.flow, cfg.settle_steps, cfg.gain)); } if !(cfg.fill_margin >= 0.0 && cfg.fill_margin.is_finite()) || (cfg.fill == 0.0 && (cfg.fill_margin > 0.0 || cfg.fill_class)) { return bad(format!("LmoEngine::new: fill_margin = {} (fill_class {}) must be >= 0 and needs fill, got {}", cfg.fill_margin, cfg.fill_class, cfg.fill)); } let mut src = vec![include_str!("sparse_hs.cl"), include_str!("sparse_gamma.cl"), if cfg.flow == Flow::Old { "" } else { ALIGNED }, include_str!("omm_sparse.cl"), include_str!("omm_learned.cl")]; if terms { src.extend([include_str!("omm_terms.cl"), include_str!("omm_lists.cl"), include_str!("omm_rebuild.cl"), include_str!("omm_cells.cl")]); } if net_flow { src.push(include_str!("omm_net.cl")); }
        cfg.test_spheres()?; if cfg.support == Support::Spheres { src.push(include_str!("omm_spheres.cl")); }
        // before E82: if cfg.index != Index::Terms { if !net_flow || cfg.host_lists || !(cfg.cell_rebuild || cfg.host_rebuild) { return bad(format!("LmoEngine::new: index = {:?} needs the flow Net, lists made on the GPU and rebuilds through cells or on the host, got flow {:?}, host_lists {}, cell_rebuild {}, host_rebuild {}", cfg.index, cfg.flow, cfg.host_lists, cfg.cell_rebuild, cfg.host_rebuild)); } src.push(include_str!("omm_index.cl")); }
        if cfg.index != Index::Terms { if !net_flow || cfg.host_lists || !(cfg.cell_rebuild || cfg.host_rebuild) { return bad(format!("LmoEngine::new: index = {:?} needs the flow Net, lists made on the GPU and rebuilds through cells or on the host, got flow {:?}, host_lists {}, cell_rebuild {}, host_rebuild {}", cfg.index, cfg.flow, cfg.host_lists, cfg.cell_rebuild, cfg.host_rebuild)); } src.push(include_str!("omm_index.cl")); } let more = if cfg.masks() { masks::source()? } else { String::new() }; src.push(&more);
        let prog = ocl::Program::builder().devices(rt.device().clone()).src(src.concat()).cmplr_opt(format!("-DDFAC=1.0f -DPUSH=1.0f -DDEAD=0.0f -DSTEP={:?}f -DDMAX={dmax} -DWF={} -DWR={} -DNSR={} -DNPC={} -cl-mad-enable -cl-fast-relaxed-math{}", cfg.step_len, lmo_lists::WF, lmo_lists::WR, lmo_lists::STAGE_MAX + 1, lmo_lists::PIECE, if net_flow { format!(" -DNCT={} -DMINT={max_int}", nc + 2) } else { String::new() })).build(rt.context()).map_err(map_ocl_err)?; lap("program");
        // before E82: let mut table = launches(nc as u32, max_int as u32, cfg.tail, cfg.pull, cfg.group); let more = launches_terms(cfg.tail, cfg.group); let last = launches_net(cfg.tail, cfg.pull, cfg.group); if table.len() + more.len() + last.len() + index::launches().len() != K::ALL.len() { return bad(format!("LmoEngine::new: {} launches defined, {} names", table.len() + more.len() + last.len(), K::ALL.len())); }
        let mut table = launches(nc as u32, max_int as u32, cfg.tail, cfg.pull, cfg.group); let more = launches_terms(cfg.tail, cfg.group); let last = launches_net(cfg.tail, cfg.pull, cfg.group); if table.len() + more.len() + last.len() + index::launches().len() + spheres::launches().len() + masks::launches().len() != K::ALL.len() { return bad(format!("LmoEngine::new: {} launches defined, {} names", table.len() + more.len() + last.len(), K::ALL.len())); }
        // the flow Terms has no tables: launches that read one do not exist there, to call one is an error
        if terms { table.retain(|t| !t.3.iter().any(|a| matches!(a, Ar::B(B::PosX | B::PosY | B::PosO | B::PosA)))); table.extend(more); }
        if net_flow { table.extend(last); table.retain(|t| !matches!(t.0, K::TMulRA | K::LinK) && !t.3.iter().any(|a| matches!(a, Ar::B(b) if GONE.contains(b)))); } // the list of TMulRA is another one here
        if cfg.index != Index::Terms { index::convert(cfg.index, &mut table)?; table.extend(index::launches()); }
        if cfg.support == Support::Spheres { table.extend(spheres::launches()); } if cfg.masks() { masks::convert(&mut table)?; table.extend(masks::launches()); }
        let mut calls: Vec<Option<Call>> = K::ALL.iter().map(|_| None).collect(); for (k, name, size, args) in table { calls[k as usize] = Some(Call { k: core::create_kernel(prog.as_core(), name).map_err(ce)?, name, size, args, global: 0, local: 0 }); }
        let new_buf = |words: usize| unsafe { core::create_buffer::<_, u32>(rt.context().as_core(), core::MEM_READ_WRITE, words, None) }.map_err(ce);
        let buf = B::ALL.iter().map(|_| Ok((new_buf(1)?, 1))).collect::<Result<Vec<_>>>()?;
        let put_net = |w: &[f32]| { let mut o = 0; let more = merged(w); NET.iter().map(|&(_, l)| { o += l; &w[o - l..o] }).chain(more.iter().map(|v| &v[..])).map(|v| unsafe { core::create_buffer(rt.context().as_core(), core::MEM_READ_WRITE | core::MEM_COPY_HOST_PTR, v.len(), Some(v)) }.map_err(ce)).collect::<Result<Vec<_>>>() }; let net = [put_net(&p.near)?, put_net(&p.cold)?];
        let stats = LmoStats { buffers: buf.len() + 2 * Wt::ALL.len(), kernels: calls.iter().flatten().count(), ..Default::default() };
        // before E82: let mut s = Self { rt, cfg, buf, net, cold_net: false, calls, order: Order::default(), cnt: [1; Cnt::ALL.len()], dmax, n, sp, rrep, lists: AtomLists::default(), sup: Supports::default(), guard: None, kt: [12, 12, 12, 12, 12, 12, 12, 12, lmo_lists::KTR as u32], room: 2 * dmax, top: 0, part: 0, usual: 0, nren: 0, grow: false, homes: vec![], orbs: vec![], xs: Default::default(), n_xs: 0, slot: 0, good: false, it: 0, fresh_geometry: true, cf: 0.0, rho: vec![0.0; n], have_rho: false, ready: false, ixroom: 0, ixwords: 0, h_ready: false, ring: true, prof: None, t0: Instant::now(), h_xyz: vec![0.0; 4 * n], h_f: vec![0.0; 4 * n], h_dq: vec![0.0; n], h_nq: vec![0.0; n], f: vec![[0.0; 3]; n], stats, fenced: false, fence: vec![], slope: vec![], full: false, radius: vec![], frags: Default::default() };
        // before part c of E82: let mut s = Self { rt, cfg, buf, net, cold_net: false, calls, order: Order::default(), cnt: [1; Cnt::ALL.len()], dmax, n, sp, rrep, lists: AtomLists::default(), sup: Supports::default(), guard: None, kt: [12, 12, 12, 12, 12, 12, 12, 12, lmo_lists::KTR as u32], room: 2 * dmax, top: 0, part: 0, usual: 0, nren: 0, grow: false, homes: vec![], orbs: vec![], xs: Default::default(), n_xs: 0, slot: 0, good: false, it: 0, fresh_geometry: true, cf: 0.0, rho: vec![0.0; n], have_rho: false, ready: false, ixroom: 0, ixwords: 0, h_ready: false, ring: true, prof: None, t0: Instant::now(), h_xyz: vec![0.0; 4 * n], h_f: vec![0.0; 4 * n], h_dq: vec![0.0; n], h_nq: vec![0.0; n], f: vec![[0.0; 3]; n], stats, fenced: false, fence: vec![], slope: vec![], full: false, radius: vec![], frags: Default::default(), mroom: [0; 9], mwords: [0; 2], sroom: 0, due: false, late: false, h_moved: vec![], h_lacks: vec![] };
        let mut s = Self { rt, cfg, buf, net, cold_net: false, calls, order: Order::default(), cnt: [1; Cnt::ALL.len()], dmax, n, sp, rrep, lists: AtomLists::default(), sup: Supports::default(), guard: None, kt: [12, 12, 12, 12, 12, 12, 12, 12, lmo_lists::KTR as u32], room: 2 * dmax, top: 0, part: 0, usual: 0, nren: 0, grow: false, homes: vec![], orbs: vec![], xs: Default::default(), n_xs: 0, slot: 0, good: false, it: 0, fresh_geometry: true, cf: 0.0, rho: vec![0.0; n], have_rho: false, ready: false, ixroom: 0, ixwords: 0, h_ready: false, ring: true, prof: None, t0: Instant::now(), h_xyz: vec![0.0; 4 * n], h_f: vec![0.0; 4 * n], h_dq: vec![0.0; n], h_nq: vec![0.0; n], f: vec![[0.0; 3]; n], stats, fenced: false, fence: vec![], slope: vec![], full: false, radius: vec![], frags: Default::default(), mroom: [0; 9], mwords: [0; 2], sroom: 0, due: false, late: false, h_moved: vec![], h_lacks: vec![], stash: vec![] };
        s.xs = std::array::from_fn(|_| x.to_vec()); s.cnt[Cnt::N as usize] = n; for i in 0..n { s.h_xyz[4 * i + 3] = u[s.sp[i]] as f32; }
        let at = |f: &dyn Fn(usize) -> f32| -> Vec<f32> { s.sp.iter().map(|&k| f(k)).collect() }; let (q0, onsite) = (at(&|k| VALENCE[k]), s.sp.iter().flat_map(|&k| on(k)).collect::<Vec<f32>>()); let th: Vec<f32> = s.sp.iter().flat_map(|&k| p.theta[4 * k..4 * k + 4].to_vec()).collect(); let (z, no): (Vec<u32>, Vec<u32>) = s.sp.iter().map(|&k| (k as u32, if k == 0 { 1 } else { 4 })).unzip();
        s.put(B::Q0, &q0)?; s.put(B::Onsite, &onsite)?; s.put(B::Th, &th)?; s.put(B::Species, &z)?; s.put(B::Norb, &no)?; s.put(B::Meta, &pk.meta)?; s.put(B::Parm, &pk.parm)?; s.put(B::Ctrl, &pk.ctrl)?; s.put(B::Roff, &roff)?; s.put(B::Rec, &rec)?; s.put(B::Gtab, &gtab)?;
        if net_flow { s.put(B::Skt, &skt)?; s.put(B::Skp, &skp)?; } else { s.reserve(B::Gam, n * n)?; } s.reserve(B::Part, 8 * PARTS)?; s.reserve(B::Mix, 2)?; s.set_lists(lists)?; s.cold_start(species, x)?; Ok(s)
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
        match a { Ar::B(b) => core::set_kernel_arg(k, i, ArgVal::mem(self.mem(b))), Ar::W(w) => core::set_kernel_arg(k, i, ArgVal::mem(&self.net[self.cold_net as usize][w as usize])), Ar::C(c) => core::set_kernel_arg(k, i, ArgVal::scalar(&(self.c(c) as u32))), Ar::X(c, m) => core::set_kernel_arg(k, i, ArgVal::scalar(&(self.c(c) as u32 * m))), Ar::U(v) => core::set_kernel_arg(k, i, ArgVal::scalar(&v)), Ar::I(v) => core::set_kernel_arg(k, i, ArgVal::scalar(&v)), Ar::F(v) => core::set_kernel_arg(k, i, ArgVal::scalar(&v)), Ar::V(v) => core::set_kernel_arg(k, i, ArgVal::vector(&Float4::from(v))), Ar::D(v) => core::set_kernel_arg(k, i, ArgVal::scalar(&v)), Ar::L(w) => core::set_kernel_arg(k, i, ArgVal::local::<u32>(&w)) }.map_err(ce)
    }
    /// All arguments and sizes of all kernels, after buffers or counts have changed. Creates nothing.
    fn bind(&mut self) -> Result<()> {
        for c in self.calls.iter().flatten() { for (i, &a) in c.args.iter().enumerate() { self.set(&c.k, i as u32, a).map_err(|e| DftbError::InvalidInput(format!("lmo_engine::bind: {} argument {i} = {a:?}: {e}", c.name)))?; } }
        let cnt = self.cnt; for c in self.calls.iter_mut().flatten() { (c.global, c.local) = match c.size { Size::Groups(k, w) => (cnt[k as usize] * w, w), Size::Times(k, m, w) => ((cnt[k as usize] * m).div_ceil(w) * w, w), Size::Share(k, m) => (cnt[k as usize].div_ceil(m) * 32, 32), Size::Items(k, w) => (cnt[k as usize].div_ceil(w) * w, w), Size::Jobs => (cnt[Cnt::Job as usize] * 32, 32), Size::Fixed(g, l) => (g, l), Size::Square => (cnt[Cnt::N as usize].div_ceil(32) * 32, 32) }; }
        Ok(())
    }
    /// Launch with the changing numbers `v` = (argument, value).
    fn run(&mut self, k: K, v: &[(u32, Ar)]) -> Result<()> {
        if self.terms() && !k.terms().is_empty() { for &t in k.terms() { self.launch(t, v)?; } Ok(()) } else { self.launch(k, v) }
    }
    fn launch(&mut self, k: K, v: &[(u32, Ar)]) -> Result<()> {
        let Some(c) = &self.calls[k as usize] else { return bad(format!("lmo_engine: launch {k:?} is not part of the flow {:?}", self.cfg.flow)) }; for &(i, a) in v { self.set(&c.k, i, a)?; } if c.global == 0 { return Ok(()); }
        let (d, g, l) = if let Size::Square = c.size { (2, [c.global, c.global, 1], [32, 8, 1]) } else { (1, [c.global, 1, 1], [c.local, 1, 1]) };
        let t = if self.prof.is_some() { core::finish(self.rt.queue().as_core()).map_err(ce)?; Some(Instant::now()) } else { None };
        unsafe { core::enqueue_kernel(self.rt.queue().as_core(), &c.k, d, None, &g, Some(l), NO_WAIT, NO_EVENT) }.map_err(|e| DftbError::InvalidInput(format!("lmo_engine: launch {k:?} ({}, {g:?} / {l:?}): {}", c.name, ce(e))))?; self.stats.launches += 1;
        if let (Some(p), Some(t)) = (&mut self.prof, t) { core::finish(self.rt.queue().as_core()).map_err(ce)?; let e = &mut p[k as usize]; e.0 += t.elapsed().as_secs_f64() * 1e3; e.1 += 1; } Ok(())
    }
    fn go(&mut self, ks: &[K]) -> Result<()> { for &k in ks { self.run(k, &[])?; } Ok(()) }
    fn terms(&self) -> bool { matches!(self.cfg.flow, Flow::Terms | Flow::Net) }
    fn net(&self) -> bool { self.cfg.flow == Flow::Net }
    /// Limit for pairs of groups; below 0 the first shared atom decides, whatever the numbers.
    fn tol(&self) -> f32 { if self.cfg.all_pairs { -1.0 } else { self.cfg.pair_tol } }
    /// Groups of the orbitals with the atoms `keep` and the coefficients `coef(orbital, atom)` at the positions `x`: `group`, or `group_near` around the centres with the weights c^2.
    fn grouping(&self, keep: &[Vec<u32>], x: &[[f64; 3]], coef: impl Fn(usize, u32) -> [f32; 4]) -> Result<Vec<Vec<usize>>> {
        if self.cfg.near == 0.0 { return Ok(group(keep, self.n)); } let mut ce = Vec::with_capacity(keep.len());
        for (i, k) in keep.iter().enumerate() { let mut s = [0.0; 4]; for &a in k { let w: f64 = coef(i, a).iter().map(|&v| (v as f64).powi(2)).sum(); for q in 0..3 { s[q] += w * x[a as usize][q]; } s[3] += w; } if !(s[3] > 0.0 && s[3].is_finite()) { return bad(format!("lmo_engine::grouping: weight of orbital {i} on its {} atoms is {}", k.len(), s[3])); } ce.push([s[0] / s[3], s[1] / s[3], s[2] / s[3]]); }
        let g = group_near(keep, self.n, &ce, self.cfg.near, self.cfg.alike); let mut c = [0usize; 5]; for o in &g { c[o.len()] += 1; } log::info!("lmo_engine: compact groups within {} Å: {} groups of {} orbitals, with 1, 2, 3, 4 orbitals: {:?}", self.cfg.near, g.len(), keep.len(), &c[1..]); Ok(g)
    }
    /// Launch with `n` items and all arguments given: only for the lists, never within a geometry.
    fn build(&mut self, k: K, n: usize, args: &[Ar]) -> Result<()> {
        if n == 0 { return Ok(()); } let q = self.calls[k as usize].as_ref().ok_or_else(|| DftbError::InvalidInput(format!("lmo_engine: launch {k:?} is not part of the flow {:?}", self.cfg.flow)))?; let w = q.local.max(64);
        for (i, &a) in [Ar::U(n as u32)].iter().chain(args).enumerate() { self.set(&q.k, i as u32, a).map_err(|e| DftbError::InvalidInput(format!("lmo_engine::build: {} argument {i} = {a:?}: {e}", q.name)))?; }
        unsafe { core::enqueue_kernel(self.rt.queue().as_core(), &q.k, 1, None, &[n.div_ceil(w) * w, 1, 1], Some([w, 1, 1]), NO_WAIT, NO_EVENT) }.map_err(|e| DftbError::InvalidInput(format!("lmo_engine: launch {k:?} with {n} items: {}", ce(e))))?; self.stats.launches += 1; Ok(())
    }

    // ---- lists and supports ----
    fn size_work(&mut self) -> Result<()> { let net = self.net(); for &(b, c, w) in WORK.iter().filter(|e| !net || !GONE.contains(&e.0)).chain(WORK_NET.iter().filter(|_| net)) { self.reserve(b, w * self.c(c).max(1))?; } self.bind() }
    fn set_lists(&mut self, l: AtomLists) -> Result<()> {
        if l.max_neighbours() > self.dmax { return bad(format!("lmo_engine: {} neighbours of one atom within {} Å, kernels compiled for {}: build a new engine at this geometry", l.max_neighbours(), self.cfg.rcut + self.cfg.skin, self.dmax)); }
        let k: Vec<i32> = l.pairs.iter().map(|p| p[2]).collect(); for (c, v) in [(Cnt::Nb, l.h.col.len()), (Cnt::Np, l.pairs.len()), (Cnt::Nr, l.rpairs.len()), (Cnt::Npr, l.prs.len())] { self.cnt[c as usize] = v; }
        self.put(B::Row, &l.h.ptr)?; self.put(B::Col, &l.h.col)?; self.put(B::Brow, &l.brow)?; self.put(B::Hdiag, &l.hdiag)?; self.put(B::Pairs, l.pairs.as_flattened())?; self.put(B::PairsK, &k)?; self.put(B::Rpairs, l.rpairs.as_flattened())?; self.put(B::Fp, &l.fp)?; self.put(B::Fl, &l.fl)?; self.put(B::Gp, &l.gp)?; self.put(B::Gl, &l.gl)?;
        self.put(B::Nrow, &l.turn.ptr)?; self.put(B::Ncol, &l.turn.col)?; self.put(B::Prs, l.prs.as_flattened())?; self.put(B::Prow, &l.prow)?;
        if self.net() { let upr: Vec<u32> = (0..l.prs.len() as u32).filter(|&k| l.prs[k as usize][0] < l.prs[k as usize][1]).collect(); self.cnt[Cnt::Nup as usize] = upr.len(); self.put(B::Upr, &upr)?; } self.lists = l; Ok(())
    }
    fn set_supports(&mut self, mut s: Supports) -> Result<()> {
        let mut t = Instant::now(); let blk = |r: &Rows| r.blocks().into_flattened(); let mut turn = 0; for j in &mut s.job { j[3] = turn; turn += self.lists.h.row(j[0] as usize).len() as u32; } // place in `slot`, see ot_rows
        for (c, v) in [(Cnt::G, s.x.n()), (Cnt::Nx, s.x.col.len()), (Cnt::Ny, s.y.col.len()), (Cnt::No, s.o.col.len()), (Cnt::Nu, s.up.len()), (Cnt::Job, s.job.len())] { self.cnt[c as usize] = v; }
        self.put(B::Xrow, &s.x.ptr)?; self.put(B::Xblk, &blk(&s.x))?; self.put(B::Yblk, &blk(&s.y))?; self.put(B::Orow, &s.o.ptr)?; self.put(B::Oblk, &blk(&s.o))?; self.put(B::Up, s.up.as_flattened())?; self.put(B::Mir, &s.mir)?; if !self.terms() { self.put(B::PosX, &s.pos_x)?; self.put(B::PosY, &s.pos_y)?; self.put(B::PosO, &s.pos_o)?; self.put(B::PosA, &s.pos_a)?; }
        self.put(B::Arow, &s.a.ptr)?; self.put(B::Ablk, s.ablk.as_flattened())?; self.put(B::Job, s.job.as_flattened())?; self.put(B::Ywork, s.ywork.as_flattened())?; self.sup = s; self.stats.part("upload of index arrays", &mut t); if self.terms() { self.set_terms()?; t = Instant::now(); } self.size_work()?; self.stats.part("buffers and arguments", &mut t); Ok(())
    }
    /// Term lists of the present supports (lmo_lists.rs). The terms are found on the GPU in two passes, count and fill; between them the host divides the outputs among work-groups. One synchronization.
    fn set_terms(&mut self) -> Result<()> {
        let joins: &'static [Join; 8] = if self.net() { &JOINS_NET } else { &JOINS }; let mut t = Instant::now(); let nt = self.cfg.threads; if !self.order.fits(&self.sup) { self.order = Order::new(&self.sup, self.lists.x0())?; self.stats.orders += 1; } self.stats.part("lists: order of the outputs", &mut t);
        let nog: Vec<u32> = self.orbs.iter().map(|o| o.len() as u32).collect(); let mut p = Plan::new(&self.sup, &self.lists, &self.order, &nog, nt)?; if self.net() { let xb = self.sup.x.blocks(); for o in &mut p.x { let [g, a] = xb[o[0] as usize]; (o[1], o[2]) = (g, a); } } /* nt_apply wants them */ let s = &self.sup; let (mut gdiag, mut odiag) = (vec![0u32; s.o.n()], vec![0u32; s.o.col.len()]);
        for g in 0..s.o.n() { let k = s.o.find(g, g).ok_or_else(|| DftbError::InvalidInput(format!("lmo_engine::set_terms: pair ({g}, {g}) of groups is missing")))?; gdiag[g] = k as u32; odiag[k] = 1; } self.stats.part("lists: outputs", &mut t);
        let (hblk, yrow, yrowa) = (self.lists.h.blocks(), self.sup.y.ptr.clone(), self.sup.ya.ptr.clone()); self.put(B::Hblk, hblk.as_flattened())?; self.put(B::Yrow, &yrow)?; self.put(B::YrowA, &yrowa)?; self.put(B::Gdiag, &gdiag)?; self.put(B::Odiag, &odiag)?; let cat = self.order.cat.clone(); self.put(B::Cat, &cat)?;
        for (b, o) in [(B::OuP, &p.p), (B::OuF, &p.f), (B::OuX, &p.x), (B::OuU, &p.u), (B::OuD, &p.d), (B::Rout, &p.rout)] { self.put(b, o.as_flattened())?; } self.put(B::Unit, p.unit.as_flattened())?; self.put(B::Rstage, &p.stage)?; self.reserve(B::Dummy, 1)?; self.stats.part("lists: upload of the outputs", &mut t);
        // how many terms has each output?
        let size = |b: B| match b { B::OuP => p.p.len(), B::OuF => p.f.len(), B::OuX => p.x.len(), B::OuU => p.u.len(), _ => p.d.len() }; let mut at = vec![0usize]; for j in joins { at.push(at[at.len() - 1] + size(j.out)); } let nr = p.unit.len(); let all = at[8] + nr;
        // before E82: let (join, resid) = (join_args, residual_args);
        let (join, resid) = (join_args, residual_args); let masks = self.masks(); // no term lists, lmo_masks.rs
        let mut host = vec![]; let mut host_r = vec![]; let num: Vec<u32> = if self.cfg.host_lists {
            let (xb, yb, ob) = (self.sup.x.blocks(), self.sup.y.blocks(), self.sup.o.blocks()); let mut n = Vec::with_capacity(all); for j in joins { let (o, b, w, x, y) = lmo_lists::sides(j.q, &p, &self.sup, &self.lists, [&xb, &yb, &ob, &hblk]); let (c, tm) = lmo_lists::join(o, b, w, x, y, nt); n.extend(c); host.push(tm); } let (c, tm) = lmo_lists::join_residual(&p, &self.sup, &self.order.cat, nt); n.extend(c); host_r = tm; n
        // before E82, two lines:
        // } else { self.reserve(B::Num, all)?; self.reserve(B::First, 1)?; for (i, j) in joins.iter().enumerate() { if i < 2 && self.cfg.index.own() { if i == 1 { self.ix_host(at[1])?; } continue; }
// self.build(K::ListJoin, size(j.out), &join(j, at[i], 0))?; } self.build(K::ListResidual, nr, &resid(at[8], 0))?; self.read(B::Num, all)? }; self.stats.part("lists: count of the terms", &mut t);
        } else { self.reserve(B::Num, all)?; self.reserve(B::First, 1)?; if masks { self.mk_rooms_host(); } for (i, j) in joins.iter().enumerate() { if i < 2 && self.cfg.index.own() { if i == 1 { self.ix_host(at[1])?; } continue; }
if masks { if i != 5 { self.mk_make(i, false, size(j.out), at[i])?; } continue; }
self.build(K::ListJoin, size(j.out), &join(j, at[i], 0))?; } if masks { self.mk_make(8, false, nr, at[8])?; } else { self.build(K::ListResidual, nr, &resid(at[8], 0))?; } self.read(B::Num, all)? }; self.stats.part("lists: count of the terms", &mut t);
        // before E82: let num = self.ix_once(num, &p, &at)?;
        let mut num = self.ix_once(num, &p, &at)?; if masks { num[at[5]..at[6]].fill(0); } // list H does not exist
        // staged rows of H for well-filled rows, else its list
        // before E82: let row: usize = (0..self.n).map(|a| self.lists.h.row(a).len() * self.sup.ya.row(a).len()).sum(); let nh: usize = num[at[5]..at[6]].iter().map(|&v| v as usize).sum(); self.stats.h_by_list = nh < SHORT || (nh as f64) < HIT * row as f64; let skip = |j: &Join| j.q == 'H' && !self.stats.h_by_list;
        let row: usize = (0..self.n).map(|a| self.lists.h.row(a).len() * self.sup.ya.row(a).len()).sum(); let nh: usize = num[at[5]..at[6]].iter().map(|&v| v as usize).sum(); self.stats.h_by_list = !masks && (nh < SHORT || (nh as f64) < HIT * row as f64); let skip = |j: &Join| j.q == 'H' && !self.stats.h_by_list;
        // before E82: let one = |i: usize| if i == 8 { lmo_lists::pack_residual(&num[at[8]..], &p.unit) } else if skip(&joins[i]) { Ok(Pack::default()) } else if i < 2 && self.cfg.index.own() { let n = &num[at[i]..at[i + 1]]; lmo_lists::pack_by(n, self.cfg.index.chunk(n.iter().map(|&v| v as usize).sum())) } else { lmo_lists::pack(&num[at[i]..at[i + 1]]) };
        let one = |i: usize| if i == 8 { lmo_lists::pack_residual(&num[at[8]..], &p.unit) } else if skip(&joins[i]) { Ok(Pack::default()) } else if masks || i < 2 && self.cfg.index.own() { let n = &num[at[i]..at[i + 1]]; lmo_lists::pack_by(n, self.cfg.index.chunk(n.iter().map(|&v| v as usize).sum())) } else { lmo_lists::pack(&num[at[i]..at[i + 1]]) };
        let packs: Vec<Pack> = if nt > 1 { std::thread::scope(|s| { let h = s.spawn(|| [0, 1, 3, 5].map(&one)); let b = [2, 4, 6, 7, 8].map(&one); let [p, f, x, h] = h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)); let [m, u, d, n, r] = b; [p, f, m, x, u, h, d, n, r].into_iter().collect::<Result<Vec<_>>>() })? } else { (0..9).map(one).collect::<Result<_>>()? }; self.stats.part("lists: division among work-groups", &mut t);
        // before E82: let packs = self.ix_lanes(packs, &num, &p, &at);
        let packs = self.ix_lanes(packs, &num, &p, &at); let packs = if masks { self.mk_lanes(packs, &num)? } else { packs };
        let mut first = Vec::with_capacity(all); for (i, k) in packs.iter().enumerate() { first.extend_from_slice(&k.first); first.resize(if i < 8 { at[i + 1] } else { all }, 0); } self.put(B::First, &first)?;
        for (j, k) in joins.iter().zip(&packs) { self.cnt[j.c as usize] = k.wg.len(); self.put(j.to[0], k.wg.as_flattened())?; self.put(j.to[1], k.it.as_flattened())?; self.put(j.to[2], k.un.as_flattened())?; }
        let r = &packs[8]; self.cnt[Cnt::LR as usize] = r.wg.len(); let rwg: Vec<u32> = r.wg.iter().flat_map(|g| { let c = p.unit[g[0] as usize][0] as usize; [g[0], g[1], p.first_stage[c], p.first_stage[c + 1] - p.first_stage[c]] }).collect(); self.put(B::Rwg, &rwg)?; self.put(B::Rit, r.it.as_flattened())?; self.put(B::Run, r.un.as_flattened())?; self.stats.terms = packs.iter().map(|k| k.terms).sum(); self.stats.part("lists: upload of the division", &mut t);
        if self.cfg.host_lists { for ((j, k), tm) in joins.iter().zip(&packs).zip(&host) { if k.terms > 0 { self.put(j.to[3], tm.as_flattened())?; } } self.put(B::Rct, host_r.as_flattened())?; }
        // before E82: else { for (i, (j, k)) in joins.iter().zip(&packs).enumerate() { if i < 2 && self.cfg.index.own() { continue; } if k.terms > 0 { self.reserve(j.to[3], 2 * k.terms)?; self.build(K::ListJoin, size(j.out), &join(j, at[i], 1))?; } } self.reserve(B::Rct, 4 * r.terms)?; self.build(K::ListResidual, nr, &resid(at[8], 1))?; }
        else if !masks { for (i, (j, k)) in joins.iter().zip(&packs).enumerate() { if i < 2 && self.cfg.index.own() { continue; } if k.terms > 0 { self.reserve(j.to[3], 2 * k.terms)?; self.build(K::ListJoin, size(j.out), &join(j, at[i], 1))?; } } self.reserve(B::Rct, 4 * r.terms)?; self.build(K::ListResidual, nr, &resid(at[8], 1))?; }
        if !self.stats.h_by_list { let turns: usize = self.sup.job.iter().map(|j| self.lists.h.row(j[0] as usize).len()).sum(); self.reserve(B::Slot, 16 * turns)?; self.build(K::ListSlots, 32 * self.sup.job.len(), &[B::Job, B::Ywork, B::Row, B::Col, B::Arow, B::Ablk, B::Slot].map(Ar::B))?; }
        // before E82: self.rt.queue().finish().map_err(map_ocl_err)?; self.stats.part("lists: writing the terms", &mut t); if self.cfg.check_lists && self.cfg.index.own() { let s = self.sup.clone(); self.ix_check(&s, &p, "lists of the host route")?; } Ok(())
        self.rt.queue().finish().map_err(map_ocl_err)?; self.stats.part("lists: writing the terms", &mut t); if self.cfg.check_lists && self.cfg.index.own() { let s = self.sup.clone(); self.ix_check(&s, &p, "lists of the host route")?; if masks { let l = self.lists.clone(); self.mk_check(&l, &s, &p, "lists of the host route")?; } } Ok(())
    }
    /// Norms of the blocks of S and H on the host.
    fn norms(&mut self, k: K) -> Result<(Vec<f32>, Vec<f32>)> { self.run(k, &[])?; let v: Vec<f32> = self.read(B::Nrm, 2 * self.c(Cnt::Nb))?; Ok(v.chunks_exact(2).map(|q| (q[0], q[1])).unzip()) }

    /// Atoms of each group from the weights of the blocks of C and of the residual: where the block of every atom comes from, norms of the orbitals on it, sorted atoms of each group.
    fn choose(&self, wx: &[f32], wy: &[f32], leave: f32) -> (Vec<u32>, Vec<[f32; 4]>, Vec<Vec<u32>>) {
        let (eps, nx0) = (self.cfg.eps, self.c(Cnt::Nx)); let (mut from, mut c, mut rows) =(Vec::with_capacity(nx0 + nx0 / 4), Vec::with_capacity(nx0 + nx0 / 4), Vec::with_capacity(self.sup.x.n()));
        for g in 0..self.sup.x.n() { // both supports are sorted, x is contained in y except for pairs without kept partner
            let mut v: Vec<(u32, u32)> = self.sup.x.range(g).filter(|&k| wx[8 * k + 4] > leave * eps || self.homes[g].contains(&self.sup.x.col[k])).map(|k| (self.sup.x.col[k], k as u32)).collect();
            v.extend(self.sup.y.range(g).filter(|&k| wy[8 * k + 4] > eps && self.sup.x.find(g, self.sup.y.col[k] as usize).is_none()).map(|k| (self.sup.y.col[k], k as u32 | FROM_Y))); v.sort_unstable();
            for &(_, f) in &v { let (w, k) = if f & FROM_Y != 0 { (&wy, (f & !FROM_Y) as usize) } else { (&wx, f as usize) }; c.push([wx_at(w, k, 0), wx_at(w, k, 1), wx_at(w, k, 2), wx_at(w, k, 3)]); from.push(f); }
            rows.push(v.into_iter().map(|e| e.0).collect::<Vec<u32>>());
        }
        (from, c, rows)
    }
    /// New supports from the residual, and new lists around `x` if given; orbitals, start orbitals and (`history`) the last five geometries are carried over on the device.
    /// An atom enters an orbital if the coefficient that the residual asks for would lower the energy by more than `eps`; it leaves below `leave * eps`. Groups of orbitals stay.
    fn rebuild(&mut self, x: Option<&[[f64; 3]]>, leave: f32, history: bool) -> Result<()> {
        if self.guard.is_some() { return bad("lmo_engine::rebuild: the host route after a rebuild on the GPU: neighbour lists and supports on the host are old, and P and F, X and U share their terms on the GPU".into()); }
        let t = Instant::now(); let mut tp = t; self.go(&[K::ResidualY, K::Levels, K::Groups, K::WeighX, K::WeighY])?; let (nx0, ny0) = (self.c(Cnt::Nx), self.c(Cnt::Ny)); let (s, h) = self.norms(K::NormsH)?; let wx: Vec<f32> = self.read(B::Wx, 8 * nx0)?; let wy: Vec<f32> = self.read(B::Wy, 8 * ny0)?;
        if let Some(i) = wx.iter().chain(&wy).position(|v| !v.is_finite()) { return bad(format!("lmo_engine::rebuild {} at geometry {}: weight {i} of {} orbital and {} residual blocks not finite, the run had failed before", self.stats.rebuilds, self.stats.geometries, nx0, ny0)); }
        self.stats.part("residual and weights on the GPU, read back", &mut tp); let (from, c, rows) = self.choose(&wx, &wy, leave);
        let (mut s, mut h) = (s, h); self.stats.part("choice of the atoms of each group", &mut tp);
        if let Some(x) = x { let tl = Instant::now(); let l = AtomLists::new(&self.sp, x, self.cfg.rcut, &self.rrep, self.cfg.skin, self.cfg.threads)?; (s, h) = (remap(&self.lists.h, &s, &l.h), remap(&self.lists.h, &h, &l.h)); self.stats.ms_lists += tl.elapsed().as_secs_f64() * 1e3; self.set_lists(l)?; self.stats.part("neighbour lists", &mut tp); }
        let sup = Supports::new(Rows::from_lists(&rows), &c, &self.lists.h, &s, &h, self.tol(), self.cfg.threads, !self.terms())?; self.stats.part("pairs of groups, blocks of H C, index arrays", &mut tp); let nx = sup.x.col.len(); self.put(B::From, &from)?;
        let mut mv = vec![(K::CarryC, B::C, B::C2, 16)]; if history { mv.extend([(K::CarryCref, B::Cref, B::Cref2, 16), (K::CarryHist, B::Hist, B::Hist2, 80)]); }
        for &(_, _, q, w) in &mv { self.reserve(q, w * nx)?; } self.cnt[Cnt::Nx as usize] = nx; self.bind()?; for &(k, ..) in &mv { self.run(k, &[(1, Ar::U(nx0 as u32))])?; }
        self.rt.queue().finish().map_err(map_ocl_err)?; for (_, p, q, _) in mv { self.buf.swap(p as usize, q as usize); } self.stats.part("orbitals to the new blocks", &mut tp); self.set_supports(sup)?; self.stats.rebuilds += 1; self.stats.ms_supports += t.elapsed().as_secs_f64() * 1e3; Ok(())
    }

    /// Orbitals `c0` [16 numbers per block of `x`] with their supports and groups, history empty.
    fn install(&mut self, x: Rows, c0: &[f32], nog: &[u32], s: &[f32], h: &[f32]) -> Result<()> {
        let c: Vec<[f32; 4]> = c0.chunks_exact(16).map(|b| std::array::from_fn(|j| (0..4).map(|r| b[4 * r + j] * b[4 * r + j]).sum::<f32>().sqrt())).collect(); let sup = Supports::new(x, &c, &self.lists.h, s, h, self.tol(), self.cfg.threads, !self.terms())?; self.put(B::Nog, nog)?; self.set_supports(sup)?;
        self.write(B::C, c0)?; self.write(B::Cref, c0)?; self.fill(B::Hist, 80 * self.c(Cnt::Nx))?; self.fill(B::Qh, 5 * self.n)?; self.fill(B::Zero, self.n)
    }

    // ---- electronic structure ----
    fn assemble(&mut self) -> Result<()> { if self.net() { self.fill(B::V, self.n)?; return self.launch(K::NAssemble, &[]); } let w = 16 * self.c(Cnt::Nb); self.fill(B::H0, w)?; self.fill(B::S, w)?; self.go(&[K::Diag, K::Assemble, K::Gamma]) } // pairs beyond the tables are not written, hence the fill
    /// C += 1/2 C (1 - C^T S C), first-order orthogonalization inside the supports.
    fn push(&mut self, n: usize) -> Result<()> { for _ in 0..n { self.overlap()?; self.go(&[K::MixPush, K::Push])?; } Ok(()) }
    fn charges(&mut self) -> Result<()> { self.overlap()?; self.go(self.charge_sums()) }
    /// S C and R = 1 - C^T S C.
    fn overlap(&mut self) -> Result<()> { self.go(if !self.terms() { &[K::OrderC, K::ApplySC] } else if self.stats.h_by_list { &[K::TApplySC] } else { &[K::OrderC, K::RowsSC] })?; self.run(K::OverlapR, &[]) }
    /// H C and S C.
    fn apply2(&mut self) -> Result<()> { self.go(if !self.terms() { &[K::OrderC, K::Apply2] } else if self.stats.h_by_list { &[K::TApply2] } else { &[K::OrderC, K::Rows2] }) }
    /// Charges from C, S C and R. Flow Terms: also U = C (1 + R), which the density needs.
    fn charge_sums(&self) -> &'static [K] { if self.net() { &[K::TRightCharge, K::NCharges] } else if self.terms() { &[K::TRightCharge, K::TCharges] } else { &[K::ChargeBlocks, K::Charges] } }
    fn upload_x(&mut self, x: &[[f64; 3]]) -> Result<()> { for (i, p) in x.iter().enumerate() { if !(p[0] + p[1] + p[2]).is_finite() { return bad(format!("lmo_engine: position of atom {i} is {p:?} at geometry {}", self.stats.geometries)); } for k in 0..3 { self.h_xyz[4 * i + k] = p[k] as f32; } } self.write(B::Xyz, &self.h_xyz) }

    /// Learned step from Res, A, R; `couple` = false: coupling and orbital part are there already. From the second step at a geometry on mixed with up to two older ones.
    fn update(&mut self) -> Result<()> {
        let (k, nh) = ((self.it % 3) as i32, self.it.min(2) as i32); self.run(K::MixStep, &[])?; self.run(K::Step, &[(13, Ar::U(k as u32))])?; self.it += 1;
        if nh > 0 { self.run(K::Dots, &[(2, Ar::I(k)), (3, Ar::I(nh))])?; self.run(K::Solve, &[(1, Ar::I(nh))])?; } self.run(K::Mix, &[(1, Ar::I(k)), (2, Ar::I(nh))])
    }
    // ---- flow Net: the same equations. Charges enter the Coulomb sums through xq = (position, charge), written by nt_turn, nt_charges or nt_charge_sum
    /// v = gamma (charges in xq).
    fn potential(&mut self) -> Result<()> { let k = if self.n <= BLOCK[0] { K::NPot1 } else if self.n <= BLOCK[1] { K::NPot2 } else { K::NPot4 }; self.launch(k, &[]) }
    /// nq = a nq + b dq, their potential and H.
    fn hamiltonian_net(&mut self, a: f32, b: f32) -> Result<()> { self.launch(K::NSumMix, &[(2, Ar::F(a)), (4, Ar::F(b))])?; self.potential()?; self.run(K::Ham, &[]) }
    /// Network from the charges nq or (jump step) dq and the orbitals C or (first step) Cp.
    fn network(&mut self, dq: bool, cp: bool) -> Result<()> {
        let atoms = match (self.n >= WIDE.0, dq) { (false, false) => K::NAtomsNq, (false, true) => K::NAtomsDq, (true, false) => K::NAtomsWideNq, (true, true) => K::NAtomsWideDq }; let pairs = if self.c(Cnt::Nup) >= WIDE.1 { K::NPairsWide } else { K::NPairs };
        self.go(&[atoms, pairs, if cp { K::NGroupsCp } else { K::NGroups }, K::NCouple])
    }
    fn estep_net(&mut self, pushes: usize) -> Result<()> {
        let first = std::mem::replace(&mut self.fresh_geometry, false); let ready = std::mem::replace(&mut self.h_ready, false); let list = self.stats.h_by_list;
        if first && self.good { // the last push goes to Cp, the step from Cp to C, nothing is mixed
            if pushes == 0 { return bad(format!("lmo_engine::estep_net: first step at geometry {} without a push", self.stats.geometries)); } self.push(pushes - 1)?; self.overlap()?; self.launch(K::NPush, &[])?; if !ready { self.hamiltonian_net(1.0, 0.0)?; }
            self.go(if list { &[K::NList2Cp] } else { &[K::OrderCp, K::Rows2] })?; self.go(&[K::NOverlapCp, K::NProjectCp])?; self.confine_own(true)?; self.go(&[K::NFirstOrder, K::TResidual])?; self.confine(true)?; self.network(false, true)?; self.go(&[K::NPushCp, K::TMixRes, K::NStep])?; self.it = 1; self.ring = false; return Ok(());
        }
        if !self.ring && !first { let w = 16 * self.c(Cnt::Nx); self.copy(B::Cp, B::HC3, w)?; self.copy(B::C, B::HF3, w)?; } self.ring = true; // begin and end of the first step into slot 0 of the ring, `update` mixes with them
        self.push(pushes)?; self.charges()?;
        if first { // as in the flow Terms; the potential of dq + f dq1 is summed at once instead of adding f gamma dq1
            self.potential()?; self.run(K::Ham, &[])?; self.apply2()?; self.run(K::Project2, &[])?; self.confine_own(false)?; self.go(&[K::Pauli, K::Residual])?; self.confine(false)?; self.network(true, false)?; self.go(&[K::Orbitals, K::Predict, K::TContract, K::TContractSym])?; self.go(if list { &[K::TApplySX] } else { &[K::OrderX, K::RowsSX] })?; self.go(&[K::TMoved, K::TChargesMoved, K::NSumMoved])?;
            self.potential()?; self.run(K::Ham, &[])?; self.apply2()?; self.run(K::Project2, &[])?; self.confine_own(false)?; self.go(&[K::NFirstOrder, K::Residual])?; self.confine(false)?; return self.update();
        }
        let cf = self.cfg.cf as f32; self.hamiltonian_net(1.0 - cf, cf)?; self.apply2()?; self.run(K::Project2, &[])?; self.confine_own(false)?; self.go(&[K::NFirstOrder, K::Residual])?; self.confine(false)?; self.network(false, false)?; self.run(K::Orbitals, &[])?; self.update()
    }
    /// Potential change, potential, mixed charges and the force of the charge interaction in one pass; needs v = gamma nq.
    fn finish_net(&mut self) -> Result<()> { self.apply2()?; self.run(K::Project2, &[])?; self.go(self.charge_sums())?; let cf = self.cf as f32; let k = if self.n <= BLOCK[0] { K::NCoul1 } else if self.n <= BLOCK[1] { K::NCoul2 } else { K::NCoul4 }; self.launch(k, &[(7, Ar::F(cf))])?; self.go(&[K::TShift, K::TShiftAdd])?; self.confine_own(false)?; self.run(K::NFirstOrder, &[]) }

    /// One electronic step. A geometry that the last five do not predict takes the longer way with predicted charges.
    fn estep(&mut self, pushes: usize) -> Result<()> {
        if self.net() { return self.estep_net(pushes); }
        let first = std::mem::replace(&mut self.fresh_geometry, false); self.push(pushes)?;
        if first && !self.good {
            if self.terms() { // same equations; H C comes with S C, A with R, the moved charges are summed over blocks of Y instead of X
                self.charges()?; self.go(&[K::PotDq, K::Ham])?; self.apply2()?; self.go(&[K::Project2, K::Pauli, K::Residual, K::AtomsDq, K::NetPairs, K::NetBlocks, K::Groups, K::Orbitals, K::Couple, K::Predict, K::TContract, K::TContractSym])?; self.go(if self.stats.h_by_list { &[K::TApplySX] } else { &[K::OrderX, K::RowsSX] })?;
                self.go(&[K::TMoved, K::TChargesMoved, K::PotAdd, K::Ham])?; self.apply2()?; self.go(&[K::Project2, K::MulRA, K::LinK, K::Residual])?; self.update()?; return self.run(K::ChargeSum, &[]);
            }
            self.charges()?; self.go(&[K::PotDq, K::Ham, K::ApplyHC, K::ProjectA, K::Pauli, K::Residual, K::AtomsDq, K::NetPairs, K::NetBlocks, K::Groups, K::Orbitals, K::Couple])?;
            self.go(&[K::Predict, K::OverlapChange, K::OrderX, K::ApplySX, K::Moved, K::ChargesMoved, K::PotAdd, K::OrderC, K::Ham, K::ApplyHC, K::ProjectA, K::MulRA, K::LinK, K::Residual])?; self.update()?; return self.run(K::ChargeSum, &[]);
        }
        if !first { self.charges()?; let cf = self.cfg.cf as f32; self.run(K::PotNq, &[])?; self.run(K::ChargeNext, &[(4, Ar::F(cf))])?; self.copy(B::Qs, B::Nq, self.n)?; }
        self.go(&[K::PotNq, K::Ham])?; self.apply2()?; self.go(&[K::Project2, K::MulRA, K::LinK, K::Residual, K::AtomsNq, K::NetPairs, K::NetBlocks, K::Groups, K::Orbitals, K::Couple])?; self.update()
    }
    /// Charges, residual quantities A, K and the products of the present orbitals, consistent with their own charges.
    fn finish_electrons(&mut self) -> Result<()> { if self.net() { return self.finish_net(); } self.apply2()?; self.run(if self.terms() { K::Project2 } else { K::OverlapR }, &[])?; self.go(self.charge_sums())?; let cf = self.cf as f32; self.run(K::ChargeNext, &[(4, Ar::F(cf))])?; self.go(if self.terms() { &[K::TShift, K::TShiftAdd] } else { &[K::Shift] })?; self.go(&[K::MulRA, K::LinK]) }
    fn density_and_forces(&mut self) -> Result<()> { if self.net() { return self.go(&[K::TRightE, K::Density, K::NForces]); } self.go(if self.terms() { &[K::TRightE] } else { &[K::RightU, K::RightE] })?; self.go(&[K::Density,K::GammaForce, K::Contract, K::Repulsion, K::Gather]) }

    /// Lewis orbitals -> orbitals of the geometry `x`, without diagonalization (E49, E50); then supports trimmed to `eps` and new groups.
    fn cold_start(&mut self, species: &[String], x: &[[f64; 3]]) -> Result<()> {
        let t = Instant::now(); let (n, b2) = (self.n, self.cfg.r_start.powi(2)); let lw = lewis_orbitals(species, x)?; let m = lw.len(); let ne: f32 = self.sp.iter().map(|&k| VALENCE[k]).sum(); if 2 * m != ne as usize { return bad(format!("LmoEngine: {m} Lewis orbitals for {ne} electrons: not a closed-shell molecule with these bonds")); }
        let own: Vec<Vec<u32>> = lw.iter().map(|o| { let mut v: Vec<u32> = o.parts.iter().map(|p| p.0 as u32).collect(); v.sort_unstable(); v.dedup(); v }).collect(); let d2 = |a: usize, b: usize| (0..3).map(|k| (x[a][k] - x[b][k]).powi(2)).sum::<f64>();
        let keep: Vec<Vec<u32>> = own.iter().map(|h| { let mut v: Vec<u32> = h.iter().flat_map(|&a| self.lists.h.row(a as usize).iter().copied().filter(move |&b| d2(a as usize, b as usize) < b2)).collect(); v.sort_unstable(); v.dedup(); v }).collect();
        self.size_work()?; self.reserve(B::Dummy, 1)?; self.upload_x(x)?; self.assemble()?; let (sn, hn) = self.norms(K::NormsH0)?; let s: Vec<f32> = self.read(B::S, 16 * self.c(Cnt::Nb))?;
        // coefficients in the order s, y, z, x, norm 1 with the true overlap
        let mut orb: Vec<Vec<(u32, [f64; 4])>> = lw.iter().map(|o| o.parts.iter().map(|&(a, cs, p)| (a as u32, [cs, p.y, p.z, p.x])).collect()).collect();
        for (i, o) in orb.iter_mut().enumerate() { let mut q = 0.0; for (a, ca) in o.iter() { for (b, cb) in o.iter() { let k = self.lists.h.find(*a as usize, *b as usize).ok_or_else(|| DftbError::InvalidInput(format!("LmoEngine: Lewis orbital {i} spans atoms {a} and {b}, which are not neighbours")))?; for r in 0..4 { for c in 0..4 { q += ca[r] * s[16 * k + 4 * r + c] as f64 * cb[c]; } } } } if q < 0.1 { return bad(format!("LmoEngine: Lewis orbital {i} on atoms {:?} is empty (norm {q:.1e}): wrong Lewis structure", own[i])); } o.iter_mut().for_each(|e| e.1.iter_mut().for_each(|v| *v /= q.sqrt())); }
        if let Some(f) = self.cfg.start.clone() { self.load_start(&f, x, &own)?; return self.begin(x, t); }
        let gr = self.grouping(&keep, x, |i, a| orb[i].iter().filter(|e| e.0 == a).fold([0.0f32; 4], |s, e| std::array::from_fn(|r| s[r] + e.1[r] as f32)))?;
        self.set_groups(gr, &own); let (rows, c0, nog) = self.blocks(&keep, |i, a| orb[i].iter().filter(|e| e.0 == a).fold([0.0f32; 4], |s, e| std::array::from_fn(|r| s[r] + e.1[r] as f32))); self.install(rows, &c0, &nog, &sn, &hn)?;
        self.cold_net = true; self.bind()?; self.push(self.cfg.push_first)?; self.charges()?; self.copy(B::Dq, B::Nq, n)?; self.copy(B::Dq, B::Qs, n)?; self.cf = self.cfg.cf; self.good = true; if self.net() { self.hamiltonian_net(1.0, 0.0)?; } else { self.go(&[K::PotNq, K::Ham])?; } self.finish_electrons()?;
        for k in 1..=self.cfg.steps.1 {
            if self.cfg.grow.contains(&k) { self.rebuild(None, self.cfg.leave, false)?; self.fresh_geometry = true; self.it = 0; self.copy(B::Qs, B::Nq, n)?; }
            self.estep(self.cfg.push_cold)?; self.finish_electrons()?; self.run(K::Largest, &[])?; let r: Vec<f32> = self.read(B::Part, PARTS)?; let r = r.iter().fold(0.0f32, |a, &b| a.max(b)).sqrt(); self.stats.cold_steps = k; self.stats.residual = r; log::debug!("lmo_engine: cold start step {k}, largest residual block {r:.4} eV, {} blocks", self.c(Cnt::Nx));
            if !r.is_finite() { return bad(format!("LmoEngine: cold start failed in step {k}, residual not finite ({} atoms, {m} orbitals)", n)); } if k >= self.cfg.steps.0 && r < self.cfg.stop { break; }
        }
        if self.stats.residual >= self.cfg.stop { log::warn!("lmo_engine: cold start ends after {} steps with a residual of {:.3} eV (limit {})", self.stats.cold_steps, self.stats.residual, self.cfg.stop); }
        self.rebuild(None, 1.0, false)?; let (nx, g) = (self.c(Cnt::Nx), self.c(Cnt::G)); let c: Vec<f32> = self.read(B::C, 16 * nx)?; let e: Vec<f32> = self.read(B::Eg, 4 * g)?; let hd: Vec<f32> = self.read(B::Hd, 4 * n)?; // Eg, Hd: from the weights of this rebuild, the groups are the same
        let mut place = vec![(0, 0); m]; for (g, o) in self.orbs.iter().enumerate() { for (j, &i) in o.iter().enumerate() { place[i] = (g, j); } } let old = self.sup.x.clone(); let coef = |i: usize, a: u32| { let (g, j) = place[i]; old.find(g, a as usize).map_or([0.0; 4], |k| std::array::from_fn(|r| c[16 * k + 4 * r + j])) };
        let keep: Vec<Vec<u32>> = (0..m).map(|i| { let (g, j) = place[i]; old.row(g).iter().copied().filter(|&a| own[i].contains(&a) || { let v = coef(i, a); (0..4).map(|r| 2.0 * v[r] * v[r] * (hd[4 * a as usize + r] - e[4 * g + j]).max(2.0)).sum::<f32>() > self.cfg.eps }).collect() }).collect();
        let gr = self.grouping(&keep, x, &coef)?; self.set_groups(gr, &own); log::info!("lmo_engine: supports after the cold start: {} blocks of single orbitals / 4, {} blocks before trimming", keep.iter().map(Vec::len).sum::<usize>() / 4, nx); let (rows, c0, nog) = self.blocks(&keep, |i, a| if keep[i].binary_search(&a).is_ok() { coef(i, a) } else { [0.0; 4] }); if let Some(f) = self.cfg.save.clone() { self.save_start(&f, x, &rows, &c0, &sn, &hn)?; } self.install(rows, &c0, &nog, &sn, &hn)?; self.begin(x, t)
    }
    /// Start of the path from the installed orbitals of the geometry `x`; `t` = begin of the cold start.
    fn begin(&mut self, x: &[[f64; 3]], t: Instant) -> Result<()> {
        let n = self.n; self.cold_net = false; if self.terms() { let h = Rows::from_lists(&self.homes); self.put(B::HomeR, &h.ptr)?; self.put(B::HomeC, &h.col)?; } self.bind()?;
        self.charges()?; self.copy(B::Dq, B::Nq, n)?; self.copy(B::Dq, B::Qs, n)?; for v in &mut self.xs { v.copy_from_slice(x); } self.n_xs = 1; self.slot = 0; self.good = true; self.fresh_geometry = true; self.it = 0; self.have_rho = false; self.ready = true; self.rt.queue().finish().map_err(map_ocl_err)?; self.stats.cold_ms = t.elapsed().as_secs_f64() * 1e3; if self.cfg.settle > 0 { self.settle(x)?; } if self.cfg.fill > 0.0 { self.fill_start(x)?; } if self.cfg.confine > 0.0 { self.fence_start(x)?; } Ok(())
    }
    /// Result of a cold start as 32-bit words: atoms, orbitals, groups, blocks of C, blocks of S; positions (f64, two words); orbitals of each group (four words, unused = u32::MAX); rows and columns of the supports; orbitals; norms of the blocks of S and H0.
    fn save_start(&self, f: &str, x: &[[f64; 3]], r: &Rows, c0: &[f32], s: &[f32], h: &[f32]) -> Result<()> {
        let m: usize = self.orbs.iter().map(Vec::len).sum(); let mut w: Vec<u32> = [self.n, m, self.orbs.len(), r.col.len(), s.len()].map(|v| v as u32).to_vec(); w.extend(x.iter().flatten().flat_map(|v| { let b = v.to_bits(); [b as u32, (b >> 32) as u32] })); w.extend(self.orbs.iter().flat_map(|o| (0..4).map(|k| o.get(k).map_or(u32::MAX, |&i| i as u32))));
        w.extend(&r.ptr); w.extend(&r.col); w.extend([c0, s, h].iter().flat_map(|v| v.iter().map(|q| q.to_bits()))); std::fs::write(f, w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).map_err(|e| DftbError::InvalidInput(format!("lmo_engine::save_start {f}: {e}")))
    }
    fn load_start(&mut self, f: &str, x: &[[f64; 3]], own: &[Vec<u32>]) -> Result<()> {
        let raw = std::fs::read(f).map_err(|e| DftbError::InvalidInput(format!("lmo_engine::load_start {f}: {e}")))?; let w: Vec<u32> = raw.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(); if w.len() < 5 { return bad(format!("lmo_engine::load_start {f}: {} bytes", raw.len())); }
        let [n, m, g, nx, nb] = std::array::from_fn(|k| w[k] as usize); let len = 5 + 6 * n + 4 * g + g + 1 + 17 * nx + 2 * nb; if n != self.n || m != own.len() || nb != self.c(Cnt::Nb) || w.len() != len { return bad(format!("lmo_engine::load_start {f}: {n} atoms, {m} orbitals, {nb} blocks of S, {} words; expected {}, {}, {}, {len}", w.len(), self.n, own.len(), self.c(Cnt::Nb))); }
        let mut at = 5; let mut take = |k: usize| { at += k; &w[at - k..at] }; let p = take(6 * n); if let Some(k) = (0..3 * n).find(|&k| f64::from_bits(p[2 * k] as u64 | (p[2 * k + 1] as u64) << 32) != x[k / 3][k % 3]) { return bad(format!("lmo_engine::load_start {f}: written for other positions, first difference at atom {}", k / 3)); }
        let orbs: Vec<Vec<usize>> = take(4 * g).chunks_exact(4).map(|o| o.iter().filter(|&&i| i != u32::MAX).map(|&i| i as usize).collect()).collect(); let rows = Rows { ptr: take(g + 1).to_vec(), col: take(nx).to_vec() }; let mut real = |k: usize| take(k).iter().map(|&v| f32::from_bits(v)).collect::<Vec<f32>>(); let (c0, s, h) = (real(16 * nx), real(nb), real(nb));
        let nog: Vec<u32> = orbs.iter().map(|o| o.len() as u32).collect(); self.set_groups(orbs, own); self.cf = self.cfg.cf; self.install(rows, &c0, &nog, &s, &h)
    }
    fn set_groups(&mut self, g: Vec<Vec<usize>>, own: &[Vec<u32>]) { self.order = Order::default(); self.homes = g.iter().map(|o| { let mut v: Vec<u32> = o.iter().flat_map(|&i| own[i].iter().copied()).collect(); v.sort_unstable(); v.dedup(); v }).collect(); self.orbs = g; }
    /// Supports of the groups (union of their orbitals), blocks [AO][orbital] and number of orbitals of each group.
    fn blocks(&self, keep: &[Vec<u32>], coef: impl Fn(usize, u32) -> [f32; 4]) -> (Rows, Vec<f32>, Vec<u32>) {
        let rows = Rows::from_lists(&self.orbs.iter().map(|o| { let mut v: Vec<u32> = o.iter().flat_map(|&i| keep[i].iter().copied()).collect(); v.sort_unstable(); v.dedup(); v }).collect::<Vec<_>>()); let mut c = vec![0.0; 16 * rows.col.len()];
        for (g, o) in self.orbs.iter().enumerate() { for k in rows.range(g) { for (j, &i) in o.iter().enumerate() { let v = coef(i, rows.col[k]); for r in 0..4 { c[16 * k + 4 * r + j] = v[r]; } } } } (rows, c, self.orbs.iter().map(|o| o.len() as u32).collect())
    }

    /// Rebuild on a path, around the positions `x`.
    fn rebuild_at(&mut self, x: &[[f64; 3]]) -> Result<()> {
        self.nren += 1; self.stats.rebuilt_at = self.stats.geometries; let same = !std::mem::take(&mut self.grow) && (self.cfg.members == 0 || self.nren % self.cfg.members != 0);
        if self.terms() && !self.cfg.host_rebuild && self.cfg.cell_rebuild { self.rebuild_cells(x, self.cfg.leave, same)?; if self.full && self.cfg.check_lists && self.stats.geometries > 0 { self.check_full(x)?; } return if self.fenced && !same { self.make_fence(x) } else { Ok(()) }; } if same { return bad(format!("lmo_engine::rebuild_at: members = {}: only the route through cells (flow Terms or Net) can keep the atoms of the orbitals", self.cfg.members)); }
        if self.terms() && !self.cfg.host_rebuild { return self.rebuild_gpu(x, self.cfg.leave); } if self.cfg.check_lists { return bad("lmo_engine: check_lists compares the GPU route with the host route: flow Terms or Net without host_rebuild".into()); }
        let old = if self.cfg.rebuild_stats { Some((self.lists.clone(), self.sup.clone())) } else { None }; self.rebuild(Some(x), self.cfg.leave, true)?; if let Some((l, s)) = old { self.report_changes((l.entered(x), l.watched()), &l, &s); } Ok(())
    }
    /// Cause of a rebuild and what it changed against the lists `l` and supports `s` before it (`rebuild_stats`).
    fn report_changes(&self, ((d, e), watched): ((f64, Vec<(u32, u32, f64, f64)>), usize), l: &AtomLists, s: &Supports) {
        let kind = |c: f64| if c == self.cfg.rcut { "H, S" } else if c == 4.0 { "learned pairs" } else { "repulsion" }; let mut why: Vec<(&str, usize)> = vec![]; for p in &e { let k = kind(p.2); match why.iter_mut().find(|w| w.0 == k) { Some(w) => w.1 += 1, None => why.push((k, 1)) } }
        log::info!("lmo_engine: rebuild {} before geometry {}: largest displacement {d:.3} Å (skin {}), {} of {} watched pairs came within a cutoff: {why:?}", self.stats.rebuilds, self.stats.geometries + 1, self.cfg.skin, e.len(), watched);
        let pc = |a: usize, b: usize| 100.0 * a as f64 / b.max(1) as f64; for (n, r) in lmo_lists::changes([l, &self.lists], [s, &self.sup]) { log::info!("lmo_engine:   {n:26} {:9} -> {:9}, gone {:7} ({:.2} %), added {:7} ({:.2} %); rows or outputs touched {:7} of {:7} ({:.1} %)", r[0], r[1], r[2], pc(r[2], r[0]), r[3], pc(r[3], r[0]), r[5], r[4], pc(r[5], r[4])); }
    }

    // ---- geometries ----
    /// Largest energy [eV] an orbital would gain on an atom outside its support; not finite if the run has failed.
    fn gain_outside(&mut self) -> Result<f32> {
        self.go(&[K::RbResidualY, K::Levels, K::Groups, K::WeighY, K::CeGain64])?; let v: Vec<f32> = self.read(B::U, self.c(Cnt::Ny).div_ceil(64))?; // U is scratch of ol_weigh here; CeGain into Part gives the same, slower
        Ok(v.iter().fold(0.0f32, |a, &b| a.max(b)))
    }
    /// After the cold start (`settle`): rounds of electronic steps at the first geometry with the network for paths, each followed by a normal rebuild, which chooses the atoms from the residual. Ends when nothing outside is worth more than the limit and the rebuild changed less than SETTLED of the blocks. The path starts from the result with an empty history.
    fn settle(&mut self, x: &[[f64; 3]]) -> Result<()> {
        const SETTLED: f64 = 0.005; let t = Instant::now(); let (n, limit) = (self.n, if self.cfg.gain > 0.0 { self.cfg.gain } else { 1e-3 }); let nren = self.nren; self.stats.settle_blocks = (self.c(Cnt::Nx), 0); let mut old = self.supports()?;
        for k in 1..=self.cfg.settle {
            self.fresh_geometry = true; self.h_ready = false; self.it = 0; self.good = true; for i in 0..self.cfg.settle_steps { self.estep(if i == 0 { self.cfg.pushes } else { 0 })?; self.finish_electrons()?; }
            let m = self.gain_outside()?; if !m.is_finite() { return bad(format!("LmoEngine: settling the supports failed in round {k} of {}: gain outside the supports {m}, {n} atoms, {} blocks", self.cfg.settle, self.c(Cnt::Nx))); }
            self.grow = true; self.rebuild_at(x)?; let new = self.supports()?; let gone: usize = (0..old.n()).map(|g| old.row(g).iter().filter(|&&a| new.find(g, a as usize).is_none()).count()).sum(); let come = new.col.len() + gone - old.col.len();
            let part = (gone + come) as f64 / old.col.len() as f64; log::info!("lmo_engine: settling round {k}: gain outside {m:.2e} eV, blocks {} -> {}, {come} new, {gone} gone ({:.2} %)", old.col.len(), new.col.len(), 100.0 * part);
            old = new; self.stats.settle_rounds = k; self.stats.settle_changed = part; self.copy(B::Qs, B::Nq, n)?; if m < limit && part < SETTLED { break; }
        }
        self.nren = nren; self.restart()?; self.stats.settle_blocks.1 = self.c(Cnt::Nx); self.stats.settle_ms = t.elapsed().as_secs_f64() * 1e3; self.stats.cold_ms += self.stats.settle_ms; Ok(())
    }
    /// The path starts from the present orbitals: they are the reference, the history is empty.
    fn restart(&mut self) -> Result<()> {
        let (n, w) = (self.n, 16 * self.c(Cnt::Nx)); self.copy(B::C, B::Cref, w)?; self.fill(B::Hist, 5 * w)?; self.fill(B::Qh, 5 * n)?; self.charges()?; self.copy(B::Dq, B::Nq, n)?; self.copy(B::Dq, B::Qs, n)?;
        self.n_xs = 1; self.slot = 0; self.good = true; self.fresh_geometry = true; self.h_ready = false; self.it = 0; self.have_rho = false; self.rt.queue().finish().map_err(map_ocl_err)
    }
    /// `settle_steps` electronic steps at the present geometry with the network for paths.
    fn relax(&mut self) -> Result<()> { self.fresh_geometry = true; self.h_ready = false; self.it = 0; self.good = true; for i in 0..self.cfg.settle_steps { self.estep(if i == 0 { self.cfg.pushes.max(1) } else { 0 })?; self.finish_electrons()?; } Ok(()) }
    /// Confinement on (`confine`), with the atom lists as they are, and `settle_steps` electronic steps at the first geometry to get used to it.
    fn fence_start(&mut self, x: &[[f64; 3]]) -> Result<()> { self.make_fence(x)?; self.fenced = true; self.relax()?; self.restart() }
    /// Sphere of every group at `x`: mean of its home atoms, radius (`fill`).
    fn balls(&self, x: &[[f64; 3]]) -> Vec<[f64; 4]> { self.homes.iter().zip(&self.radius).map(|(h, &r)| { let c: [f64; 3] = std::array::from_fn(|k| h.iter().map(|&a| x[a as usize][k]).sum::<f64>() / h.len() as f64); [c[0], c[1], c[2], r] }).collect() }
    /// Lists by geometry against the positions, atom by atom on the host (all groups x all atoms: diagnostic and start only): atoms missing, atoms too many, the first of them. Atoms within 1e-4 Å of the surface may be either (f32 on the device).
    fn missing(&mut self,x: &[[f64; 3]]) -> Result<(usize, usize, Option<(usize, usize, f64, f64)>)> {
        let (rows, (mol, touched)) = (self.supports()?, &self.frags); let (mut m, mut e, mut first) = (0, 0, None);
        for (g, c) in self.balls(x).iter().enumerate() { for a in 0..self.n { let d = (0..3).map(|k| (x[a][k] - c[k]).powi(2)).sum::<f64>().sqrt() - c[3]; let ok = touched[g].is_empty() || touched[g].contains(&mol[a]); let home = self.homes[g].contains(&(a as u32)); let want = home || (ok && d < self.cfg.fill_margin + 1e-4);
            let has = rows.find(g, a).is_some(); let (lack, over) = ((home || (ok && d < -1e-4)) && !has, has && !want); if lack || over { m += lack as usize; e += over as usize; first.get_or_insert((g, a, d + c[3], c[3])); } } }
        Ok((m, e, first))
    }
    fn check_full(&mut self,x: &[[f64; 3]]) -> Result<()> { match self.missing(x)? { (0, 0, _) => Ok(()), (m, e, f) => bad(format!("lmo_engine: lists by geometry before geometry {}: {m} atoms inside the spheres are missing, {e} outside are listed; first (group, atom, distance, radius) {f:?}", self.stats.geometries + 1)) } }
    /// Lists by geometry from here on (`fill`). A rebuild takes atoms only from the blocks of H C, so a sphere wider than one reach of H beyond its list needs several; then electronic steps and one more rebuild, which tests the pairs with the coefficients on the new atoms.
    fn fill_start(&mut self, x: &[[f64; 3]]) -> Result<()> {
        if !self.cfg.all_pairs { log::warn!("lmo_engine: lists by geometry with pairs of groups by the tolerance {}: the orbitals grow into pairs that are not in the list (E77: NaN after 5 - 13 geometries), use all_pairs", self.cfg.pair_tol); }
        let t = Instant::now(); let n = self.n; let nren = self.nren; let rows = self.supports()?; let d2 = |a: &[f64; 3], c: &[f64; 4]| (0..3).map(|k| (a[k] - c[k]).powi(2)).sum::<f64>(); self.radius = vec![0.0; rows.n()]; let c = self.balls(x);
        self.radius = (0..rows.n()).map(|g| self.cfg.fill * rows.row(g).iter().map(|&a| d2(&x[a as usize], &c[g])).fold(0.0, f64::max).sqrt() + 1e-3).collect();
        if self.cfg.fill_class { for r in &mut self.radius { *r = *CLASSES.iter().find(|&&k| k >= *r).ok_or_else(|| DftbError::InvalidInput(format!("LmoEngine: fill_class: radius {r} Å is above the largest class {CLASSES:?}")))?; } }
        use super::lmo_topology::{BOND, NONE}; let mut mol = vec![NONE; n]; let mut nm = 0; for i in 0..n { if mol[i] != NONE { continue; } let mut s = vec![i]; mol[i] = nm; while let Some(j) = s.pop() { let q = [x[j][0], x[j][1], x[j][2], 0.0]; for k in 0..n { if mol[k] == NONE && d2(&x[k], &q) < BOND * BOND { mol[k] = nm; s.push(k); } } } nm += 1; }
        if self.cfg.support == Support::Spheres { let r = self.radius.clone(); self.put(B::Rad, &r)?; self.copy(B::Xyz, B::Xold, 4 * n)?; }
        // before E84: let touched: Vec<Vec<u32>> = (0..rows.n()).map(|g| if self.cfg.fill_near { let mut v: Vec<u32> = rows.row(g).iter().map(|&a| mol[a as usize]).collect(); v.sort_unstable(); v.dedup(); v } else { vec![] }).collect(); let f = Rows::from_lists(&touched); self.put(B::Frow, &f.ptr)?; self.put(B::Fcol, &f.col)?; self.put(B::Mol, &mol)?;
        let touched: Vec<Vec<u32>> = (0..rows.n()).map(|g| if self.cfg.fill_near { let mut v: Vec<u32> = rows.row(g).iter().map(|&a| mol[a as usize]).collect(); v.sort_unstable(); v.dedup(); v } else { vec![] }).collect(); /* E84: the next two statements are new */ if let Some(d) = self.cfg.fragment { (mol, nm) = self.sp_fragments(x, d)?; } let touched = if self.cfg.fragment.is_some() { self.sp_owners(&mol) } else { touched }; let f = Rows::from_lists(&touched); self.put(B::Frow, &f.ptr)?; self.put(B::Fcol, &f.col)?; self.put(B::Mol, &mol)?;
        self.full = true; self.frags = (mol, touched); let mut had = 0; let mut k = 0; while self.missing(x)?.0 > 0 { let now = self.c(Cnt::Nx); if now == had || k == 20 { break; } had = now; self.grow = true; self.rebuild_at(x)?; k += 1; }
        self.check_full(x)?; let mut r = self.radius.clone(); r.sort_by(f64::total_cmp); log::info!("lmo_engine: lists by geometry after {k} rebuilds: {} blocks of C, {} in the numeric lists; radius median {:.1}, largest {:.1} Å; {nm} fragments", self.c(Cnt::Nx), rows.col.len(), r[r.len() / 2], r[r.len() - 1]);
        if self.cfg.support == Support::Spheres { let q = |p: usize| r[(r.len() - 1) * p / 100]; log::info!("lmo_engine: spheres: radii [Å] at 10 / 25 / 50 / 75 / 90 / 99 %: {:.1} / {:.1} / {:.1} / {:.1} / {:.1} / {:.1}; {:.2} x the blocks of the numeric lists", q(10), q(25), q(50), q(75), q(90), q(99), self.c(Cnt::Nx) as f64 / rows.col.len() as f64); }
        self.copy(B::Qs, B::Nq, n)?; self.relax()?; self.copy(B::Qs, B::Nq, n)?; self.grow = true; self.rebuild_at(x)?; self.relax()?; self.nren = nren; self.restart()?; self.stats.cold_ms += t.elapsed().as_secs_f64() * 1e3; Ok(())
    }
    /// Weights f of the confinement for the present atom lists at `x`, on the host (E76, not optimized).
    fn make_fence(&mut self, x: &[[f64; 3]]) -> Result<()> {
        let rows = self.supports()?; let nx = rows.col.len(); let c: Vec<f32> = self.read(B::C, 16 * nx)?; let w: Vec<f64> = c.chunks_exact(16).map(|b| b.iter().map(|&v| (v as f64).powi(2)).sum()).collect(); let (mut f, mut s) = (vec![0f32; nx], vec![0f32; nx]);
        let d = |a: &[f64; 3], b: &[f64; 3]| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt();
        match self.cfg.fence {
            Fence::Radial { width } => for g in 0..rows.n() { let r = rows.range(g); let q: f64 = w[r.clone()].iter().sum(); if !(q > 0.0 && q.is_finite()) { return bad(format!("lmo_engine::make_fence: weight of group {g} is {q}")); }
                if self.full { let c = self.balls(x)[g]; let r0 = (c[3] - width).max(0.0); for i in r { let t = (d(&x[rows.col[i] as usize], &[c[0], c[1], c[2]]) - r0) / (c[3] - r0); if t > 0.0 { f[i] = (t * t).min(1.0) as f32; s[i] = if t < 1.0 { (2.0 * t / (c[3] - r0)) as f32 } else { 0.0 }; } } continue; } // the sphere of the list; 1 in the margin beyond it
                let o: [f64; 3] = std::array::from_fn(|k| r.clone().map(|i| w[i] * x[rows.col[i] as usize][k]).sum::<f64>() / q); let far = r.clone().map(|i| d(&x[rows.col[i] as usize], &o)).fold(0.0, f64::max); let r0 = (far - width).max(0.0);
                if far > r0 { for i in r { let t = (d(&x[rows.col[i] as usize], &o) - r0) / (far - r0); if t > 0.0 { f[i] = (t * t) as f32; s[i] = (2.0 * t / (far - r0)) as f32; } } } },
            Fence::Border { reach, second } => { if !(reach > 0.0) { return bad(format!("lmo_engine::make_fence: reach of the border is {reach} Å")); }
                let cell = |p: &[f64; 3]| -> [i64; 3] { std::array::from_fn(|k| (p[k] / reach).floor() as i64) }; let mut cells: std::collections::HashMap<[i64; 3], Vec<usize>> = Default::default(); for (i, p) in x.iter().enumerate() { cells.entry(cell(p)).or_default().push(i); }
                let near: Vec<Vec<usize>> = x.iter().enumerate().map(|(i, p)| { let k = cell(p); let mut v = vec![]; for j in 0..27 { if let Some(l) = cells.get(&[k[0] + j / 9 - 1, k[1] + j / 3 % 3 - 1, k[2] + j % 3 - 1]) { v.extend(l.iter().copied().filter(|&a| a != i && d(&x[a], p) < reach)); } } v }).collect();
                for g in 0..rows.n() { for i in rows.range(g) { if near[rows.col[i] as usize].iter().any(|&a| rows.find(g, a).is_none()) { f[i] = 1.0; } } if second > 0.0 { for i in rows.range(g) { if f[i] == 0.0 && near[rows.col[i] as usize].iter().any(|&a| rows.find(g, a).is_some_and(|k| f[k] == 1.0)) { f[i] = second; } } } } }
        }
        if self.cfg.fence_spare { for g in 0..rows.n() { for &h in &self.homes[g] { let k = rows.find(g, h as usize).ok_or_else(|| DftbError::InvalidInput(format!("lmo_engine::make_fence: home atom {h} of group {g} is not in its atom list")))?; (f[k], s[k]) = (0.0, 0.0); } } }
        let on = f.iter().filter(|&&v| v > 0.0).count(); let (q, p) = (w.iter().sum::<f64>(), w.iter().zip(&f).filter(|e| *e.1 > 0.0).map(|e| e.0).sum::<f64>()); log::info!("lmo_engine: confinement {:?}: f > 0 on {on} of {nx} blocks ({:.1} %), {:.2e} of the weight there", self.cfg.fence, 100.0 * on as f64 / nx as f64, p / q);
        self.put(B::Fc, &f)?; self.fence = f; self.slope = s; self.bind()
    }
    /// Confinement in the residual of C, or (cp) of the pushed orbitals.
    fn confine(&mut self, cp: bool) -> Result<()> { if self.fenced { let l = self.cfg.confine; self.launch(if cp { K::CeConfineCp } else { K::CeConfine }, &[(1, Ar::F(l))]) } else { Ok(()) } }
    /// Its part in the energies A of the group's own orbitals (`fence_own`), right after A is made.
    fn confine_own(&mut self, cp: bool) -> Result<()> { if self.fenced && self.cfg.fence_own { let l = self.cfg.confine; self.launch(if cp { K::CeConfineOwnCp } else { K::CeConfineOwn }, &[(1, Ar::F(l))]) } else { Ok(()) } }
    /// Does an orbital want an atom that its support does not have (`gain`)? Measured on the orbitals after the last forces, with launches of a rebuild; every geometry makes what they overwrite anew. One synchronization per look.
    fn wants_room(&mut self) -> Result<bool> {
        let age = self.stats.geometries - self.stats.rebuilt_at; if self.cfg.gain <= 0.0 || age == 0 || age % self.cfg.gain_every != 0 { return Ok(false); }
        let m = self.gain_outside()?; self.stats.gain_checks += 1; self.stats.gain = m;
        if !m.is_finite() { return bad(format!("lmo_engine: energy an orbital would gain outside its support is {m} after geometry {}, {age} geometries after the last rebuild: the run had failed before", self.stats.geometries)); } Ok(m > self.cfg.gain)
    }
    /// Turned and extrapolated orbitals and charges, H0, S and gamma at `x`. The five last geometries are used only if they predict the positions twice as well as the last one alone.
    fn move_to(&mut self, x: &[[f64; 3]]) -> Result<()> {
        if self.geo() { if std::mem::take(&mut self.due) { self.rebuild_at(x)?; } } else
        if !self.guard.as_ref().map_or_else(|| self.lists.complete(x), |g| g.complete(x)) { self.rebuild_at(x)?; } else if self.wants_room()? { self.stats.gain_rebuilds += 1; self.grow = true; self.rebuild_at(x)?; }
        let (mut a, mut b) = (0.0, 0.0); for i in 0..self.n { for k in 0..3 { let p: f64 = (0..5).map(|j| FIVE[j] * self.xs[j][i][k]).sum(); a += (x[i][k] - p).powi(2); b += (x[i][k] - self.xs[0][i][k]).powi(2); } }
        self.good = self.n_xs >= 5 && a < 0.25 * b; self.xs.rotate_right(1); self.xs[0].copy_from_slice(x); self.n_xs = (self.n_xs + 1).min(5); self.slot = (self.slot + 1) % 5; self.stats.predicted += self.good as usize;
        let v = [Ar::U(self.slot as u32), Ar::I(self.good as i32)]; self.copy(B::Xyz, B::Xold, 4 * self.n)?; self.upload_x(x)?;
        if self.net() { // a predicted geometry has its charges now, so v and H come at once; else H comes from the charges of the turned orbitals, in estep_net
            self.launch(K::NTurn, &[(6, v[0]), (7, v[1])])?; self.launch(K::NStart, &[(3, v[0]), (4, v[1])])?; if self.good { self.potential()?; } self.it = 0; self.fresh_geometry = true; self.h_ready = self.good; return self.launch(K::NAssemble, &[]);
        }
        self.run(K::Turn, &[])?; self.run(K::Start, &[(3, v[0]), (4, v[1])])?; self.run(K::Pull, &[])?; self.run(K::ChargeStart, &[(1, v[0]), (2, v[1])])?; self.it = 0; self.fresh_geometry = true; self.assemble()
    }
    /// Forces [eV/Å] of the present geometry after one electronic step.
    pub fn step(&mut self) -> Result<&[[f64; 3]]> {
        if !self.ready { return bad("LmoEngine::step: no converged start, the engine failed before".into()); }
        let first = self.fresh_geometry; self.estep(if first { self.cfg.pushes } else { 0 })?; self.finish_electrons()?; self.density_and_forces()?;
        self.sp_watch()?; // support = Spheres: the test for the next rebuild, read with the forces
        // before E82: self.stats.ms_launch = self.t0.elapsed().as_secs_f64() * 1e3; let q = self.rt.queue().as_core(); unsafe { core::enqueue_read_buffer(q, &self.buf[B::Ft as usize].0, false, 0, &mut self.h_f, NO_WAIT, NO_EVENT).map_err(ce)?; core::enqueue_read_buffer(q, &self.buf[B::Dq as usize].0, false, 0, &mut self.h_dq, NO_WAIT, NO_EVENT).map_err(ce)?; core::enqueue_read_buffer(q, &self.buf[B::Nq as usize].0, false, 0, &mut self.h_nq, NO_WAIT, NO_EVENT).map_err(ce)?; } core::finish(q).map_err(ce)?; self.stats.syncs += 1; self.stats.ms_all = self.t0.elapsed().as_secs_f64() * 1e3;
        self.stats.ms_launch = self.t0.elapsed().as_secs_f64() * 1e3; let q = self.rt.queue().as_core(); if self.geo() { unsafe { core::enqueue_read_buffer(q, &self.buf[B::Moved as usize].0, false, 0, &mut self.h_moved, NO_WAIT, NO_EVENT).map_err(ce)?; core::enqueue_read_buffer(q, &self.buf[B::Lacks as usize].0, false, 0, &mut self.h_lacks, NO_WAIT, NO_EVENT).map_err(ce)?; } } unsafe { core::enqueue_read_buffer(q, &self.buf[B::Ft as usize].0, false, 0, &mut self.h_f, NO_WAIT, NO_EVENT).map_err(ce)?; core::enqueue_read_buffer(q, &self.buf[B::Dq as usize].0, false, 0, &mut self.h_dq, NO_WAIT, NO_EVENT).map_err(ce)?; core::enqueue_read_buffer(q, &self.buf[B::Nq as usize].0, false, 0, &mut self.h_nq, NO_WAIT, NO_EVENT).map_err(ce)?; } core::finish(q).map_err(ce)?; self.stats.syncs += 1; self.stats.ms_all = self.t0.elapsed().as_secs_f64() * 1e3;
        for i in 0..self.n { for k in 0..3 { self.f[i][k] = self.h_f[4 * i + k] as f64; } if !(self.f[i][0] + self.f[i][1] + self.f[i][2] + self.h_dq[i] as f64).is_finite() { self.ready = false; return bad(format!("LmoEngine: geometry {}: force on atom {i} is {:?}, charge {}, charge factor {:.2}, geometry predicted by the last five: {}", self.stats.geometries, self.f[i], self.h_dq[i], self.cf, self.good)); } }
        if self.geo() { self.sp_moved(); }
        // charge factor: errors q - n that alternate from geometry to geometry mean too much, errors that stay mean too little (E48)
        let (mut rr, mut oo, mut ro) = (0.0, 0.0, 0.0); for i in 0..self.n { let r = (self.h_dq[i] - self.h_nq[i]) as f64; rr += r * r; oo += self.rho[i] * self.rho[i]; ro += r * self.rho[i]; self.rho[i] = r; }
        if self.have_rho && self.good && self.cfg.adapt > 0.0 { self.cf = (self.cf * (1.0 + self.cfg.adapt * ro / (rr * oo).sqrt().max(1e-30))).clamp(self.cfg.cf_range.0, self.cfg.cf_range.1); } self.have_rho = self.good; Ok(&self.f)
    }
    /// Next geometry, one electronic step, forces [eV/Å].
    pub fn forces_at(&mut self, x: &[[f64; 3]]) -> Result<&[[f64; 3]]> { if x.len() != self.n { return bad(format!("LmoEngine::forces_at: {} positions for {} atoms", x.len(), self.n)); } if !self.ready { return bad("LmoEngine::forces_at: the engine failed before, make a new one".into()); } self.t0 = Instant::now(); if let Err(e) = self.move_to(x) { self.ready = false; return Err(e); } self.stats.geometries += 1; self.step()?; if self.late { self.sp_again(x)?; self.step()?; } Ok(&self.f) }
    // before E82: pub fn forces_at(&mut self, x: &[[f64; 3]]) -> Result<&[[f64; 3]]> { if x.len() != self.n { return bad(format!("LmoEngine::forces_at: {} positions for {} atoms", x.len(), self.n)); } if !self.ready { return bad("LmoEngine::forces_at: the engine failed before, make a new one".into()); } self.t0 = Instant::now(); if let Err(e) = self.move_to(x) { self.ready = false; return Err(e); } self.stats.geometries += 1; self.step() }
    /// Energy [eV] of the last forces, from their density matrix. Reads matrices back, not for every geometry.
    pub fn energy(&mut self) -> Result<f64> {
        let (nb, n, nr) = (self.c(Cnt::Nb), self.n, self.c(Cnt::Nr)); let d: Vec<f32> = self.read(B::D, 16 * nb)?; let h: Vec<f32> = self.read(B::H0, 16 * nb)?;
        if self.net() { let v: Vec<f32> = self.read(B::V, n)?; return Ok(2.0 * d.iter().zip(&h).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() + (0..n).map(|i| 0.5 * self.h_dq[i] as f64 * v[i] as f64 + self.h_f[4 * i + 3] as f64).sum::<f64>()); } // v = gamma dq after the forces, fourth number of a force = its share of the repulsion
        let g: Vec<f32> = self.read(B::Gam, n * n)?; let r: Vec<f32> = self.read(B::Per, nr)?; let q = &self.h_dq;
        Ok(2.0 * d.iter().zip(&h).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() + 0.5 * (0..n).map(|i| q[i] as f64 * (0..n).map(|j| g[i * n + j] as f64 * q[j] as f64).sum::<f64>()).sum::<f64>() + r.iter().map(|&v| v as f64).sum::<f64>())
    }
    /// Wall time [ms] of each launch at the present geometry path, with a synchronization after each one: where a geometry spends its time. Diagnostic only.
    pub fn profile(&mut self, xs: &[Vec<[f64; 3]>]) -> Result<Vec<(String, f64, usize)>> {
        self.prof = Some(vec![(0.0, 0); K::ALL.len()]); for x in xs { self.forces_at(x)?; } let p = self.prof.take().unwrap_or_default();
        let mut o: Vec<_> = p.iter().zip(K::ALL).filter(|(e, _)| e.1 > 0).map(|(e, k)| (format!("{k:?}"), e.0 / xs.len().max(1) as f64, e.1)).collect(); o.sort_by(|a, b| b.1.total_cmp(&a.1)); Ok(o)
    }
    /// New neighbour lists and supports at the last geometry, as `forces_at` makes them when the atoms have moved too far. Only to measure what that costs.
    pub fn renew(&mut self) -> Result<()> { if !self.ready { return bad("LmoEngine::renew: the engine failed before".into()); } let x = self.xs[0].clone(); self.rebuild_at(&x)?; self.rt.queue().finish().map_err(map_ocl_err) }
    /// Sizes of the present supports by name.
    pub fn counts(&self) -> Vec<(String, usize)> { Cnt::ALL.iter().map(|&c| (format!("{c:?}"), self.c(c))).collect() }
    /// Atoms of each group of orbitals, sorted: to compare the supports of two runs.
    pub fn supports(&mut self) -> Result<Rows> { let (ptr, blk): (Vec<u32>, Vec<u32>) = (self.read(B::Xrow, self.c(Cnt::G) + 1)?, self.read(B::Xblk, 2 * self.c(Cnt::Nx))?); Ok(Rows { ptr, col: blk.chunks_exact(2).map(|b| b[1]).collect() }) }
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
