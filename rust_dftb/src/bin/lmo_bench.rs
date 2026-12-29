//! lmo_bench — where the time of the localized-orbital engine goes (methods/sparse/lmo_engine.rs). Setup and cost per geometry are never mixed.
//!
//! lmo_bench <in.xyz | path file> <lmo_params.bin> <directory of mio-1-1> [frames=60] [warm=8] [step=0.02] [seed=3] [extra=6] [energy=1] [threads=2] [grow=2,3,5,8] [cold=10] [forces=<file>] [path=<file>]
//! xyz: a smooth path with largest atomic step `step` Å is generated (formula of scripts/LBO_ML/step_size.py, own random numbers). Path file (as in tests/md_shadow.rs): "natoms nframes warm", symbols, coordinates; its numbers replace frames and warm.
//!
//! Prints: (a) setup phases, (b) wall time of `forces_at` after `warm` geometries, separately for smooth geometries, jump steps and geometries with new lists, (c) device time of every kernel and transfer, only with RUST_DFTB_PROF=evt (queue with profiling), measured on the second half of the path, so that (b) is not disturbed,
//! (d) host memory, memory of the GPU and the largest buffers, (e) forces after `extra` more electronic steps at the last geometry against those of the single step: no reference, but shows how far the one-step result is from the converged one.
//! `forces`: forces of all geometries (one line per atom, eV/Å); `path`: writes the path that was used.
//! `save` = file for the supports and orbitals after the cold start, `start` = such a file in place of the cold start: the same groups in two flows.
//! `flow` = old (default) | aligned | terms | net: kernels of the engine (see `Flow`); `lists` = gpu (default) | host: where the flow terms finds its terms; `renew` = number of rebuilds of lists and supports at the last geometry, timed part by part (f); `supports` = file for the atoms of each group after every rebuild on the path.
//! `rebuild` = gpu_cells (default, searches through cells) | gpu (all pairs of atoms and dense bit tables) | host: where the flows terms and net make the lists of a rebuild on the path; `rebuild_stats=1`: cause of every rebuild and what it changed; `check=1`: every rebuild on the GPU is compared with a full one on the host, number by number. Both are slow: not for timing. (g) device time of the launches of the last geometry with new lists, with (c).
//!
//! `shape=1`: radii, fill and padding of the supports after the cold start and after every rebuild; `runs=1`: lengths of runs in the term lists at the end (lmo_diag.rs). Both slow. `pairs=1` (rebuild=gpu_cells, RUST_DFTB_PROF=evt, renew > 0): (i) time of the search for touching groups alone. (h) device times of the `renew` rebuilds, kernel by kernel.
//! `gain` = limit [eV], `gain_every` = k (2): new supports when an orbital would gain more on an atom outside its support, looked at every k geometries after a rebuild (0 = off, see `LmoConfig`). `every` = k: new supports before every k-th geometry, `once` = k: before geometry k only; `freeze` = k: positions stay those of geometry k.
//! `settle` = k (0 = off), `settle_steps` = s (4): after the cold start up to k rounds of s electronic steps at the first geometry and new supports (E75).
//! `confine` = potential [eV] at the edge of the atom lists (0 = off, E76): radial over the last `width` Å (1.5), or `border` = reach [Å]: atoms with a neighbour outside the list within it, `second` = weight of the next layer (0); `spare=1`: not on home atoms, `own=1`: also in the orbital energies. With `quality=1` line (w): number, part of the weight on confined atoms, the same for the worst orbital, energy of the confinement [meV/atom], bound of the missing force [eV/Å].
//! `fill` = factor (0 = off, E77): atom lists by geometry, all atoms within factor x (radius of the numeric list) of the mean of the group's home atoms; `fill_near=1`: only of the bonded fragments that the numeric list touched. Use with `all_pairs=1`: with the tolerance test of the pairs (`pair_tol`, 3e-4) the run dies within some 10 geometries.
//! `fill_margin` = m [Å] (0, E78): atoms enter at the radius and leave m beyond it; `fill_class=1`: radii rounded up to 4, 6, 8, 11, 16, 22, 32 Å. `drops=1`: line (x) per rebuild: weight |C|^2 of the blocks that leave.
//! `quality=1`: line (q) per geometry: residual inside, gain outside the supports; `trace` = groups g1,g2: anatomy of their steps, `tfrom` = first geometry of it. `pushes`, `step_len`, `tail`, `pull`, `eps`, `skin`, `cf` (fixed charge factor): settings of the engine, for experiments (E74).
//! `near` = d: compact groups, centres within d Å of the first orbital's (0 = off), `alike` = preference for orbitals of the same length; `members` = every how many rebuilds the atoms of the orbitals are chosen anew (1 = always, 0 = never); `all_pairs=1`: pairs of groups without the tolerance test (see `LmoConfig`). `spheres=1`: pairs by bounding spheres.
//! `quality=1`: after every geometry (q) number, new lists?, energy per atom [eV], largest residual inside the supports [eV], outside them: largest gain [eV], sum [eV], blocks above eps, largest coefficient in an empty column. Slow; costs synchronizations, so not together with timing.
//! `index` = terms (default) | order | masks | table | pairs (flow net, E81): how the projections, the shift and the contraction over shared atoms find their blocks, see lmo_index.rs. With `check=1` the index is compared with the host's, entry by entry.
//! `support` = numeric (default) | spheres (E82): atoms and pairs of a rebuild by limits on energies and overlaps, or by spheres alone, see lmo_spheres.rs. `spheres` sets flow=net fill=1 fill_margin=0.5 all_pairs=1 near=8 settle=2 index=masks; one of these given by hand stays, a contradiction stops the engine. `pair_reach` = d [Å]: two groups form a pair when the gap between their spheres is smaller than d (default 0: they overlap; 5.75 = reach of H and S). `look_ahead` = 1: the test for the next rebuild looks so many times the last move ahead; `late_at` = k: diagnostic, geometry k gets new lists after it was computed.
//! `lab=1` (flow net or terms, RUST_DFTB_PROF=evt), `lab_repeats` = launches per variant (30): lines (L), the projection by the engine's term lists against kernels without term lists at the last geometry (lmo_lab.rs).
//!
//! Compare settings by the "undisturbed" line of (b) and the "least" column of (c), not by medians: the desktop or another program takes the GPU for about 0.25 ms at nearly fixed times after the start of a geometry (3066 atoms: near 3 ms with sparse lists, near 2 and 4.5 ms with spheres), and the loss is booked on whatever kernel runs at that moment, so it moves from kernel to kernel when another kernel gets faster. Geometries with a look at the gain (every second one) take 0.5 ms longer: a median over both kinds jumps between them.
//!
//! Two things the engine does not offer are taken from outside, without touching it: buffer names and setup marks come from its log lines, and events of its launches from a wrapper of the OpenCL enqueue functions (this program defines them, the linker prefers them, they call the library).

use rust_dftb::core::error::{DftbError, Result};
use rust_dftb::io::parse_xyz;
// before E82: use rust_dftb::methods::sparse::lmo_engine::{Fence, Flow, Index, LmoConfig, LmoEngine, LmoParams};
use rust_dftb::methods::sparse::lmo_engine::{Fence, Flow, Index, LmoConfig, LmoEngine, LmoParams, Support};
use rust_dftb::methods::sparse::omm_local::lewis_orbitals;
use rust_dftb::qmqm::gpu_runtime::GpuRuntime;
use std::{collections::{BTreeMap, HashMap}, ffi::{c_char, c_void, CStr}, fmt::Write, sync::{atomic::{AtomicBool, Ordering}, Mutex}, time::Instant};

fn bad(m: String) -> DftbError { DftbError::InvalidInput(m) }
fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> { m.lock().expect("lmo_bench: a thread panicked while it held a lock") }

// ---- log lines of the engine: names and sizes of the buffers, marks of the setup ----
struct Tap { t0: Mutex<Instant>, words: Mutex<BTreeMap<String, usize>>, marks: Mutex<Vec<(String, f64)>> }
static TAP: std::sync::OnceLock<Tap> = std::sync::OnceLock::new();
fn tap() -> &'static Tap { TAP.get_or_init(|| Tap { t0: Mutex::new(Instant::now()), words: Mutex::default(), marks: Mutex::default() }) }
struct Logger;
impl log::Log for Logger {
    fn enabled(&self, _: &log::Metadata) -> bool { true }
    fn flush(&self) {}
    fn log(&self, r: &log::Record) {
        let s = r.args().to_string();
        if let Some(b) = s.strip_prefix("lmo_engine: buffer ") { let w: Vec<&str> = b.split_whitespace().collect(); let n = w.get(3).and_then(|v| v.parse().ok()).unwrap_or_else(|| panic!("lmo_bench: log line of a buffer not understood: {s}")); lock(&tap().words).insert(w[0].into(), n); }
        else if let Some(m) = s.strip_prefix("lmo_engine: ").and_then(|m| m.split_once(" ready after")) { let t = lock(&tap().t0).elapsed().as_secs_f64(); lock(&tap().marks).push((m.0.into(), t)); }
        else if r.level() <= log::Level::Warn || s.starts_with("lmo_engine: ") || (s.starts_with("lmo_topology: ") && std::env::var_os("LMO_VERBOSE").is_some()) { println!("  [{:.3} s] {s}", lock(&tap().t0).elapsed().as_secs_f64()); }
    }
}

// ---- events of all launches and transfers ----
type P = *mut c_void;
type Cp = *const c_void;
static RECORD: AtomicBool = AtomicBool::new(false);
static EVENTS: Mutex<Vec<(usize, &'static str, usize, usize)>> = Mutex::new(Vec::new()); // kernel (0: transfer), kind of transfer, work-items of the first dimension or bytes, event
extern "C" { fn dlsym(h: P, n: *const c_char) -> P; fn clGetEventProfilingInfo(e: P, what: u32, n: usize, v: P, r: *mut usize) -> i32; fn clReleaseEvent(e: P) -> i32; fn clGetKernelInfo(k: P, what: u32, n: usize, v: P, r: *mut usize) -> i32; }
/// The function of the library behind the one defined here.
fn next(n: &'static CStr, at: &std::sync::OnceLock<usize>) -> usize { *at.get_or_init(|| { let p = unsafe { dlsym(-1isize as P, n.as_ptr()) } as usize; assert!(p != 0, "lmo_bench: {n:?} not found in the OpenCL library"); p }) } // -1 = RTLD_NEXT
macro_rules! wrap { ($name:ident, $kind:expr, $key:expr, $size:expr, ($($a:ident: $t:ty),*)) => {
    #[no_mangle] #[allow(non_snake_case, clippy::too_many_arguments)] pub unsafe extern "C" fn $name($($a: $t,)* nw: u32, wl: Cp, ev: *mut P) -> i32 {
        static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new(); let f: unsafe extern "C" fn($($t,)* u32, Cp, *mut P) -> i32 = std::mem::transmute(next(CStr::from_bytes_with_nul(concat!(stringify!($name), "\0").as_bytes()).expect("literal"), &AT));
        if !RECORD.load(Ordering::Relaxed) || !ev.is_null() { return f($($a,)* nw, wl, ev); }
        let mut e: P = std::ptr::null_mut(); let r = f($($a,)* nw, wl, &mut e); if r == 0 { lock(&EVENTS).push(($key, $kind, $size, e as usize)); } r
    } } }
wrap!(clEnqueueNDRangeKernel, "", k as usize, *g, (q: P, k: P, d: u32, o: *const usize, g: *const usize, l: *const usize));
wrap!(clEnqueueCopyBuffer, "copy", 0, n, (q: P, a: P, b: P, oa: usize, ob: usize, n: usize));
wrap!(clEnqueueFillBuffer, "fill", 0, n, (q: P, a: P, v: Cp, nv: usize, o: usize, n: usize));
wrap!(clEnqueueReadBuffer, "read", 0, n, (q: P, a: P, block: u32, o: usize, n: usize, v: P));
wrap!(clEnqueueWriteBuffer, "write", 0, n, (q: P, a: P, block: u32, o: usize, n: usize, v: Cp));

fn stamp(e: P, what: u32) -> Result<u64> { let mut t = 0u64; let r = unsafe { clGetEventProfilingInfo(e, what, 8, &mut t as *mut u64 as P, std::ptr::null_mut()) }; if r != 0 { return Err(bad(format!("lmo_bench: clGetEventProfilingInfo gives {r}; the queue needs RUST_DFTB_PROF=evt"))); } Ok(t) }
fn kernel_name(k: usize) -> Result<String> { let mut b = [0u8; 128]; let r = unsafe { clGetKernelInfo(k as P, 0x1190, 128, b.as_mut_ptr() as P, std::ptr::null_mut()) }; if r != 0 { return Err(bad(format!("lmo_bench: clGetKernelInfo gives {r}"))); } CStr::from_bytes_until_nul(&b).map(|s| s.to_string_lossy().into_owned()).map_err(|e| bad(e.to_string())) }
/// One geometry: name -> (launches, device time [ms], largest number of work-items or bytes); sum of all, from the first start to the last end.
type Geometry = (BTreeMap<String, (usize, f64, usize)>, f64, f64);
fn drain(names: &mut HashMap<usize, String>) -> Result<Geometry> {
    let (mut m, mut sum, mut lo, mut hi) = (BTreeMap::new(), 0.0, u64::MAX, 0); let ev = std::mem::take(&mut *lock(&EVENTS));
    for (k, kind, size, e) in ev {
        let (a, b) = (stamp(e as P, 0x1282)?, stamp(e as P, 0x1283)?); unsafe { clReleaseEvent(e as P) }; let ms = (b - a) as f64 * 1e-6; (lo, hi) = (lo.min(a), hi.max(b)); sum += ms;
        let name = if k == 0 { format!("({kind})") } else { if !names.contains_key(&k) { names.insert(k, kernel_name(k)?); } names[&k].clone() }; let q = m.entry(name).or_insert((0, 0.0, 0)); q.0 += 1; q.1 += ms; q.2 = q.2.max(size);
    }
    Ok((m, sum, hi.saturating_sub(lo) as f64 * 1e-6))
}

// ---- numbers of the process ----
fn status(k: &str) -> Result<f64> { let s = std::fs::read_to_string("/proc/self/status")?; s.lines().find_map(|l| l.strip_prefix(k)?.split_whitespace().next()?.parse::<f64>().ok()).map(|v| v / 1024.0).ok_or_else(|| bad(format!("lmo_bench: no {k} in /proc/self/status"))) }
/// Memory of this process on the GPU as nvidia-smi sees it.
fn gpu_memory() -> String { let id = std::process::id().to_string(); match std::process::Command::new("nvidia-smi").args(["--query-compute-apps=pid,used_memory", "--format=csv,noheader"]).output() { Ok(o) => String::from_utf8_lossy(&o.stdout).lines().find(|l| l.split(',').next() == Some(&id)).and_then(|l| l.split(',').nth(1)).map_or("not listed by nvidia-smi".into(), |v| v.trim().into()), Err(e) => format!("nvidia-smi: {e}") } }
/// Other compute programs on the GPU: they falsify every time measured here.
fn others() -> String { let id = std::process::id().to_string(); match std::process::Command::new("nvidia-smi").args(["--query-compute-apps=pid,used_memory,name", "--format=csv,noheader"]).output() { Ok(o) => { let v: Vec<String> = String::from_utf8_lossy(&o.stdout).lines().filter(|l| l.split(',').next() != Some(&id)).map(|l| l.chars().take(70).collect()).collect(); if v.is_empty() { "none".into() } else { v.join("; ") } } Err(e) => format!("nvidia-smi: {e}") } }
fn quart(v: &[f64]) -> [f64; 3] { let mut v = v.to_vec(); v.sort_by(f64::total_cmp); [0.25, 0.5, 0.75].map(|p| if v.is_empty() { f64::NAN } else { let x = p * (v.len() - 1) as f64; let i = x as usize; v[i] + (x - i as f64) * (v[(i + 1).min(v.len() - 1)] - v[i]) }) }

// ---- path ----
/// Four random modes per atom (0.02 Å each) and a slow collective deformation up to 0.15 Å; mean over the path of the largest atomic step = `step` Å.
fn smooth_path(x0: &[[f64; 3]], step: f64, nf: usize, seed: u64) -> Vec<Vec<[f64; 3]>> {
    const AMP: f64 = 0.02; const W: [f64; 4] = [0.6, 0.8, 1.0, 1.2]; let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut u = move || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64 }; for _ in 0..16 { u(); }
    let tau = std::f64::consts::TAU; let n = x0.len(); let norm = |d: [f64; 3]| (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    let mut g = |k: usize| -> Vec<f64> { (0..k).map(|_| (-2.0 * u().ln()).sqrt() * (tau * u()).cos()).collect() }; let a = g(12 * n); let (l, q) = (g(9), g(27)); let ph: Vec<f64> = g(12 * n).iter().map(|v| v * 1e3).collect(); // a wide normal distribution is an even phase
    let mid: [f64; 3] = std::array::from_fn(|c| x0.iter().map(|p| p[c]).sum::<f64>() / n as f64); let wide = (0..3).map(|c| x0.iter().map(|p| p[c]).fold(f64::MIN, f64::max) - x0.iter().map(|p| p[c]).fold(f64::MAX, f64::min)).fold(1e-9, f64::max);
    let mut d: Vec<[f64; 3]> = x0.iter().map(|p| { let y: [f64; 3] = std::array::from_fn(|c| (p[c] - mid[c]) / wide); std::array::from_fn(|c| (0..3).map(|i| y[i] * l[3 * i + c] + (0..3).map(|j| y[i] * y[j] * q[9 * i + 3 * j + c]).sum::<f64>()).sum()) }).collect();
    let top = d.iter().map(|&v| norm(v)).fold(1e-12, f64::max); d.iter_mut().flatten().for_each(|v| *v *= 7.5 * AMP / top);
    let at = |t: f64| -> Vec<[f64; 3]> { (0..n).map(|i| std::array::from_fn(|c| x0[i][c] + (0..4).map(|m| AMP * a[4 * (3 * i + c) + m] * (W[m] * t + ph[4 * (3 * i + c) + m]).sin()).sum::<f64>() + d[i][c] * (0.3 * t).sin())).collect() };
    let mean = |h: f64| { let k = nf.min(24); let v: Vec<_> = (0..k).map(|i| at(h * i as f64)).collect(); v.windows(2).map(|w| w[0].iter().zip(&w[1]).map(|(a, b)| norm(std::array::from_fn(|c| a[c] - b[c]))).fold(0.0, f64::max)).sum::<f64>() / (k - 1) as f64 };
    let (mut lo, mut hi) = (1e-3f64, 3.0f64); for _ in 0..30 { let h = (lo * hi).sqrt(); if mean(h) < step { lo = h } else { hi = h } } (0..nf).map(|k| at(lo * k as f64)).collect()
}
fn read_path(f: &str) -> Result<Option<(Vec<String>, Vec<Vec<[f64; 3]>>, usize)>> {
    let text = std::fs::read_to_string(f)?; let mut l = text.lines(); let h: Vec<usize> = l.next().unwrap_or("").split_whitespace().map_while(|v| v.parse().ok()).collect(); let [n, nf, warm] = h[..] else { return Ok(None) }; // an xyz file has one number there
    let sp: Vec<String> = l.next().unwrap_or("").split_whitespace().map(String::from).collect(); let v = l.flat_map(str::split_whitespace).map(|w| w.parse::<f64>().map_err(|e| bad(format!("{f}: {w}: {e}")))).collect::<Result<Vec<_>>>()?;
    if sp.len() != n || v.len() != 3 * n * nf { return Err(bad(format!("{f}: {} symbols and {} numbers for {n} atoms and {nf} geometries", sp.len(), v.len()))); } Ok(Some((sp, v.chunks_exact(3 * n).map(|c| c.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect()).collect(), warm)))
}

fn main() -> Result<()> {
    let (pos, opt): (Vec<String>, Vec<String>) = std::env::args().skip(1).partition(|a| !a.contains('=')); if pos.len() != 3 { return Err(bad("usage: lmo_bench <in.xyz | path file> <lmo_params.bin> <directory of mio-1-1> [frames=60] [warm=8] [step=0.02] [seed=3] [extra=6] [energy=1] [threads=2] [grow=2,3,5,8] [cold=10] [forces=<file>] [path=<file>]".into())); }
    let opt: HashMap<&str, &str> = opt.iter().filter_map(|a| a.split_once('=')).collect(); if let Some(k) = opt.keys().find(|k| !["frames", "warm", "step", "seed", "extra", "energy", "threads", "grow", "cold", "forces", "path", "flow", "lists", "renew", "supports", "save", "start", "rebuild_stats", "rebuild", "check", "shape", "runs", "pairs", "near", "alike", "members", "all_pairs", "quality", "spheres", "trace", "tfrom", "pushes", "step_len", "tail", "pull", "eps", "skin", "cf", "every", "once", "freeze", "gain", "gain_every", "settle", "settle_steps", "confine", "width", "border", "second", "spare", "own", "fill", "fill_near", "pair_tol", "fill_margin", "fill_class", "drops", "lab", "lab_repeats", "index", "support", "pair_reach", "look_ahead", "late_at"].contains(k)) { return Err(bad(format!("unknown option {k}"))); }
    // the line above before "support", "pair_reach", "look_ahead" and "late_at" (E82) had the same options without these four, ending in "drops", "lab", "lab_repeats", "index"].contains(k))
    // the line above before "lab", "lab_repeats" (E80), "index" (E81), "support" and "pair_reach" (E82):
    // let opt: HashMap<&str, &str> = opt.iter().filter_map(|a| a.split_once('=')).collect(); if let Some(k) = opt.keys().find(|k| !["frames", "warm", "step", "seed", "extra", "energy", "threads", "grow", "cold", "forces", "path", "flow", "lists", "renew", "supports", "save", "start", "rebuild_stats", "rebuild", "check", "shape", "runs", "pairs", "near", "alike", "members", "all_pairs", "quality", "spheres", "trace", "tfrom", "pushes", "step_len", "tail", "pull", "eps", "skin", "cf", "every", "once", "freeze", "gain", "gain_every", "settle", "settle_steps", "confine", "width", "border", "second", "spare", "own", "fill", "fill_near", "pair_tol", "fill_margin", "fill_class", "drops"].contains(k)) { return Err(bad(format!("unknown option {k}"))); }
    let num = |k: &str, d: f64| opt.get(k).map_or(Ok(d), |v| v.parse::<f64>().map_err(|e| bad(format!("{k}={v}: {e}")))); let mut cfg = LmoConfig { threads: num("threads", 2.0)? as usize, ..Default::default() }; cfg.steps.1 = num("cold", cfg.steps.1 as f64)? as usize;
    if let Some(g) = opt.get("grow") { cfg.grow = g.split(',').map(|v| v.parse().map_err(|e| bad(format!("grow={g}: {e}")))).collect::<Result<_>>()?; }
    cfg.flow = match opt.get("flow").copied().unwrap_or("old") { "old" => Flow::Old, "aligned" => Flow::Aligned, "terms" => Flow::Terms, "net" => Flow::Net, f => return Err(bad(format!("flow={f}: old, aligned, terms or net"))) }; (cfg.save, cfg.start) = (opt.get("save").map(|f| f.to_string()), opt.get("start").map(|f| f.to_string())); cfg.host_lists = match opt.get("lists").copied().unwrap_or("gpu") { "gpu" => false, "host" => true, f => return Err(bad(format!("lists={f}: gpu or host"))) }; let flow = cfg.flow; cfg.rebuild_stats = num("rebuild_stats", 0.0)? != 0.0; cfg.check_lists = num("check", 0.0)? != 0.0; (cfg.host_rebuild, cfg.cell_rebuild) = match opt.get("rebuild").copied().unwrap_or("gpu_cells") { "gpu" => (false, false), "gpu_cells" => (false, true), "host" => (true, false), f => return Err(bad(format!("rebuild={f}: gpu, gpu_cells or host"))) };
    let index = opt.get("index").copied().unwrap_or("terms"); cfg.index = Index::parse(index).ok_or_else(|| bad(format!("index={index}: terms, order, masks, table or pairs")))?; if cfg.index != Index::Terms && num("lab", 0.0)? != 0.0 { return Err(bad(format!("lab=1 reads the term lists of the engine, index={index} has none or other divisions"))); }
    (cfg.near, cfg.alike) =(num("near", 0.0)?, num("alike", 0.0)?); cfg.members = num("members", 1.0)? as usize; cfg.all_pairs = num("all_pairs", 0.0)? != 0.0; let quality = num("quality", 0.0)? != 0.0;
    cfg.confine = num("confine", 0.0)? as f32; cfg.fence = match (opt.contains_key("width"), opt.contains_key("border")) { (true, true) => return Err(bad("width= is the radial confinement, border= the boundary layer: one of them".into())), (_, false) => Fence::Radial { width: num("width", 1.5)? }, _ => Fence::Border { reach: num("border", 0.0)?, second: num("second", 0.0)? as f32 } }; let confined = cfg.confine > 0.0; (cfg.fence_spare, cfg.fence_own) = (num("spare", 0.0)? != 0.0, num("own", 0.0)? != 0.0);
    (cfg.fill_margin, cfg.fill_class, cfg.report_drops) = (num("fill_margin", 0.0)?, num("fill_class", 0.0)? != 0.0, num("drops", 0.0)? != 0.0);
    if opt.contains_key("pair_tol") { cfg.pair_tol = num("pair_tol", 0.0)? as f32; } (cfg.fill, cfg.fill_near) =(num("fill", 0.0)?, num("fill_near", 0.0)? != 0.0);
    cfg.settle = num("settle", 0.0)? as usize; cfg.settle_steps = num("settle_steps", cfg.settle_steps as f64)? as usize; let settle = cfg.settle; cfg.gain = num("gain", 0.0)? as f32; cfg.gain_every = num("gain_every", cfg.gain_every as f64)? as usize; cfg.pushes = num("pushes", cfg.pushes as f64)? as usize; cfg.step_len = num("step_len", 1.0)? as f32; if opt.contains_key("tail") { cfg.tail = num("tail", 0.0)? as f32; } if opt.contains_key("pull") { cfg.pull = num("pull", 0.0)? as f32; } if opt.contains_key("eps") { cfg.eps = num("eps", 0.0)? as f32; } if opt.contains_key("skin") { cfg.skin = num("skin", 0.0)?; }
    // E82: the spheres set all that belongs to them; an option given by hand stays, and the engine stops if it contradicts them
    let support = opt.get("support").copied().unwrap_or("numeric"); let support = Support::parse(support).ok_or_else(|| bad(format!("support={support}: numeric or spheres")))?; if opt.contains_key("pair_reach") { cfg.pair_reach = Some(num("pair_reach", 0.0)?); } (cfg.look_ahead, cfg.late_at) = (num("look_ahead", 1.0)? as f32, num("late_at", 0.0)? as usize);
    if support == Support::Spheres { let given = cfg.clone(); cfg = cfg.spheres(); let has = |k: &str| opt.contains_key(k); if has("flow") { cfg.flow = given.flow; } if has("fill") { cfg.fill = given.fill; } if has("fill_margin") { cfg.fill_margin = given.fill_margin; } if has("all_pairs") { cfg.all_pairs = given.all_pairs; } if has("near") { cfg.near = given.near; } if has("settle") { cfg.settle = given.settle; } if has("index") { cfg.index = given.index; } }
    let (flow, settle) = (if support == Support::Spheres { cfg.flow } else { flow }, if support == Support::Spheres { cfg.settle } else { settle }); let index = if support == Support::Spheres && !opt.contains_key("index") { "masks" } else { index };
    if opt.contains_key("cf") { let c = num("cf", 0.0)?; cfg.cf = c; cfg.cf_range = (c, c); cfg.adapt = 0.0; } let every = num("every", 0.0)? as usize; let once = num("once", 0.0)? as usize; let freeze = num("freeze", f64::MAX)? as usize;
    let cfg_gain = cfg.gain; let tfrom = opt.get("tfrom").map(|v| v.parse::<usize>().map_err(|e| bad(format!("tfrom={v}: {e}")))).transpose()?; let tgroups: Vec<usize> = opt.get("trace").map_or(Ok(vec![]), |v| v.split(',').map(|g| g.parse().map_err(|e| bad(format!("trace={v}: {e}")))).collect())?;
    log::set_logger(&Logger).map_err(|e| bad(e.to_string()))?; log::set_max_level(log::LevelFilter::Debug);
    let (sp, xs, warm) = match read_path(&pos[0])? { Some(p) => p, None => { let m = parse_xyz(&pos[0])?; let (nf, w) = (num("frames", 60.0)? as usize, num("warm", 8.0)? as usize); (m.species, smooth_path(&m.coords, num("step", 0.02)?, w + nf + 1, num("seed", 3.0)? as u64), w) } }; let n = sp.len();
    if xs.len() < warm + 4 { return Err(bad(format!("{}: {} geometries, {warm} of them warm-up: nothing left to measure", pos[0], xs.len()))); }
    let biggest: Vec<f64> = xs.windows(2).map(|w| w[0].iter().zip(&w[1]).map(|(a, b)| (0..3).map(|c| (a[c] - b[c]).powi(2)).sum::<f64>()).fold(0.0, f64::max).sqrt()).collect();
    if let Some(f) = opt.get("path") { let mut s = format!("{n} {} {warm}\n{}\n", xs.len(), sp.join(" ")); for p in xs.iter().flatten() { writeln!(s, "{:.10} {:.10} {:.10}", p[0], p[1], p[2]).map_err(|e| bad(e.to_string()))?; } std::fs::write(f, s)?; }
    let evt = std::env::var("RUST_DFTB_PROF").is_ok_and(|v| v == "evt"); println!("### {}: {n} atoms, {} geometries ({warm} warm-up), largest atomic step {:.4} Å on average, {:.4} at most; profiling queue: {evt}; {} threads; flow {flow:?}", pos[0], xs.len(), biggest.iter().sum::<f64>() / biggest.len() as f64, biggest.iter().fold(0.0, |a: f64, &b| a.max(b)), cfg.threads);

    // (a) setup
    let rss0 = status("VmRSS:")?; *lock(&tap().t0) = Instant::now(); let t = Instant::now(); let rt = GpuRuntime::new()?; let t_rt = t.elapsed().as_secs_f64(); let p = LmoParams::load(&pos[1])?; let t1 = t.elapsed().as_secs_f64(); let mut e = LmoEngine::new(rt, &p, &pos[2], &sp, &xs[0], cfg)?; let t_all = t.elapsed().as_secs_f64();
    let marks = lock(&tap().marks).clone(); let mark = |k: &str| marks.iter().find(|m| m.0 == k).map(|m| m.1).ok_or_else(|| bad(format!("lmo_bench: the engine did not log the mark '{k}'"))); let (tt, tp) = (mark("tables")?, mark("program")?); let cold = e.stats.cold_ms * 1e-3;
    println!("(a) setup [s], once per system: all {t_all:.3} = OpenCL context {t_rt:.3} + Slater-Koster tables {:.3} + neighbour lists and program {:.3} + kernels, network, first buffers, upload of lists {:.3} + cold start {cold:.3}", tt - t1, tp - tt, t_all - tp - cold);
    println!("    cold start: {} steps, last residual {:.4} eV, {} rebuilds of the supports that took {:.3} s in total (of it lists {:.3} s); {} buffers and {} kernels created", e.stats.cold_steps, e.stats.residual, e.stats.rebuilds, e.stats.ms_supports * 1e-3, e.stats.ms_lists * 1e-3, e.stats.buffers, e.stats.kernels);

    if settle > 0 { println!("(l) settling the supports: {} rounds, blocks of C {} -> {}, the last round changed {:.2} %, {:.1} ms (part of the cold start)", e.stats.settle_rounds, e.stats.settle_blocks.0, e.stats.settle_blocks.1, 100.0 * e.stats.settle_changed, e.stats.settle_ms); }
    let split = |a: &[(&'static str, f64)], b: &[(&'static str, f64)], k: f64| { let mut v: Vec<String> = a.iter().map(|p| (p.0, (p.1 - b.iter().find(|q| q.0 == p.0).map_or(0.0, |q| q.1)) / k)).filter(|p| p.1 > 0.0).map(|p| format!("{} {:.1}", p.0, p.1)).collect(); let t: f64 = a.iter().map(|p| p.1).sum::<f64>() - b.iter().map(|p| p.1).sum::<f64>(); v.push(format!("sum {:.1}", t / k)); v.join(", ") };
    println!("    supports in the whole setup, parts [ms]: {}", split(&e.stats.parts, &[], 1.0));
    let mut sup = String::new(); let keep_sup = opt.contains_key("supports"); let mut note = |k: usize, e: &mut LmoEngine| -> Result<()> { if keep_sup { let r = e.supports()?; for g in 0..r.n() { let _ = writeln!(sup, "{k} {g} {:?}", r.row(g)); } } Ok(()) }; note(0, &mut e)?;
    let shape = num("shape", 0.0)? != 0.0; let mut before = None; if shape { let (s, r) = e.shape(&xs[0], None)?; print!("    after the cold start\n{s}"); before = Some((r, xs[0].clone())); }
    let tl = Instant::now(); let nlw =lewis_orbitals(&sp, &xs[0])?.len(); println!("    a second call of the Lewis orbitals alone: {:.3} s for {nlw} orbitals (part of the cold start)", tl.elapsed().as_secs_f64());

    // (b), (c) path
    println!("    other compute programs on the GPU: before the path {}", others()); let half = if evt { warm + (xs.len() - warm).div_ceil(2) } else { xs.len() }; let mut out = String::new(); let keep = opt.contains_key("forces"); let mut put = |f: &[[f64; 3]]| if keep { for v in f { let _ = writeln!(out, "{:.9e} {:.9e} {:.9e}", v[0], v[1], v[2]); } }; // writing to a String cannot fail
    // before E81: put(e.step()?); let (mut w, mut host): ([Vec<f64>; 3], Vec<f64>) = Default::default(); let mut lists = vec![]; let (mut dev, mut wdev, mut names) = (Vec::<Geometry>::new(), vec![], HashMap::new()); let mut nl = 0; let mut failed = None; let mut rdev = Vec::<(usize, f64, Geometry)>::new();
    put(e.step()?); let (mut w, mut host): ([Vec<f64>; 3], Vec<f64>) = Default::default(); let mut lists = vec![]; let (mut dev, mut wdev, mut names) = (Vec::<Geometry>::new(), vec![], HashMap::new()); let mut nl = 0; let mut quiet: [Vec<f64>; 2] = Default::default(); let mut failed = None; let mut rdev = Vec::<(usize, f64, Geometry)>::new();
    for (k, x) in xs.iter().enumerate().skip(1) {
        let x = if k > freeze { &xs[freeze] } else { x }; if (every > 0 && k % every == 0) || k == once { e.renew()?; }
        let s0 = e.stats.clone(); RECORD.store(k >= half, Ordering::Relaxed); let t = Instant::now(); let f = match e.forces_at(x) { Ok(f) => f, Err(q) => { RECORD.store(false, Ordering::Relaxed); println!("FAILED at geometry {k}, the numbers below are from the geometries before it: {q}"); failed = Some(q); break; } }; let ms = t.elapsed().as_secs_f64() * 1e3; RECORD.store(false, Ordering::Relaxed); put(f); if tfrom.is_some_and(|t| k >= t) { print!("{}", e.trace(&tgroups)?); } if quality { let new = e.stats.rebuilds > s0.rebuilds; let en = e.energy()?; let q = e.quality()?; println!("(q) {k} {} {:.9} {:.5} {:.4e} {:.4e} {} {:.1e}", new as u8, en / n as f64, q[0], q[1], q[2], q[3], q[4]); if confined { let c = e.confinement()?; println!("(w) {k} {:.4e} {:.4e} {:.6} {:.2e}", c[0], c[1], c[2] / n as f64 * 1e3, c[3]); } } if e.stats.rebuilds > s0.rebuilds { note(k, &mut e)?; } if shape && e.stats.rebuilds > s0.rebuilds { let (s, r) = e.shape(x, before.as_ref())?; print!("    new lists at geometry {k}\n{s}"); before = Some((r, x.clone())); } let s = &e.stats;
        let kind = if s.rebuilds > s0.rebuilds { 2 } else if s.predicted > s0.predicted { 0 } else { 1 }; if kind < 2 && !quality && tfrom.is_none() && (s.buffers, s.kernels, s.syncs) != (s0.buffers, s0.kernels, s0.syncs + 1 + s.gain_checks - s0.gain_checks) { return Err(bad(format!("lmo_bench: geometry {k} without new lists created or synchronized something: before {s0:?}, after {s:?}"))); }
        // before E81: if k >= half { let g = drain(&mut names)?; if kind == 0 { dev.push(g); wdev.push(ms); } else if kind == 2 { rdev.push((k, ms, g)); } } else if k >= warm { w[kind].push(ms); if kind == 0 { host.push(s.ms_launch); nl = s.launches - s0.launches; } else if kind == 2 { lists.push((k, ms, s.ms_supports - s0.ms_supports, s.ms_lists - s0.ms_lists)); println!("    geometry {k}, new lists, parts [ms]: {}", split(&s.parts, &s0.parts, 1.0)); } }
        if k >= half { let g = drain(&mut names)?; if kind == 0 { dev.push(g); wdev.push(ms); } else if kind == 2 { rdev.push((k, ms, g)); } } else if k >= warm { w[kind].push(ms); if kind == 0 { host.push(s.ms_launch); quiet[(s.gain_checks > s0.gain_checks) as usize].push(ms); nl = s.launches - s0.launches; } else if kind == 2 { lists.push((k, ms, s.ms_supports - s0.ms_supports, s.ms_lists - s0.ms_lists)); println!("    geometry {k}, new lists, parts [ms]: {}", split(&s.parts, &s0.parts, 1.0)); } }
    }
    if support == Support::Spheres { println!("(k) spheres: {} rebuilds in all, {} of them for a geometry that had been computed with lists that were too short; moved since the last one: atoms {:.3} Å, centres {:.3} Å at most", e.stats.rebuilds, e.stats.late, e.stats.moved.0, e.stats.moved.1); }
    if cfg_gain > 0.0 { println!("(k) gain outside the supports: {} looks, {} of {} rebuilds because of it, last value {:.2e} eV", e.stats.gain_checks, e.stats.gain_rebuilds, e.stats.rebuilds, e.stats.gain); }
    let [a, m, b] = quart(&w[0]); println!("(b) wall time of forces_at [ms], geometries {warm}..{half}: smooth {m:.3} ({a:.3} - {b:.3}, {} geometries), host until all is launched {:.3}, {nl} launches; jump steps {:.3} ({}); with new lists {:.1} ({})", w[0].len(), quart(&host)[1], quart(&w[1])[1], w[1].len(), quart(&w[2])[1], w[2].len());
    { let q = |v: &[f64]| { let mut v = v.to_vec(); v.sort_by(f64::total_cmp); if v.is_empty() { f64::NAN } else { v[(v.len() - 1) / 10] } }; println!("(b) undisturbed, 10 % quantile of the smooth geometries [ms]: {:.3} without a look at the gain ({}), {:.3} with one ({})", q(&quiet[0]), quiet[0].len(), q(&quiet[1]), quiet[1].len()); }
    for (k, ms, s, l) in &lists { println!("    new lists at geometry {k}: {ms:.1} ms, supports and lists {s:.1}, of it lists {l:.1}"); }
    if evt {
        if dev.is_empty() && failed.is_none() { return Err(bad("lmo_bench: no smooth geometry in the second half of the path, no device times".into())); }
        let med = |f: &dyn Fn(&Geometry) -> f64| quart(&dev.iter().map(f).collect::<Vec<_>>())[1]; let moved = |g: &Geometry| g.0.iter().filter(|e| e.0.starts_with('(')).map(|e| e.1 .1).sum::<f64>(); let (sum, span, tr) = (med(&|g| g.1), med(&|g| g.2), med(&moved)); let kern = med(&|g| g.1 - moved(g));
        if !dev.is_empty() { println!("(c) device, {} smooth geometries: kernels {kern:.3} ms + transfers, copies, fills {tr:.3} ms; first start to last end {span:.3} ms (idle {:.3}); wall of the same geometries {:.3} ms", dev.len(), span - sum, quart(&wdev)[1]);
        // before E81: let mut all: Vec<(String, usize, f64, usize)> = dev[0].0.iter().map(|(k, v)| (k.clone(), v.0, med(&|g| g.0.get(k).map_or(0.0, |q| q.1)), v.2)).collect(); all.sort_by(|a, b| b.2.total_cmp(&a.2)); for (k, c, ms, z) in &all { println!("    {k:22} x{c:<2} {:9.1} us {:5.1} %  {z:10} {}", ms * 1e3, 100.0 * ms / sum, if k.starts_with('(') { "bytes" } else { "work-items" }); }
        let mut all: Vec<(String, usize, f64, usize)> = dev[0].0.iter().map(|(k, v)| (k.clone(), v.0, med(&|g| g.0.get(k).map_or(0.0, |q| q.1)), v.2)).collect(); all.sort_by(|a, b| b.2.total_cmp(&a.2)); for (k, c, ms, z) in &all { println!("    {k:22} x{c:<2} {:9.1} us {:5.1} %  {z:10} {}, least {:.1} us", ms * 1e3, 100.0 * ms / sum, if k.starts_with('(') { "bytes" } else { "work-items" }, 1e3 * dev.iter().filter_map(|g| g.0.get(k)).map(|q| q.1).fold(f64::INFINITY, f64::min)); }
            }
    }
    if let Some((k, ms, g)) = rdev.last() { // device times of a geometry with new lists: everything that a smooth geometry does not launch
        let usual = |n: &String| dev.first().map_or(0, |d| d.0.get(n).map_or(0, |q| q.0)); let mut all: Vec<_> = g.0.iter().filter(|(n, v)| v.0 > usual(n)).collect(); all.sort_by(|a, b| b.1 .1.total_cmp(&a.1 .1));
        println!("(g) device, geometry {k} with new lists: wall {ms:.1} ms, busy {:.1}, first start to last end {:.1}; launches that a smooth geometry does not have, or has less often (count, us in all): {}", g.1, g.2, all.iter().map(|(n, v)| format!("{n} x{} {:.0}", v.0, v.1 * 1e3)).collect::<Vec<_>>().join(", "));
    }
    let c: HashMap<String, usize> = e.counts().into_iter().collect(); println!("    counts: groups {}, blocks of C {}, of H C {}, pairs of groups {} (half of them {}), blocks of H {}, learned pairs {}{}", c["G"], c["Nx"], c["Ny"], c["No"], c["Nu"], c["Nb"], c["Npr"], if matches!(flow, Flow::Terms | Flow::Net) { format!("; {} terms in all lists, order of the outputs made {} times, H C by {}", e.stats.terms, e.stats.orders, if e.stats.h_by_list { "the list" } else { "staged rows" }) } else { String::new() });
    println!("    other compute programs on the GPU: after the path {}", others());
    // (d) memory
    let words = lock(&tap().words).clone(); let mut v: Vec<_> = words.iter().map(|(k, &w)| (k.as_str(), w as f64 * 4.0 / 1048576.0)).collect(); v.sort_by(|a, b| b.1.total_cmp(&a.1)); let tot: f64 = v.iter().map(|e| e.1).sum();
    println!("(d) memory [MB]: host {:.0} now, {:.0} at most ({rss0:.0} before the engine); GPU buffers {tot:.0}, process on the GPU {}; largest (with 25 % reserve): {}", status("VmRSS:")?, status("VmHWM:")?, gpu_memory(), v.iter().take(12).map(|e| format!("{} {:.1}", e.0, e.1)).collect::<Vec<_>>().join(", "));
    let (ixm, bufs) = e.index_memory(); println!("    index={index}: index data of the products over shared atoms {:.2} MB, all buffers of the engine {:.1} MB (each buffer once, with its reserve)", ixm as f64 / 1048576.0, bufs as f64 / 1048576.0);
    let per = |k: &str, q: usize| words.get(k).map_or(f64::NAN, |&w| w as f64 / 1.25 / q as f64); println!("    sizes from the buffers (up to the 25 % reserve, which grows only when needed): groups <= {:.0}, blocks of C <= {:.0}, of H C <= {:.0}, pairs of groups <= {:.0}, blocks of H <= {:.0}, learned pairs <= {:.0}", per("Eg", 4), per("Res", 16), per("SC", 16), per("K", 16), per("H0", 16), per("Gp10", 10));
    if let Some(f) = opt.get("forces") { std::fs::write(f, out)?; } if let Some(f) = opt.get("supports") { std::fs::write(f, sup)?; } if let Some(q) = failed { return Err(q); }
    if num("lab", 0.0)? != 0.0 { print!("{}", e.lab(num("lab_repeats", 30.0)? as usize)?); println!("    other compute programs on the GPU: after the lab {}", others()); }
    // (f) cost of new lists and supports
    let nr = num("renew", 0.0)? as usize; if nr > 0 { let mut v = vec![]; let mut rnw: Vec<Geometry> = vec![]; let mut p0 = e.stats.parts.clone(); for k in 0..=nr { if k == 1 { p0 = e.stats.parts.clone(); } if k > 0 { e.forces_at(&xs[xs.len() - 1])?; } RECORD.store(evt && k > 0, Ordering::Relaxed); let t = Instant::now(); e.renew()?; if k > 0 { v.push(t.elapsed().as_secs_f64() * 1e3); } if RECORD.swap(false, Ordering::Relaxed) { rnw.push(drain(&mut names)?); } }
        if evt { let med = |f: &dyn Fn(&Geometry) -> f64| quart(&rnw.iter().map(f).collect::<Vec<_>>())[0]; let mut all: Vec<(String, usize, f64)> = rnw[0].0.iter().map(|(k, v)| (k.clone(), v.0, med(&|g| g.0.get(k).map_or(0.0, |q| q.1)))).collect(); all.sort_by(|a, b| b.2.total_cmp(&a.2)); println!("(h) device times of these {nr} rebuilds, lower quartile of each (another program may share the GPU): busy {:.3} ms, first start to last end {:.3}; (count, us in all) {}", med(&|g| g.1), med(&|g| g.2), all.iter().map(|(n, c, v)| format!("{n} x{c} {:.0}", v * 1e3)).collect::<Vec<_>>().join(", ")); }
        let [a, m, b] = quart(&v); println!("(f) new lists and supports at the last geometry, {nr} times after a first one [ms]: {m:.1} ({a:.1} - {b:.1}); mean of the parts: {}", split(&e.stats.parts, &p0, nr as f64)); }
    if num("pairs", 0.0)? != 0.0 { if !evt { return Err(bad("lmo_bench: pairs=1 measures device times, it needs RUST_DFTB_PROF=evt".into())); } for (w, name, what) in [(0, "ce_sphere", "centres and radii"), (1, "ce_touch", "boxes meet"), (2, "ce_touch", "boxes meet and spheres touch")] { let mut t = vec![]; let mut n = 0; for _ in 0..20 { RECORD.store(true, Ordering::Relaxed); n = e.touch(w)?; RECORD.store(false, Ordering::Relaxed); t.push(drain(&mut names)?.0.get(name).map_or(f64::NAN, |v| v.1) * 1e3); } let [a, m, b] = quart(&t); println!("(i) search for touching groups alone: {what}: {m:.1} us ({a:.1} - {b:.1}), {n} pairs j >= g"); } }
    if num("spheres", 0.0)? != 0.0 { print!("{}", e.spheres(&xs[xs.len() - 1])?); }
    if num("runs", 0.0)? != 0.0 { print!("{}", e.runs(&xs[xs.len() - 1])?); }
    // (e) sanity
    let big = |f: &[[f64; 3]]| f.iter().map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()).fold(0.0, f64::max); let one = e.forces_at(&xs[xs.len() - 1])?.to_vec(); let diff = |f: &[[f64; 3]]| { let d: Vec<[f64; 3]> = f.iter().zip(&one).map(|(a, b)| std::array::from_fn(|c| a[c] - b[c])).collect(); ((d.iter().flatten().map(|v| v * v).sum::<f64>() / n as f64).sqrt(), big(&d)) }; let net: [f64; 3] = std::array::from_fn(|c| one.iter().map(|v| v[c]).sum());
    print!("(e) last geometry once more: largest force {:.4} eV/Å, rms {:.4}, sum of all forces {:.1e} eV/Å;", big(&one), (one.iter().flatten().map(|v| v * v).sum::<f64>() / n as f64).sqrt(), big(&[net])); let extra = num("extra", 6.0)? as usize;
    for k in 1..=extra { let f = e.step()?; if k == 1 || k == extra { let (r, m) = diff(f); print!(" after {k} more electronic steps largest {:.4}, change of the forces rms {r:.4}, at most {m:.4};", big(f)); } } println!(" charge factor {:.2}", e.charge_factor());
    if num("energy", 1.0)? != 0.0 { println!("    energy {:.6} eV per atom", e.energy()? / n as f64); }
    Ok(())
}
