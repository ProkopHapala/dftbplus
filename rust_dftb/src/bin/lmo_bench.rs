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
//! `rebuild` = gpu (default, all pairs of atoms and dense bit tables) | gpu_cells (searches through cells, unfinished) | host: where the flows terms and net make the lists of a rebuild on the path; `rebuild_stats=1`: cause of every rebuild and what it changed; `check=1`: every rebuild on the GPU is compared with a full one on the host, number by number. Both are slow: not for timing. (g) device time of the launches of the last geometry with new lists, with (c).
//!
//! Two things the engine does not offer are taken from outside, without touching it: buffer names and setup marks come from its log lines, and events of its launches from a wrapper of the OpenCL enqueue functions (this program defines them, the linker prefers them, they call the library).

use rust_dftb::core::error::{DftbError, Result};
use rust_dftb::io::parse_xyz;
use rust_dftb::methods::sparse::lmo_engine::{Flow, LmoConfig, LmoEngine, LmoParams};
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
    let opt: HashMap<&str, &str> = opt.iter().filter_map(|a| a.split_once('=')).collect(); if let Some(k) = opt.keys().find(|k| !["frames", "warm", "step", "seed", "extra", "energy", "threads", "grow", "cold", "forces", "path", "flow", "lists", "renew", "supports", "save", "start", "rebuild_stats", "rebuild", "check"].contains(k)) { return Err(bad(format!("unknown option {k}"))); }
    let num = |k: &str, d: f64| opt.get(k).map_or(Ok(d), |v| v.parse::<f64>().map_err(|e| bad(format!("{k}={v}: {e}")))); let mut cfg = LmoConfig { threads: num("threads", 2.0)? as usize, ..Default::default() }; cfg.steps.1 = num("cold", cfg.steps.1 as f64)? as usize;
    if let Some(g) = opt.get("grow") { cfg.grow = g.split(',').map(|v| v.parse().map_err(|e| bad(format!("grow={g}: {e}")))).collect::<Result<_>>()?; }
    cfg.flow = match opt.get("flow").copied().unwrap_or("old") { "old" => Flow::Old, "aligned" => Flow::Aligned, "terms" => Flow::Terms, "net" => Flow::Net, f => return Err(bad(format!("flow={f}: old, aligned, terms or net"))) }; (cfg.save, cfg.start) = (opt.get("save").map(|f| f.to_string()), opt.get("start").map(|f| f.to_string())); cfg.host_lists = match opt.get("lists").copied().unwrap_or("gpu") { "gpu" => false, "host" => true, f => return Err(bad(format!("lists={f}: gpu or host"))) }; let flow = cfg.flow; cfg.rebuild_stats = num("rebuild_stats", 0.0)? != 0.0; cfg.check_lists = num("check", 0.0)? != 0.0; (cfg.host_rebuild, cfg.cell_rebuild) = match opt.get("rebuild").copied().unwrap_or("gpu") { "gpu" => (false, false), "gpu_cells" => (false, true), "host" => (true, false), f => return Err(bad(format!("rebuild={f}: gpu, gpu_cells or host"))) };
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

    let split = |a: &[(&'static str, f64)], b: &[(&'static str, f64)], k: f64| { let mut v: Vec<String> = a.iter().map(|p| (p.0, (p.1 - b.iter().find(|q| q.0 == p.0).map_or(0.0, |q| q.1)) / k)).filter(|p| p.1 > 0.0).map(|p| format!("{} {:.1}", p.0, p.1)).collect(); let t: f64 = a.iter().map(|p| p.1).sum::<f64>() - b.iter().map(|p| p.1).sum::<f64>(); v.push(format!("sum {:.1}", t / k)); v.join(", ") };
    println!("    supports in the whole setup, parts [ms]: {}", split(&e.stats.parts, &[], 1.0));
    let mut sup = String::new(); let keep_sup = opt.contains_key("supports"); let mut note = |k: usize, e: &mut LmoEngine| -> Result<()> { if keep_sup { let r = e.supports()?; for g in 0..r.n() { let _ = writeln!(sup, "{k} {g} {:?}", r.row(g)); } } Ok(()) }; note(0, &mut e)?;
    let tl = Instant::now(); let nlw =lewis_orbitals(&sp, &xs[0])?.len(); println!("    a second call of the Lewis orbitals alone: {:.3} s for {nlw} orbitals (part of the cold start)", tl.elapsed().as_secs_f64());

    // (b), (c) path
    println!("    other compute programs on the GPU: before the path {}", others()); let half = if evt { warm + (xs.len() - warm).div_ceil(2) } else { xs.len() }; let mut out = String::new(); let keep = opt.contains_key("forces"); let mut put = |f: &[[f64; 3]]| if keep { for v in f { let _ = writeln!(out, "{:.9e} {:.9e} {:.9e}", v[0], v[1], v[2]); } }; // writing to a String cannot fail
    put(e.step()?); let (mut w, mut host): ([Vec<f64>; 3], Vec<f64>) = Default::default(); let mut lists = vec![]; let (mut dev, mut wdev, mut names) = (Vec::<Geometry>::new(), vec![], HashMap::new()); let mut nl = 0; let mut failed = None; let mut rdev = Vec::<(usize, f64, Geometry)>::new();
    for (k, x) in xs.iter().enumerate().skip(1) {
        let s0 = e.stats.clone(); RECORD.store(k >= half, Ordering::Relaxed); let t = Instant::now(); let f = match e.forces_at(x) { Ok(f) => f, Err(q) => { RECORD.store(false, Ordering::Relaxed); println!("FAILED at geometry {k}, the numbers below are from the geometries before it: {q}"); failed = Some(q); break; } }; let ms = t.elapsed().as_secs_f64() * 1e3; RECORD.store(false, Ordering::Relaxed); put(f); if e.stats.rebuilds > s0.rebuilds { note(k, &mut e)?; } let s = &e.stats;
        let kind = if s.rebuilds > s0.rebuilds { 2 } else if s.predicted > s0.predicted { 0 } else { 1 }; if kind < 2 && (s.buffers, s.kernels, s.syncs) != (s0.buffers, s0.kernels, s0.syncs + 1) { return Err(bad(format!("lmo_bench: geometry {k} without new lists created or synchronized something: before {s0:?}, after {s:?}"))); }
        if k >= half { let g = drain(&mut names)?; if kind == 0 { dev.push(g); wdev.push(ms); } else if kind == 2 { rdev.push((k, ms, g)); } } else if k >= warm { w[kind].push(ms); if kind == 0 { host.push(s.ms_launch); nl = s.launches - s0.launches; } else if kind == 2 { lists.push((k, ms, s.ms_supports - s0.ms_supports, s.ms_lists - s0.ms_lists)); println!("    geometry {k}, new lists, parts [ms]: {}", split(&s.parts, &s0.parts, 1.0)); } }
    }
    let [a, m, b] = quart(&w[0]); println!("(b) wall time of forces_at [ms], geometries {warm}..{half}: smooth {m:.3} ({a:.3} - {b:.3}, {} geometries), host until all is launched {:.3}, {nl} launches; jump steps {:.3} ({}); with new lists {:.1} ({})", w[0].len(), quart(&host)[1], quart(&w[1])[1], w[1].len(), quart(&w[2])[1], w[2].len());
    for (k, ms, s, l) in &lists { println!("    new lists at geometry {k}: {ms:.1} ms, supports and lists {s:.1}, of it lists {l:.1}"); }
    if evt {
        if dev.is_empty() && failed.is_none() { return Err(bad("lmo_bench: no smooth geometry in the second half of the path, no device times".into())); }
        let med = |f: &dyn Fn(&Geometry) -> f64| quart(&dev.iter().map(f).collect::<Vec<_>>())[1]; let moved = |g: &Geometry| g.0.iter().filter(|e| e.0.starts_with('(')).map(|e| e.1 .1).sum::<f64>(); let (sum, span, tr) = (med(&|g| g.1), med(&|g| g.2), med(&moved)); let kern = med(&|g| g.1 - moved(g));
        if !dev.is_empty() { println!("(c) device, {} smooth geometries: kernels {kern:.3} ms + transfers, copies, fills {tr:.3} ms; first start to last end {span:.3} ms (idle {:.3}); wall of the same geometries {:.3} ms", dev.len(), span - sum, quart(&wdev)[1]);
        let mut all: Vec<(String, usize, f64, usize)> = dev[0].0.iter().map(|(k, v)| (k.clone(), v.0, med(&|g| g.0.get(k).map_or(0.0, |q| q.1)), v.2)).collect(); all.sort_by(|a, b| b.2.total_cmp(&a.2)); for (k, c, ms, z) in &all { println!("    {k:22} x{c:<2} {:9.1} us {:5.1} %  {z:10} {}", ms * 1e3, 100.0 * ms / sum, if k.starts_with('(') { "bytes" } else { "work-items" }); }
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
    let per = |k: &str, q: usize| words.get(k).map_or(f64::NAN, |&w| w as f64 / 1.25 / q as f64); println!("    sizes from the buffers (up to the 25 % reserve, which grows only when needed): groups <= {:.0}, blocks of C <= {:.0}, of H C <= {:.0}, pairs of groups <= {:.0}, blocks of H <= {:.0}, learned pairs <= {:.0}", per("Eg", 4), per("Res", 16), per("SC", 16), per("K", 16), per("H0", 16), per("Gp10", 10));
    if let Some(f) = opt.get("forces") { std::fs::write(f, out)?; } if let Some(f) = opt.get("supports") { std::fs::write(f, sup)?; } if let Some(q) = failed { return Err(q); }
    // (f) cost of new lists and supports
    let nr = num("renew", 0.0)? as usize; if nr > 0 { let mut v = vec![]; let mut p0 = e.stats.parts.clone(); for k in 0..=nr { if k == 1 { p0 = e.stats.parts.clone(); } if k > 0 { e.forces_at(&xs[xs.len() - 1])?; } let t = Instant::now(); e.renew()?; if k > 0 { v.push(t.elapsed().as_secs_f64() * 1e3); } } let [a, m, b] = quart(&v); println!("(f) new lists and supports at the last geometry, {nr} times after a first one [ms]: {m:.1} ({a:.1} - {b:.1}); mean of the parts: {}", split(&e.stats.parts, &p0, nr as f64)); }
    // (e) sanity
    let big = |f: &[[f64; 3]]| f.iter().map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()).fold(0.0, f64::max); let one = e.forces_at(&xs[xs.len() - 1])?.to_vec(); let diff = |f: &[[f64; 3]]| { let d: Vec<[f64; 3]> = f.iter().zip(&one).map(|(a, b)| std::array::from_fn(|c| a[c] - b[c])).collect(); ((d.iter().flatten().map(|v| v * v).sum::<f64>() / n as f64).sqrt(), big(&d)) }; let net: [f64; 3] = std::array::from_fn(|c| one.iter().map(|v| v[c]).sum());
    print!("(e) last geometry once more: largest force {:.4} eV/Å, rms {:.4}, sum of all forces {:.1e} eV/Å;", big(&one), (one.iter().flatten().map(|v| v * v).sum::<f64>() / n as f64).sqrt(), big(&[net])); let extra = num("extra", 6.0)? as usize;
    for k in 1..=extra { let f = e.step()?; if k == 1 || k == extra { let (r, m) = diff(f); print!(" after {k} more electronic steps largest {:.4}, change of the forces rms {r:.4}, at most {m:.4};", big(f)); } } println!(" charge factor {:.2}", e.charge_factor());
    if num("energy", 1.0)? != 0.0 { println!("    energy {:.6} eV per atom", e.energy()? / n as f64); }
    Ok(())
}
