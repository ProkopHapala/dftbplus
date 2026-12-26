//! lmo_relax — relaxation of a neutral closed-shell molecule of H, C, N, O with one learned electronic step per geometry (methods/sparse/lmo_engine.rs), started from Lewis orbitals.
//!
//! lmo_relax <in.xyz> <lmo_params.bin> <directory of mio-1-1> [out=relaxed.xyz] [ftol=0.03] [steps=500] [step=0.1] [refine=4]
//! `refine`: further electronic steps at the last geometry; they show how good the one-step forces were. Parameters: scripts/LBO_ML/export_lmo.py params

use rust_dftb::core::error::{DftbError, Result};
use rust_dftb::core::lbfgs::{largest, Lbfgs};
use rust_dftb::io::parse_xyz;
use rust_dftb::methods::sparse::lmo_engine::{LmoConfig, LmoEngine, LmoParams};
use rust_dftb::qmqm::gpu_runtime::GpuRuntime;
use std::{collections::HashMap, fmt::Write, time::Instant};

fn main() -> Result<()> {
    env_logger::init(); let bad = |m: String| DftbError::InvalidInput(m); let (pos, opt): (Vec<String>, Vec<String>) = std::env::args().skip(1).partition(|a| !a.contains('=')); if pos.len() != 3 { return Err(bad("usage: lmo_relax <in.xyz> <lmo_params.bin> <directory of mio-1-1> [out=relaxed.xyz] [ftol=0.03] [steps=500] [step=0.1] [refine=4]".into())); }
    let opt: HashMap<&str, &str> = opt.iter().filter_map(|a| a.split_once('=')).collect(); if let Some(k) = opt.keys().find(|k| !["out", "ftol", "steps", "step", "refine"].contains(k)) { return Err(bad(format!("unknown option {k}"))); }
    let num = |k: &str, d: f64| opt.get(k).map_or(Ok(d), |v| v.parse::<f64>().map_err(|e| bad(format!("{k}={v}: {e}")))); let (ftol, nmax, step, refine) = (num("ftol", 0.03)?, num("steps", 500.0)? as usize, num("step", 0.1)?, num("refine", 4.0)? as usize);
    let mol = parse_xyz(&pos[0])?; let n = mol.species.len(); let mut x = mol.coords.clone(); let t = Instant::now(); let mut e = LmoEngine::new(GpuRuntime::new()?, &LmoParams::load(&pos[1])?, &pos[2], &mol.species, &x, LmoConfig::default())?;
    println!("{}: {n} atoms, engine {:.2} s, of it cold start {:.0} ms in {} steps (residual {:.3} eV)", pos[0], t.elapsed().as_secs_f64(), e.stats.cold_ms, e.stats.cold_steps, e.stats.residual);
    let mut f = e.step()?.to_vec(); println!("start: energy {:.4} eV, largest force {:.3} eV/Å", e.energy()?, largest(&f)); let mut o = Lbfgs::new(n, 70.0, step, 30); let t = Instant::now(); let mut k = 0;
    while largest(&f) >= ftol && k < nmax { o.next(&mut x, &f); f.copy_from_slice(e.forces_at(&x)?); k += 1; if k % 25 == 0 { println!("{k:5}  largest force {:.4} eV/Å", largest(&f)); } }
    let ms = t.elapsed().as_secs_f64() * 1e3; let (one, moved) = (largest(&f), x.iter().zip(&mol.coords).map(|(a, b)| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>()).fold(0.0, f64::max).sqrt());
    println!("{} after {k} geometries, {ms:.0} ms ({:.2} ms each), largest displacement {moved:.2} Å, {} new lists", if one < ftol { "converged" } else { "NOT converged" }, ms / k.max(1) as f64, e.stats.rebuilds);
    for _ in 0..refine { f.copy_from_slice(e.step()?); } println!("energy {:.4} eV; largest force {one:.4} eV/Å with one electronic step, {:.4} after {refine} more at the same geometry", e.energy()?, largest(&f));
    let mut s = format!("{n}\nenergy {:.6} eV, largest force {:.4} eV/Å\n", e.energy()?, largest(&f)); for (a, p) in mol.species.iter().zip(&x) { writeln!(s, "{a} {:.6} {:.6} {:.6}", p[0], p[1], p[2]).map_err(|e| bad(e.to_string()))?; } let out = opt.get("out").copied().unwrap_or("relaxed.xyz"); std::fs::write(out, s)?; println!("{out}"); Ok(())
}
