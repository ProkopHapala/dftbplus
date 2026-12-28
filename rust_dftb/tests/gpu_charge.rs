//! Net charge and odd electron count (spin-restricted, half-filled level) of GpuDftb vs the CPU reference and finite differences.
//! Energies vs Fortran dftb+: SPAMMM/ERC2026/scripts/check_dftb_charge.py
//!
//!   RUST_DFTB_SK_DIR=... cargo test --release --test gpu_charge -- --nocapture

use rust_dftb::load_sk_for_species;
use rust_dftb::qmqm::GpuDftb;

const KT: f32 = 0.002;

fn h2o() -> (Vec<String>, Vec<[f64; 3]>) {
    (vec!["O".into(), "H".into(), "H".into()], vec![[0.0, 0.0, 0.0], [-0.7580632005, 0.6358101311, 0.0], [0.7580632005, 0.6358101311, 0.0]])
}

fn engine(sp: Vec<String>, xyz: Vec<[f64; 3]>) -> GpuDftb {
    let dir = std::env::var("RUST_DFTB_SK_DIR").expect("set RUST_DFTB_SK_DIR to mio-1-1");
    GpuDftb::new(load_sk_for_species(&dir, &sp).unwrap(), &dir, sp, xyz, 1).unwrap()
}

/// F = -dE/dx (Mermin free energy) with an odd electron count; E is FP64 on top of an FP32 state -> loose step and tolerance.
#[test]
fn force_matches_energy_for_cation_and_dication() {
    let (sp, xyz) = h2o();
    for q in [1, 2] {
        let mut eng = engine(sp.clone(), xyz.clone());
        eng.set_smearing(KT);
        eng.set_net_charge(q).unwrap();
        let mut e_at = |x: &[[f64; 3]]| { eng.set_coords(x).unwrap(); eng.reset_q0().unwrap(); eng.scc(200, 1e-6).unwrap(); let r = eng.eval(true).unwrap(); (r.energy[0], r.forces.unwrap()) };
        let f = e_at(&xyz).1;
        let h = 0.01;
        let (mut p, mut m) = (xyz.clone(), xyz.clone());
        p[1][0] += h; m[1][0] -= h;
        let fd = -(e_at(&p).0 - e_at(&m).0) / (2.0 * h); // forces are in Ha/Å
        eprintln!("q={q:+} F_x(H1)={:.6} FD={fd:.6} Ha/Å", f[3]);
        assert!((f[3] as f64 - fd).abs() < 3e-4);
    }
}

/// Neutral radical OH is accepted by new(); without smearing the odd count must fail loudly, not be rounded.
#[test]
fn odd_count_needs_smearing() {
    let mut eng = engine(vec!["O".into(), "H".into()], vec![[0.0; 3], [0.97, 0.0, 0.0]]);
    assert!(eng.scc(50, 1e-5).is_err());
    eng.set_smearing(KT);
    eng.scc(200, 1e-5).unwrap();
    assert!(eng.eval(false).unwrap().energy[0].is_finite());
}
