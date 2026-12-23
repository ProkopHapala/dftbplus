// End-to-end Matrix-Free GPU OMM + Full-SCC Schur-Complement Resolvent demo.
// Runs: Crystal generation -> OMM Central SCC -> OMM FIRE Relaxation ->
//       Full-SCC Resolvent Vibrational Spectrum -> NVE Velocity-Verlet MD.
//
// Case 2 (279 atoms) keeps the GPU busy for a while: do not run it while others are using the GPU.
//
// Usage (NVIDIA GPU):
//   OCL_DEFAULT_PLATFORM_IDX=1 cargo run --manifest-path rust_dftb/Cargo.toml --release \
//     --bin dftb_engine -- --script scripts/omm_resolvent_demo.rhai \
//     --sk-dir /home/prokophapala/SIMULATIONS/dftbplus/slakos/pbc/pbc-0-3

print("=== [Case 1] 71-atom Si Nanocrystal (Si35H36, R=6.2 A) ===");
let n1 = build_diamond_sphere("si71", "Si", 5.431, 6.2, true, 1.48);
print(`Built si71: ${n1} atoms`);
omm_new("si71", "si71", SK_DIR);
omm_scc("si71");
omm_relax_fire("si71", 60, 5e-4);
omm_vibrations("si71", 12, 1e-4, "");
omm_vibrations_dense("si71", 0.0, "");                 // f64 CPU reference, same Hessian
omm_vibrations_smeared("si71", 12, 0.005, 1e-4, "");   // central state: smeared f64 SCC
omm_md_nve("si71", 30, 0.5, 300.0);

print("\n=== [Case 2] 279-atom Si Nanocrystal (R=9.5 A, 768 orbitals, 837 Hessian cols) ===");
let n2 = build_diamond_sphere("si279", "Si", 5.431, 9.5, true, 1.48);
print(`Built si279: ${n2} atoms`);
omm_new("si279", "si279", SK_DIR);
omm_scc("si279");
omm_relax_fire("si279", 80, 5e-4);                     // an unrelaxed crystal cut gives imaginary modes
omm_vibrations("si279", 12, 1e-4, "");
omm_vibrations_dense("si279", 0.0, "");
