// Small geometry step (0.01 Å per atom, as in a relaxation): MODE "export" writes the matrices, "check" tests the orbitals of sparse_step.py.
let OUT = "debug/omm_local/npy/";
build_armchair("ribbon6_400s", 102, 3, 1.42);  substitute_ch_by_n("ribbon6_400s", 7);
load_xyz("GC_stack14s", "debug/omm_local/GC_stack14.xyz");
for name in ["ribbon6_400s", "GC_stack14s"] {
    omm_new(name, name, SK_DIR);
    if MODE == "export" { omm_local_export(name, OUT + name, 2, 0.006, true); } else { omm_local_check(name, "debug/omm_local/check/" + name); }
}
