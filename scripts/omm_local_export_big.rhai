// Larger systems for the timing of the sparse step (scripts/LBO_ML/sparse_step.py). First run scripts/LBO_ML/make_big.py.
let OUT = "debug/omm_local/npy/";
build_armchair("ribbon6_187", 48, 3, 1.42);    substitute_ch_by_n("ribbon6_187", 7);
build_armchair("ribbon6_400", 102, 3, 1.42);   substitute_ch_by_n("ribbon6_400", 7);
build_armchair("ribbon6_800", 204, 3, 1.42);   substitute_ch_by_n("ribbon6_800", 7);
load_xyz("bent8_N", "debug/omm_local/bent8_N.xyz");
load_xyz("GC_stack7", "debug/omm_local/GC_stack7.xyz");
load_xyz("GC_stack14", "debug/omm_local/GC_stack14.xyz");
load_xyz("GC_stack28", "debug/omm_local/GC_stack28.xyz");
for name in ["ribbon6_187", "bent8_N", "GC_stack7", "ribbon6_400", "GC_stack14", "ribbon6_800", "GC_stack28"] {
    omm_new(name, name, SK_DIR);
    omm_local_export(name, OUT + name, 2, 0.03, true);
}
