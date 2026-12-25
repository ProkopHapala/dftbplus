// Independent check of the sparse step: orbitals from scripts/LBO_ML/sparse_step.py <system>, energy and forces by the dense engine.
build_armchair("ribbon6_187", 48, 3, 1.42);    substitute_ch_by_n("ribbon6_187", 7);
build_armchair("ribbon6_400", 102, 3, 1.42);   substitute_ch_by_n("ribbon6_400", 7);
load_xyz("bent8_N", "debug/omm_local/bent8_N.xyz");
load_xyz("GC_stack7", "debug/omm_local/GC_stack7.xyz");
load_xyz("GC_stack14", "debug/omm_local/GC_stack14.xyz");
for name in ["ribbon6_187", "bent8_N", "GC_stack7", "ribbon6_400", "GC_stack14"] { omm_new(name, name, SK_DIR); for tag in ["", "_1e-5"] { omm_local_check(name, "debug/omm_local/check/" + name + tag); } }
