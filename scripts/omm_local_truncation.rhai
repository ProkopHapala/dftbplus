// How far must localized occupied orbitals reach? GPU f32 OMM with a support mask, errors against the full solve.
// Radii in Å from the home atoms of each orbital, -1 = unconfined. First only sigma + lone pairs are cut, then only pi, then other rules.
// Usage: dftb_engine --script scripts/omm_local_truncation.rhai --sk-dir <slakos>/mio/mio-1-1   (about a minute in all)
let rules = ["radii 3 -1", "radii 4 -1", "radii 5 -1", "radii 6 -1", "radii -1 4", "radii -1 8", "radii -1 12", "radii -1 16", "energy 3 12", "weight 1e-4"];

build_polyacetylene("polyacetylene_N", 48);  substitute_ch_by_n("polyacetylene_N", 6);
build_polyyne("polyyne_N", 40);              substitute_ch_by_n("polyyne_N", 1);
build_armchair("ribbon6_N", 48, 3, 1.42);    substitute_ch_by_n("ribbon6_N", 7);
build_armchair("ribbon8_N", 32, 4, 1.42);    substitute_ch_by_n("ribbon8_N", 7);
load_xyz("helicene", "data/xyz/DiTriptyceno_helicene_3a.xyz");
for name in ["polyacetylene_N", "polyyne_N", "ribbon6_N", "ribbon8_N", "helicene"] {
    omm_new(name, name, SK_DIR);
    if omm_local_reference(name) > 0.0 { for r in rules { omm_local_test(name, r); } }
}
