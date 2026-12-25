// Real DFTB matrices for the Python prototypes in scripts/LBO_ML (learned operator, supports, sparse kernels).
// Usage: dftb_engine --script scripts/omm_local_export.rhai --sk-dir <slakos>/mio/mio-1-1
let OUT = "debug/omm_local/npy/";
build_polyacetylene("polyacetylene_N", 24);  substitute_ch_by_n("polyacetylene_N", 6);
build_polyyne("polyyne_N", 20);              substitute_ch_by_n("polyyne_N", 1);
build_armchair("ribbon6_N", 24, 3, 1.42);    substitute_ch_by_n("ribbon6_N", 7);
build_armchair("ribbon8_N", 32, 4, 1.42);    substitute_ch_by_n("ribbon8_N", 7);
load_xyz("helicene", "data/xyz/DiTriptyceno_helicene_3a.xyz");
load_xyz("PTCDA", "data/xyz/PTCDA.xyz");
load_xyz("guanine-cytosine", "data/xyz/guanine-cytosine.xyz");
load_xyz("diamin_diether", "data/xyz/diamin_and_diether_C10.xyz");
load_xyz("dicarboxylic", "data/xyz/hexan-dicarboxylic.xyz");
load_xyz("pentacene", "data/xyz/pentacene.xyz");
for name in ["polyacetylene_N", "polyyne_N", "ribbon6_N", "ribbon8_N", "helicene", "PTCDA", "guanine-cytosine", "diamin_diether", "dicarboxylic", "pentacene"] {
    omm_new(name, name, SK_DIR);
    omm_local_export(name, OUT + name, 4, 0.03, true);
}
