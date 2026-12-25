// Base geometry (g0 only) of one small molecule for the training set; the caller puts `let NAME = "...";` in front
load_xyz(NAME, "data/xyz/" + NAME + ".xyz"); omm_new(NAME, NAME, SK_DIR); omm_local_export(NAME, "debug/omm_local/npy/" + NAME, 1, 0.0, true);
