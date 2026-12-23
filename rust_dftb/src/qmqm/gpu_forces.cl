//! gpu_forces.cl — GPU analytic force kernel (Phase 4)
//!
//! Computes DFTB non-SCC electronic force contributions from pair blocks:
//!   F_i[a] += 2 * ANG2BOHR * Σ_{μ∈i,ν∈j} (DM[μ,ν]·dH[μ,ν]/dR_a - EDM[μ,ν]·dS[μ,ν]/dR_a)
//!   F_j[a] -= same
//!
//! Derivatives are fully analytic:
//!   - Radial: analytic B-spline derivative (cubic_weights_d1)
//!   - Angular: chain rule through direction cosines
//!
//!   dH/dR_a = dH/dr · u_a + dH/dl · dl/dR_a + dH/dm · dm/dR_a + dH/dn · dn/dR_a
//!
//! where u = (l,m,n) = R_vec/R, and:
//!   dl/dR_x = (1-l²)/R,  dl/dR_y = -l·m/R,  dl/dR_z = -l·n/R
//!   dm/dR_x = -m·l/R,   dm/dR_y = (1-m²)/R, dm/dR_z = -m·n/R
//!   dn/dR_x = -n·l/R,   dn/dR_y = -n·m/R,   dn/dR_z = (1-n²)/R
//!
//! Block types (same as assemble_pairs):
//!   0 = 1×1 (s-s), 1 = 1×4 (s-p), 2 = 4×4 (p-p)

#define ANG2BOHR_F 1.889726133f
#define SK_GRID_MAX 512
#define N_SK_COLS 5
#define GPU_FORCE_DEBUG 0

// ─── Data structures (must match gpu_prep.rs GpuPairEntry / GpuFragment) ─
typedef struct {
    uint   replica;   // which fragment/replica
    ushort atom_i;    // atom index i   (local to fragment)
    ushort atom_j;    // atom index j   (local to fragment)
    ushort orb_i;     // orbital offset of atom i (local)
    ushort orb_j;     // orbital offset of atom j (local)
    float  r;         // distance (Bohr)
    float  l, m, n;   // direction cosines
} PairEntry;

typedef struct {
    int n_atoms;
    int n_orbs;
    int atom_off;
    int H_base;
} Fragment;

// ─── B-spline weights (from dftb_hamiltonian.cl) ───────────────────────
inline float4 cubic_weights(float t) {
    float omt = 1.0f - t;
    return (float4)(
        omt * omt * omt * 0.16666667f,
        (3.0f * t * t * t - 6.0f * t * t + 4.0f) * 0.16666667f,
        (-3.0f * t * t * t + 3.0f * t * t + 3.0f * t + 1.0f) * 0.16666667f,
        t * t * t * 0.16666667f
    );
}

inline float4 cubic_weights_d1(float t) {
    float u = 1.0f - t;
    return (float4)(
        -0.5f * u * u,
         1.5f * t * t - 2.0f * t,
        -1.5f * t * t + t + 0.5f,
         0.5f * t * t
    );
}

// Compute base index, value weights, and derivative weights.
// Returns base = i-1 for 4-point stencil. Outputs w (value) and wd (derivative).
inline int interp_params(float r, float dr, int n_grid, float4* w, float4* wd) {
    float u = r / dr;
    int i = (int)u;
    i = clamp(i, 1, n_grid - 3);
    float t = u - (float)i;
    *w  = cubic_weights(t);
    *wd = cubic_weights_d1(t);
    return i - 1;
}

inline float interp_sk_1(__local const float* tab, int base, float4 w) {
    return tab[base] * w.x + tab[base + 1] * w.y + tab[base + 2] * w.z + tab[base + 3] * w.w;
}

// 2-channel (1x4: ss, sp), interleaved with stride 2. vload2 avoids relying
// on stronger float2 pointer alignment for a float-declared local array.
inline float2 interp_sk_2(__local const float* tab, int base, float4 w) {
    float2 v0 = vload2(0, tab + 2 * base);
    float2 v1 = vload2(0, tab + 2 * (base + 1));
    float2 v2 = vload2(0, tab + 2 * (base + 2));
    float2 v3 = vload2(0, tab + 2 * (base + 3));
    return v0 * w.x + v1 * w.y + v2 * w.z + v3 * w.w;
}

// 5-channel: (ss, sp, pp_sig, pp_pi, ps) — interleaved with stride 5
inline float4 interp_sk_5(__local const float* tab, int base, float4 w, float* ps_out) {
    float4 r = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    float ps = 0.0f;
    for (int j = 0; j < 4; j++) {
        int off = (base + j) * 5;
        float wt;
        if (j == 0) wt = w.x;
        else if (j == 1) wt = w.y;
        else if (j == 2) wt = w.z;
        else wt = w.w;
        r.s0 += tab[off    ] * wt;  // ss
        r.s1 += tab[off + 1] * wt;  // sp
        r.s2 += tab[off + 2] * wt;  // pp_sig
        r.s3 += tab[off + 3] * wt;  // pp_pi
        ps   += tab[off + 4] * wt;  // ps
    }
    *ps_out = ps;
    return r;
}

// Derivative versions: compute d(val)/dr using derivative weights wd.
// For interleaved layout, access tab[(base+j)*stride + channel] * wd[j].

inline float interp_sk_1_d(__local const float* tab, int base, float4 wd) {
    return tab[base] * wd.x + tab[base + 1] * wd.y + tab[base + 2] * wd.z + tab[base + 3] * wd.w;
}

inline float2 interp_sk_2_d(__local const float* tab, int base, float4 wd) {
    float2 v0 = vload2(0, tab + 2 * base);
    float2 v1 = vload2(0, tab + 2 * (base + 1));
    float2 v2 = vload2(0, tab + 2 * (base + 2));
    float2 v3 = vload2(0, tab + 2 * (base + 3));
    return v0 * wd.x + v1 * wd.y + v2 * wd.z + v3 * wd.w;
}

inline float4 interp_sk_5_d(__local const float* tab, int base, float4 wd, float* ps_out) {
    float4 r = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    float ps = 0.0f;
    for (int j = 0; j < 4; j++) {
        int off = (base + j) * 5;
        float wt;
        if (j == 0) wt = wd.x;
        else if (j == 1) wt = wd.y;
        else if (j == 2) wt = wd.z;
        else wt = wd.w;
        r.s0 += tab[off    ] * wt;
        r.s1 += tab[off + 1] * wt;
        r.s2 += tab[off + 2] * wt;
        r.s3 += tab[off + 3] * wt;
        ps   += tab[off + 4] * wt;
    }
    *ps_out = ps;
    return r;
}

// ─── Direction cosine derivatives ──────────────────────────────────────
inline void dc_derivs(float l, float m, float n, float r,
                       float* dl_dx, float* dl_dy, float* dl_dz,
                       float* dm_dx, float* dm_dy, float* dm_dz,
                       float* dn_dx, float* dn_dy, float* dn_dz) {
    float inv_r = (r > 1e-12f) ? 1.0f / r : 0.0f;
    *dl_dx = (1.0f - l*l) * inv_r;  *dl_dy = -l*m * inv_r;  *dl_dz = -l*n * inv_r;
    *dm_dx = -m*l * inv_r;          *dm_dy = (1.0f - m*m) * inv_r;  *dm_dz = -m*n * inv_r;
    *dn_dx = -n*l * inv_r;          *dn_dy = -n*m * inv_r;          *dn_dz = (1.0f - n*n) * inv_r;
}

// ─── Block rotation with derivatives ───────────────────────────────────

// 1×1 (s-s): H = sk, dH/dR_a = dsk/dr * u_a
inline void block_1x1_with_derivs(
    float sk, float dsk_dr,
    float l, float m, float n, float r,
    float* h, float* dh_dx, float* dh_dy, float* dh_dz
) {
    *h = sk;
    *dh_dx = dsk_dr * l;
    *dh_dy = dsk_dr * m;
    *dh_dz = dsk_dr * n;
}

// 1×4 (s-p): blk = (ss, sp*m, sp*n, sp*l)
inline void block_1x4_with_derivs(
    float2 sk, float2 dsk_dr,
    float l, float m, float n, float r,
    float4* blk, float4* dx, float4* dy, float4* dz
) {
    float ss = sk.x, sp = sk.y;
    float dss = dsk_dr.x, dsp = dsk_dr.y;
    *blk = (float4)(ss, sp*m, sp*n, sp*l);

    float dl_dx, dl_dy, dl_dz, dm_dx, dm_dy, dm_dz, dn_dx, dn_dy, dn_dz;
    dc_derivs(l, m, n, r, &dl_dx, &dl_dy, &dl_dz, &dm_dx, &dm_dy, &dm_dz, &dn_dx, &dn_dy, &dn_dz);

    (*dx).x = dss * l;
    (*dx).y = dsp * m * l + sp * dm_dx;
    (*dx).z = dsp * n * l + sp * dn_dx;
    (*dx).w = dsp * l * l + sp * dl_dx;

    (*dy).x = dss * m;
    (*dy).y = dsp * m * m + sp * dm_dy;
    (*dy).z = dsp * n * m + sp * dn_dy;
    (*dy).w = dsp * l * m + sp * dl_dy;

    (*dz).x = dss * n;
    (*dz).y = dsp * m * n + sp * dm_dz;
    (*dz).z = dsp * n * n + sp * dn_dz;
    (*dz).w = dsp * l * n + sp * dl_dz;
}

// 4×4 (p-p): blk[4] as float4[4], rows = atom j (s,py,pz,px), cols = atom i
// sk = (ss, sp, pp_sig, pp_pi), ps = separate s-p integral
// Orbital ordering: s, py, pz, px → direction cosines (m, n, l) for (py, pz, px)
// Each pp element H[r][c] = uj*ui*diff + pp_pi*δ(r,c) depends on BOTH uj (row)
// and ui (col), so the derivative has two angular terms:
//   dH/dR_a = (uj*ui*ddiff + dpp_pi*δ)*u_a + duj/dR_a*ui*diff + uj*dui/dR_a*diff
inline void block_4x4_with_derivs(
    float4 sk, float4 dsk_dr, float ps, float dps_dr,
    float l, float m, float n, float r,
    float4* blk, float4* dx, float4* dy, float4* dz
) {
    float ss = sk.x, sp = sk.y, pp_sig = sk.z, pp_pi = sk.w;
    float dss = dsk_dr.x, dsp = dsk_dr.y, dpp_sig = dsk_dr.z, dpp_pi = dsk_dr.w;
    float diff = pp_sig - pp_pi;
    float ddiff = dpp_sig - dpp_pi;

    blk[0] = (float4)(ss, -ps*m, -ps*n, -ps*l);
    blk[1] = (float4)(sp*m, m*m*diff + pp_pi, m*n*diff, m*l*diff);
    blk[2] = (float4)(sp*n, n*m*diff, n*n*diff + pp_pi, n*l*diff);
    blk[3] = (float4)(sp*l, l*m*diff, l*n*diff, l*l*diff + pp_pi);

    float dl_dx, dl_dy, dl_dz, dm_dx, dm_dy, dm_dz, dn_dx, dn_dy, dn_dz;
    dc_derivs(l, m, n, r, &dl_dx, &dl_dy, &dl_dz, &dm_dx, &dm_dy, &dm_dz, &dn_dx, &dn_dy, &dn_dz);

    // Row 0 (s_j): (ss, -ps*m, -ps*n, -ps*l) — only i-orbital angular (j=s has none)
    dx[0] = (float4)(dss*l, -dps_dr*m*l - ps*dm_dx, -dps_dr*n*l - ps*dn_dx, -dps_dr*l*l - ps*dl_dx);
    dy[0] = (float4)(dss*m, -dps_dr*m*m - ps*dm_dy, -dps_dr*n*m - ps*dn_dy, -dps_dr*l*m - ps*dl_dy);
    dz[0] = (float4)(dss*n, -dps_dr*m*n - ps*dm_dz, -dps_dr*n*n - ps*dn_dz, -dps_dr*l*n - ps*dl_dz);

    // Row 1 (py_j, uj=m): col 0 (s_i, no angular), cols 1-3 (pp block)
    //   col 1 (py_i, ui=m): diagonal → 2*m*diff*dm/dR_a
    //   col 2 (pz_i, ui=n): dm/dR_a*n*diff + m*dn/dR_a*diff
    //   col 3 (px_i, ui=l): dm/dR_a*l*diff + m*dl/dR_a*diff
    dx[1] = (float4)(dsp*m*l + sp*dm_dx,
                     m*m*ddiff*l + dpp_pi*l + 2.0f*m*diff*dm_dx,
                     m*n*ddiff*l + n*diff*dm_dx + m*diff*dn_dx,
                     m*l*ddiff*l + l*diff*dm_dx + m*diff*dl_dx);
    dy[1] = (float4)(dsp*m*m + sp*dm_dy,
                     m*m*ddiff*m + dpp_pi*m + 2.0f*m*diff*dm_dy,
                     m*n*ddiff*m + n*diff*dm_dy + m*diff*dn_dy,
                     m*l*ddiff*m + l*diff*dm_dy + m*diff*dl_dy);
    dz[1] = (float4)(dsp*m*n + sp*dm_dz,
                     m*m*ddiff*n + dpp_pi*n + 2.0f*m*diff*dm_dz,
                     m*n*ddiff*n + n*diff*dm_dz + m*diff*dn_dz,
                     m*l*ddiff*n + l*diff*dm_dz + m*diff*dl_dz);

    // Row 2 (pz_j, uj=n): col 0 (s_i), cols 1-3 (pp block)
    //   col 1 (py_i, ui=m): dn/dR_a*m*diff + n*dm/dR_a*diff
    //   col 2 (pz_i, ui=n): diagonal → 2*n*diff*dn/dR_a
    //   col 3 (px_i, ui=l): dn/dR_a*l*diff + n*dl/dR_a*diff
    dx[2] = (float4)(dsp*n*l + sp*dn_dx,
                     n*m*ddiff*l + m*diff*dn_dx + n*diff*dm_dx,
                     n*n*ddiff*l + dpp_pi*l + 2.0f*n*diff*dn_dx,
                     n*l*ddiff*l + l*diff*dn_dx + n*diff*dl_dx);
    dy[2] = (float4)(dsp*n*m + sp*dn_dy,
                     n*m*ddiff*m + m*diff*dn_dy + n*diff*dm_dy,
                     n*n*ddiff*m + dpp_pi*m + 2.0f*n*diff*dn_dy,
                     n*l*ddiff*m + l*diff*dn_dy + n*diff*dl_dy);
    dz[2] = (float4)(dsp*n*n + sp*dn_dz,
                     n*m*ddiff*n + m*diff*dn_dz + n*diff*dm_dz,
                     n*n*ddiff*n + dpp_pi*n + 2.0f*n*diff*dn_dz,
                     n*l*ddiff*n + l*diff*dn_dz + n*diff*dl_dz);

    // Row 3 (px_j, uj=l): col 0 (s_i), cols 1-3 (pp block)
    //   col 1 (py_i, ui=m): dl/dR_a*m*diff + l*dm/dR_a*diff
    //   col 2 (pz_i, ui=n): dl/dR_a*n*diff + l*dn/dR_a*diff
    //   col 3 (px_i, ui=l): diagonal → 2*l*diff*dl/dR_a
    dx[3] = (float4)(dsp*l*l + sp*dl_dx,
                     l*m*ddiff*l + m*diff*dl_dx + l*diff*dm_dx,
                     l*n*ddiff*l + n*diff*dl_dx + l*diff*dn_dx,
                     l*l*ddiff*l + dpp_pi*l + 2.0f*l*diff*dl_dx);
    dy[3] = (float4)(dsp*l*m + sp*dl_dy,
                     l*m*ddiff*m + m*diff*dl_dy + l*diff*dm_dy,
                     l*n*ddiff*m + n*diff*dl_dy + l*diff*dn_dy,
                     l*l*ddiff*m + dpp_pi*m + 2.0f*l*diff*dl_dy);
    dz[3] = (float4)(dsp*l*n + sp*dl_dz,
                     l*m*ddiff*n + m*diff*dl_dz + l*diff*dm_dz,
                     l*n*ddiff*n + n*diff*dl_dz + l*diff*dn_dz,
                     l*l*ddiff*n + dpp_pi*n + 2.0f*l*diff*dl_dz);
}

// ─── Float atomic add via CAS loop (OpenCL 1.2 has no float atomics) ───
inline void atomic_add_f32(volatile __global float* addr, float val) {
    union { unsigned int u; float f; } old_val, new_val;
    old_val.u = as_uint(*addr);
    do {
        new_val.f = old_val.f + val;
        unsigned int prev = atomic_cmpxchg(
            (volatile __global unsigned int*)addr, old_val.u, new_val.u);
        if (prev == old_val.u) break;
        old_val.u = prev;
    } while (true);
}

// ─── Main force kernel ─────────────────────────────────────────────────
__kernel void force_pairs(
    __global const PairEntry* pairs,
    __global const Fragment* fragments,
    __global const float* sk_h,
    __global const float* sk_s,
    __global const float* dm,
    __global const float* edm,
    __global float* forces,
    const float dr,
    const int n_grid,
    const int n_pairs,
    const int n_frags,
    const int block_type,
    const int n_sk_cols
) {
    const int tid = get_local_id(0);
    const int wg  = get_local_size(0);
    const int gid = get_global_id(0);

    __local float l_sk_h[SK_GRID_MAX * N_SK_COLS];
    __local float l_sk_s[SK_GRID_MAX * N_SK_COLS];
    int n_sk_elements = n_grid * n_sk_cols;
    for (int i = tid; i < n_sk_elements; i += wg) {
        l_sk_h[i] = sk_h[i];
        l_sk_s[i] = sk_s[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (gid >= n_pairs) return;

    PairEntry p = pairs[gid];
    // D7: frozen all-pairs list — skip pairs beyond the SK table range
    // (they contribute zero force; the clamped-stencil eval would
    // extrapolate garbage). Same guard as assemble_pairs.
    const float r_tab = ((float)n_grid - 1.0f) * dr;
    if (p.r >= r_tab || p.r < 1e-6f) return;
    Fragment frag = fragments[p.replica];
    int n_orbs = frag.n_orbs;
    int atom_off = frag.atom_off;
    int ga_i = atom_off + p.atom_i;
    int ga_j = atom_off + p.atom_j;
    int dm_base = p.replica * n_orbs * n_orbs;

    // Value and derivative weights
    float4 w, wd;
    int base_idx = interp_params(p.r, dr, n_grid, &w, &wd);
    float inv_dr = 1.0f / dr;

    float l = p.l, m = p.m, n = p.n;
    float r = p.r;
    float3 f = (float3)(0.0f, 0.0f, 0.0f);

    if (block_type == 0) {
        // 1×1 (s-s)
        float sk_h_val = interp_sk_1(l_sk_h, base_idx, w);
        float sk_s_val = interp_sk_1(l_sk_s, base_idx, w);
        float dsk_h = interp_sk_1_d(l_sk_h, base_idx, wd) * inv_dr;
        float dsk_s = interp_sk_1_d(l_sk_s, base_idx, wd) * inv_dr;

        float h_val, dh_dx, dh_dy, dh_dz;
        block_1x1_with_derivs(sk_h_val, dsk_h, l, m, n, r, &h_val, &dh_dx, &dh_dy, &dh_dz);
        float s_val, ds_dx, ds_dy, ds_dz;
        block_1x1_with_derivs(sk_s_val, dsk_s, l, m, n, r, &s_val, &ds_dx, &ds_dy, &ds_dz);

        int dm_idx = dm_base + p.orb_j * n_orbs + p.orb_i;
        float dm_val = dm[dm_idx];
        float edm_val = edm[dm_idx];

        f.x = dm_val * dh_dx - edm_val * ds_dx;
        f.y = dm_val * dh_dy - edm_val * ds_dy;
        f.z = dm_val * dh_dz - edm_val * ds_dz;
    } else if (block_type == 1) {
        // 1×4 (s-p)
#if GPU_FORCE_DEBUG
        if (gid == 0) printf("GPU_FORCE_1X4 start: gid=%d r=%f dr=%f n_grid=%d base=%d orbs=(%u,%u) atoms=(%u,%u)\n", gid, r, dr, n_grid, base_idx, p.orb_i, p.orb_j, p.atom_i, p.atom_j);
#endif
        float2 sk_h_val = interp_sk_2(l_sk_h, base_idx, w);
        float2 sk_s_val = interp_sk_2(l_sk_s, base_idx, w);
        float2 dsk_h = interp_sk_2_d(l_sk_h, base_idx, wd) * inv_dr;
        float2 dsk_s = interp_sk_2_d(l_sk_s, base_idx, wd) * inv_dr;
#if GPU_FORCE_DEBUG
        if (gid == 0) printf("GPU_FORCE_1X4 interp: h=(%f,%f) s=(%f,%f) dh=(%f,%f) ds=(%f,%f)\n", sk_h_val.x, sk_h_val.y, sk_s_val.x, sk_s_val.y, dsk_h.x, dsk_h.y, dsk_s.x, dsk_s.y);
#endif

        float4 blk_h, dh_dx, dh_dy, dh_dz;
        block_1x4_with_derivs(sk_h_val, dsk_h, l, m, n, r, &blk_h, &dh_dx, &dh_dy, &dh_dz);
        float4 blk_s, ds_dx, ds_dy, ds_dz;
        block_1x4_with_derivs(sk_s_val, dsk_s, l, m, n, r, &blk_s, &ds_dx, &ds_dy, &ds_dz);
#if GPU_FORCE_DEBUG
        if (gid == 0) printf("GPU_FORCE_1X4 deriv: dhx=(%f,%f,%f,%f) dsx=(%f,%f,%f,%f)\n", dh_dx.x, dh_dx.y, dh_dx.z, dh_dx.w, ds_dx.x, ds_dx.y, ds_dx.z, ds_dx.w);
#endif

        for (int k = 0; k < 4; k++) {
            int dm_idx = dm_base + (p.orb_j + k) * n_orbs + p.orb_i;
            float dm_val = dm[dm_idx];
            float edm_val = edm[dm_idx];
            f.x += dm_val * dh_dx[k] - edm_val * ds_dx[k];
            f.y += dm_val * dh_dy[k] - edm_val * ds_dy[k];
            f.z += dm_val * dh_dz[k] - edm_val * ds_dz[k];
        }
#if GPU_FORCE_DEBUG
        if (gid == 0) printf("GPU_FORCE_1X4 contracted: f=(%f,%f,%f)\n", f.x, f.y, f.z);
#endif
    } else {
        // 4×4 (p-p)
        float ps_h, ps_s;
        float4 sk_h_val = interp_sk_5(l_sk_h, base_idx, w, &ps_h);
        float4 sk_s_val = interp_sk_5(l_sk_s, base_idx, w, &ps_s);
        float dps_h, dps_s;
        float4 dsk_h = interp_sk_5_d(l_sk_h, base_idx, wd, &dps_h) * inv_dr;
        float4 dsk_s = interp_sk_5_d(l_sk_s, base_idx, wd, &dps_s) * inv_dr;
        dps_h *= inv_dr;
        dps_s *= inv_dr;

        float4 blk_h[4], dh_dx[4], dh_dy[4], dh_dz[4];
        block_4x4_with_derivs(sk_h_val, dsk_h, ps_h, dps_h, l, m, n, r, blk_h, dh_dx, dh_dy, dh_dz);
        float4 blk_s[4], ds_dx[4], ds_dy[4], ds_dz[4];
        block_4x4_with_derivs(sk_s_val, dsk_s, ps_s, dps_s, l, m, n, r, blk_s, ds_dx, ds_dy, ds_dz);

        for (int row = 0; row < 4; row++) {
            for (int col = 0; col < 4; col++) {
                int dm_idx = dm_base + (p.orb_j + row) * n_orbs + (p.orb_i + col);
                float dm_val = dm[dm_idx];
                float edm_val = edm[dm_idx];
                f.x += dm_val * dh_dx[row][col] - edm_val * ds_dx[row][col];
                f.y += dm_val * dh_dy[row][col] - edm_val * ds_dy[row][col];
                f.z += dm_val * dh_dz[row][col] - edm_val * ds_dz[row][col];
            }
        }
    }

    // Convert: factor 2 (lower-triangle) * ANG2BOHR (Bohr→Å)
    float scale = 2.0f * ANG2BOHR_F;
    f *= scale;

    // Atomic add: F_i += f, F_j -= f
    int fi = 3 * ga_i;
    int fj = 3 * ga_j;
    atomic_add_f32(&forces[fi + 0], f.x);
    atomic_add_f32(&forces[fi + 1], f.y);
    atomic_add_f32(&forces[fi + 2], f.z);
    atomic_add_f32(&forces[fj + 0], -f.x);
    atomic_add_f32(&forces[fj + 1], -f.y);
    atomic_add_f32(&forces[fj + 2], -f.z);
#if GPU_FORCE_DEBUG
    if (gid == 0) printf("GPU_FORCE done: gid=%d fi=%d fj=%d f=(%f,%f,%f)\n", gid, fi, fj, f.x, f.y, f.z);
#endif
}

// ─── SCC shift force kernel (R6 component 2) ──────────────────────────
//
// Computes the SCC shift force contribution from pair blocks:
//   F_i[a] += 2 * ANG2BOHR * Σ_{μ∈i,ν∈j} (0.5*(V_i+V_j) * dS[μ,ν]/dR_a * DM[μ,ν])
//   F_j[a] -= same
//
// where V_i is the SCC potential (gamma·Δq) on atom i.
// Only needs dS/dR and DM (not EDM or dH/dR). Reuses the same SK table
// interpolation and block rotation derivative infrastructure.
//
// Arguments: same as force_pairs, but with v_shift replacing edm.
//   v_shift — [n_frags*n_atoms_frag] SCC potential per atom (Hartree)
//   dm      — density matrix (same as force_pairs)
__kernel void force_pairs_scc_shift(
    __global const PairEntry* pairs,
    __global const Fragment* fragments,
    __global const float* sk_s,       // only S table needed
    __global const float* dm,
    __global const float* v_shift,    // [total_atoms] SCC potential per atom
    __global float* forces,
    const float dr,
    const int n_grid,
    const int n_pairs,
    const int n_frags,
    const int block_type,
    const int n_sk_cols
) {
    const int tid = get_local_id(0);
    const int wg  = get_local_size(0);
    const int gid = get_global_id(0);

    __local float l_sk_s[SK_GRID_MAX * N_SK_COLS];
    int n_sk_elements = n_grid * n_sk_cols;
    for (int i = tid; i < n_sk_elements; i += wg) {
        l_sk_s[i] = sk_s[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (gid >= n_pairs) return;

    PairEntry p = pairs[gid];
    // D7: frozen all-pairs list — skip beyond the SK table range (see force_pairs).
    const float r_tab = ((float)n_grid - 1.0f) * dr;
    if (p.r >= r_tab || p.r < 1e-6f) return;
    Fragment frag = fragments[p.replica];
    int n_orbs = frag.n_orbs;
    int atom_off = frag.atom_off;
    int ga_i = atom_off + p.atom_i;
    int ga_j = atom_off + p.atom_j;
    int dm_base = p.replica * n_orbs * n_orbs;

    // SCC shift: 0.5*(V_i + V_j) — the average SCC potential on atoms i and j
    float avg_shift = 0.5f * (v_shift[ga_i] + v_shift[ga_j]);

    // Value and derivative weights
    float4 w, wd;
    int base_idx = interp_params(p.r, dr, n_grid, &w, &wd);
    float inv_dr = 1.0f / dr;

    float l = p.l, m = p.m, n = p.n;
    float r = p.r;
    float3 f = (float3)(0.0f, 0.0f, 0.0f);

    if (block_type == 0) {
        // 1×1 (s-s)
        float sk_s_val = interp_sk_1(l_sk_s, base_idx, w);
        float dsk_s = interp_sk_1_d(l_sk_s, base_idx, wd) * inv_dr;

        float s_val, ds_dx, ds_dy, ds_dz;
        block_1x1_with_derivs(sk_s_val, dsk_s, l, m, n, r, &s_val, &ds_dx, &ds_dy, &ds_dz);

        int dm_idx = dm_base + p.orb_j * n_orbs + p.orb_i;
        float dm_val = dm[dm_idx];

        f.x = avg_shift * dm_val * ds_dx;
        f.y = avg_shift * dm_val * ds_dy;
        f.z = avg_shift * dm_val * ds_dz;
    } else if (block_type == 1) {
        // 1×4 (s-p)
        float2 sk_s_val = interp_sk_2(l_sk_s, base_idx, w);
        float2 dsk_s = interp_sk_2_d(l_sk_s, base_idx, wd) * inv_dr;

        float4 blk_s, ds_dx, ds_dy, ds_dz;
        block_1x4_with_derivs(sk_s_val, dsk_s, l, m, n, r, &blk_s, &ds_dx, &ds_dy, &ds_dz);

        for (int k = 0; k < 4; k++) {
            int dm_idx = dm_base + (p.orb_j + k) * n_orbs + p.orb_i;
            float dm_val = dm[dm_idx];
            f.x += avg_shift * dm_val * ds_dx[k];
            f.y += avg_shift * dm_val * ds_dy[k];
            f.z += avg_shift * dm_val * ds_dz[k];
        }
    } else {
        // 4×4 (p-p)
        float ps_s;
        float4 sk_s_val = interp_sk_5(l_sk_s, base_idx, w, &ps_s);
        float dps_s;
        float4 dsk_s = interp_sk_5_d(l_sk_s, base_idx, wd, &dps_s) * inv_dr;
        dps_s *= inv_dr;

        float4 blk_s[4], ds_dx[4], ds_dy[4], ds_dz[4];
        block_4x4_with_derivs(sk_s_val, dsk_s, ps_s, dps_s, l, m, n, r, blk_s, ds_dx, ds_dy, ds_dz);

        for (int row = 0; row < 4; row++) {
            for (int col = 0; col < 4; col++) {
                int dm_idx = dm_base + (p.orb_j + row) * n_orbs + (p.orb_i + col);
                float dm_val = dm[dm_idx];
                f.x += avg_shift * dm_val * ds_dx[row][col];
                f.y += avg_shift * dm_val * ds_dy[row][col];
                f.z += avg_shift * dm_val * ds_dz[row][col];
            }
        }
    }

    // Convert: factor 2 (lower-triangle) * ANG2BOHR (Bohr→Å)
    float scale = 2.0f * ANG2BOHR_F;
    f *= scale;

    // Atomic add: F_i += f, F_j -= f
    int fi = 3 * ga_i;
    int fj = 3 * ga_j;
    atomic_add_f32(&forces[fi + 0], f.x);
    atomic_add_f32(&forces[fi + 1], f.y);
    atomic_add_f32(&forces[fi + 2], f.z);
    atomic_add_f32(&forces[fj + 0], -f.x);
    atomic_add_f32(&forces[fj + 1], -f.y);
    atomic_add_f32(&forces[fj + 2], -f.z);
}

// ─── W9a: FUSED pair force kernel — non-scc + scc-shift in one pass ────
//
// force_pairs and force_pairs_scc_shift re-load the same SK tables, re-read
// the same pair geometry, and do the same dS/dR derivative work — then
// double the atomic traffic. Physics is additive on the same stencil:
//   F_pair = 2·ANG2BOHR · Σ_μν [ D_μν·dH_μν/dR + (½(V_i+V_j)·D_μν − W_μν)·dS_μν/dR ]
// so one interpolation + one derivative block serves both terms; one
// atomic add per endpoint per pair.
// The two single-term kernels are kept for tests (component-level parity).
__kernel void force_pairs_fused(
    __global const PairEntry* pairs,
    __global const Fragment* fragments,
    __global const float* sk_h,
    __global const float* sk_s,
    __global const float* dm,
    __global const float* edm,
    __global const float* v_shift,    // [total_atoms] SCC potential per atom
    __global float* pair_f,           // W9b: [3*total_pairs_all_buckets] per-pair force out
    __global float* pair_e,           // I10: [total_pairs] per-pair band energy 2·Σ D·H0
    const int pair_base,              // flat offset of this bucket's pairs in pair_f
    const float dr,
    const int n_grid,
    const int n_pairs,
    const int n_frags,
    const int block_type,
    const int n_sk_cols,
    __global const float* coords,   // W8: [batch][3*n_atoms] Bohr
    const int n_atoms,
    __global const int* park        // W6b: 0 → replica parked (no force needed)
) {
    const int tid = get_local_id(0);
    const int wg  = get_local_size(0);
    const int gid = get_global_id(0);

    __local float l_sk_h[SK_GRID_MAX * N_SK_COLS];
    __local float l_sk_s[SK_GRID_MAX * N_SK_COLS];
    int n_sk_elements = n_grid * n_sk_cols;
    for (int i = tid; i < n_sk_elements; i += wg) {
        l_sk_h[i] = sk_h[i];
        l_sk_s[i] = sk_s[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (gid >= n_pairs) return;

    PairEntry p = pairs[gid];
    if (park[p.replica] == 0) return;   // W6b — after barrier (WG can span replicas)
    {
        const int cb = (int)p.replica * n_atoms * 3;
        const float dx = coords[cb + 3*(int)p.atom_j    ] - coords[cb + 3*(int)p.atom_i    ];
        const float dy = coords[cb + 3*(int)p.atom_j + 1] - coords[cb + 3*(int)p.atom_i + 1];
        const float dz = coords[cb + 3*(int)p.atom_j + 2] - coords[cb + 3*(int)p.atom_i + 2];
        const float r = sqrt(dx*dx + dy*dy + dz*dz);
        const float inv_r = 1.0f / fmax(r, 1e-12f);
        p.r = r; p.l = dx * inv_r; p.m = dy * inv_r; p.n = dz * inv_r;
    }
    const float r_tab = ((float)n_grid - 1.0f) * dr;
    if (p.r >= r_tab || p.r < 1e-6f) return;
    Fragment frag = fragments[p.replica];
    int n_orbs = frag.n_orbs;
    int atom_off = frag.atom_off;
    int ga_i = atom_off + p.atom_i;
    int ga_j = atom_off + p.atom_j;
    int dm_base = p.replica * n_orbs * n_orbs;
    float avg_shift = 0.5f * (v_shift[ga_i] + v_shift[ga_j]);

    float4 w, wd;
    int base_idx = interp_params(p.r, dr, n_grid, &w, &wd);
    float inv_dr = 1.0f / dr;
    float l = p.l, m = p.m, n = p.n;
    float r = p.r;
    float3 f = (float3)(0.0f, 0.0f, 0.0f);
    float ep = 0.0f;                    // I10: Σ_{μ∈i,ν∈j} D_μν H0_μν (one block)

    if (block_type == 0) {
        float sk_h_val = interp_sk_1(l_sk_h, base_idx, w);
        float sk_s_val = interp_sk_1(l_sk_s, base_idx, w);
        float dsk_h = interp_sk_1_d(l_sk_h, base_idx, wd) * inv_dr;
        float dsk_s = interp_sk_1_d(l_sk_s, base_idx, wd) * inv_dr;

        float h_val, dh_dx, dh_dy, dh_dz;
        block_1x1_with_derivs(sk_h_val, dsk_h, l, m, n, r, &h_val, &dh_dx, &dh_dy, &dh_dz);
        float s_val, ds_dx, ds_dy, ds_dz;
        block_1x1_with_derivs(sk_s_val, dsk_s, l, m, n, r, &s_val, &ds_dx, &ds_dy, &ds_dz);

        int dm_idx = dm_base + p.orb_j * n_orbs + p.orb_i;
        float dm_val = dm[dm_idx];
        float edm_val = edm[dm_idx];
        float scc = avg_shift * dm_val - edm_val;   // combined dS coefficient

        f.x = dm_val * dh_dx + scc * ds_dx;
        f.y = dm_val * dh_dy + scc * ds_dy;
        f.z = dm_val * dh_dz + scc * ds_dz;
        ep = dm_val * h_val;
    } else if (block_type == 1) {
        float2 sk_h_val = interp_sk_2(l_sk_h, base_idx, w);
        float2 sk_s_val = interp_sk_2(l_sk_s, base_idx, w);
        float2 dsk_h = interp_sk_2_d(l_sk_h, base_idx, wd) * inv_dr;
        float2 dsk_s = interp_sk_2_d(l_sk_s, base_idx, wd) * inv_dr;

        float4 blk_h, dh_dx, dh_dy, dh_dz;
        block_1x4_with_derivs(sk_h_val, dsk_h, l, m, n, r, &blk_h, &dh_dx, &dh_dy, &dh_dz);
        float4 blk_s, ds_dx, ds_dy, ds_dz;
        block_1x4_with_derivs(sk_s_val, dsk_s, l, m, n, r, &blk_s, &ds_dx, &ds_dy, &ds_dz);

        for (int k = 0; k < 4; k++) {
            int dm_idx = dm_base + (p.orb_j + k) * n_orbs + p.orb_i;
            float dm_val = dm[dm_idx];
            float scc = avg_shift * dm_val - edm[dm_idx];
            f.x += dm_val * dh_dx[k] + scc * ds_dx[k];
            f.y += dm_val * dh_dy[k] + scc * ds_dy[k];
            f.z += dm_val * dh_dz[k] + scc * ds_dz[k];
            ep += dm_val * blk_h[k];
        }
    } else {
        float ps_h, ps_s;
        float4 sk_h_val = interp_sk_5(l_sk_h, base_idx, w, &ps_h);
        float4 sk_s_val = interp_sk_5(l_sk_s, base_idx, w, &ps_s);
        float dps_h, dps_s;
        float4 dsk_h = interp_sk_5_d(l_sk_h, base_idx, wd, &dps_h) * inv_dr;
        float4 dsk_s = interp_sk_5_d(l_sk_s, base_idx, wd, &dps_s) * inv_dr;
        dps_h *= inv_dr;
        dps_s *= inv_dr;

        float4 blk_h[4], dh_dx[4], dh_dy[4], dh_dz[4];
        block_4x4_with_derivs(sk_h_val, dsk_h, ps_h, dps_h, l, m, n, r, blk_h, dh_dx, dh_dy, dh_dz);
        float4 blk_s[4], ds_dx[4], ds_dy[4], ds_dz[4];
        block_4x4_with_derivs(sk_s_val, dsk_s, ps_s, dps_s, l, m, n, r, blk_s, ds_dx, ds_dy, ds_dz);

        for (int row = 0; row < 4; row++) {
            for (int col = 0; col < 4; col++) {
                int dm_idx = dm_base + (p.orb_j + row) * n_orbs + (p.orb_i + col);
                float dm_val = dm[dm_idx];
                float scc = avg_shift * dm_val - edm[dm_idx];
                f.x += dm_val * dh_dx[row][col] + scc * ds_dx[row][col];
                f.y += dm_val * dh_dy[row][col] + scc * ds_dy[row][col];
                f.z += dm_val * dh_dz[row][col] + scc * ds_dz[row][col];
                ep += dm_val * blk_h[row][col];
            }
        }
    }

    float scale = 2.0f * ANG2BOHR_F;
    f *= scale;
    // W9b: own output, write once — per-pair force; the gather kernel owns
    // the per-atom reduction. No atomics.
    pair_f[3 * (pair_base + gid) + 0] = f.x;
    pair_f[3 * (pair_base + gid) + 1] = f.y;
    pair_f[3 * (pair_base + gid) + 2] = f.z;
    // I10: pair band energy — factor 2 counts the symmetric (j,i) block
    // (dm already carries the spin factor). Onsite blocks are added by the
    // gather (Σ_μ∈a D_μμ·H0_μμ) so Σ_a e_atom = Tr(D·H0) = E_band.
    pair_e[pair_base + gid] = 2.0f * ep;
}

// ─── W9b: per-atom gather of pair forces (deterministic CSR order) ────
//
// One thread per GLOBAL atom. gather_list holds 2·total_pairs entries
// encoded (flat_pair_idx << 1) | is_j — i-endpoint gets +f, j gets −f.
// Sole writer of the pair contribution: plain store into `forces` (the
// buffer was zero-filled; gamma-deriv/repulsive kernels then atomic-add
// their 1–2 terms per atom — contention gone).
__kernel void force_gather_pairs(
    __global const int* gather_ptr,   // [total_atoms+1]
    __global const int* gather_list,  // [2*total_pairs] encoded (idx<<1)|is_j
    __global const float* pair_f,     // [3*total_pairs]
    __global const float* pair_e,     // I10: [total_pairs] per-pair band energy
    __global float* forces,           // [total_atoms*3]
    __global float* e_atom,           // I10: [total_atoms] band energy per atom
    __global const float* dm,         // [batch*n²] density (onsite term)
    __global const float* h0,         // [batch*n²] H0 (onsite term)
    __global const int* orb_rng,      // [2*total_atoms] {local orb start, count}
    const int n_atoms,                // atoms per replica
    const int n_orbs,                 // orbitals per replica
    const int total_atoms
) {
    const int a = get_global_id(0);
    if (a >= total_atoms) return;
    const int p0 = gather_ptr[a];
    const int p1 = gather_ptr[a + 1];
    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    float ea = 0.0f;
    for (int e = p0; e < p1; e++) {
        const int enc = gather_list[e];
        const int pi = enc >> 1;
        const float s = (enc & 1) ? -1.0f : 1.0f;
        fx += s * pair_f[3 * pi + 0];
        fy += s * pair_f[3 * pi + 1];
        fz += s * pair_f[3 * pi + 2];
        ea += 0.5f * pair_e[pi];      // pair energy split between endpoints
    }
    // I10: onsite part — Σ_{μ∈a} D_μμ·H0_μμ (replica-local orbital indices)
    const int r = a / n_atoms;
    const int base = r * n_orbs * n_orbs;
    const int o0 = orb_rng[2 * a], oc = orb_rng[2 * a + 1];
    for (int k = 0; k < oc; k++) {
        const int mu = o0 + k;
        ea += dm[base + mu * n_orbs + mu] * h0[base + mu * n_orbs + mu];
    }
    forces[3 * a + 0] = fx;
    forces[3 * a + 1] = fy;
    forces[3 * a + 2] = fz;
    e_atom[a] = ea;
}

// ─── Gamma derivative (SCC double-counting) force kernel (R6 component 3) ─
//
// Computes the SCC double-counting (Coulomb) force contribution:
//   F_i[a] += -dq_i * dq_j * gamma'(r) / r * (coord_i - coord_j)_a * ANG2BOHR^2
//   F_j[a] -= same
//
// where gamma'(r) is the full gamma derivative (short-range + Coulomb 1/R^2).
// One workgroup per system, threads handle pairs.
//
// Arguments:
//   n_atoms     — atoms per system
//   batch       — number of systems
//   coords      — [batch*n_atoms*3] coordinates (Å)
//   species_idx — [batch*n_atoms] species index
//   delta_q     — [batch*n_atoms] Δq = q_elec - q0
//   u_hub       — [n_species] Hubbard U per species (Hartree)
//   n_species   — number of species
//   forces      — [batch*n_atoms*3] force accumulator (Hartree/Å)

#define TAU_FACTOR_F 3.2f
#define SAME_U_C0_F 0.6875f
#define SAME_U_C1_F 0.1875f
#define SAME_U_C2_F 0.0208333333f
#define MIN_HUB_DIFF_F 1e-4f
#define TOL_SAME_DIST_F 1e-10f

// The Ua≠Ub branch of S' is s_a+s_b of two O(10³) terms that cancel to O(0.06)
// when Hubbard U's are close. mio N–H is ΔU≈0.011 (threshold is 1e-4, so we
// still take this branch). OpenCL f32 pown/exp on that pair was 3% off f64
// (AT atoms 9–10, r=1.02 Å, 2-atom kernel |dF|=2.9e-4). Jacobi already uses
// double for the same cancellation class. Evaluate γ' in f64, return f32.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

inline double gamma_sub_prime_f64(double r, double tau1, double tau2) {
    double dt2 = tau1*tau1 - tau2*tau2;
    double t2_2 = tau2*tau2;
    double t2_4 = t2_2*t2_2;
    double t2_6 = t2_4*t2_2;
    double dt2_sq = dt2*dt2;
    double dt2_cu = dt2_sq*dt2;
    double term_a = 0.5 * t2_4 * tau1 / dt2_sq;
    double term_b = (t2_6 - 3.0*t2_4*tau1*tau1) / (r * dt2_cu);
    double e = exp(-tau1 * r);
    return -tau1*e*(term_a - term_b) + e*(term_b/r);
}

inline float gamma_prime_full_f32(float r, float u1, float u2) {
    if (r < TOL_SAME_DIST_F) return 0.0f;
    double rd = (double)r, u1d = (double)u1, u2d = (double)u2;
    double short_prime;
    if (fabs(u1d - u2d) < (double)MIN_HUB_DIFF_F) {
        double tau = 3.2 * 0.5 * (u1d + u2d);
        double e = exp(-tau * rd);
        double poly = 1.0/rd + 0.6875*tau + 0.1875*rd*tau*tau
                    + 0.020833333333333333*rd*rd*tau*tau*tau;
        double poly_prime = -1.0/(rd*rd) + 0.1875*tau*tau
                          + 2.0*0.020833333333333333*rd*tau*tau*tau;
        short_prime = -tau*e*poly + e*poly_prime;
    } else {
        double tau1 = 3.2 * u1d;
        double tau2 = 3.2 * u2d;
        short_prime = gamma_sub_prime_f64(rd, tau1, tau2) + gamma_sub_prime_f64(rd, tau2, tau1);
    }
    return (float)(-1.0/(rd*rd) - short_prime);
}

// DEBUG old f32 body (3% error on N–H): pown + s_a+s_b cancellation in f32.
// inline float gamma_prime_full_f32_old(float r, float u1, float u2) {
//     if (r < TOL_SAME_DIST_F) return 0.0f;
//     float short_prime;
//     if (fabs(u1 - u2) < MIN_HUB_DIFF_F) {
//         float tau = TAU_FACTOR_F * 0.5f * (u1 + u2);
//         float e = exp(-tau * r);
//         float poly = 1.0f/r + SAME_U_C0_F*tau + SAME_U_C1_F*r*tau*tau + SAME_U_C2_F*r*r*tau*tau*tau;
//         float poly_prime = -1.0f/(r*r) + SAME_U_C1_F*tau*tau + 2.0f*SAME_U_C2_F*r*tau*tau*tau;
//         short_prime = -tau*e*poly + e*poly_prime;
//     } else {
//         float tau1 = TAU_FACTOR_F * u1, tau2 = TAU_FACTOR_F * u2;
//         float dt2_a = tau1*tau1 - tau2*tau2, dt2_b = -dt2_a;
//         float s_a, s_b;
//         { float dt2 = dt2_a; float dt2_cu = dt2*dt2*dt2;
//           float term_a = 0.5f * pown(tau2,4) * tau1 / (dt2*dt2);
//           float term_b = (pown(tau2,6) - 3.0f*pown(tau2,4)*tau1*tau1) / (r * dt2_cu);
//           float e = exp(-tau1 * r);
//           s_a = -tau1*e*(term_a - term_b) + e*(term_b/r); }
//         { float dt2 = dt2_b; float dt2_cu = dt2*dt2*dt2;
//           float term_a = 0.5f * pown(tau1,4) * tau2 / (dt2*dt2);
//           float term_b = (pown(tau1,6) - 3.0f*pown(tau1,4)*tau2*tau2) / (r * dt2_cu);
//           float e = exp(-tau2 * r);
//           s_b = -tau2*e*(term_a - term_b) + e*(term_b/r); }
//         short_prime = s_a + s_b;
//     }
//     return -1.0f/(r*r) - short_prime;
// }

// ─── D8: species-pair γ spline evaluator (replaces f64 gamma_prime) ────
//
// Natural cubic on uniform knots — same convention as SPAMMM
// LCAO_grid.cl::evaluate_radial: float4 per knot = (T, T″, T′, T‴),
// pair = si*n_species + sj, T(r) = 1 − r·γ(r) (smooth: T(0)=1, T(∞)→0).
// Two VALUE interpolations (never a derivative of noisy f32 knots):
//   .xy → T   via  y = a·y_lo + b·y_hi + ((a³−a)d2_lo + (b³−b)d2_hi)·dr²/6
//   .zw → T′  same formula
//   γ  = (1−T)/r ;  γ′ = −T′/r − (1−T)/r² ;  r ≥ r_max → pure Coulomb.
// Same numerical γ family as the host G build → energy–force consistent.

/// (γ, γ′) at distance r (Bohr) for species pair (si, sj).
inline float2 gamma_spline_pair(
    const __global float* gamma_spl, int n_species, int nk,
    float dr, float r_max, int si, int sj, float r)
{
    if (r >= r_max) {
        const float inv = 1.0f / r;
        return (float2)(inv, -inv * inv);   // T=0: pure Coulomb tail
    }
    const float x = r * (1.0f / dr);
    const int k = min((int)x, nk - 2);
    const float h = x - (float)k;
    const __global float4* kn = (const __global float4*)gamma_spl
        + (size_t)(si * n_species + sj) * nk;
    const float4 lo = kn[k];
    const float4 hi = kn[k + 1];
    const float a = 1.0f - h, b = h;
    const float h2_6 = dr * dr * (1.0f / 6.0f);
    const float t  = a * lo.x + b * hi.x + ((a * a * a - a) * lo.y + (b * b * b - b) * hi.y) * h2_6;
    const float td = a * lo.z + b * hi.z + ((a * a * a - a) * lo.w + (b * b * b - b) * hi.w) * h2_6;
    const float inv_r = 1.0f / r;
    const float one_t = 1.0f - t;
    return (float2)(one_t * inv_r, -td * inv_r - one_t * inv_r * inv_r);
}

// ─── D7: device-resident geometry refresh ──────────────────────────────
//
// PairEntry carries template-static fields (replica, atom i/j, orb
// offsets) built ONCE at engine init; only r,l,m,n change with geometry.
// In STORED order the direction is always (c_j − c_i)/r — orient_pair
// already swapped i↔j for 1×4 blocks, so no flip flag is needed.
// Pairs beyond the SK cutoff stay in the list: the table tail is ~0 and
// cubic_interp_params clamps — they contribute exactly zero.
__kernel void refresh_pair_geom(
    __global PairEntry* pairs,        // in-place r,l,m,n update
    __global const float* coords,     // [batch*n_atoms*3] Bohr
    const int n_pairs,
    const int n_atoms)
{
    const int gid = get_global_id(0);
    if (gid >= n_pairs) return;
    PairEntry p = pairs[gid];
    const int base = (int)p.replica * n_atoms * 3;
    const float dx = coords[base + 3 * (int)p.atom_j    ] - coords[base + 3 * (int)p.atom_i    ];
    const float dy = coords[base + 3 * (int)p.atom_j + 1] - coords[base + 3 * (int)p.atom_i + 1];
    const float dz = coords[base + 3 * (int)p.atom_j + 2] - coords[base + 3 * (int)p.atom_i + 2];
    const float r = sqrt(dx * dx + dy * dy + dz * dz);
    const float inv_r = 1.0f / fmax(r, 1e-12f);   // coincident atoms: NaN anyway downstream — stay finite
    p.r = r;
    p.l = dx * inv_r;
    p.m = dy * inv_r;
    p.n = dz * inv_r;
    pairs[gid] = p;
}

// G[sid][a,c] = γ(r_ac) — symmetric fill, one thread per upper-triangle
// element (a ≥ c). Diagonal = Hubbard U_a. Same spline the force kernel
// uses for γ′ → the SCC energy and the force see one numerical function.
__kernel void build_gamma_batched(
    const int n_atoms,
    const int batch,
    __global const float* coords,      // [batch*n_atoms*3] Bohr
    __global const int* species_idx,   // [batch*n_atoms]
    __global const float* u_hub,       // [n_species]
    const int n_species,
    __global const float* gamma_spl,   // [nsp² · nk · 4] D8 float4 table
    const int gamma_nk,
    const float gamma_dr,
    const float gamma_rmax,
    __global float* G,                 // [batch*n_atoms*n_atoms]
    __global const int* park           // W6b: 0 → parked replica keeps frozen-geometry G
) {
    const int gid = get_global_id(0);
    const int ntri = n_atoms * (n_atoms + 1) / 2;
    const int sid = gid / ntri;
    const int t = gid - sid * ntri;
    if (sid >= batch || park[sid] == 0) return;
    // triangle index → (a,c), a ≥ c (same decode as build_density_occ_batched)
    int a = (int)(0.5f * (sqrt(8.0f * (float)t + 1.0f) - 1.0f));
    while ((a + 1) * (a + 2) / 2 <= t) a++;
    while (a * (a + 1) / 2 > t) a--;
    const int c = t - a * (a + 1) / 2;
    const int base = sid * n_atoms;
    float gv;
    if (a == c) {
        gv = u_hub[species_idx[base + a]];
    } else {
        const float dx = coords[base * 3 + 3 * a    ] - coords[base * 3 + 3 * c    ];
        const float dy = coords[base * 3 + 3 * a + 1] - coords[base * 3 + 3 * c + 1];
        const float dz = coords[base * 3 + 3 * a + 2] - coords[base * 3 + 3 * c + 2];
        const float r = sqrt(dx * dx + dy * dy + dz * dz);
        gv = gamma_spline_pair(gamma_spl, n_species, gamma_nk, gamma_dr,
                               gamma_rmax,
                               species_idx[base + a], species_idx[base + c], r).x;
    }
    __global float* Gb = G + (size_t)sid * n_atoms * n_atoms;
    Gb[a * n_atoms + c] = gv;
    Gb[c * n_atoms + a] = gv;
}

__kernel void force_gamma_deriv_batched(
    const int n_atoms,
    const int batch,
    __global const float* coords,     // [batch*n_atoms*3] Å
    __global const int* species_idx,   // [batch*n_atoms]
    __global const float* delta_q,    // [batch*n_atoms]
    __global const float* u_hub,      // [n_species]
    const int n_species,
    __global const float* gamma_spl,  // [nsp² · nk · 3] D8 table
    const int gamma_nk,
    const float gamma_dr,
    const float gamma_rmax,
    __global float* forces,           // [batch*n_atoms*3] Hartree/Å
    __global const int* park,         // W6b: 0 → parked replica skips force work
    __global const float* q_out,      // [batch*n_atoms] Mulliken charges of the density
    __global const float* q_in        // [batch*n_atoms] charges H was built from (delta_q = q_in − q0)
) {
    const int sid = get_group_id(0);
    const int lid = get_local_id(0);
    const int lsz = get_local_size(0);
    if (sid >= batch || park[sid] == 0) return;

    __global const float* crd = coords + (size_t)sid * n_atoms * 3;
    __global const int* spc = species_idx + (size_t)sid * n_atoms;
    __global const float* qo = q_out + (size_t)sid * n_atoms;
    __global const float* qi = q_in + (size_t)sid * n_atoms;
    __global const float* dq = delta_q + (size_t)sid * n_atoms;
    __global float* frc = forces + (size_t)sid * n_atoms * 3;

    const int npairs = n_atoms * (n_atoms - 1) / 2;
    for (int pair_id = lid; pair_id < npairs; pair_id += lsz) {
        int i = 0, j = 0, acc = 0, found = 0;
        for (int ii = 0; ii < n_atoms - 1 && !found; ++ii) {
            int n_j = n_atoms - 1 - ii;
            if (acc + n_j > pair_id) {
                i = ii; j = ii + 1 + (pair_id - acc); found = 1;
            }
            acc += n_j;
        }
        if (!found) continue;

        float dx = crd[i*3+0] - crd[j*3+0];
        float dy = crd[i*3+1] - crd[j*3+1];
        float dz = crd[i*3+2] - crd[j*3+2];
        float r2_ang = dx*dx + dy*dy + dz*dz;
        if (r2_ang < TOL_SAME_DIST_F) continue;
        float r_ang = sqrt(r2_ang);
        float r_bohr = r_ang * ANG2BOHR_F;

        int si = spc[i], sj = spc[j];
        float u_i = u_hub[si];
        float u_j = u_hub[sj];

        // D8: γ′ from the species-pair spline (same table as the energy
        // γ — replaces the f64 analytic island gamma_prime_full_f32).
        float gprime = gamma_spline_pair(gamma_spl, n_species, gamma_nk,
                                       gamma_dr, gamma_rmax, si, sj, r_bohr).y;
        float dq_i = dq[i], dq_j = dq[j];

        // Derivative of the energy actually returned, E(R, q_in) = Tr(D H0) + (Δq_out − ½Δq_in)·γΔq_in, at fixed q_in.
        // Δq_in,i·Δq_in,j alone is exact only when q_out = q_in.
        const float qq = dq_i * dq_j + (qo[i] - qi[i]) * dq_j + (qo[j] - qi[j]) * dq_i;
        float coeff = -qq * gprime / r_bohr * ANG2BOHR_F * ANG2BOHR_F;
        float fx = coeff * dx;
        float fy = coeff * dy;
        float fz = coeff * dz;

        atomic_add_f32(&frc[i*3+0], fx);
        atomic_add_f32(&frc[i*3+1], fy);
        atomic_add_f32(&frc[i*3+2], fz);
        atomic_add_f32(&frc[j*3+0], -fx);
        atomic_add_f32(&frc[j*3+1], -fy);
        atomic_add_f32(&frc[j*3+2], -fz);
    }
}

// ─── Repulsive pair force kernel (R6 component 4) ──────────────────────
//
// Computes the repulsive pair-potential force contribution:
//   F_i[a] += dE_rep/dr * (coord_j - coord_i)_a / r_ang * ANG2BOHR
//   F_j[a] -= same
//
// One workgroup per system. Spline layout matches repulsive_energy_batched.

#ifndef REP_MAX_INTERVALS
#define REP_MAX_INTERVALS 30
#endif

__kernel void force_repulsive_batched(
    const int n_atoms,
    const int batch,
    __global const float* coords,
    __global const int* species_idx,
    __global const int* spline_offsets,
    const int n_species,
    __global const float* spline_data,
    __global float* forces,
    __global const int* park          // W6b: 0 → parked replica skips force work
) {
    const int sid = get_group_id(0);
    const int lid = get_local_id(0);
    const int lsz = get_local_size(0);
    if (sid >= batch || park[sid] == 0) return;

    __global const float* crd = coords + (size_t)sid * n_atoms * 3;
    __global const int* spc = species_idx + (size_t)sid * n_atoms;
    __global float* frc = forces + (size_t)sid * n_atoms * 3;

    const int npairs = n_atoms * (n_atoms - 1) / 2;
    for (int pair_id = lid; pair_id < npairs; pair_id += lsz) {
        int i = 0, j = 0, acc = 0, found = 0;
        for (int ii = 0; ii < n_atoms - 1 && !found; ++ii) {
            int n_j = n_atoms - 1 - ii;
            if (acc + n_j > pair_id) {
                i = ii; j = ii + 1 + (pair_id - acc); found = 1;
            }
            acc += n_j;
        }
        if (!found) continue;

        int si = spc[i], sj = spc[j];
        int off_idx = si * n_species + sj;
        int offset = spline_offsets[off_idx];
        if (offset < 0) continue;

        float dx = crd[j*3+0] - crd[i*3+0];
        float dy = crd[j*3+1] - crd[i*3+1];
        float dz = crd[j*3+2] - crd[i*3+2];
        float r = sqrt(dx*dx + dy*dy + dz*dz);

        __global const float* sd = spline_data + offset;
        int n_int = as_int(sd[0]);
        float cutoff = sd[1];
        if (r >= cutoff || r < 1.0e-6f) continue;

        float exp_a = sd[2], exp_b = sd[3];
        __global const float* x_start = sd + 5;
        __global const float* sp_coeffs = sd + 5 + REP_MAX_INTERVALS;
        __global const float* sp_last = sd + 5 + REP_MAX_INTERVALS + (REP_MAX_INTERVALS - 1) * 4;

        float de_val = 0.0f;

        if (r < x_start[0]) {
            de_val = -exp_a * exp(-exp_a * r + exp_b);
        } else if (r >= x_start[n_int - 1]) {
            float dr = r - x_start[n_int - 1];
            de_val = sp_last[1] + 2.0f*sp_last[2]*dr + 3.0f*sp_last[3]*dr*dr
                  + 4.0f*sp_last[4]*dr*dr*dr + 5.0f*sp_last[5]*dr*dr*dr*dr;
        } else {
            int lo = 0, hi = n_int - 1;
            while (hi - lo > 1) {
                int mid = (lo + hi) / 2;
                if (x_start[mid] <= r) lo = mid; else hi = mid;
            }
            float dr = r - x_start[lo];
            __global const float* c = sp_coeffs + lo * 4;
            de_val = c[1] + 2.0f*c[2]*dr + 3.0f*c[3]*dr*dr;
        }

        if (de_val == 0.0f) continue;
        float de_ang = de_val * ANG2BOHR_F;
        float inv_r = 1.0f / r;
        float fx = de_ang * dx * inv_r;
        float fy = de_ang * dy * inv_r;
        float fz = de_ang * dz * inv_r;

        atomic_add_f32(&frc[i*3+0], fx);
        atomic_add_f32(&frc[i*3+1], fy);
        atomic_add_f32(&frc[i*3+2], fz);
        atomic_add_f32(&frc[j*3+0], -fx);
        atomic_add_f32(&frc[j*3+1], -fy);
        atomic_add_f32(&frc[j*3+2], -fz);
    }
}

// ═══ FIRE dynamics — device-resident (D13) ════════════════════════════
//
// Positions, velocities, forces and the constraint live on the device.
// The HOST orchestrates: per step it enqueues `fire_reduce_batched`,
// reads back 4·batch floats, makes the adaptivity decisions in f64
// (dt, α, n_pos, park/reset — the decision quantities), uploads
// 4·batch control floats, and enqueues `fire_apply_batched`. No force
// array or coordinate array ever crosses PCIe inside the loop.
//
// stat[4*sid] = {P = F·v, ‖v‖², ‖F‖², max|F|(unfrozen)}
// ctl [4*sid] = {dt, alpha, mode, _pad};  mode: 0=normal, 1=parked
//               (v=0, x untouched), 2=v-reset (v←0 then normal update).
//
// Distance constraint |x_cj − x_ci| = d (gc=constraint gradient r̂):
// the Lagrange reaction force MUST be projected out of F BEFORE the
// FIRE update — otherwise the stretched-bond radial force (the
// constraint's own reaction, not an optimizable force) drives v each
// step while the position projection snaps x back → energy injection.
// With equal (unit) masses and mobility m∈{0,1} (0 = frozen endpoint):
//   λ = (m_j·F_j − m_i·F_i)·r̂ / (m_i+m_j);  F_i += m_i·λ·r̂,  F_j -= m_j·λ·r̂.
// Both-mobile reduces to the old ±½(F_j−F_i)·r̂ split; a frozen endpoint's
// force is a wall reaction and must not drive the mobile endpoint (R4).
// Position projection uses the positional split w_i+w_j=1 instead.
// The convergence test and P must use these PROJECTED forces, and frozen
// atoms are excluded from P, ‖v‖², ‖F‖² and max|F| entirely (R4).

// Per-replica constraint geometry: returns unit bond vector and the
// mobility-weighted radial reaction rate f_r = (m_j·F_j − m_i·F_i)·r̂/(m_i+m_j)
// (out params via pointers). For both-mobile endpoints this is the old
// ½(F_j−F_i)·r̂; for a frozen endpoint the immobile atom's force is a wall
// reaction and must NOT drive the mobile endpoint (R4): m_i=0 → f_r=F_j·r̂.
inline float3 constr_axis(
    __global const float* xa, int ci, int cj,
    __global const float* fb, float mi, float mj, float ms,
    float* f_r
) {
    float3 u;
    u.x = xa[3*cj] - xa[3*ci];
    u.y = xa[3*cj+1] - xa[3*ci+1];
    u.z = xa[3*cj+2] - xa[3*ci+2];
    float r = sqrt(u.x*u.x + u.y*u.y + u.z*u.z);
    if (r < 1.0e-12f) { *f_r = 0.0f; return (float3)(0.0f); }
    u /= r;
    float fi = fb[3*ci]*u.x + fb[3*ci+1]*u.y + fb[3*ci+2]*u.z;
    float fj = fb[3*cj]*u.x + fb[3*cj+1]*u.y + fb[3*cj+2]*u.z;
    *f_r = (mj*fj - mi*fi) / ms;
    return u;
}

__kernel void fire_reduce_batched(
    const int n_atoms,
    __global const float* F,        // [batch][3n]
    __global const float* V,        // [batch][3n]
    __global const float* Xa,       // [batch][3n] positions Å (for ∇g)
    __global const int* frozen,     // [n_atoms] 1 → pinned
    const int c_on, const int ci, const int cj,
    __global float* stat,           // [batch][4] {P, v², F², maxF} out
    __global float* ctl,            // [batch][4] {dt, alpha, mode, npos} in/out — W6: adapted on device
    __global const int* park,       // [batch] 0 → replica parked (uncertified SCC state)
    const float f_tol               // convergence → mode=1 (parked)
) {
    const int sid = get_group_id(0);
    const int lid = get_local_id(0);
    const int lsz = get_local_size(0);
    const int n3 = 3 * n_atoms;
    __global const float* fb = F + (size_t)sid * n3;
    __global const float* vb = V + (size_t)sid * n3;
    __global const float* xa = Xa + (size_t)sid * n3;
    __local float red[4 * 256];
    __local float3 l_u;
    __local float  l_fr, l_wi, l_wj;

    // constraint geometry (one thread) — projected radial force on ci/cj.
    // mi,mj ∈ {0,1} = endpoint mobility; wi,wj = positional split (sum 1).
    if (lid == 0) {
        float mi = frozen[ci] ? 0.0f : 1.0f, mj = frozen[cj] ? 0.0f : 1.0f;
        float ms = mi + mj;
        l_wi = (ms > 0.0f) ? mi / ms : 0.0f;
        l_wj = (ms > 0.0f) ? mj / ms : 0.0f;
        l_fr = 0.0f; l_u = (float3)(0.0f);
        if (c_on && ms > 0.0f) l_u = constr_axis(xa, ci, cj, fb, mi, mj, ms, &l_fr);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float3 u = l_u; const float fr = l_fr;
    const float wi = l_wi, wj = l_wj;
    (void)wi; (void)wj;   // position-split weights unused in the reduce pass

    float p = 0.0f, v2 = 0.0f, f2 = 0.0f, mf = 0.0f;
    for (int a = lid; a < n_atoms; a += lsz) {
        if (frozen[a]) continue;   // frozen DOF: v=0, x fixed — exclude from P, v², F², maxF (R4)
        float fx = fb[3*a], fy = fb[3*a+1], fz = fb[3*a+2];
        // projected forces at the constrained endpoints (unfrozen → m=1)
        if (c_on && a == ci) { fx += fr*u.x; fy += fr*u.y; fz += fr*u.z; }
        if (c_on && a == cj) { fx -= fr*u.x; fy -= fr*u.y; fz -= fr*u.z; }
        float vx = vb[3*a], vy = vb[3*a+1], vz = vb[3*a+2];
        p  += fx*vx + fy*vy + fz*vz;
        v2 += vx*vx + vy*vy + vz*vz;
        f2 += fx*fx + fy*fy + fz*fz;
        mf = fmax(mf, fmax(fabs(fx), fmax(fabs(fy), fabs(fz))));
    }
    red[lid] = p; red[lsz + lid] = v2; red[2*lsz + lid] = f2; red[3*lsz + lid] = mf;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = lsz >> 1; off > 0; off >>= 1) {
        if (lid < off) {
            red[lid]          += red[lid + off];
            red[lsz + lid]    += red[lsz + lid + off];
            red[2*lsz + lid]  += red[2*lsz + lid + off];
            red[3*lsz + lid]   = fmax(red[3*lsz + lid], red[3*lsz + lid + off]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        const float pp = red[0], mf = red[3*lsz];
        stat[4*sid+0] = pp; stat[4*sid+1] = red[lsz];
        stat[4*sid+2] = red[2*lsz]; stat[4*sid+3] = mf;
        // W6: FIRE adaptation on device — the host no longer round-trips
        // ctl. Constants match the CPU reference (hbond_ref.rs / the old
        // host loop): N_MIN=10, F_INC=1.1, F_DEC=0.7, F_ALPHA=0.95,
        // ALPHA_START=0.1, DT_MAX=5.0.
        float dt = ctl[4*sid], alpha = ctl[4*sid+1], npos = ctl[4*sid+3];
        float mode = 0.0f;
        if (mf < f_tol || park[sid] == 0) {          // converged / uncertified → park
            mode = 1.0f; npos = 0.0f;
        } else if (pp > 0.0f) {                       // downhill
            npos += 1.0f;
            if (npos > 10.0f) { dt = fmin(dt * 1.1f, 5.0f); alpha *= 0.95f; }
        } else {                                      // uphill → v-reset step
            npos = 0.0f; dt *= 0.7f; alpha = 0.1f; mode = 2.0f;
        }
        ctl[4*sid]   = dt;
        ctl[4*sid+1] = alpha;   // TRUE alpha — mode-2 masking happens in apply
        ctl[4*sid+2] = mode;
        ctl[4*sid+3] = npos;
    }
}

__kernel void fire_apply_batched(
    const int n_atoms,
    __global float* V,            // [batch][3n] velocities, in/out
    __global const float* F,      // [batch][3n] forces
    __global float* Xa,           // [batch][3n] positions Å, in/out
    __global float* Xb,           // [batch][3n] positions Bohr, out
    __global const int* frozen,   // [n_atoms] 1 → pinned
    __global const float* ctl,    // [batch][4] {dt, alpha, mode, _}
    __global const float* stat,   // [batch][4] {P, v², F², maxF}
    const int c_on,               // 1 → distance constraint active
    const int ci, const int cj,   // constrained atom pair (template idx)
    __global const float* cd,     // [batch] target distance (Å)
    const float vmax, const float dmax
) {
    const int sid = get_group_id(0);
    const int lid = get_local_id(0);
    const int lsz = get_local_size(0);
    const int n3 = 3 * n_atoms;
    __global float* vb = V + (size_t)sid * n3;
    __global const float* fb = F + (size_t)sid * n3;
    __global float* xa = Xa + (size_t)sid * n3;
    __global float* xb = Xb + (size_t)sid * n3;

    const float dt = ctl[4*sid];
    // ctl holds TRUE alpha; a v-reset step (mode 2) uses alpha_eff=0 so the
    // mix term vanishes — matches the old host code which uploaded 0 while
    // keeping fire_alpha for the next step's adaptation (W6).
    const float alpha = (ctl[4*sid+2] > 1.5f) ? 0.0f : ctl[4*sid+1];
    const int mode = (int)(ctl[4*sid+2] + 0.5f);
    if (mode == 1) {                                   // parked/converged
        for (int i = lid; i < n3; i += lsz) vb[i] = 0.0f;
        return;
    }
    // mode 2 (v-reset after P≤0): host sets alpha=0 → mix term vanishes;
    // we still must zero v so it does not carry over.
    const float vnorm = sqrt(stat[4*sid+1]);
    const float fnorm = sqrt(fmax(stat[4*sid+2], 1.0e-24f));
    const float mix_s = alpha * vnorm / fnorm;

    // constraint geometry (pre-move positions — same as reduce saw)
    __local float3 l_u;
    __local float  l_fr, l_wi, l_wj;
    if (lid == 0) {
        float mi = frozen[ci] ? 0.0f : 1.0f, mj = frozen[cj] ? 0.0f : 1.0f;
        float ms = mi + mj;
        l_wi = (ms > 0.0f) ? mi / ms : 0.0f;
        l_wj = (ms > 0.0f) ? mj / ms : 0.0f;
        l_fr = 0.0f; l_u = (float3)(0.0f);
        if (c_on && ms > 0.0f) l_u = constr_axis(xa, ci, cj, fb, mi, mj, ms, &l_fr);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float3 u = l_u; const float fr = l_fr;
    const float wi = l_wi, wj = l_wj;

    for (int a = lid; a < n_atoms; a += lsz) {
        if (frozen[a]) {
            vb[3*a] = vb[3*a+1] = vb[3*a+2] = 0.0f;    // pinned: v=0, x fixed
            xb[3*a]   = xa[3*a]   * ANG2BOHR_F;        // keep Bohr copy current
            xb[3*a+1] = xa[3*a+1] * ANG2BOHR_F;
            xb[3*a+2] = xa[3*a+2] * ANG2BOHR_F;
            continue;
        }
        // force with the constraint reaction projected out (unfrozen → m=1)
        float3 fe = (float3)(fb[3*a], fb[3*a+1], fb[3*a+2]);
        if (c_on && a == ci) fe += fr * u;
        if (c_on && a == cj) fe -= fr * u;
        float v[3], d[3];
        for (int c = 0; c < 3; ++c) {
            int k = 3*a + c;
            float fc = (c == 0) ? fe.x : (c == 1) ? fe.y : fe.z;
            float vv = (mode == 2) ? 0.0f : vb[k];
            // R3: kick–drift semi-implicit Euler matching the CPU reference
            // (examples/hbond_ref.rs): mix → kick → |v| cap → x += v·dt.
            // The old extra +½F·dt² here double-counted the acceleration
            // (dx = v·dt + 1.5·F·dt² with zero old velocity).
            vv = (1.0f - alpha) * vv + mix_s * fc;   // FIRE mix
            vv += fc * dt;                            // kick
            vv = clamp(vv, -vmax, vmax);             // per-component |v| cap
            v[c] = vv;
            d[c] = vv * dt;                           // drift with NEW velocity
        }
        float dnorm = sqrt(d[0]*d[0] + d[1]*d[1] + d[2]*d[2]);
        float dsc = (dnorm > dmax) ? dmax / dnorm : 1.0f;   // |Δx| cap (Å)
        for (int c = 0; c < 3; ++c) {
            int k = 3*a + c;
            vb[k] = v[c] * dsc;    // disp cap scales stored v back (CPU ref)
            float x = xa[k] + dsc * d[c];
            xa[k] = x;
            xb[k] = x * ANG2BOHR_F;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

    // Position + velocity projection onto the constraint surface
    // |x_cj − x_ci| = cd[sid] — single constraint, closed form (no SHAKE
    // iteration needed). Same weighting as the force projection.
    if (c_on && lid == 0) {
        float rx = xa[3*cj]   - xa[3*ci];
        float ry = xa[3*cj+1] - xa[3*ci+1];
        float rz = xa[3*cj+2] - xa[3*ci+2];
        float r = sqrt(rx*rx + ry*ry + rz*rz);
        if (r > 1.0e-12f && (wi + wj) > 0.0f) {
            float g = (r - cd[sid]) / r;          // constraint violation /r
            xa[3*ci]   += wi * g * rx;  xa[3*ci+1] += wi * g * ry;  xa[3*ci+2] += wi * g * rz;
            xa[3*cj]   -= wj * g * rx;  xa[3*cj+1] -= wj * g * ry;  xa[3*cj+2] -= wj * g * rz;
            xb[3*ci] = xa[3*ci]*ANG2BOHR_F; xb[3*ci+1] = xa[3*ci+1]*ANG2BOHR_F; xb[3*ci+2] = xa[3*ci+2]*ANG2BOHR_F;
            xb[3*cj] = xa[3*cj]*ANG2BOHR_F; xb[3*cj+1] = xa[3*cj+1]*ANG2BOHR_F; xb[3*cj+2] = xa[3*cj+2]*ANG2BOHR_F;
            float ux = rx / r, uy = ry / r, uz = rz / r;
            float vr = (vb[3*cj]-vb[3*ci])*ux + (vb[3*cj+1]-vb[3*ci+1])*uy + (vb[3*cj+2]-vb[3*ci+2])*uz;
            vb[3*ci]   += wi * vr * ux;  vb[3*ci+1] += wi * vr * uy;  vb[3*ci+2] += wi * vr * uz;
            vb[3*cj]   -= wj * vr * ux;  vb[3*cj+1] -= wj * vr * uy;  vb[3*cj+2] -= wj * vr * uz;
        }
    }
}
