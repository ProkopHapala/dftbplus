// ============================================================================
// omm.cl — Device-resident Matrix-Free GPU OMM + Register-Blocked Overlap GEMM
//
// Features:
//   - Pure f32 bulk arithmetic, ZERO cl_khr_fp64, ZERO global atomics
//   - Dekker double-float (df64 = float2(hi, lo) via hardware fma) for scalar
//     CG and quartic line-search reductions (~14 decimal digits on gaming GPUs!)
//   - Register-blocked 64x64 (4x4 per thread, 16x16 WG, 8.3 KiB __local) GEMM
//     with symmetric upper-triangle mode (sym=1) for O = C^T S C, H_c = C^T H C
//   - 100% device-resident OMM CG loop (only 64 partial scalars read back!)
//   - Device-resident Newton-Schulz O^-1 and M_HS Mulliken charge extraction
// ============================================================================

#ifndef OMM_MTILE
#define OMM_MTILE 32
#endif
#ifndef OMM_BTILE
#define OMM_BTILE 16
#endif
#ifndef OMM_RED_WGS
#define OMM_RED_WGS 64
#endif
#ifndef OMM_RED_LWS
#define OMM_RED_LWS 256
#endif
// Reduction precision selector:
//   0 = pure f32 (fastest, standard single precision)
//   1 = Dekker df64 (float2 hi+lo via pure f32 FMA, ~14 digits, no cl_khr_fp64)
//   2 = native f64 (requires cl_khr_fp64; ~32x slower ALU on consumer gaming GPUs)
#ifndef OMM_RED_PREC
#define OMM_RED_PREC 1
#endif

#if OMM_RED_PREC == 2
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef double red_t;
#define RED_ZERO 0.0
inline red_t red_add(red_t a, red_t b) { return a + b; }
inline red_t red_prod(float a, float b) { return (double)a * (double)b; }
inline float2 red_to_f2(red_t a) {
    float hi = (float)a;
    float lo = (float)(a - (double)hi);
    return (float2)(hi, lo);
}
inline float red_to_f32(red_t a) { return (float)a; }
#elif OMM_RED_PREC == 0
typedef float red_t;
#define RED_ZERO 0.0f
inline red_t red_add(red_t a, red_t b) { return a + b; }
inline red_t red_prod(float a, float b) { return a * b; }
inline float2 red_to_f2(red_t a) { return (float2)(a, 0.0f); }
inline float red_to_f32(red_t a) { return a; }
#else
// ─── Dekker Double-Float (df64) primitives using pure IEEE-754 f32 FMA ──────
inline float2 df_two_sum(float a, float b) {
    float s = a + b;
    float v = s - a;
    float e = (a - (s - v)) + (b - v);
    return (float2)(s, e);
}

inline float2 df_quick_two_sum(float a, float b) {
    float s = a + b;
    float e = b - (s - a);
    return (float2)(s, e);
}

inline float2 df_add(float2 a, float2 b) {
    float2 s = df_two_sum(a.x, b.x);
    float2 t = df_two_sum(a.y, b.y);
    s.y += t.x;
    s = df_quick_two_sum(s.x, s.y);
    s.y += t.y;
    return df_quick_two_sum(s.x, s.y);
}

inline float2 df_prod(float a, float b) {
    float p = a * b;
    float e = fma(a, b, -p);
    return (float2)(p, e);
}

typedef float2 red_t;
#define RED_ZERO ((float2)(0.0f, 0.0f))
inline red_t red_add(red_t a, red_t b) { return df_add(a, b); }
inline red_t red_prod(float a, float b) { return df_prod(a, b); }
inline float2 red_to_f2(red_t a) { return a; }
inline float red_to_f32(red_t a) { return a.x + a.y; }
#endif

// ============================================================================
// 0. Device-resident H_scc update & diagonal preconditioner (ZERO PCIe upload
//    of H_scc or inv_diag inside SCC loop — only n_atom floats of V_atom!)
// ============================================================================
__kernel void omm_update_hscc_and_precond(
    const uint nblock_hs,
    const float sigma,
    __global const uint*  block_row,
    __global const uint*  col_idx,
    __global const uchar* atom_n_orb,
    __global const float* H0_val,
    __global const float* S_val,
    __global const float* V_atom,
    __global float*       H_scc_val,
    __global float*       inv_diag
) {
    const size_t gid = get_global_id(0);
    if (gid >= (size_t)nblock_hs * 16) return;
    const uint b    = (uint)(gid >> 4);
    const uint lane = (uint)(gid & 15);
    const uint r    = lane >> 2;
    const uint c    = lane & 3;
    const uint i    = block_row[b];
    const uint j    = col_idx[b];
    const uint ni   = (uint)atom_n_orb[i];
    const uint nj   = (uint)atom_n_orb[j];

    const float h0 = H0_val[gid];
    float h_val = h0;
    if (r < ni && c < nj) {
        const float avg_v = 0.5f * (V_atom[i] + V_atom[j]);
        h_val = fma(avg_v, S_val[gid], h0);
    }
    H_scc_val[gid] = h_val;

    if (i == j && r == c) {
        const uint orb = i * 4 + r;
        inv_diag[orb] = (r < ni) ? (1.0f / fmax(0.25f, sigma - h_val)) : 0.0f;
    }
}

__kernel void omm_build_precond(
    const uint n_atom,
    const float sigma,
    __global const uint*  diag_block,
    __global const uchar* atom_n_orb,
    __global const float* H_scc_val,
    __global float*       inv_diag
) {
    const uint orb = get_global_id(0);
    if (orb >= n_atom * 4) return;
    const uint i  = orb >> 2;
    const uint r  = orb & 3;
    const uint ni = (uint)atom_n_orb[i];
    if (r < ni) {
        const uint bd = diag_block[i];
        const float h_rr = H_scc_val[(size_t)bd * 16 + r * 4 + r];
        inv_diag[orb] = 1.0f / fmax(0.25f, sigma - h_rr);
    } else {
        inv_diag[orb] = 0.0f;
    }
}

// ============================================================================
// 1. Ultra-sparse real BSR4 SpMM: computes BOTH
//      HX = (H - sigma*S) * X   and   SX = S * X
//    in ONE pass over exact M_HS! (~2.1 KiB __local, 100% coalesced across k)
//    2-column register reuse: 128 threads process 64 orbital columns per WG!
// ============================================================================
__attribute__((reqd_work_group_size(4 * OMM_MTILE, 1, 1)))
__kernel void omm_bsr4_hs_spmm(
    const uint n_atom,
    const uint n_occ,
    const float sigma,
    __global const uint*  row_ptr,
    __global const uint*  col_idx,
    __global const uchar* atom_n_orb,
    __global const float* H_val,
    __global const float* S_val,
    __global const float* X,
    __global float*       HX,
    __global float*       SX
) {
    const uint i   = get_group_id(0);
    const uint k0  = get_group_id(1) * (2 * OMM_MTILE);
    const uint lid = get_local_id(0);
    if (i >= n_atom) return;

    const uint r    = lid / OMM_MTILE;
    const uint tk   = lid - r * OMM_MTILE;
    const uint col0 = k0 + tk;
    const uint col1 = col0 + OMM_MTILE;
    const bool phys = (r < (uint)atom_n_orb[i]);
    const bool l0   = phys && (col0 < n_occ);
    const bool l1   = phys && (col1 < n_occ);

    const uint b_beg = row_ptr[i];
    const uint b_end = row_ptr[i + 1];

    __local uint  l_col[OMM_BTILE];
    __local float l_H[OMM_BTILE * 16];
    __local float l_S[OMM_BTILE * 16];

    float ah0 = 0.0f, as0 = 0.0f;
    float ah1 = 0.0f, as1 = 0.0f;

    for (uint b0 = b_beg; b0 < b_end; b0 += OMM_BTILE) {
        const uint nb = min((uint)OMM_BTILE, b_end - b0);
        if (lid < nb) l_col[lid] = col_idx[b0 + lid];
        const uint n_el = nb * 16;
        for (uint t = lid; t < n_el; t += 4 * OMM_MTILE) {
            l_H[t] = H_val[b0 * 16 + t];
            l_S[t] = S_val[b0 * 16 + t];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (l0 && l1) {
            for (uint kb = 0; kb < nb; ++kb) {
                const uint j = l_col[kb];
                const uint off = kb * 16 + r * 4;
                const float h0 = l_H[off + 0], h1 = l_H[off + 1], h2 = l_H[off + 2], h3 = l_H[off + 3];
                const float s0 = l_S[off + 0], s1 = l_S[off + 1], s2 = l_S[off + 2], s3 = l_S[off + 3];

                const size_t xb0 = (size_t)(j * 4) * n_occ + col0;
                const float x0 = X[xb0], x1 = X[xb0 + n_occ], x2 = X[xb0 + 2 * n_occ], x3 = X[xb0 + 3 * n_occ];
                ah0 = fma(h0, x0, fma(h1, x1, fma(h2, x2, fma(h3, x3, ah0))));
                as0 = fma(s0, x0, fma(s1, x1, fma(s2, x2, fma(s3, x3, as0))));

                const size_t xb1 = xb0 + OMM_MTILE;
                const float y0 = X[xb1], y1 = X[xb1 + n_occ], y2 = X[xb1 + 2 * n_occ], y3 = X[xb1 + 3 * n_occ];
                ah1 = fma(h0, y0, fma(h1, y1, fma(h2, y2, fma(h3, y3, ah1))));
                as1 = fma(s0, y0, fma(s1, y1, fma(s2, y2, fma(s3, y3, as1))));
            }
        } else if (l0) {
            for (uint kb = 0; kb < nb; ++kb) {
                const uint j = l_col[kb];
                const uint off = kb * 16 + r * 4;
                const size_t xb0 = (size_t)(j * 4) * n_occ + col0;
                const float x0 = X[xb0], x1 = X[xb0 + n_occ], x2 = X[xb0 + 2 * n_occ], x3 = X[xb0 + 3 * n_occ];
                ah0 = fma(l_H[off+0], x0, fma(l_H[off+1], x1, fma(l_H[off+2], x2, fma(l_H[off+3], x3, ah0))));
                as0 = fma(l_S[off+0], x0, fma(l_S[off+1], x1, fma(l_S[off+2], x2, fma(l_S[off+3], x3, as0))));
            }
        } else if (l1) {
            for (uint kb = 0; kb < nb; ++kb) {
                const uint j = l_col[kb];
                const uint off = kb * 16 + r * 4;
                const size_t xb1 = (size_t)(j * 4) * n_occ + col1;
                const float y0 = X[xb1], y1 = X[xb1 + n_occ], y2 = X[xb1 + 2 * n_occ], y3 = X[xb1 + 3 * n_occ];
                ah1 = fma(l_H[off+0], y0, fma(l_H[off+1], y1, fma(l_H[off+2], y2, fma(l_H[off+3], y3, ah1))));
                as1 = fma(l_S[off+0], y0, fma(l_S[off+1], y1, fma(l_S[off+2], y2, fma(l_S[off+3], y3, as1))));
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const size_t row_base = (size_t)(i * 4 + r) * n_occ;
    if (col0 < n_occ) {
        HX[row_base + col0] = phys ? fma(-sigma, as0, ah0) : 0.0f;
        SX[row_base + col0] = phys ? as0 : 0.0f;
    }
    if (col1 < n_occ) {
        HX[row_base + col1] = phys ? fma(-sigma, as1, ah1) : 0.0f;
        SX[row_base + col1] = phys ? as1 : 0.0f;
    }
}

// ============================================================================
// 2. Reusable Register-Blocked 64x64 Overlap GEMM:
//      C[M x N] = A^T[M x K] * B[K x N]   (A is [K x M], B is [K x N])
//
//    16x16 WG (256 threads), 4x4 register block per thread (16 FMAs / 8 loads),
//    8.3 KiB __local (padded stride 65 -> zero bank conflicts), 100% coalesced!
//    When sym == 1 (M == N, C symmetric): computes ONLY upper-triangle 64x64
//    tiles and mirrors off-diagonal tiles -> ~2x fewer FLOPs & DRAM reads!
// ============================================================================
__attribute__((reqd_work_group_size(16, 16, 1)))
__kernel void omm_gemm_at_b_64x64(
    const uint M,
    const uint N,
    const uint K,
    const uint sym,
    __global const float* A,
    __global const float* B,
    __global float*       C
) {
    const uint tile_c = get_group_id(0);
    const uint tile_r = get_group_id(1);
    if (sym && tile_c < tile_r) return;

    const uint tx  = get_local_id(0); // 0..15
    const uint ty  = get_local_id(1); // 0..15
    const uint lid = ty * 16 + tx;    // 0..255

    const uint r_base_wg = tile_r * 64;
    const uint c_base_wg = tile_c * 64;

    __local float As[16][65];
    __local float Bs[16][65];

    float acc[4][4];
    for (int m = 0; m < 4; ++m)
        for (int n = 0; n < 4; ++n)
            acc[m][n] = 0.0f;

    // Coalesced loader indices: k_ld in 0..15, col_ld = (lid & 15) * 4 in 0..60
    const uint k_ld = lid >> 4;
    const uint j_ld = (lid & 15) * 4;

    for (uint k0 = 0; k0 < K; k0 += 16) {
        const uint k = k0 + k_ld;
        if (k < K) {
            const size_t a_row = (size_t)k * M + r_base_wg + j_ld;
            const size_t b_row = (size_t)k * N + c_base_wg + j_ld;
            for (uint u = 0; u < 4; ++u) {
                const uint r_g = r_base_wg + j_ld + u;
                const uint c_g = c_base_wg + j_ld + u;
                As[k_ld][j_ld + u] = (r_g < M) ? A[a_row + u] : 0.0f;
                Bs[k_ld][j_ld + u] = (c_g < N) ? B[b_row + u] : 0.0f;
            }
        } else {
            for (uint u = 0; u < 4; ++u) {
                As[k_ld][j_ld + u] = 0.0f;
                Bs[k_ld][j_ld + u] = 0.0f;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (uint p = 0; p < 16; ++p) {
            const float a0 = As[p][ty * 4 + 0];
            const float a1 = As[p][ty * 4 + 1];
            const float a2 = As[p][ty * 4 + 2];
            const float a3 = As[p][ty * 4 + 3];
            const float b0 = Bs[p][tx * 4 + 0];
            const float b1 = Bs[p][tx * 4 + 1];
            const float b2 = Bs[p][tx * 4 + 2];
            const float b3 = Bs[p][tx * 4 + 3];

            acc[0][0] = fma(a0, b0, acc[0][0]); acc[0][1] = fma(a0, b1, acc[0][1]);
            acc[0][2] = fma(a0, b2, acc[0][2]); acc[0][3] = fma(a0, b3, acc[0][3]);
            acc[1][0] = fma(a1, b0, acc[1][0]); acc[1][1] = fma(a1, b1, acc[1][1]);
            acc[1][2] = fma(a1, b2, acc[1][2]); acc[1][3] = fma(a1, b3, acc[1][3]);
            acc[2][0] = fma(a2, b0, acc[2][0]); acc[2][1] = fma(a2, b1, acc[2][1]);
            acc[2][2] = fma(a2, b2, acc[2][2]); acc[2][3] = fma(a2, b3, acc[2][3]);
            acc[3][0] = fma(a3, b0, acc[3][0]); acc[3][1] = fma(a3, b1, acc[3][1]);
            acc[3][2] = fma(a3, b2, acc[3][2]); acc[3][3] = fma(a3, b3, acc[3][3]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    for (uint m = 0; m < 4; ++m) {
        const uint r = r_base_wg + ty * 4 + m;
        if (r >= M) continue;
        for (uint n = 0; n < 4; ++n) {
            const uint c = c_base_wg + tx * 4 + n;
            if (c >= N) continue;
            const float val = acc[m][n];
            C[(size_t)r * N + c] = val;
            if (sym && tile_c > tile_r) {
                C[(size_t)c * M + r] = val;
            }
        }
    }
}

// ============================================================================
// 3. Register-Blocked 64x64 GEMM / Fused OMM Gradient:
//      mode == 0: Out[M x N] = HC[M x K] * O_mat[K x N]
//      mode == 1: Out[M x N] = HC[M x K] * (2I - O_mat)[K x N] - SC[M x K] * Hc_mat[K x N]
//      mode == 2: Out[M x N] = HC[M x K] * (2I - O_mat)[K x N]   (for Newton-Schulz Z*(2I - O*Z)!)
//    Same 16x16 WG, 4x4 register block/thread, only 8.3 KiB __local!
// ============================================================================
__attribute__((reqd_work_group_size(16, 16, 1)))
__kernel void omm_grad_or_gemm_64x64(
    const uint M,
    const uint N,
    const uint K,
    const uint mode,
    __global const float* HC,
    __global const float* SC,
    __global const float* O_mat,
    __global const float* Hc_mat,
    __global float*       Out
) {
    const uint tile_c = get_group_id(0);
    const uint tile_r = get_group_id(1);
    const uint tx  = get_local_id(0);
    const uint ty  = get_local_id(1);
    const uint lid = ty * 16 + tx;

    const uint r_base_wg = tile_r * 64;
    const uint c_base_wg = tile_c * 64;

    // As[64][17]: row-major [64 rows x 16 K], padded stride 17
    // Bs[16][65]: [16 K x 64 cols], padded stride 65
    __local float As[64][17];
    __local float Bs[16][65];

    float acc[4][4];
    for (int m = 0; m < 4; ++m)
        for (int n = 0; n < 4; ++n)
            acc[m][n] = 0.0f;

    // Loader for As (64 x 16 = 1024 floats): a_r = (lid >> 4)*4 + 0..3?
    // Better: A is [M x K] row-major -> consecutive K is contiguous!
    // lid = (a_r_grp * 16 + a_k) with 4 rows per thread: a_k = lid & 15, a_r0 = (lid >> 4) * 4
    const uint a_k  = lid & 15;
    const uint a_r0 = (lid >> 4) * 4;
    // Loader for Bs (16 x 64 = 1024 floats): B is [K x N] row-major -> consecutive N is contiguous!
    const uint b_k  = lid >> 4;
    const uint b_c0 = (lid & 15) * 4;

    for (uint k0 = 0; k0 < K; k0 += 16) {
        // Phase A: + HC * (mode==0 ? O_mat : (2I - O_mat))
        const uint kg_a = k0 + a_k;
        for (uint u = 0; u < 4; ++u) {
            const uint rg = r_base_wg + a_r0 + u;
            As[a_r0 + u][a_k] = (rg < M && kg_a < K) ? HC[(size_t)rg * K + kg_a] : 0.0f;
        }
        const uint kg_b = k0 + b_k;
        for (uint u = 0; u < 4; ++u) {
            const uint cg = c_base_wg + b_c0 + u;
            float v = (kg_b < K && cg < N) ? O_mat[(size_t)kg_b * N + cg] : 0.0f;
            if (mode != 0) {
                v = ((kg_b == cg && kg_b < K) ? 2.0f : 0.0f) - v;
            }
            Bs[b_k][b_c0 + u] = v;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (uint p = 0; p < 16; ++p) {
            const float a0 = As[ty * 4 + 0][p];
            const float a1 = As[ty * 4 + 1][p];
            const float a2 = As[ty * 4 + 2][p];
            const float a3 = As[ty * 4 + 3][p];
            const float b0 = Bs[p][tx * 4 + 0];
            const float b1 = Bs[p][tx * 4 + 1];
            const float b2 = Bs[p][tx * 4 + 2];
            const float b3 = Bs[p][tx * 4 + 3];

            acc[0][0] = fma(a0, b0, acc[0][0]); acc[0][1] = fma(a0, b1, acc[0][1]);
            acc[0][2] = fma(a0, b2, acc[0][2]); acc[0][3] = fma(a0, b3, acc[0][3]);
            acc[1][0] = fma(a1, b0, acc[1][0]); acc[1][1] = fma(a1, b1, acc[1][1]);
            acc[1][2] = fma(a1, b2, acc[1][2]); acc[1][3] = fma(a1, b3, acc[1][3]);
            acc[2][0] = fma(a2, b0, acc[2][0]); acc[2][1] = fma(a2, b1, acc[2][1]);
            acc[2][2] = fma(a2, b2, acc[2][2]); acc[2][3] = fma(a2, b3, acc[2][3]);
            acc[3][0] = fma(a3, b0, acc[3][0]); acc[3][1] = fma(a3, b1, acc[3][1]);
            acc[3][2] = fma(a3, b2, acc[3][2]); acc[3][3] = fma(a3, b3, acc[3][3]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Phase B (mode == 1 only): - SC * Hc_mat (reuses same 8.3 KiB __local!)
        if (mode == 1) {
            for (uint u = 0; u < 4; ++u) {
                const uint rg = r_base_wg + a_r0 + u;
                As[a_r0 + u][a_k] = (rg < M && kg_a < K) ? SC[(size_t)rg * K + kg_a] : 0.0f;
            }
            for (uint u = 0; u < 4; ++u) {
                const uint cg = c_base_wg + b_c0 + u;
                Bs[b_k][b_c0 + u] = (kg_b < K && cg < N) ? Hc_mat[(size_t)kg_b * N + cg] : 0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            for (uint p = 0; p < 16; ++p) {
                const float a0 = -As[ty * 4 + 0][p];
                const float a1 = -As[ty * 4 + 1][p];
                const float a2 = -As[ty * 4 + 2][p];
                const float a3 = -As[ty * 4 + 3][p];
                const float b0 = Bs[p][tx * 4 + 0];
                const float b1 = Bs[p][tx * 4 + 1];
                const float b2 = Bs[p][tx * 4 + 2];
                const float b3 = Bs[p][tx * 4 + 3];

                acc[0][0] = fma(a0, b0, acc[0][0]); acc[0][1] = fma(a0, b1, acc[0][1]);
                acc[0][2] = fma(a0, b2, acc[0][2]); acc[0][3] = fma(a0, b3, acc[0][3]);
                acc[1][0] = fma(a1, b0, acc[1][0]); acc[1][1] = fma(a1, b1, acc[1][1]);
                acc[1][2] = fma(a1, b2, acc[1][2]); acc[1][3] = fma(a1, b3, acc[1][3]);
                acc[2][0] = fma(a2, b0, acc[2][0]); acc[2][1] = fma(a2, b1, acc[2][1]);
                acc[2][2] = fma(a2, b2, acc[2][2]); acc[2][3] = fma(a2, b3, acc[2][3]);
                acc[3][0] = fma(a3, b0, acc[3][0]); acc[3][1] = fma(a3, b1, acc[3][1]);
                acc[3][2] = fma(a3, b2, acc[3][2]); acc[3][3] = fma(a3, b3, acc[3][3]);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    for (uint m = 0; m < 4; ++m) {
        const uint r = r_base_wg + ty * 4 + m;
        if (r >= M) continue;
        for (uint n = 0; n < 4; ++n) {
            const uint c = c_base_wg + tx * 4 + n;
            if (c >= N) continue;
            Out[(size_t)r * N + c] = acc[m][n];
        }
    }
}

// ============================================================================
// 4. Device-resident Dekker df64 gradient norms & PR+ dot product reduction!
//    Computes partial (g2, g_dot_z, pr_num) per WG (64 WGs x 256 threads) AND
//    copies G -> G_prev in the same pass! ZERO large G download over PCIe!
//    part_out layout: 6 float2 (df64) per WG? Compact: 3 float2 per WG ->
//      part_out[wg * 3 + 0] = g2 (hi, lo)
//      part_out[wg * 3 + 1] = g_dot_z (hi, lo)
//      part_out[wg * 3 + 2] = pr_num (hi, lo)
// ============================================================================
__attribute__((reqd_work_group_size(OMM_RED_LWS, 1, 1)))
__kernel void omm_grad_dots_df64(
    const uint n_orb,
    const uint n_occ,
    const uint has_prev,
    __global const float* inv_diag,
    __global const float* G,
    __global float*       G_prev,
    __global float2*      part_out
) {
    const uint wg  = get_group_id(0);
    const uint lid = get_local_id(0);
    const size_t tot = (size_t)n_orb * n_occ;
    const size_t stride = (size_t)get_num_groups(0) * OMM_RED_LWS;

    red_t s_g2  = RED_ZERO;
    red_t s_gz  = RED_ZERO;
    red_t s_pr  = RED_ZERO;

    for (size_t gid = (size_t)wg * OMM_RED_LWS + lid; gid < tot; gid += stride) {
        const uint orb = (uint)(gid / n_occ);
        const float g  = G[gid];
        const float d  = inv_diag[orb];
        const float z  = d * g;
        s_g2 = red_add(s_g2, red_prod(g, g));
        s_gz = red_add(s_gz, red_prod(g, z));
        if (has_prev) {
            const float gp = G_prev[gid];
            s_pr = red_add(s_pr, red_prod(g - gp, z));
        }
        G_prev[gid] = g;
    }

    __local red_t l_g2[OMM_RED_LWS];
    __local red_t l_gz[OMM_RED_LWS];
    __local red_t l_pr[OMM_RED_LWS];
    l_g2[lid] = s_g2;
    l_gz[lid] = s_gz;
    l_pr[lid] = s_pr;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint s = OMM_RED_LWS >> 1; s > 0; s >>= 1) {
        if (lid < s) {
            l_g2[lid] = red_add(l_g2[lid], l_g2[lid + s]);
            l_gz[lid] = red_add(l_gz[lid], l_gz[lid + s]);
            l_pr[lid] = red_add(l_pr[lid], l_pr[lid + s]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        part_out[wg * 3 + 0] = red_to_f2(l_g2[0]);
        part_out[wg * 3 + 1] = red_to_f2(l_gz[0]);
        part_out[wg * 3 + 2] = red_to_f2(l_pr[0]);
    }
}

// ============================================================================
// 5a. Coalesced 16x16 tiled in-place symmetrizer:
//       O1 <- O1 + O1^T,  H1 <- H1 + H1^T
//     Eliminates ALL strided transpose DRAM reads in quartic & update_oh0!
// ============================================================================
__attribute__((reqd_work_group_size(16, 16, 1)))
__kernel void omm_symmetrize_o1h1(
    const uint n_occ,
    __global float* O1,
    __global float* H1
) {
    const uint tc = get_group_id(0);
    const uint tr = get_group_id(1);
    if (tc < tr) return;

    const uint tx = get_local_id(0);
    const uint ty = get_local_id(1);
    const uint r0 = tr * 16;
    const uint c0 = tc * 16;

    __local float lo_ab[16][17];
    __local float lh_ab[16][17];
    __local float lo_ba[16][17];
    __local float lh_ba[16][17];

    const uint ra = r0 + ty, ca = c0 + tx;
    const bool in_ab = (ra < n_occ && ca < n_occ);
    lo_ab[ty][tx] = in_ab ? O1[(size_t)ra * n_occ + ca] : 0.0f;
    lh_ab[ty][tx] = in_ab ? H1[(size_t)ra * n_occ + ca] : 0.0f;

    if (tc > tr) {
        const uint rb = c0 + ty, cb = r0 + tx;
        const bool in_ba = (rb < n_occ && cb < n_occ);
        lo_ba[ty][tx] = in_ba ? O1[(size_t)rb * n_occ + cb] : 0.0f;
        lh_ba[ty][tx] = in_ba ? H1[(size_t)rb * n_occ + cb] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (in_ab) {
            O1[(size_t)ra * n_occ + ca] = lo_ab[ty][tx] + lo_ba[tx][ty];
            H1[(size_t)ra * n_occ + ca] = lh_ab[ty][tx] + lh_ba[tx][ty];
        }
        if (in_ba) {
            O1[(size_t)rb * n_occ + cb] = lo_ba[ty][tx] + lo_ab[tx][ty];
            H1[(size_t)rb * n_occ + cb] = lh_ba[ty][tx] + lh_ab[tx][ty];
        }
    } else {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (in_ab) {
            O1[(size_t)ra * n_occ + ca] = lo_ab[ty][tx] + lo_ab[tx][ty];
            H1[(size_t)ra * n_occ + ca] = lh_ab[ty][tx] + lh_ab[tx][ty];
        }
    }
}

// ============================================================================
// 5b. Device-resident Quartic Line-Search Coefficients (c1, c2, c3, c4)!
//     Reads pre-symmetrized O0, H0, O1, H1, O2, H2 with 100% coalesced stride-1
//     access (ZERO strided transpose reads!) -> ~25x faster at large N_occ!
// ============================================================================
__attribute__((reqd_work_group_size(OMM_RED_LWS, 1, 1)))
__kernel void omm_quartic_coeffs_df64(
    const uint n_occ,
    __global const float* O0,
    __global const float* H0,
    __global const float* O1,
    __global const float* H1,
    __global const float* O2,
    __global const float* H2,
    __global float2*      part_out
) {
    const uint wg  = get_group_id(0);
    const uint lid = get_local_id(0);
    const size_t tot = (size_t)n_occ * n_occ;
    const size_t stride = (size_t)get_num_groups(0) * OMM_RED_LWS;

    red_t s1 = RED_ZERO;
    red_t s2 = RED_ZERO;
    red_t s3 = RED_ZERO;
    red_t s4 = RED_ZERO;

    for (size_t gid = (size_t)wg * OMM_RED_LWS + lid; gid < tot; gid += stride) {
        const uint i = (uint)(gid / n_occ);
        const uint j = (uint)(gid - (size_t)i * n_occ);

        const float o0 = O0[gid];
        const float h0 = H0[gid];
        const float o1 = O1[gid];
        const float h1 = H1[gid];
        const float o2 = O2[gid];
        const float h2 = H2[gid];
        const float two_i_m_o0 = (i == j) ? (2.0f - o0) : (-o0);

        s1 = red_add(s1, red_add(red_prod(two_i_m_o0, h1), red_prod(-o1, h0)));
        s2 = red_add(s2, red_add(red_prod(two_i_m_o0, h2), red_add(red_prod(-o1, h1), red_prod(-o2, h0))));
        s3 = red_add(s3, red_add(red_prod(-o1, h2), red_prod(-o2, h1)));
        s4 = red_add(s4, red_prod(-o2, h2));
    }

    __local red_t l1[OMM_RED_LWS];
    __local red_t l2[OMM_RED_LWS];
    __local red_t l3[OMM_RED_LWS];
    __local red_t l4[OMM_RED_LWS];
    l1[lid] = s1; l2[lid] = s2; l3[lid] = s3; l4[lid] = s4;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint s = OMM_RED_LWS >> 1; s > 0; s >>= 1) {
        if (lid < s) {
            l1[lid] = red_add(l1[lid], l1[lid + s]);
            l2[lid] = red_add(l2[lid], l2[lid + s]);
            l3[lid] = red_add(l3[lid], l3[lid + s]);
            l4[lid] = red_add(l4[lid], l4[lid + s]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        part_out[wg * 4 + 0] = red_to_f2(l1[0]);
        part_out[wg * 4 + 1] = red_to_f2(l2[0]);
        part_out[wg * 4 + 2] = red_to_f2(l3[0]);
        part_out[wg * 4 + 3] = red_to_f2(l4[0]);
    }
}

// ============================================================================
// 6. Device-resident O0, H0 polynomial update (100% coalesced 1D stride-1!):
//      O0 <- O0 + alpha*O1 + alpha^2*O2   (all inputs already symmetric!)
//      H0 <- H0 + alpha*H1 + alpha^2*H2
// ============================================================================
__kernel void omm_update_oh0(
    const uint occ2,
    const float alpha,
    __global const float* O1,
    __global const float* H1,
    __global const float* O2,
    __global const float* H2,
    __global float*       O0,
    __global float*       H0
) {
    const size_t gid = get_global_id(0);
    if (gid >= occ2) return;
    const float a2 = alpha * alpha;
    O0[gid] = fma(a2, O2[gid], fma(alpha, O1[gid], O0[gid]));
    H0[gid] = fma(a2, H2[gid], fma(alpha, H1[gid], H0[gid]));
}

// ============================================================================
// 7. Device-resident Newton-Schulz helpers for exact O^-1 & M_K / M_W!
//    Init Z0 = 2I - O0 and H_occ = H0 + sigma * O0 in one pass.
// ============================================================================
__kernel void omm_init_z0_hocc(
    const uint n_occ,
    const float sigma,
    __global const float* O0,
    __global const float* H0,
    __global float*       Z0,
    __global float*       H_occ
) {
    const uint i = get_global_id(1);
    const uint j = get_global_id(0);
    if (i >= n_occ || j >= n_occ) return;
    const size_t ij = (size_t)i * n_occ + j;
    const size_t ji = (size_t)j * n_occ + i;
    const float o = 0.5f * (O0[ij] + O0[ji]);
    const float h = 0.5f * (H0[ij] + H0[ji]);
    Z0[ij]    = ((i == j) ? 2.0f : 0.0f) - o;
    H_occ[ij] = fma(sigma, o, h);
}

__kernel void omm_scale_mat(
    const uint len,
    const float scale,
    __global const float* A,
    __global float*       Out
) {
    const size_t gid = get_global_id(0);
    if (gid >= len) return;
    Out[gid] = scale * A[gid];
}

// ============================================================================
// 8. Vector axpy / CG direction updates (fused, zero allocations)
// ============================================================================
__kernel void omm_axpy3(
    const uint len,
    const float alpha,
    __global const float* P,
    __global const float* HP,
    __global const float* SP,
    __global float*       C,
    __global float*       HC,
    __global float*       SC
) {
    const size_t gid = get_global_id(0);
    if (gid >= len) return;
    C[gid]  = fma(alpha, P[gid],  C[gid]);
    HC[gid] = fma(alpha, HP[gid], HC[gid]);
    SC[gid] = fma(alpha, SP[gid], SC[gid]);
}

__kernel void omm_cg_update_p(
    const uint n_orb,
    const uint n_occ,
    const float beta,
    __global const float* inv_diag,
    __global const float* G,
    __global float*       P
) {
    const size_t gid = get_global_id(0);
    const size_t tot = (size_t)n_orb * n_occ;
    if (gid >= tot) return;
    const uint orb = (uint)(gid / n_occ);
    const float pg = inv_diag[orb] * G[gid];
    P[gid] = fma(beta, P[gid], -pg);
}

// ============================================================================
// 8b. Localized orbitals: cut the gradient to the support of each orbital (mask 0/1, same layout as C).
//     The preconditioner is diagonal, so P and C then stay inside the support without any further cut.
// ============================================================================
__kernel void omm_mask(const uint len, __global const uchar* mask, __global float* X) {
    const size_t gid = get_global_id(0);
    if (gid < len && !mask[gid]) X[gid] = 0.0f;
}

// ============================================================================
// 9. Extract spin-summed D = 2*C*O^-1*C^T and optionally W = 2*C*O^-1*H_occ*O^-1*C^T
//    on exact M_HS blocks ONLY (100% gather-only, 0 atomics!)
//    When do_w == 0 (during SCC iterations): skips CW reads & W_hs writes!
// ============================================================================
__kernel void omm_extract_dw_hs(
    const uint nblock_hs,
    const uint n_occ,
    const uint do_w,
    __global const uint*  block_row,
    __global const uint*  col_idx,
    __global const float* C,
    __global const float* CK,
    __global const float* CW,
    __global float*       D_hs,
    __global float*       W_hs
) {
    const size_t gid = get_global_id(0);
    if (gid >= (size_t)nblock_hs * 16) return;
    const uint b    = (uint)(gid >> 4);
    const uint lane = (uint)(gid & 15);
    const uint r    = lane >> 2;
    const uint c    = lane & 3;
    const uint i    = block_row[b];
    const uint j    = col_idx[b];

    const size_t ri = (size_t)(i * 4 + r) * n_occ;
    const size_t rj = (size_t)(j * 4 + c) * n_occ;
    float sd = 0.0f;
    if (do_w) {
        float sw = 0.0f;
        for (uint k = 0; k < n_occ; ++k) {
            const float ci = C[ri + k];
            sd = fma(ci, CK[rj + k], sd);
            sw = fma(ci, CW[rj + k], sw);
        }
        D_hs[gid] = sd;
        W_hs[gid] = sw;
    } else {
        for (uint k = 0; k < n_occ; ++k) {
            sd = fma(C[ri + k], CK[rj + k], sd);
        }
        D_hs[gid] = sd;
    }
}

// ============================================================================
// 10. Device-resident Mulliken charges on exact M_HS (1 warp/atom, 0 atomics!)
//     q[i] = sum_{j in N(i)} sum_{k=0..15} D_ij[k] * S_ij[k]
//     Only reads back n_atom floats per SCC iteration (ZERO D/W PCIe download!).
// ============================================================================
__attribute__((reqd_work_group_size(32, 1, 1)))
__kernel void omm_mulliken_hs(
    const uint n_atom,
    __global const uint*  row_ptr,
    __global const float* D_hs,
    __global const float* S_hs,
    __global float*       q_out
) {
    const uint i   = get_group_id(0);
    const uint lid = get_local_id(0);
    if (i >= n_atom) return;
    const uint b_beg = row_ptr[i];
    const uint b_end = row_ptr[i + 1];
    red_t acc = RED_ZERO;
    for (uint b = b_beg + lid; b < b_end; b += 32) {
        const size_t base = (size_t)b * 16;
        for (uint k = 0; k < 16; ++k) {
            acc = red_add(acc, red_prod(D_hs[base + k], S_hs[base + k]));
        }
    }
    __local red_t l_acc[32];
    l_acc[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 16; s > 0; s >>= 1) {
        if (lid < s) l_acc[lid] = red_add(l_acc[lid], l_acc[lid + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        q_out[i] = red_to_f32(l_acc[0]);
    }
}
