// ============================================================================
// resolvent.cl — Matrix-free ultra-sparse GPU Contour-Resolvent SpMM & PCOCG
//
// Solves (z * S - H) * X = B for M complex RHS vectors simultaneously using
// ONLY the ultra-sparse physical M_HS matrices H and S:
//   - ZERO S^-1 (Z), ZERO M_K fill-in, ZERO mask truncation floor
//   - ZERO global atomics (100% gather-only / output-owned)
//   - Pure f32 bulk arithmetic; ~2.1 KiB __local memory (full SM occupancy,
//     tiles arbitrary row degrees with no MAX_LEFT_BLOCKS ceiling)
//
// Complex vector layout (SoA across RHS columns for 100% warp coalescing):
//   X[(atom * 4 + orb) * M + col]  as float2(re, im),  orb in 0..3, col in 0..M-1
// ============================================================================

#ifndef R_MTILE
#define R_MTILE 32
#endif
#ifndef R_BTILE
#define R_BTILE 16
#endif
#ifndef R_RED_WG
#define R_RED_WG 128
#endif

// Complex multiplication (a.x + i a.y) * (b.x + i b.y)
inline float2 cmul(float2 a, float2 b) {
    return (float2)(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));
}

// Complex division a / b (safe scaling to avoid overflow in f32)
inline float2 cdiv(float2 a, float2 b) {
    float d = fma(b.x, b.x, b.y * b.y);
    if (d < 1.0e-36f) return (float2)(0.0f, 0.0f);
    float inv = 1.0f / d;
    return (float2)(fma(a.x, b.x, a.y * b.y) * inv, fma(a.y, b.x, -a.x * b.y) * inv);
}

// ============================================================================
// 1. Ultra-sparse BSR4 SpMM: Y = (z * S - H) * X  for M complex RHS vectors.
//
// Grid:
//   group_id(0) = atom row i in [0, n_atom)
//   group_id(1) = column tile c_tile in [0, ceil(M / (2 * R_MTILE)))
//   local_size  = (4 * R_MTILE, 1)  [default 128 threads = 4 warps]
//   r  = lid / R_MTILE  (orbital 0..3 of atom i)
//   tc = lid % R_MTILE  (lane 0..31 within warp)
//
// Each thread computes TWO columns (c0 = tile*64 + tc, c1 = c0 + 32) so every
// loaded H/S block in __local (~2.1 KiB) is reused across 64 RHS columns!
// Early-exits with 0 DRAM reads when all columns in the tile have converged.
// ============================================================================
__attribute__((reqd_work_group_size(4 * R_MTILE, 1, 1)))
__kernel void bsr4_zhs_spmm(
    const uint n_atom,
    const uint M,
    const float z_re,
    const float z_im,
    __global const uint*   row_ptr,
    __global const uint*   col_idx,
    __global const float*  H_val,
    __global const float*  S_val,
    __global const float2* X,
    __global float2*       Y,
    __global const int*    active
) {
    const uint i   = get_group_id(0);
    const uint base_c = get_group_id(1) * (2 * R_MTILE);
    const uint lid = get_local_id(0);
    if (i >= n_atom) return;

    const uint r  = lid / R_MTILE;
    const uint tc = lid - r * R_MTILE;
    const uint c0 = base_c + tc;
    const uint c1 = c0 + R_MTILE;
    const bool live0 = (c0 < M) && (active[c0] != 0);
    const bool live1 = (c1 < M) && (active[c1] != 0);

    // Zero-atomic tile early exit: skip all DRAM H/S loads if entire 64-col tile converged.
    __local int any_live;
    if (lid == 0) any_live = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (live0 || live1) any_live = 1;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!any_live) return;

    const uint b_beg = row_ptr[i];
    const uint b_end = row_ptr[i + 1];

    __local uint  l_col[R_BTILE];
    __local float l_H[R_BTILE * 16];
    __local float l_S[R_BTILE * 16];

    float2 acc_s0 = (float2)(0.0f, 0.0f);
    float2 acc_h0 = (float2)(0.0f, 0.0f);
    float2 acc_s1 = (float2)(0.0f, 0.0f);
    float2 acc_h1 = (float2)(0.0f, 0.0f);

    for (uint b0 = b_beg; b0 < b_end; b0 += R_BTILE) {
        const uint nb = min((uint)R_BTILE, b_end - b0);
        if (lid < nb) l_col[lid] = col_idx[b0 + lid];
        const uint n_el = nb * 16;
        for (uint t = lid; t < n_el; t += 4 * R_MTILE) {
            l_H[t] = H_val[b0 * 16 + t];
            l_S[t] = S_val[b0 * 16 + t];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (live0 && live1) {
            for (uint k = 0; k < nb; ++k) {
                const uint j = l_col[k];
                const uint off = k * 16 + r * 4;
                const float h0 = l_H[off + 0], h1 = l_H[off + 1], h2 = l_H[off + 2], h3 = l_H[off + 3];
                const float s0 = l_S[off + 0], s1 = l_S[off + 1], s2 = l_S[off + 2], s3 = l_S[off + 3];

                const size_t xb0 = (size_t)(j * 4) * M + c0;
                const float2 a0 = X[xb0], a1 = X[xb0 + M], a2 = X[xb0 + 2 * M], a3 = X[xb0 + 3 * M];
                acc_s0 = fma((float2)(s0, s0), a0, acc_s0);
                acc_s0 = fma((float2)(s1, s1), a1, acc_s0);
                acc_s0 = fma((float2)(s2, s2), a2, acc_s0);
                acc_s0 = fma((float2)(s3, s3), a3, acc_s0);
                acc_h0 = fma((float2)(h0, h0), a0, acc_h0);
                acc_h0 = fma((float2)(h1, h1), a1, acc_h0);
                acc_h0 = fma((float2)(h2, h2), a2, acc_h0);
                acc_h0 = fma((float2)(h3, h3), a3, acc_h0);

                const size_t xb1 = xb0 + R_MTILE;
                const float2 b0v = X[xb1], b1v = X[xb1 + M], b2v = X[xb1 + 2 * M], b3v = X[xb1 + 3 * M];
                acc_s1 = fma((float2)(s0, s0), b0v, acc_s1);
                acc_s1 = fma((float2)(s1, s1), b1v, acc_s1);
                acc_s1 = fma((float2)(s2, s2), b2v, acc_s1);
                acc_s1 = fma((float2)(s3, s3), b3v, acc_s1);
                acc_h1 = fma((float2)(h0, h0), b0v, acc_h1);
                acc_h1 = fma((float2)(h1, h1), b1v, acc_h1);
                acc_h1 = fma((float2)(h2, h2), b2v, acc_h1);
                acc_h1 = fma((float2)(h3, h3), b3v, acc_h1);
            }
        } else if (live0) {
            for (uint k = 0; k < nb; ++k) {
                const uint j = l_col[k];
                const size_t xb0 = (size_t)(j * 4) * M + c0;
                const float2 a0 = X[xb0], a1 = X[xb0 + M], a2 = X[xb0 + 2 * M], a3 = X[xb0 + 3 * M];
                const uint off = k * 16 + r * 4;
                acc_s0 = fma((float2)(l_S[off + 0], l_S[off + 0]), a0, acc_s0);
                acc_s0 = fma((float2)(l_S[off + 1], l_S[off + 1]), a1, acc_s0);
                acc_s0 = fma((float2)(l_S[off + 2], l_S[off + 2]), a2, acc_s0);
                acc_s0 = fma((float2)(l_S[off + 3], l_S[off + 3]), a3, acc_s0);
                acc_h0 = fma((float2)(l_H[off + 0], l_H[off + 0]), a0, acc_h0);
                acc_h0 = fma((float2)(l_H[off + 1], l_H[off + 1]), a1, acc_h0);
                acc_h0 = fma((float2)(l_H[off + 2], l_H[off + 2]), a2, acc_h0);
                acc_h0 = fma((float2)(l_H[off + 3], l_H[off + 3]), a3, acc_h0);
            }
        } else if (live1) {
            for (uint k = 0; k < nb; ++k) {
                const uint j = l_col[k];
                const size_t xb1 = (size_t)(j * 4) * M + c1;
                const float2 b0v = X[xb1], b1v = X[xb1 + M], b2v = X[xb1 + 2 * M], b3v = X[xb1 + 3 * M];
                const uint off = k * 16 + r * 4;
                acc_s1 = fma((float2)(l_S[off + 0], l_S[off + 0]), b0v, acc_s1);
                acc_s1 = fma((float2)(l_S[off + 1], l_S[off + 1]), b1v, acc_s1);
                acc_s1 = fma((float2)(l_S[off + 2], l_S[off + 2]), b2v, acc_s1);
                acc_s1 = fma((float2)(l_S[off + 3], l_S[off + 3]), b3v, acc_s1);
                acc_h1 = fma((float2)(l_H[off + 0], l_H[off + 0]), b0v, acc_h1);
                acc_h1 = fma((float2)(l_H[off + 1], l_H[off + 1]), b1v, acc_h1);
                acc_h1 = fma((float2)(l_H[off + 2], l_H[off + 2]), b2v, acc_h1);
                acc_h1 = fma((float2)(l_H[off + 3], l_H[off + 3]), b3v, acc_h1);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const size_t yrow = (size_t)(i * 4 + r) * M;
    if (live0) {
        const float yr = fma(z_re, acc_s0.x, -z_im * acc_s0.y) - acc_h0.x;
        const float yi = fma(z_re, acc_s0.y,  z_im * acc_s0.x) - acc_h0.y;
        Y[yrow + c0] = (float2)(yr, yi);
    }
    if (live1) {
        const float yr = fma(z_re, acc_s1.x, -z_im * acc_s1.y) - acc_h1.x;
        const float yi = fma(z_re, acc_s1.y,  z_im * acc_s1.x) - acc_h1.y;
        Y[yrow + c1] = (float2)(yr, yi);
    }
}

// ============================================================================
// 2. Build exact on-site diagonal preconditioner: inv_diag[orb] = 1 / (z - H_ii[r,r])
//    (S_ii = I_4 and H_ii is diagonal in DFTB). One work-item per orbital.
// ============================================================================
__kernel void cocg_build_diag_precond(
    const uint n_atom,
    const float z_re,
    const float z_im,
    __global const uint*  diag_block,
    __global const float* H_val,
    __global float2*      inv_diag
) {
    const uint orb = get_global_id(0);
    if (orb >= n_atom * 4) return;
    const uint i = orb >> 2;
    const uint r = orb & 3;
    const uint bd = diag_block[i];
    const float h_rr = H_val[bd * 16 + r * 4 + r];
    const float dr = z_re - h_rr;
    const float di = z_im;
    const float inv = 1.0f / fmax(fma(dr, dr, di * di), 1.0e-30f);
    inv_diag[orb] = (float2)(dr * inv, -di * inv);
}

// ============================================================================
// 3. COCG init: X = 0, R = B, Z = inv_diag * R, P = Z.
//    Also reduces per-column rho = sum(R * Z) [unconjugated bilinear] and
//    b_norm2 = sum(|B|^2) via a second reduction kernel.
// ============================================================================
__kernel void cocg_init_vecs(
    const uint n_orb,
    const uint M,
    __global const float2* B,
    __global const float2* inv_diag,
    __global float2*       X,
    __global float2*       R,
    __global float2*       Z,
    __global float2*       P
) {
    const size_t gid = get_global_id(0);
    const size_t tot = (size_t)n_orb * M;
    if (gid >= tot) return;
    const uint orb = (uint)(gid / M);
    const float2 b = B[gid];
    const float2 z = cmul(inv_diag[orb], b);
    X[gid] = (float2)(0.0f, 0.0f);
    R[gid] = b;
    Z[gid] = z;
    P[gid] = z;
}

// ============================================================================
// 4. Coalesced per-column bilinear dot + real norm2 reduction:
//    Grid: 1 workgroup of 128 threads (4 warps x 32 cols) per tile of 32 cols!
//    Warp threads read contiguous columns c = c0 + (lid & 31) -> 100% coalesced!
//    out_dot[c] = sum_orb u[orb, c] * v[orb, c]   (complex symmetric, NO conj!)
//    out_n2[c]  = sum_orb |u[orb, c]|^2           (real 2-norm squared)
// ============================================================================
__attribute__((reqd_work_group_size(R_RED_WG, 1, 1)))
__kernel void cocg_col_dots(
    const uint n_orb,
    const uint M,
    __global const float2* U,
    __global const float2* V,
    __global const int*    active,
    __global float2*       out_dot,
    __global float*        out_n2
) {
    const uint c0  = get_group_id(0) * R_MTILE;
    const uint lid = get_local_id(0);
    const uint tc  = lid & (R_MTILE - 1);
    const uint tr  = lid / R_MTILE; // 0..3 when R_RED_WG=128, R_MTILE=32
    const uint n_tr = R_RED_WG / R_MTILE;
    const uint c   = c0 + tc;
    const bool live = (c < M) && (active[c] != 0);

    __local int any_live;
    if (lid == 0) any_live = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (live) any_live = 1;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!any_live) return;

    float2 d = (float2)(0.0f, 0.0f);
    float  n2 = 0.0f;
    if (live) {
        for (uint orb = tr; orb < n_orb; orb += n_tr) {
            const size_t idx = (size_t)orb * M + c;
            const float2 u = U[idx];
            const float2 v = V[idx];
            d  += cmul(u, v);
            n2  = fma(u.x, u.x, fma(u.y, u.y, n2));
        }
    }

    __local float2 l_dot[R_RED_WG];
    __local float  l_n2[R_RED_WG];
    l_dot[lid] = d;
    l_n2[lid]  = n2;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint s = n_tr >> 1; s > 0; s >>= 1) {
        if (tr < s) {
            l_dot[lid] += l_dot[lid + s * R_MTILE];
            l_n2[lid]  += l_n2[lid + s * R_MTILE];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tr == 0 && live) {
        out_dot[c] = l_dot[tc];
        out_n2[c]  = l_n2[tc];
    }
}

// ============================================================================
// 4b. Device-side pole RHS builder: B[idx] = (U_H[idx] - z_re*U_S[idx], -z_im*U_S[idx])
//     Eliminates all host-side per-pole RHS assembly & PCIe uploads!
// ============================================================================
__kernel void resolvent_build_rhs_z(
    const uint n_orb,
    const uint M,
    const float z_re,
    const float z_im,
    __global const float* U_H,
    __global const float* U_S,
    __global float2*      B
) {
    const size_t gid = get_global_id(0);
    const size_t tot = (size_t)n_orb * M;
    if (gid >= tot) return;
    const float uh = U_H[gid];
    const float us = U_S[gid];
    B[gid] = (float2)(fma(-z_re, us, uh), -z_im * us);
}

// ============================================================================
// 5. Compute per-column alpha = rho / denom (1 WG, 1 thread/col)
//    If |denom| < 1e-34, deactivate column cleanly (breakdown/converged).
// ============================================================================
__kernel void cocg_calc_alpha(
    const uint M,
    __global const float2* rho,
    __global const float2* denom,
    __global float2*       alpha,
    __global int*          active
) {
    const uint c = get_global_id(0);
    if (c >= M || active[c] == 0) return;
    const float2 dn = denom[c];
    const float dn2 = fma(dn.x, dn.x, dn.y * dn.y);
    if (dn2 < 1.0e-34f || !isfinite(dn2)) {
        alpha[c] = (float2)(0.0f, 0.0f);
        active[c] = 0;
        return;
    }
    alpha[c] = cdiv(rho[c], dn);
}

// ============================================================================
// 6. Update X += alpha*P, R -= alpha*AP, Z = inv_diag * R (fused 1-pass!)
// ============================================================================
__kernel void cocg_update_xrz(
    const uint n_orb,
    const uint M,
    __global const float2* alpha,
    __global const int*    active,
    __global const float2* inv_diag,
    __global const float2* P,
    __global const float2* AP,
    __global float2*       X,
    __global float2*       R,
    __global float2*       Z
) {
    const size_t gid = get_global_id(0);
    const size_t tot = (size_t)n_orb * M;
    if (gid >= tot) return;
    const uint c = (uint)(gid % M);
    if (active[c] == 0) return;
    const uint orb = (uint)(gid / M);
    const float2 a = alpha[c];
    X[gid] += cmul(a, P[gid]);
    const float2 r_new = R[gid] - cmul(a, AP[gid]);
    R[gid] = r_new;
    Z[gid] = cmul(inv_diag[orb], r_new);
}

// ============================================================================
// 7. Compute per-column beta = rho_new / rho_old, update rho = rho_new,
//    and freeze converged columns (res2 <= tol2 * b_norm2).
// ============================================================================
__kernel void cocg_calc_beta(
    const uint M,
    const float tol2,
    __global const float2* rho_new,
    __global const float*  res2,
    __global const float*  b_norm2,
    __global float2*       rho,
    __global float2*       beta,
    __global int*          active
) {
    const uint c = get_global_id(0);
    if (c >= M || active[c] == 0) return;
    const float r2 = res2[c];
    const float b2 = b_norm2[c];
    if (!isfinite(r2) || r2 <= tol2 * fmax(b2, 1.0e-30f)) {
        beta[c] = (float2)(0.0f, 0.0f);
        active[c] = 0;
        return;
    }
    const float2 ro = rho[c];
    const float ro2 = fma(ro.x, ro.x, ro.y * ro.y);
    if (ro2 < 1.0e-34f || !isfinite(ro2)) {
        beta[c] = (float2)(0.0f, 0.0f);
        active[c] = 0;
        return;
    }
    beta[c] = cdiv(rho_new[c], ro);
    rho[c]  = rho_new[c];
}

// ============================================================================
// 8. Update P = Z + beta * P
// ============================================================================
__kernel void cocg_update_p(
    const uint n_orb,
    const uint M,
    __global const float2* beta,
    __global const int*    active,
    __global const float2* Z,
    __global float2*       P
) {
    const size_t gid = get_global_id(0);
    const size_t tot = (size_t)n_orb * M;
    if (gid >= tot) return;
    const uint c = (uint)(gid % M);
    if (active[c] == 0) return;
    P[gid] = Z[gid] + cmul(beta[c], P[gid]);
}

// ============================================================================
// 9. Accumulate contour-resolvent rank-2m perturbation on M_HS blocks ONLY:
//
//    dK_ij += (1/N_p) * Re( w_p     * [ Y_E(i) Y_W(j)^T + Y_W(i) Y_E(j)^T ] )
//    dW_ij += (1/N_p) * Re( w_p*z_p * [ Y_E(i) Y_W(j)^T + Y_W(i) Y_E(j)^T ] )
//
//    Here Y has width M; columns [col_e .. col_e + m) hold Y_E = G(z_p) E_a,
//    and columns [col_w .. col_w + m) hold Y_W = G(z_p) (U_H - z_p U_S).
//    One work-item per (block b, lane 0..15) of M_HS -> gather-only, 0 atomics!
// ============================================================================
__kernel void resolvent_accum_dk_dw_hs(
    const uint nblock_hs,
    const uint M,
    const uint col_e,
    const uint col_w,
    const uint m_orb,
    const float wk_re,
    const float wk_im,
    const float wz_re,
    const float wz_im,
    __global const uint*   block_row,
    __global const uint*   col_idx,
    __global const float2* Y,
    __global float*        dK_hs,
    __global float*        dW_hs
) {
    const size_t gid = get_global_id(0);
    if (gid >= (size_t)nblock_hs * 16) return;
    const uint b    = (uint)(gid >> 4);
    const uint lane = (uint)(gid & 15);
    const uint r    = lane >> 2;
    const uint c    = lane & 3;
    const uint i    = block_row[b];
    const uint j    = col_idx[b];

    const size_t row_i = (size_t)(i * 4 + r) * M;
    const size_t row_j = (size_t)(j * 4 + c) * M;

    // Complex bilinear outer product sum (NO conjugation — G(z)^T = G(z)!)
    float2 s = (float2)(0.0f, 0.0f);
    for (uint q = 0; q < m_orb; ++q) {
        const float2 ye_i = Y[row_i + col_e + q];
        const float2 yw_j = Y[row_j + col_w + q];
        const float2 yw_i = Y[row_i + col_w + q];
        const float2 ye_j = Y[row_j + col_e + q];
        s += cmul(ye_i, yw_j) + cmul(yw_i, ye_j);
    }
    dK_hs[gid] += fma(wk_re, s.x, -wk_im * s.y);
    dW_hs[gid] += fma(wz_re, s.x, -wz_im * s.y);
}

// ============================================================================
// 10. Accumulate one pole's contribution to static charge susceptibility column
//     chi[B, a] = d q_B / d V_a  (100% gather-only, 0 atomics, exact on M_HS!):
//
//     Since dH/dV_a = 0.5 * (E_a (S E_a)^T + (S E_a) E_a^T) and q_B = 2 Tr_B(K S),
//     the factors 2 and 0.5 cancel:
//       chi[B, a] += Re( w_p * sum_{j in N(B)} sum_{r,c} S_Bj[r,c] *
//                        sum_{q=0..m-1} (Y_E[B,r,q]*Y_S[j,c,q] + Y_S[B,r,q]*Y_E[j,c,q]) )
//
//     Grid: 1 workgroup of 32 threads per atom row B.
// ============================================================================
__attribute__((reqd_work_group_size(32, 1, 1)))
__kernel void resolvent_accum_chi_col(
    const uint n_atom,
    const uint M,
    const uint col_e,
    const uint col_s,
    const uint m_orb,
    const uint chi_slot,
    const float wk_re,
    const float wk_im,
    __global const uint*   row_ptr,
    __global const uint*   col_idx,
    __global const float*  S_val,
    __global const float2* Y,
    __global float*        chi_col
) {
    const uint B   = get_group_id(0);
    const uint lid = get_local_id(0);
    if (B >= n_atom) return;

    const uint b_beg = row_ptr[B];
    const uint b_end = row_ptr[B + 1];

    // Preload Y_E and Y_S for atom B (4 orbitals x up to 4 m_orb = 16 float2 each)
    float2 ye_B[16];
    float2 ys_B[16];
    for (uint r = 0; r < 4; ++r) {
        const size_t row_B = (size_t)(B * 4 + r) * M;
        for (uint q = 0; q < m_orb; ++q) {
            ye_B[r * 4 + q] = Y[row_B + col_e + q];
            ys_B[r * 4 + q] = Y[row_B + col_s + q];
        }
    }

    float2 acc = (float2)(0.0f, 0.0f);
    for (uint b = b_beg + lid; b < b_end; b += 32) {
        const uint j = col_idx[b];
        const size_t sbase = (size_t)b * 16;
        // Preload Y_E and Y_S for neighbor atom j (4 orbitals x m_orb)
        float2 ye_j[16];
        float2 ys_j[16];
        for (uint c = 0; c < 4; ++c) {
            const size_t row_j = (size_t)(j * 4 + c) * M;
            for (uint q = 0; q < m_orb; ++q) {
                ye_j[c * 4 + q] = Y[row_j + col_e + q];
                ys_j[c * 4 + q] = Y[row_j + col_s + q];
            }
        }
        for (uint r = 0; r < 4; ++r) {
            for (uint c = 0; c < 4; ++c) {
                const float s_rc = S_val[sbase + r * 4 + c];
                if (s_rc == 0.0f) continue;
                float2 p = (float2)(0.0f, 0.0f);
                for (uint q = 0; q < m_orb; ++q) {
                    p += cmul(ye_B[r * 4 + q], ys_j[c * 4 + q])
                       + cmul(ys_B[r * 4 + q], ye_j[c * 4 + q]);
                }
                acc = fma((float2)(s_rc, s_rc), p, acc);
            }
        }
    }

    __local float2 l_acc[32];
    l_acc[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 16; s > 0; s >>= 1) {
        if (lid < s) l_acc[lid] += l_acc[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        const float2 tot = l_acc[0];
        chi_col[(size_t)chi_slot * n_atom + B] += fma(wk_re, tot.x, -wk_im * tot.y);
    }
}

// ============================================================================
// 11. Direct pole-level contraction of (Y_E, Y_W) into Hessian column & bare
//     Mulliken charge derivative M_dk (100% gather-only, 0 atomics, ZERO dK/dW
//     matrix buffers, ZERO host matrix readback!):
//
//     For atom row i and displacement column `col_slot`:
//       dK_ij = Re( w_p     * sum_q (Y_E[i,q] Y_W[j,q] + Y_W[i,q] Y_E[j,q]) )
//       dW_ij = Re( w_p*z_p * sum_q (Y_E[i,q] Y_W[j,q] + Y_W[i,q] Y_E[j,q]) )
//       M_dk[col_slot, i]           +=  2 * sum_{j in N(i)}        sum_{r,c} dK_ij[r,c] * S0_ij[r,c]
//       Phi_el[col_slot, 3*i + nu]  += -4 * sum_{j in N(i), j!=i}  sum_{r,c} (dK_ij*dHv0_nu - dW_ij*dS_nu)
//
//     Grid: 1 workgroup of 32 threads per atom row i.
// ============================================================================
__attribute__((reqd_work_group_size(32, 1, 1)))
__kernel void resolvent_accum_hess_mull_dir(
    const uint n_atom,
    const uint M,
    const uint col_e,
    const uint col_w,
    const uint m_orb,
    const uint col_slot,
    const float wk_re,
    const float wk_im,
    const float wz_re,
    const float wz_im,
    __global const uint*   row_ptr,
    __global const uint*   col_idx,
    __global const float*  S_val,
    __global const float*  dHv0_x,
    __global const float*  dHv0_y,
    __global const float*  dHv0_z,
    __global const float*  dS_x,
    __global const float*  dS_y,
    __global const float*  dS_z,
    __global const float2* Y,
    __global float*        phi_el_out,
    __global float*        m_dk_out
) {
    const uint i   = get_group_id(0);
    const uint lid = get_local_id(0);
    if (i >= n_atom) return;

    const uint b_beg = row_ptr[i];
    const uint b_end = row_ptr[i + 1];

    // Preload Y_E and Y_W for atom i (4 orbitals x m_orb)
    float2 ye_i[16];
    float2 yw_i[16];
    for (uint r = 0; r < 4; ++r) {
        const size_t row_i = (size_t)(i * 4 + r) * M;
        for (uint q = 0; q < m_orb; ++q) {
            ye_i[r * 4 + q] = Y[row_i + col_e + q];
            yw_i[r * 4 + q] = Y[row_i + col_w + q];
        }
    }

    float acc_m  = 0.0f;
    float acc_fx = 0.0f;
    float acc_fy = 0.0f;
    float acc_fz = 0.0f;

    for (uint b = b_beg + lid; b < b_end; b += 32) {
        const uint j = col_idx[b];
        const size_t base = (size_t)b * 16;
        float2 ye_j[16];
        float2 yw_j[16];
        for (uint c = 0; c < 4; ++c) {
            const size_t row_j = (size_t)(j * 4 + c) * M;
            for (uint q = 0; q < m_orb; ++q) {
                ye_j[c * 4 + q] = Y[row_j + col_e + q];
                yw_j[c * 4 + q] = Y[row_j + col_w + q];
            }
        }
        const bool offdiag = (j != i);
        for (uint r = 0; r < 4; ++r) {
            for (uint c = 0; c < 4; ++c) {
                const uint idx = r * 4 + c;
                const float s0 = S_val[base + idx];
                const float dhx = offdiag ? dHv0_x[base + idx] : 0.0f;
                const float dhy = offdiag ? dHv0_y[base + idx] : 0.0f;
                const float dhz = offdiag ? dHv0_z[base + idx] : 0.0f;
                const float dsx = offdiag ? dS_x[base + idx]   : 0.0f;
                const float dsy = offdiag ? dS_y[base + idx]   : 0.0f;
                const float dsz = offdiag ? dS_z[base + idx]   : 0.0f;
                if (s0 == 0.0f && dhx == 0.0f && dhy == 0.0f && dhz == 0.0f &&
                    dsx == 0.0f && dsy == 0.0f && dsz == 0.0f) continue;

                float2 p = (float2)(0.0f, 0.0f);
                for (uint q = 0; q < m_orb; ++q) {
                    p += cmul(ye_i[r * 4 + q], yw_j[c * 4 + q])
                       + cmul(yw_i[r * 4 + q], ye_j[c * 4 + q]);
                }
                const float dk = fma(wk_re, p.x, -wk_im * p.y);
                acc_m = fma(dk, s0, acc_m);
                if (offdiag) {
                    const float dw = fma(wz_re, p.x, -wz_im * p.y);
                    acc_fx = fma(dk, dhx, fma(-dw, dsx, acc_fx));
                    acc_fy = fma(dk, dhy, fma(-dw, dsy, acc_fy));
                    acc_fz = fma(dk, dhz, fma(-dw, dsz, acc_fz));
                }
            }
        }
    }

    __local float l_m[32];
    __local float l_fx[32];
    __local float l_fy[32];
    __local float l_fz[32];
    l_m[lid]  = acc_m;
    l_fx[lid] = acc_fx;
    l_fy[lid] = acc_fy;
    l_fz[lid] = acc_fz;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 16; s > 0; s >>= 1) {
        if (lid < s) {
            l_m[lid]  += l_m[lid + s];
            l_fx[lid] += l_fx[lid + s];
            l_fy[lid] += l_fy[lid + s];
            l_fz[lid] += l_fz[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        m_dk_out[(size_t)col_slot * n_atom + i] += 2.0f * l_m[0];
        const size_t pbase = (size_t)col_slot * (3 * n_atom) + (size_t)i * 3;
        phi_el_out[pbase + 0] += -4.0f * l_fx[0];
        phi_el_out[pbase + 1] += -4.0f * l_fy[0];
        phi_el_out[pbase + 2] += -4.0f * l_fz[0];
    }
}

// ============================================================================
// 12. Tile-Aligned Multi-Pole PCOCG & Fused (chi + x,y,z + p_batch poles)
//     Contraction Kernels!
//
//     Each pole t in [0, p_batch) owns one dedicated 64-column tile:
//       cols [t*64 .. t*64 + m_batch) are active, M = p_batch * 64 (tile_w = 64).
//     Benefits:
//       - 4x fewer PCOCG launches & host convergence syncs (P_BATCH = 4)
//       - Exact per-pole 64-col tile early-exit (zero warp divergence between fast/slow poles!)
//       - ONE fused contraction kernel reads S0, dHv0_{x,y,z}, dS_{x,y,z} ONCE
//         for ALL p_batch poles AND ALL 4 channels (chi, x, y, z) -> 16x less DRAM!
//       - Device-side zeroing -> zero PCIe zeroing uploads!
// ============================================================================
__kernel void resolvent_zero_f32(
    const uint len,
    __global float* buf
) {
    const size_t gid = get_global_id(0);
    if (gid >= len) return;
    buf[gid] = 0.0f;
}

__kernel void cocg_build_diag_precond_multi(
    const uint n_atom,
    const uint p_batch,
    __global const float2* z_tiles,
    __global const uint*   diag_block,
    __global const float*  H_val,
    __global float2*       inv_diag_multi
) {
    const uint n_orb = n_atom * 4;
    const uint gid = get_global_id(0);
    if (gid >= p_batch * n_orb) return;
    const uint t   = gid / n_orb;
    const uint orb = gid - t * n_orb;
    const uint i   = orb >> 2;
    const uint r   = orb & 3;
    const uint bd  = diag_block[i];
    const float h_rr = H_val[(size_t)bd * 16 + r * 4 + r];
    const float2 z = z_tiles[t];
    const float dr = z.x - h_rr;
    const float di = z.y;
    const float inv = 1.0f / fmax(fma(dr, dr, di * di), 1.0e-30f);
    inv_diag_multi[gid] = (float2)(dr * inv, -di * inv);
}

__kernel void resolvent_build_rhs_multi_z(
    const uint n_orb,
    const uint m_batch,
    const uint p_batch,
    __global const float2* z_tiles,
    __global const float*  U_H,
    __global const float*  U_S,
    __global float2*       B
) {
    const uint M = p_batch * (2 * R_MTILE);
    const size_t gid = get_global_id(0);
    if (gid >= (size_t)n_orb * M) return;
    const uint orb   = (uint)(gid / M);
    const uint col   = (uint)(gid - (size_t)orb * M);
    const uint t     = col / (2 * R_MTILE);
    const uint c_loc = col - t * (2 * R_MTILE);
    if (c_loc < m_batch) {
        const size_t u_idx = (size_t)orb * m_batch + c_loc;
        const float uh = U_H[u_idx];
        const float us = U_S[u_idx];
        const float2 z = z_tiles[t];
        B[gid] = (float2)(fma(-z.x, us, uh), -z.y * us);
    } else {
        B[gid] = (float2)(0.0f, 0.0f);
    }
}

__kernel void cocg_init_vecs_multi(
    const uint n_orb,
    const uint p_batch,
    __global const float2* B,
    __global const float2* inv_diag_multi,
    __global float2*       X,
    __global float2*       R,
    __global float2*       Z,
    __global float2*       P
) {
    const uint M = p_batch * (2 * R_MTILE);
    const size_t gid = get_global_id(0);
    if (gid >= (size_t)n_orb * M) return;
    const uint orb = (uint)(gid / M);
    const uint col = (uint)(gid - (size_t)orb * M);
    const uint t   = col / (2 * R_MTILE);
    const float2 b = B[gid];
    const float2 z = cmul(inv_diag_multi[(size_t)t * n_orb + orb], b);
    X[gid] = (float2)(0.0f, 0.0f);
    R[gid] = b;
    Z[gid] = z;
    P[gid] = z;
}

__kernel void cocg_update_xrz_multi(
    const uint n_orb,
    const uint p_batch,
    __global const float2* alpha,
    __global const int*    active,
    __global const float2* inv_diag_multi,
    __global const float2* P,
    __global const float2* AP,
    __global float2*       X,
    __global float2*       R,
    __global float2*       Z
) {
    const uint M = p_batch * (2 * R_MTILE);
    const size_t gid = get_global_id(0);
    if (gid >= (size_t)n_orb * M) return;
    const uint orb = (uint)(gid / M);
    const uint col = (uint)(gid - (size_t)orb * M);
    if (active[col] == 0) return;
    const uint t = col / (2 * R_MTILE);
    const float2 a = alpha[col];
    X[gid] += cmul(a, P[gid]);
    const float2 r_new = R[gid] - cmul(a, AP[gid]);
    R[gid] = r_new;
    Z[gid] = cmul(inv_diag_multi[(size_t)t * n_orb + orb], r_new);
}

__attribute__((reqd_work_group_size(4 * R_MTILE, 1, 1)))
__kernel void bsr4_zhs_spmm_multi(
    const uint n_atom,
    const uint p_batch,
    __global const float2* z_tiles,
    __global const uint*   row_ptr,
    __global const uint*   col_idx,
    __global const float*  H_val,
    __global const float*  S_val,
    __global const float2* X,
    __global float2*       Y,
    __global const int*    active
) {
    const uint i    = get_group_id(0);
    const uint tile = get_group_id(1);
    const uint lid  = get_local_id(0);
    if (i >= n_atom || tile >= p_batch) return;

    const uint M      = p_batch * (2 * R_MTILE);
    const uint base_c = tile * (2 * R_MTILE);
    const uint r      = lid / R_MTILE;
    const uint tc     = lid - r * R_MTILE;
    const uint c0     = base_c + tc;
    const uint c1     = c0 + R_MTILE;
    const bool live0  = (active[c0] != 0);
    const bool live1  = (active[c1] != 0);

    __local int any_live;
    if (lid == 0) any_live = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (live0 || live1) any_live = 1;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!any_live) return;

    const float2 z   = z_tiles[tile];
    const uint b_beg = row_ptr[i];
    const uint b_end = row_ptr[i + 1];

    __local uint  l_col[R_BTILE];
    __local float l_H[R_BTILE * 16];
    __local float l_S[R_BTILE * 16];

    float2 acc_s0 = (float2)(0.0f, 0.0f);
    float2 acc_h0 = (float2)(0.0f, 0.0f);
    float2 acc_s1 = (float2)(0.0f, 0.0f);
    float2 acc_h1 = (float2)(0.0f, 0.0f);

    for (uint b0 = b_beg; b0 < b_end; b0 += R_BTILE) {
        const uint nb = min((uint)R_BTILE, b_end - b0);
        if (lid < nb) l_col[lid] = col_idx[b0 + lid];
        const uint n_el = nb * 16;
        for (uint u = lid; u < n_el; u += 4 * R_MTILE) {
            l_H[u] = H_val[b0 * 16 + u];
            l_S[u] = S_val[b0 * 16 + u];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (live0 && live1) {
            for (uint k = 0; k < nb; ++k) {
                const uint j = l_col[k];
                const uint off = k * 16 + r * 4;
                const float h0 = l_H[off + 0], h1 = l_H[off + 1], h2 = l_H[off + 2], h3 = l_H[off + 3];
                const float s0 = l_S[off + 0], s1 = l_S[off + 1], s2 = l_S[off + 2], s3 = l_S[off + 3];

                const size_t xb0 = (size_t)(j * 4) * M + c0;
                const float2 a0 = X[xb0], a1 = X[xb0 + M], a2 = X[xb0 + 2 * M], a3 = X[xb0 + 3 * M];
                acc_s0 = fma((float2)(s0, s0), a0, acc_s0);
                acc_s0 = fma((float2)(s1, s1), a1, acc_s0);
                acc_s0 = fma((float2)(s2, s2), a2, acc_s0);
                acc_s0 = fma((float2)(s3, s3), a3, acc_s0);
                acc_h0 = fma((float2)(h0, h0), a0, acc_h0);
                acc_h0 = fma((float2)(h1, h1), a1, acc_h0);
                acc_h0 = fma((float2)(h2, h2), a2, acc_h0);
                acc_h0 = fma((float2)(h3, h3), a3, acc_h0);

                const size_t xb1 = xb0 + R_MTILE;
                const float2 b0v = X[xb1], b1v = X[xb1 + M], b2v = X[xb1 + 2 * M], b3v = X[xb1 + 3 * M];
                acc_s1 = fma((float2)(s0, s0), b0v, acc_s1);
                acc_s1 = fma((float2)(s1, s1), b1v, acc_s1);
                acc_s1 = fma((float2)(s2, s2), b2v, acc_s1);
                acc_s1 = fma((float2)(s3, s3), b3v, acc_s1);
                acc_h1 = fma((float2)(h0, h0), b0v, acc_h1);
                acc_h1 = fma((float2)(h1, h1), b1v, acc_h1);
                acc_h1 = fma((float2)(h2, h2), b2v, acc_h1);
                acc_h1 = fma((float2)(h3, h3), b3v, acc_h1);
            }
        } else if (live0) {
            for (uint k = 0; k < nb; ++k) {
                const uint j = l_col[k];
                const size_t xb0 = (size_t)(j * 4) * M + c0;
                const float2 a0 = X[xb0], a1 = X[xb0 + M], a2 = X[xb0 + 2 * M], a3 = X[xb0 + 3 * M];
                const uint off = k * 16 + r * 4;
                acc_s0 = fma((float2)(l_S[off + 0], l_S[off + 0]), a0, acc_s0);
                acc_s0 = fma((float2)(l_S[off + 1], l_S[off + 1]), a1, acc_s0);
                acc_s0 = fma((float2)(l_S[off + 2], l_S[off + 2]), a2, acc_s0);
                acc_s0 = fma((float2)(l_S[off + 3], l_S[off + 3]), a3, acc_s0);
                acc_h0 = fma((float2)(l_H[off + 0], l_H[off + 0]), a0, acc_h0);
                acc_h0 = fma((float2)(l_H[off + 1], l_H[off + 1]), a1, acc_h0);
                acc_h0 = fma((float2)(l_H[off + 2], l_H[off + 2]), a2, acc_h0);
                acc_h0 = fma((float2)(l_H[off + 3], l_H[off + 3]), a3, acc_h0);
            }
        } else if (live1) {
            for (uint k = 0; k < nb; ++k) {
                const uint j = l_col[k];
                const size_t xb1 = (size_t)(j * 4) * M + c1;
                const float2 b0v = X[xb1], b1v = X[xb1 + M], b2v = X[xb1 + 2 * M], b3v = X[xb1 + 3 * M];
                const uint off = k * 16 + r * 4;
                acc_s1 = fma((float2)(l_S[off + 0], l_S[off + 0]), b0v, acc_s1);
                acc_s1 = fma((float2)(l_S[off + 1], l_S[off + 1]), b1v, acc_s1);
                acc_s1 = fma((float2)(l_S[off + 2], l_S[off + 2]), b2v, acc_s1);
                acc_s1 = fma((float2)(l_S[off + 3], l_S[off + 3]), b3v, acc_s1);
                acc_h1 = fma((float2)(l_H[off + 0], l_H[off + 0]), b0v, acc_h1);
                acc_h1 = fma((float2)(l_H[off + 1], l_H[off + 1]), b1v, acc_h1);
                acc_h1 = fma((float2)(l_H[off + 2], l_H[off + 2]), b2v, acc_h1);
                acc_h1 = fma((float2)(l_H[off + 3], l_H[off + 3]), b3v, acc_h1);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const size_t yrow = (size_t)(i * 4 + r) * M;
    if (live0) {
        const float yr = fma(z.x, acc_s0.x, -z.y * acc_s0.y) - acc_h0.x;
        const float yi = fma(z.x, acc_s0.y,  z.y * acc_s0.x) - acc_h0.y;
        Y[yrow + c0] = (float2)(yr, yi);
    }
    if (live1) {
        const float yr = fma(z.x, acc_s1.x, -z.y * acc_s1.y) - acc_h1.x;
        const float yi = fma(z.x, acc_s1.y,  z.y * acc_s1.x) - acc_h1.y;
        Y[yrow + c1] = (float2)(yr, yi);
    }
}

// ============================================================================
// 13. FUSED Multi-Pole + Multi-Direction Contraction Kernel!
//     Grid: (n_atom * 32, n_at), local: (32, 1)
//     Each WG owns ONE (row atom i, batch atom slot ai) — 0 global atomics!
//     Reads S0, dHv0_{x,y,z}, dS_{x,y,z} ONCE and accumulates ALL p_batch poles
//     (<= 4) AND ALL 4 channels (chi + dir x, y, z) into chi_col, m_dk, phi_el!
// ============================================================================
__attribute__((reqd_work_group_size(32, 1, 1)))
__kernel void resolvent_accum_batch_multi_pole(
    const uint n_atom,
    const uint n_at,
    const uint m_orb,
    const uint p_batch,
    __global const float2* w_tiles,
    __global const float2* wz_tiles,
    __global const uint*   row_ptr,
    __global const uint*   col_idx,
    __global const float*  S_val,
    __global const float*  dHv0_x,
    __global const float*  dHv0_y,
    __global const float*  dHv0_z,
    __global const float*  dS_x,
    __global const float*  dS_y,
    __global const float*  dS_z,
    __global const float2* Y,
    __global float*        chi_col,
    __global float*        phi_el_out,
    __global float*        m_dk_out
) {
    const uint i   = get_group_id(0);
    const uint ai  = get_group_id(1);
    const uint lid = get_local_id(0);
    if (i >= n_atom || ai >= n_at) return;

    const uint M         = p_batch * (2 * R_MTILE);
    const uint stride_at = 5 * m_orb;
    const uint c_e_loc   = ai * stride_at;
    const uint b_beg     = row_ptr[i];
    const uint b_end     = row_ptr[i + 1];

    // Stage atom i's Y_E, Y_S, Y_Wx, Y_Wy, Y_Wz for all p_batch <= 4 poles in __local (~2.5 KiB!)
    // Layout: l_yi[((t * 4 + r) * 5 + ch) * 4 + q]   (max 4 * 4 * 5 * 4 = 320 float2)
    __local float2 l_yi[320];
    const uint n_stage = p_batch * 4 * 5 * m_orb;
    for (uint u = lid; u < n_stage; u += 32) {
        const uint q   = u % m_orb;
        const uint u1  = u / m_orb;
        const uint ch  = u1 % 5;
        const uint u2  = u1 / 5;
        const uint r   = u2 & 3;
        const uint t   = u2 >> 2;
        const size_t row_i = (size_t)(i * 4 + r) * M;
        const uint col = t * (2 * R_MTILE) + c_e_loc + ch * m_orb + q;
        l_yi[((t * 4 + r) * 5 + ch) * 4 + q] = Y[row_i + col];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 13 scalar accumulators per thread (zero spilling!)
    float acc_chi = 0.0f;
    float acc_m0 = 0.0f, acc_m1 = 0.0f, acc_m2 = 0.0f;
    float acc_fx0 = 0.0f, acc_fy0 = 0.0f, acc_fz0 = 0.0f;
    float acc_fx1 = 0.0f, acc_fy1 = 0.0f, acc_fz1 = 0.0f;
    float acc_fx2 = 0.0f, acc_fy2 = 0.0f, acc_fz2 = 0.0f;

    for (uint b = b_beg + lid; b < b_end; b += 32) {
        const uint j = col_idx[b];
        const size_t base = (size_t)b * 16;
        const bool offdiag = (j != i);

        for (uint r = 0; r < 4; ++r) {
            for (uint c = 0; c < 4; ++c) {
                const uint idx = r * 4 + c;
                const float s0  = S_val[base + idx];
                const float dhx = offdiag ? dHv0_x[base + idx] : 0.0f;
                const float dhy = offdiag ? dHv0_y[base + idx] : 0.0f;
                const float dhz = offdiag ? dHv0_z[base + idx] : 0.0f;
                const float dsx = offdiag ? dS_x[base + idx]   : 0.0f;
                const float dsy = offdiag ? dS_y[base + idx]   : 0.0f;
                const float dsz = offdiag ? dS_z[base + idx]   : 0.0f;
                if (s0 == 0.0f && dhx == 0.0f && dhy == 0.0f && dhz == 0.0f &&
                    dsx == 0.0f && dsy == 0.0f && dsz == 0.0f) continue;

                const size_t row_j = (size_t)(j * 4 + c) * M;
                float dchi = 0.0f;
                float dk0 = 0.0f, dw0 = 0.0f;
                float dk1 = 0.0f, dw1 = 0.0f;
                float dk2 = 0.0f, dw2 = 0.0f;

                for (uint t = 0; t < p_batch; ++t) {
                    const uint col_base = t * (2 * R_MTILE) + c_e_loc;
                    const uint li_base  = (t * 4 + r) * 20; // 5 * 4
                    float2 ps = (float2)(0.0f, 0.0f);
                    float2 p0 = (float2)(0.0f, 0.0f);
                    float2 p1 = (float2)(0.0f, 0.0f);
                    float2 p2 = (float2)(0.0f, 0.0f);
                    for (uint q = 0; q < m_orb; ++q) {
                        const float2 ye_i = l_yi[li_base + 0 + q];
                        const float2 ys_i = l_yi[li_base + 4 + q];
                        const float2 w0_i = l_yi[li_base + 8 + q];
                        const float2 w1_i = l_yi[li_base + 12 + q];
                        const float2 w2_i = l_yi[li_base + 16 + q];

                        const float2 ye_j = Y[row_j + col_base + q];
                        const float2 ys_j = Y[row_j + col_base + m_orb + q];
                        const float2 w0_j = Y[row_j + col_base + 2 * m_orb + q];
                        const float2 w1_j = Y[row_j + col_base + 3 * m_orb + q];
                        const float2 w2_j = Y[row_j + col_base + 4 * m_orb + q];

                        ps += cmul(ye_i, ys_j) + cmul(ys_i, ye_j);
                        p0 += cmul(ye_i, w0_j) + cmul(w0_i, ye_j);
                        p1 += cmul(ye_i, w1_j) + cmul(w1_i, ye_j);
                        p2 += cmul(ye_i, w2_j) + cmul(w2_i, ye_j);
                    }
                    const float2 wk = w_tiles[t];
                    const float2 wz = wz_tiles[t];
                    dchi = fma(wk.x, ps.x, fma(-wk.y, ps.y, dchi));
                    dk0  = fma(wk.x, p0.x, fma(-wk.y, p0.y, dk0));
                    dk1  = fma(wk.x, p1.x, fma(-wk.y, p1.y, dk1));
                    dk2  = fma(wk.x, p2.x, fma(-wk.y, p2.y, dk2));
                    if (offdiag) {
                        dw0 = fma(wz.x, p0.x, fma(-wz.y, p0.y, dw0));
                        dw1 = fma(wz.x, p1.x, fma(-wz.y, p1.y, dw1));
                        dw2 = fma(wz.x, p2.x, fma(-wz.y, p2.y, dw2));
                    }
                }

                acc_chi = fma(dchi, s0, acc_chi);
                acc_m0  = fma(dk0,  s0, acc_m0);
                acc_m1  = fma(dk1,  s0, acc_m1);
                acc_m2  = fma(dk2,  s0, acc_m2);
                if (offdiag) {
                    acc_fx0 = fma(dk0, dhx, fma(-dw0, dsx, acc_fx0));
                    acc_fy0 = fma(dk0, dhy, fma(-dw0, dsy, acc_fy0));
                    acc_fz0 = fma(dk0, dhz, fma(-dw0, dsz, acc_fz0));

                    acc_fx1 = fma(dk1, dhx, fma(-dw1, dsx, acc_fx1));
                    acc_fy1 = fma(dk1, dhy, fma(-dw1, dsy, acc_fy1));
                    acc_fz1 = fma(dk1, dhz, fma(-dw1, dsz, acc_fz1));

                    acc_fx2 = fma(dk2, dhx, fma(-dw2, dsx, acc_fx2));
                    acc_fy2 = fma(dk2, dhy, fma(-dw2, dsy, acc_fy2));
                    acc_fz2 = fma(dk2, dhz, fma(-dw2, dsz, acc_fz2));
                }
            }
        }
    }

    __local float l_red[13][32];
    l_red[0][lid]  = acc_chi;
    l_red[1][lid]  = acc_m0;  l_red[2][lid]  = acc_m1;  l_red[3][lid]  = acc_m2;
    l_red[4][lid]  = acc_fx0; l_red[5][lid]  = acc_fy0; l_red[6][lid]  = acc_fz0;
    l_red[7][lid]  = acc_fx1; l_red[8][lid]  = acc_fy1; l_red[9][lid]  = acc_fz1;
    l_red[10][lid] = acc_fx2; l_red[11][lid] = acc_fy2; l_red[12][lid] = acc_fz2;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint s = 16; s > 0; s >>= 1) {
        if (lid < s) {
            for (uint k = 0; k < 13; ++k) l_red[k][lid] += l_red[k][lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        chi_col[(size_t)ai * n_atom + i] += l_red[0][0];
        const size_t s0_slot = (size_t)(ai * 3 + 0);
        const size_t s1_slot = (size_t)(ai * 3 + 1);
        const size_t s2_slot = (size_t)(ai * 3 + 2);
        m_dk_out[s0_slot * n_atom + i] += 2.0f * l_red[1][0];
        m_dk_out[s1_slot * n_atom + i] += 2.0f * l_red[2][0];
        m_dk_out[s2_slot * n_atom + i] += 2.0f * l_red[3][0];
        const size_t dim = (size_t)3 * n_atom;
        phi_el_out[s0_slot * dim + (size_t)i * 3 + 0] += -4.0f * l_red[4][0];
        phi_el_out[s0_slot * dim + (size_t)i * 3 + 1] += -4.0f * l_red[5][0];
        phi_el_out[s0_slot * dim + (size_t)i * 3 + 2] += -4.0f * l_red[6][0];
        phi_el_out[s1_slot * dim + (size_t)i * 3 + 0] += -4.0f * l_red[7][0];
        phi_el_out[s1_slot * dim + (size_t)i * 3 + 1] += -4.0f * l_red[8][0];
        phi_el_out[s1_slot * dim + (size_t)i * 3 + 2] += -4.0f * l_red[9][0];
        phi_el_out[s2_slot * dim + (size_t)i * 3 + 0] += -4.0f * l_red[10][0];
        phi_el_out[s2_slot * dim + (size_t)i * 3 + 1] += -4.0f * l_red[11][0];
        phi_el_out[s2_slot * dim + (size_t)i * 3 + 2] += -4.0f * l_red[12][0];
    }
}
