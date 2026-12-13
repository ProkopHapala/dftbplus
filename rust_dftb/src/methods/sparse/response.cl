// Opt-in incident-response primitive (research diagnostic, not a solver step).
// BSR4 blocks are row-major 4x4. Missing blocks are exact structural zeros.

inline int find_bsr_block(
    __global const uint* row_ptr,
    __global const uint* col_idx,
    uint i,
    uint j
) {
    uint lo = row_ptr[i];
    uint hi = row_ptr[i + 1];
    while (lo < hi) {
        uint mid = (lo + hi) / 2;
        if (col_idx[mid] < j) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    uint end = row_ptr[i + 1];
    return (lo < end && col_idx[lo] == j) ? (int)lo : -1;
}

inline float bsr_at(
    __global const uint* row_ptr,
    __global const uint* col_idx,
    __global const float* values,
    uint i,
    uint j,
    uint r,
    uint c
) {
    int b = find_bsr_block(row_ptr, col_idx, i, j);
    return b < 0 ? 0.0f : values[b * 16 + r * 4 + c];
}

// One workitem per atom block element (i,r,c). factors layout is five
// consecutive n*16 planes: A, C, D, T, L.
__kernel void response_factors(
    uint n,
    uint moved,
    __global const uint* z_row,
    __global const uint* z_col,
    __global const float* z_val,
    __global const uint* b_row,
    __global const uint* b_col,
    __global const float* b_val,
    __global const uint* ds_row,
    __global const uint* ds_col,
    __global const float* ds_val,
    __global const uint* dh_row,
    __global const uint* dh_col,
    __global const float* dh_val,
    __global float* factors
) {
    size_t gid = get_global_id(0);
    if (gid >= (size_t)n * 16) return;
    uint i = (uint)gid / 16;
    uint lane = (uint)gid % 16;
    uint r = lane / 4;
    uint c = lane % 4;
    uint a = moved;
    uint n16 = n * 16;
    uint base = i * 16 + lane;

    float av = bsr_at(z_row, z_col, z_val, i, a, r, c);
    float dh_ai = bsr_at(dh_row, dh_col, dh_val, a, i, r, c);
    float b_ai = bsr_at(b_row, b_col, b_val, a, i, r, c);
    float cv = 0.0f;
    float dv = 0.0f;
    float tv = (i == a ? 0.5f : 1.0f) * dh_ai;

    uint kbeg = ds_row[a];
    uint kend = ds_row[a + 1];
    for (uint kp = kbeg; kp < kend; kp++) {
        uint k = ds_col[kp];
        float w = k == a ? 0.5f : 1.0f;
        int zb = find_bsr_block(z_row, z_col, i, k);
        int bb = find_bsr_block(b_row, b_col, k, i);
        for (uint q = 0; q < 4; q++) {
            float z_rq = zb < 0 ? 0.0f : z_val[zb * 16 + r * 4 + q];
            // ds/dh are symmetric; row-a storage transposes to (k,a) here.
            float dh_qc = dh_val[kp * 16 + c * 4 + q];
            float ds_qc = ds_val[kp * 16 + c * 4 + q];
            float ds_rq = ds_val[kp * 16 + r * 4 + q];
            float b_qc = bb < 0 ? 0.0f : b_val[bb * 16 + q * 4 + c];
            cv = fma(w * z_rq, dh_qc, cv);
            dv = fma(w * z_rq, ds_qc, dv);
            tv = fma(-w * ds_rq, b_qc, tv);
        }
    }

    factors[base] = av;
    factors[n16 + base] = cv;
    factors[2 * n16 + base] = dv;
    factors[3 * n16 + base] = tv;
    factors[4 * n16 + base] = b_ai;
}

// One workitem per output row atom block element (i,r,c); loops owned output
// column blocks j and writes each exactly once. No atomics.
__kernel void response_output(
    uint n,
    uint moved,
    __global const uint* out_row,
    __global const uint* out_col,
    __global float* out_val,
    __global const float* factors
) {
    size_t gid = get_global_id(0);
    if (gid >= (size_t)n * 16) return;
    uint i = (uint)gid / 16;
    uint lane = (uint)gid % 16;
    uint r = lane / 4;
    uint c = lane % 4;
    uint a = moved;
    uint n16 = n * 16;
    uint base_i = i * 16;

    uint jbeg = out_row[i];
    uint jend = out_row[i + 1];
    for (uint jp = jbeg; jp < jend; jp++) {
        uint j = out_col[jp];
        uint base_j = j * 16;
        float acc = j == a ? factors[n16 + base_i + lane] : 0.0f;
        for (uint q = 0; q < 4; q++) {
            float a_rq = factors[base_i + r * 4 + q];
            float d_rq = factors[2 * n16 + base_i + r * 4 + q];
            float t_qc = factors[3 * n16 + base_j + q * 4 + c];
            float l_qc = factors[4 * n16 + base_j + q * 4 + c];
            acc = fma(a_rq, t_qc, acc);
            acc = fma(-d_rq, l_qc, acc);
        }
        out_val[jp * 16 + lane] = acc;
    }
}

// Closed-shell charge response from the physical diagonal blocks of dP.
// One workitem owns one atom; no atomics.
__kernel void response_charge(
    __global const uint* diag,
    __global const float* dp,
    __global const uint* norb,
    __global float* dq
) {
    uint i = get_global_id(0);
    float v = 0.0f;
    for (uint j = 0; j < norb[i]; ++j) {
        v += dp[16 * diag[i] + 5 * j];
    }
    dq[i] = 2.0f * v;
}
