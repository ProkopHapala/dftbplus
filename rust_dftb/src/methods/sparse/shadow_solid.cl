// Orbital step of shadow MD for large gapped systems, occupied orbitals only (driver: shadow_solid.rs; staging macros: gpu_shadow_common.cl).
// H, S, P (preconditioner), K = C Ct, W live on atom-pair patterns in 4 x 4 blocks; the orbitals C are dense, N physical rows x LD columns.
// Rows of H atoms are not padded: a block column c >= n_orb of an H atom is zero, so the row it would multiply (next atom) does not matter;
// the matrices have 3 spare rows for the last atom. Build constants: N, NO = LD (occupied, rounded up to 8, spare columns zero), LN = 88, LSZ = 121.
#define LD NO
#define X4(X, i, j) vload4(0, (X) + (long)(i) * LD + (j))
#define STAGE_R(L, KN, WID, X) \
    for (int t = lid * 4; t < TK * LN; t += LSZ * 4) { const int m = t / TK, kk = t - m * TK, gk = k0 + kk; \
        const float4 v4 = (gk < (KN) && m < (WID)) ? X4(X, m, gk) : (float4)(0.0f); \
        L[kk * LS + m] = v4.s0; L[(kk + 1) * LS + m] = v4.s1; L[(kk + 2) * LS + m] = v4.s2; L[(kk + 3) * LS + m] = v4.s3; }
#define TILE_VARS const int lid = get_local_id(0); const int gi8 = (lid / NB) * 8, gj8 = (lid % NB) * 8; \
    const int IO = (int)get_group_id(1) * LN, JO = (int)get_group_id(2) * LN
#define WGS __kernel __attribute__((reqd_work_group_size(LSZ, 1, 1)))
#define EACH_TILE(NI, NJ, BODY) for (int r = 0; r < 8; ++r) for (int c = 0; c < 8; ++c) { const int i = IO + gi8 + r, j = JO + gj8 + c; if (i < (NI) && j < (NJ)) { BODY } }
#define AT(a, r, c) (((float*)&a[r])[c])

// New guess G from the history, stored in the ring and as the working copy C.
__kernel void sg_guess(__global float* hist, __global const float* U, const int head, __global float* C) {
    const long e = get_global_id(0), nn = (long)N * LD;
#define LDL(k) vload4(e, hist + SLOT(k) * nn)
    const float4 g = HISTORY(LDL, vload4(e, U)); vstore4(g, e, hist + SLOT(HK - 1) * nn); vstore4(g, e, C);
}
// H = H0 + (Vi + Vj)/2 S, one work-item per block
__kernel void sg_hscc(__global const uint* brow, __global const uint* col, __global const float* H0, __global const float* S, __global const float* v, __global float* H) {
    const size_t b = get_global_id(0);
    vstore16(vload16(b, H0) + 0.5f * (v[brow[b]] + v[col[b]]) * vload16(b, S), b, H);
}

// Sparse x dense: one work-group = one atom x 128 columns, one work-item = 4 rows x 4 columns. BT blocks are staged at a time.
#define BT 8
#define SPARSE_VARS const int lid = get_local_id(0), at = get_group_id(1), j0 = (int)get_group_id(0) * 128 + lid * 4; __local int o[BT]
#define SPARSE_LOOP(STAGE_B, ACC) for (uint b0 = row[at]; b0 < row[at + 1]; b0 += BT) { const int nb = min((uint)BT, row[at + 1] - b0); \
        if (lid < nb) o[lid] = orb0[col[b0 + lid]]; for (int t = lid; t < nb * 4; t += 32) { STAGE_B } LFENCE; \
        if (j0 < LD) for (int k = 0; k < nb; ++k) { const float4 x0 = X4(X, o[k], j0), x1 = X4(X, o[k] + 1, j0), x2 = X4(X, o[k] + 2, j0), x3 = X4(X, o[k] + 3, j0); \
            for (int r = 0; r < 4; ++r) { const int e = k * 16 + r * 4; ACC } } LFENCE; }
#define ROW4(acc, B) acc[r] = fma((float4)B[e], x0, fma((float4)B[e + 1], x1, fma((float4)B[e + 2], x2, fma((float4)B[e + 3], x3, acc[r]))))
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void sg_apply(__global const uint* row, __global const uint* col, __global const int* orb0, __global const uint* norb, __global const float* H, __global const float* S,
              __global const float* X, __global float* HX, __global float* SX) {
    SPARSE_VARS; __local float LH[BT * 16], LO[BT * 16]; float4 h[4], s[4]; for (int r = 0; r < 4; ++r) { h[r] = 0.0f; s[r] = 0.0f; }
    SPARSE_LOOP(vstore4(vload4(t, H + (long)b0 * 16), t, LH); vstore4(vload4(t, S + (long)b0 * 16), t, LO);, ROW4(h, LH); ROW4(s, LO);)
    if (j0 < LD) for (int r = 0; r < (int)norb[at]; ++r) { const long e = (long)(orb0[at] + r) * LD + j0; vstore4(h[r], 0, HX + e); vstore4(s[r], 0, SX + e); }
}
// C -= w P X; res = largest |P X| of the work-group
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void sg_precond(__global const uint* row, __global const uint* col, __global const int* orb0, __global const uint* norb, __global const float* P,
                __global const float* X, const float w, __global float* C, __global float* res) {
    SPARSE_VARS; __local float LP[BT * 16]; float4 h[4]; for (int r = 0; r < 4; ++r) h[r] = 0.0f;
    SPARSE_LOOP(vstore4(vload4(t, P + (long)b0 * 16), t, LP);, ROW4(h, LP);)
    float4 m = 0.0f;
    if (j0 < LD) for (int r = 0; r < (int)norb[at]; ++r) { const long e = (long)(orb0[at] + r) * LD + j0; vstore4(vload4(0, C + e) - w * h[r], 0, C + e); m = fmax(m, fabs(h[r])); }
    __local float mx[32]; mx[lid] = fmax(fmax(m.x, m.y), fmax(m.z, m.w)); LFENCE;
    if (lid == 0) { float a = 0.0f; for (int k = 0; k < 32; ++k) a = fmax(a, mx[k]); res[at * get_num_groups(0) + get_group_id(0)] = a; }
}

// A = Ct HC, R = 1 - Ct SC, both symmetric
WGS void sg_project(__global const float* C, __global const float* HC, __global const float* SC, __global float* A, __global float* R) {
    TILE_VARS; if (JO < IO) return;
    __local float P[TK * LS], Q[TK * LS], Q2[TK * LS]; float8 a[8], b[8]; ZERO(a, float8); ZERO(b, float8);
    for (int k0 = 0; k0 < N; k0 += TK) {
        STAGE(P, N, LD - IO, X4(C, gk, IO + m)) STAGE(Q, N, LD - JO, X4(HC, gk, JO + m)) STAGE(Q2, N, LD - JO, X4(SC, gk, JO + m)) LFENCE;
        ACC88(a, P, Q) ACC88(b, P, Q2) LFENCE;
    }
    EACH_TILE(LD, LD, if (j >= i) { const long e = (long)i * LD + j; const long t = (long)j * LD + i; const float x = AT(a, r, c); const float y = (i == j ? 1.0f : 0.0f) - AT(b, r, c);
        A[e] = x; A[t] = x; R[e] = y; R[t] = y; })
}
// last = 0: L = A + (RA + AR)/2, multipliers of the inner steps.
// last = 1: M = 1 + R/2 + 3/8 RR (Loewdin) and L = A + RA + AR/2 = M (Mt A M), so that C L = U Lambda, to second order in R.
WGS void sg_correct(__global const float* R, __global const float* A, __global float* M, __global float* L, const int last) {
    TILE_VARS; if (JO < IO) return;
    __local float P[TK * LS], P2[TK * LS], Q[TK * LS], Q2[TK * LS]; float8 a[8], b[8], q[8]; ZERO(a, float8); ZERO(b, float8); ZERO(q, float8);
    for (int k0 = 0; k0 < LD; k0 += TK) {
        STAGE(P, LD, LD - IO, X4(R, gk, IO + m)) STAGE(P2, LD, LD - IO, X4(A, gk, IO + m)) STAGE(Q, LD, LD - JO, X4(A, gk, JO + m)) STAGE(Q2, LD, LD - JO, X4(R, gk, JO + m)) LFENCE;
        ACC88(a, P, Q) ACC88(b, P2, Q2) if (last) ACC88(q, P, Q2) LFENCE;
    }
    const float w1 = last ? 1.0f : 0.5f;
    EACH_TILE(LD, LD, if (j >= i) { const long e = (long)i * LD + j; const long t = (long)j * LD + i; const float x = AT(a, r, c); const float y = AT(b, r, c);
        L[e] = A[e] + w1 * x + 0.5f * y; L[t] = A[e] + w1 * y + 0.5f * x;
        if (last) { const float z = (i == j ? 1.0f : 0.0f) + 0.5f * R[e] + 0.375f * AT(q, r, c); M[e] = z; M[t] = z; } })
}
// T = HC - SC L
WGS void sg_resid(__global const float* HC, __global const float* SC, __global const float* L, __global float* T) {
    TILE_VARS; __local float P[TK * LS], Q[TK * LS]; float8 a[8]; ZERO(a, float8);
    for (int k0 = 0; k0 < LD; k0 += TK) { STAGE_R(P, LD, N - IO, SC + (long)IO * LD) STAGE(Q, LD, LD - JO, X4(L, gk, JO + m)) LFENCE; ACC88(a, P, Q) LFENCE; }
    EACH_TILE(N, LD, const long e = (long)i * LD + j; T[e] = HC[e] - AT(a, r, c);)
}
// U = C M, E = C L
WGS void sg_right(__global const float* C, __global const float* M, __global const float* L, __global float* U, __global float* E) {
    TILE_VARS; __local float P[TK * LS], Q[TK * LS], Q2[TK * LS]; float8 a[8], b[8]; ZERO(a, float8); ZERO(b, float8);
    for (int k0 = 0; k0 < LD; k0 += TK) {
        STAGE_R(P, LD, N - IO, C + (long)IO * LD) STAGE(Q, LD, LD - JO, X4(M, gk, JO + m)) STAGE(Q2, LD, LD - JO, X4(L, gk, JO + m)) LFENCE;
        ACC88(a, P, Q) ACC88(b, P, Q2) LFENCE;
    }
    EACH_TILE(N, LD, const long e = (long)i * LD + j; U[e] = AT(a, r, c); E[e] = AT(b, r, c);)
}
// K = U Ut and W = 2 U Et on one atom pair (i <= j) and its mirror
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void sg_density(__global const int4* pairs, __global const int* orb0, __global const uint* norb, __global const float* U, __global const float* E, __global float* K, __global float* W) {
    const int lid = get_local_id(0); const int4 p = pairs[get_group_id(0)]; const int oi = orb0[p.x], oj = orb0[p.y], ni = norb[p.x], nj = norb[p.y];
    float a[32]; for (int e = 0; e < 32; ++e) a[e] = 0.0f;
    for (int k = lid * 4; k < LD; k += 128) {
        float4 u[4], v[4], x[4]; for (int r = 0; r < 4; ++r) { u[r] = X4(U, oi + r, k); v[r] = X4(U, oj + r, k); x[r] = X4(E, oj + r, k); }
        for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) { a[r * 4 + c] += dot(u[r], v[c]); a[16 + r * 4 + c] += dot(u[r], x[c]); }
    }
    __local float g[32 * 32]; for (int e = 0; e < 32; ++e) g[lid * 32 + e] = a[e];
    LFENCE;
    float s = 0.0f; for (int k = 0; k < 32; ++k) s += g[k * 32 + lid];
    const int r = (lid & 15) >> 2, c = lid & 3; if (r >= ni || c >= nj) s = 0.0f;
    __global float* O = lid < 16 ? K : W; if (lid >= 16) s *= 2.0f;
    O[(long)p.z * 16 + r * 4 + c] = s; O[(long)p.w * 16 + c * 4 + r] = s;
}
// Mulliken charges: dq = q - q0, dd = q - q0 - dn
__kernel void sg_charges(__global const uint* row, __global const float* K, __global const float* S, __global const float* q0, __global const float* dn, __global float* dq, __global float* dd) {
    const int i = get_global_id(0); float q = 0.0f;
    for (uint b = row[i]; b < row[i + 1]; ++b) { const float16 x = vload16(b, K) * vload16(b, S); const float8 y = x.lo + x.hi; const float4 z = y.lo + y.hi; q += z.x + z.y + z.z + z.w; }
    q = 2.0f * q - q0[i]; dq[i] = q; dd[i] = q - dn[i];
}
// Diagonal of (1 + R + RR) A, the band energy per orbital (half)
__kernel void sg_band(__global const float* A, __global const float* R, __global const float* M, __global float* e) {
    const int i = get_global_id(0); float s = 0.0f;
    for (int k = 0; k < LD; ++k) { const long o = (long)i * LD + k; const float q = (M[o] - (k == i ? 1.0f : 0.0f) - 0.5f * R[o]) * (1.0f / 0.375f); s += (R[o] + q) * A[o]; }
    e[i] = A[(long)i * LD + i] + s;
}
