// Staged matrix products shared by gpu_shadow.cl (one work-group per molecule) and gpu_shadow_large.cl (one per tile).
// Needs N, NO, LSZ; optional LN (edge of the output tile), TK.
#define NV  (N - NO)
#ifndef LN
#define LN  (((N + 7) / 8) * 8)
#endif
#define NB  (LN / 8)
#define LS  (LN + 4)            // +4 breaks local-memory bank conflicts
#ifndef TK
#define TK  16
#endif
// Carried orbitals: HK history matrices in a ring, `head` = newest; the oldest is overwritten by the new guess.
// HK = 6: 5th-order dissipation (small drift). HK = 4: 3rd-order (less memory traffic, more drift).
#if HK == 6
#define HISTORY(LD, u) (0.072f * LD(0) - 0.748f * LD(1) - 0.144f * LD(2) - 0.054f * LD(3) + 0.072f * LD(4) - 0.018f * LD(5) + 1.82f * (u))
#elif HK == 4
#define HISTORY(LD, u) (0.01f * LD(0) - 0.55f * LD(1) - 0.15f * LD(3) + 1.69f * (u))
#else
#error "HK must be 4 or 6"
#endif
#define SLOT(k) ((head + HK - (k)) % HK)
#define FENCE barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)
#define LFENCE barrier(CLK_LOCAL_MEM_FENCE)
#define UNPACK(v) {v.s0, v.s1, v.s2, v.s3, v.s4, v.s5, v.s6, v.s7}

// Four consecutive elements starting at column j of row i; missing ones (past column WID-1) are zero.
static inline float4 ld4(__global const float* p, const int left) {
    return left >= 4 ? vload4(0, p) : (float4)(left > 0 ? p[0] : 0.0f, left > 1 ? p[1] : 0.0f, left > 2 ? p[2] : 0.0f, 0.0f);
}
#define E4(X, i, j) ld4((X) + (i) * N + (j), N - (j))
#define OFFD(i, j) (convert_float4((int4)(j, (j) + 1, (j) + 2, (j) + 3) != (int4)(i)) * -1.0f)   // 0 on the diagonal, 1 elsewhere
// Stage k-rows [k0,k0+TK) of an operand; EX is a float4 for global row gk and columns m..m+3. Each fetch hides one latency for 4 numbers.
#define STAGE(L, KN, WID, EX) \
    for (int t = lid * 4; t < TK * LN; t += LSZ * 4) { const int kk = t / LN, m = t - kk * LN, gk = k0 + kk; \
        vstore4((gk < (KN) && m < (WID)) ? (EX) : (float4)(0.0f), 0, L + kk * LS + m); }
// Same, when the operand is stored with k as the fast index: rows m, columns gk..gk+3 of X
#define STAGE_T(L, KN, WID, X) \
    for (int t = lid * 4; t < TK * LN; t += LSZ * 4) { const int m = t / TK, kk = t - m * TK, gk = k0 + kk; \
        const float4 v4 = (gk < (KN) && m < (WID)) ? ld4((X) + m * N + gk, (KN) - gk) : (float4)(0.0f); \
        L[kk * LS + m] = v4.s0; L[(kk + 1) * LS + m] = v4.s1; L[(kk + 2) * LS + m] = v4.s2; L[(kk + 3) * LS + m] = v4.s3; }

// acc += Pt Q over one staged tile, 8 x 8 registers
#define ACC88(acc, P, Q) for (int kk = 0; kk < TK; ++kk) { \
        const float8 pv = vload8(0, P + kk * LS + gi8), qv = vload8(0, Q + kk * LS + gj8); const float pf[8] = UNPACK(pv); \
        for (int r = 0; r < 8; ++r) acc[r] = fma((float8)pf[r], qv, acc[r]); }
// 8 x 4 registers of the upper triangle; sgn = +-1
#define ACC84(acc, P, Q, sgn) for (int kk = 0; kk < TK; ++kk) { \
        const float8 pv = vload8(0, P + kk * LS + ti) * (sgn); const float4 qv = vload4(0, Q + kk * LS + tj); const float pf[8] = UNPACK(pv); \
        for (int r = 0; r < 8; ++r) acc[r] = fma((float4)pf[r], qv, acc[r]); }
#define ZERO(acc, T) for (int r = 0; r < 8; ++r) acc[r] = (T)0.0f
