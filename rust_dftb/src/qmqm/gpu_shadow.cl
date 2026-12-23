// Orbital step of shadow MD in ONE launch: matrix products only, no eigensolver, no convergence test, no host sync.
// One work-group per replica. Orbitals are dynamical variables (dissipative Verlet), so a single Newton pass from the
// propagated guess G is enough. Reference implementation: tests/md_shadow.rs::refine_once.
//   G  = Verlet(history)                         A = Gt H G,  R = 1 - Gt S G
//   X  : occupied-virtual rotation, X = -(M + Moff K - K Moff)/(..), NINNER fixed-point corrections
//   F  = R/2 + K + (R R + K K)/2 - ... (second order), U = G + G F
//   D  = 2 C Ct,  W = 2 C (Ct H C) Ct,  q = diag(D S) per atom,  e = 2 Tr(Ct H C)
// Build constants: N, NO (occupied), NINNER, LSZ; tuning: TK (depth of a staged tile, multiple of 4), SHARE_G. Every output element has exactly one writer; no atomics.
#define NV  (N - NO)
#define LN  (((N + 7) / 8) * 8)
#define NB  (LN / 8)
#define LS  (LN + 4)            // +4 breaks local-memory bank conflicts
#ifndef TK
#define TK  16
#endif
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
#define EACH84(BODY) if (intri) for (int r = 0; r < 8; ++r) { const float a4[4] = {acc4[r].s0, acc4[r].s1, acc4[r].s2, acc4[r].s3}; \
        for (int c = 0; c < 4; ++c) { const int i = ti + r, j = tj + c; const float v = a4[c]; if (j >= i && j < N) { BODY } } }
#define EACH88(BODY) if (insq) for (int r = 0; r < 8; ++r) { const float a8[8] = UNPACK(acc8[r]); \
        for (int c = 0; c < 8; ++c) { const int i = gi8 + r, j = gj8 + c; const float v = a8[c]; if (i < N && j < N) { BODY } } }

__kernel __attribute__((reqd_work_group_size(LSZ, 1, 1))) void shadow_orbital_step(
    __global const float* H_, __global const float* S_, __global float* hist, __global float* U_, __global float* wrk,
    __global float* D_, __global float* W_, __global float* q_, __global float* stat, __global const int* orb_atom,
    const int natom, const int head /* ring slot of the newest history entry */)
{
    const int sys = get_group_id(0), lid = get_local_id(0);
    const int nn = N * N, off = sys * nn;
    __global const float *H = H_ + off, *S = S_ + off;
    __global float *U = U_ + off, *D = D_ + off, *W = W_ + off;
    __global float *h0 = hist + 4 * off + head * nn, *h1 = hist + 4 * off + ((head + 3) & 3) * nn, *h3 = hist + 4 * off + ((head + 1) & 3) * nn;
    __global float *G = h3;       // the oldest entry is replaced by the new guess
    __global float *T = wrk + 5 * off, *A = T + nn, *R = A + nn, *K = R + nn, *F = K + nn;
    __local float P[TK * LS], Q[TK * LS], eps[LN + 4], red[LSZ];
#if SHARE_G
    __local float V[TK * LS];
    float8 acc8b[8];
#endif

    const int gi8 = (lid / NB) * 8, gj8 = (lid % NB) * 8, insq = lid < NB * NB;
    int bi = 0, rem = lid / 2; const int intri = lid < NB * (NB + 1);
    if (intri) while (rem >= NB - bi) { rem -= NB - bi; ++bi; }
    const int ti = intri ? bi * 8 : 0, tj = intri ? (bi + rem) * 8 + (lid & 1) * 4 : 0;
    float8 acc8[8]; float4 acc4[8], acc4b[8];

    // --- guess: 2h0 - h1 + kappa(U-h0) + alpha(-2h0+3h1-h3)
    for (int e = lid * 4; e < nn; e += LSZ * 4) {
        const int l = nn - e;
        const float4 g = 0.01f * ld4(h0 + e, l) - 0.55f * ld4(h1 + e, l) - 0.15f * ld4(h3 + e, l) + 1.69f * ld4(U + e, l);
        if (l >= 4) vstore4(g, 0, G + e); else { G[e] = g.s0; if (l > 1) G[e + 1] = g.s1; if (l > 2) G[e + 2] = g.s2; }
    }
    FENCE;
#if SHARE_G
    // --- T = H G, F = S G with G staged once; then A = Gt T, 1 - R = Gt F with G staged once
    ZERO(acc8, float8); ZERO(acc8b, float8);
    for (int k0 = 0; k0 < N; k0 += TK) {
        STAGE(P, N, N, E4(H, gk, m)) STAGE(V, N, N, E4(S, gk, m)) STAGE(Q, N, N, E4(G, gk, m)) LFENCE;
        if (insq) { ACC88(acc8, P, Q) ACC88(acc8b, V, Q) }
        LFENCE;
    }
    EACH88(T[i * N + j] = v;)
    for (int r = 0; r < 8; ++r) acc8[r] = acc8b[r];
    EACH88(F[i * N + j] = v;)
    FENCE;
    ZERO(acc4, float4); ZERO(acc4b, float4);
    for (int k0 = 0; k0 < N; k0 += TK) {
        STAGE(P, N, N, E4(T, gk, m)) STAGE(V, N, N, E4(F, gk, m)) STAGE(Q, N, N, E4(G, gk, m)) LFENCE;
        if (intri) { ACC84(acc4, Q, P, 1.0f) ACC84(acc4b, Q, V, 1.0f) }
        LFENCE;
    }
    EACH84(A[i * N + j] = v; if (j > i) A[j * N + i] = v;)
    for (int r = 0; r < 8; ++r) acc4[r] = acc4b[r];
    EACH84(const float x = i == j ? 1.0f - v : -v; R[i * N + j] = x; if (j > i) R[j * N + i] = x;)
    FENCE;
#else
    // --- A = Gt H G, B = Gt S G
    for (int pass = 0; pass < 2; ++pass) {
        __global const float* O = pass ? S : H;
        ZERO(acc8, float8);
        for (int k0 = 0; k0 < N; k0 += TK) {
            STAGE(P, N, N, E4(O, gk, m)) STAGE(Q, N, N, E4(G, gk, m)) LFENCE;
            if (insq) ACC88(acc8, P, Q)
            LFENCE;
        }
        EACH88(T[i * N + j] = v;)
        FENCE;
        __global float* O2 = pass ? R : A;
        ZERO(acc4, float4);
        for (int k0 = 0; k0 < N; k0 += TK) {
            STAGE(P, N, N, E4(G, gk, m)) STAGE(Q, N, N, E4(T, gk, m)) LFENCE;
            if (intri) ACC84(acc4, P, Q, 1.0f)
            LFENCE;
        }
        EACH84(const float x = pass ? (i == j ? 1.0f - v : -v) : v; O2[i * N + j] = x; if (j > i) O2[j * N + i] = x;)
        FENCE;
    }
#endif
    for (int i = lid; i < N; i += LSZ) eps[i] = A[i * N + i] / (1.0f - R[i * N + i]);
    if (lid < LN + 4 - N) eps[N + lid] = 0.0f;
    LFENCE;
#define M4(i, j) (E4(A, i, j) + 0.5f * (eps[i] + vload4(0, eps + (j))) * E4(R, i, j))
#define MIJ(i, j) (A[(i) * N + (j)] + 0.5f * (eps[i] + eps[j]) * R[(i) * N + (j)])
    // --- occupied-virtual rotation K (antisymmetric)
    for (int e = lid; e < nn; e += LSZ) { const int i = e / N, j = e - i * N; K[e] = ((i < NO) != (j < NO)) ? MIJ(i, j) / (eps[j] - eps[i]) : 0.0f; }
    FENCE;
    const int ro = lid / ((NV + 3) / 4) * 4, rv = lid % ((NV + 3) / 4) * 4;      // 4 x 4 registers on the NO x NV block
    for (int it = 0; it < NINNER; ++it) {
        float4 a4[4]; for (int r = 0; r < 4; ++r) a4[r] = 0.0f;
        for (int k0 = 0; k0 < N; k0 += TK) {
            STAGE(P, N, NO, gk < NO ? OFFD(gk, m) * M4(gk, m) : E4(K, gk, m))
            STAGE(Q, N, NV, gk < NO ? E4(K, gk, NO + m) : OFFD(gk, NO + m) * M4(gk, NO + m)) LFENCE;
            if (ro < NO) for (int kk = 0; kk < TK; ++kk) {
                const float4 pv = vload4(0, P + kk * LS + ro), qv = vload4(0, Q + kk * LS + rv); const float pf[4] = {pv.s0, pv.s1, pv.s2, pv.s3};
                for (int r = 0; r < 4; ++r) a4[r] = fma((float4)pf[r], qv, a4[r]);
            }
            LFENCE;
        }
        FENCE;
        for (int r = 0; r < 4; ++r) { const float af[4] = {a4[r].s0, a4[r].s1, a4[r].s2, a4[r].s3}; const int i = ro + r;
            if (i < NO) for (int c = 0; c < 4; ++c) { const int j = NO + rv + c; if (j < N) {
                const float x = (MIJ(i, j) + af[c]) / (eps[j] - eps[i]); K[i * N + j] = x; K[j * N + i] = -x; } } }
        FENCE;
    }
    // --- F = R/2 + K + second order; the last is 1/2 (R R - Wt W), Y = K - R/2
    ZERO(acc4, float4);
    for (int k0 = 0; k0 < N; k0 += TK) {
        STAGE(P, N, N, E4(R, gk, m)) STAGE(Q, N, N, E4(K, gk, m) - 0.5f * E4(R, gk, m)) LFENCE;
        if (intri) { ACC84(acc4, P, P, 1.0f) ACC84(acc4, Q, Q, -1.0f) }
        LFENCE;
    }
    EACH84(const float s = 0.5f * (R[i * N + j] + v); const float k = K[i * N + j]; F[i * N + j] = s + k; if (j > i) F[j * N + i] = s - k;)
    FENCE;
    // --- U = G + G F
    ZERO(acc8, float8);
    for (int k0 = 0; k0 < N; k0 += TK) {
        STAGE_T(P, N, N, G) STAGE(Q, N, N, E4(F, gk, m)) LFENCE;
        if (insq) ACC88(acc8, P, Q)
        LFENCE;
    }
    EACH88(U[i * N + j] = G[i * N + j] + v;)
    FENCE;
    // --- L = Ct H C in the frame of G: A + (eps F + sym) + Ft y + yt F, y = eps F/2 + (A - eps); overwrites the oo block of K
    ZERO(acc4, float4);
    for (int k0 = 0; k0 < N; k0 += TK) {
        STAGE(P, N, NO, E4(F, gk, m)) STAGE(Q, N, NO, 0.5f * eps[gk] * E4(F, gk, m) + E4(A, gk, m) - eps[gk] * (1.0f - OFFD(gk, m))) LFENCE;
        if (intri && tj < NO) { ACC84(acc4, P, Q, 1.0f) ACC84(acc4, Q, P, 1.0f) }
        LFENCE;
    }
    EACH84(if (j < NO) { const float x = A[i * N + j] + eps[i] * F[i * N + j] + eps[j] * F[j * N + i] + v; K[i * N + j] = x; if (j > i) K[j * N + i] = x; })
    FENCE;
    // --- T = C L
    ZERO(acc8, float8);
    for (int k0 = 0; k0 < NO; k0 += TK) {
        STAGE_T(P, NO, N, U) STAGE(Q, NO, NO, E4(K, gk, m)) LFENCE;
        if (insq && gj8 < NO) ACC88(acc8, P, Q)
        LFENCE;
    }
    EACH88(if (j < NO) T[i * N + j] = v;)
    FENCE;
    // --- D = 2 C Ct, W = 2 C T^t
    ZERO(acc4, float4); ZERO(acc4b, float4);
    for (int k0 = 0; k0 < NO; k0 += TK) {
        STAGE_T(P, NO, N, U) STAGE_T(Q, NO, N, T) LFENCE;
        if (intri) { ACC84(acc4, P, P, 2.0f) ACC84(acc4b, P, Q, 2.0f) }
        LFENCE;
    }
    EACH84(D[i * N + j] = v; if (j > i) D[j * N + i] = v;)
    for (int r = 0; r < 8; ++r) acc4[r] = acc4b[r];
    EACH84(W[i * N + j] = v; if (j > i) W[j * N + i] = v;)
    FENCE;
    // --- charges, band energy, largest rotation
    for (int i = lid; i < N; i += LSZ) { float s = 0.0f; for (int j = 0; j < N; ++j) s += D[i * N + j] * S[i * N + j]; P[i] = s; }
    { float w = 0.0f; for (int e = lid; e < NO * NV; e += LSZ) w = fmax(w, fabs(F[(e / NV) * N + NO + e % NV])); red[lid] = w; }
    LFENCE;
    if (lid < natom) { float s = 0.0f; for (int i = 0; i < N; ++i) if (orb_atom[i] == lid) s += P[i]; q_[sys * natom + lid] = s; }
    if (lid == 0) {
        float e = 0.0f, w = 0.0f; for (int i = 0; i < NO; ++i) e += K[i * N + i];
        for (int i = 0; i < LSZ; ++i) w = fmax(w, red[i]);
        stat[2 * sys] = 2.0f * e; stat[2 * sys + 1] = w;
    }
}
