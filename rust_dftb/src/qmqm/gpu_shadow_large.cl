// Orbital step of shadow MD for ONE large system: the algorithm of gpu_shadow.cl, one work-group per 88 x 88 output tile and one
// launch per product. No reduction, no host sync, no atomics; each output element has one writer (tiles I <= J write their mirror too).
// Build constants: N, NO; LN = 88, LSZ = 121.
#define TILE_VARS const int lid = get_local_id(0); const int gi8 = (lid / NB) * 8, gj8 = (lid % NB) * 8; \
    const int IO = (int)get_group_id(1) * LN, JO = (int)get_group_id(2) * LN; \
    __local float P[TK * LS], Q[TK * LS]; float8 acc8[8]; ZERO(acc8, float8)
#define UPPER if (JO < IO) return
#define PRODUCT(KN, STP, STQ, ACC) for (int k0 = 0; k0 < (KN); k0 += TK) { STP STQ LFENCE; ACC LFENCE; }
#define EACHT(BODY) for (int r = 0; r < 8; ++r) { const float a8[8] = UNPACK(acc8[r]); \
        for (int c = 0; c < 8; ++c) { const int i = IO + gi8 + r, j = JO + gj8 + c; const float v = a8[c]; if (i < N && j < N) { BODY } } }
#define WGS __kernel __attribute__((reqd_work_group_size(LSZ, 1, 1)))
#define OFFT(i, j) (-convert_float4((int4)(j, (j) + 1, (j) + 2, (j) + 3) != (int4)(i)))
#define G4(X, i, j) ld4((X) + (long)(i) * N + (j), N - (j))
#define MT4(i, j) (G4(A, i, j) + 0.5f * (eps[i] + vload4(0, eps + (j))) * G4(R, i, j))

__kernel void lg_guess(__global float* hist, __global const float* U, const int head) {
    const long e = get_global_id(0), nn = (long)N * N;
#define LDL(k) vload4(e, hist + SLOT(k) * nn)
    vstore4(HISTORY(LDL, vload4(e, U)), e, hist + SLOT(HK - 1) * nn);
}
// C = O G, O symmetric; G = hist slot
WGS void lg_apply(__global const float* O, __global const float* hist, const int slot, __global float* C) {
    TILE_VARS; __global const float* G = hist + (long)slot * N * N;
    PRODUCT(N, STAGE(P, N, N - IO, G4(O, gk, IO + m)), STAGE(Q, N, N - JO, G4(G, gk, JO + m)), ACC88(acc8, P, Q))
    EACHT(C[(long)i * N + j] = v;)
}
// C = Gt T (minus = 0) or 1 - Gt T (minus = 1), symmetric
WGS void lg_project(__global const float* hist, const int slot, __global const float* T, __global float* C, const int minus) {
    TILE_VARS; UPPER; __global const float* G = hist + (long)slot * N * N;
    PRODUCT(N, STAGE(P, N, N - IO, G4(G, gk, IO + m)), STAGE(Q, N, N - JO, G4(T, gk, JO + m)), ACC88(acc8, P, Q))
    EACHT(if (j >= i) { const float x = minus ? (i == j ? 1.0f - v : -v) : v; C[(long)i * N + j] = x; C[(long)j * N + i] = x; })
}
__kernel void lg_eps(__global const float* A, __global const float* R, __global float* eps) {
    const long i = get_global_id(0); eps[i] = i < N ? A[i * N + i] / (1.0f - R[i * N + i]) : 0.0f;
}
__kernel void lg_first(__global const float* A, __global const float* R, __global const float* eps, __global float* K) {
    const int i = get_global_id(1), j = get_global_id(0); const long e = (long)i * N + j;
    K[e] = ((i < NO) != (j < NO)) ? (A[e] + 0.5f * (eps[i] + eps[j]) * R[e]) / (eps[j] - eps[i]) : 0.0f;
}
// K2 = (M + Moff K - K Moff)/(..) on the occupied-virtual block; tiles are counted inside the block
WGS void lg_inner(__global const float* A, __global const float* R, __global const float* eps, __global const float* K, __global float* K2) {
    TILE_VARS; const int J1 = NO + JO;
    PRODUCT(N, STAGE(P, N, NO - IO, gk < NO ? OFFT(gk, IO + m) * MT4(gk, IO + m) : G4(K, gk, IO + m)),
               STAGE(Q, N, N - J1, gk < NO ? G4(K, gk, J1 + m) : OFFT(gk, J1 + m) * MT4(gk, J1 + m)), ACC88(acc8, P, Q))
    for (int r = 0; r < 8; ++r) { const float a8[8] = UNPACK(acc8[r]); const int i = IO + gi8 + r;
        if (i < NO) for (int c = 0; c < 8; ++c) { const int j = J1 + gj8 + c; if (j < N) { const long e = (long)i * N + j;
            const float x = (A[e] + 0.5f * (eps[i] + eps[j]) * R[e] + a8[c]) / (eps[j] - eps[i]); K2[e] = x; K2[(long)j * N + i] = -x; } } }
}
// F = R/2 + K + (R R - Yt Y)/2, Y = K - R/2
WGS void lg_second(__global const float* R, __global const float* K, __global float* F) {
    TILE_VARS; UPPER; __local float P2[TK * LS], Q2[TK * LS]; float8 b8[8]; ZERO(b8, float8);
    PRODUCT(N, STAGE(P, N, N - IO, G4(R, gk, IO + m)) STAGE(Q, N, N - JO, G4(R, gk, JO + m)),
               STAGE(P2, N, N - IO, G4(K, gk, IO + m) - 0.5f * G4(R, gk, IO + m)) STAGE(Q2, N, N - JO, G4(K, gk, JO + m) - 0.5f * G4(R, gk, JO + m)),
               ACC88(acc8, P, Q) ACC88(b8, P2, Q2))
    for (int r = 0; r < 8; ++r) acc8[r] -= b8[r];
    EACHT(if (j >= i) { const long e = (long)i * N + j; const long t = (long)j * N + i; const float s = 0.5f * (R[e] + v); const float k = K[e]; F[e] = s + k; F[t] = s - k; })
}
// C = X Q (+ X): X = hist slot or U
WGS void lg_right(__global const float* X, const int slot, __global const float* F, __global float* C, const int plus) {
    TILE_VARS; __global const float* G = X + (long)slot * N * N;
    PRODUCT(N, STAGE_T(P, N, N - IO, G + (long)IO * N), STAGE(Q, N, N - JO, G4(F, gk, JO + m)), ACC88(acc8, P, Q))
    EACHT(const long e = (long)i * N + j; C[e] = plus ? G[e] + v : v;)
}
// L = Ct H C in the frame of G (occupied block)
WGS void lg_lambda(__global const float* A, __global const float* F, __global const float* eps, __global float* L) {
    TILE_VARS; UPPER; __local float P2[TK * LS], Q2[TK * LS];
#define Y4(k, j) (0.5f * eps[k] * G4(F, k, j) + G4(A, k, j) - eps[k] * (1.0f - OFFT(k, j)))
    PRODUCT(N, STAGE(P, N, NO - IO, G4(F, gk, IO + m)) STAGE(Q, N, NO - JO, Y4(gk, JO + m)),
               STAGE(P2, N, NO - IO, Y4(gk, IO + m)) STAGE(Q2, N, NO - JO, G4(F, gk, JO + m)), ACC88(acc8, P, Q) ACC88(acc8, P2, Q2))
    EACHT(if (j >= i && j < NO) { const long e = (long)i * N + j; const long t = (long)j * N + i; const float x = A[e] + eps[i] * F[e] + eps[j] * F[t] + v; L[e] = x; L[t] = x; })
}
// T = C L, occupied columns
WGS void lg_cl(__global const float* U, __global const float* L, __global float* T) {
    TILE_VARS;
    PRODUCT(NO, STAGE_T(P, NO, N - IO, U + (long)IO * N), STAGE(Q, NO, NO - JO, G4(L, gk, JO + m)), ACC88(acc8, P, Q))
    EACHT(if (j < NO) T[(long)i * N + j] = v;)
}
// D = 2 C Bt over occupied orbitals, symmetric result (B = C gives the density, B = C L the energy-weighted density)
WGS void lg_density(__global const float* U, __global const float* B, __global float* D) {
    TILE_VARS; UPPER;
    PRODUCT(NO, STAGE_T(P, NO, N - IO, U + (long)IO * N), STAGE_T(Q, NO, N - JO, B + (long)JO * N), ACC88(acc8, P, Q))
    EACHT(if (j >= i) { D[(long)i * N + j] = 2.0f * v; D[(long)j * N + i] = 2.0f * v; })
}
// Mulliken population of each orbital; band energy terms 2 L_ii; largest rotation per occupied row
__kernel void lg_rows(__global const float* D, __global const float* S, __global const float* L, __global const float* K, __global float* out) {
    const int i = get_global_id(0); const long o = (long)i * N; float p = 0.0f, w = 0.0f;
    for (int j = 0; j < N; ++j) p += D[o + j] * S[o + j];
    if (i < NO) for (int j = NO; j < N; ++j) w = fmax(w, fabs(K[o + j]));
    out[i] = p; out[N + i] = i < NO ? 2.0f * L[o + i] : 0.0f; out[2 * N + i] = w;
}
