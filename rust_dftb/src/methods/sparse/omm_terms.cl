// Fast versions of the kernels on orbital pairs (omm_sparse.cl, omm_learned.cl): same buffers, same results within f32 rounding, precomputed term lists. Driver and list builder: scripts/LBO_ML/lmo_terms.py.
// Compiled after omm_sparse.cl and omm_learned.cl with the aligned vload4 / vstore4 of lmo_terms.py: vload4 on a float pointer promises 4-byte alignment only and compiles to four scalar loads.
//
// Every kernel is one contraction  out = own + sum_t left[t] * right[t]  over 4 x 4 blocks. The pairs (left block, right block) that contribute are listed once per set of supports: no table lookup, no branch in the loop.
// Limits measured on a RTX 3090 (2026-12-28): not arithmetic, but loading blocks (L2 cache 2.2 TB/s, 128 bytes per product), so the rules are: many threads, small local memory, work-groups of ONE warp (32; with two warps the barrier and the reduction cost four times more).
// Work-group = WF work-items = chunks of at most KT terms of a few WHOLE outputs; partial sums are added in local memory by the owner of the output. No atomics, one owner per output.
//   wg[w] = (first output, last output);  it[w * WF + c] = (first term, number of terms) of chunk c;  un[o] = (first chunk in the work-group, number of chunks);  tm[] = (left block, right block)
//   out[o] = (block to write, ...): meaning depends on the kernel
#define KERNEL __kernel __attribute__((reqd_work_group_size(WF, 1, 1)))
#define GF __global const float* restrict
#define LISTS __global const uint2* restrict wg, __global const uint2* restrict it, __global const uint2* restrict un, __global const uint4* restrict out, __global const uint2* restrict tm
#define SETUP(n) __local float4 Q[4 * (n) * WF]; const uint l = get_local_id(0)
#define TERMS(...) { const uint2 r = it[get_global_id(0)]; for (uint k = r.x; k < r.x + r.y; ++k) { const uint2 t = tm[k]; __VA_ARGS__ } }
#define PART(b, j, n) { const uint z = 4 * ((n) * l + (j)); Q[z] = b##0; Q[z + 1] = b##1; Q[z + 2] = b##2; Q[z + 3] = b##3; }
#define OWNER barrier(CLK_LOCAL_MEM_FENCE); const uint2 w = wg[get_group_id(0)]; const uint u = w.x + l; if (u >= w.y) return; const uint2 cr = un[u]; const uint4 o = out[u]
#define GATHER(b, j, n) for (uint c_ = cr.x; c_ < cr.x + cr.y; ++c_) { const uint z = 4 * ((n) * c_ + (j)); b##0 += Q[z]; b##1 += Q[z + 1]; b##2 += Q[z + 2]; b##3 += Q[z + 3]; }
#define SET0(b) b##0 = b##1 = b##2 = b##3 = 0.0f
#define SETB(b, P, i) { LOADB(b_, P, i); b##0 = b_0; b##1 = b_1; b##2 = b_2; b##3 = b_3; }
#define SCALE(b, f) b##0 *= f; b##1 *= f; b##2 *= f; b##3 *= f
#define ONE_MINUS(c) c##0 = -c##0; c##1 = -c##1; c##2 = -c##2; c##3 = -c##3; if (o.x == o.y) { (c##0).x += 1.0f; if (o.z > 1) (c##1).y += 1.0f; if (o.z > 2) (c##2).z += 1.0f; if (o.z > 3) (c##3).w += 1.0f; }

// Y_g[a] = sum_b V_ab C_g[b] on the Y pattern (os_apply without posA and without the copy in atom order). left = block (a, b) of V, right C; out = (Y block, 0, 0, 0)
KERNEL void ot_apply(LISTS, GF V, GF C, __global float* restrict Y) {
    SETUP(1); ZEROB(c); TERMS(LOADB(v, V, t.x); LOADB(x, C, t.y); ADDMUL(c, v, x);) PART(c, 0, 1);
    OWNER; SET0(c); GATHER(c, 0, 1); STOREB(c, Y, o.x);
}
// H C and S C in one pass
KERNEL void ot_apply2(LISTS, GF H, GF S, GF C, __global float* restrict HC, __global float* restrict SC) {
    SETUP(2); ZEROB(a); ZEROB(c); TERMS(LOADB(x, C, t.y); LOADB(v, H, t.x); LOADB(s, S, t.x); ADDMUL(a, v, x); ADDMUL(c, s, x);) PART(a, 0, 2); PART(c, 1, 2);
    OWNER; SET0(a); SET0(c); GATHER(a, 0, 2); GATHER(c, 1, 2); STOREB(a, HC, o.x); STOREB(c, SC, o.x);
}
// R = 1 - Ct SC. left C, right SC; out = (block (g, h), mirror block, orbitals in g, 0)
KERNEL void ot_project(LISTS, GF C, GF SC, __global float* restrict R) {
    SETUP(1); ZEROB(c); TERMS(LOADB(x, C, t.x); LOADB(y, SC, t.y); ADDMUL_TN(c, x, y);) PART(c, 0, 1);
    OWNER; SET0(c); GATHER(c, 0, 1); ONE_MINUS(c); MIRROR(c, d); if (o.x == o.y) { SYM(c, d); } STOREB(c, R, o.x); if (o.x != o.y) { STOREB(d, R, o.y); }
}
// A = Ct HC and R = 1 - Ct SC
KERNEL void ot_project2(LISTS, GF C, GF HC, GF SC, __global float* restrict A, __global float* restrict R) {
    SETUP(2); ZEROB(a); ZEROB(c); TERMS(LOADB(x, C, t.x); LOADB(y, HC, t.y); LOADB(z, SC, t.y); ADDMUL_TN(a, x, y); ADDMUL_TN(c, x, z);) PART(a, 0, 2); PART(c, 1, 2);
    OWNER; SET0(a); SET0(c); GATHER(a, 0, 2); GATHER(c, 1, 2); ONE_MINUS(c); MIRROR(a, b); MIRROR(c, d); if (o.x == o.y) { SYM(a, b); SYM(c, d); } STOREB(a, A, o.x); STOREB(c, R, o.x); if (o.x != o.y) { STOREB(b, A, o.y); STOREB(d, R, o.y); }
}
// T_gh = 1/2 sum_a dv_a C_g[a]^T SC_h[a] for all pairs (not symmetric): with ot_shift_add the A for the potential shifted by dv (ol_project_shift)
KERNEL void ot_shift(LISTS, __global const uint2* restrict xblk, GF C, GF SC, GF dv, __global float* restrict T) {
    SETUP(1); ZEROB(c); TERMS(LOADB(x, C, t.x); LOADB(y, SC, t.y); const float f = 0.5f * dv[xblk[t.x].y]; SCALE(x, f); ADDMUL_TN(c, x, y);) PART(c, 0, 1);
    OWNER; SET0(c); GATHER(c, 0, 1); STOREB(c, T, o.x);
}
// A += T + Tt
__kernel void ot_shift_add(const uint cnt, __global const uint* mir, __global const float* T, __global float* A) { ITEM(cnt); vstore16(vload16(t, A) + vload16(t, T) + vload16(mir[t], T).s048c159d26ae37bf, t, A); }
// L_gh = B_gh + sum_k P_gk S_kh; out = (block (g, h), 0, 0, 0)
KERNEL void ot_multiply(LISTS, GF P, GF S, GF B, __global float* restrict L) {
    SETUP(1); ZEROB(c); TERMS(LOADB(x, P, t.x); LOADB(y, S, t.y); ADDMUL(c, x, y);) PART(c, 0, 1);
    OWNER; SETB(c, B, o.x); GATHER(c, 0, 1); STOREB(c, L, o.x);
}
// Row i of r' for the push: PUSH * the part beyond DEAD (see omm_learned.cl), the norm (diagonal of the pair (g, g)) is restored fully
#define SOFT(r) (PUSH * sign(r) * fmax(fabs(r) - DEAD, 0.0f))
#define SOFTB(q, diag) if (PUSH != 1.0f || DEAD != 0.0f) { float4 w0 = SOFT(q##0), w1 = SOFT(q##1), w2 = SOFT(q##2), w3 = SOFT(q##3); if (diag) { w0.x = (q##0).x; w1.y = (q##1).y; w2.z = (q##2).z; w3.w = (q##3).w; } q##0 = w0; q##1 = w1; q##2 = w2; q##3 = w3; }
// L = 1/2 C r' (ol_mix without the network). left C, right R; out = (X block (g, a), 0, block (g, g) of R, 0)
KERNEL void ot_push(LISTS, __global const uint* restrict odiag, GF C, GF R, __global float* restrict L) {
    SETUP(1); ZEROB(c); TERMS(LOADB(x, C, t.x); LOADB(q, R, t.y); SOFTB(q, odiag[t.y]); ADDMUL_NT(c, x, q);) PART(c, 0, 1);
    OWNER; SET0(c); GATHER(c, 0, 1); SCALE(c, 0.5f); STOREB(c, L, o.x);
}
// Rm = Res (1 + Bt), L = 1/2 C r'
KERNEL void ot_mix(LISTS, __global const uint* restrict odiag, GF Res, GF B, GF C, GF R, __global float* restrict Rm, __global float* restrict L) {
    SETUP(2); ZEROB(a); ZEROB(c); TERMS(LOADB(s, Res, t.x); LOADB(b, B, t.y); ADDMUL_NT(a, s, b); LOADB(x, C, t.x); LOADB(q, R, t.y); SOFTB(q, odiag[t.y]); ADDMUL_NT(c, x, q);) PART(a, 0, 2); PART(c, 1, 2);
    OWNER; SETB(a, Res, o.x); SET0(c); GATHER(a, 0, 2); GATHER(c, 1, 2); STOREB(a, Rm, o.x); SCALE(c, 0.5f); STOREB(c, L, o.x);
}
// U = C (1 + R) on the Y pattern and the charge of each Y block, qy = 2 SC . U; out = (Y block (g, a), X block (g, a) or NONE, 0, 0).
// The sum of qy over the groups on an atom is the sum of os_charge_blocks in another order: q_a = 2 sum_gh C_g[a] Z_gh SC_h[a]. So the charges cost no contraction of their own.
KERNEL void ot_right_charge(LISTS, GF C, GF R, GF SC, __global float* restrict U, __global float* restrict qy) {
    SETUP(1); ZEROB(c); TERMS(LOADB(x, C, t.x); LOADB(z, R, t.y); ADDMUL_NT(c, x, z);) PART(c, 0, 1);
    OWNER; if (o.y != NONE) { SETB(c, C, o.y); } else { SET0(c); } GATHER(c, 0, 1); STOREB(c, U, o.x); LOADB(s, SC, o.x); qy[o.x] = 2.0f * (dot(c0, s0) + dot(c1, s1) + dot(c2, s2) + dot(c3, s3));
}
// E = C K on the Y pattern
KERNEL void ot_right(LISTS, GF C, GF K, __global float* restrict E) {
    SETUP(1); ZEROB(c); TERMS(LOADB(x, C, t.x); LOADB(z, K, t.y); ADDMUL_NT(c, x, z);) PART(c, 0, 1);
    OWNER; SET0(c); GATHER(c, 0, 1); STOREB(c, E, o.x);
}
// dq_a = sum of qy over the groups on atom a - q0; ywork = (Y block, group) sorted by atom
__kernel void ot_charges(const uint cnt, __global const uint* yrowa, __global const uint2* ywork, __global const float* qy, __global const float* q0, __global float* dq) { ITEM(cnt); float q = -q0[t]; for (uint k = yrowa[t]; k < yrowa[t + 1]; ++k) q += qy[ywork[k].x]; dq[t] = q; }
// D_ab = DFAC C_a . Ut_b, W_ab = 2 C_a . Et_b, symmetric: computed once per atom pair, both blocks written; left C, right U and E; out = (block (a, b), block (b, a), 0, 0)
KERNEL void ot_density(LISTS, GF C, GF U, GF E, __global float* restrict D, __global float* restrict W) {
    SETUP(2); ZEROB(c); ZEROB(a); TERMS(LOADB(x, C, t.x); LOADB(y, U, t.y); LOADB(z, E, t.y); ADDMUL_NT(c, x, y); ADDMUL_NT(a, x, z);) PART(c, 0, 2); PART(a, 1, 2);
    OWNER; SET0(c); SET0(a); GATHER(c, 0, 2); GATHER(a, 1, 2); SCALE(c, DFAC); SCALE(a, 2.0f); STOREB(c, D, o.x); STOREB(a, W, o.x); if (o.x != o.y) { MIRROR(c, d); MIRROR(a, b); STOREB(d, D, o.y); STOREB(b, W, o.y); }
}

// ---- Residual: the only kernel where a local copy of the left blocks pays off (four blocks per term). Four neighbouring atoms = four lanes; the streamed blocks are shared by 4 lanes x 4 rows = 16 work-items ----
// Every 4 x 4 product is split over its inner index i: work-item (chunk, lane, i) adds the outer product of row i of both blocks. Local id = 16 * chunk + 4 * lane + i. R and K are symmetric and read through the mirror block (h, g).
//   rwg[w] = (first unit, last unit, first staged block, their number), unit = up to four outputs (lanes) of one group g;  rstage[] = Y block of each slot, slot 0 = zero block for lanes without the term;
//   rit[w * WR / 16 + c] = (first term, number of terms);  rct[] = (streamed block, slots of lanes 0 and 1, slots of lanes 2 and 3, 0);  run[] = (first chunk, chunks) per unit;  rout[4 * unit + lane] = (X block or NONE, Y block of the output, 0, 0)
#define ROW(P, b, i) (((__global const float4*)(P))[4 * (size_t)(b) + (i)])
#define COL(P, b, i) (float4)((P)[16 * (size_t)(b) + (i)], (P)[16 * (size_t)(b) + 4 + (i)], (P)[16 * (size_t)(b) + 8 + (i)], (P)[16 * (size_t)(b) + 12 + (i)])
#define OUTER(c, a, b) { const float4 a_ = (a), b_ = (b); c##0 += a_.x * b_; c##1 += a_.y * b_; c##2 += a_.z * b_; c##3 += a_.w * b_; }
// Res = HC (1 + R) - SC K on the X pattern
__kernel __attribute__((reqd_work_group_size(WR, 1, 1)))
void ot_residual(__global const uint4* restrict rwg, __global const uint* restrict rstage, __global const uint2* restrict rit, __global const uint4* restrict rct, __global const uint2* restrict run, __global const uint4* restrict rout, GF HC, GF SC, GF R, GF K, __global float* restrict Res) {
    __local float4 XH[4 * NSR], XS[4 * NSR], Q[4 * WR]; const uint l = get_local_id(0), lane = (l >> 2) & 3u, i = l & 3u, wi = get_group_id(0); const uint4 g = rwg[wi]; const uint n4 = 4 * (g.w + 1);
    for (uint e = l; e < n4; e += 4 * WR) {                             // local copy, transposed; four turns at once, so that their waiting times overlap
        uint j[4]; bool on[4]; for (uint n = 0; n < 4; ++n) { const uint f = e + n * WR; on[n] = f >= 4 && f < n4; j[n] = rstage[g.z + (on[n] ? (f >> 2) - 1 : 0)]; }
        const float4 v0 = COL(HC, j[0], i), v1 = COL(HC, j[1], i), v2 = COL(HC, j[2], i), v3 = COL(HC, j[3], i), w0 = COL(SC, j[0], i), w1 = COL(SC, j[1], i), w2 = COL(SC, j[2], i), w3 = COL(SC, j[3], i);
        if (on[0]) { XH[e] = v0; XS[e] = w0; } else if (e < 4) XH[e] = XS[e] = 0.0f;
        if (on[1]) { XH[e + WR] = v1; XS[e + WR] = w1; } if (on[2]) { XH[e + 2 * WR] = v2; XS[e + 2 * WR] = w2; } if (on[3]) { XH[e + 3 * WR] = v3; XS[e + 3 * WR] = w3; } }
    barrier(CLK_LOCAL_MEM_FENCE); ZEROB(c); const uint2 r = rit[(wi * WR + l) >> 4];
    for (uint k = r.x; k < r.x + r.y; ++k) { const uint4 t = rct[k]; const uint s = 4 * (((lane & 2u ? t.z : t.y) >> (16 * (lane & 1u))) & 0xFFFFu) + i; OUTER(c, XH[s], ROW(R, t.x, i)); OUTER(c, -XS[s], ROW(K, t.x, i)); }
    PART(c, 0, 1); barrier(CLK_LOCAL_MEM_FENCE);
    const uint u = g.x + (l >> 4); if (u >= g.y) return; const uint4 o = rout[4 * u + lane]; if (o.x == NONE) return;                // work-item (u, lane, i) owns row i of its output
    const uint2 cr = run[u]; float4 v = ROW(HC, o.y, i); for (uint n = 4 * cr.x; n < 4 * (cr.x + cr.y); ++n) v += Q[4 * ((n & ~3u) * 4 + 4 * lane + (n & 3u)) + i];
    ((__global float4*)Res)[4 * (size_t)o.x + i] = v;
}

// ==== Used by the Rust engine only (lmo_engine.rs, flow Terms): what else read a table groups x atoms, atoms x groups or groups x groups ====
// F = C + L - M Rm - sum_b (P0 + P1 (e + 8) / 8)_ab Rm_b (ol_apply with the network and without damping). left = learned pair, right = X block; out = (X block, 0, 0, 0). Argument 13 = slot, as in ol_apply
KERNEL void ot_step(LISTS, __global const uint2* restrict xblk, __global const float4* restrict e, __global const float8* restrict M, GF P, GF Rm, GF L, GF C, const uint cnt, const uint slot, __global float* restrict hC, __global float* restrict hF, const float tail) {
    SETUP(1); ZEROB(a); TERMS(LOADB(s, Rm, t.y); const float4 x = (e[xblk[t.y].x] + 8.0f) / 8.0f; LOADB(p, P, 2 * t.x); LOADB(q, P, 2 * t.x + 1); ADDMUL(a, p, s); s0 *= x; s1 *= x; s2 *= x; s3 *= x; ADDMUL(a, q, s);) PART(a, 0, 1);
    OWNER; SET0(a); GATHER(a, 0, 1); const uint b = o.x; const float4 ms = M[b].lo, mp = M[b].hi; LOADB(r, Rm, b); LOADB(l, L, b); LOADB(f, C, b);
    float4 g0 = ms * r0 + a0, g1 = mp * r1 + a1, g2 = mp * r2 + a2, g3 = mp * r3 + a3;
    if (tail > 0.0f) { const float4 d = 1.0f - tail * TAIL0 / (TAIL0 + f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3); g0 *= d; g1 *= d; g2 *= d; g3 *= d; }
    const size_t n = b + (size_t)slot * cnt; STOREB(f, hC, n); f0 += l0 - STEP * g0; f1 += l1 - STEP * g1; f2 += l2 - STEP * g2; f3 += l3 - STEP * g3; STOREB(f, hF, n);
}
// Halves of ot_project2, ot_mix and ot_density: half the local memory per work-group, so more of them run at once. On a RTX 3090 two of these are faster than the fused kernel from about 700 atoms on (A and R at 10 000 atoms: 0.72 against 1.75 ms) and equal below
KERNEL void ot_project_a(LISTS, GF C, GF HC, __global float* restrict A) {
    SETUP(1); ZEROB(a); TERMS(LOADB(x, C, t.x); LOADB(y, HC, t.y); ADDMUL_TN(a, x, y);) PART(a, 0, 1);
    OWNER; SET0(a); GATHER(a, 0, 1); MIRROR(a, b); if (o.x == o.y) { SYM(a, b); } STOREB(a, A, o.x); if (o.x != o.y) { STOREB(b, A, o.y); }
}
KERNEL void ot_mix_res(LISTS, GF Res, GF B, __global float* restrict Rm) {
    SETUP(1); ZEROB(a); TERMS(LOADB(s, Res, t.x); LOADB(b, B, t.y); ADDMUL_NT(a, s, b);) PART(a, 0, 1);
    OWNER; SETB(a, Res, o.x); GATHER(a, 0, 1); STOREB(a, Rm, o.x);
}
KERNEL void ot_density_one(LISTS, GF C, GF U, const float f, __global float* restrict D) {
    SETUP(1); ZEROB(c); TERMS(LOADB(x, C, t.x); LOADB(y, U, t.y); ADDMUL_NT(c, x, y);) PART(c, 0, 1);
    OWNER; SET0(c); GATHER(c, 0, 1); SCALE(c, f); STOREB(c, D, o.x); if (o.x != o.y) { MIRROR(c, d); STOREB(d, D, o.y); }
}
// T_gh = X_g^T Y_h for all pairs (jump step: change of the overlap, symmetrized afterwards by os_lin)
KERNEL void ot_contract(LISTS, GF X, GF Y, __global float* restrict T) {
    SETUP(1); ZEROB(c); TERMS(LOADB(x, X, t.x); LOADB(y, Y, t.y); ADDMUL_TN(c, x, y);) PART(c, 0, 1);
    OWNER; SET0(c); GATHER(c, 0, 1); STOREB(c, T, o.x);
}
// Charge moved by the step X (os_moved_blocks) as one number per Y block, order of the sum as in ot_right_charge: 2 [ (C Z) . SX + (X Z - C K3) . SC ]
KERNEL void ot_moved(LISTS, GF C, GF X, GF SC, GF SX, GF R, GF K3, __global float* restrict qy) {
    SETUP(2); ZEROB(a); ZEROB(c); TERMS(LOADB(x, C, t.x); LOADB(z, R, t.y); ADDMUL_NT(a, x, z); LOADB(y, X, t.x); ADDMUL_NT(c, y, z); LOADB(m, K3, t.y); m0 = -m0; m1 = -m1; m2 = -m2; m3 = -m3; ADDMUL_NT(c, x, m);) PART(a, 0, 2); PART(c, 1, 2);
    OWNER; if (o.y != NONE) { SETB(a, C, o.y); SETB(c, X, o.y); } else { SET0(a); SET0(c); } GATHER(a, 0, 2); GATHER(c, 1, 2); LOADB(s, SC, o.x); LOADB(w_, SX, o.x);
    qy[o.x] = 2.0f * (dot(a0, w_0) + dot(a1, w_1) + dot(a2, w_2) + dot(a3, w_3) + dot(c0, s0) + dot(c1, s1) + dot(c2, s2) + dot(c3, s3));
}
// ol_groups with the diagonal blocks listed: gdiag[g] = block (g, g). os_diag_step and ol_pauli read posO on the diagonal only: called with G = 0 they take the same list in its place
__kernel void ot_groups(const uint cnt, __global const uint* xrow, __global const uint* gdiag, __global const float* C, __global const float* A, __global float4* e, __global float4* sh) {
    ITEM(cnt); float4 s = 0.0f; for (uint k = xrow[t]; k < xrow[t + 1]; ++k) { const float4 c = vload4(4 * (size_t)k, C); s += c * c; } sh[t] = s; LOADB(a, A, gdiag[t]); e[t] = (float4)(a0.x, a1.y, a2.z, a3.w);
}
// Residual on the Y pattern, only when supports are rebuilt: no list, the sorted groups of g and of the atom are merged. out block = Y block
__kernel void ot_residual_y(const uint cnt, __global const uint2* yblk, __global const uint* orow, __global const uint2* oblk, __global const uint* yrowa, __global const uint2* ywork, GF HC, GF SC, GF R, GF K, __global float* restrict E) {
    ITEM(cnt); const uint2 ga = yblk[t]; LOADB(u, HC, t); uint p = yrowa[ga.y]; const uint p1 = yrowa[ga.y + 1];
    for (uint k = orow[ga.x]; k < orow[ga.x + 1]; ++k) { const uint h = oblk[k].y; while (p < p1 && ywork[p].y < h) ++p; if (p >= p1) break;
        if (ywork[p].y == h) { const uint y = ywork[p].x; LOADB(b, HC, y); LOADB(z, R, k); ADDMUL_NT(u, b, z); LOADB(s, SC, y); LOADB(m, K, k); m0 = -m0; m1 = -m1; m2 = -m2; m3 = -m3; ADDMUL_NT(u, s, m); } }
    STOREB(u, E, t);
}
// H C and S C with the row of H staged (ol_apply2, os_apply) for well-filled rows. job = (atom, first, last entry of ywork, turn): entry 32 * (turn + k) + lane of `slot` = place of the orbital block in the row arow[b] of neighbour k, or 0xFFFF.
// The 32 threads read one line of `slot` at a time, and the blocks of one atom lie together in atom order (Xa)
#define ROWS(n) const uint lid = get_local_id(0); const uint4 jb = job[get_group_id(0)]; const uint k0 = row[jb.x], nk = row[jb.x + 1] - k0; for (uint k = lid; k < nk; k += 32) LB[k] = arow[col[k0 + k]]; for (uint e = lid; e < nk * 4; e += 32)
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void ot_rows(__global const uint4* restrict job, __global const uint2* restrict ywork, __global const uint* restrict row, __global const uint* restrict col, __global const uint* restrict arow, __global const ushort* restrict slot, GF V, GF Xa, __global float* restrict Y) {
    __local float4 LV[DMAX * 4]; __local uint LB[DMAX]; ROWS() LV[e] = vload4(4 * (size_t)k0 + e, V);
    barrier(CLK_LOCAL_MEM_FENCE); const uint t = jb.y + lid; if (t >= jb.z) return; ZEROB(y);
    for (uint k = 0; k < nk; ++k) { const uint q = slot[32 * (size_t)(jb.w + k) + lid]; if (q == 0xFFFFu) continue; LOADB(x, Xa, LB[k] + q); const float4 v0 = LV[4 * k], v1 = LV[4 * k + 1], v2 = LV[4 * k + 2], v3 = LV[4 * k + 3]; ADDMUL(y, v, x); }
    const uint o = ywork[t].x; STOREB(y, Y, o);
}
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void ot_rows2(__global const uint4* restrict job, __global const uint2* restrict ywork, __global const uint* restrict row, __global const uint* restrict col, __global const uint* restrict arow, __global const ushort* restrict slot, GF H, GF S, GF Xa, __global float* restrict HC, __global float* restrict SC) {
    __local float4 LH[DMAX * 4], LO[DMAX * 4]; __local uint LB[DMAX]; ROWS() { LH[e] = vload4(4 * (size_t)k0 + e, H); LO[e] = vload4(4 * (size_t)k0 + e, S); }
    barrier(CLK_LOCAL_MEM_FENCE); const uint t = jb.y + lid; if (t >= jb.z) return; ZEROB(y); ZEROB(z);
    for (uint k = 0; k < nk; ++k) { const uint q = slot[32 * (size_t)(jb.w + k) + lid]; if (q == 0xFFFFu) continue; LOADB(x, Xa, LB[k] + q);
        { const float4 v0 = LH[4 * k], v1 = LH[4 * k + 1], v2 = LH[4 * k + 2], v3 = LH[4 * k + 3]; ADDMUL(y, v, x); } { const float4 v0 = LO[4 * k], v1 = LO[4 * k + 1], v2 = LO[4 * k + 2], v3 = LO[4 * k + 3]; ADDMUL(z, v, x); } }
    const uint o = ywork[t].x; STOREB(y, HC, o); STOREB(z, SC, o);
}
