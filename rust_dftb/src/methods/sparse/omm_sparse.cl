// One step of occupied-orbital minimization with truncated orbitals (sparse C). Prototype driver: scripts/LBO_ML/sparse_step.py.
//   r = 1 - Ct S C,   Z = 1 + r + r^2 ~ (Ct S C)^-1,   A = Ct H C
//   C += mask * [ -M (H C - S C (1 + r) A) + 1/2 C r ]          M: learned, diagonal in the AO, polynomial in the orbital energy
//   D = 2 C Z Ct,   W = 2 C (Z A Z) Ct on the atom pairs of H, S
// Storage: 4 orbitals = one group g, blocks 4 x 4 [AO r][orbital c]. X pattern (g, atom): support of the group, holds C. Y pattern: X plus all H/S neighbours,
// holds SC, HC (complete, nothing is cut there). O pattern (g, h): all pairs whose X_g and Y_h meet. pos*[g * N + a] = block index or NONE.
// Every work-item owns one output block and gathers its inputs: no atomics; only os_apply stages data in local memory. cnt = real number of items, the range is rounded up.
#define NONE 0xFFFFFFFFu
#ifndef DFAC
#define DFAC 2.0f                  // factor of D in os_density; 1 for hs_contract, which wants K = D / 2
#endif
#define ITEM(cnt) const uint t = get_global_id(0); if (t >= (cnt)) return
#define LOADB(b, X, i) float4 b##0 = vload4(4 * (size_t)(i), X), b##1 = vload4(4 * (size_t)(i) + 1, X), b##2 = vload4(4 * (size_t)(i) + 2, X), b##3 = vload4(4 * (size_t)(i) + 3, X)
#define STOREB(b, X, i) vstore4(b##0, 4 * (size_t)(i), X); vstore4(b##1, 4 * (size_t)(i) + 1, X); vstore4(b##2, 4 * (size_t)(i) + 2, X); vstore4(b##3, 4 * (size_t)(i) + 3, X)
#define ZEROB(b) float4 b##0 = 0.0f, b##1 = 0.0f, b##2 = 0.0f, b##3 = 0.0f
#define ROWMUL(a, b) (a.x * b##0 + a.y * b##1 + a.z * b##2 + a.w * b##3)
#define ADDMUL(c, a, b) c##0 += ROWMUL(a##0, b); c##1 += ROWMUL(a##1, b); c##2 += ROWMUL(a##2, b); c##3 += ROWMUL(a##3, b)                              // c += a b
#define ADDMUL_TN(c, a, b) c##0 += a##0 .x * b##0 + a##1 .x * b##1 + a##2 .x * b##2 + a##3 .x * b##3; c##1 += a##0 .y * b##0 + a##1 .y * b##1 + a##2 .y * b##2 + a##3 .y * b##3; \
    c##2 += a##0 .z * b##0 + a##1 .z * b##1 + a##2 .z * b##2 + a##3 .z * b##3; c##3 += a##0 .w * b##0 + a##1 .w * b##1 + a##2 .w * b##2 + a##3 .w * b##3                 // c += at b
#define ADDMUL_NT(c, a, b) c##0 += (float4)(dot(a##0, b##0), dot(a##0, b##1), dot(a##0, b##2), dot(a##0, b##3)); c##1 += (float4)(dot(a##1, b##0), dot(a##1, b##1), dot(a##1, b##2), dot(a##1, b##3)); \
    c##2 += (float4)(dot(a##2, b##0), dot(a##2, b##1), dot(a##2, b##2), dot(a##2, b##3)); c##3 += (float4)(dot(a##3, b##0), dot(a##3, b##1), dot(a##3, b##2), dot(a##3, b##3))   // c += a bt

// Copy of X in atom order: groups of one atom are neighbours in memory, as os_apply reads them. ablk = (X block, group)
__kernel void os_atom_order(const uint cnt, __global const uint2* ablk, __global const float* X, __global float* Xa) { ITEM(cnt); vstore16(vload16(ablk[t].x, X), t, Xa); }
// Y_g[a] = sum_b V_ab X_g[b]. One work-group = one atom a and up to 32 of its groups; the row V_a is staged once for all of them.
// job = (a, first, last) in ywork = (Y block, group), sorted by atom; posA[b * G + g] = block of (b, g) in Xa
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void os_apply(const uint G, __global const uint4* job, __global const uint2* ywork, __global const uint* posA, __global const uint* row, __global const uint* col, __global const float* V, __global const float* Xa, __global float* Y) {
    __local float4 LV[DMAX * 4]; const uint lid = get_local_id(0); const uint4 jb = job[get_group_id(0)]; const uint k0 = row[jb.x], nk = row[jb.x + 1] - k0;
    for (uint e = lid; e < nk * 4; e += 32) LV[e] = vload4(4 * (size_t)k0 + e, V);
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint t = jb.y + lid; if (t >= jb.z) return;
    const uint2 yg = ywork[t]; ZEROB(y);
    for (uint k = 0; k < nk; ++k) { const uint p = posA[(size_t)col[k0 + k] * G + yg.y];
        if (p != NONE) { LOADB(x, Xa, p); const float4 v0 = LV[4 * k], v1 = LV[4 * k + 1], v2 = LV[4 * k + 2], v3 = LV[4 * k + 3]; ADDMUL(y, v, x); } }
    STOREB(y, Y, yg.x);
}
// P_gh = Xt_g Y_h for h >= g, and its mirror. up = (g, h, block, mirror block). one = 1: r = 1 - Xt Y; unused orbital columns keep r = 0 (no[g] = orbitals in group g)
__kernel void os_project(const uint cnt, const uint N, __global const uint4* up, __global const uint* xrow, __global const uint2* xblk, __global const uint* posY, __global const float* X, __global const float* Y,
                         __global float* P, const int one, __global const uint* no) {
    ITEM(cnt); const uint4 u = up[t]; __global const uint* pos = posY + (size_t)u.y * N; ZEROB(c);
    for (uint k = xrow[u.x]; k < xrow[u.x + 1]; ++k) { const uint p = pos[xblk[k].y]; if (p != NONE) { LOADB(x, X, k); LOADB(y, Y, p); ADDMUL_TN(c, x, y); } }
    if (one) { c0 = -c0; c1 = -c1; c2 = -c2; c3 = -c3; if (u.x == u.y) { const uint n = no[u.x]; c0.x += 1.0f; if (n > 1) c1.y += 1.0f; if (n > 2) c2.z += 1.0f; if (n > 3) c3.w += 1.0f; } }
    float4 d0 = (float4)(c0.x, c1.x, c2.x, c3.x), d1 = (float4)(c0.y, c1.y, c2.y, c3.y), d2 = (float4)(c0.z, c1.z, c2.z, c3.z), d3 = (float4)(c0.w, c1.w, c2.w, c3.w);
    if (u.x == u.y) { c0 = d0 = 0.5f * (c0 + d0); c1 = d1 = 0.5f * (c1 + d1); c2 = d2 = 0.5f * (c2 + d2); c3 = d3 = 0.5f * (c3 + d3); }
    STOREB(c, P, u.z); if (u.x != u.y) { STOREB(d, P, u.w); }
}
// C_gh = B_gh + sum_k P_gk Q_kh on the O pattern; oblk = (g, h)
__kernel void os_multiply(const uint cnt, const uint G, __global const uint2* oblk, __global const uint* orow, __global const uint* posO, __global const float* P, __global const float* Q, __global const float* B, __global float* C) {
    ITEM(cnt); const uint2 gh = oblk[t]; LOADB(b, B, t); float4 c0 = b0, c1 = b1, c2 = b2, c3 = b3; 
    for (uint k = orow[gh.x]; k < orow[gh.x + 1]; ++k) { const uint m = posO[(size_t)oblk[k].y * G + gh.y]; if (m != NONE) { LOADB(p, P, k); LOADB(q, Q, m); ADDMUL(c, p, q); } }
    STOREB(c, C, t);
}
// Charge of each X block: 2 sum_i C_mu,i (SC Z)_mu,i with Zm = Z - 1 (symmetric), then summed over the blocks of each atom
__kernel void os_charge_blocks(const uint cnt, const uint N, __global const uint2* xblk, __global const uint* orow, __global const uint2* oblk, __global const uint* posY, __global const float* C, __global const float* SC, __global const float* Zm, __global float* qb) {
    ITEM(cnt); const uint2 ga = xblk[t]; LOADB(s, SC, posY[(size_t)ga.x * N + ga.y]); float4 v0 = s0, v1 = s1, v2 = s2, v3 = s3;
    for (uint k = orow[ga.x]; k < orow[ga.x + 1]; ++k) { const uint p = posY[(size_t)oblk[k].y * N + ga.y]; if (p != NONE) { LOADB(f, SC, p); LOADB(z, Zm, k); ADDMUL_NT(v, f, z); } }
    LOADB(c, C, t); qb[t] = 2.0f * (dot(c0, v0) + dot(c1, v1) + dot(c2, v2) + dot(c3, v3));
}
__kernel void os_charges(const uint cnt, __global const uint* arow, __global const uint2* ablk, __global const float* qb, __global const float* q0, __global float* dq) {
    ITEM(cnt); float q = -q0[t]; for (uint k = arow[t]; k < arow[t + 1]; ++k) q += qb[ablk[k].x]; dq[t] = q;
}
__kernel void os_potential(const uint cnt, __global const float* gam, __global const float* dq, __global float* v) {
    ITEM(cnt); __global const float* g = gam + (size_t)t * cnt; float s = 0.0f; for (uint b = 0; b < cnt; ++b) s += g[b] * dq[b]; v[t] = s;
}
__kernel void os_hamiltonian(const uint cnt, __global const uint* brow, __global const uint* col, __global const float* H0, __global const float* S, __global const float* v, __global float* H) {
    ITEM(cnt); vstore16(vload16(t, H0) + 0.5f * (v[brow[t]] + v[col[t]]) * vload16(t, S), t, H);
}
// Learned step: F = C + dC, stored with C in the ring of os_mix. L = (1 + r) A, Lt block (h, g) is reached through mir[]. th[a] = two coefficients for s (xy) and p (zw): M = th.x + th.y * x, x = (e_i - E0) / EW, clamped at mmin > 0
__kernel void os_step(const uint cnt, const uint N, __global const uint2* xblk, __global const uint* orow, __global const uint2* oblk, __global const uint* mir, __global const uint* posX, __global const uint* posY, __global const uint* posO, const uint G,
                      __global const float* C, __global const float* SC, __global const float* HC, __global const float* R, __global const float* A, __global const float* L, __global const float4* th, const float4 en, const uint slot, __global float* hC, __global float* hF) {
    ITEM(cnt); const uint2 ga = xblk[t]; ZEROB(u); ZEROB(o);
    for (uint k = orow[ga.x]; k < orow[ga.x + 1]; ++k) { const size_t h = (size_t)oblk[k].y * N + ga.y; const uint p = posY[h];
        if (p != NONE) { LOADB(s, SC, p); LOADB(l, L, mir[k]); ADDMUL(u, s, l); const uint q = posX[h]; if (q != NONE) { LOADB(c, C, q); LOADB(r, R, k); ADDMUL_NT(o, c, r); } } }
    LOADB(h, HC, posY[(size_t)ga.x * N + ga.y]); LOADB(c, C, t); LOADB(a, A, posO[(size_t)ga.x * G + ga.x]);
    const float4 x = ((float4)(a0.x, a1.y, a2.z, a3.w) - en.x) * en.y, ms = fmax(th[ga.y].x + th[ga.y].y * x, en.z), mp = fmax(th[ga.y].z + th[ga.y].w * x, en.z);
    c0 += 0.5f * o0 - ms * (h0 - u0); c1 += 0.5f * o1 - mp * (h1 - u1); c2 += 0.5f * o2 - mp * (h2 - u2); c3 += 0.5f * o3 - mp * (h3 - u3);
    const size_t e = t + (size_t)slot * cnt; vstore16(vload16(t, C), e, hC); STOREB(c, hF, e);
}
// U_g[b] = w C_g[b] + sum_h C_h[b] K_hg on the Y pattern, K symmetric
__kernel void os_right(const uint cnt, const uint N, __global const uint2* yblk, __global const uint* orow, __global const uint2* oblk, __global const uint* posX, __global const float* C, __global const float* K, const float w, __global float* U) {
    ITEM(cnt); const uint2 ga = yblk[t]; ZEROB(u); const uint self = posX[(size_t)ga.x * N + ga.y]; if (self != NONE && w != 0.0f) { LOADB(c, C, self); u0 = w * c0; u1 = w * c1; u2 = w * c2; u3 = w * c3; }
    for (uint k = orow[ga.x]; k < orow[ga.x + 1]; ++k) { const uint p = posX[(size_t)oblk[k].y * N + ga.y]; if (p != NONE) { LOADB(c, C, p); LOADB(z, K, k); ADDMUL_NT(u, c, z); } }
    STOREB(u, U, t);
}
// D_ab = 2 sum_g C_g[a] U_g[b]t, W with E instead of U; ablk = (X block, group) of all groups on atom a
__kernel void os_density(const uint cnt, const uint N, __global const uint* brow, __global const uint* col, __global const uint* arow, __global const uint2* ablk, __global const uint* posY, __global const float* C, __global const float* U, __global const float* E, __global float* D, __global float* W) {
    ITEM(cnt); const uint a = brow[t], b = col[t]; ZEROB(d); ZEROB(w);
    for (uint k = arow[a]; k < arow[a + 1]; ++k) { const uint2 xg = ablk[k]; const uint p = posY[(size_t)xg.y * N + b]; if (p != NONE) { LOADB(c, C, xg.x); LOADB(u, U, p); LOADB(e, E, p); ADDMUL_NT(d, c, u); ADDMUL_NT(w, c, e); } }
    d0 *= DFAC; d1 *= DFAC; d2 *= DFAC; d3 *= DFAC; w0 *= 2.0f; w1 *= 2.0f; w2 *= 2.0f; w3 *= 2.0f; STOREB(d, D, t); STOREB(w, W, t);
}
// Anderson mixing over the last two steps, against oscillating charges: C = F_k - sum_i c_i (F_k - F_i), c minimizes |G_k - sum_i c_i (G_k - G_i)|, G = F - C.
// hC, hF: rings of 3 slots of nx blocks; k = newest slot, nh = older slots in use (0..2). No host in the loop: dots -> solve -> mix.
#define SLOT3(j) ((k + 3 - (j)) % 3)
__kernel void os_mix_dots(const uint cnt, const uint nx, const int k, const int nh, __global const float* hC, __global const float* hF, __global float* part) {
    ITEM(cnt); float8 s = 0.0f;
#define GG(j) (vload16(b + SLOT3(j) * (size_t)nx, hF) - vload16(b + SLOT3(j) * (size_t)nx, hC))
#define DOT16(a, b) (dot(a.lo.lo, b.lo.lo) + dot(a.lo.hi, b.lo.hi) + dot(a.hi.lo, b.hi.lo) + dot(a.hi.hi, b.hi.hi))
    if (nh > 0) for (uint b = t; b < nx; b += cnt) { const float16 g = GG(0), d1 = g - GG(1), d2 = nh > 1 ? g - GG(2) : (float16)(0.0f);
        s += (float8)(DOT16(d1, d1), DOT16(d1, d2), DOT16(d2, d2), DOT16(d1, g), DOT16(d2, g), DOT16(g, g), 0.0f, 0.0f); }
    vstore8(s, t, part);
}
__kernel void os_mix_solve(const uint nparts, const int nh, __global const float* part, __global float* c) {
    float8 s = 0.0f; for (uint i = 0; i < nparts; ++i) s += vload8(i, part);
    float2 x = 0.0f; const float reg = 1e-5f * (s.s0 + s.s2);
    if (nh == 1 && s.s0 > 0.0f) x.x = s.s3 / (s.s0 + reg);
    if (nh == 2) { const float a = s.s0 + reg, b = s.s1, d = s.s2 + reg, det = a * d - b * b; if (det > 0.0f) x = (float2)(d * s.s3 - b * s.s4, a * s.s4 - b * s.s3) / det; }
    vstore2(x, 0, c);
}
__kernel void os_mix(const uint cnt, const int k, const int nh, __global const float* hF, __global const float* c, __global float* C) {
    ITEM(cnt); const float16 f = vload16(t + SLOT3(0) * (size_t)cnt, hF); float16 x = f;
    if (nh > 0) x -= c[0] * (f - vload16(t + SLOT3(1) * (size_t)cnt, hF)); if (nh > 1) x -= c[1] * (f - vload16(t + SLOT3(2) * (size_t)cnt, hF));
    vstore16(x, t, C);
}

// ===== One step per geometry (2026-12-25): overlapping orbitals, carried inverse overlap, charge screening. Driver: scripts/LBO_ML/sparse_onestep.py, equations: Solver_Design.md, last section =====
// out = a P + b Q; sym = 1: symmetrized through the mirror blocks
__kernel void os_lin(const uint cnt, __global const uint* mir, const float a, __global const float* P, const float b, __global const float* Q, const int sym, __global float* out) {
    ITEM(cnt); float16 x = a * vload16(t, P) + b * vload16(t, Q);
    if (sym) { const uint m = mir[t]; const float16 y = a * vload16(m, P) + b * vload16(m, Q); x = 0.5f * (x + y.s048c159d26ae37bf); }
    vstore16(x, t, out);
}
// Res = HC (1 + Zm) - SC K,  K = Z A Z, on the X pattern: true gradient for overlapping orbitals
__kernel void os_residual(const uint cnt, const uint N, __global const uint2* xblk, __global const uint* orow, __global const uint2* oblk, __global const uint* posY, __global const float* HC, __global const float* SC, __global const float* Zm, __global const float* K, __global float* Res) {
    ITEM(cnt); const uint2 ga = xblk[t]; LOADB(u, HC, posY[(size_t)ga.x * N + ga.y]);
    for (uint k = orow[ga.x]; k < orow[ga.x + 1]; ++k) { const uint p = posY[(size_t)oblk[k].y * N + ga.y];
        if (p != NONE) { LOADB(h, HC, p); LOADB(z, Zm, k); ADDMUL_NT(u, h, z); LOADB(s, SC, p); LOADB(m, K, k); m0 = -m0; m1 = -m1; m2 = -m2; m3 = -m3; ADDMUL_NT(u, s, m); } }
    STOREB(u, Res, t);
}
// X = w C + n/2 C diag(r) - M Res, M = the 14 numbers. Prediction: w = 0, n = 0; final step: w = n = 1 (own block only, C may be the output)
__kernel void os_diag_step(const uint cnt, const uint G, __global const uint2* xblk, __global const uint* posO, __global const float* C, __global const float* R, __global const float* A, __global const float* Res, __global const float4* th, const float4 en, const float w, const float n, __global float* X) {
    ITEM(cnt); const uint2 ga = xblk[t]; const uint o = posO[(size_t)ga.x * G + ga.x]; LOADB(a, A, o); LOADB(r, R, o); LOADB(c, C, t); LOADB(g, Res, t); const float4 f = w + 0.5f * n * (float4)(r0.x, r1.y, r2.z, r3.w), x = ((float4)(a0.x, a1.y, a2.z, a3.w) - en.x) * en.y, ms = fmax(th[ga.y].x + th[ga.y].y * x, en.z), mp = fmax(th[ga.y].z + th[ga.y].w * x, en.z);
    c0 = f * c0 - ms * g0; c1 = f * c1 - mp * g1; c2 = f * c2 - mp * g2; c3 = f * c3 - mp * g3; STOREB(c, X, t);
}
// dO_gh = X_gt SC_h + SC_gt X_h: change of the overlap by the step X
__kernel void os_overlap_change(const uint cnt, const uint N, __global const uint4* up, __global const uint* xrow, __global const uint2* xblk, __global const uint* posY, __global const float* X, __global const float* SC, __global float* P) {
    ITEM(cnt); const uint4 u = up[t]; ZEROB(c); __global const uint* ph = posY + (size_t)u.y * N; __global const uint* pg = posY + (size_t)u.x * N;
    for (uint k = xrow[u.x]; k < xrow[u.x + 1]; ++k) { const uint p = ph[xblk[k].y]; if (p != NONE) { LOADB(x, X, k); LOADB(y, SC, p); ADDMUL_TN(c, x, y); } }
    for (uint k = xrow[u.y]; k < xrow[u.y + 1]; ++k) { const uint p = pg[xblk[k].y]; if (p != NONE) { LOADB(x, X, k); LOADB(y, SC, p); ADDMUL_TN(c, y, x); } }
    STOREB(c, P, u.z); if (u.x != u.y) { const float16 m = vload16(u.z, P); vstore16(m.s048c159d26ae37bf, u.w, P); }
}
// Charge moved by the step X, one number per X block: 2 [ X.(SC Z) + C.(SX Z - SC K3) ], K3 = Z dO Z removes the part that only mixes occupied orbitals
__kernel void os_moved_blocks(const uint cnt, const uint N, __global const uint2* xblk, __global const uint* orow, __global const uint2* oblk, __global const uint* posY, __global const float* C, __global const float* X, __global const float* SC, __global const float* SX, __global const float* Zm, __global const float* K3, __global float* qb) {
    ITEM(cnt); const uint2 ga = xblk[t]; const uint self = posY[(size_t)ga.x * N + ga.y]; LOADB(v, SC, self); LOADB(u, SX, self);
    for (uint k = orow[ga.x]; k < orow[ga.x + 1]; ++k) { const uint p = posY[(size_t)oblk[k].y * N + ga.y];
        if (p != NONE) { LOADB(s, SC, p); LOADB(z, Zm, k); ADDMUL_NT(v, s, z); LOADB(y, SX, p); ADDMUL_NT(u, y, z); LOADB(m, K3, k); m0 = -m0; m1 = -m1; m2 = -m2; m3 = -m3; ADDMUL_NT(u, s, m); } }
    LOADB(c, C, t); LOADB(x, X, t); qb[t] = 2.0f * (dot(x0, v0) + dot(x1, v1) + dot(x2, v2) + dot(x3, v3) + dot(c0, u0) + dot(c1, u1) + dot(c2, u2) + dot(c3, u3));
}
// v += f gamma dq
__kernel void os_potential_add(const uint cnt, __global const float* gam, __global const float* dq, const float f, __global float* v) {
    ITEM(cnt); __global const float* g = gam + (size_t)t * cnt; float s = 0.0f; for (uint b = 0; b < cnt; ++b) s += g[b] * dq[b]; v[t] += f * s;
}
