// Learned local step for localized orbitals and everything around it that depends on the geometry. Compiled together with sparse_hs.cl (H0, S, forces), sparse_gamma.cl and omm_sparse.cl (block formats, macros).
// Driver: scripts/LBO_ML/lmo_cl.py. Reference in f64: scripts/LBO_ML/stencil.py (class Stencil, L = 0, B = H = P = 1, W = 32, O = 8), lo_torch.py (local_rotation_fast, run).
// p order (y, z, x). Every work-item owns its output and gathers its inputs.
#define NW 32
#define NB 8
#define NR 10
#define SILU(x) ((x) / (1.0f + exp(-(x))))
#define EV 27.211386f
#define UVEC(d, ir) ((float3)((d).y, (d).z, (d).x) * (ir))

// gamma(r) = (1 - s(r)) / r with s tabulated per element pair (value and derivative x step; cubic Hermite, r in Bohr): the closed formula of sparse_gamma.cl loses all digits in f32 when two Hubbard U are nearly equal (H-N: 0.04 eV wrong)
#define GDR 0.05f
#define GNT 512
inline float2 gam_s(__global const float2* tab, const uint pair, const float r) { const float y = r / GDR; const int i = (int)y; if (i >= GNT - 1) return 0.0f; const float t = y - i, u = 1.0f - t; const float2 a = tab[pair * GNT + i], b = tab[pair * GNT + i + 1];
    return (float2)(u * u * ((1 + 2 * t) * a.x + t * a.y) + t * t * ((3 - 2 * t) * b.x - u * b.y), (6 * t * u * (b.x - a.x) + u * (1 - 3 * t) * a.y + t * (3 * t - 2) * b.y) / GDR); }
// gamma matrix [eV], once per geometry
__kernel void ol_gamma(const uint n, __global const float4* x, __global const uint* z, __global const float2* tab, __global float* g) {
    const uint i = get_global_id(1), j = get_global_id(0); if (i >= n || j >= n) return;
    const float3 d = x[i].xyz - x[j].xyz; const float r = sqrt(dot(d, d)) * A2B; g[(size_t)i * n + j] = EV * (i == j ? x[i].w : (1.0f - gam_s(tab, z[i] * 4 + z[j], r).x) / r);
}
// Force of the charge interaction [eV / Å], one work-item per atom
__kernel void ol_gamma_force(const uint cnt, __global const float4* x, __global const uint* z, __global const float2* tab, __global const float* dq, __global float4* f) {
    ITEM(cnt); float3 s = 0.0f; for (uint j = 0; j < cnt; ++j) { if (j == t) continue; const float3 d = x[t].xyz - x[j].xyz; const float r = sqrt(dot(d, d)) * A2B; const float2 g = gam_s(tab, z[t] * 4 + z[j], r); s += (dq[j] * ((1.0f - g.x) / r + g.y) / (r * r)) * d; }
    f[t] = (float4)(s * (EV * A2B * A2B * dq[t]), 0.0f);
}
// Best rotation of the surroundings of every atom (bonded neighbours and their neighbours) from geometry x0 to x1: Horn's quaternion matrix, largest eigenvector by repeated squaring. R[3a..3a+2] = rows in p order
__kernel void ol_turn(const uint cnt, __global const uint* nrow, __global const uint* ncol, __global const float4* x0, __global const float4* x1, __global float4* R) {
    ITEM(cnt); float3 a = (float3)(0.1f, 0, 0), b = (float3)(0, 0.1f, 0), c = (float3)(0, 0, 0.1f);
    for (uint k = nrow[t]; k < nrow[t + 1]; ++k) { const float3 p = x0[ncol[k]].xyz - x0[t].xyz, q = x1[ncol[k]].xyz - x1[t].xyz; a += p.x * q; b += p.y * q; c += p.z * q; }
    float4 k0 = (float4)(a.x + b.y + c.z, b.z - c.y, c.x - a.z, a.y - b.x), k1 = (float4)(k0.y, a.x - b.y - c.z, a.y + b.x, c.x + a.z), k2 = (float4)(k0.z, k1.z, b.y - a.x - c.z, b.z + c.y), k3 = (float4)(k0.w, k1.w, k2.w, c.z - a.x - b.y);
    float s = 1.0f / (sqrt(dot(k0, k0) + dot(k1, k1) + dot(k2, k2) + dot(k3, k3)) + 1e-12f); k0 *= s; k1 *= s; k2 *= s; k3 *= s; k0.x += 1; k1.y += 1; k2.z += 1; k3.w += 1;
    for (int i = 0; i < 14; ++i) { const float4 m0 = k0, m1 = k1, m2 = k2, m3 = k3;
        #define SQ(m) (m.x * m0 + m.y * m1 + m.z * m2 + m.w * m3)
        k0 = SQ(m0); k1 = SQ(m1); k2 = SQ(m2); k3 = SQ(m3); s = 1.0f / sqrt(dot(k0, k0) + dot(k1, k1) + dot(k2, k2) + dot(k3, k3)); k0 *= s; k1 *= s; k2 *= s; k3 *= s; }
    float4 q = k0; float n = dot(k0, k0); if (dot(k1, k1) > n) { q = k1; n = dot(k1, k1); } if (dot(k2, k2) > n) { q = k2; n = dot(k2, k2); } if (dot(k3, k3) > n) { q = k3; n = dot(k3, k3); }
    q /= sqrt(n); const float w = q.x, x = q.y, y = q.z, z = q.w;
    R[3 * t] = (float4)(1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * y + w * z), 0); R[3 * t + 1] = (float4)(2 * (y * z + w * x), 1 - 2 * (x * x + y * y), 2 * (x * z - w * y), 0); R[3 * t + 2] = (float4)(2 * (x * y - w * z), 2 * (x * z + w * y), 1 - 2 * (y * y + z * z), 0);
}
// Start for the new geometry: the last corrected orbitals C enter the ring hist (5 slots), all five are turned, C = sum of the five with fixed weights (five = 1) or the last one turned (five = 0). slot = place of the newest
__kernel void ol_start(const uint cnt, __global const uint2* xblk, __global const float4* R, const uint slot, const int five, __global float* hist, __global float* C) {
    ITEM(cnt); const uint a = xblk[t].y; const float4 r0 = R[3 * a], r1 = R[3 * a + 1], r2 = R[3 * a + 2]; const float w[5] = {1.65f, -0.08f, -0.77f, 0.04f, 0.16f}; ZEROB(s);
    for (uint j = 0; j < 5; ++j) { const size_t e = (size_t)((slot + 5 - j) % 5) * cnt + t; float4 c0, c1, c2, c3;
        if (j == 0) { LOADB(q, C, t); c0 = q0; c1 = q1; c2 = q2; c3 = q3; } else { LOADB(q, hist, e); c0 = q0; c1 = q1; c2 = q2; c3 = q3; }
        const float4 p1 = r0.x * c1 + r0.y * c2 + r0.z * c3, p2 = r1.x * c1 + r1.y * c2 + r1.z * c3, p3 = r2.x * c1 + r2.y * c2 + r2.z * c3; c1 = p1; c2 = p2; c3 = p3; STOREB(c, hist, e);
        const float f = five ? w[j] : (j == 0 ? 1.0f : 0.0f); s0 += f * c0; s1 += f * c1; s2 += f * c2; s3 += f * c3; }
    STOREB(s, C, t);
}
// Weak pull towards reference orbitals that turn with the atoms, C += f (Cref - C): keeps the orbitals from mixing among themselves until their tails reach the ends of the supports (E45)
__kernel void ol_pull(const uint cnt, __global const uint2* xblk, __global const float4* R, const float f, __global float* Cref, __global float* C) {
    ITEM(cnt); const uint a = xblk[t].y; const float4 r0 = R[3 * a], r1 = R[3 * a + 1], r2 = R[3 * a + 2]; LOADB(q, Cref, t); const float4 p1 = r0.x * q1 + r0.y * q2 + r0.z * q3, p2 = r1.x * q1 + r1.y * q2 + r1.z * q3, p3 = r2.x * q1 + r2.y * q2 + r2.z * q3; q1 = p1; q2 = p2; q3 = p3; STOREB(q, Cref, t);
    LOADB(c, C, t); c0 += f * (q0 - c0); c1 += f * (q1 - c1); c2 += f * (q2 - c2); c3 += f * (q3 - c3); STOREB(c, C, t);
}
// Atom part of the network, once per geometry: h = net(element, 2 dq, v / 4), then its share in the first layers of the pair network (pa, pb) and of the orbital network (oa). Tb = bond tensor (nearest neighbours) for the pi character
__kernel void ol_atoms(const uint cnt, __global const uint* z, __global const float* dq, __global const float* v, __global const float4* x, __global const uint* row, __global const uint* col, __constant float* emb, __constant float* w0, __constant float* b0_, __constant float* w1, __constant float* b1_, __constant float* wp, __constant float* wo,
                       __global float* pa, __global float* pb, __global float* oa, __global float8* Tb) {
    ITEM(cnt); float f[NW + 2], g[NW], h[NW]; for (int i = 0; i < NW; ++i) f[i] = emb[z[t] * NW + i]; f[NW] = 2.0f * dq[t]; f[NW + 1] = 0.25f * v[t];
    for (int i = 0; i < NW; ++i) { float s = b0_[i]; for (int j = 0; j < NW + 2; ++j) s += w0[i * (NW + 2) + j] * f[j]; g[i] = SILU(s); }
    for (int i = 0; i < NW; ++i) { float s = b1_[i]; for (int j = 0; j < NW; ++j) s += w1[i * NW + j] * g[j]; h[i] = s; }
    for (int i = 0; i < NW; ++i) { float s = 0, u = 0; for (int j = 0; j < NW; ++j) { s += wp[i * (2 * NW + 2 * NR) + j] * h[j]; u += wp[i * (2 * NW + 2 * NR) + NW + j] * h[j]; } pa[t * NW + i] = s; pb[t * NW + i] = u; }
    for (int i = 0; i < NB; ++i) { float s = 0; for (int j = 0; j < NW; ++j) s += wo[i * (NW + 5) + j] * h[j]; oa[t * NB + i] = s; }
    float8 T = 0.0f; for (uint k = row[t]; k < row[t + 1]; ++k) { const uint b = col[k]; if (b == t) continue; const float3 d = x[b].xyz - x[t].xyz; const float r2 = dot(d, d); if (r2 >= 2.6f * 2.6f) continue; float c = 1.0f - r2 / (2.6f * 2.6f); c *= c; const float3 u = UVEC(d, 1.0f / sqrt(r2)); T += c * (float8)(u.x * u.x, u.y * u.y, u.z * u.z, u.x * u.y, u.x * u.z, u.y * u.z, 0, 0); }
    Tb[t] = T;
}
// Pair network: ten Slater-Koster numbers for the directed pair prs = (a, b, block of (a, b) in H0 and S, mirror pair)
__kernel void ol_pairs(const uint cnt, __global const uint4* prs, __global const float4* x, __global const float* H0, __global const float* S, __global const float* pa, __global const float* pb, __constant float* wp, __constant float* b0_, __constant float* w1, __constant float* b1_, __constant float* w2, __constant float* b2_, __global float* g) {
    ITEM(cnt); const uint4 p = prs[t]; const float3 d = x[p.y].xyz - x[p.x].xyz; const float r = sqrt(dot(d, d)); if (r >= 4.0f) { for (int i = 0; i < 10; ++i) g[t * 10 + i] = 0.0f; return; }
    const float3 u = UVEC(d, 1.0f / r); float f[2 * NR], q[NW], h[NW]; for (int i = 0; i < NR; ++i) { const float y = (r - (0.9f + i * (3.1f / 9.0f))) / (0.6f * 3.1f / 9.0f + 0.05f); f[i] = exp(-y * y); }
    for (int m = 0; m < 2; ++m) { const float c = m ? 1.0f : 0.1f; float4 k0, k1, k2, k3; if (m) { LOADB(q, S, p.z); k0 = q0; k1 = q1; k2 = q2; k3 = q3; } else { LOADB(q, H0, p.z); k0 = q0; k1 = q1; k2 = q2; k3 = q3; }
        const float pp = u.x * dot(k1.yzw, u) + u.y * dot(k2.yzw, u) + u.z * dot(k3.yzw, u); __private float* o = f + NR + 5 * m; o[0] = c * k0.x; o[1] = c * dot(k0.yzw, u); o[2] = c * (k1.x * u.x + k2.x * u.y + k3.x * u.z); o[3] = c * pp; o[4] = 0.5f * c * (k1.y + k2.z + k3.w - pp); }
    for (int i = 0; i < NW; ++i) { float s = b0_[i] + pa[p.x * NW + i] + pb[p.y * NW + i]; for (int j = 0; j < 2 * NR; ++j) s += wp[i * (2 * NW + 2 * NR) + 2 * NW + j] * f[j]; q[i] = SILU(s); }
    for (int i = 0; i < NW; ++i) { float s = b1_[i]; for (int j = 0; j < NW; ++j) s += w1[i * NW + j] * q[j]; h[i] = SILU(s); }
    float c = 1.0f - r * r / 16.0f; c *= 0.1f * c; for (int i = 0; i < 10; ++i) { float s = b2_[i]; for (int j = 0; j < NW; ++j) s += w2[i * NW + j] * h[j]; g[t * 10 + i] = c * s; }
}
// Two symmetric 4 x 4 blocks per pair (constant and linear in the orbital energy); rows of missing p orbitals are zero
__kernel void ol_pair_blocks(const uint cnt, __global const uint4* prs, __global const float4* x, __global const uint* norb, __global const float* g, __global float* P) {
    ITEM(cnt); const uint4 p = prs[t]; const float3 d = x[p.y].xyz - x[p.x].xyz; const float3 u = UVEC(d, 1.0f / sqrt(dot(d, d))); __global const float* a = g + 10 * t; __global const float* b = g + 10 * p.w; const float on = norb[p.x] > 1 ? 1.0f : 0.0f;
    for (int q = 0; q < 2; ++q) { const float ss = 0.5f * (a[q] + b[q]), ps = 0.5f * (a[4 + q] + b[4 + q]), pp = 0.5f * (a[6 + q] + b[6 + q]), sp = a[2 + q], sq = b[2 + q], e = ps - pp;
        const float4 m0 = (float4)(ss, sp * u.x, sp * u.y, sp * u.z), m1 = on * (float4)(-sq * u.x, e * u.x * u.x + pp, e * u.x * u.y, e * u.x * u.z), m2 = on * (float4)(-sq * u.y, e * u.y * u.x, e * u.y * u.y + pp, e * u.y * u.z), m3 = on * (float4)(-sq * u.z, e * u.z * u.x, e * u.z * u.y, e * u.z * u.z + pp); const size_t o = 2 * (size_t)t + q; STOREB(m, P, o); }
}
// Per group: orbital energies (diagonal of A) and s share of each orbital
__kernel void ol_groups(const uint cnt, __global const uint* xrow, __global const uint* posO, __global const float* C, __global const float* A, __global float4* e, __global float4* sh) {
    ITEM(cnt); float4 s = 0.0f; for (uint k = xrow[t]; k < xrow[t + 1]; ++k) { const float4 c = vload4(4 * (size_t)k, C); s += c * c; } sh[t] = s; LOADB(a, A, posO[(size_t)t * cnt + t]); e[t] = (float4)(a0.x, a1.y, a2.z, a3.w);
}
// Diagonal part M (4 orbitals: s, p) = 14 numbers x exp(orbital network); net = 0: only the 14 numbers
__kernel void ol_orbitals(const uint cnt, __global const uint2* xblk, __global const float* C, __global const float4* e, __global const float4* sh, __global const float4* th, const float4 en, const int net, __global const float* oa, __global const float8* Tb, __constant float* wo, __constant float* b0_, __constant float* w1, __constant float* b1_, __constant float* w2, __constant float* b2_, __global float8* M) {
    ITEM(cnt); const uint2 ga = xblk[t]; const float4 x = (e[ga.x] - en.x) * en.y; float4 ms = fmax(th[ga.y].x + th[ga.y].y * x, en.z), mp = fmax(th[ga.y].z + th[ga.y].w * x, en.z);
    if (net) { LOADB(c, C, t); const float8 T = Tb[ga.y]; const float4 ws = c0 * c0, wp = c1 * c1 + c2 * c2 + c3 * c3, pi = (T.s0 * c1 * c1 + T.s1 * c2 * c2 + T.s2 * c3 * c3 + 2.0f * (T.s3 * c1 * c2 + T.s4 * c1 * c3 + T.s5 * c2 * c3)) / (wp + 1e-6f), f0 = (log10(ws + 1e-6f) + 3.0f) / 3.0f, f1 = (log10(wp + 1e-6f) + 3.0f) / 3.0f, f2 = (e[ga.x] + 10.0f) / 8.0f, f3 = sh[ga.x]; float4 q[NB], h[NB];
        for (int i = 0; i < NB; ++i) { __constant float* w = wo + i * (NW + 5) + NW; const float4 s = b0_[i] + oa[ga.y * NB + i] + w[0] * f0 + w[1] * f1 + w[2] * f2 + w[3] * f3 + w[4] * pi; q[i] = SILU(s); }
        for (int i = 0; i < NB; ++i) { float4 s = b1_[i]; for (int j = 0; j < NB; ++j) s += w1[i * NB + j] * q[j]; h[i] = SILU(s); }
        float4 os = b2_[0], op = b2_[1]; for (int j = 0; j < NB; ++j) { os += w2[j] * h[j]; op += w2[NB + j] * h[j]; } ms *= exp(clamp(os, -3.0f, 3.0f)); mp *= exp(clamp(op, -3.0f, 3.0f)); }
    M[t] = (float8)(ms, mp);
}
// Coupling of orbitals with |A_ij| > 0.1 eV. Block (g, h) holds B_ji at [i in g][j in h], ready for ADDMUL_NT; r and A are symmetric
__kernel void ol_couple(const uint cnt, __global const uint2* oblk, __global const float* A, __global const float* R, __global const float4* e, __constant float* w0, __constant float* b0_, __constant float* w1, __constant float* b1_, __constant float* w2, __constant float* b2_, __global float* B) {
    ITEM(cnt); const uint2 gh = oblk[t]; const float4 ei = (e[gh.x] + 8.0f) / 8.0f, ej = (e[gh.y] + 8.0f) / 8.0f;
    for (int i = 0; i < 4; ++i) { const float4 a = vload4(4 * (size_t)t + i, A), r = vload4(4 * (size_t)t + i, R), aa = fabs(a); int4 on = aa > 0.1f; if (gh.x == gh.y) { if (i == 0) on.x = 0; if (i == 1) on.y = 0; if (i == 2) on.z = 0; if (i == 3) on.w = 0; }
        float4 out = 0.0f; if (any(on)) { const float4 f0 = aa / 3.0f, f1 = log10(aa + 1e-3f), f2 = 20.0f * fabs(r); const float f4 = i == 0 ? ei.x : i == 1 ? ei.y : i == 2 ? ei.z : ei.w; float4 q[16], h[16];
            for (int k = 0; k < 16; ++k) { const float4 s = b0_[k] + w0[5 * k] * f0 + w0[5 * k + 1] * f1 + w0[5 * k + 2] * f2 + w0[5 * k + 3] * ej + w0[5 * k + 4] * f4; q[k] = SILU(s); }
            for (int k = 0; k < 16; ++k) { float4 s = b1_[k]; for (int j = 0; j < 16; ++j) s += w1[16 * k + j] * q[j]; h[k] = SILU(s); }
            float4 p0 = b2_[0], p1 = b2_[1]; for (int j = 0; j < 16; ++j) { p0 += w2[j] * h[j]; p1 += w2[16 + j] * h[j]; } out = select((float4)(0.0f), a * p0 + 5.0f * r * p1, on); }
        vstore4(out, 4 * (size_t)t + i, B); }
}
// Rm = Res + Res B (coupled residual) and L = 1/2 C r' : full restoring of the norm, and 0.3 x the part of mutual overlaps beyond 0.1 (E35: keeps the orbitals from drifting together)
// Push of overlapping orbitals: weight PUSH on overlaps beyond DEAD (PUSH 1, DEAD 0: first-order Loewdin orthogonalization)
#ifndef DREV
#define DREV 0.4f     // reversed part of the previous step that counts as overshoot
#endif
#ifndef TAIL0
#define TAIL0 1e-4f   // weight of an orbital on an atom below which it counts as a tail (E46)
#endif
#ifndef STEP
#define STEP 1.0f     // length of the learned step (E45)
#endif
#ifndef PUSH
#define PUSH 0.3f
#define DEAD 0.1f
#endif
// No inverse overlap: Z = 1 + R, R = 1 - O, and Z A Z ~ A + R o (e_i + e_j), element by element (e = diagonal of A): exact for diagonal A to first order in R
__kernel void ol_pauli(const uint cnt, const uint G, __global const uint2* oblk, __global const uint* posO, __global const float* A, __global const float* R, __global float* K) {
    ITEM(cnt); const uint2 gh = oblk[t]; LOADB(a, A, posO[(size_t)gh.x * G + gh.x]); LOADB(b, A, posO[(size_t)gh.y * G + gh.y]); const float4 ei = (float4)(a0.x, a1.y, a2.z, a3.w), ej = (float4)(b0.x, b1.y, b2.z, b3.w);
    LOADB(x, A, t); LOADB(r, R, t); x0 += r0 * (ei.x + ej); x1 += r1 * (ei.y + ej); x2 += r2 * (ei.z + ej); x3 += r3 * (ei.w + ej); STOREB(x, K, t);
}
__kernel void ol_mix(const uint cnt, const uint N, __global const uint2* xblk, __global const uint* orow, __global const uint2* oblk, __global const uint* posX, __global const float* Res, __global const float* B, const int net, __global const float* C, __global const float* R, __global float* Rm, __global float* L) {
    ITEM(cnt); const uint2 ga = xblk[t]; LOADB(u, Res, t); ZEROB(o);
    for (uint k = orow[ga.x]; k < orow[ga.x + 1]; ++k) { const uint h = oblk[k].y, p = posX[(size_t)h * N + ga.y]; if (p == NONE) continue; if (net) { LOADB(s, Res, p); LOADB(b, B, k); ADDMUL_NT(u, s, b); }
        LOADB(r, R, k); float4 q0, q1, q2, q3; q0 = PUSH * sign(r0) * fmax(fabs(r0) - DEAD, 0.0f); q1 = PUSH * sign(r1) * fmax(fabs(r1) - DEAD, 0.0f); q2 = PUSH * sign(r2) * fmax(fabs(r2) - DEAD, 0.0f); q3 = PUSH * sign(r3) * fmax(fabs(r3) - DEAD, 0.0f);
        if (h == ga.x) { q0.x = r0.x; q1.y = r1.y; q2.z = r2.z; q3.w = r3.w; } LOADB(c, C, p); ADDMUL_NT(o, c, q); }
    STOREB(u, Rm, t); o0 *= 0.5f; o1 *= 0.5f; o2 *= 0.5f; o3 *= 0.5f; STOREB(o, L, t);
}
// C += L: only the push of ol_mix, right after the atoms have moved
__kernel void ol_push(const uint cnt, __global const float* L, __global float* C) { ITEM(cnt); LOADB(l, L, t); LOADB(c, C, t); c0 += l0; c1 += l1; c2 += l2; c3 += l3; STOREB(c, C, t); }
// ---- Two combined products per geometry (E44): the charges n are extrapolated before the orbitals are touched, so H is known and H C and S C come from one kernel. ----
// (H C, S C) in one pass, layout of os_apply
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void ol_apply2(const uint G, __global const uint4* job, __global const uint2* ywork, __global const uint* posA, __global const uint* row, __global const uint* col, __global const float* H, __global const float* S, __global const float* Xa, __global float* HX, __global float* SX) {
    __local float4 LH[DMAX * 4], LO[DMAX * 4]; const uint lid = get_local_id(0); const uint4 jb = job[get_group_id(0)]; const uint k0 = row[jb.x], nk = row[jb.x + 1] - k0;
    for (uint e = lid; e < nk * 4; e += 32) { LH[e] = vload4(4 * (size_t)k0 + e, H); LO[e] = vload4(4 * (size_t)k0 + e, S); }
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint t = jb.y + lid; if (t >= jb.z) return;
    const uint2 yg = ywork[t]; ZEROB(y); ZEROB(z);
    for (uint k = 0; k < nk; ++k) { const uint p = posA[(size_t)col[k0 + k] * G + yg.y];
        if (p != NONE) { LOADB(x, Xa, p); { const float4 v0 = LH[4 * k], v1 = LH[4 * k + 1], v2 = LH[4 * k + 2], v3 = LH[4 * k + 3]; ADDMUL(y, v, x); } { const float4 v0 = LO[4 * k], v1 = LO[4 * k + 1], v2 = LO[4 * k + 2], v3 = LO[4 * k + 3]; ADDMUL(z, v, x); } } }
    STOREB(y, HX, yg.x); STOREB(z, SX, yg.x);
}
#define MIRROR(c, d) const float4 d##0 = (float4)((c##0).x, (c##1).x, (c##2).x, (c##3).x), d##1 = (float4)((c##0).y, (c##1).y, (c##2).y, (c##3).y), d##2 = (float4)((c##0).z, (c##1).z, (c##2).z, (c##3).z), d##3 = (float4)((c##0).w, (c##1).w, (c##2).w, (c##3).w)
#define SYM(c, d) c##0 = 0.5f * (c##0 + d##0); c##1 = 0.5f * (c##1 + d##1); c##2 = 0.5f * (c##2 + d##2); c##3 = 0.5f * (c##3 + d##3)
// A = Ct H C and R = 1 - Ct S C in one pass, layout of os_project
__kernel void ol_project2(const uint cnt, const uint N, __global const uint4* up, __global const uint* xrow, __global const uint2* xblk, __global const uint* posY, __global const float* X, __global const float* HX, __global const float* SX, __global const uint* no, __global float* A, __global float* R) {
    ITEM(cnt); const uint4 u = up[t]; __global const uint* pos = posY + (size_t)u.y * N; ZEROB(a); ZEROB(c);
    for (uint k = xrow[u.x]; k < xrow[u.x + 1]; ++k) { const uint p = pos[xblk[k].y]; if (p != NONE) { LOADB(x, X, k); LOADB(y, HX, p); LOADB(z, SX, p); ADDMUL_TN(a, x, y); ADDMUL_TN(c, x, z); } }
    c0 = -c0; c1 = -c1; c2 = -c2; c3 = -c3; if (u.x == u.y) { const uint n = no[u.x]; c0.x += 1.0f; if (n > 1) c1.y += 1.0f; if (n > 2) c2.z += 1.0f; if (n > 3) c3.w += 1.0f; }
    MIRROR(a, b); MIRROR(c, d); if (u.x == u.y) { SYM(a, b); SYM(c, d); } STOREB(a, A, u.z); STOREB(c, R, u.z); if (u.x != u.y) { STOREB(b, A, u.w); STOREB(d, R, u.w); }
}
// A for the potential shifted by dv: H' = H + S (dv_a + dv_b) / 2, hence Ct H' C = Ct H C + sym(Ct dv S C). Exact, no second product with H. For g != h both halves are summed over the atoms of g and of h
__kernel void ol_project_shift(const uint cnt, const uint N, __global const uint4* up, __global const uint* xrow, __global const uint2* xblk, __global const uint* posY, __global const float* X, __global const float* HX, __global const float* SX, __global const float* dv, __global float* A) {
    ITEM(cnt); const uint4 u = up[t]; __global const uint* pos = posY + (size_t)u.y * N; __global const uint* pog = posY + (size_t)u.x * N; ZEROB(a); ZEROB(e);
    for (uint k = xrow[u.x]; k < xrow[u.x + 1]; ++k) { const uint b = xblk[k].y, p = pos[b]; if (p != NONE) { LOADB(x, X, k); LOADB(y, HX, p); LOADB(z, SX, p); const float f = 0.5f * dv[b]; y0 += f * z0; y1 += f * z1; y2 += f * z2; y3 += f * z3; ADDMUL_TN(a, x, y); } }
    for (uint k = xrow[u.y]; k < xrow[u.y + 1]; ++k) { const uint b = xblk[k].y, p = pog[b]; if (p != NONE) { LOADB(x, X, k); LOADB(z, SX, p); const float f = 0.5f * dv[b]; z0 *= f; z1 *= f; z2 *= f; z3 *= f; ADDMUL_TN(e, x, z); } }
    MIRROR(e, g); a0 += g0; a1 += g1; a2 += g2; a3 += g3; MIRROR(a, b); if (u.x == u.y) { SYM(a, b); } STOREB(a, A, u.z); if (u.x != u.y) { STOREB(b, A, u.w); }
}
// Charges for the new geometry: ring of the last five, weights of ol_start; qs = best charges of the last geometry
__kernel void ol_charge_start(const uint cnt, const uint slot, const int five, __global const float* qs, __global float* hist, __global float* nq) {
    ITEM(cnt); const float w[5] = {1.65f, -0.08f, -0.77f, 0.04f, 0.16f}; hist[(size_t)slot * cnt + t] = qs[t]; float s = 0.0f; for (uint j = 0; j < 5; ++j) s += (five ? w[j] : (j == 0 ? 1.0f : 0.0f)) * hist[(size_t)((slot + 5 - j) % 5) * cnt + t]; nq[t] = s;
}
// qs = n + f (q - n), dv = gamma (q - n), v += dv
// Charges of the Hamiltonian after a charge prediction: n = dq + f dq1 (E46, geometries that the history does not predict)
__kernel void ol_charge_sum(const uint cnt, __global const float* dq, __global const float* dq1, const float f, __global float* nq) { ITEM(cnt); nq[t] = dq[t] + f * dq1[t]; }
__kernel void ol_charge_next(const uint cnt, __global const float* gam, __global const float* dq, __global const float* nq, const float f, __global float* qs, __global float* dv, __global float* v) {
    ITEM(cnt); __global const float* g = gam + (size_t)t * cnt; float s = 0.0f; for (uint b = 0; b < cnt; ++b) s += g[b] * (dq[b] - nq[b]); dv[t] = s; v[t] += s; qs[t] = nq[t] + f * (dq[t] - nq[t]);
}
// F = C + L - M Rm - sum_b (P0 + P1 (e + 8) / 8)_ab Rm_b; stored with C in the ring of os_mix
__kernel void ol_apply(const uint cnt, const uint N, __global const uint2* xblk, __global const uint* prow, __global const uint4* prs, __global const uint* posX, __global const float4* e, __global const float8* M, __global const float* P, __global const float* Rm, __global const float* L, __global const float* C, const int net, const uint slot, __global float* hC, __global float* hF, const int damp, __global float* Gp, __global float4* dm, const float tail) {
    ITEM(cnt); const uint2 ga = xblk[t]; LOADB(r, Rm, t); LOADB(l, L, t); LOADB(c, C, t); const float4 ms = M[t].lo, mp = M[t].hi; float4 g0 = ms * r0, g1 = mp * r1, g2 = mp * r2, g3 = mp * r3;
    if (net) { const float4 x = (e[ga.x] + 8.0f) / 8.0f; for (uint k = prow[ga.y]; k < prow[ga.y + 1]; ++k) { const uint p = posX[(size_t)ga.x * N + prs[k].y]; if (p == NONE) continue; LOADB(s, Rm, p); LOADB(a, P, 2 * k); LOADB(b, P, 2 * k + 1); ADDMUL(g, a, s); s0 *= x; s1 *= x; s2 *= x; s3 *= x; ADDMUL(g, b, s); } }
    if (damp) {                                                         // step of an orbital on an atom that reverses the previous one without shrinking = overshoot (E45): shorten it there, recover slowly
        LOADB(p, Gp, t); const float4 pp = p0 * p0 + p1 * p1 + p2 * p2 + p3 * p3, gp = g0 * p0 + g1 * p1 + g2 * p2 + g3 * p3; const float4 d = select(fmin(dm[t] * 1.03f, 1.0f), fmax(dm[t] * 0.7f, 0.3f), isless(gp, -DREV * pp - 1e-12f));
        dm[t] = d; g0 *= d; g1 *= d; g2 *= d; g3 *= d; STOREB(g, Gp, t); }
    if (tail > 0.0f) { const float4 d = 1.0f - tail * TAIL0 / (TAIL0 + c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3); g0 *= d; g1 *= d; g2 *= d; g3 *= d; }      // shorter learned step where the orbital is weak: it overshoots there (E46, fourth review); the push keeps its full strength
    const size_t o = t + (size_t)slot * cnt; STOREB(c, hC, o); c0 += l0 - STEP * g0; c1 += l1 - STEP * g1; c2 += l2 - STEP * g2; c3 += l3 - STEP * g3; STOREB(c, hF, o);
}

// ---- New supports without moving orbitals through the host (rust_dftb/src/methods/sparse/lmo_engine.rs): the host gets one float8 per block and sends back where each new block comes from. ----
#define FROM_Y 0x80000000u
// Diagonal of H, one float4 per atom
__kernel void ol_levels(const uint cnt, __global const uint* hdiag, __global const float* H, __global float4* hd) { ITEM(cnt); LOADB(h, H, hdiag[t]); hd[t] = (float4)(h0.x, h1.y, h2.z, h3.w); }
// Norms of the blocks of S and H
__kernel void ol_norms(const uint cnt, __global const float* S, __global const float* H, __global float2* o) { ITEM(cnt); LOADB(s, S, t); LOADB(h, H, t); o[t] = sqrt((float2)(dot(s0, s0) + dot(s1, s1) + dot(s2, s2) + dot(s3, s3), dot(h0, h0) + dot(h1, h1) + dot(h2, h2) + dot(h3, h3))); }
// lo = norms of the four orbitals on the block, s4 = largest energy 2 c^2 (H_mm - e) of an orbital there [eV]. ask = 1: P is the residual, c = -P / (H_mm - e) is what it asks for, written to X
__kernel void ol_weigh(const uint cnt, __global const uint2* blk, __global const uint* norb, __global const uint* nog, __global const float4* hd, __global const float4* e, __global const float* P, const int ask, __global float* X, __global float8* o) {
    ITEM(cnt); const uint2 ga = blk[t]; const uint n = nog[ga.x]; const float4 own = (float4)(1.0f, n > 1, n > 2, n > 3), h = hd[ga.y], ei = e[ga.x]; const float on = norb[ga.y] > 1 ? 1.0f : 0.0f; LOADB(c, P, t);
    const float4 d0 = fmax(h.x - ei, 2.0f), d1 = fmax(h.y - ei, 2.0f), d2 = fmax(h.z - ei, 2.0f), d3 = fmax(h.w - ei, 2.0f);
    if (ask) { c0 *= -own / d0; c1 *= -on * own / d1; c2 *= -on * own / d2; c3 *= -on * own / d3; STOREB(c, X, t); }
    const float4 l = 2.0f * (c0 * c0 * d0 + c1 * c1 * d1 + c2 * c2 * d2 + c3 * c3 * d3); o[t] = (float8)(sqrt(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3), fmax(fmax(l.x, l.y), fmax(l.z, l.w)), 0.0f, 0.0f, 0.0f);
}
// Q = P in the new order, new blocks from X (Y pattern); `slots` arrays of `old` blocks behind each other in P become arrays of cnt blocks in Q
__kernel void ol_carry(const uint cnt, const uint old, const uint slots, __global const uint* from, __global const float* P, __global const float* X, __global float* Q) {
    ITEM(cnt); const uint f = from[t]; for (uint j = 0; j < slots; ++j) vstore16(f & FROM_Y ? vload16(f & ~FROM_Y, X) : vload16(f + (size_t)j * old, P), t + (size_t)j * cnt, Q);
}
// Largest squared norm of an orbital on a residual block, cnt parts (cold start only). The bits are tested because isfinite() is removed by -cl-fast-relaxed-math
__kernel void ol_largest(const uint cnt, const uint nx, __global const float* Res, __global float* o) { ITEM(cnt); float m = 0.0f; for (uint b = t; b < nx; b += cnt) { LOADB(r, Res, b); const float4 n = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3; m = (as_uint(n.x + n.y + n.z + n.w) & 0x7F800000u) == 0x7F800000u ? INFINITY : fmax(m, fmax(fmax(n.x, n.y), fmax(n.z, n.w))); } o[t] = m; }
