// Second round of fast kernels for the learned step: network, Coulomb loops, assembly, forces and what was fused with them. Driver and list builder: scripts/LBO_ML/lmo_net.py.
// Compiled after sparse_hs.cl, sparse_gamma.cl, omm_sparse.cl, omm_learned.cl, omm_terms.cl (macros KERNEL, LISTS, SETUP, TERMS, PART, OWNER, GATHER of the flat kernels; aligned vload4 of lmo_terms.py).
// Rule of all kernels here: ONE work-group of 32 (one warp) per output object (atom, atom pair, orbital group, or a few blocks); the inner loop is spread over the lanes, sums meet in local memory. Every output has one owner, inputs are gathered, no atomics.
// No kernel here reads a table of the size groups x atoms, groups x groups or atoms x atoms.
#define G4 __global const float4* restrict
#define G1 __global const float* restrict
#define LANES(k, a, b) for (uint k = (a) + l; k < (b); k += WF)
#define UNROLL __attribute__((opencl_unroll_hint(32)))
#define SUM32(s, L) for (uint i_ = 0; i_ < WF; ++i_) s += L[i_]

// ---- Coulomb: gamma(r) from the table of gam_s() on the fly. The matrix gam (atoms^2 x 4 B, 400 MB at 10 000 atoms) is not needed ----
// A work-group owns IB atoms, a lane goes through every 32nd source atom and uses it for all IB. The limit is loading the sources, so IB = 4 is twice as fast at 10 000 atoms (355 against 650 us); below 1000 atoms the threads are missing and IB = 1 is best.
// xq[j] = (position, charge) in one load; xyz.w = Hubbard U, used for the own atom only.
#define SOURCES(IB, n, BODY) __local float4 L[IB * WF]; const uint l = get_local_id(0), t0 = IB * get_group_id(0); float4 xi[IB], s[IB]; uint zi[IB]; UNROLL for (uint i = 0; i < IB; ++i) { const uint a = min(t0 + i, n - 1); xi[i] = xyz[a]; zi[i] = z[a] * 4; s[i] = 0.0f; } \
    LANES(j, 0, n) { const float4 y = xq[j]; const uint zj = z[j]; UNROLL for (uint i = 0; i < IB; ++i) { const bool own = j == t0 + i; const float3 d = xi[i].xyz - y.xyz; const float r = sqrt(dot(d, d) + (own ? 1.0f : 0.0f)) * A2B, ir = 1.0f / r; const float2 g = gam_s(tab, zi[i] + zj, r); const float c = (1.0f - g.x) * ir; BODY } } \
    UNROLL for (uint i = 0; i < IB; ++i) L[i * WF + l] = s[i]; barrier(CLK_LOCAL_MEM_FENCE); const uint t = t0 + l; if (l >= IB || t >= n) return; float4 S = 0.0f; SUM32(S, (L + l * WF))
#define COULOMB_IN const uint n, G4 xyz, G4 xq, __global const uint* restrict z, __global const float2* restrict tab
// nt_potential<IB>: v = gamma n.   nt_coulomb<IB>: ol_charge_next and ol_gamma_force in ONE pass: w = gamma q, dv = w - v, v = w, qs = n + f (q - n), and the force of the charge interaction; own atom: d = 0, no force
#define COULOMB(IB) KERNEL void nt_potential##IB(COULOMB_IN, __global float* restrict v) { SOURCES(IB, n, s[i].w += y.w * (own ? xi[i].w : c);); v[t] = EV * S.w; } \
KERNEL void nt_coulomb##IB(COULOMB_IN, G1 dq, G1 nq, const float f, __global float* restrict qs, __global float* restrict dv, __global float* restrict v, __global float4* restrict gf) { \
    SOURCES(IB, n, s[i] += y.w * (float4)(((c + g.y) * ir * ir) * d, own ? xi[i].w : c);); const float w = EV * S.w, q = dq[t], m = nq[t]; dv[t] = w - v[t]; v[t] = w; qs[t] = m + f * (q - m); gf[t] = (float4)(S.xyz * (EV * A2B * A2B * q), 0.0f); }
COULOMB(1)
COULOMB(2)
COULOMB(4)

// ---- Geometry ----
// ol_turn and ol_charge_start: both one work-item per atom at the start of a geometry
__kernel void nt_turn(const uint cnt, __global const uint* nrow, __global const uint* ncol, G4 x0, G4 x1, __global float4* restrict R, const uint slot, const int five, G1 qs, __global float* restrict hist, __global float* restrict nq, __global float4* restrict xq) {
    ITEM(cnt); const float w[5] = {1.65f, -0.08f, -0.77f, 0.04f, 0.16f}; const float qn = qs[t]; hist[(size_t)slot * cnt + t] = qn; float sq = (five ? w[0] : 1.0f) * qn; if (five) for (uint j = 1; j < 5; ++j) sq += w[j] * hist[(size_t)((slot + 5 - j) % 5) * cnt + t]; nq[t] = sq;
    float3 a = (float3)(0.1f, 0, 0), b = (float3)(0, 0.1f, 0), c = (float3)(0, 0, 0.1f); const float3 p0 = x0[t].xyz, q0 = x1[t].xyz; xq[t] = (float4)(q0, sq);
    for (uint k = nrow[t]; k < nrow[t + 1]; ++k) { const uint m = ncol[k]; const float3 p = x0[m].xyz - p0, q = x1[m].xyz - q0; a += p.x * q; b += p.y * q; c += p.z * q; }
    float4 k0 = (float4)(a.x + b.y + c.z, b.z - c.y, c.x - a.z, a.y - b.x), k1 = (float4)(k0.y, a.x - b.y - c.z, a.y + b.x, c.x + a.z), k2 = (float4)(k0.z, k1.z, b.y - a.x - c.z, b.z + c.y), k3 = (float4)(k0.w, k1.w, k2.w, c.z - a.x - b.y);
    float s = 1.0f / (sqrt(dot(k0, k0) + dot(k1, k1) + dot(k2, k2) + dot(k3, k3)) + 1e-12f); k0 *= s; k1 *= s; k2 *= s; k3 *= s; k0.x += 1; k1.y += 1; k2.z += 1; k3.w += 1;
    for (int i = 0; i < 14; ++i) { const float4 m0 = k0, m1 = k1, m2 = k2, m3 = k3; k0 = SQ(m0); k1 = SQ(m1); k2 = SQ(m2); k3 = SQ(m3); s = 1.0f / sqrt(dot(k0, k0) + dot(k1, k1) + dot(k2, k2) + dot(k3, k3)); k0 *= s; k1 *= s; k2 *= s; k3 *= s; }
    float4 q = k0; float n = dot(k0, k0); if (dot(k1, k1) > n) { q = k1; n = dot(k1, k1); } if (dot(k2, k2) > n) { q = k2; n = dot(k2, k2); } if (dot(k3, k3) > n) { q = k3; n = dot(k3, k3); }
    q /= sqrt(n); const float qw = q.x, x = q.y, y = q.z, z = q.w;
    R[3 * t] = (float4)(1 - 2 * (x * x + z * z), 2 * (y * z - qw * x), 2 * (x * y + qw * z), 0); R[3 * t + 1] = (float4)(2 * (y * z + qw * x), 1 - 2 * (x * x + y * y), 2 * (x * z - qw * y), 0); R[3 * t + 2] = (float4)(2 * (x * y - qw * z), 2 * (x * z + qw * y), 1 - 2 * (y * y + z * z), 0);
}
#define TURN(q) { const float4 p1 = r0.x * q##1 + r0.y * q##2 + r0.z * q##3, p2 = r1.x * q##1 + r1.y * q##2 + r1.z * q##3, p3 = r2.x * q##1 + r2.y * q##2 + r2.z * q##3; q##1 = p1; q##2 = p2; q##3 = p3; }
// ol_start and ol_pull: turned history, extrapolated orbitals, weak pull (f) towards the turned reference
__kernel void nt_start(const uint cnt, __global const uint2* restrict xblk, G4 R, const uint slot, const int five, const float f, __global float* restrict hist, __global float* restrict Cref, __global float* restrict C) {
    ITEM(cnt); const uint a = xblk[t].y; const float4 r0 = R[3 * a], r1 = R[3 * a + 1], r2 = R[3 * a + 2]; const float w[5] = {1.65f, -0.08f, -0.77f, 0.04f, 0.16f}; float4 s0, s1, s2, s3;
    { LOADB(c, C, t); TURN(c); const size_t e = (size_t)slot * cnt + t; STOREB(c, hist, e); const float g = five ? w[0] : 1.0f; s0 = g * c0; s1 = g * c1; s2 = g * c2; s3 = g * c3; }
    for (uint j = 1; j < 5; ++j) { const size_t e = (size_t)((slot + 5 - j) % 5) * cnt + t; LOADB(c, hist, e); TURN(c); STOREB(c, hist, e); if (five) { s0 += w[j] * c0; s1 += w[j] * c1; s2 += w[j] * c2; s3 += w[j] * c3; } }
    if (f != 0.0f) { LOADB(q, Cref, t); TURN(q); STOREB(q, Cref, t); s0 += f * (q0 - s0); s1 += f * (q1 - s1); s2 += f * (q2 - s2); s3 += f * (q3 - s3); }
    STOREB(s, C, t);
}
// Slater-Koster integrals and their derivatives per Bohr: channels ss, sp, pp sigma, pp pi of H (lo) and S (hi) interleaved. skt[p * NCT ..]: control points 0 .. n - 1 at entries 1 .. n, linear continuation at 0 and n + 1; par[p] = (step, end, n, 0)
typedef struct { float8 v, d; } SK8;
inline SK8 sk8(__global const float8* restrict skt, const float4 par, const float r) {
    const float inv = 1.0f / par.x, x = (r - par.x) * inv; const int i = clamp((int)x, 0, (int)par.z - 2); const float t = x - i, t2 = t * t, t3 = t2 * t, u = 1.0f - t; const float8 c0 = skt[i], c1 = skt[i + 1], c2 = skt[i + 2], c3 = skt[i + 3]; SK8 o;
    o.v = c0 * (u * u * u / 6.0f) + c1 * ((3.0f * t3 - 6.0f * t2 + 4.0f) / 6.0f) + c2 * ((-3.0f * t3 + 3.0f * t2 + 3.0f * t + 1.0f) / 6.0f) + c3 * (t3 / 6.0f);
    o.d = (c0 * (-0.5f * u * u) + c1 * (1.5f * t2 - 2.0f * t) + c2 * (-1.5f * t2 + t + 0.5f) + c3 * (0.5f * t2)) * inv; return o; }
// ss and pp from the table of the pair in the order of the atom numbers, as hs_assemble does
#define PAIR_SK(a, b) const uint pf_ = z[a] * 4 + z[b], pr_ = z[b] * 4 + z[a]; const bool in = r < fmin(par[pf_].y, par[pr_].y); SK8 kf, kr; if (in) { kf = sk8(skt + pf_ * NCT, par[pf_], r); kr = pf_ == pr_ ? kf : sk8(skt + pr_ * NCT, par[pr_], r); } else { kf.v = kf.d = kr.v = kr.d = 0.0f; } const SK8 kc = (a) < (b) ? kf : kr
#define SKBLOCK(m, sg, ab, ba, pi) const float4 m##0 = (float4)(sg.x, ob * ab * u), m##1 = oa * (float4)(-ba * u.x, ob * ((sg.z - pi) * u.x * u + (float3)(pi, 0, 0))), m##2 = oa * (float4)(-ba * u.y, ob * ((sg.z - pi) * u.y * u + (float3)(0, pi, 0))), m##3 = oa * (float4)(-ba * u.z, ob * ((sg.z - pi) * u.z * u + (float3)(0, 0, pi)))
// H0, S and H = H0 + S (v_a + v_b) / 2, one work-item per block (a, b), diagonal included: replaces two buffer fills, hs_diag, hs_assemble, os_hamiltonian
__kernel void nt_assemble(const uint cnt, __global const uint* restrict brow, __global const uint* restrict col, G4 x, __global const uint* restrict z, __global const uint* restrict norb, G4 onsite, __global const float8* restrict skt, G4 par, G1 v, __global float* restrict H0, __global float* restrict S, __global float* restrict H) {
    ITEM(cnt); const uint a = brow[t], b = col[t]; const float oa = norb[a] > 1 ? 1.0f : 0.0f, ob = norb[b] > 1 ? 1.0f : 0.0f;
    if (a == b) { const float4 e = onsite[a]; const float q = v[a], n = HSK_E_DUMMY; const float4 h = (float4)(e.x, oa > 0 ? e.yzw : (float3)(n, n, n)); const float4 h0 = (float4)(h.x, 0, 0, 0), h1 = (float4)(0, h.y, 0, 0), h2 = (float4)(0, 0, h.z, 0), h3 = (float4)(0, 0, 0, h.w), s0 = (float4)(1, 0, 0, 0), s1 = (float4)(0, 1, 0, 0), s2 = (float4)(0, 0, 1, 0), s3 = (float4)(0, 0, 0, 1), k0 = h0 + q * s0, k1 = h1 + q * s1, k2 = h2 + q * s2, k3 = h3 + q * s3;
        STOREB(h, H0, t); STOREB(s, S, t); STOREB(k, H, t); return; }
    const float3 d = x[b].xyz - x[a].xyz; const float ra = sqrt(dot(d, d)), r = ra * HSK_A2B; const float3 u = UVEC(d, 1.0f / ra); PAIR_SK(a, b); const float f = 0.5f * (v[a] + v[b]);
    SKBLOCK(h, kc.v.lo, kf.v.s1, kr.v.s1, kc.v.s3); SKBLOCK(s, kc.v.hi, kf.v.s5, kr.v.s5, kc.v.s7); const float4 k0 = h0 + f * s0, k1 = h1 + f * s1, k2 = h2 + f * s2, k3 = h3 + f * s3; STOREB(h, H0, t); STOREB(s, S, t); STOREB(k, H, t);
}
// Repulsion of a pair: (dE/dr per Å, E); records of rep_eval
inline float2 repulsion(G1 rec, const float r) {
    const int n = as_int(rec[0]); if (r >= rec[1]) return 0.0f; G1 xs = rec + 5; float e, de;
    if (r < xs[0]) { const float h = exp(-rec[2] * r + rec[3]); e = h + rec[4]; de = -rec[2] * h; }
    else if (r < xs[n - 1]) { int lo = 0, hi = n - 1; while (hi - lo > 1) { const int m = (lo + hi) / 2; if (xs[m] <= r) lo = m; else hi = m; } G1 p = rec + 5 + MINT + lo * 4; const float t = r - xs[lo]; e = p[0] + t * (p[1] + t * (p[2] + t * p[3])); de = p[1] + t * (2.0f * p[2] + t * 3.0f * p[3]); }
    else { G1 p = rec + 5 + MINT + (MINT - 1) * 4; const float t = r - xs[n - 1]; e = p[0] + t * (p[1] + t * (p[2] + t * (p[3] + t * (p[4] + t * p[5])))); de = p[1] + t * (2.0f * p[2] + t * (3.0f * p[3] + t * (4.0f * p[4] + t * 5.0f * p[5]))); }
    return (float2)(de * HSK_A2B, e); }
// All forces on an atom: 2 D : dH - (W - 2 D (v_a + v_b) / 2) : dS over the neighbours (a lane each), repulsion, plus the charge force gf. ft.w = half the repulsion energies. Replaces hs_contract, rep_eval, force_gather and the pair buffers
KERNEL void nt_forces(__global const uint* restrict row, __global const uint* restrict col, G4 x, __global const uint* restrict z, __global const uint* restrict norb, __global const float8* restrict skt, G4 par, __global const int* restrict roff, G1 rec, G1 D, G1 W, G1 v, G4 gf, __global float4* restrict ft) {
    __local float4 L[WF]; const uint l = get_local_id(0), a = get_group_id(0); const float4 xa = x[a]; const float oa = norb[a] > 1 ? 1.0f : 0.0f, va = v[a]; float4 F = 0.0f;
    LANES(t, row[a], row[a + 1]) { const uint b = col[t]; if (b == a) continue; const float3 d = x[b].xyz - xa.xyz; const float ra = sqrt(dot(d, d)), r = ra * HSK_A2B; const float3 u = UVEC(d, 1.0f / ra); const float ob = norb[b] > 1 ? 1.0f : 0.0f; PAIR_SK(a, b);
        if (in) { LOADB(p, D, t); LOADB(w, W, t); const float f = 0.5f * (va + v[b]); p0 *= 2.0f; p1 *= 2.0f; p2 *= 2.0f; p3 *= 2.0f; w0 = f * p0 - w0; w1 = f * p1 - w1; w2 = f * p2 - w2; w3 = f * p3 - w3; float3 g = 0.0f;
            #define PART_F(p, vv, dd, sp) { const float3 pw = oa * (float3)((p##1).x, (p##2).x, (p##3).x), pv = ob * (p##0).yzw; const float q = oa * ob; const float3 Pu = q * (float3)(dot((p##1).yzw, u), dot((p##2).yzw, u), dot((p##3).yzw, u)), uP = q * (u.x * (p##1).yzw + u.y * (p##2).yzw + u.z * (p##3).yzw); \
                const float tr = q * ((p##1).y + (p##2).z + (p##3).w), uu = dot(Pu, u), du = dd.x * (p##0).x + kf.d.sp * dot(pv, u) - kr.d.sp * dot(pw, u) + dd.w * tr + (dd.z - dd.w) * uu; const float3 e = kf.v.sp * pv - kr.v.sp * pw + (vv.z - vv.w) * (Pu + uP); g += du * u + (e - dot(e, u) * u) / r; }
            PART_F(p, kc.v.lo, kc.d.lo, s1); PART_F(w, kc.v.hi, kc.d.hi, s5); F.xyz += (2.0f * HSK_A2B) * g.zxy; }
        const uint lo = min(a, b), hi = max(a, b); const float2 e = repulsion(rec + roff[z[lo] * 4 + z[hi]], r); F += (float4)((e.x / ra) * d, 0.5f * e.y); }
    L[l] = F; barrier(CLK_LOCAL_MEM_FENCE); if (l) return; F = 0.0f; SUM32(F, L); ft[a] = F + gf[a];
}

// ---- Products ----
// H C and S C, dense rows: the blocks of row a of H and S staged once for up to 32 groups g; the blocks of C that exist are LISTED (ap[t] = first, number; am[] = neighbour << 24 | block of C) instead of looked up in posA
#define STAGED __attribute__((reqd_work_group_size(32, 1, 1)))
__kernel STAGED void nt_apply2(__global const uint4* restrict job, __global const uint2* restrict ywork, __global const uint2* restrict ap, __global const uint* restrict am, __global const uint* restrict row, GF H, GF S, GF C, __global float* restrict HC, __global float* restrict SC) {
    __local float4 LH[DMAX * 4], LO[DMAX * 4]; const uint l = get_local_id(0); const uint4 jb = job[get_group_id(0)]; const uint k0 = row[jb.x], n4 = 4 * (row[jb.x + 1] - k0);
    for (uint e = l; e < n4; e += 32) { LH[e] = vload4(4 * (size_t)k0 + e, H); LO[e] = vload4(4 * (size_t)k0 + e, S); }
    barrier(CLK_LOCAL_MEM_FENCE); const uint t = jb.y + l; if (t >= jb.z) return; const uint2 r = ap[t]; ZEROB(y); ZEROB(w);
    for (uint i = r.x; i < r.x + r.y; ++i) { const uint m = am[i], k = 4 * (m >> 24); LOADB(x, C, m & 0xFFFFFFu); { const float4 v0 = LH[k], v1 = LH[k + 1], v2 = LH[k + 2], v3 = LH[k + 3]; ADDMUL(y, v, x); } { const float4 v0 = LO[k], v1 = LO[k + 1], v2 = LO[k + 2], v3 = LO[k + 3]; ADDMUL(w, v, x); } }
    const uint o = ywork[t].x; STOREB(y, HC, o); STOREB(w, SC, o);
}
__kernel STAGED void nt_apply1(__global const uint4* restrict job, __global const uint2* restrict ywork, __global const uint2* restrict ap, __global const uint* restrict am, __global const uint* restrict row, GF V, GF C, __global float* restrict Y) {
    __local float4 LV[DMAX * 4]; const uint l = get_local_id(0); const uint4 jb = job[get_group_id(0)]; const uint k0 = row[jb.x], n4 = 4 * (row[jb.x + 1] - k0);
    for (uint e = l; e < n4; e += 32) LV[e] = vload4(4 * (size_t)k0 + e, V);
    barrier(CLK_LOCAL_MEM_FENCE); const uint t = jb.y + l; if (t >= jb.z) return; const uint2 r = ap[t]; ZEROB(y);
    for (uint i = r.x; i < r.x + r.y; ++i) { const uint m = am[i], k = 4 * (m >> 24); LOADB(x, C, m & 0xFFFFFFu); const float4 v0 = LV[k], v1 = LV[k + 1], v2 = LV[k + 2], v3 = LV[k + 3]; ADDMUL(y, v, x); }
    const uint o = ywork[t].x; STOREB(y, Y, o);
}
// Cp = C + 1/2 C r' (ot_push and ol_push): pushed orbitals in a buffer of their own, nothing is added in place
KERNEL void nt_push(LISTS, __global const uint* restrict odiag, GF C, GF R, __global float* restrict Cp) {
    SETUP(1); ZEROB(c); TERMS(LOADB(x, C, t.x); LOADB(q, R, t.y); SOFTB(q, odiag[t.y]); ADDMUL_NT(c, x, q);) PART(c, 0, 1);
    OWNER; SET0(c); GATHER(c, 0, 1); LOADB(x, C, o.x); c0 = x0 + 0.5f * c0; c1 = x1 + 0.5f * c1; c2 = x2 + 0.5f * c2; c3 = x3 + 0.5f * c3; STOREB(c, Cp, o.x);
}
// K = A + R A + A R, once per symmetric pair (ot_multiply L = A + R A and os_lin K = L + Lt - A). left (g, k), right (k, h); out = (block (g, h), mirror block, 0, 0)
KERNEL void nt_first_order(LISTS, GF R, GF A, __global float* restrict K) {
    SETUP(1); ZEROB(c); TERMS(LOADB(r, R, t.x); LOADB(b, A, t.y); ADDMUL(c, r, b); LOADB(a, A, t.x); LOADB(s, R, t.y); ADDMUL(c, a, s);) PART(c, 0, 1);
    OWNER; SETB(c, A, o.x); GATHER(c, 0, 1); MIRROR(c, d); if (o.x == o.y) { SYM(c, d); } STOREB(c, K, o.x); if (o.x != o.y) { STOREB(d, K, o.y); }
}
// Tried and dropped: ot_shift and ot_shift_add in one kernel, once per symmetric pair (both kinds of terms in one list): 10 instead of 13 us at 203 atoms, 50 instead of 42 us at 378 atoms of a ribbon.
// dq_a = sum of qy over the groups on atom a - q0; also as the charge in xq
KERNEL void nt_charges(const uint n, __global const uint* restrict yrowa, __global const uint2* restrict ywork, G1 qy, G1 q0, G4 xyz, __global float* restrict dq, __global float4* restrict xq) {
    __local float L[WF]; const uint l = get_local_id(0), t = get_group_id(0); float s = 0.0f; LANES(k, yrowa[t], yrowa[t + 1]) s += qy[ywork[k].x];
    L[l] = s; barrier(CLK_LOCAL_MEM_FENCE); if (l) return; s = -q0[t]; SUM32(s, L); dq[t] = s; xq[t] = (float4)(xyz[t].xyz, s);
}
// n = a p + b q, also as the charge in xq: the input of nt_potential for charges that do not come from nt_turn or nt_charges. Used by the Rust engine (jump step, further steps at one geometry, cold start), so that none of them needs the matrix gamma: gamma p + b gamma q = gamma (p + b q)
__kernel void nt_charge_sum(const uint cnt, __global const float* p, const float a, __global const float* q, const float b, G4 xyz, __global float* n, __global float4* restrict xq) { ITEM(cnt); const float s = a * p[t] + b * q[t]; n[t] = s; xq[t] = (float4)(xyz[t].xyz, s); }

// ---- Network ----
// Atom part. h = w1 SILU(w0 f + b0) + b1 is linear after the only nonlinearity, so the three matrices behind it are ONE matrix, multiplied once on the host in f64 (72 x 32); the part of w0 f that depends only on the element is a table too.
//   a0[element][32] = b0 + w0 emb;  a1[32] = w0 columns of (dq, v), factors included;  a2[72][32], a3[72]: outputs 0..31 pa, 32..63 pb, 64..71 oa
#define DOT32(s, W, L) for (uint j_ = 0; j_ < 8; ++j_) s += dot((W)[j_], L[j_])
KERNEL void nt_atoms(const uint n, __global const uint* restrict z, G1 dq, G1 v, G4 x, __global const uint* restrict row, __global const uint* restrict col, G1 a0, __global const float2* restrict a1, G4 a2, G1 a3, __global float* restrict pa, __global float* restrict pb, __global float* restrict oa, __global float4* restrict Tb) {
    __local float4 g[8], T0[WF], T1[WF]; const uint l = get_local_id(0), t = get_group_id(0); const float y = a0[z[t] * NW + l] + a1[l].x * dq[t] + a1[l].y * v[t]; ((__local float*)g)[l] = SILU(y);
    const float3 xt = x[t].xyz; float4 p = 0.0f, q = 0.0f; LANES(k, row[t], row[t + 1]) { const uint b = col[k]; const float3 d = x[b].xyz - xt; const float r2 = dot(d, d); if (b == t || r2 >= 2.6f * 2.6f) continue; float c = 1.0f - r2 / (2.6f * 2.6f); c *= c; const float3 u = UVEC(d, 1.0f / sqrt(r2)); p += c * (float4)(u * u, u.x * u.y); q += c * (float4)(u.x * u.z, u.y * u.z, 0, 0); }
    T0[l] = p; T1[l] = q; barrier(CLK_LOCAL_MEM_FENCE);
    float s = a3[l], u = a3[NW + l]; DOT32(s, a2 + 8 * l, g); DOT32(u, a2 + 8 * (NW + l), g); pa[t * NW + l] = s; pb[t * NW + l] = u;
    if (l < NB) { float w = a3[2 * NW + l]; DOT32(w, a2 + 8 * (2 * NW + l), g); oa[t * NB + l] = w; }
    if (l == 8) { p = 0.0f; SUM32(p, T0); Tb[2 * t] = p; } if (l == 9) { q = 0.0f; SUM32(q, T1); Tb[2 * t + 1] = q; }
}
// Pair network and its two 4 x 4 blocks (ol_pairs, ol_pair_blocks), both directions of an atom pair in one work-group, neuron = lane. The features of (b, a) are those of (a, b) with sp and ps exchanged and their signs changed, and both directions read the same weights.
//   upr[] = pairs with a < b, prs = (a, b, block of H0 and S, reverse pair);  wf[32][20] = columns of the first layer that act on the pair
KERNEL void nt_pairs(__global const uint* restrict upr, __global const uint4* restrict prs, G4 x, __global const uint* restrict norb, G1 H0, G1 S, G1 pa, G1 pb, G4 wf, G1 b0_, G4 w1, G1 b1_, G4 w2, G1 b2_, __global float4* restrict P) {
    __local float4 fa[5], fb[5], qa[8], qb[8], ha[8], hb[8]; __local float ga[10], gb[10]; const uint l = get_local_id(0), t = upr[get_group_id(0)]; const uint4 p = prs[t]; const float3 d = x[p.y].xyz - x[p.x].xyz; const float r = sqrt(dot(d, d)); const uint dir = l >> 3, k = (l >> 2) & 1u, i = l & 3u; const size_t place = 4 * (2 * (size_t)(dir ? p.w : t) + k) + i;
    if (r >= 4.0f) { if (l < 16) P[place] = 0.0f; return; }
    const float3 u = UVEC(d, 1.0f / r);
    #define LF(a) ((__local float*)(a))
    if (l < NR) { const float y = (r - (0.9f + l * (3.1f / 9.0f))) / (0.6f * 3.1f / 9.0f + 0.05f), e = exp(-y * y); LF(fa)[l] = e; LF(fb)[l] = e; }
    else if (l < NR + 2) { const uint m = l - NR, o = NR + 5 * m; const float c = m ? 1.0f : 0.1f; LOADB(q, (m ? S : H0), p.z); const float3 w = (float3)(dot(q1.yzw, u), dot(q2.yzw, u), dot(q3.yzw, u)); const float pp = dot(u, w), ss = c * q0.x, sp = c * dot(q0.yzw, u), ps = c * (q1.x * u.x + q2.x * u.y + q3.x * u.z), pi = 0.5f * c * (q1.y + q2.z + q3.w - pp);
        LF(fa)[o] = LF(fb)[o] = ss; LF(fa)[o + 1] = sp; LF(fb)[o + 2] = -sp; LF(fa)[o + 2] = ps; LF(fb)[o + 1] = -ps; LF(fa)[o + 3] = LF(fb)[o + 3] = c * pp; LF(fa)[o + 4] = LF(fb)[o + 4] = pi; }
    barrier(CLK_LOCAL_MEM_FENCE);
    float s = b0_[l] + pa[p.x * NW + l] + pb[p.y * NW + l], v = b0_[l] + pa[p.y * NW + l] + pb[p.x * NW + l]; for (uint j = 0; j < 5; ++j) { const float4 w = wf[5 * l + j]; s += dot(w, fa[j]); v += dot(w, fb[j]); } LF(qa)[l] = SILU(s); LF(qb)[l] = SILU(v); barrier(CLK_LOCAL_MEM_FENCE);
    s = v = b1_[l]; for (uint j = 0; j < 8; ++j) { const float4 w = w1[8 * l + j]; s += dot(w, qa[j]); v += dot(w, qb[j]); } LF(ha)[l] = SILU(s); LF(hb)[l] = SILU(v); barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 10) { float c = 1.0f - r * r / 16.0f; c *= 0.1f * c; s = v = b2_[l]; for (uint j = 0; j < 8; ++j) { const float4 w = w2[8 * l + j]; s += dot(w, ha[j]); v += dot(w, hb[j]); } ga[l] = c * s; gb[l] = c * v; } barrier(CLK_LOCAL_MEM_FENCE);
    if (l >= 16) return; const float3 e = dir ? -u : u; const float ss = 0.5f * (ga[k] + gb[k]), sg = 0.5f * (ga[4 + k] + gb[4 + k]), pi = 0.5f * (ga[6 + k] + gb[6 + k]), sp = dir ? gb[2 + k] : ga[2 + k], sq = dir ? ga[2 + k] : gb[2 + k]; float4 m;
    if (i == 0) m = (float4)(ss, sp * e); else { const float c = i == 1 ? e.x : i == 2 ? e.y : e.z; m = norb[dir ? p.y : p.x] > 1 ? (float4)(-sq * c, (sg - pi) * c * e + pi * (float3)(i == 1, i == 2, i == 3)) : (float4)(0.0f); }
    P[place] = m;
}
// The same two parts for LARGE systems: one work-item per atom / atom pair, all layers unrolled, activations in registers, weights as uniform constants (one fetch per warp). Few threads, so slow when there are few atoms, but each output costs 3 - 5 times less than with lanes, where the local loads of the activations are the limit.
// Measured alone, 10 000 atoms: pairs 110 - 130 us (lanes 310 - 370, ol_pairs 230 - 290), atoms 25 - 28 us (lanes 60, ol_atoms 110). Equal at about 3000 pairs and 2500 atoms when repeated alone; inside a geometry the wide kernels cost about 13 us more (probably the cold instruction cache of the long unrolled code), so the engine changes over later.
__kernel void nt_atoms_wide(const uint cnt, __global const uint* restrict z, G1 dq, G1 v, G4 x, __global const uint* restrict row, __global const uint* restrict col, __constant float* a0, __constant float2* a1, __constant float* a2, __constant float* a3, __global float4* restrict pa, __global float4* restrict pb, __global float4* restrict oa, __global float4* restrict Tb) {
    ITEM(cnt); float g[NW], o[72]; const uint zt = z[t]; const float q0 = dq[t], v0 = v[t]; UNROLL for (int i = 0; i < NW; ++i) { const float y = a0[zt * NW + i] + a1[i].x * q0 + a1[i].y * v0; g[i] = SILU(y); }
    __attribute__((opencl_unroll_hint(72))) for (int i = 0; i < 72; ++i) { float s = a3[i]; UNROLL for (int j = 0; j < NW; ++j) s += a2[NW * i + j] * g[j]; o[i] = s; }
    #define O4(k) (float4)(o[k], o[(k) + 1], o[(k) + 2], o[(k) + 3])
    UNROLL for (int i = 0; i < 8; ++i) { pa[8 * t + i] = O4(4 * i); pb[8 * t + i] = O4(NW + 4 * i); } oa[2 * t] = O4(64); oa[2 * t + 1] = O4(68);
    const float3 xt = x[t].xyz; float4 p = 0.0f, q = 0.0f; for (uint k = row[t]; k < row[t + 1]; ++k) { const uint b = col[k]; const float3 d = x[b].xyz - xt; const float r2 = dot(d, d); if (b == t || r2 >= 2.6f * 2.6f) continue; float c = 1.0f - r2 / (2.6f * 2.6f); c *= c; const float3 u = UVEC(d, 1.0f / sqrt(r2)); p += c * (float4)(u * u, u.x * u.y); q += c * (float4)(u.x * u.z, u.y * u.z, 0, 0); }
    Tb[2 * t] = p; Tb[2 * t + 1] = q;
}
__kernel void nt_pairs_wide(const uint cnt, __global const uint* restrict upr, __global const uint4* restrict prs, G4 x, __global const uint* restrict norb, G1 H0, G1 S, G4 pa, G4 pb, __constant float* wf, __constant float* b0_, __constant float* w1, __constant float* b1_, __constant float* w2, __constant float* b2_, __global float4* restrict P) {
    ITEM(cnt); const uint t0 = upr[t]; const uint4 p = prs[t0]; const float3 d = x[p.y].xyz - x[p.x].xyz; const float r = sqrt(dot(d, d)); __global float4* A = P + 8 * (size_t)t0; __global float4* B = P + 8 * (size_t)p.w;
    if (r >= 4.0f) { UNROLL for (int i = 0; i < 8; ++i) { A[i] = 0.0f; B[i] = 0.0f; } return; }
    const float3 u = UVEC(d, 1.0f / r); float2 f[2 * NR], q[NW], h[NW], g[10];                     // .x: pair (a, b), .y: pair (b, a)
    UNROLL for (int l = 0; l < NR; ++l) { const float y = (r - (0.9f + l * (3.1f / 9.0f))) / (0.6f * 3.1f / 9.0f + 0.05f); f[l] = exp(-y * y); }
    UNROLL for (int m = 0; m < 2; ++m) { const int o = NR + 5 * m; const float c = m ? 1.0f : 0.1f; LOADB(q, (m ? S : H0), p.z); const float3 w = (float3)(dot(q1.yzw, u), dot(q2.yzw, u), dot(q3.yzw, u)); const float pp = dot(u, w), sp = c * dot(q0.yzw, u), ps = c * (q1.x * u.x + q2.x * u.y + q3.x * u.z), pi = 0.5f * c * (q1.y + q2.z + q3.w - pp);
        f[o] = c * q0.x; f[o + 1] = (float2)(sp, -ps); f[o + 2] = (float2)(ps, -sp); f[o + 3] = c * pp; f[o + 4] = pi; }
    UNROLL for (int j = 0; j < 8; ++j) { const float4 a = pa[8 * p.x + j] + pb[8 * p.y + j], b = pa[8 * p.y + j] + pb[8 * p.x + j]; q[4 * j] = (float2)(a.x, b.x); q[4 * j + 1] = (float2)(a.y, b.y); q[4 * j + 2] = (float2)(a.z, b.z); q[4 * j + 3] = (float2)(a.w, b.w); }
    UNROLL for (int i = 0; i < NW; ++i) { float2 s = q[i] + b0_[i]; UNROLL for (int j = 0; j < 2 * NR; ++j) s += wf[2 * NR * i + j] * f[j]; q[i] = SILU(s); }
    UNROLL for (int i = 0; i < NW; ++i) { float2 s = b1_[i]; UNROLL for (int j = 0; j < NW; ++j) s += w1[NW * i + j] * q[j]; h[i] = SILU(s); }
    float c = 1.0f - r * r / 16.0f; c *= 0.1f * c; UNROLL for (int i = 0; i < 10; ++i) { float2 s = b2_[i]; UNROLL for (int j = 0; j < NW; ++j) s += w2[NW * i + j] * h[j]; g[i] = c * s; }
    const float oa = norb[p.x] > 1 ? 1.0f : 0.0f, ob = norb[p.y] > 1 ? 1.0f : 0.0f;
    UNROLL for (int k = 0; k < 2; ++k) { const float ss = 0.5f * (g[k].x + g[k].y), sg = 0.5f * (g[4 + k].x + g[4 + k].y), pi = 0.5f * (g[6 + k].x + g[6 + k].y), e = sg - pi, sa = g[2 + k].x, sb = g[2 + k].y; const float3 m1 = e * u.x * u + (float3)(pi, 0, 0), m2 = e * u.y * u + (float3)(0, pi, 0), m3 = e * u.z * u + (float3)(0, 0, pi);
        A[4 * k] = (float4)(ss, sa * u); A[4 * k + 1] = oa * (float4)(-sb * u.x, m1); A[4 * k + 2] = oa * (float4)(-sb * u.y, m2); A[4 * k + 3] = oa * (float4)(-sb * u.z, m3); B[4 * k] = (float4)(ss, -sb * u); B[4 * k + 1] = ob * (float4)(sa * u.x, m1); B[4 * k + 2] = ob * (float4)(sa * u.y, m2); B[4 * k + 3] = ob * (float4)(sa * u.z, m3); }
}
// Per group: s share of each orbital and orbital energies (diagonal of A). gdiag[g] = block (g, g)
KERNEL void nt_groups(const uint n, __global const uint* restrict xrow, __global const uint* restrict gdiag, G1 C, G1 A, __global float4* restrict e, __global float4* restrict sh) {
    __local float4 L[WF]; const uint l = get_local_id(0), t = get_group_id(0); float4 s = 0.0f; LANES(k, xrow[t], xrow[t + 1]) { const float4 c = vload4(4 * (size_t)k, C); s += c * c; }
    L[l] = s; barrier(CLK_LOCAL_MEM_FENCE); if (l) return; s = 0.0f; SUM32(s, L); sh[t] = s; LOADB(a, A, gdiag[t]); e[t] = (float4)(a0.x, a1.y, a2.z, a3.w);
}
// ol_couple with one work-item per ROW of a block and unrolled layers (activations in registers instead of private memory)
__kernel void nt_couple(const uint cnt, __global const uint2* restrict oblk, G4 A, G4 R, G4 e, __constant float* w0, __constant float* b0_, __constant float* w1, __constant float* b1_, __constant float* w2, __constant float* b2_, __global float4* restrict B) {
    ITEM(cnt); const uint2 gh = oblk[t >> 2]; const uint i = t & 3u; const float4 a = A[t], r = R[t], aa = fabs(a); int4 on = aa > 0.1f; if (gh.x == gh.y) on = on && ((int4)(0, 1, 2, 3) != (int)i);
    if (!any(on)) { B[t] = 0.0f; return; }
    const float4 g = (e[gh.x] + 8.0f) / 8.0f, ej = (e[gh.y] + 8.0f) / 8.0f, f0 = aa / 3.0f, f1 = log10(aa + 1e-3f), f2 = 20.0f * fabs(r); const float f4 = i == 0 ? g.x : i == 1 ? g.y : i == 2 ? g.z : g.w; float4 q[16], h[16];
    UNROLL for (int k = 0; k < 16; ++k) { const float4 s = b0_[k] + w0[5 * k] * f0 + w0[5 * k + 1] * f1 + w0[5 * k + 2] * f2 + w0[5 * k + 3] * ej + w0[5 * k + 4] * f4; q[k] = SILU(s); }
    UNROLL for (int k = 0; k < 16; ++k) { float4 s = b1_[k]; UNROLL for (int j = 0; j < 16; ++j) s += w1[16 * k + j] * q[j]; h[k] = SILU(s); }
    float4 p0 = b2_[0], p1 = b2_[1]; UNROLL for (int j = 0; j < 16; ++j) { p0 += w2[j] * h[j]; p1 += w2[16 + j] * h[j]; } B[t] = select((float4)(0.0f), a * p0 + 5.0f * r * p1, on);
}
// C = Cp + L - tail factor * (M Rm + sum_b (P0 + P1 (e + 8) / 8)_ab Rm_b): ol_apply without posX, with the network of the diagonal part M (ol_orbitals) computed by the owner of the block, and without the copy through the mixing history (os_mix).
// left = atom pair (a, b), right = block (g, b) of Rm; out = (X block (g, a), g, a, 0)
KERNEL void nt_apply(LISTS, GF P, GF Rm, GF L, GF Cp, G4 eg, G4 sh, G4 th, const float4 en, G1 oa, __global const float8* restrict Tb, __constant float* wo, __constant float* b0_, __constant float* w1, __constant float* b1_, __constant float* w2, __constant float* b2_, const float tail, __global float* restrict C) {
    SETUP(2); ZEROB(g); ZEROB(h); TERMS(LOADB(s, Rm, t.y); LOADB(a, P, 2 * t.x); LOADB(b, P, 2 * t.x + 1); ADDMUL(g, a, s); ADDMUL(h, b, s);) PART(g, 0, 2); PART(h, 1, 2);
    OWNER; SET0(g); SET0(h); GATHER(g, 0, 2); GATHER(h, 1, 2); const float4 e = eg[o.y], y = (e + 8.0f) / 8.0f, x = (e - en.x) * en.y, t4 = th[o.z]; LOADB(c, Cp, o.x); LOADB(r, Rm, o.x); LOADB(d, L, o.x);
    float4 ms = fmax(t4.x + t4.y * x, en.z), mp = fmax(t4.z + t4.w * x, en.z); const float8 T = Tb[o.z]; const float4 ws = c0 * c0, wp = c1 * c1 + c2 * c2 + c3 * c3, pi = (T.s0 * c1 * c1 + T.s1 * c2 * c2 + T.s2 * c3 * c3 + 2.0f * (T.s3 * c1 * c2 + T.s4 * c1 * c3 + T.s5 * c2 * c3)) / (wp + 1e-6f), f0 = (log10(ws + 1e-6f) + 3.0f) / 3.0f, f1 = (log10(wp + 1e-6f) + 3.0f) / 3.0f, f2 = (e + 10.0f) / 8.0f, f3 = sh[o.y]; float4 q[NB], p[NB];
    UNROLL for (int i = 0; i < NB; ++i) { __constant float* w = wo + i * (NW + 5) + NW; const float4 s = b0_[i] + oa[o.z * NB + i] + w[0] * f0 + w[1] * f1 + w[2] * f2 + w[3] * f3 + w[4] * pi; q[i] = SILU(s); }
    UNROLL for (int i = 0; i < NB; ++i) { float4 s = b1_[i]; UNROLL for (int j = 0; j < NB; ++j) s += w1[i * NB + j] * q[j]; p[i] = SILU(s); }
    float4 os = b2_[0], op = b2_[1]; UNROLL for (int j = 0; j < NB; ++j) { os += w2[j] * p[j]; op += w2[NB + j] * p[j]; } ms *= exp(clamp(os, -3.0f, 3.0f)); mp *= exp(clamp(op, -3.0f, 3.0f));
    const float4 k = tail > 0.0f ? 1.0f - tail * TAIL0 / (TAIL0 + ws + wp) : (float4)(1.0f); c0 += d0 - STEP * k * (g0 + y * h0 + ms * r0); c1 += d1 - STEP * k * (g1 + y * h1 + mp * r1); c2 += d2 - STEP * k * (g2 + y * h2 + mp * r2); c3 += d3 - STEP * k * (g3 + y * h3 + mp * r3); STOREB(c, C, o.x);
}
