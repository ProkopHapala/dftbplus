// New neighbour lists, supports, pairs of groups and outputs of the term lists on the GPU (rust_dftb/src/methods/sparse/lmo_engine.rs, rebuild_gpu). Compiled after omm_sparse.cl (NONE, ITEM). Same lists, same order as the host code in lmo_topology.rs and lmo_lists.rs.
// Pattern of every table: count per row (fill = 0), the host makes starts out of the counts, the same code writes the entries (fill = 1). One work-item or work-group owns a row and writes it once; no global atomics (local ones collect bits inside a work-group).
// Sets are bit matrices, rows of 32-bit words: xb, yb groups x atoms, ob, of groups x groups: 2 MB each at 4000 groups and 4000 atoms. A union is an OR of rows, a transposed table is read with 32 neighbouring rows per warp.
// A count of NONE reports a failure to the host.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#define GU __global const uint* restrict
#define GU2 __global const uint2* restrict
#define OU __global uint* restrict
#define OU2 __global uint2* restrict
#define WG32 __kernel __attribute__((reqd_work_group_size(32, 1, 1)))
#define BIT(w, i) (((w) >> ((i) & 31u)) & 1u)
#define LOW(v) (31u - clz((v) & -(v)))
#define NOT_FINITE(v) ((as_uint(v) & 0x7F800000u) == 0x7F800000u)
// First entry in lo .. hi with column >= key; the columns of a row are sorted
inline uint rb_find(GU2 b, uint lo, uint hi, const uint key) { while (lo < hi) { const uint m = (lo + hi) >> 1; if (b[m].y < key) lo = m + 1; else hi = m; } return lo; }

// ---- atoms ----
// Atoms within far of atom t, sorted, at most `room` of them; num = how many there are. All pairs are looked at (0.5 ms at 10 000 atoms); eight positions are loaded at once, so that their waiting times overlap
__kernel void rb_far(const uint cnt, __global const float4* restrict xf, const float far2, const uint room, OU num, OU cand) {
    ITEM(cnt); const float3 p = xf[t].xyz; uint n = 0; const uint o = t * room;
    for (uint j0 = 0; j0 < cnt; j0 += 8) { float4 q[8]; __attribute__((opencl_unroll_hint(8))) for (uint i = 0; i < 8; ++i) q[i] = xf[min(j0 + i, cnt - 1)];
        __attribute__((opencl_unroll_hint(8))) for (uint i = 0; i < 8; ++i) { const float3 d = q[i].xyz - p; if (dot(d, d) <= far2 && j0 + i < cnt) { if (n < room) cand[o + n] = j0 + i; ++n; } } }
    num[t] = n;
}
// Pairs of atom t at the positions of the new lists, out of the atoms found by rb_far. cuts = (H and S, learned pairs, skin, reach of the watch, repulsion[4][4]), distances in double precision as on the host.
// num, at = (H, learned pairs, watched, repulsion both ways, H with j > t, learned with j > t, repulsion with j > t, 0): counts and starts
__kernel void rb_near(const uint cnt, const int fill, GU nfar, GU cand, const uint room, __global const double4* restrict xd, GU z, __global const double* restrict cuts, __global uint8* restrict num, __global const uint8* restrict at,
                      OU col, OU2 hblk, OU brow, OU hdiag, __global uint4* restrict prs, OU upr, OU2 watch, __global float* restrict slack, OU2 rpairs) {
    ITEM(cnt); const double3 pd = xd[t].xyz; uint8 n = fill ? at[t] : (uint8)(0); const double skin = cuts[2], reach = cuts[3]; double least = skin + reach; const uint c0 = t * room, c1 = c0 + nfar[t];
    for (uint c = c0; c < c1; ++c) { const uint j = cand[c], k = n.s0; if (j == t) { if (fill) { col[k] = t; hblk[k] = (uint2)(t, t); brow[k] = t; hdiag[t] = k; } ++n.s0; continue; }
        const double3 e = xd[j].xyz - pd; const double r = sqrt(e.x * e.x + e.y * e.y + e.z * e.z); const uint cr = 4 + 4 * z[t] + z[j];
        if (r - skin < cuts[0]) { if (fill) { col[k] = j; hblk[k] = (uint2)(t, j); brow[k] = t; } ++n.s0; n.s4 += j > t; }
        if (r - skin < cuts[1]) { if (fill) { prs[n.s1] = (uint4)(t, j, k, 0); if (j > t) upr[n.s5] = n.s1; } ++n.s1; n.s5 += j > t; }
        if (r - skin < cuts[cr]) { if (fill && j > t) rpairs[n.s6] = (uint2)(t, j); ++n.s3; n.s6 += j > t; }
        for (uint q = 0; q < 3; ++q) { const uint i = q == 2 ? cr : q; const double c = cuts[i]; if (r - skin >= c && r < c + skin + reach) { if (fill) { watch[n.s2] = (uint2)(j, i); least = fmin(least, r - c); } ++n.s2; } } }
    if (fill) slack[t] = (float)least - 1e-5f; else num[t] = n;
}
// Norms of the blocks of S and H in the order of the new list; pairs that the old one does not have are zero (`remap`)
__kernel void rb_remap(const uint cnt, GU2 hblk, GU row, GU col, __global const float2* restrict v, __global float2* restrict o) {
    ITEM(cnt); const uint2 ij = hblk[t]; uint lo = row[ij.x], hi = row[ij.x + 1]; const uint e = hi; while (lo < hi) { const uint m = (lo + hi) >> 1; if (col[m] < ij.y) lo = m + 1; else hi = m; } o[t] = lo < e && col[lo] == ij.y ? v[lo] : (float2)(0.0f);
}
// Block (j, i) of every block (i, j) of H; pairs = 1: also the pairs i < j of the flow Terms
__kernel void rb_mirror(const uint cnt, GU2 hblk, GU row, OU hmir, const int pairs, __global const uint8* restrict at, GU hdiag, __global uint4* restrict pr, OU prk) {
    ITEM(cnt); const uint2 ij = hblk[t]; const uint m = rb_find(hblk, row[ij.y], row[ij.y + 1], ij.x); hmir[t] = m; if (pairs && ij.y > ij.x) { const uint p = at[ij.x].s4 + t - hdiag[ij.x] - 1; pr[p] = (uint4)(ij.x, ij.y, t, m); prk[p] = t; }
}
// Reverse pair of every learned pair (a, b, block of H, reverse pair)
__kernel void rb_reverse(const uint cnt, GU prow, OU prs) { ITEM(cnt); const uint a = prs[4 * t], b = prs[4 * t + 1]; uint lo = prow[b], hi = prow[b + 1]; while (lo < hi) { const uint m = (lo + hi) >> 1; if (prs[4 * m + 1] < a) lo = m + 1; else hi = m; } prs[4 * t + 3] = lo; }
// Atoms that turn with atom t: bonded to it or to an atom bonded to it. All of them are in its row of H
__kernel void rb_turn(const uint cnt, const int fill, const double bond, __global const double4* restrict xd, GU row, GU col, OU num, GU at, OU ncol) {
    ITEM(cnt); uint b[16], nb = 0, n = 0; const double3 p = xd[t].xyz;
    for (uint k = row[t]; k < row[t + 1]; ++k) { const double3 e = xd[col[k]].xyz - p; if (sqrt(e.x * e.x + e.y * e.y + e.z * e.z) < bond) { if (nb == 16) { if (!fill) num[t] = NONE; return; } b[nb++] = col[k]; } }
    for (uint k = row[t]; k < row[t + 1]; ++k) { const uint a = col[k]; if (a == t) continue; const double3 q = xd[a].xyz; bool on = false; for (uint i = 0; i < nb && !on; ++i) { const double3 e = xd[b[i]].xyz - q; on = sqrt(e.x * e.x + e.y * e.y + e.z * e.z) < bond; } if (on) { if (fill) ncol[at[t] + n] = a; ++n; } }
    if (!fill) num[t] = n;
}
// Flow Terms: pairs of each atom, 2 p as the first atom of pair p, then 2 p + 1 as the second (`incident`)
__kernel void rb_incident(const uint cnt, __global const uint8* restrict at, GU row, GU col, GU hdiag, GU hmir, GU fp, OU fl, GU2 rpairs, GU gp, OU gl, const uint nr) {
    ITEM(cnt); uint n = fp[t], p = at[t].s4; for (uint k = hdiag[t] + 1; k < row[t + 1]; ++k) fl[n++] = 2 * p++; for (uint k = row[t]; k < hdiag[t]; ++k) { const uint j = col[k]; fl[n++] = 2 * (at[j].s4 + hmir[k] - hdiag[j] - 1) + 1; }
    n = gp[t]; const uint r1 = t + 1 < cnt ? at[t + 1].s6 : nr; for (uint r = at[t].s6; r < r1; ++r) gl[n++] = 2 * r; for (uint k = row[t]; k < hdiag[t]; ++k) { const uint j = col[k], e = at[j + 1].s6, m = rb_find(rpairs, at[j].s6, e, t); if (m < e && rpairs[m].y == t) gl[n++] = 2 * m + 1; }
}

// ---- supports ----
// Residual on the blocks of H C that C does not have (ot_residual_y does all of them): what a new atom of a group would ask for. out = OuU = (Y block, X block or NONE, 0, 0)
__kernel void rb_residual_y(const uint cnt, __global const uint4* restrict out, GU2 yblk, GU orow, GU2 oblk, GU yrowa, GU2 ywork, __global const float* restrict HC, __global const float* restrict SC, __global const float* restrict R, __global const float* restrict K, __global float* restrict E) {
    ITEM(cnt); if (out[t].y != NONE) return; const uint o = out[t].x; const uint2 ga = yblk[o]; LOADB(u, HC, o); uint p = yrowa[ga.y]; const uint p1 = yrowa[ga.y + 1];
    for (uint k = orow[ga.x]; k < orow[ga.x + 1]; ++k) { const uint h = oblk[k].y; while (p < p1 && ywork[p].y < h) ++p; if (p >= p1) break;
        if (ywork[p].y == h) { const uint y = ywork[p].x; LOADB(b, HC, y); LOADB(z, R, k); ADDMUL_NT(u, b, z); LOADB(s, SC, y); LOADB(m, K, k); m0 = -m0; m1 = -m1; m2 = -m2; m3 = -m3; ADDMUL_NT(u, s, m); } }
    STOREB(u, E, o);
}
// Atoms of a group: those of C above `leave` or at home, and those of H C that C does not have above `enter`. xb = row of bits, num = how many, NONE if a weight that was looked at is not finite
WG32 void rb_choose(const uint wn, const float leave, const float enter, GU xrow, GU2 xblk, GU yrow, GU2 yblk, __global const float* restrict wx, __global const float* restrict wy, GU hrow, GU home, OU num, OU xb, __local uint* X, __local uint* N) {
    const uint l = get_local_id(0), g = get_group_id(0); __local uint Q[32], F[32]; bool bad = false; for (uint w = l; w < wn; w += 32) X[w] = N[w] = 0; barrier(CLK_LOCAL_MEM_FENCE);
    for (uint k = xrow[g] + l; k < xrow[g + 1]; k += 32) { const uint a = xblk[k].y; __global const float* w = wx + 8 * (size_t)k; atomic_or(X + (a >> 5), 1u << (a & 31u)); for (uint q = 0; q < 5; ++q) bad |= NOT_FINITE(w[q]); if (w[4] > leave) atomic_or(N + (a >> 5), 1u << (a & 31u)); }
    barrier(CLK_LOCAL_MEM_FENCE); for (uint k = hrow[g] + l; k < hrow[g + 1]; k += 32) { const uint a = home[k]; if (BIT(X[a >> 5], a)) atomic_or(N + (a >> 5), 1u << (a & 31u)); }
    for (uint k = yrow[g] + l; k < yrow[g + 1]; k += 32) { const uint a = yblk[k].y; if (BIT(X[a >> 5], a)) continue; __global const float* w = wy + 8 * (size_t)k; for (uint q = 0; q < 5; ++q) bad |= NOT_FINITE(w[q]); if (w[4] > enter) atomic_or(N + (a >> 5), 1u << (a & 31u)); }
    barrier(CLK_LOCAL_MEM_FENCE); uint n = 0; for (uint w = l; w < wn; w += 32) { xb[g * wn + w] = N[w]; n += popcount(N[w]); } Q[l] = n; F[l] = bad; barrier(CLK_LOCAL_MEM_FENCE); if (l) return; for (uint i = 1; i < 32; ++i) { n += Q[i]; bad |= F[i] != 0; } num[g] = bad ? NONE : n;
}
// Where the block of C of every new entry comes from (FROM_Y: the residual) and the norms of the four orbitals on it
__kernel void rb_from(const uint cnt, GU2 blk, GU xrow, GU2 xblk, GU yrow, GU2 yblk, __global const float8* restrict wx, __global const float8* restrict wy, OU from, __global float4* restrict cn) {
    ITEM(cnt); const uint2 ga = blk[t]; const uint e = xrow[ga.x + 1], k = rb_find(xblk, xrow[ga.x], e, ga.y); if (k < e && xblk[k].y == ga.y) { from[t] = k; cn[t] = wx[k].lo; } else { const uint y = rb_find(yblk, yrow[ga.x], yrow[ga.x + 1], ga.y); from[t] = y | 0x80000000u; cn[t] = wy[y].lo; }
}
// yb = atoms within reach of H of the support of a group, num = how many
WG32 void rb_reach(const uint wn, GU xrow, GU2 xblk, GU row, GU col, OU yb, OU num, __local uint* M) {
    const uint l = get_local_id(0), g = get_group_id(0); __local uint Q[32]; for (uint w = l; w < wn; w += 32) M[w] = 0; barrier(CLK_LOCAL_MEM_FENCE);
    for (uint k = xrow[g] + l; k < xrow[g + 1]; k += 32) { const uint a = xblk[k].y; for (uint m = row[a]; m < row[a + 1]; ++m) { const uint b = col[m]; atomic_or(M + (b >> 5), 1u << (b & 31u)); } } barrier(CLK_LOCAL_MEM_FENCE);
    uint n = 0; for (uint w = l; w < wn; w += 32) { yb[g * wn + w] = M[w]; n += popcount(M[w]); } Q[l] = n; barrier(CLK_LOCAL_MEM_FENCE); if (l) return; for (uint i = 1; i < 32; ++i) n += Q[i]; num[g] = n;
}
// Rows of the transposed table: groups g with bit (g, t), as (entry of row g in blk, g). Eight rows are loaded at once
__kernel void rb_transpose(const uint cnt, const int fill, const uint rows, const uint wn, GU bits, GU ptr, GU2 blk, OU num, GU at, OU2 o) {
    ITEM(cnt); uint n = 0; const uint c = t >> 5; for (uint g0 = 0; g0 < rows; g0 += 8) { uint w[8]; __attribute__((opencl_unroll_hint(8))) for (uint i = 0; i < 8; ++i) w[i] = bits[min(g0 + i, rows - 1) * wn + c];
        if (!fill) { __attribute__((opencl_unroll_hint(8))) for (uint i = 0; i < 8; ++i) n += g0 + i < rows ? BIT(w[i], t) : 0; continue; }
        for (uint i = 0; i < 8 && g0 + i < rows; ++i) if (BIT(w[i], t)) { const uint g = g0 + i; o[at[t] + n] = (uint2)(rb_find(blk, ptr[g], ptr[g + 1], t), g); ++n; } } if (!fill) num[t] = n;
}
// Entry number r of a bit row B with counts R before each word (R[words] = all); w = word of the last call, r only grows
#define NTH(b, B, R, w, r) while (R[w + 1] <= (r)) ++w; uint v_ = B[w]; for (uint s_ = (r) - R[w]; s_; --s_) v_ &= v_ - 1; const uint b = 32 * w + LOW(v_)
#define RANK(B, R, i) (R[(i) >> 5] + popcount(B[(i) >> 5] & ((1u << ((i) & 31u)) - 1u)))
#define PREFIX(B, R, n) { uint s_ = 0; for (uint w = 0; w < (n); ++w) { R[w] = s_; s_ += popcount(B[w]); } R[n] = s_; }
// Kept pairs (g, j >= g): the bound of the overlap or of the energy coupling / 10 eV exceeds tol for one pair of orbitals (Supports::new). Y = norms of S C and H C of group g on the atoms within reach, candidates = groups with an atom there. ob = row of bits
WG32 void rb_pairs(const uint wn, const uint gw, const float tol, GU xrow, GU2 xblk, __global const float4* restrict cn, GU xb, GU yb, GU row, GU col, GU hmir, __global const float2* restrict nrm, GU arow, GU2 ablk, OU ob,
                   __local uint* BX, __local uint* BY, __local ushort* RX, __local ushort* RY, __local uint* CG, __local uint* KG, __local ushort* RC, __local float8* Y) {
    const uint l = get_local_id(0), g = get_group_id(0); for (uint w = l; w < wn; w += 32) { BX[w] = xb[g * wn + w]; BY[w] = yb[g * wn + w]; } for (uint w = l; w < gw; w += 32) CG[w] = KG[w] = 0; barrier(CLK_LOCAL_MEM_FENCE);
    if (l == 0) PREFIX(BX, RX, wn) if (l == 1) PREFIX(BY, RY, wn) barrier(CLK_LOCAL_MEM_FENCE); const uint ny = RY[wn], x0 = xrow[g]; uint w0 = 0;
    for (uint r = l; r < ny; r += 32) { NTH(b, BY, RY, w0, r); float4 s = 0.0f, h = 0.0f; for (uint m = row[b]; m < row[b + 1]; ++m) { const uint a = col[m]; if (!BIT(BX[a >> 5], a)) continue; const float4 c = cn[x0 + RANK(BX, RX, a)]; const float2 q = nrm[hmir[m]]; s += c * q.x; h += c * (q.y / 10.0f); }
        Y[r] = (float8)(s, h); for (uint m = arow[b]; m < arow[b + 1]; ++m) { const uint j = ablk[m].y; if (j >= g) atomic_or(CG + (j >> 5), 1u << (j & 31u)); } }
    barrier(CLK_LOCAL_MEM_FENCE); if (l == 0) PREFIX(CG, RC, gw) barrier(CLK_LOCAL_MEM_FENCE); const uint nc = RC[gw]; w0 = 0;
    for (uint r = l; r < nc; r += 32) { NTH(j, CG, RC, w0, r); bool on = j == g; if (!on) { float8 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint m = xrow[j]; m < xrow[j + 1]; ++m) { const uint b = xblk[m].y; if (!BIT(BY[b >> 5], b)) continue; const float8 y = Y[RANK(BY, RY, b)]; const float4 c = cn[m]; a0 += y * c.x; a1 += y * c.y; a2 += y * c.z; a3 += y * c.w; }
            on = any(fmax(fmax(a0, a1), fmax(a2, a3)) > tol); }
        if (on) atomic_or(KG + (j >> 5), 1u << (j & 31u)); }
    barrier(CLK_LOCAL_MEM_FENCE); for (uint w = l; w < gw; w += 32) ob[g * gw + w] = KG[w];
}
// of = all kept partners of g (ob has j >= g only), yb = atoms within reach where one of them has coefficients; num = (partners, atoms, terms of list H = neighbours of these atoms in the support of g, 0)
WG32 void rb_close(const uint wn, const uint gw, GU ob, GU xb, OU yb, OU of, __global uint4* restrict num, GU xrow, GU2 xblk, GU row, GU col, __local uint* V, __local uint* Y) {
    const uint l = get_local_id(0), g = get_group_id(0); __local uint4 Q[32]; uint4 n = 0;
    for (uint w = l; w < gw; w += 32) { uint v = ob[g * gw + w]; __attribute__((opencl_unroll_hint(32))) for (uint i = 0; i < 32; ++i) v |= 32 * w + i < g ? BIT(ob[(32 * w + i) * gw + (g >> 5)], g) << i : 0; V[w] = v; of[g * gw + w] = v; n.x += popcount(v); } barrier(CLK_LOCAL_MEM_FENCE);
    for (uint w = l; w < wn; w += 128) { uint4 u = 0; for (uint i = 0; i < gw; ++i) for (uint v = V[i]; v; v &= v - 1) { const uint o = (32 * i + LOW(v)) * wn + w; u |= (uint4)(xb[o], w + 32 < wn ? xb[o + 32] : 0, w + 64 < wn ? xb[o + 64] : 0, w + 96 < wn ? xb[o + 96] : 0); }
        #define OWN(q, s) if (w + 32 * (q) < wn) { const uint e = w + 32 * (q), y = u.s & yb[g * wn + e]; yb[g * wn + e] = y; Y[e] = y; n.y += popcount(y); }
        OWN(0, s0) OWN(1, s1) OWN(2, s2) OWN(3, s3) }
    barrier(CLK_LOCAL_MEM_FENCE); for (uint k = xrow[g] + l; k < xrow[g + 1]; k += 32) { const uint a = xblk[k].y; for (uint m = row[a]; m < row[a + 1]; ++m) { const uint b = col[m]; n.z += BIT(Y[b >> 5], b); } }
    Q[l] = n; barrier(CLK_LOCAL_MEM_FENCE); if (l) return; for (uint i = 1; i < 32; ++i) n += Q[i]; num[g] = n;
}
// Bits and the number of bits before each word, side by side: entry (row, column) of a table is found with one read
__kernel void rb_rank(const uint cnt, const uint nw, GU bits, OU2 o) { ITEM(cnt); uint s = 0; for (uint w = 0; w < nw; ++w) { const uint v = bits[t * nw + w]; o[t * nw + w] = (uint2)(v, s); s += popcount(v); } }
// (row, column) of every bit of row t
__kernel void rb_list(const uint cnt, const uint nw, GU bits, GU at, OU2 blk) { ITEM(cnt); uint o = at[t]; for (uint w = 0; w < nw; ++w) for (uint v = bits[t * nw + w]; v; v &= v - 1) blk[o++] = (uint2)(t, 32 * w + LOW(v)); }
// Mirror pair of every pair of groups, which pairs are diagonal, diagonal pair of every group
__kernel void rb_mir(const uint cnt, GU orow, GU2 oblk, OU mir, OU odiag, OU gdiag) { ITEM(cnt); const uint2 gh = oblk[t]; mir[t] = rb_find(oblk, orow[gh.y], orow[gh.y + 1], gh.x); odiag[t] = gh.x == gh.y; if (gh.x == gh.y) gdiag[gh.x] = t; }

// ---- outputs of the term lists (Plan::new) ----
// Groups in the order gord. num: pairs written once, of clusters tg; at = (first pair, first of those). Fourth number of p = its place in f: both have the same terms
__kernel void rb_out_groups(const uint cnt, const int fill, GU gord, GU tg, GU orow, GU2 oblk, GU mir, GU nog, OU num, GU2 at, __global uint4* restrict f, __global uint4* restrict p) {
    ITEM(cnt); const uint g = gord[t], c = tg[g]; uint2 o = fill ? at[t] : (uint2)(0); for (uint k = orow[g]; k < orow[g + 1]; ++k) { const uint h = oblk[k].y, d = tg[h]; if (fill) f[o.x++] = (uint4)(k, 0, 0, 0); if (c < d || (c == d && g <= h)) { if (fill) p[o.y] = (uint4)(k, mir[k], nog[g], o.x - 1); ++o.y; } } if (!fill) num[t] = o.y;
}
// Atoms in the order aord; at = (first block of C, of H C, first atom pair); net = 1: outputs of C also name group and atom. Fourth number of x = its place in u: both have the same terms. stage = blocks of H C in the same order
__kernel void rb_out_atoms(const uint cnt, const int fill, const int net, GU aord, GU ta, GU arow, GU2 ablk, GU yrowa, GU2 ywork, GU row, GU col, GU hmir, OU num, __global const uint4* restrict at, __global uint4* restrict x, __global uint4* restrict u, __global uint4* restrict d, OU stage) {
    ITEM(cnt); const uint a = aord[t], c = ta[a]; uint4 o = fill ? at[t] : (uint4)(0); for (uint k = row[a]; k < row[a + 1]; ++k) { const uint b = col[k], e = ta[b]; if (c < e || (c == e && a <= b)) { if (fill) d[o.z] = (uint4)(k, hmir[k], 0, 0); ++o.z; } } if (!fill) { num[t] = o.z; return; }
    uint k = arow[a]; const uint k0 = k, k1 = arow[a + 1]; for (uint i = k; i < k1; ++i) { const uint2 e = ablk[i]; x[o.x + i - k] = net ? (uint4)(e.x, e.y, a, NONE) : (uint4)(e.x, 0, 0, NONE); }
    for (uint i = yrowa[a]; i < yrowa[a + 1]; ++i) { const uint2 y = ywork[i]; while (k < k1 && ablk[k].y < y.y) ++k; const bool on = k < k1 && ablk[k].y == y.y; if (on) x[o.x + k - k0].w = o.y; u[o.y] = (uint4)(y.x, on ? ablk[k].x : NONE, 0, 0); stage[o.y++] = y.x; }
}
// Residual: units (cluster of atoms, group) and their four outputs
__kernel void rb_units(const uint cnt, const int fill, GU cat, GU arow, GU2 ablk, GU yrowa, GU2 ywork, OU num, GU at, OU2 unit, __global uint4* restrict rout) {
    ITEM(cnt); uint p[4], e[4], y[4], z[4], n = 0; for (uint l = 0; l < 4; ++l) { const uint a = cat[4 * t + l]; p[l] = e[l] = y[l] = z[l] = 0; if (a != NONE) { p[l] = arow[a]; e[l] = arow[a + 1]; y[l] = yrowa[a]; z[l] = yrowa[a + 1]; } }
    for (;;) { uint g = NONE; for (uint l = 0; l < 4; ++l) if (p[l] < e[l]) g = min(g, ablk[p[l]].y); if (g == NONE) break; const uint o = fill ? at[t] + n : 0; if (fill) unit[o] = (uint2)(t, g); ++n;
        for (uint l = 0; l < 4; ++l) { uint4 r = (uint4)(NONE, 0, 0, 0); if (p[l] < e[l] && ablk[p[l]].y == g) { while (y[l] < z[l] && ywork[y[l]].y < g) ++y[l]; if (y[l] == z[l] || ywork[y[l]].y != g) { if (!fill) num[t] = NONE; return; } r = (uint4)(ablk[p[l]].x, ywork[y[l]].x, 0, 0); ++p[l]; } if (fill) rout[4 * o + l] = r; } }
    if (!fill) num[t] = n;
}
// Terms of a flat list, as tl_join in omm_lists.cl, same order: the shorter row is walked through and its keys are looked up in the bits of the other table (rb_rank), 100 instead of 270 million steps at 10 000 atoms.
//   (i, j) = blk[out[t].x];  walked: row i (other = 0) or j (1) of the table pa, ka (stride sa, offset oa), value va[ta * k] or k itself;  looked up: entry (other row index, key), or with turned = 1 entry (key, other row index), of the table with starts qp and bits q (nw words per row), value vq[entry] or the entry itself
//   term = (value walked, value looked up), written four at a time at multiples of 32 bytes: single terms of 32 lanes at 32 places cost four times more
__kernel void rb_join(const uint cnt, const uint o0, const int fill, const int other, const int turned, __global const uint4* restrict out, GU2 blk, GU pa, GU ka, const uint sa, const uint oa, GU va, const uint ta, const uint nw, GU2 q, GU qp, GU vq, const int map, OU num, GU first, OU2 tm) {
    ITEM(cnt); uint2 ij = blk[out[t].x]; if (other) ij = ij.yx; uint2 h[4]; uint n = 0; const uint i1 = pa[ij.x + 1], w = fill ? first[o0 + t] : 0;
    for (uint i = pa[ij.x]; i < i1; ++i) { const uint key = ka[sa * i + oa], r = turned ? key : ij.y, c = turned ? ij.y : key; const uint2 b = q[r * nw + (c >> 5)]; if (!BIT(b.x, c)) continue;
        if (fill) { const uint e = qp[r] + b.y + popcount(b.x & ((1u << (c & 31u)) - 1u)), p = w + n, z = p & 3u; h[z] = (uint2)(ta ? va[ta * i] : i, map ? vq[e] : e);
            if (z == 3) { if (n >= 3) ((__global uint8*)tm)[p >> 2] = (uint8)(h[0], h[1], h[2], h[3]); else for (uint k = 0; k <= n; ++k) tm[p - k] = h[3 - k]; } } ++n; }
    if (!fill) num[o0 + t] = n; else for (uint k = min((w + n) & 3u, n); k; --k) tm[w + n - k] = h[(w + n - k) & 3u];
}
// Outputs whose terms are those of output out[t].w of another list: number (first = 0) or place (1) of its terms
__kernel void rb_same(const uint cnt, const uint o0, const uint from, __global const uint4* restrict out, OU v) { ITEM(cnt); v[o0 + t] = v[from + out[t].w]; }
// Division of the terms among work-groups, as `divide` in lmo_lists.rs, but every piece of NPC outputs begins a new work-group, so that the pieces are independent: one of them per work-group here. The packing itself is serial and runs in local memory.
//   no outputs of the list, n[o0 ..], first[o0 ..] = number and place of their terms, given = 1: the place is there already;  cap chunks per work-group, kt0 terms per chunk;  piece t: sum = (work-groups, terms), at = (first work-group, first term)
//   cut = 1: residual, a work-group stays within one cluster of atoms; wg = (first, last output, first staged block, their number) then
WG32 void rb_pack(const int fill, const int cut, const int given, const uint o0, const uint no, const uint cap, const uint kt0, const uint s0, GU n, OU first, GU2 unit, GU rfirst, GU2 at, OU2 sum, OU2 wg, OU2 it, OU2 un) {
    __local uint M[NPC], T[NPC]; __local ushort CH[NPC], US[NPC], WI[NPC], FR[NPC + 1]; __local uint nw; const uint l = get_local_id(0), t = get_group_id(0), a = t * NPC, m1 = min((uint)NPC, no - a);
    for (uint o = l; o < m1; o += 32) { const uint m = n[o0 + a + o], kt = max(kt0, (m + cap - 1) / cap), ch = max((m + kt - 1) / kt, 1u); M[o] = m; CH[o] = ch | (cut && o > 0 && unit[a + o].x != unit[a + o - 1].x ? 0x8000u : 0u); } barrier(CLK_LOCAL_MEM_FENCE);
    if (l == 0) { uint w = 0, s = 0, used = 0; FR[0] = 0; for (uint o = 0; o < m1; ++o) { const uint c = CH[o], ch = c & 0x7FFFu; if (used > 0 && (used + ch > cap || c != ch)) { ++w; used = 0; FR[w] = o; } US[o] = used; WI[o] = w; T[o] = s; used += ch; s += M[o]; } nw = w + 1; FR[nw] = m1; if (!fill) sum[s0 + t] = (uint2)(nw, s); }
    if (!fill) return; barrier(CLK_LOCAL_MEM_FENCE); const uint2 b = at[s0 + t];
    for (uint o = l; o < m1; o += 32) { const uint m = M[o], kt = max(kt0, (m + cap - 1) / cap), ch = CH[o] & 0x7FFFu; uint s; if (given) s = first[o0 + a + o]; else { s = b.y + T[o]; first[o0 + a + o] = s; } un[a + o] = (uint2)(US[o], ch); const uint c0 = (b.x + WI[o]) * cap + US[o]; for (uint c = 0, r = 0; c < ch; ++c) { const uint q = min(kt, m - r); it[c0 + c] = (uint2)(s + r, q); r += q; } }
    for (uint w = l; w < nw; w += 32) { const uint f = FR[w], e = FR[w + 1], g = b.x + w; for (uint c = US[e - 1] + (CH[e - 1] & 0x7FFFu); c < cap; ++c) it[g * cap + c] = (uint2)(0, 0); if (cut) { const uint q = unit[a + f].x; wg[2 * g] = (uint2)(a + f, a + e); wg[2 * g + 1] = (uint2)(rfirst[q], rfirst[q + 1] - rfirst[q]); } else wg[g] = (uint2)(a + f, a + e); }
}
