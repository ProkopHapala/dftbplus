// Searches of a rebuild through cells of space (rust_dftb/src/methods/sparse/lmo_cells.rs, rebuild_cells). Compiled after omm_rebuild.cl (GU, OU, WG32, BIT, PREFIX, RANK, rb_find, NOT_FINITE). Same lists, same order as rebuild_gpu and the host route.
// The host sorts the atoms and the home atoms of the groups by cell (Cells::new). Every search reads the cells around its owner: no table atoms x atoms, groups x atoms or groups x groups, no global atomics (local ones collect hits inside a work-group).
//   gr[0] = cells along the three axes, the longest axis last, so that the cells along it are ONE range of atoms;  gr[1] = (cells to search for pairs of atoms, for neighbours in H, 0, 0)
//   cs, gs = first atom, first group of every cell;  xs = (position as bits, atom), gin = group, both in the order of the cells;  ac[atom] = (cell along the three axes, place in this order)
//   box[2 g], box[2 g + 1] = first and last cell of the support of group g along the three axes. Counted in whole cells, so nothing is rounded.
// Why nothing is missed: |xi - xj| < d along an axis means at most ceil(d / width) cells apart (f64, host). Atoms within reach of a support lie in its box widened by m = ceil((rcut + skin) / width). A group that has coefficients there overlaps this box, and its home is at most E cells from both ends of its own box, E = the largest such distance of all groups:
// its home lies in the box widened by m + E. One long orbital makes E large, then more homes are looked at.
// Local index of an atom: its place among the atoms of the widened box of a group. Sets of atoms are bits over this short index (BIT, RANK), as long as the neighbourhood and not as the molecule.
// Counts are uint4 per row, first number NONE = failure, second = its code; ce_scan makes starts of them and leaves (sums, largest, first failed row) in tot.
#define CELL(n, a, b, c) (((a) * (n).y + (b)) * (n).z + (c))
#define SLOTS 224 // room for the groups with blocks of H C on one atom; more than STAGE_MAX = 223 are an error of Order::refit
// Every entry r of the cells a .. b of the table st, shared out among the 32 work-items l
#define EACH(st, a, b, r) for (uint c0_ = (a).x, q_ = 0; c0_ <= (b).x; ++c0_) for (uint c1_ = (a).y; c1_ <= (b).y; ++c1_) for (uint s_ = st[CELL(n, c0_, c1_, (a).z)], e_ = st[CELL(n, c0_, c1_, (b).z) + 1], o_ = q_, r = s_ + ((l - o_) & 31u), f_ = (q_ += e_ - s_, 0); r < e_; r += 32)
#define WIDE_BOX(a, b, lo, hi, m) const uint4 a = sub_sat(lo, (uint4)(m)), b = min((hi) + (uint4)(m), n - 1u)
#define MEET(p, q, u, v) (p.x <= v.x && u.x <= q.x && p.y <= v.y && u.y <= q.y && p.z <= v.z && u.z <= q.z)

// ---- starts out of counts ----
// One work-group: 256 work-items add up pieces, then write them. one = 1: num has one number per row. mask: which outputs exist (1 p0 = first number, 2 p1 = second, 4 a2 = both, 8 a4 = all four)
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void ce_scan(const uint cnt, const uint slot, const int one, const int mask, GU num, __global uint4* restrict tot, OU p0, OU p1, OU2 a2, __global uint4* restrict a4) {
    __local ulong4 S[256]; __local uint4 M[256]; __local uint2 F[256]; const uint l = get_local_id(0), c = (cnt + 255) / 256, i0 = min(l * c, cnt), i1 = min(i0 + c, cnt); ulong4 s = 0; uint4 m = 0; uint2 bad = NONE;
    #define ROW4(i) (one ? (uint4)(num[i], 0, 0, 0) : ((__global const uint4*)num)[i])
    for (uint i = i0; i < i1; ++i) { const uint4 v = ROW4(i); if (v.x == NONE) { if (bad.x == NONE) bad = (uint2)(i, v.y); continue; } s += convert_ulong4(v); m = max(m, v); }
    S[l] = s; M[l] = m; F[l] = bad; barrier(CLK_LOCAL_MEM_FENCE); ulong4 o = 0; for (uint i = 0; i < l; ++i) o += S[i];
    uint4 w = convert_uint4(o); for (uint i = i0; i < i1; ++i) { if (mask & 1) p0[i] = w.x; if (mask & 2) p1[i] = w.y; if (mask & 4) a2[i] = w.xy; if (mask & 8) a4[i] = w; const uint4 v = ROW4(i); if (v.x != NONE) w += v; }
    if (l != 255) return; o += s; for (uint i = 0; i < 255; ++i) { m = max(m, M[i]); if (F[i].x < bad.x) bad = F[i]; }
    w = convert_uint4(o); if (mask & 1) p0[cnt] = w.x; if (mask & 2) p1[cnt] = w.y; if (mask & 4) a2[cnt] = w.xy; if (mask & 8) a4[cnt] = w; tot[3 * slot] = w; tot[3 * slot + 1] = m; tot[3 * slot + 2] = (uint4)(bad, any(o >= (ulong4)(NONE)) ? 1u : 0u, 0u);
}
// The same for the eight counts of rb_near; row, prow, wrow = the first three; terms = 1: also fp = H without the diagonal, gp = the fourth. tot[0], [1] = sums, [2], [3] = largest, [4] = (atoms found around one, 32 bits exceeded, 0, 0)
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void ce_scan8(const uint cnt, const int terms, GU nfar, __global const uint8* restrict num, __global uint4* restrict tot, __global uint8* restrict at, OU row, OU prow, OU wrow, OU fp, OU gp) {
    __local ulong8 S[256]; __local uint8 M[256]; __local uint F[256]; const uint l = get_local_id(0), c = (cnt + 255) / 256, i0 = min(l * c, cnt), i1 = min(i0 + c, cnt); ulong8 s = 0; uint8 m = 0; uint f = 0;
    for (uint i = i0; i < i1; ++i) { const uint8 v = num[i]; s += convert_ulong8(v); m = max(m, v); f = max(f, nfar[i]); }
    S[l] = s; M[l] = m; F[l] = f; barrier(CLK_LOCAL_MEM_FENCE); ulong8 o = 0; for (uint i = 0; i < l; ++i) o += S[i]; const uint last = l == 255; uint8 w = convert_uint8(o);
    for (uint i = i0; i < i1 + last; ++i) { at[i] = w; row[i] = w.s0; prow[i] = w.s1; wrow[i] = w.s2; if (terms) { fp[i] = w.s0 - i; gp[i] = w.s3; } if (i < i1) w += num[i]; }
    if (!last) return; o += s; for (uint i = 0; i < 255; ++i) { m = max(m, M[i]); f = max(f, F[i]); } tot[0] = w.lo; tot[1] = w.hi; tot[2] = m.lo; tot[3] = m.hi; tot[4] = (uint4)(f, any(o >= (ulong8)(NONE)) ? 1u : 0u, 0u, 0u);
}

// ---- atoms ----
// Atoms within far of atom t, sorted, at most `room` of them; num = how many there are (rb_far with cells)
WG32 void ce_far(const float far2, const uint room, __global const uint4* restrict gr, GU cs, __global const uint4* restrict xs, __global const uint4* restrict ac, OU num, OU cand, __local uint* V) {
    __local uint Q; const uint l = get_local_id(0), t = get_group_id(0); const uint4 n = gr[0], c = ac[t]; const float3 p = as_float3(xs[c.w].xyz); WIDE_BOX(a, b, c, c, gr[1].x); if (l == 0) Q = 0; barrier(CLK_LOCAL_MEM_FENCE);
    EACH(cs, a, b, r) { const uint4 q = xs[r]; const float3 d = as_float3(q.xyz) - p; if (dot(d, d) <= far2) { const uint k = atomic_inc(&Q); if (k < room) V[k] = q.w; } }
    barrier(CLK_LOCAL_MEM_FENCE); const uint m = min(Q, room); for (uint i = l; i < m; i += 32) { const uint v = V[i]; uint k = 0; for (uint j = 0; j < m; ++j) k += V[j] < v; cand[t * room + k] = v; } if (l == 0) num[t] = Q;
}

// ---- supports ----
// Which old blocks of H C become blocks of C (rule of rb_choose): keep[y] = old block of C, y + FROM_Y = block of the residual, or NONE. The old support is a part of the old row of H C, so its sorted row is all that has to be looked at.
// num = (atoms, largest distance of the home cell from the ends of the box along the three axes). Failures: 1 weight not finite, 2 an old block of C without block of H C, or no atom left
WG32 void ce_choose(const float leave, const float enter, GU xrow, GU2 xblk, GU yrow, GU2 yblk, __global const float* restrict wx, __global const float* restrict wy, GU hrow, GU home, __global const uint4* restrict ac, OU keep, __global uint4* restrict num, __global uint4* restrict box) {
    __local uint4 A[32], B[32]; __local uint4 N[32]; const uint l = get_local_id(0), g = get_group_id(0), x0 = xrow[g], x1 = xrow[g + 1], h0 = hrow[g], h1 = hrow[g + 1]; uint4 lo = NONE, hi = 0; uint4 s = 0;
    for (uint k = yrow[g] + l; k < yrow[g + 1]; k += 32) { const uint a = yblk[k].y, x = rb_find(xblk, x0, x1, a); const bool in = x < x1 && xblk[x].y == a; __global const float* w = in ? wx + 8 * (size_t)x : wy + 8 * (size_t)k; for (uint q = 0; q < 5; ++q) s.y |= NOT_FINITE(w[q]);
        bool on = w[4] > (in ? leave : enter); if (in) { ++s.z; for (uint h = h0; h < h1 && !on; ++h) on = home[h] == a; } keep[k] = on ? (in ? x : k | 0x80000000u) : NONE; if (on) { const uint4 c = ac[a]; ++s.x; lo = min(lo, c); hi = max(hi, c); } }
    A[l] = lo; B[l] = hi; N[l] = s; barrier(CLK_LOCAL_MEM_FENCE); if (l) return; for (uint i = 1; i < 32; ++i) { lo = min(lo, A[i]); hi = max(hi, B[i]); s.x += N[i].x; s.z += N[i].z; s.y |= N[i].y; }
    const uint4 h = ac[home[h0]], e = max(abs_diff(h, lo), abs_diff(h, hi)); num[g] = s.y ? (uint4)(NONE, 1, 0, 0) : s.z != x1 - x0 || s.x == 0 ? (uint4)(NONE, 2, 0, 0) : (uint4)(s.x, e.xyz); box[2 * g] = lo; box[2 * g + 1] = hi;
}
// The new rows of C, where every block comes from and the norms of its orbitals (rb_list, rb_from); keep[y] = new block of C or NONE afterwards
WG32 void ce_supports(GU yrow, GU2 yblk, __global const float8* restrict wx, __global const float8* restrict wy, GU at, OU keep, OU2 blk, OU from, __global float4* restrict cn) {
    __local uint N[32]; const uint l = get_local_id(0), g = get_group_id(0), k0 = yrow[g], k9 = yrow[g + 1], c = (k9 - k0 + 31) / 32, k1 = min(k0 + l * c, k9), k2 = min(k1 + c, k9); uint n = 0; for (uint k = k1; k < k2; ++k) n += keep[k] != NONE;
    N[l] = n; barrier(CLK_LOCAL_MEM_FENCE); uint o = at[g]; for (uint i = 0; i < l; ++i) o += N[i];
    for (uint k = k1; k < k2; ++k) { const uint f = keep[k]; if (f == NONE) continue; blk[o] = (uint2)(g, yblk[k].y); from[o] = f; cn[o] = f & 0x80000000u ? wy[k].lo : wx[f].lo; keep[k] = o++; }
}
// Blocks of C on atom t as (block, group): the groups that had a block of H C there and keep it. The old row is sorted by group and contains all of them
__kernel void ce_atoms(const uint cnt, const int fill, GU yrowa, GU2 ywork, GU keep, OU num, GU at, OU2 ablk) { ITEM(cnt); uint n = 0; const uint o = fill ? at[t] : 0; for (uint p = yrowa[t]; p < yrowa[t + 1]; ++p) { const uint2 e = ywork[p]; const uint k = keep[e.x]; if (k == NONE) continue; if (fill) ablk[o + n] = (uint2)(k, e.y); ++n; } if (!fill) num[t] = n; }
// Sizes of the neighbourhood of group g: (atoms in the widened box, groups with their home in the box widened by E too, columns of cells, 0)
__kernel void ce_query(const uint cnt, __global const uint4* restrict gr, GU cs, GU gs, __global const uint4* restrict box, __global const uint4* restrict tot, __global uint4* restrict num) {
    ITEM(cnt); const uint4 n = gr[0], lo = box[2 * t], hi = box[2 * t + 1], ext = (uint4)(tot[1].yzw, 0) + gr[1].y; WIDE_BOX(a, b, lo, hi, gr[1].y); WIDE_BOX(u, v, lo, hi, ext); uint4 s = (uint4)(0, 0, (b.x - a.x + 1) * (b.y - a.y + 1), 0);
    for (uint i = a.x; i <= b.x; ++i) for (uint j = a.y; j <= b.y; ++j) s.x += cs[CELL(n, i, j, b.z) + 1] - cs[CELL(n, i, j, a.z)];
    for (uint i = u.x; i <= v.x; ++i) for (uint j = u.y; j <= v.y; ++j) s.y += gs[CELL(n, i, j, v.z) + 1] - gs[CELL(n, i, j, u.z)]; num[t] = s;
}
// Local index: CO[column] = (first, last place of its atoms in the order of the cells, local index - place); LOCAL(i, c) = index of the atom with ac = c, or NONE outside the box
#define COLUMNS(a, b) const uint m1 = b.y - a.y + 1, nco = (b.x - a.x + 1) * m1; for (uint k = l; k < nco; k += 32) { const uint i = a.x + k / m1, j = a.y + k % m1; CO[k] = (uint4)(cs[CELL(n, i, j, a.z)], cs[CELL(n, i, j, b.z) + 1], 0, 0); } barrier(CLK_LOCAL_MEM_FENCE); \
    if (l == 0) { uint s = 0; for (uint k = 0; k < nco; ++k) { const uint4 c = CO[k]; CO[k].z = s - c.x; s += c.y - c.x; } BO = s; } barrier(CLK_LOCAL_MEM_FENCE); const uint nw = (BO + 31) / 32
#define LOCAL(i, c) uint i = NONE; { const uint4 c_ = c; if (c_.x >= a.x && c_.x <= b.x && c_.y >= a.y && c_.y <= b.y) { const uint4 u_ = CO[(c_.x - a.x) * m1 + c_.y - a.y]; if (c_.w >= u_.x && c_.w < u_.y) i = c_.w + u_.z; } }
// BM = bits of the atoms within reach of H of the support of g, RM = their number before each word, ML = these atoms (at most top of them)
#define NEAR_SUPPORT for (uint w = l; w < nw; w += 32) BM[w] = 0; barrier(CLK_LOCAL_MEM_FENCE); for (uint k = x0 + l; k < x1; k += 32) { const uint d = xblk[k].y; for (uint m = row[d]; m < row[d + 1]; ++m) { LOCAL(i, ac[col[m]]); if (i != NONE) atomic_or(BM + (i >> 5), 1u << (i & 31u)); else BAD = 1; } } \
    barrier(CLK_LOCAL_MEM_FENCE); if (l == 0) PREFIX(BM, RM, nw) barrier(CLK_LOCAL_MEM_FENCE); const uint nm = RM[nw]; if (nm <= top) EACH(cs, a, b, r) { const uint i = r + CO[(c0_ - a.x) * m1 + c1_ - a.y].z; if (BIT(BM[i >> 5], i)) ML[RANK(BM, RM, i)] = xs[r].w; } barrier(CLK_LOCAL_MEM_FENCE)

// Kept pairs (g, j >= g), the rule of rb_pairs: partners sorted at up[q[g].y]; num = (how many, atoms within reach, groups looked at, 0). Nothing is kept where top or part are too small: the host sees it in the second and third number. Failure 3: a neighbour outside the widened box
WG32 void ce_pairs(const float tol, const uint top, const uint part, __global const uint4* restrict gr, GU cs, GU gs, __global const uint4* restrict xs, GU gin, __global const uint4* restrict ac, __global const uint4* restrict box, __global const uint4* restrict tot, GU2 q, GU xrow, GU2 xblk, __global const float4* restrict cn, GU row, GU col, GU hmir, __global const float2* restrict nrm,
                   OU up, __global uint4* restrict num, __local uint4* CO, __local uint* BX, __local uint* BM, __local ushort* RX, __local ushort* RM, __local ushort* XP, __local uint* ML, __local float8* Y, __local uint* CL, __local uint* KL) {
    __local uint BO, BAD, NC, NK; const uint l = get_local_id(0), g = get_group_id(0), x0 = xrow[g], x1 = xrow[g + 1]; const uint4 n = gr[0], lo = box[2 * g], hi = box[2 * g + 1], ext = (uint4)(tot[1].yzw, 0) + gr[1].y; WIDE_BOX(a, b, lo, hi, gr[1].y); WIDE_BOX(u, v, lo, hi, ext); if (l == 0) BAD = NC = NK = 0; COLUMNS(a, b); NEAR_SUPPORT;
    for (uint w = l; w < nw; w += 32) BX[w] = 0; barrier(CLK_LOCAL_MEM_FENCE); for (uint k = x0 + l; k < x1; k += 32) { LOCAL(i, ac[xblk[k].y]); if (i != NONE) atomic_or(BX + (i >> 5), 1u << (i & 31u)); else BAD = 1; } barrier(CLK_LOCAL_MEM_FENCE); if (l == 0) PREFIX(BX, RX, nw) barrier(CLK_LOCAL_MEM_FENCE);
    for (uint k = x0 + l; k < x1; k += 32) { LOCAL(i, ac[xblk[k].y]); if (i != NONE) XP[RANK(BX, RX, i)] = k - x0; }
    EACH(gs, u, v, r) { const uint j = gin[r]; if (j < g) continue; const uint4 p = box[2 * j], e = box[2 * j + 1]; if (MEET(p, e, a, b)) { const uint k = atomic_inc(&NC); if (k < part) CL[k] = j; } }
    barrier(CLK_LOCAL_MEM_FENCE); const uint nc = NC; if (BAD || nm > top || nc > part) { if (l == 0) num[g] = BAD ? (uint4)(NONE, 3, 0, 0) : (uint4)(0, nm, nc, 0); return; }
    for (uint r = l; r < nm; r += 32) { const uint d = ML[r]; float4 s = 0.0f, h = 0.0f; for (uint m = row[d]; m < row[d + 1]; ++m) { LOCAL(i, ac[col[m]]); if (i == NONE || !BIT(BX[i >> 5], i)) continue; const float4 c = cn[x0 + XP[RANK(BX, RX, i)]]; const float2 z = nrm[hmir[m]]; s += c * z.x; h += c * (z.y / 10.0f); } Y[r] = (float8)(s, h); }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint r = l; r < nc; r += 32) { const uint j = CL[r]; bool on = j == g; if (!on) { float8 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint m = xrow[j]; m < xrow[j + 1]; ++m) { LOCAL(i, ac[xblk[m].y]); if (i == NONE || !BIT(BM[i >> 5], i)) continue; const float8 y = Y[RANK(BM, RM, i)]; const float4 c = cn[m]; a0 += y * c.x; a1 += y * c.y; a2 += y * c.z; a3 += y * c.w; }
            on = any(fmax(fmax(a0, a1), fmax(a2, a3)) > tol); }
        if (on) KL[atomic_inc(&NK)] = j; }
    barrier(CLK_LOCAL_MEM_FENCE); const uint nk = NK, o = q[g].y; for (uint i = l; i < nk; i += 32) { const uint j = KL[i]; uint k = 0; for (uint m = 0; m < nk; ++m) k += KL[m] < j; up[o + k] = j; } if (l == 0) num[g] = (uint4)(nk, nm, nc, 0);
}
// Partners j < g: groups that have g in their list of ce_pairs; written sorted behind the own list. Blocks of H C: atoms within reach where a partner has coefficients, sorted at yt[q[g].x]. num = (partners, atoms, terms of list H, partners again); more than top or part: nothing written, seen by the host as above. Failures: 3 as above, 4 the support is no part of the atoms of H C
WG32 void ce_close(const uint top, const uint part, __global const uint4* restrict gr, GU cs, GU gs, __global const uint4* restrict xs, GU gin, __global const uint4* restrict ac, __global const uint4* restrict box, __global const uint4* restrict tot, GU2 q, GU xrow, GU2 xblk, GU row, GU col, GU arow, GU2 ablk,
                   __global const uint4* restrict nup, OU up, OU yt, __global uint4* restrict num, __local uint4* CO, __local uint* BM, __local ushort* RM, __local uint* ML, __local uint* PL, __local uint* KL) {
    __local uint BO, BAD, NL, NY, H[32], J[32]; const uint l = get_local_id(0), g = get_group_id(0), x0 = xrow[g], x1 = xrow[g + 1], o = q[g].y, nk = nup[g].x; const uint4 n = gr[0], lo = box[2 * g], hi = box[2 * g + 1], ext = (uint4)(tot[1].yzw, 0) + gr[1].y; WIDE_BOX(a, b, lo, hi, gr[1].y); WIDE_BOX(u, v, lo, hi, ext); if (l == 0) BAD = NL = NY = 0; COLUMNS(a, b); NEAR_SUPPORT;
    EACH(gs, u, v, r) { const uint j = gin[r]; if (j >= g) continue; const uint4 p = box[2 * j], e = box[2 * j + 1]; if (!MEET(p, e, a, b)) continue; const uint f = q[j].y, m = nup[j].x == NONE ? 0 : nup[j].x; uint s = f, z = f + m; while (s < z) { const uint c = (s + z) >> 1; if (up[c] < g) s = c + 1; else z = c; } if (s < f + m && up[s] == g) { const uint k = atomic_inc(&NL); if (k < part) KL[k] = j; } }
    barrier(CLK_LOCAL_MEM_FENCE); const uint nl = NL, np = nl + nk; if (BAD || nk == NONE || nk == 0 || nm > top || np > part) { if (l == 0) num[g] = BAD || nk == NONE ? (uint4)(NONE, 3, 0, 0) : (uint4)(0, 0, 0, np); return; } // nk = 0: ce_pairs had no room
    for (uint i = l; i < nl; i += 32) { const uint j = KL[i]; uint k = 0; for (uint m = 0; m < nl; ++m) k += KL[m] < j; PL[k] = j; up[o + nk + k] = j; } for (uint i = l; i < nk; i += 32) PL[nl + i] = up[o + i];
    barrier(CLK_LOCAL_MEM_FENCE); // atoms of ML without partner leave BM
    for (uint r = l; r < nm; r += 32) { const uint d = ML[r]; bool on = false; for (uint p = arow[d]; p < arow[d + 1] && !on; ++p) { const uint j = ablk[p].y; uint s = 0, z = np; while (s < z) { const uint c = (s + z) >> 1; if (PL[c] < j) s = c + 1; else z = c; } on = s < np && PL[s] == j; }
        if (on) atomic_inc(&NY); else { LOCAL(i, ac[d]); atomic_and(BM + (i >> 5), ~(1u << (i & 31u))); ML[r] = NONE; } }
    barrier(CLK_LOCAL_MEM_FENCE); uint h = 0, in = 0; for (uint k = x0 + l; k < x1; k += 32) { const uint d = xblk[k].y; LOCAL(i, ac[d]); in += BIT(BM[i >> 5], i); for (uint m = row[d]; m < row[d + 1]; ++m) { LOCAL(e, ac[col[m]]); h += BIT(BM[e >> 5], e); } }
    for (uint r = l; r < nm; r += 32) { const uint d = ML[r]; if (d == NONE) continue; uint k = 0; for (uint m = 0; m < nm; ++m) k += ML[m] < d; yt[q[g].x + k] = d; }
    H[l] = h; J[l] = in; barrier(CLK_LOCAL_MEM_FENCE); if (l) return; for (uint i = 1; i < 32; ++i) { h += H[i]; in += J[i]; } num[g] = in == x1 - x0 ? (uint4)(np, NY, h, np) : (uint4)(NONE, 4, in, x1 - x0);
}
// Groups with a block of H C on atom t, sorted, as (block, group): their homes lie in the cells around t widened by m + E
WG32 void ce_ya(const int fill, __global const uint4* restrict gr, GU gs, GU gin, __global const uint4* restrict ac, __global const uint4* restrict box, __global const uint4* restrict tot, GU2 q, GU yrow, GU yt, OU num, GU at, OU2 ywork) {
    __local uint Q; __local uint2 V[SLOTS]; const uint l = get_local_id(0), t = get_group_id(0); const uint4 n = gr[0], c = ac[t], ext = (uint4)(tot[1].yzw, 0) + gr[1].y; WIDE_BOX(a, b, c, c, gr[1].y); WIDE_BOX(u, v, c, c, ext); if (l == 0) Q = 0; barrier(CLK_LOCAL_MEM_FENCE);
    EACH(gs, u, v, r) { const uint g = gin[r]; const uint4 p = box[2 * g], e = box[2 * g + 1]; if (!MEET(p, e, a, b)) continue; const uint f = q[g].x, y = yrow[g], m = yrow[g + 1] - y; uint s = 0, z = m; while (s < z) { const uint d = (s + z) >> 1; if (yt[f + d] < t) s = d + 1; else z = d; } if (s < m && yt[f + s] == t) { const uint k = atomic_inc(&Q); if (k < SLOTS) V[k] = (uint2)(y + s, g); } }
    barrier(CLK_LOCAL_MEM_FENCE); const uint m = Q; if (!fill) { if (l == 0) num[t] = m; return; } if (m > SLOTS) return; for (uint i = l; i < m; i += 32) { const uint2 e = V[i]; uint k = 0; for (uint j = 0; j < m; ++j) k += V[j].y < e.y; ywork[at[t] + k] = e; }
}
// Rows of pairs of groups and of H C out of the lists of ce_pairs and ce_close
WG32 void ce_rows(GU2 q, __global const uint4* restrict nup, GU up, GU yt, GU orow, GU yrow, OU2 oblk, OU2 yblk) {
    const uint l = get_local_id(0), g = get_group_id(0), o = orow[g], y = yrow[g], ny = yrow[g + 1] - y, no = orow[g + 1] - o, nk = nup[g].x, nl = no - nk; const uint2 s = q[g];
    for (uint i = l; i < no; i += 32) oblk[o + i] = (uint2)(g, i < nl ? up[s.y + nk + i] : up[s.y + i - nl]); for (uint i = l; i < ny; i += 32) yblk[y + i] = (uint2)(g, yt[s.x + i]);
}

// ---- lookup of the terms ----
// Bits and ranks as rb_rank makes them, but every row only from its first to its last word: number of words for C, H C and the pairs of groups
__kernel void ce_windows(const uint cnt, GU2 q, GU xrow, GU2 xblk, GU orow, GU yrow, __global const uint4* restrict nup, GU up, GU yt, __global uint4* restrict num) {
    ITEM(cnt); const uint2 s = q[t]; const uint nk = nup[t].x, no = orow[t + 1] - orow[t], ny = yrow[t + 1] - yrow[t]; if (no == 0 || ny == 0) { num[t] = 0; return; } // no room in ce_pairs or ce_close, made again
    const uint y0 = yt[s.x] >> 5, y1 = yt[s.x + ny - 1] >> 5, o0 = (no > nk ? up[s.y + nk] : up[s.y]) >> 5, o1 = up[s.y + nk - 1] >> 5; num[t] = (uint4)((xblk[xrow[t + 1] - 1].y >> 5) - (xblk[xrow[t]].y >> 5) + 1, y1 - y0 + 1, o1 - o0 + 1, 0);
}
// hd = (first word in o, first word of the row, words, first entry of the row); which = 0, 1, 2: C, H C, pairs
__kernel void ce_rank(const uint cnt, const uint which, __global const uint4* restrict at, GU ptr, GU2 blk, __global uint4* restrict hd, OU2 o) {
    ITEM(cnt); const uint2 b = which == 0 ? (uint2)(at[t].x, at[t + 1].x) : which == 1 ? (uint2)(at[t].y, at[t + 1].y) : (uint2)(at[t].z, at[t + 1].z); const uint k0 = ptr[t], k1 = ptr[t + 1], w0 = blk[k0].y >> 5; hd[t] = (uint4)(b.x, w0, b.y - b.x, k0);
    uint k = k0; for (uint w = b.x; w < b.y; ++w) { uint v = 0; const uint s = k - k0, c = w0 + w - b.x; while (k < k1 && blk[k].y >> 5 == c) v |= 1u << (blk[k++].y & 31u); o[w] = (uint2)(v, s); }
}
// rb_join with these tables
__kernel void ce_join(const uint cnt, const uint o0, const int fill, const int other, const int turned, __global const uint4* restrict out, GU2 blk, GU pa, GU ka, const uint sa, const uint oa, GU va, const uint ta, __global const uint4* restrict hd, GU2 q, GU vq, const int map, OU num, GU first, OU2 tm) {
    ITEM(cnt); uint2 ij = blk[out[t].x]; if (other) ij = ij.yx; uint2 h[4]; uint n = 0; const uint i1 = pa[ij.x + 1], w = fill ? first[o0 + t] : 0; uint4 d = turned ? (uint4)(0) : hd[ij.y];
    for (uint i = pa[ij.x]; i < i1; ++i) { const uint key = ka[sa * i + oa], c = turned ? ij.y : key; if (turned) d = hd[key]; const uint u = (c >> 5) - d.y; if (u >= d.z) continue; const uint2 b = q[d.x + u]; if (!BIT(b.x, c)) continue;
        if (fill) { const uint e = d.w + b.y + popcount(b.x & ((1u << (c & 31u)) - 1u)), p = w + n, z = p & 3u; h[z] = (uint2)(ta ? va[ta * i] : i, map ? vq[e] : e);
            if (z == 3) { if (n >= 3) ((__global uint8*)tm)[p >> 2] = (uint8)(h[0], h[1], h[2], h[3]); else for (uint k = 0; k <= n; ++k) tm[p - k] = h[3 - k]; } } ++n; }
    if (!fill) num[o0 + t] = n; else for (uint k = min((w + n) & 3u, n); k; --k) tm[w + n - k] = h[(w + n - k) & 3u];
}

// ---- outputs ----
// Counts in the order of the outputs: groups (pairs, pairs written once), atoms (blocks of C, of H C, atom pairs written once, 0), units of the residual; rules of rb_out_groups, rb_out_atoms, rb_units
__kernel void ce_out_groups(const uint cnt, GU gord, GU tg, GU orow, GU2 oblk, __global uint4* restrict num) { ITEM(cnt); const uint g = gord[t], c = tg[g]; uint n = 0; for (uint k = orow[g]; k < orow[g + 1]; ++k) { const uint h = oblk[k].y, d = tg[h]; n += c < d || (c == d && g <= h); } num[t] = (uint4)(orow[g + 1] - orow[g], n, 0, 0); }
__kernel void ce_out_atoms(const uint cnt, GU aord, GU ta, GU arow, GU yrowa, GU row, GU col, __global uint4* restrict num) { ITEM(cnt); const uint a = aord[t], c = ta[a]; uint n = 0; for (uint k = row[a]; k < row[a + 1]; ++k) { const uint b = col[k], e = ta[b]; n += c < e || (c == e && a <= b); } num[t] = (uint4)(arow[a + 1] - arow[a], yrowa[a + 1] - yrowa[a], n, 0); }
__kernel void ce_units(const uint cnt, GU cat, GU arow, GU2 ablk, OU num) {
    ITEM(cnt); uint p[4], e[4], n = 0; for (uint l = 0; l < 4; ++l) { const uint a = cat[4 * t + l]; p[l] = e[l] = 0; if (a != NONE) { p[l] = arow[a]; e[l] = arow[a + 1]; } }
    for (;;) { uint g = NONE; for (uint l = 0; l < 4; ++l) if (p[l] < e[l]) g = min(g, ablk[p[l]].y); if (g == NONE) break; ++n; for (uint l = 0; l < 4; ++l) if (p[l] < e[l] && ablk[p[l]].y == g) ++p[l]; } num[t] = n;
}
// First pass of rb_pack for the pieces of all lists in one launch: pc = (place of the first output in n, outputs, chunks per work-group, terms per chunk), cut0 = place of the first output of the residual, whose work-groups stay within one cluster of atoms
WG32 void ce_pack(__global const uint4* restrict pc, const uint cut0, GU n, GU2 unit, OU2 sum) {
    __local uint M[NPC]; __local ushort CH[NPC]; const uint l = get_local_id(0), t = get_group_id(0); const uint4 p = pc[t]; const bool cut = p.x >= cut0; const uint a = p.x - cut0;
    for (uint o = l; o < p.y; o += 32) { const uint m = n[p.x + o], kt = max(p.w, (m + p.z - 1) / p.z), ch = max((m + kt - 1) / kt, 1u); M[o] = m; CH[o] = ch | (cut && o > 0 && unit[a + o].x != unit[a + o - 1].x ? 0x8000u : 0u); } barrier(CLK_LOCAL_MEM_FENCE);
    if (l) return; uint w = 0, s = 0, used = 0; for (uint o = 0; o < p.y; ++o) { const uint c = CH[o], ch = c & 0x7FFFu; if (used > 0 && (used + ch > p.z || c != ch)) { ++w; used = 0; } used += ch; s += M[o]; } sum[t] = p.y ? (uint2)(w + 1, s) : (uint2)(0, 0);
}
