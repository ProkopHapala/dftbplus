// Kernel lab (lmo_lab_build.rs, `lmo_bench lab=1`): index data of the projection without term lists (omm_stream.cl), built on the GPU from what a rebuild has there anyway: sorted rows of C (X) and H C (Y), pairs of groups. Not used by the engine.
// Compiled behind omm_rebuild.cl and omm_cells.cl (GU, OU, WG32, ITEM, rb_find, ce_scan). One owner per output, gather only, no atomics. A count of NONE = no room; ce_scan passes it on in `tot`, the host reads that after the build.

// Atoms of the blocks without the groups: what the streamed side reads
__kernel void bd_keys(const uint cnt, GU2 blk, OU key) { ITEM(cnt); key[t] = blk[t].y; }

// ---- pairs with H C as owner ----
// pr = (h, g, block (g, h), its mirror) for all pairs written once, h in the order gord, g ascending; n = length of the row of C that is streamed. gst[t] = (pairs, pairs written once) of the groups before t, as the outputs of the engine: a pair (g, h) that is not written with owner g is written here, and the diagonal in both
WG32 void bd_turned(GU gord, GU tg, GU2 gst, GU orow, GU2 oblk, GU mir, GU xrow, __global uint4* restrict pr, OU n) {
    __local uint N[32]; const uint l = get_local_id(0), t = get_group_id(0), h = gord[t], c = tg[h], k0 = orow[h], k9 = orow[h + 1], q = (k9 - k0 + 31) / 32, k1 = min(k0 + l * q, k9), k2 = min(k1 + q, k9); uint m = 0;
    #define MINE(g) (tg[g] < c || (tg[g] == c && (g) <= h))
    for (uint k = k1; k < k2; ++k) { const uint g = oblk[k].y; m += MINE(g); } N[l] = m; barrier(CLK_LOCAL_MEM_FENCE); uint j = gst[t].x - gst[t].y + t; for (uint i = 0; i < l; ++i) j += N[i];
    for (uint k = k1; k < k2; ++k) { const uint g = oblk[k].y; if (!MINE(g)) continue; pr[j] = (uint4)(h, g, mir[k], k); n[j++] = xrow[g + 1] - xrow[g]; }
}

// ---- table of a row: 32 atoms per word and the number of entries before them, from the first to the last word of the row ----
__kernel void bd_words(const uint cnt, GU ptr, GU2 blk, OU num) { ITEM(cnt); const uint a = ptr[t], e = ptr[t + 1]; num[t] = a == e ? 0 : (blk[e - 1].y >> 5) - (blk[a].y >> 5) + 1; }
WG32 void bd_table(const uint cap, GU ptr, GU2 blk, GU at, __global uint4* restrict hd, OU2 tb) {
    const uint l = get_local_id(0), t = get_group_id(0), k0 = ptr[t], k1 = ptr[t + 1], w = at[t], nw = at[t + 1] - w, w0 = k0 < k1 ? blk[k0].y >> 5 : 0; if (l == 0) { hd[t] = (uint4)(0, 0, w, w0); if (t + 1 == get_num_groups(0)) hd[t + 1] = (uint4)(0, 0, w + nw, 0); } if (w + nw > cap) return;
    for (uint i = l; i < nw; i += 32) { uint k = rb_find(blk, k0, k1, (w0 + i) << 5), b = 0; const uint p = k - k0; for (; k < k1; ++k) { const uint c = blk[k].y; if (c >> 5 != w0 + i) break; b |= 1u << (c & 31u); } tb[w + i] = (uint2)(b, b ? p : 0); }
}

// ---- shared entries of the rows of C and H C of pair t: EMIT(i, j) for every one, ascending ----
#define PAIR const uint4 u = oup[t]; const uint2 gh = oblk[u.x]; const uint x0 = xrow[gh.x], nx = xrow[gh.x + 1] - x0, y0 = yrow[gh.y], ny = yrow[gh.y + 1] - y0
// both rows side by side
#define MERGE(EMIT) { uint i = 0, j = 0; if (nx && ny) for (uint a = xblk[x0].y, b = yblk[y0].y; ; ) { if (a == b) { EMIT(i, j) } const bool p = a <= b, q = b <= a; if (p) { if (++i == nx) break; a = xblk[x0 + i].y; } if (q) { if (++j == ny) break; b = yblk[y0 + j].y; } } }
// every entry of the row of C in the table of the row of H C
#define LOOK(EMIT) { const uint4 h4 = hd[gh.y]; const uint hw = hd[gh.y + 1].z - h4.z; for (uint i = 0; i < nx; ++i) { const uint a = xblk[x0 + i].y, w = (a >> 5) - h4.w; if (w >= hw) continue; const uint2 e = tb[h4.z + w]; if (!BIT(e.x, a)) continue; const uint j = e.y + popcount(e.x & ((1u << (a & 31u)) - 1u)); EMIT(i, j) } }
#define ROWS const uint cnt, __global const uint4* restrict oup, GU2 oblk, GU xrow, GU2 xblk, GU yrow, GU2 yblk, __global const uint4* restrict hd, GU2 tb
// V4: `room` words per pair: number of products, bits over the row of C, bits over the row of H C
#define SET(base, i, c, v) { const uint w_ = (i) >> 5; while (c < w_) { ix[base + c++] = v; v = 0; } v |= 1u << ((i) & 31u); }
#define BITS2(i, j) SET(A, i, ca, va) SET(B, j, cb, vb) ++m;
#define MASKS(NAME, WALK) __kernel void NAME(ROWS, const uint room, __global uint4* restrict pr, OU n, OU ix) { ITEM(cnt); PAIR; pr[t] = (uint4)(gh, u.x, u.y); const uint wa = (nx + 31) >> 5, wb = (ny + 31) >> 5, A = t * room + 1, B = A + wa; if (1 + wa + wb > room) { n[t] = NONE; return; } \
    uint ca = 0, cb = 0, va = 0, vb = 0, m = 0; WALK(BITS2) while (ca < wa) { ix[A + ca++] = va; va = 0; } while (cb < wb) { ix[B + cb++] = vb; vb = 0; } ix[A - 1] = m; n[t] = m; }
MASKS(bd_mask_merge, MERGE) MASKS(bd_mask_look, LOOK)
// V3: ushorts (position in the row of C | position in the row of H C << 8), or two ushorts per product where a row has more than 256 entries. Place of a pair: `bound` = 1: room for the whole row of C, start[g] = first place of the pairs of group g, jf[g] = its first pair; else start[t] out of the counts. at = (place, products)
__kernel void bd_bound(const uint cnt, GU gord, GU2 gst, GU xrow, OU num, OU jf) { ITEM(cnt); const uint g = gord[t], j = gst[t].y; jf[g] = j; num[g] = (gst[t + 1].y - j) * 2 * (xrow[g + 1] - xrow[g]); }
#define COUNT(i, j) ++m;
#define COUNTS(NAME, WALK) __kernel void NAME(ROWS, OU num) { ITEM(cnt); PAIR; uint m = 0; WALK(COUNT) num[t] = max(nx, ny) > 256 ? 2 * m : m; }
COUNTS(bd_count_merge, MERGE) COUNTS(bd_count_look, LOOK)
// written 16 bytes at a time where a pair fills them (ha, hb = the eight numbers at o & ~7), its two ends one by one: single numbers of 64 lanes at 64 places took much longer
#define HELD(k) (ushort)(((k) & 4u ? hb : ha) >> (16 * ((k) & 3u)))
#define PUT1(v) { const ulong v_ = (ulong)(v) << (16 * (o & 3u)); if (o & 4u) hb |= v_; else ha |= v_; if ((++o & 7u) == 0) { if (o - o0 >= 8) ((__global ulong2*)ix)[(o >> 3) - 1] = (ulong2)(ha, hb); else for (uint k = o0; k < o; ++k) ix[k] = HELD(k); ha = hb = 0; } }
#define PUT(i, j) { if (big) { PUT1(i) PUT1(j) } else PUT1((i) | (j) << 8) ++m; }
#define LISTS(NAME, WALK) __kernel void NAME(ROWS, const uint bound, const uint cap, GU start, GU jf, __global uint4* restrict pr, OU n, OU2 at, __global ushort* restrict ix) { ITEM(cnt); PAIR; pr[t] = (uint4)(gh, u.x, u.y); const bool big = max(nx, ny) > 256; const uint o0 = bound ? start[gh.x] + (t - jf[gh.x]) * 2 * nx : start[t]; \
    if ((bound ? o0 + 2 * nx : start[t + 1]) > cap) { n[t] = NONE; return; } uint o = o0, m = 0; ulong ha = 0, hb = 0; WALK(PUT) for (uint k = max(o & ~7u, o0); k < o; ++k) ix[k] = HELD(k); at[t] = (uint2)(o0, m); n[t] = m; }
LISTS(bd_list_merge, MERGE) LISTS(bd_list_look, LOOK)

// ---- division: outputs with n[t] entries in work-groups of 32 lanes, about kt entries per lane; every piece of NPC outputs begins a new work-group ----
//   pl = (work-group within the piece << 16 | output - first output of the work-group << 8 | first lane, lanes); num = work-groups of the piece
WG32 void bd_pack(const uint cnt, const uint kt, GU n, OU2 pl, OU num) {
    __local uint U[NPC]; __local uchar CH[NPC]; __local uint BAD; const uint l = get_local_id(0), t = get_group_id(0), o0 = t * NPC, no = min(cnt - o0, (uint)NPC); if (l == 0) BAD = 0; barrier(CLK_LOCAL_MEM_FENCE);
    for (uint o = l; o < no; o += 32) { const uint m = n[o0 + o]; if (m == NONE) { BAD = 1; CH[o] = 1; } else CH[o] = clamp((m + kt - 1) / kt, 1u, 32u); } barrier(CLK_LOCAL_MEM_FENCE);
    if (l == 0) { uint w = 0, used = 0, f = 0; for (uint o = 0; o < no; ++o) { const uint c = CH[o]; if (used + c > 32) { ++w; used = 0; f = o; } U[o] = w << 16 | (o - f) << 8 | used; used += c; } num[t] = BAD ? NONE : w + 1; }
    barrier(CLK_LOCAL_MEM_FENCE); for (uint o = l; o < no; o += 32) pl[o0 + o] = (uint2)(U[o], CH[o]);
}
// wg, ln, un as PACKED in omm_stream.cl reads them; cap = room for work-groups
__kernel void bd_fill(const uint cnt, const uint cap, GU2 pl, GU at, OU wg, OU ln, OU un) {
    ITEM(cnt); const uint2 p = pl[t]; const uint w = p.x >> 16, d = (p.x >> 8) & 0xFFu, us = p.x & 0xFFu, g = at[t / NPC] + w; if (g >= cap) return; un[t] = us | p.y << 8; for (uint c = 0; c < p.y; ++c) ln[32 * g + us + c] = d | c << 8 | p.y << 16;
    if (d == 0) wg[2 * g] = t; if (t + 1 == cnt || (t + 1) % NPC == 0 || pl[t + 1].x >> 16 != w) { wg[2 * g + 1] = t + 1; for (uint c = us + p.y; c < 32; ++c) ln[32 * g + c] = 0; }
}
