// Products over the atoms that two rows share (row g of C or X with row h of H C or S C), engine option `index` (lmo_index.rs): the four kernels of omm_terms.cl on the lists P and F with other ways to find the shared atoms. LABBOOK E80 (kernel lab), E81 (engine).
// Compiled behind omm_terms.cl, omm_rebuild.cl, omm_cells.cl and only if the option is not `terms`. Buffers, arguments and outputs are those of the ot_ kernels; what differs is `it` (what a lane does) and `tm` (the index data):
//   order : tm = terms as before;                         it = (first term of the lane, number | stride << 16)
//   masks : tm = per pair (x0, y0, products, start of the second mask), bits over the row of C, bits over the row of H C: the k-th set bits belong together (both rows are sorted by atom);   it = (place of the pair, lane | lanes << 16)
//   pairs : tm = per pair (x0, y0, products, 16-bit positions?), positions within the two rows, 8 + 8 bits, or 16 + 16 where a row has more than 256 entries;                                it = the same
//   table : tm = per row of H C (start of its words, first word, words, y0), then the words (32 atoms as bits, entries before them): every atom of the row of C is looked up;                it = (block of the pair, lane | lanes << 16)
// The lanes of a pair take turns: lane c has the products c, c + lanes, ..., so that neighbouring lanes load neighbouring blocks at the same time. One owner per output, inputs gathered, no atomics.
#define IX_UINT __global const uint* ix = (__global const uint*)tm; const uint2 r = it[get_global_id(0)]; const uint ch = r.y & 0xFFFFu, st = r.y >> 16
#define IX_ORDER(...) { const uint2 r = it[get_global_id(0)]; const uint st = r.y >> 16; for (uint k = r.x, m = r.y & 0xFFFFu; m; --m, k += st) { const uint2 t = tm[k]; __VA_ARGS__ } }
// r set bits further, starting in word w (of the mask at M) with the bits b left; the place in a word by halves
#define IX_LOW(b) (31 - clz((b) & (0u - (b))))
#define IX_SKIP(b, w, M, s) { uint r_ = s; for (;;) { const uint n_ = popcount(b); if (r_ < n_) break; r_ -= n_; b = ix[M + ++w]; } if (r_) { uint h_ = b, p_ = 0; for (uint z_ = 16; z_; z_ >>= 1) { const uint n_ = popcount(h_ & ((1u << z_) - 1)); if (r_ >= n_) { r_ -= n_; h_ >>= z_; p_ += z_; } } b &= 0xFFFFFFFFu << p_; } }
#define IX_MASKS(...) { IX_UINT; if (st) { const uint4 h = *(__global const uint4*)(ix + r.x); const uint A = r.x + 4, B = r.x + h.w; if (ch < h.z) { uint wa = 0, wb = 0, a_ = ix[A], b_ = ix[B]; IX_SKIP(a_, wa, A, ch) IX_SKIP(b_, wb, B, ch) \
    for (uint k = ch; ; ) { const uint2 t = h.xy + (uint2)(32 * wa + IX_LOW(a_), 32 * wb + IX_LOW(b_)); { __VA_ARGS__ } k += st; if (k >= h.z) break; IX_SKIP(a_, wa, A, st) IX_SKIP(b_, wb, B, st) } } } }
#define IX_PAIRS(...) { IX_UINT; if (st) { const uint4 h = *(__global const uint4*)(ix + r.x); const uint A = r.x + 4; for (uint k = ch; k < h.z; k += st) { uint2 t; if (h.w) { const uint v = ix[A + k]; t = (uint2)(v & 0xFFFFu, v >> 16); } else { const uint v = ((__global const ushort*)ix)[2 * A + k]; t = (uint2)(v & 0xFFu, v >> 8); } t += h.xy; __VA_ARGS__ } } }
// each lane looks for its next hit, then all lanes load and multiply together
#define IX_TABLE(...) { IX_UINT; if (st) { const uint2 gh = pblk[r.x]; const uint4 h = *(__global const uint4*)(ix + 4 * gh.y); const uint e = prow[gh.x + 1]; for (uint k = prow[gh.x] + ch; ; k += st) { uint p = NONE; \
    for (; k < e; k += st) { const uint a = pkey[k].y, w_ = (a >> 5) - h.y; if (w_ >= h.z) continue; const uint2 v = *(__global const uint2*)(ix + h.x + 2 * w_); if (BIT(v.x, a)) { p = v.y + popcount(v.x & ((1u << (a & 31u)) - 1u)); break; } } if (k >= e) break; const uint2 t = (uint2)(k, h.w + p); { __VA_ARGS__ } } } }
#define IX_NONE
#define IX_ROWS , __global const uint2* restrict pblk, __global const uint* restrict prow, __global const uint2* restrict pkey

#define IX_FAMILY(S, EACH, MORE) \
KERNEL void ix_project_##S(LISTS, GF C, GF SC, __global float* restrict R MORE) { SETUP(1); ZEROB(c); EACH(LOADB(x, C, t.x); LOADB(y, SC, t.y); ADDMUL_TN(c, x, y);) PART(c, 0, 1); \
    OWNER; SET0(c); GATHER(c, 0, 1); ONE_MINUS(c); MIRROR(c, d); if (o.x == o.y) { SYM(c, d); } STOREB(c, R, o.x); if (o.x != o.y) { STOREB(d, R, o.y); } } \
KERNEL void ix_project_a_##S(LISTS, GF C, GF HC, __global float* restrict A MORE) { SETUP(1); ZEROB(a); EACH(LOADB(x, C, t.x); LOADB(y, HC, t.y); ADDMUL_TN(a, x, y);) PART(a, 0, 1); \
    OWNER; SET0(a); GATHER(a, 0, 1); MIRROR(a, b); if (o.x == o.y) { SYM(a, b); } STOREB(a, A, o.x); if (o.x != o.y) { STOREB(b, A, o.y); } } \
KERNEL void ix_shift_##S(LISTS, __global const uint2* restrict xblk, GF C, GF SC, GF dv, __global float* restrict T MORE) { SETUP(1); ZEROB(c); EACH(LOADB(x, C, t.x); LOADB(y, SC, t.y); const float f = 0.5f * dv[xblk[t.x].y]; SCALE(x, f); ADDMUL_TN(c, x, y);) PART(c, 0, 1); \
    OWNER; SET0(c); GATHER(c, 0, 1); STOREB(c, T, o.x); } \
KERNEL void ix_contract_##S(LISTS, GF X, GF Y, __global float* restrict T MORE) { SETUP(1); ZEROB(c); EACH(LOADB(x, X, t.x); LOADB(y, Y, t.y); ADDMUL_TN(c, x, y);) PART(c, 0, 1); \
    OWNER; SET0(c); GATHER(c, 0, 1); STOREB(c, T, o.x); }
IX_FAMILY(order, IX_ORDER, IX_NONE)
IX_FAMILY(masks, IX_MASKS, IX_NONE)
IX_FAMILY(pairs, IX_PAIRS, IX_NONE)
IX_FAMILY(table, IX_TABLE, IX_ROWS)

// ---- making the index data ----
// Words of a pair of row g for `pairs`: head and one word per entry of the row of C, whole uint4
#define IX_ROOM(nx) (4 + (((nx) + 3) & ~3u))
__kernel void ix_bound(const uint cnt, GU orow, GU xrow, OU num) { ITEM(cnt); num[t] = (orow[t + 1] - orow[t]) * IX_ROOM(xrow[t + 1] - xrow[t]); }

// One work-item per pair, out = outputs of list F (all ordered pairs). num[o0 + t] = shared atoms; a pair that does not fit into its `room` words gets IX_FULL (host: error)
#define IX_FULL (1u << 21)
#define IX_MAKE const uint cnt, const uint o0, const uint room, __global const uint4* restrict out, GU2 oblk, GU orow, GU start, GU xrow, GU2 xblk, GU yrow, GU2 yblk, __global const uint4* restrict hd, GU2 q, GU od, GU pl, OU num, OU ix
#define IX_PAIR ITEM(cnt); const uint o = out[t].x; const uint2 gh = oblk[o]; const uint x0 = xrow[gh.x], nx = xrow[gh.x + 1] - x0, y0 = yrow[gh.y], ny = yrow[gh.y + 1] - y0
// DO(i, j) for the positions of every shared atom, ascending: both rows side by side, or every atom of the row of C in the lookup table of the row of H C (Hdy, Rky, Ody of ce_rank)
#define IX_MERGE(DO) { uint i = 0, j = 0; if (nx && ny) for (uint a = xblk[x0].y, b = yblk[y0].y; ; ) { if (a == b) { DO(i, j) } const bool p = a <= b, s = b <= a; if (p) { if (++i == nx) break; a = xblk[x0 + i].y; } if (s) { if (++j == ny) break; b = yblk[y0 + j].y; } } }
#define IX_LOOK(DO) { const uint4 d = hd[gh.y]; for (uint i = 0; i < nx; ++i) { const uint c = pl[xblk[x0 + i].y], u = (c >> 5) - d.y; if (u >= d.z) continue; const uint2 b = q[d.x + u]; if (!BIT(b.x, c)) continue; const uint j = od[d.w + b.y + popcount(b.x & ((1u << (c & 31u)) - 1u))] - y0; DO(i, j) } }
#define IX_SET(base, i, c, v) { const uint w_ = (i) >> 5; while (c < w_) { ix[base + c++] = v; v = 0; } v |= 1u << ((i) & 31u); }
#define IX_BITS(i, j) IX_SET(A, i, ca, va) IX_SET(B, j, cb, vb) ++m;
#define IX_MAKE_MASKS(NAME, WALK) __kernel void NAME(IX_MAKE) { IX_PAIR; const uint wa = (nx + 31) >> 5, wb = (ny + 31) >> 5, A = o * room + 4, B = A + wa; if (4 + wa + wb > room) { num[o0 + t] = IX_FULL; return; } \
    uint ca = 0, cb = 0, va = 0, vb = 0, m = 0; WALK(IX_BITS) while (ca < wa) { ix[A + ca++] = va; va = 0; } while (cb < wb) { ix[B + cb++] = vb; vb = 0; } *(__global uint4*)(ix + A - 4) = (uint4)(x0, y0, m, 4 + wa); num[o0 + t] = m; }
IX_MAKE_MASKS(ix_masks_merge, IX_MERGE) IX_MAKE_MASKS(ix_masks_look, IX_LOOK)
// 16 bytes at a time: single short numbers of 64 lanes at 64 places took much longer (E80)
#define IX_WORD(v) { const uint z_ = nw & 3u; const uint4 e_ = (uint4)(v); w4 = select(w4, e_, (uint4)(z_) == (uint4)(0, 1, 2, 3)); if ((++nw & 3u) == 0) *(__global uint4*)(ix + A + nw - 4) = w4; }
#define IX_LIST(i, j) { if (big) IX_WORD((i) | (j) << 16) else { const uint v_ = (i) | (j) << 8; if (m & 1u) IX_WORD(half_ | v_ << 16) else half_ = v_; } ++m; }
#define IX_MAKE_PAIRS(NAME, WALK) __kernel void NAME(IX_MAKE) { IX_PAIR; const uint A = start[gh.x] + (o - orow[gh.x]) * IX_ROOM(nx) + 4; const bool big = max(nx, ny) > 256; if (start[gh.x + 1] > room || max(nx, ny) > 0xFFFFu) { num[o0 + t] = IX_FULL; return; } \
    uint m = 0, nw = 0, half_ = 0; uint4 w4 = 0; WALK(IX_LIST) if (!big && (m & 1u)) IX_WORD(half_) if (nw & 3u) *(__global uint4*)(ix + A + (nw & ~3u)) = w4; *(__global uint4*)(ix + A - 4) = (uint4)(x0, y0, m, big); num[o0 + t] = m; }
IX_MAKE_PAIRS(ix_pairs_merge, IX_MERGE) IX_MAKE_PAIRS(ix_pairs_look, IX_LOOK)

// `table`: work per pair = length of the row of C;  words of the rows of H C;  heads and words
__kernel void ix_lengths(const uint cnt, const uint o0, __global const uint4* restrict out, GU2 oblk, GU xrow, OU num) { ITEM(cnt); const uint g = oblk[out[t].x].x; num[o0 + t] = xrow[g + 1] - xrow[g]; }
__kernel void ix_words(const uint cnt, GU ptr, GU2 blk, OU num) { ITEM(cnt); const uint a = ptr[t], e = ptr[t + 1]; num[t] = a == e ? 0 : (blk[e - 1].y >> 5) - (blk[a].y >> 5) + 1; }
WG32 void ix_table(const uint ng, GU ptr, GU2 blk, GU start, OU ix) {
    const uint l = get_local_id(0), t = get_group_id(0), k0 = ptr[t], k1 = ptr[t + 1], s = 4 * ng + 2 * start[t], nw = start[t + 1] - start[t], w0 = k0 < k1 ? blk[k0].y >> 5 : 0; if (l == 0) *(__global uint4*)(ix + 4 * t) = (uint4)(s, w0, nw, k0);
    for (uint i = l; i < nw; i += 32) { uint k = rb_find(blk, k0, k1, (w0 + i) << 5), b = 0; const uint p = k - k0; for (; k < k1; ++k) { const uint c = blk[k].y; if (c >> 5 != w0 + i) break; b |= 1u << (c & 31u); } *(__global uint2*)(ix + s + 2 * i) = (uint2)(b, b ? p : 0); }
}

// Division among work-groups out of the packing of ce_pack, as ce_fill, with what a lane does as the kernels above read it. kind 0 order, 1 masks, 2 pairs, 3 table; given = 1: `first` is there already (order only)
__kernel void ix_fill(const uint cnt, const int kind, const int given, const uint o0, const uint kt0, const uint s0, const uint room, GU n, GU2 pl, OU first, GU2 at, __global const uint4* restrict out, GU2 oblk, GU orow, GU xrow, GU start, OU wg, OU2 it, OU2 un) {
    ITEM(cnt); const uint2 b = at[s0 + t / NPC], p = pl[o0 + t]; const uint w = p.x >> 8, us = p.x & 255u, m = n[o0 + t], kt = max(kt0, (m + WF - 1) / WF), ch = max((m + kt - 1) / kt, 1u), g = b.x + w, c0 = g * WF, o = out[t].x; uint s = o; un[t] = (uint2)(us, ch);
    if (kind == 0) { if (given) s = first[o0 + t]; else { s = b.y + p.y; first[o0 + t] = s; } } else if (kind == 1) s = o * room; else if (kind == 2) { const uint i = oblk[o].x; s = start[i] + (o - orow[i]) * IX_ROOM(xrow[i + 1] - xrow[i]); }
    for (uint c = 0; c < ch; ++c) it[c0 + us + c] = kind == 0 ? (uint2)(s + c, (m + ch - 1 - c) / ch | ch << 16) : (uint2)(s, c | ch << 16);
    const bool last = t + 1 == cnt || (t + 1) % NPC == 0 || pl[o0 + t + 1].x >> 8 != w; /* two owners: single numbers, not halves of a uint2, which would be written as a whole */ if (us == 0) wg[2 * g] = t; if (last) { wg[2 * g + 1] = t + 1; for (uint c = us + ch; c < WF; ++c) it[c0 + c] = (uint2)(0, 0); }
}
