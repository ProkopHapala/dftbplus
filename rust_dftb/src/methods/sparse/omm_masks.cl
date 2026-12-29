// Every other product of the electronic step without term lists: `support` = Spheres with `index` = Masks (lmo_masks.rs, LABBOOK E82). Compiled behind omm_index.cl, whose bits and macros it uses.
// Output t of a list joins row A and row B, both sorted by the same key (atom or group). Index data of output t at t * room words: (first entry of A, first entry of B, products, start of the second mask), bits over A, bits over B: the k-th set bits belong together.
//   K : A = pairs of g, B = pairs of h                 X, U : A = blocks of C on atom a (Ablk), B = pairs of g
//   D : A = blocks of C on atom a, B = blocks of H C on atom b (Ywork)     N : A = learned pairs of atom a, B = blocks of C of g
// The kernels that are only read differently (pushes, right-multiplications, density, network step) are made by lmo_masks.rs out of the text of omm_terms.cl and omm_net.cl: TERMS becomes one of MK_*, more arguments follow at the end.
// MK_LOOP is IX_MASKS with names that no kernel has (there a buffer called A or B would be hidden); AT = (left, right block) from the places s_ in the rows
#define MK_LOOP(AT, ...) { IX_UINT; if (st) { const uint4 hd_ = *(__global const uint4*)(ix + r.x); const uint ma_ = r.x + 4, mb_ = r.x + hd_.w; if (ch < hd_.z) { uint wa_ = 0, wb_ = 0, a_ = ix[ma_], b_ = ix[mb_]; IX_SKIP(a_, wa_, ma_, ch) IX_SKIP(b_, wb_, mb_, ch) \
    for (uint k_ = ch; ; ) { const uint2 s_ = hd_.xy + (uint2)(32 * wa_ + IX_LOW(a_), 32 * wb_ + IX_LOW(b_)); { const uint2 t = AT; __VA_ARGS__ } k_ += st; if (k_ >= hd_.z) break; IX_SKIP(a_, wa_, ma_, st) IX_SKIP(b_, wb_, mb_, st) } } } }
#define MK_SAME(...) MK_LOOP(s_, __VA_ARGS__)
#define MK_ATOM(...) MK_LOOP((uint2)(ablk[s_.x].x, s_.y), __VA_ARGS__)
#define MK_BOTH(...) MK_LOOP((uint2)(ablk[s_.x].x, ywork[s_.y].x), __VA_ARGS__)

// K = A + R A + A R, as nt_first_order. Right blocks are (h, k), not (k, h): A and R are symmetric, so the rows are read as they lie in memory
KERNEL void mk_first_order(LISTS, GF R, GF A, __global float* restrict K) {
    SETUP(1); ZEROB(c); MK_SAME(LOADB(r, R, t.x); LOADB(b, A, t.y); ADDMUL_NT(c, r, b); LOADB(a, A, t.x); LOADB(s, R, t.y); ADDMUL_NT(c, a, s);) PART(c, 0, 1);
    OWNER; SETB(c, A, o.x); GATHER(c, 0, 1); MIRROR(c, d); if (o.x == o.y) { SYM(c, d); } STOREB(c, K, o.x); if (o.x != o.y) { STOREB(d, K, o.y); }
}
// Residual, as ot_residual. Index data of a unit (four atoms, group g): (places of the first staged block of each atom), (first pair of g, start of the bits over the blocks of H C, products, 0), then for every word the numbers of the four atoms:
//   bits over the pairs (g, h) that atom has a block of h for, bits over its blocks of H C that g has a pair for. A chunk takes `q` neighbouring pairs of those that any of the four atoms has: rit = (place, first | q << 16)
#define MK_CHUNK 64 // most products of a chunk: 16 chunks, so at most 1024 pairs of a unit (tested where the masks are made)
#define MK_SKIP4(b, w, M, s) { uint r_ = s; for (;;) { const uint n_ = popcount(b); if (r_ < n_) break; r_ -= n_; b = ix[(M) + 4 * ++w]; } while (r_) { b &= b - 1u; --r_; } }
__kernel __attribute__((reqd_work_group_size(WR, 1, 1)))
void mk_residual(__global const uint4* restrict rwg, __global const uint* restrict rstage, __global const uint2* restrict rit, __global const uint* restrict ix, __global const uint2* restrict run, __global const uint4* restrict rout, GF HC, GF SC, GF R, GF K, __global float* restrict Res, __global const uint* restrict mir) {
    __local float4 XH[4 * NSR], XS[4 * NSR], Q[4 * WR]; const uint l = get_local_id(0), lane = (l >> 2) & 3u, i = l & 3u, wi = get_group_id(0); const uint4 g = rwg[wi]; const uint n4 = 4 * (g.w + 1);
    for (uint e = l; e < n4; e += 4 * WR) {
        uint j[4]; bool on[4]; for (uint n = 0; n < 4; ++n) { const uint f = e + n * WR; on[n] = f >= 4 && f < n4; j[n] = rstage[g.z + (on[n] ? (f >> 2) - 1 : 0)]; }
        const float4 v0 = COL(HC, j[0], i), v1 = COL(HC, j[1], i), v2 = COL(HC, j[2], i), v3 = COL(HC, j[3], i), w0 = COL(SC, j[0], i), w1 = COL(SC, j[1], i), w2 = COL(SC, j[2], i), w3 = COL(SC, j[3], i);
        if (on[0]) { XH[e] = v0; XS[e] = w0; } else if (e < 4) XH[e] = XS[e] = 0.0f;
        if (on[1]) { XH[e + WR] = v1; XS[e + WR] = w1; } if (on[2]) { XH[e + 2 * WR] = v2; XS[e + 2 * WR] = w2; } if (on[3]) { XH[e + 3 * WR] = v3; XS[e + 3 * WR] = w3; } }
    // the bits are read once per chunk, a quarter of its products by each of the four work-items of an atom, into the memory that the partial sums need only afterwards: V = block of R and K, Z = staged block of each atom (0 = zero block).
    // Every work-item for itself took 766 instead of 420 us at 3066 atoms: 16 times the same work
    __local uint* V = (__local uint*)Q; __local ushort* Z = (__local ushort*)(Q + MK_CHUNK * WR / 64); const uint c0_ = (l >> 4) * MK_CHUNK; ZEROB(c); const uint2 r = rit[(wi * WR + l) >> 4]; const uint nq = r.y >> 16, part = (nq + 3) >> 2, q0 = min(i * part, nq); uint q = min(part, nq - q0), at = c0_ + q0;
    if (q) { const uint base = ix[r.x + lane], o0 = ix[r.x + 4], O = r.x + 8, Y = r.x + ix[r.x + 5] + lane; uint w = 0, wy = 0, skip = (r.y & 0xFFFFu) + q0, pend = 0, un, own, yb = ix[Y];
        for (;;) { const uint4 v = *(__global const uint4*)(ix + O + 4 * w); un = v.x | v.y | v.z | v.w; own = lane == 0 ? v.x : lane == 1 ? v.y : lane == 2 ? v.z : v.w; const uint p = popcount(un); if (skip < p) break; skip -= p; pend += popcount(own); ++w; }
        while (skip) { un &= un - 1u; --skip; } pend += popcount(own & ((un & (0u - un)) - 1u));   // products of this atom before the chunk
        for (;;) { const uint bit = un & (0u - un);
            uint z = 0; if (own & bit) { MK_SKIP4(yb, wy, Y, pend) pend = 1; z = base + 32 * wy + IX_LOW(yb); } Z[4 * at + lane] = z; if (lane == 0) V[at] = mir[o0 + 32 * w + IX_LOW(un)]; ++at;
            if (--q == 0) break; un ^= bit; while (!un) { ++w; const uint4 v = *(__global const uint4*)(ix + O + 4 * w); un = v.x | v.y | v.z | v.w; own = lane == 0 ? v.x : lane == 1 ? v.y : lane == 2 ? v.z : v.w; } } }
    barrier(CLK_LOCAL_MEM_FENCE); for (uint k = c0_; k < c0_ + nq; ++k) { const uint s = 4 * Z[4 * k + lane] + i, m = V[k]; OUTER(c, XH[s], ROW(R, m, i)); OUTER(c, -XS[s], ROW(K, m, i)); } barrier(CLK_LOCAL_MEM_FENCE);
    PART(c, 0, 1); barrier(CLK_LOCAL_MEM_FENCE);
    const uint u = g.x + (l >> 4); if (u >= g.y) return; const uint4 o = rout[4 * u + lane]; if (o.x == NONE) return;
    const uint2 cr = run[u]; float4 v = ROW(HC, o.y, i); for (uint n = 4 * cr.x; n < 4 * (cr.x + cr.y); ++n) v += Q[4 * ((n & ~3u) * 4 + 4 * lane + (n & 3u)) + i];
    ((__global float4*)Res)[4 * (size_t)o.x + i] = v;
}

// ---- making the index data: one work-item per output, one pass, no atomics ----
// num[o0 + t] = products, or IX_FULL if the masks do not fit into `room` words. other = 1: the table names (row B, row A)
#define MK_ARGS const uint cnt, const uint o0, const uint room, const int other, __global const uint4* restrict out, GU2 blk, GU pa, GU ka, const uint sa, const uint oa, GU pb, GU kb, const uint sb, const uint ob, __global const uint4* restrict hd, GU2 q, GU od, GU pl, OU num, OU ix
#define MK_MERGE(DO) { uint i = 0, j = 0; while (i < nx && j < ny) { const uint a = ka[sa * (x0 + i) + oa], b = kb[sb * (y0 + j) + ob]; if (a == b) { DO(i, j) } i += a <= b; j += b <= a; } }
// row B in its lookup table (ce_rank)
#define MK_LOOK(DO) { const uint4 d = hd[gh.y]; for (uint i = 0; i < nx; ++i) { const uint c = pl[ka[sa * (x0 + i) + oa]], u = (c >> 5) - d.y; if (u >= d.z) continue; const uint2 b = q[d.x + u]; if (!BIT(b.x, c)) continue; const uint j = od[d.w + b.y + popcount(b.x & ((1u << (c & 31u)) - 1u))] - y0; DO(i, j) } }
#define MK_MAKE(NAME, WALK) __kernel void NAME(MK_ARGS) { ITEM(cnt); uint2 gh = blk[out[t].x]; if (other) gh = gh.yx; const uint x0 = pa[gh.x], nx = pa[gh.x + 1] - x0, y0 = pb[gh.y], ny = pb[gh.y + 1] - y0, wa = (nx + 31) >> 5, wb = (ny + 31) >> 5, A = t * room + 4, B = A + wa; if (4 + wa + wb > room) { num[o0 + t] = IX_FULL; return; } \
    uint ca = 0, cb = 0, va = 0, vb = 0, m = 0; WALK(IX_BITS) while (ca < wa) { ix[A + ca++] = va; va = 0; } while (cb < wb) { ix[B + cb++] = vb; vb = 0; } *(__global uint4*)(ix + A - 4) = (uint4)(x0, y0, m, 4 + wa); num[o0 + t] = m; }
MK_MAKE(mk_merge, MK_MERGE) MK_MAKE(mk_look, MK_LOOK)

// The same for the units of the residual; wo, wy = words of the two masks
#define MK_SET4(base, i, c, v) { const uint w_ = (i) >> 5; while (c < w_) { ix[(base) + 4 * c++] = v; v = 0; } v |= 1u << ((i) & 31u); }
#define MK_BITS4(i, j) MK_SET4(A + 4 * wo + l, i, cy, vy) MK_SET4(A + l, j, co, vo)
#define MK_RESIDUAL(NAME, WALK) __kernel void NAME(const uint cnt, const uint o0, const uint wo, const uint wy, GU2 unit, __global const uint4* restrict rout, GU cat, GU orow, GU2 oblk, GU yrowa, GU2 ywork, __global const uint4* restrict hd, GU2 q, GU od, GU pl, OU num, OU ix) { \
    ITEM(cnt); GU ka = (GU)ywork; GU kb = (GU)oblk; const uint sa = 2, oa = 1, sb = 2, ob = 1, room = 8 + 4 * (wo + wy), A = t * room + 8; const uint2 gh = unit[t]; const uint y0 = orow[gh.y], ny = orow[gh.y + 1] - y0; uint base = 1; if (((ny + 31) >> 5) > wo) { num[o0 + t] = IX_FULL; return; } \
    for (uint l = 0; l < 4; ++l) { const uint a = cat[4 * gh.x + l], x0 = a == NONE ? 0 : yrowa[a], all = a == NONE ? 0 : yrowa[a + 1] - x0, nx = rout[4 * t + l].x == NONE ? 0 : all; if (((all + 31) >> 5) > wy) { num[o0 + t] = IX_FULL; return; } \
        uint cy = 0, co = 0, vy = 0, vo = 0; if (nx) WALK(MK_BITS4) while (cy < wy) { ix[A + 4 * wo + l + 4 * cy++] = vy; vy = 0; } while (co < wo) { ix[A + l + 4 * co++] = vo; vo = 0; } ix[A - 8 + l] = base; base += all; } \
    uint m = 0; for (uint w = 0; w < wo; ++w) { const uint4 v = *(__global const uint4*)(ix + A + 4 * w); m += popcount(v.x | v.y | v.z | v.w); } *(__global uint4*)(ix + A - 4) = (uint4)(y0, 8 + 4 * wo, m, 0); num[o0 + t] = m <= MK_CHUNK * WR / 16 ? m : IX_FULL; }
MK_RESIDUAL(mk_residual_merge, MK_MERGE) MK_RESIDUAL(mk_residual_look, MK_LOOK)

// Division among work-groups out of the packing of ce_pack, as ce_fill. given = 1: `first` holds the places already (output with the index data of another list)
__kernel void mk_fill(const uint cnt, const int given, const uint o0, const uint kt0, const uint s0, const uint room, GU n, GU2 pl, OU first, GU2 at, OU wg, OU2 it, OU2 un) {
    ITEM(cnt); const uint2 b = at[s0 + t / NPC], p = pl[o0 + t]; const uint w = p.x >> 8, us = p.x & 255u, m = n[o0 + t], kt = max(kt0, (m + WF - 1) / WF), ch = max((m + kt - 1) / kt, 1u), g = b.x + w, c0 = g * WF; uint s = t * room; if (given) s = first[o0 + t]; else first[o0 + t] = s; un[t] = (uint2)(us, ch);
    for (uint c = 0; c < ch; ++c) it[c0 + us + c] = (uint2)(s, c | ch << 16);
    const bool last = t + 1 == cnt || (t + 1) % NPC == 0 || pl[o0 + t + 1].x >> 8 != w; if (us == 0) wg[2 * g] = t; if (last) { wg[2 * g + 1] = t + 1; for (uint c = us + ch; c < WF; ++c) it[c0 + c] = (uint2)(0, 0); }
}
__kernel void mk_fill_residual(const uint cnt, const uint o0, const uint cap, const uint kt0, const uint s0, const uint room, GU n, GU2 pl, GU rfirst, GU2 unit, GU2 at, OU wg, OU2 it, OU2 un) {
    ITEM(cnt); const uint2 b = at[s0 + t / NPC], p = pl[o0 + t]; const uint w = p.x >> 8, us = p.x & 255u, m = n[o0 + t], kt = max(kt0, (m + cap - 1) / cap), ch = max((m + kt - 1) / kt, 1u), g = b.x + w, c0 = g * cap; un[t] = (uint2)(us, ch);
    for (uint c = 0, r = 0; c < ch; ++c) { const uint q = min(kt, m - r); it[c0 + us + c] = (uint2)(t * room, r | q << 16); r += q; }
    const bool last = t + 1 == cnt || (t + 1) % NPC == 0 || pl[o0 + t + 1].x >> 8 != w; if (us == 0) { const uint q = unit[t].x; wg[4 * g] = t; wg[4 * g + 2] = rfirst[q]; wg[4 * g + 3] = rfirst[q + 1] - rfirst[q]; } if (last) { wg[4 * g + 1] = t + 1; for (uint c = us + ch; c < cap; ++c) it[c0 + c] = (uint2)(0, 0); }
}
