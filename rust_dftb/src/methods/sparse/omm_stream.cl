// Kernel lab (lmo_lab.rs, `lmo_bench lab=1`): projection P_gh = sum_a X_g[a]^T Y_h[a] WITHOUT term lists. Not used by the engine. Design: Bounding_Volumes_Design.md, section 8.
// Compiled behind omm_sparse.cl, omm_learned.cl and omm_terms.cl with aligned loads (macros LOADB, ADDMUL_TN, MIRROR, SYM, ONE_MINUS, KERNEL, PART come from there).
//
// Owner row x streamed row: the owner row o (keys ok, blocks OB, reindex table) stays in the cache, the other row s is read once from start to end; key -> position in the owner row through a small table. One owner per output, inputs gathered, no atomics.
//   pr[j]  = (owner row, streamed row, output block, its mirror block); outputs with the same owner are neighbours
//   hd[o]  = (start in th, 32 - log2(size), start in tb, first word); hd[o + 1].z ends the words
//   th     = open-addressing table of positions (0xFFFF: empty), hash = multiplication, linear probing;   tb = (32 atoms as bits, number of keys before them)
#define SARGS __global const uint4* restrict pr, __global const uint4* restrict hd, __global const ushort* restrict th, __global const uint2* restrict tb, __global const uint* restrict op, __global const uint* restrict ok, __global const uint* restrict sp, __global const uint* restrict sk, GF OB, GF SB, __global const uint* restrict nog, const uint one, const uint cnt, __global float* restrict T
#define HMUL 0x9E3779B1u
// position p of `key` in the owner row, or NONE. ROW(o) = what is needed once per output
#define ROW_HASH(o) const uint o0 = op[o]; const uint4 h4 = hd[o]; const uint hm = 0xFFFFFFFFu >> h4.y
#define FIND_HASH(p) { p = NONE; uint h_ = (key * HMUL) >> h4.y; for (;;) { const uint q_ = th[h4.x + h_]; if (q_ == 0xFFFFu) break; if (ok[o0 + q_] == key) { p = q_; break; } h_ = (h_ + 1) & hm; } }
#define ROW_BIN(o) const uint o0 = op[o], on_ = op[(o) + 1] - o0
#define FIND_BIN(p) { uint a_ = 0, b_ = on_; while (a_ < b_) { const uint c_ = (a_ + b_) >> 1; if (ok[o0 + c_] < key) a_ = c_ + 1; else b_ = c_; } p = (a_ < on_ && ok[o0 + a_] == key) ? a_ : NONE; }
#define ROW_BITS(o) const uint o0 = op[o]; const uint4 h4 = hd[o]; const uint hw = hd[(o) + 1].z - h4.z
#define FIND_BITS(p) { p = NONE; const uint w_ = (key >> 5) - h4.w; if (w_ < hw) { const uint2 e_ = tb[h4.z + w_]; const uint b_ = 1u << (key & 31u); if (e_.x & b_) p = e_.y + popcount(e_.x & (b_ - 1)); } }
// c += X^T Y; w = block of the owner, s = streamed block
#define OWNX(c, w, s) ADDMUL_TN(c, w, s)
#define OWNY(c, w, s) ADDMUL_TN(c, s, w)
// the stream k, k + st, ... < e.  ALL: every entry is loaded and multiplied, misses by 0;  HIT: blocks are loaded on a hit;  SEEK: each lane first looks for its next hit, then all lanes load and multiply together
#define ALL(F, M) for (; k < e; k += st) { const uint key = sk[k]; uint p; F(p); const float f_ = p != NONE ? 1.0f : 0.0f; LOADB(s, SB, k); LOADB(w, OB, o0 + (p != NONE ? p : 0)); SCALE(w, f_); M(c, w, s); }
#define HIT(F, M) for (; k < e; k += st) { const uint key = sk[k]; uint p; F(p); if (p != NONE) { LOADB(s, SB, k); LOADB(w, OB, o0 + p); M(c, w, s); } }
#define SEEK(F, M) for (;; k += st) { uint p = NONE; for (; k < e; k += st) { const uint key = sk[k]; F(p); if (p != NONE) break; } if (k >= e) break; LOADB(s, SB, k); LOADB(w, OB, o0 + p); M(c, w, s); }
#define FINISH(q) { if (one) { ONE_MINUS(c); } MIRROR(c, d); if (o.x == o.y) { SYM(c, d); } STOREB(c, T, o.x); if (o.x != o.y) { STOREB(d, T, o.y); } }

// One work-item per output
#define ITEM1(NAME, R, F, MODE, M) KERNEL void NAME(SARGS) { const uint j = get_global_id(0); if (j >= cnt) return; const uint4 q = pr[j]; R(q.x); uint k = sp[q.y]; const uint e = sp[q.y + 1], st = 1; ZEROB(c); MODE(F, M) const uint4 o = (uint4)(q.z, q.w, nog[q.x], 0); FINISH(q) }
// A fixed number L of lanes per output, 32 / L outputs per work-group: no table for the division of the work
#define FIXED(NAME, L, R, F, MODE, M) KERNEL void NAME(SARGS) { __local float4 Q[4 * WF]; const uint l = get_local_id(0), j = get_group_id(0) * (WF / L) + l / L; ZEROB(c); const uint4 q = pr[min(j, cnt - 1)]; \
    if (j < cnt) { R(q.x); uint k = sp[q.y] + l % L; const uint e = sp[q.y + 1], st = L; MODE(F, M) } PART(c, 0, 1); barrier(CLK_LOCAL_MEM_FENCE); if (l % L || j >= cnt) return; \
    SET0(c); for (uint i = l; i < l + L; ++i) { c0 += Q[4 * i]; c1 += Q[4 * i + 1]; c2 += Q[4 * i + 2]; c3 += Q[4 * i + 3]; } const uint4 o = (uint4)(q.z, q.w, nog[q.x], 0); FINISH(q) }
// Lanes by the length of the streamed row, whole outputs packed into work-groups (as the term lists are): wg[w] = (first, last output); ln[lane] = output - first | chunk << 8 | chunks << 16, 0 = idle; un[j] = first lane | lanes << 8
#define DIVISION __global const uint2* restrict wg, __global const uint* restrict ln, __global const uint* restrict un
#define PACKED(NAME, R, F, MODE, M) KERNEL void NAME(SARGS, DIVISION) { __local float4 Q[4 * WF]; const uint l = get_local_id(0), v = ln[get_global_id(0)], st = v >> 16; const uint2 g = wg[get_group_id(0)]; ZEROB(c); \
    if (st) { const uint4 q = pr[g.x + (v & 0xFFu)]; R(q.x); uint k = sp[q.y] + ((v >> 8) & 0xFFu); const uint e = sp[q.y + 1]; MODE(F, M) } PART(c, 0, 1); barrier(CLK_LOCAL_MEM_FENCE); const uint j = g.x + l; if (j >= g.y) return; \
    const uint u = un[j], i0 = u & 0xFFu, i1 = i0 + (u >> 8); SET0(c); for (uint i = i0; i < i1; ++i) { c0 += Q[4 * i]; c1 += Q[4 * i + 1]; c2 += Q[4 * i + 2]; c3 += Q[4 * i + 3]; } const uint4 q = pr[j]; const uint4 o = (uint4)(q.z, q.w, nog[q.x], 0); FINISH(q) }

// ---- tiles: MT neighbouring groups own one work-group, one union list of atoms, one table. OB = copy of their blocks, MT blocks side by side per atom of the union, zeros where a member has none. pr[j] = (tile, streamed row, 0, 0); uo[MT * j + m] = (block, mirror) of member m or NONE; mb[MT * tile + m] = its group ----
#define TARGS SARGS, DIVISION, __global const uint2* restrict uo, __global const uint* restrict mb
// MT lanes share one streamed block: the warp fetches it once, every lane keeps one partial sum. 32 / MT chunks per work-group
#define TBLOCKS(MT, F, M) if (k < e) for (;; k += st) { uint p = NONE; for (; k < e; k += st) { const uint key = sk[k]; F(p); if (p != NONE) break; } if (k >= e) break; LOADB(s, SB, k); LOADB(w, OB, (o0 + p) * MT + m); M(c, w, s); }
#define TILED(NAME, MT, R, F, M) KERNEL void NAME(TARGS) { __local float4 Q[4 * WF]; const uint l = get_local_id(0), m = l % MT, v = ln[get_group_id(0) * (WF / MT) + l / MT], st = v >> 16; const uint2 g = wg[get_group_id(0)]; ZEROB(c); \
    if (st) { const uint j = g.x + (v & 0xFFu); const uint4 q = pr[j]; R(q.x); uint k = sp[q.y] + ((v >> 8) & 0xFFu); const uint e = uo[MT * j + m].x == NONE ? k : sp[q.y + 1]; TBLOCKS(MT, F, M) } PART(c, 0, 1); barrier(CLK_LOCAL_MEM_FENCE); const uint j = g.x + l / MT; if (j >= g.y) return; \
    const uint2 b = uo[MT * j + m]; if (b.x == NONE) return; const uint u = un[j], i0 = u & 0xFFu, i1 = i0 + (u >> 8); SET0(c); for (uint i = i0; i < i1; ++i) { const uint z = 4 * (i * MT + m); c0 += Q[z]; c1 += Q[z + 1]; c2 += Q[z + 2]; c3 += Q[z + 3]; } \
    const uint4 o = (uint4)(b.x, b.y, nog[mb[MT * pr[j].x + m]], 0); FINISH(q) }
// every lane multiplies the streamed block with all MT members: MT partial sums per lane, MT times the local memory. The owner of output (j, m) is lane MT * (j - first) + m
#define WIDE(NAME, MT, R, F, M) KERNEL void NAME(TARGS) { __local float4 Q[4 * WF * MT]; const uint l = get_local_id(0), v = ln[get_global_id(0)], st = v >> 16; const uint2 g = wg[get_group_id(0)]; float4 a[4 * MT]; for (uint i = 0; i < 4 * MT; ++i) a[i] = 0.0f; \
    if (st) { const uint4 q = pr[g.x + (v & 0xFFu)]; R(q.x); uint k = sp[q.y] + ((v >> 8) & 0xFFu); const uint e = sp[q.y + 1]; \
        for (;; k += st) { uint p = NONE; for (; k < e; k += st) { const uint key = sk[k]; F(p); if (p != NONE) break; } if (k >= e) break; LOADB(s, SB, k); \
            __attribute__((opencl_unroll_hint(MT))) for (uint m = 0; m < MT; ++m) { LOADB(w, OB, (o0 + p) * MT + m); ZEROB(c); M(c, w, s); a[4 * m] += c0; a[4 * m + 1] += c1; a[4 * m + 2] += c2; a[4 * m + 3] += c3; } } } \
    __attribute__((opencl_unroll_hint(4 * MT))) for (uint i = 0; i < 4 * MT; ++i) Q[4 * MT * l + i] = a[i]; barrier(CLK_LOCAL_MEM_FENCE); const uint j = g.x + l / MT, m = l % MT; if (j >= g.y) return; \
    const uint2 b = uo[MT * j + m]; if (b.x == NONE) return; const uint u = un[j], i0 = u & 0xFFu, i1 = i0 + (u >> 8); ZEROB(c); for (uint i = i0; i < i1; ++i) { const uint z = 4 * (MT * i + m); c0 += Q[z]; c1 += Q[z + 1]; c2 += Q[z + 2]; c3 += Q[z + 3]; } \
    const uint4 o = (uint4)(b.x, b.y, nog[mb[MT * pr[j].x + m]], 0); FINISH(q) }

// ---- per pair, no table: V3 = list of the shared atoms with positions inside the two rows, V4 = one bit mask per row, k-th set bit of one <-> k-th set bit of the other (both rows are sorted by atom) ----
//   pr[j] = (group g, group h, output block, mirror block), xp and yp = first blocks of the rows of C and of H C or S C; at[j] = start of the pair in ix. Lanes and work-groups as in PACKED; a lane takes the products [k, k1) of its pair
#define PARGS __global const uint4* restrict pr, __global const uint* restrict at, __global const IXT* restrict ix, __global const uint* restrict xp, __global const uint* restrict yp, GF X, GF Y, __global const uint* restrict nog, const uint one, const uint cnt, __global float* restrict T, DIVISION
#define PAIRED(NAME, BODY) KERNEL void NAME(PARGS) { __local float4 Q[4 * WF]; const uint l = get_local_id(0), v = ln[get_global_id(0)], st = v >> 16; const uint2 g = wg[get_group_id(0)]; ZEROB(c); \
    if (st) { const uint j = g.x + (v & 0xFFu), ch = (v >> 8) & 0xFFu; const uint4 q = pr[j]; const uint x0 = xp[q.x], y0 = yp[q.y], nx = xp[q.x + 1] - x0, ny = yp[q.y + 1] - y0; BODY } PART(c, 0, 1); barrier(CLK_LOCAL_MEM_FENCE); const uint j = g.x + l; if (j >= g.y) return; \
    const uint u = un[j], i0 = u & 0xFFu, i1 = i0 + (u >> 8); SET0(c); for (uint i = i0; i < i1; ++i) { c0 += Q[4 * i]; c1 += Q[4 * i + 1]; c2 += Q[4 * i + 2]; c3 += Q[4 * i + 3]; } const uint4 q = pr[j]; const uint4 o = (uint4)(q.z, q.w, nog[q.x], 0); FINISH(q) }
#define RANGE(n) const uint len = ((n) + st - 1) / st, k0 = min(ch * len, (uint)(n)), k1 = min(k0 + len, (uint)(n))
#define PRODUCT(i, j) { LOADB(w, X, x0 + (i)); LOADB(s, Y, y0 + (j)); ADDMUL_TN(c, w, s); }
// V3. LOC8: one ushort per product (8 + 8 bits) if both rows have at most 256 entries, else two;  LOC16: always two
#define LOC16 { const uint a = at[j], n = (at[j + 1] - a) >> 1; RANGE(n); for (uint k = k0; k < k1; ++k) { const uint t0 = ix[a + 2 * k], t1 = ix[a + 2 * k + 1]; PRODUCT(t0, t1) } }
#define LOC8 if (max(nx, ny) > 256) LOC16 else { const uint a = at[j], n = at[j + 1] - a; RANGE(n); for (uint k = k0; k < k1; ++k) { const uint t = ix[a + k]; PRODUCT(t & 0xFFu, t >> 8) } }
// V4. ix[a] = number of products, then (nx + 31) / 32 words over row g, then (ny + 31) / 32 over row h. SKIP: r set bits further, starting in word w with the bits b left; the r-th set bit of a word by halves
#define LOWBIT(b) (31 - clz((b) & (0u - (b))))
#define SKIP(b, w, M, r) { uint r_ = r; for (;;) { const uint n_ = popcount(b); if (r_ < n_) break; r_ -= n_; b = ix[M + ++w]; } if (r_) { uint h_ = b, p_ = 0; for (uint z_ = 16; z_; z_ >>= 1) { const uint n_ = popcount(h_ & ((1u << z_) - 1)); if (r_ >= n_) { r_ -= n_; h_ >>= z_; p_ += z_; } } b &= 0xFFFFFFFFu << p_; } }
#define NEXT(b, w, M) while (!b) b = ix[M + ++w]
#define MASKS const uint A = at[j] + 1, B = A + ((nx + 31) >> 5), n = ix[at[j]]; uint wa = 0, wb = 0, a = ix[A], b = ix[B]
// a run of neighbouring products per lane, or every st-th product
#define MRUN MASKS; RANGE(n); if (k0 < k1) { SKIP(a, wa, A, k0) SKIP(b, wb, B, k0) for (uint k = k0; ; ) { NEXT(a, wa, A); NEXT(b, wb, B); PRODUCT(32 * wa + LOWBIT(a), 32 * wb + LOWBIT(b)) a &= a - 1; b &= b - 1; if (++k >= k1) break; } }
#define MSTEP MASKS; if (ch < n) { SKIP(a, wa, A, ch) SKIP(b, wb, B, ch) for (uint k = ch; ; ) { PRODUCT(32 * wa + LOWBIT(a), 32 * wb + LOWBIT(b)) k += st; if (k >= n) break; SKIP(a, wa, A, st) SKIP(b, wb, B, st) } }
// V3 with every st-th product per lane, as MSTEP: neighbouring blocks are loaded by neighbouring lanes at the same time
#define LSTEP { const uint a = at[j], big = max(nx, ny) > 256, n = (at[j + 1] - a) >> big; for (uint k = ch; k < n; k += st) { uint t0, t1; if (big) { t0 = ix[a + 2 * k]; t1 = ix[a + 2 * k + 1]; } else { const uint t = ix[a + k]; t0 = t & 0xFFu; t1 = t >> 8; } PRODUCT(t0, t1) } }
// The same two with the places the GPU builds (omm_build.cl): at[2 j], at[2 j + 1] = (start, products) for V3; every pair has at[0] words for V4, so nothing has to be looked up
#define LSTEPP { const uint a = at[2 * j], big = max(nx, ny) > 256, n = at[2 * j + 1]; for (uint k = ch; k < n; k += st) { uint t0, t1; if (big) { t0 = ix[a + 2 * k]; t1 = ix[a + 2 * k + 1]; } else { const uint t = ix[a + k]; t0 = t & 0xFFu; t1 = t >> 8; } PRODUCT(t0, t1) } }
#define MSTEPF const uint A = j * at[0] + 1, B = A + ((nx + 31) >> 5), n = ix[A - 1]; uint wa = 0, wb = 0, a = ix[A], b = ix[B]; if (ch < n) { SKIP(a, wa, A, ch) SKIP(b, wb, B, ch) for (uint k = ch; ; ) { PRODUCT(32 * wa + LOWBIT(a), 32 * wb + LOWBIT(b)) k += st; if (k >= n) break; SKIP(a, wa, A, st) SKIP(b, wb, B, st) } }
#define IXT ushort
PAIRED(st_loc8, LOC8) PAIRED(st_loc16, LOC16) PAIRED(st_loc8_step, LSTEP) PAIRED(st_loc8_built, LSTEPP)
#undef IXT
#define IXT uint
// control: the engine's terms (two block indices, 8 bytes), every st-th per lane
#define TSTEP { const uint a = at[j], n = at[j + 1] - a; for (uint k = ch; k < n; k += st) { const uint2 t = vload2(a + k, ix); LOADB(w, X, t.x); LOADB(s, Y, t.y); ADDMUL_TN(c, w, s); } }
PAIRED(st_term_step, TSTEP) PAIRED(st_mask_run, MRUN) PAIRED(st_mask_step, MSTEP) PAIRED(st_mask_built, MSTEPF)
#undef IXT

// names: st_<division>_<owner>_<table>_<stream>
#define BOTH(D, R, T_, S) D(R, T_, S, x, OWNX) D(R, T_, S, y, OWNY)
#define D_ITEM(t, F, S, a, M) ITEM1(st_item_##a##_##t##_##S, ROW_##F, FIND_##F, S, M)
#define D_PACK(t, F, S, a, M) PACKED(st_pack_##a##_##t##_##S, ROW_##F, FIND_##F, S, M)
#define D_FIX8(t, F, S, a, M) FIXED(st_fix8_##a##_##t##_##S, 8, ROW_##F, FIND_##F, S, M)
#define D_FIX16(t, F, S, a, M) FIXED(st_fix16_##a##_##t##_##S, 16, ROW_##F, FIND_##F, S, M)
#define D_FIX32(t, F, S, a, M) FIXED(st_fix32_##a##_##t##_##S, 32, ROW_##F, FIND_##F, S, M)
#define D_TILE2(t, F, S, a, M) TILED(st_tile2_##a##_##t##_##S, 2, ROW_##F, FIND_##F, M)
#define D_TILE4(t, F, S, a, M) TILED(st_tile4_##a##_##t##_##S, 4, ROW_##F, FIND_##F, M)
#define D_WIDE2(t, F, S, a, M) WIDE(st_wide2_##a##_##t##_##S, 2, ROW_##F, FIND_##F, M)
#define D_WIDE4(t, F, S, a, M) WIDE(st_wide4_##a##_##t##_##S, 4, ROW_##F, FIND_##F, M)

BOTH(D_PACK, hash, HASH, ALL) BOTH(D_PACK, hash, HASH, HIT) BOTH(D_PACK, hash, HASH, SEEK)
BOTH(D_PACK, bin, BIN, ALL) BOTH(D_PACK, bin, BIN, HIT) BOTH(D_PACK, bin, BIN, SEEK)
BOTH(D_PACK, bits, BITS, ALL) BOTH(D_PACK, bits, BITS, HIT) BOTH(D_PACK, bits, BITS, SEEK)
BOTH(D_ITEM, hash, HASH, SEEK) BOTH(D_FIX8, hash, HASH, SEEK) BOTH(D_FIX16, hash, HASH, SEEK) BOTH(D_FIX32, hash, HASH, SEEK)
BOTH(D_ITEM, bits, BITS, SEEK) BOTH(D_FIX8, bits, BITS, SEEK) BOTH(D_FIX8, bits, BITS, HIT) BOTH(D_FIX8, bits, BITS, ALL)
BOTH(D_TILE2, hash, HASH, SEEK) BOTH(D_TILE4, hash, HASH, SEEK) BOTH(D_WIDE2, hash, HASH, SEEK) BOTH(D_WIDE4, hash, HASH, SEEK)
BOTH(D_TILE2, bits, BITS, SEEK) BOTH(D_TILE4, bits, BITS, SEEK) BOTH(D_WIDE2, bits, BITS, SEEK) BOTH(D_WIDE4, bits, BITS, SEEK)
