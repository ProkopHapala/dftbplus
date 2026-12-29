// The sphere contract (LmoConfig::support = Spheres, lmo_spheres.rs, LABBOOK E82). Compiled behind omm_rebuild.cl and omm_cells.cl (GU, OU, WG32, ITEM, EACH, WIDE_BOX, PACK, rb_find, IS_LONG, SLOTS), only with support = Spheres.
// Every group of orbitals has a sphere: centre = mean of its home atoms, radius fixed at the start of the path. Everything here follows from positions; no coefficient, energy or residual is read.
//   atoms: inside the radius -> listed; a listed atom leaves only `more` beyond it;  pairs: two groups whose spheres (radius + more) come closer than `reach`
//   with a fragment limit an atom must also belong to a fragment of the group's home atoms (sp_own); the pairs do not know the limit
// One owner per output, gather only, no atomics: hits are counted by the 32 work-items first, their places follow from the sum over the items before, a second pass writes them.
//   ball[g] = (centre, radius);  org[0] = (corner of the grid along its three axes, width of a cell), org[1] = (which of x, y, z each axis is, cells from home from which a group is long);  tab[g * room + i] = atoms of group g, sorted
#define GD4 __global const double4* restrict
#define GU4 __global const uint4* restrict
// After pass 0: k = first place of work-item l, T = all hits
#define PLACES(N, T, k) { N[l] = k; barrier(CLK_LOCAL_MEM_FENCE); k = 0; for (uint i_ = 0; i_ < l; ++i_) k += N[i_]; if (l == 31) T = k + N[31]; barrier(CLK_LOCAL_MEM_FENCE); }
// Fragment limit (E84): mol[i] = fragment of atom i, fcol[frow[g] ..] = the few fragments of the home atoms of group g; an empty row = no limit
bool sp_own(GU mol, GU fcol, const uint f0, const uint f1, const uint i) { bool in = f0 == f1; for (uint f = f0; f < f1; ++f) in |= fcol[f] == mol[i]; return in; }

// Centres and radii. A home atom is never outside: the radius grows to the farthest one if need be
__kernel void sp_centres(const uint cnt, GU hrow, GU home, GD4 x, __global const double* restrict rad, __global double4* restrict ball) {
    ITEM(cnt); const uint h0 = hrow[t], h1 = hrow[t + 1]; double3 c = 0.0; for (uint h = h0; h < h1; ++h) c += x[home[h]].xyz; c /= (double)(h1 - h0);
    double r = 0.0; for (uint h = h0; h < h1; ++h) { const double3 d = x[home[h]].xyz - c; r = fmax(r, d.x * d.x + d.y * d.y + d.z * d.z); } ball[t] = (double4)(c, fmax(rad[t], sqrt(r) + 1e-3));
}
// Atoms of every sphere out of the cells it touches. num = (atoms, distance of the home cell from the ends of the box of the sphere), box = first and last cell of the sphere, nl = long group: as ce_choose. More atoms than `room`: only counted, the host sees it in num
// before E84: WG32 void sp_atoms(const float more, const uint room, GD4 org, GU4 gr, GU cs, GU4 xs, GD4 x, GD4 ball, GU xrow, GU2 xblk, GU hrow, GU home, GU4 ac, OU tab, __global uint4* restrict num, OU nl, __global uint4* restrict box, __local uint* V) {
WG32 void sp_atoms(const float more, const uint room, GD4 org, GU4 gr, GU cs, GU4 xs, GD4 x, GD4 ball, GU xrow, GU2 xblk, GU hrow, GU home, GU4 ac, OU tab, __global uint4* restrict num, OU nl, __global uint4* restrict box, __local uint* V, GU mol, GU frow, GU fcol) {
    const uint f0 = frow[get_group_id(0)], f1 = frow[get_group_id(0) + 1];
    __local uint N[32], T; const uint l = get_local_id(0), g = get_group_id(0), x0 = xrow[g], x1 = xrow[g + 1]; const uint4 n = gr[0]; const double4 s = ball[g], o = org[0]; const double p[3] = {s.x, s.y, s.z}; const uint3 ax = convert_uint3(org[1].xyz); const double3 q = (double3)(p[ax.x], p[ax.y], p[ax.z]) - o.xyz; const double R = s.w + more + 1e-3;
    const int4 top = convert_int4(n) - 1; uint4 a = convert_uint4(clamp(convert_int4_rtn((double4)(q - R, 0.0) / o.w), (int4)(0), top)), b = convert_uint4(clamp(convert_int4_rtn((double4)(q + R, 0.0) / o.w), (int4)(0), top)); a.w = b.w = 0;
    const float r1 = (float)s.w, r2 = r1 + more; uint k = 0;
    // before E84: for (uint pass = 0; pass < 2; ++pass) { EACH(cs, a, b, r) { const uint i = xs[r].w; const float3 d = convert_float3(x[i].xyz - s.xyz); const float u = dot(d, d); bool in = u <= r1 * r1; if (!in && u <= r2 * r2) { const uint m = rb_find(xblk, x0, x1, i); in = m < x1 && xblk[m].y == i; } if (in) { if (pass && k < room) V[k] = i; ++k; } } if (!pass) PLACES(N, T, k) }
    for (uint pass = 0; pass < 2; ++pass) { EACH(cs, a, b, r) { const uint i = xs[r].w; const float3 d = convert_float3(x[i].xyz - s.xyz); const float u = dot(d, d); bool in = u <= r1 * r1; if (!in && u <= r2 * r2) { const uint m = rb_find(xblk, x0, x1, i); in = m < x1 && xblk[m].y == i; } if (in && sp_own(mol, fcol, f0, f1, i)) { if (pass && k < room) V[k] = i; ++k; } } if (!pass) PLACES(N, T, k) }
    barrier(CLK_LOCAL_MEM_FENCE); const uint m = min(T, room); for (uint i = l; i < m; i += 32) { const uint v = V[i]; uint c = 0; for (uint j = 0; j < m; ++j) c += V[j] < v; tab[(size_t)g * room + c] = v; }
    if (l) return; const uint4 h = ac[home[hrow[g]]]; uint4 e = max(abs_diff(h, a), abs_diff(h, b)); const uint far = any(e.xyz > (uint3)((uint)org[1].w)); if (far) e = 0; num[g] = T ? (uint4)(T, e.xyz) : (uint4)(NONE, 2, 0, 0); nl[g] = far; a.w = far; box[2 * g] = a; box[2 * g + 1] = b;
}
// Rows of C: blocks, where their coefficients come from (old block, or FROM_Y + 0 = a block of zeros for a new atom), place of their atoms as in ce_supports
WG32 void sp_rows(const uint room, GU at, GU tab, GU xrow, GU2 xblk, GU4 ac, OU2 blk, OU from, OU2 xp) {
    const uint l = get_local_id(0), g = get_group_id(0), o = at[g], n = at[g + 1] - o, x0 = xrow[g], x1 = xrow[g + 1];
    for (uint i = l; i < n; i += 32) { const uint a = tab[(size_t)g * room + i], k = rb_find(xblk, x0, x1, a); const uint4 p = ac[a]; blk[o + i] = (uint2)(g, a); from[o + i] = k < x1 && xblk[k].y == a ? k : 0x80000000u; xp[o + i] = PACK(p); }
}
// Blocks of C on atom t as (block, group), sorted by group: the groups around whose list holds the atom
WG32 void sp_columns(const int fill, const float more, const uint room, GU4 gr, GU gs, GU gin, GU lg, GU4 ac, GU4 box, GU4 tot, GD4 x, GD4 ball, GU xrow, GU tab, OU num, GU at, OU2 ablk) {
    __local uint N[32], T; __local uint2 V[SLOTS]; const uint l = get_local_id(0), t = get_group_id(0); const uint4 n = gr[0], c = ac[t], ext = (uint4)(tot[1].yzw, 0); WIDE_BOX(u, v, c, c, ext); const double3 p = x[t].xyz; uint k = 0;
    #define TRY(g) { const double4 s = ball[g]; const float3 d = convert_float3(p - s.xyz); const float w = (float)s.w + more; if (dot(d, d) <= w * w) { const uint o = xrow[g], m = xrow[g + 1] - o; uint i = 0, z = m; while (i < z) { const uint e = (i + z) >> 1; if (tab[(size_t)g * room + e] < t) i = e + 1; else z = e; } if (i < m && tab[(size_t)g * room + i] == t) { if (pass && k < SLOTS) V[k] = (uint2)(o + i, g); ++k; } } }
    for (uint pass = 0; pass < 1 + (uint)fill; ++pass) { EACH(gs, u, v, r) { const uint g = gin[r]; if (!IS_LONG(g)) TRY(g) } for (uint r = l; r < tot[9].x; r += 32) { const uint g = lg[r]; TRY(g) } if (!pass) PLACES(N, T, k) }
    #undef TRY
    barrier(CLK_LOCAL_MEM_FENCE); const uint m = T; if (!fill) { if (l == 0) num[t] = m > SLOTS ? NONE : m; return; } for (uint i = l; i < m; i += 32) { const uint2 e = V[i]; uint c = 0; for (uint j = 0; j < m; ++j) c += V[j].y < e.y; ablk[at[t] + c] = e; }
}
// Pairs (g, j >= g) of groups whose spheres, radius + more each, come closer than `reach`: sorted at up[q[g].y]. num = (how many, 0, how many, 0) as ce_pairs
WG32 void sp_pairs(const float more, const float reach, const uint part, GU4 gr, GU gs, GU gin, GU lg, GU4 box, GU4 tot, GU2 q, GD4 ball, OU up, __global uint4* restrict num, __local uint* CL) {
    __local uint N[32], T; const uint l = get_local_id(0), g = get_group_id(0); const uint4 n = gr[0], lo = box[2 * g], hi = box[2 * g + 1], ext = (uint4)(tot[1].yzw, 0) + gr[1].y; WIDE_BOX(u, v, lo, hi, ext); const double4 s = ball[g]; const float w = (float)s.w + 2.0f * more + reach; uint k = 0;
    #define TRY(j) if (j >= g) { const double4 b = ball[j]; const float3 d = convert_float3(s.xyz - b.xyz); const float r = w + (float)b.w; if (j == g || dot(d, d) <= r * r) { if (pass && k < part) CL[k] = j; ++k; } }
    for (uint pass = 0; pass < 2; ++pass) { EACH(gs, u, v, r) { const uint j = gin[r]; if (!IS_LONG(j)) TRY(j) } for (uint r = l; r < tot[9].x; r += 32) { const uint j = lg[r]; TRY(j) } if (!pass) PLACES(N, T, k) }
    #undef TRY
    barrier(CLK_LOCAL_MEM_FENCE); const uint m = T; if (m <= part) for (uint i = l; i < m; i += 32) { const uint j = CL[i]; uint c = 0; for (uint e = 0; e < m; ++e) c += CL[e] < j; up[q[g].y + c] = j; } if (l == 0) num[g] = (uint4)(m <= part ? m : 0, 0, m, 0);
}
// Does a sphere lack an atom that lies deeper inside it than `deep`? All atoms of the cells that the sphere touched at the last rebuild, at the present positions x and at the expected ones (see sp_moved). The box reaches `more` beyond the radius, so an atom outside it would have come deep + more closer: that is tested by the largest moves of sp_moved. o[g] = 1 now + 2 at the expected geometry
// before E84: WG32 void sp_inside(const float deep, const float ahead, GU4 gr, GU cs, GU4 xs, __global const float4* restrict x, __global const float4* restrict xo, GD4 ball, GU hrow, GU home, GU4 box, GU xrow, GU2 xblk, OU o) {
WG32 void sp_inside(const float deep, const float ahead, GU4 gr, GU cs, GU4 xs, __global const float4* restrict x, __global const float4* restrict xo, GD4 ball, GU hrow, GU home, GU4 box, GU xrow, GU2 xblk, OU o, GU mol, GU frow, GU fcol) {
    const uint f0 = frow[get_group_id(0)], f1 = frow[get_group_id(0) + 1]; // atoms of other fragments are never missing
    __local uint F[32]; const uint l = get_local_id(0), g = get_group_id(0), x0 = xrow[g], x1 = xrow[g + 1], h0 = hrow[g], h1 = hrow[g + 1]; const uint4 n = gr[0], a = box[2 * g], b = box[2 * g + 1]; const float r = fmax((float)ball[g].w - deep, 0.0f);
    float3 c = 0.0f, e = 0.0f; const float3 z = x[home[h0]].xyz; for (uint h = h0; h < h1; ++h) { const float3 p = x[home[h]].xyz; c += p - z; e += p - xo[home[h]].xyz; } c = z + c / (float)(h1 - h0); e = c + ahead * e / (float)(h1 - h0); uint f = 0;
    // before E84: EACH(cs, a, b, q) { const uint i = xs[q].w; const float3 p = x[i].xyz, d = p - c, u = p + ahead * (p - xo[i].xyz) - e; const uint w = (dot(d, d) < r * r ? 1u : 0u) | (dot(u, u) < r * r ? 2u : 0u); if (w & ~f) { const uint k = rb_find(xblk, x0, x1, i); if (k >= x1 || xblk[k].y != i) f |= w; } }
    EACH(cs, a, b, q) { const uint i = xs[q].w; const float3 p = x[i].xyz, d = p - c, u = p + ahead * (p - xo[i].xyz) - e; const uint w = (dot(d, d) < r * r ? 1u : 0u) | (dot(u, u) < r * r ? 2u : 0u); if ((w & ~f) && sp_own(mol, fcol, f0, f1, i)) { const uint k = rb_find(xblk, x0, x1, i); if (k >= x1 || xblk[k].y != i) f |= w; } }
    F[l] = f; barrier(CLK_LOCAL_MEM_FENCE); if (l) return; for (uint i = 1; i < 32; ++i) f |= F[i]; o[g] = f;
}
// Trigger of the next rebuild, once per geometry: moves since the last rebuild (xd), f32 positions x; xo = positions of the geometry before; the next geometry is expected at x + ahead (x - xo).
// Atoms: the test of `Guard::complete` (watched pairs of rb_near). Out per work-group of 64: (largest move of an atom, the same at the expected geometry, of a centre, at the expected geometry, 1 if a pair is missing now, 1 if one will be, 0, 0)
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void sp_moved(const uint n, const uint ng, const float ahead, __global const float4* restrict x, __global const float4* restrict xo, GD4 xd, GU wrow, GU2 watch, __global const float* restrict slack, __global const double* restrict cuts, GU hrow, GU home, __global float8* restrict o) {
    __local float8 M[64]; const uint l = get_local_id(0), t = get_global_id(0); float8 m = 0.0f;
    if (t < n) { const float3 p = x[t].xyz, z = convert_float3(xd[t].xyz), e = p + ahead * (p - xo[t].xyz); const float u = distance(p, z), v = distance(e, z), far = 0.5f * (float)(cuts[2] + cuts[3]); m.s01 = (float2)(u, v); m.s4 = u >= far; m.s5 = v >= far;
        if (fmax(u, v) > 0.5f * slack[t]) for (uint k = wrow[t]; k < wrow[t + 1]; ++k) { const uint2 w = watch[k]; const float3 y = x[w.x].xyz; const float c = (float)cuts[w.y]; if (distance(p, y) < c) m.s4 = 1.0f; if (distance(e, y + ahead * (y - xo[w.x].xyz)) < c) m.s5 = 1.0f; } }
    if (t < ng) { float3 d = 0.0f, e = 0.0f; const uint h0 = hrow[t], h1 = hrow[t + 1]; for (uint h = h0; h < h1; ++h) { const uint i = home[h]; const float3 p = x[i].xyz; d += p - convert_float3(xd[i].xyz); e += p - xo[i].xyz; } const float f = 1.0f / (float)(h1 - h0); m.s2 = f * length(d); m.s3 = f * length(d + ahead * e); }
    M[l] = m; barrier(CLK_LOCAL_MEM_FENCE); if (l) return; for (uint i = 1; i < 64; ++i) m = fmax(m, M[i]); o[get_group_id(0)] = m;
}
