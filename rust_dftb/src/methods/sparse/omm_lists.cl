// Term lists of omm_terms.cl built on the GPU when the supports change (rust_dftb/src/methods/sparse/lmo_engine.rs, set_terms; host version and layout: lmo_lists.rs). Compiled after omm_sparse.cl (NONE, ITEM).
// Every list is a join of two sorted rows: output o = out[t].x has the row numbers (i, j) = blk[o]; its terms are the common keys of row i of A and row j of B, a term = (value in A, value in B).
// Two passes over the same code: fill = 0 counts the terms, the host packs the counts into work-groups, fill = 1 writes the terms at their place. One work-item per output, no atomics.
//   row of A: entries pa[i] .. pa[i + 1], key ka[sa * k + oa], value va[ta * k], or k itself if ta = 0;  the same for B;  swap = 1: term = (value in B, value in A)
__kernel void tl_join(const uint cnt, const uint o0, const int fill, const int swap, __global const uint4* restrict out, __global const uint2* restrict blk,
                      __global const uint* restrict pa, __global const uint* restrict ka, const uint sa, const uint oa, __global const uint* restrict va, const uint ta,
                      __global const uint* restrict pb, __global const uint* restrict kb, const uint sb, const uint ob, __global const uint* restrict vb, const uint tb,
                      __global uint* restrict num, __global const uint* restrict first, __global uint2* restrict tm) {
    ITEM(cnt); const uint2 ij = blk[out[t].x]; uint i = pa[ij.x], j = pb[ij.y], n = 0; const uint i1 = pa[ij.x + 1], j1 = pb[ij.y + 1], w = fill ? first[o0 + t] : 0;
    while (i < i1 && j < j1) { const uint x = ka[sa * i + oa], y = kb[sb * j + ob];
        if (x == y) { if (fill) { const uint l = ta ? va[ta * i] : i, r = tb ? vb[tb * j] : j; tm[w + n] = swap ? (uint2)(r, l) : (uint2)(l, r); } ++n; }
        i += x <= y; j += y <= x; }
    if (!fill) num[o0 + t] = n;
}
// List of ot_residual. Unit t = (cluster, group g): streamed blocks = pairs (g, h) for which h has a Y block on one of the four atoms cat[4 * cluster ..] whose output exists; slot = 1 + place among all Y blocks of the four atoms
__kernel void tl_residual(const uint cnt, const uint o0, const int fill, __global const uint2* restrict unit, __global const uint4* restrict rout, __global const uint* restrict cat, __global const uint* restrict orow, __global const uint2* restrict oblk, __global const uint* restrict mir,
                          __global const uint* restrict yrowa, __global const uint2* restrict ywork, __global uint* restrict num, __global const uint* restrict first, __global uint4* restrict rct) {
    ITEM(cnt); const uint2 u = unit[t]; uint p[4], e[4], b[4], c = 1, n = 0; const uint w = fill ? first[o0 + t] : 0;
    for (uint l = 0; l < 4; ++l) { const uint a = cat[4 * u.x + l]; p[l] = e[l] = b[l] = 0; if (a == NONE) continue; p[l] = yrowa[a]; b[l] = c; c += yrowa[a + 1] - p[l]; if (rout[4 * t + l].x != NONE) e[l] = yrowa[a + 1]; }
    uint q[4] = {p[0], p[1], p[2], p[3]};
    for (uint k = orow[u.y]; k < orow[u.y + 1]; ++k) { const uint h = oblk[k].y; uint s[4], any = 0;
        for (uint l = 0; l < 4; ++l) { while (q[l] < e[l] && ywork[q[l]].y < h) ++q[l]; s[l] = q[l] < e[l] && ywork[q[l]].y == h ? b[l] + q[l] - p[l] : 0; any |= s[l]; }
        if (!any) continue; if (fill) rct[w + n] = (uint4)(mir[k], s[0] | s[1] << 16, s[2] | s[3] << 16, 0); ++n; }
    if (!fill) num[o0 + t] = n;
}
// Places for ot_rows: item = 32 * job + lane
__kernel void tl_slots(const uint cnt, __global const uint4* restrict job, __global const uint2* restrict ywork, __global const uint* restrict row, __global const uint* restrict col, __global const uint* restrict arow, __global const uint2* restrict ablk, __global ushort* restrict slot) {
    ITEM(cnt); const uint4 jb = job[t >> 5]; const uint lane = t & 31u, q = jb.y + lane; const uint k0 = row[jb.x], nk = row[jb.x + 1] - k0; const uint g = q < jb.z ? ywork[q].y : NONE;
    for (uint k = 0; k < nk; ++k) { const uint a0 = arow[col[k0 + k]], a1 = arow[col[k0 + k] + 1]; uint lo = a0, hi = a1; while (lo < hi) { const uint m = (lo + hi) >> 1; if (ablk[m].y < g) lo = m + 1; else hi = m; }
        slot[32 * (size_t)(jb.w + k) + lane] = lo < a1 && ablk[lo].y == g ? (ushort)(lo - a0) : (ushort)0xFFFF; }
}
