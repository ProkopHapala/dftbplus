// Replicas of one batch as molecules of ONE cluster: every atom gathers from all atoms of the other molecules. Appended to gpu_forces.cl
// (uses gamma_spline_pair). No cut-off, no neighbour list: the all-pairs loop reads one shared stream and runs at close to peak.

#define UJ 8 // partners loaded at once: hides the memory latency when there are few atoms
#define UNROLL __attribute__((opencl_unroll_hint(UJ)))

// xq = (x, y, z [Bohr], carried charge n - q0); p.x = output charge q - q0 (only used by the forces)
__kernel void couple_pack(__global const float* xb, __global const float* n, __global const float* q, __global const float* q0, __global float4* xq, __global float* p) {
    const int i = get_global_id(0);
    xq[i] = (float4)(vload3(i, xb), n[i] - q0[i]);
    p[i] = q[i] - q0[i];
}

// v_ext[i] = sum over atoms j of other molecules of gamma_ij (n - q0)_j
__kernel void couple_potential(const int na, const int nt, __global const float4* xq, __global const int* sp, __global const float* spl, const int ns, const int nk, const float dr, const float rmax /* gamma = 1/r beyond */, __global float* v) {
    const int i = get_global_id(0), m0 = i / na * na;
    if (i >= nt) return;
    const float4 a = xq[i];
    const int si = sp[i];
    const float rm2 = rmax * rmax;
    float s = 0.0f;
    for (int j0 = 0; j0 < nt; j0 += UJ) {
        float r2[UJ], w[UJ];
        UNROLL for (int k = 0; k < UJ; k++) { // xq is padded with zero charges to a multiple of UJ
            const float4 b = xq[j0 + k];
            const float3 d = a.xyz - b.xyz;
            const int other = (j0 + k < m0) | (j0 + k >= m0 + na);
            r2[k] = other ? dot(d, d) : 1e12f; w[k] = other ? b.w : 0.0f;
        }
        int near = 0;
        UNROLL for (int k = 0; k < UJ; k++) { const int c = r2[k] < rm2; near |= c; s += c ? 0.0f : w[k] * native_rsqrt(r2[k]); }
        if (near) for (int k = 0; k < UJ; k++) if (r2[k] < rm2) s += w[k] * gamma_spline_pair(spl, ns, nk, dr, rmax, si, sp[min(j0 + k, nt - 1)], sqrt(r2[k])).x;
    }
    v[i] = s;
}

// Force [Ha/A] on every atom from the other molecules, w = its half of the Lennard-Jones energy. The Coulomb energy sits in v_ext.
// Charge product as in force_gamma_deriv_batched: derivative of the shadow energy at fixed n.
__kernel void couple_force(const int na, const int nt, __global const float4* xq, __global const int* sp, __global const float* spl, const int ns, const int nk, const float dr, const float rmax /* gamma = 1/r beyond */,
                           __global const float* p, __global const float2* lj /* [ns*ns] 4 eps [Ha], sigma^2 [Bohr^2] */, __global float4* f) {
    const int i = get_global_id(0), m0 = i / na * na;
    if (i >= nt) return;
    const float4 a = xq[i];
    const float pi = p[i];
    const int si = sp[i];
    const float rm2 = rmax * rmax;
    float4 s = 0.0f;
    for (int j0 = 0; j0 < nt; j0 += UJ) {
        float4 d[UJ]; // direction, r^2
        float qq[UJ];
        float2 e[UJ];
        UNROLL for (int k = 0; k < UJ; k++) {
            const float4 b = xq[j0 + k];
            const int other = (j0 + k < m0) | (j0 + k >= m0 + na);
            d[k].xyz = a.xyz - b.xyz;
            d[k].w = other ? dot(d[k].xyz, d[k].xyz) : 1e12f;
            qq[k] = other ? pi * b.w + (p[j0 + k] - b.w) * a.w : 0.0f;
            e[k] = lj[si * ns + sp[min(j0 + k, nt - 1)]];
        }
        int near = 0;
        UNROLL for (int k = 0; k < UJ; k++) {
            const float ir = native_rsqrt(d[k].w), ir2 = ir * ir, x = e[k].y * ir2, x3 = x * x * x;
            const int c = d[k].w < rm2; near |= c;
            s.xyz += d[k].xyz * ((c ? 0.0f : qq[k] * ir2 * ir) + e[k].x * (12.0f * x3 * x3 - 6.0f * x3) * ir2);
            s.w += 0.5f * e[k].x * (x3 * x3 - x3);
        }
        if (near) for (int k = 0; k < UJ; k++) if (d[k].w < rm2) { const float r = sqrt(d[k].w); s.xyz -= d[k].xyz * (qq[k] * gamma_spline_pair(spl, ns, nk, dr, rmax, si, sp[min(j0 + k, nt - 1)], r).y / r); }
    }
    f[i] = (float4)(s.xyz * ANG2BOHR_F, s.w);
}
