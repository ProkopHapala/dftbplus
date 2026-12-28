#!/usr/bin/env python3
"""Per-kernel DEVICE time of one smooth geometry (single step, engine standard), from OpenCL profiling events: independent of the host language.
Reported separately: setup (not per geometry), sum of kernel times, device span first start - last end (adds idle gaps), host wall clock (adds Python), reading the forces. First line: cost of an empty kernel.
  python3 kernel_profile.py <system> ...      systems as in bench_two.py (stack7, ribbon6x24, test molecules). Run on an idle GPU."""
import sys, os, time
import numpy as np, pyopencl as cl, bench_two as B
ctx,q=B.context(); pq=cl.CommandQueue(ctx,properties=cl.command_queue_properties.PROFILING_ENABLE)
null=cl.Program(ctx,"__kernel void nul(__global float* a){ if(get_global_id(0)==0) a[0]+=1.0f; }").build().nul; buf=cl.Buffer(ctx,cl.mem_flags.READ_WRITE,64)
ev=[null(pq,(64,),(64,),buf) for _ in range(200)]; pq.finish(); d=[(e.profile.end-e.profile.start)*1e-3 for e in ev[50:]]; g=[(ev[i+1].profile.start-ev[i].profile.end)*1e-3 for i in range(50,199)]
print(f'null kernel: device time median {np.median(d):.1f} us, gap to next {np.median(g):.1f} us')
for name in sys.argv[1:]:
    t0=time.time(); m=B.system(name); xs=B.path(m['x'],'small',40); s=B.build(ctx,q,m,xs,'std:one'); t1=time.time()
    s.restart(xs[0]); [s.geo(x) for x in xs[1:8]]; q.finish(); w=[]
    for x in xs[8:]: q.finish(); t=time.perf_counter(); s.geo(x); q.finish(); a=time.perf_counter(); s.F(); w.append(((a-t)*1e3,(time.perf_counter()-t)*1e3))
    s.q=pq; s.restart(xs[0]); [s.geo(x) for x in xs[1:8]]; R={}; span=[]; tot=[]; order=None
    for x in xs[8:28]:
        s.prof=[]; s.geo(x); pq.finish(); P=[(k,e.profile.start,e.profile.end) for k,e in s.prof]; span.append((max(p[2] for p in P)-min(p[1] for p in P))*1e-6); tot.append(sum(p[2]-p[1] for p in P)*1e-6)
        c={}
        for k,a,b in P: c.setdefault(k,[]).append((b-a)*1e-3)
        for k,v in c.items(): R.setdefault(k,[]).append((len(v),sum(v)))
        order=[p[0] for p in P]
    s.prof=None; s.q=q; w=np.array(w)
    print(f'\n### {name}: {s.N} atoms, groups {s.G}, C blocks nx {s.nx}, group pairs no {s.no}, H blocks nb {s.nb}; setup {t1-t0:.1f} s (not per geometry)')
    print(f'per geometry: kernels sum {np.median(tot):.3f} ms | device span first start-last end {np.median(span):.3f} ms | host wall to finish {np.median(w[:,0]):.3f} ms | + read forces {np.median(w[:,1]):.3f} ms | {len(order)} launches')
    for k,v in sorted(R.items(),key=lambda kv:-np.median([x[1] for x in kv[1]])): n=int(np.median([x[0] for x in v])); u=np.median([x[1] for x in v]); print(f'   {k:22s} x{n}  {u:8.1f} us  {100*u/1e3/np.median(tot):5.1f} %   {u/n:7.1f} us each')
    print('   sequence:',' '.join(order))
    s=None
