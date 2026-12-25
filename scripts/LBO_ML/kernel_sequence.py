#!/usr/bin/env python3
"""E43: cost of a kernel launch, time of every launch of one geometry (29 and 203 atoms), and accuracy of the first-order push. Run: python3 kernel_sequence.py"""
from lmo_cl import *
from step_size import path
import time
ctx,q=context()
# cost of launches: empty and tiny kernels, in-order queue
p=cl.Program(ctx,'__kernel void e(__global float*a){} __kernel void d(__global float*a){a[get_global_id(0)]+=1.0f;}').build(); b=cl.Buffer(ctx,cl.mem_flags.READ_WRITE,4*65536)
for kn,g in (('e',64),('d',64),('d',4096),('d',65536)):
    k=cl.Kernel(p,kn); k.set_args(b)
    for _ in range(20000): cl.enqueue_nd_range_kernel(q,k,(g,),(64,))
    q.finish(); t=time.perf_counter()
    for _ in range(5000): cl.enqueue_nd_range_kernel(q,k,(g,),(64,))
    te=time.perf_counter()-t; q.finish(); print(f'launch {kn} {g}: {(time.perf_counter()-t)/5000*1e6:.2f} us each (enqueue {te/5000*1e6:.2f})')
pq=cl.CommandQueue(ctx,properties=cl.command_queue_properties.PROFILING_ENABLE)
R={}
for name in ('guanine-cytosine','GC_stack7'):
    m=molecule(name); xs=path(m['x'],'smooth',.02,30); s=LMO(ctx,q,m,xs,push=(1.,0.)); s.pauli=3; t=time.time(); k=0
    while time.time()-t<1.5: s.restart(xs[0]); [ (s.move(x),s.estep(),s.eval_forces()) for x in xs[1:]]; q.finish()
    s.q=pq; T=[]
    s.restart(xs[0])
    for x in xs[1:]: s.prof=[]; s.move(x); a=len(s.prof); s.estep(); c=len(s.prof); s.eval_forces(); pq.finish(); T.append([(e.profile.end-e.profile.start)*1e-3 for _,e in s.prof]); L=[k for k,_ in s.prof]; ev=[e for _,e in s.prof]
    gap=sum(max(0,ev[i+1].profile.start-ev[i].profile.end) for i in range(len(ev)-1))*1e-3
    R[name]=(L,np.median(T,0),a,c,gap,(ev[-1].profile.end-ev[0].profile.start)*1e-3)
L,A,a,c,g1,w1=R['guanine-cytosine']; _,B,_,_,g2,w2=R['GC_stack7']
for i,k in enumerate(L):
    if i in (0,a,c): print('--',{0:'move',a:'electrons',c:'density, forces'}[i])
    print(f'{i:3d} {k:22s} {A[i]:7.1f} {B[i]:7.1f}')
for n,(L,A,a,c,g,w) in R.items(): print(n,'kernels %.0f us, idle gaps between kernels %.0f us, first to last %.0f us; kernels shorter than 10 us: %d of %d, together %.0f us'%(A.sum(),g,w,(A<10).sum(),len(A),A[A<10].sum()))
# first-order push
r=np.random.default_rng(0); n=60
for e in (.1,.03,.01,.003):
    X=r.normal(size=(n,n)); X=(X+X.T)/2; np.fill_diagonal(X,0); X*=e/abs(X).max(); O=np.eye(n)+X; out=[]
    for _ in range(3): R_=np.eye(n)-O; Q=np.eye(n)+R_/2; O=Q@O@Q; out.append('%.1e'%abs(O-np.eye(n)).max())
    print('largest overlap',e,'norm %.2f'%np.linalg.norm(X,2),'after 1, 2, 3 pushes',out)
