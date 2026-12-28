import time,cProfile,pstats,numpy as np,mujoco,toddler as T,os
sh=T.Shapes(1,2); w=T.Toddler(sh,3); w.left=10**9
def run(n=240):
    t=time.time()
    for k in range(n): w.next(); w.look(w.now if w.now<5 else None)
    return (time.time()-t)/n*1e3
run(60); print('cores',os.cpu_count(),'ms a look %.2f'%run()); p=cProfile.Profile(); p.enable(); run(); p.disable(); pstats.Stats(p).sort_stats('tottime').print_stats(7)
m=w.m
for nm,f in (('few solver rounds',lambda:(setattr(m.opt,'iterations',12),setattr(m.opt,'ls_iterations',8))),('dense',lambda:setattr(m.opt,'jacobian',0)),('sparse',lambda:setattr(m.opt,'jacobian',1)),('implicitfast',lambda:setattr(m.opt,'integrator',3))): f(); print(nm,'%.2f'%run(),'constraints',w.d.nefc,'contacts',w.d.ncon)
t0=time.time(); [w.go() for _ in range(5)]; print('a new stay ms',(time.time()-t0)*200)
