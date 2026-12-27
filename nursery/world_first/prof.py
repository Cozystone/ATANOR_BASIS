import time,sys,numpy as np,multiprocessing as mp
def f(x):
    import arm,mujoco; s,n=x; sh=arm.Shapes(s); W=[arm.Arm(sh,s*100+i) for i in range(6)]; t0=time.time(); 
    for k in range(n): W[k%6].next(); W[k%6].look(W[k%6].now)
    a=time.time()-t0; w=W[0]; t=time.time(); [mujoco.mj_step(w.m,w.d,33) for _ in range(100)]; p=time.time()-t; t=time.time()
    for _ in range(100): w.r.update_scene(w.d,'eye')
    u=time.time()-t; t=time.time(); [w.r.render() for _ in range(100)]; return n/a,p*10,u*10,(time.time()-t)*10
if __name__=='__main__':
    for n in (1,8,14,20):
        with mp.Pool(n) as p: R=np.array(p.map(f,[(i+1,400) for i in range(n)],chunksize=1)); print(n,'processes %.0f looks/s | physics %.2f scene %.2f paint %.2f ms'%(R[:,0].sum(),*R[:,1:].mean(0)),flush=True)
