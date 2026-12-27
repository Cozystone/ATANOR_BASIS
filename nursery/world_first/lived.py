"""the exam as life is: before the stay it has just spent 240 looks in another world with another body, and nothing is emptied between"""
import torch,numpy as np,torch.nn.functional as F
@torch.no_grad()
def on(m,X,last,dev='cuda'):
    was=m.training; m.eval(); ok=[]; hasm=hasattr(m,'lay')
    for b in range(0,len(X),50):
        o=X[b:b+50]; t=lambda f:torch.from_numpy(np.stack([f(x) for x in o])).to(dev); e,a,d=[t(lambda x:x[i]).transpose(0,1) for i in (0,1,2)]; d=d.long(); r=lambda z:torch.cat([z.roll(1,1),z[-last:]]); e,a,d=r(e),r(a),r(d)
        T=len(e); h=m.fresh(len(o),dev); mem=m.start(len(o),dev) if hasm else None; was_=None
        for s in range(0,T,80):
            E,A,D=e[s:s+80],a[s:s+80],d[s:s+80]
            with torch.autocast('cuda',torch.bfloat16): v,w=[torch.cat(z) for z in zip(*[m.sense(E[k:k+20],A[k:k+20],E[k-1] if k else was_) for k in range(0,len(E),20)])]; y,h=m.live(v,w,h,did=D); tr=m.lay(mem,y,v,D) if hasm else None
            was_=E[-1]
            if hasm: mem=m.keep(tr)
        x_,y_=[torch.tensor([z[i] for z in o],device=dev) for i in (3,4)]; f=[m.sense(t(lambda x:x[i])[None],A[-1:],E[-1])[0][0].float() for i in (5,6)]
        with torch.autocast('cuda',torch.bfloat16): q=[m.coming(m.about(y[-1],k,*([tr] if hasm else [])).float()) for k in (x_,y_)]
        p=[m.came(k-v[-1].float()) for k in f]; g=((q[0]-q[1])*(p[0]-p[1])).sum(1); ok.append((g>0).float())
    m.train(was); return float(torch.cat(ok).mean())
if __name__=='__main__':
    import sys,pickle; from change import ChRecalling; from cere import Cere; D='D:/ATANOR-experiments/world-first/out/'; X,Y=pickle.load(open(D+'bodies.pkl','rb')); torch.cuda.set_per_process_memory_fraction(.3)
    from grow import whose5
    for n,c in (('a3',ChRecalling),('t9',Cere)):
        m=c().cuda(); m.load_state_dict(torch.load(D+n+'.pt',weights_only=True),strict=False); print(n,'born anew %.3f'%whose5(m,X,240,change=True),'lived on, 240 looks into the new stay %.3f'%on(m,X,240),'lived worlds: anew %.3f on %.3f'%(whose5(m,Y,240,change=True),on(m,Y,240)),flush=True)
