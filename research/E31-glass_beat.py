import numpy as np, time
r=np.random.default_rng(0); H=176; X=24+8+2+8+8+1; P,Q=24,12; f=lambda *s: (r.standard_normal(s)*.1).astype(np.float32); sg=lambda x:1/(1+np.exp(-x))
Wx,Wh=f(3*H,X),f(3*H,H); act1,act2,val=f(128,H),f(8,128),f(1,H); see,where,ctx,thing=f(128,8),f(3,128),f(128,H+8),f(2,128); look,pre,post,gate,read=f(P,8),f(P,H+X),f(Q,H),f(2,H),f(128,Q)
n=sum(a.size for a in (Wx,Wh,Wh,act1,act2,val,see,where,ctx,thing,look,pre,post,gate,read))-Wh.size
def beat(L,rest,h,S):
    x=np.concatenate([L.ravel(),rest]); a=Wx@x; b=Wh@h; z=sg(a[:H]+b[:H]); q=sg(a[H:2*H]+b[H:2*H]); c=np.tanh(a[2*H:]+q*b[2*H:]); h=(1-z)*c+z*h
    p=np.tanh(pre@np.concatenate([h,x]))/P**.5; g=sg(gate@h); S=S*g[1]+np.outer(np.tanh(post@h)*g[0]*2,p); e=(S@(look@L.T)).T
    o=np.tanh(L@see.T+where+ctx@np.concatenate([h,x[24:32]])+e@read.T)@thing.T; return act2@np.tanh(act1@h), val@h, o, h, S
h=np.zeros(H,np.float32); S=np.zeros((Q,P),np.float32); T=[]
for i in range(3000):
    L=r.standard_normal((3,8)).astype(np.float32); R=r.standard_normal(X-24).astype(np.float32); t=time.perf_counter(); *_,h,S=beat(L,R,h,S); T.append(time.perf_counter()-t)
T=np.sort(T)*1e3; print('weights',n,'one beat ms: middle',round(T[1500],3),'slowest 1 in 100',round(T[2970],3))
