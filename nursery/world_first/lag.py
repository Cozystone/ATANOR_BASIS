import numpy as np
Z=np.load('out/d2hour.npy',mmap_mode='r'); W=np.load('out/d2hour_which.npy').astype(int)
from tissue import ARM
l=0; z=np.array(Z[l][:6000]).astype(float); w=W[l][:6000]; ch=np.where(np.diff(w)!=0)[0]+1; seg=np.r_[0,ch,len(w)]; print('stays',np.diff(seg))
a,b=seg[1]+8,seg[2]; q,qd,u=z[a:b,:16],z[a:b,16:32],z[a:b,54:]
def r2(X,y): X=np.c_[X,np.ones(len(X))]; n=len(X)*2//3; c=np.linalg.lstsq(X[:n].T@X[:n]+1e-3*np.eye(X.shape[1]),X[:n].T@y[:n],rcond=None)[0]; e=y[n:]-X[n:]@c; return 1-(e**2).sum(0)/((y[n:]-y[n:].mean(0))**2).sum(0)
f=lambda k:u[8-k:len(u)-k-1]
base=slice(8,len(u)-1)
print('spread of joints, rad',q.std(0).round(2)); print('spread of one-look change',np.diff(q,axis=0).std(0).round(3)); print('u spread',u.std(0).round(2))
for nm,X in(('u now',u[base]),('u now+1 back',np.c_[f(0),f(1)]),('u 0..3 back',np.c_[f(0),f(1),f(2),f(3)]),('u 0..6 back',np.concatenate([f(k) for k in range(7)],1))): print('joint now from',nm,r2(X,q[base]).round(2))
nxt=slice(9,len(u)); d=q[nxt]-q[base]
for nm,X in(('q,qd now, u next',np.c_[q[base],qd[base],u[nxt]]),('q,qd now, u next, now',np.c_[q[base],qd[base],u[nxt],u[base]]),('q,qd, u next,now,1,2 back',np.c_[q[base],qd[base],u[nxt],u[base],f(1),f(2)]),('q,qd only',np.c_[q[base],qd[base]]),('qd only',qd[base])): print('one-look change from',nm,r2(X,d).round(2),'mean %.2f'%r2(X,d).mean())
i=np.abs(np.corrcoef(u[base].T,q[base].T)[:16,16:]).argmax(0); print('the movement that drives each joint',i); c=[[np.corrcoef(u[8-k:len(u)-k,i[j]],q[8:,j])[0,1].round(2) for k in range(7)] for j in range(16)]; print('correlation with it 0..6 looks back'); print(np.array(c))
