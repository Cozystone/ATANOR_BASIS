# Price the meshing question before building anything: which kind of loop CAN hold the answer?  The wires inside are fixed (a random turn, as before birth); only one straight reading, fitted afterwards on every look, not only at the light.
import os; os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,sys
kind,N,rho,gin,b,seed=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5]),int(sys.argv[6])
r=np.random.default_rng(seed); T=int(sys.argv[7]) if len(sys.argv)>7 else 160000; LAG=8
def tune():
    f=2*np.pi*np.exp(np.log(1/24)+r.random(3)*(np.log(1/5)-np.log(1/24))); c=r.normal(size=(3,4)); s=r.normal(size=(3,4)); p=.5/np.sqrt((c**2+s**2).sum()/8); return f,c*p,s*p
tu=[tune(),tune()]
S=np.zeros((T,7)); W=np.zeros(T,int); ev=[]; t=0
while t<T:
    w=int(r.random()<.5); f,c,s=tu[w]; u=int(40+80*r.random()); n=min(u+LAG+8,T-t); a=np.outer(1e4*r.random()+np.arange(n),f); S[t:t+n,:4]=np.cos(a)@c+np.sin(a)@s; W[t:t+n]=w
    if u+LAG+3<n:
        S[t+u:t+u+3,4]=[1,1,.5]; S[t+u+LAG:t+u+LAG+3,5+w]=[1,1,.5]; ev.append(t+u+LAG)
    t+=n
O=np.linalg.qr(r.normal(size=(N,N)))[0]; C=np.linalg.qr(r.normal(size=(N,7)))[0].T; bias=b*r.normal(size=N); X=np.zeros((T,N),np.float32); x=np.zeros(N)
if kind=='prod':                                   # half the cells turn (straight), half are products of two random views of the turning half, and both are fed back
    H=N//2; O=np.linalg.qr(r.normal(size=(H,H)))[0]; C=np.linalg.qr(r.normal(size=(H,7)))[0].T; R=r.normal(size=(N-H,N))/np.sqrt(N); Q=r.normal(size=(N-H,N))/np.sqrt(N); F=r.normal(size=(H,N-H))/np.sqrt(N)*b; h=np.zeros(H)
leak=np.exp(-r.random(N)*np.log(50))
for t in range(T):
    s=S[t]
    if kind=='line': x=rho*(O@x)+gin*(s@C)
    elif kind=='tanh': x=np.tanh(rho*(O@x)+gin*(s@C)+bias)
    elif kind=='slow': x=x+leak*(np.tanh(rho*(O@x)+gin*(s@C)+bias)-x)      # every cell its own pace, from one look to fifty
    elif kind=='prod':
        z=3*(R@x)*(Q@x); z=z/np.sqrt(1+(z*z).mean()); h=rho*(O@h+F@z)+gin*(s@C); h/=max(1,np.sqrt((h*h).mean())/1.0); x=np.concatenate([h,z])
    X[t]=x
X+=1e-3*r.normal(size=X.shape).astype(np.float32)
cut=int(T*.75); A=np.c_[X[:cut-1],np.ones(cut-1,np.float32)].astype(np.float64); Y=S[1:cut]; G=A.T@A; best=(0,0,0)
for lam in (1e-6,1e-3,1e-1,10):
    B=np.linalg.solve(G+lam*np.eye(N+1),A.T@Y); e=[t for t in ev if t>cut+5]; P=np.c_[X[[t-1 for t in e]],np.ones(len(e))]@B; w=W[e]; good=P[np.arange(len(e)),5+w]; bad=P[np.arange(len(e)),6-w]; k=(good>bad).mean()
    if k>best[0]: best=(k,good.mean(),bad.mean())
last=np.array([W[t] for t in ev]); k=np.array([i for i,t in enumerate(ev) if t>cut+5]); same=(last[k]==last[k-1]).mean()
d=P[:,5]-P[:,6]; mid=(d[w==0].mean()+d[w==1].mean())/2; fair=((d>mid)==(w==0)).mean()
print('(as last time %.0f %%) %s N %d turn %.2f loud %g rest %g seed %d | right light %.1f %% of %d, foretold right %.2f wrong %.2f | side habit taken away %.1f %% | size of a cell %.2f'%(100*same,kind,N,rho,gin,b,seed,100*best[0],len(e),best[1],best[2],100*fair,np.sqrt((X**2).mean())))
