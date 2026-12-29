"""Price first: if the body simply does what the loop foretells of it, is the limb that moves the world foretold better than the others, and by how much?
Nobody tells the loop anything about 'the world'.  Best linear foretelling of each limb's next movement from the last H looks of (noisy body sense, swing of the mobile), with and without the mobile."""
import numpy as np
def life(seed,T=60000,jit=.9,noise=1.,tied=0):
    r=np.random.default_rng(seed); R=np.zeros((6,6))
    for l in range(3):
        h=2*np.pi/np.exp(np.log(8)+r.random()*np.log(20/8)); R[2*l:2*l+2,2*l:2*l+2]=1.1*np.array([[np.cos(h),-np.sin(h)],[np.sin(h),np.cos(h)]])
    R+=.02*r.normal(size=(6,6)); y=.3*r.normal(size=6); q=np.zeros(3); om=2*np.pi/np.exp(np.log(8)+r.random()*np.log(20/8)); ze=.03*np.exp(r.random()*np.log(5)); th=ve=0
    Y=np.zeros((T,6)); S=np.zeros((T,6)); Z=np.zeros(T); lv=np.full(6,.2)
    N=r.normal(size=(T,22))
    for t in range(T):
        a=np.tanh(R@y)+.005*N[t,:6]; n=a@a
        for l in range(3):
            c,s=np.cos(jit*N[t,6+l]),np.sin(jit*N[t,6+l]); p,w=a[2*l],a[2*l+1]; a[2*l],a[2*l+1]=c*p-s*w,s*p+c*w
        R*=1+max(-.1,.01*(1-n/6/.04)); f=.02*N[t,9]
        d=.5*(y[::2]-q); q=q+d; f+=d[tied]; y=a
        for u in range(4): ve+=.25*(-om*om*th-2*ze*om*ve+f); th+=.25*ve
        Y[t]=y; S[t]=y+noise*np.repeat(np.sqrt((y.reshape(3,2)**2).mean(1)),2)*N[t,10:16]; Z[t]=np.tanh(2*ve)
    return Y,S,Z
def known(X,y,H=8):
    T=len(y); A=np.concatenate([X[H-1-h:T-1-h] for h in range(H)],1); b=y[H:]; k=len(b)//2
    A=np.c_[A,np.ones(len(A))]; w=np.linalg.lstsq(A[:k],b[:k],rcond=None)[0]; e=b[k:]-A[k:]@w; return 1-(e**2).sum(0)/(b[k:]**2).sum(0)
print('noise of the body sense | how much of the next movement is foretold: tied limb, the two others | without seeing the mobile: tied, others')
for jit in (.9,.5):
    for noise in (0,.3,1,2,4):
        A=[];B=[]
        for s in range(4):
            Y,S,Z=life(s,20000,jit,noise); a=known(np.c_[S,Z],Y); b=known(S,Y); A.append([a[:2].mean(),a[2:].mean()]); B.append([b[:2].mean(),b[2:].mean()])
        print(f'jitter {jit} noise {noise}:',np.round(np.mean(A,0),3),'|',np.round(np.mean(B,0),3))
