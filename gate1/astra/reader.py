"""Causal array kernel. Predict, observe, then update. No world metadata."""
import math
import numpy as np
from numba import njit


@njit(cache=True)
def _stream(X,Y,heads,nonlin,reset):
    T,n=X.shape
    Q=np.eye(n)
    C=np.zeros((n,n))
    trace=np.zeros(n)
    D=np.ones(n)
    rank=n
    steps=0
    R=0.1
    # m,P are mean and covariance of each recurrent readout.
    m=np.zeros((heads+1,n))
    P=np.zeros((heads+1,n,n))
    age=np.zeros(heads+1,np.int64)
    logw=np.empty(heads+1)
    weights=np.zeros(heads+1)
    active=0
    decay=0.94
    hazard=0.015
    out=np.zeros((T,5))
    x=np.zeros(n)
    v=np.zeros(n)
    for t in range(T):
        if reset[t]:
            active=0
            steps=0
            R=0.1
            rank=n
            C.fill(0.)
            trace.fill(0.)
            Q=np.eye(n)
            D.fill(1.)
        if steps and steps%2048==0:
            eig,U=np.linalg.eigh(C)
            # Keep data-supported modes above a relative spectral floor.
            r=1
            while r<n and eig[n-1-r]>0.055*eig[-1]:
                r+=1
            if eig[-1]>0:
                B=np.ascontiguousarray(U[:,n-r:])
                A=np.ascontiguousarray(Q[:,:rank]).T@B
                # Carry old heads into the new coordinates, no forced reset.
                for h in range(active):
                    w=np.ascontiguousarray(m[h,:rank])@A
                    cov=A.T@np.ascontiguousarray(P[h,:rank,:rank])@A
                    m[h,:r]=w
                    P[h,:r,:r]=cov
                rank=r
                Q[:,:r]=B
                s=eig[n-r:].sum()
                for i in range(r):
                    D[i]=n*eig[n-r+i]/s
        power=0.
        for i in range(rank):
            a=0.
            for j in range(n):
                a+=X[t,j]*Q[j,i]
            x[i]=a
            power+=a*a
        # Divisive neurons in learned subspace. More unexplained variability
        # increases normalization; isotropic full-rank mapping stays linear.
        if nonlin:
            alpha=R/(R+0.04)
            scale=(0.01+0.99*power*n/rank)**(-0.5*alpha)
            x[:rank]*=scale
        pred=0.
        for h in range(active):
            for i in range(rank):
                pred+=weights[h]*m[h,i]*x[i]
        out[t,0]=(1-hazard)*pred
        out[t,2]=R
        out[t,3]=rank
        # First access to label
        y=Y[t]
        m[active].fill(0.)
        P[active].fill(0.)
        for i in range(rank):
            P[active,i,i]=D[i]
        age[active]=0
        noise_grad=0.
        peak=-1e300
        for h in range(active+1):
            e=y
            s=R
            for i in range(rank):
                a=0.
                for j in range(rank):
                    a+=P[h,i,j]*x[j]
                v[i]=a
                s+=a*x[i]
                e-=m[h,i]*x[i]
            s=max(s,R)
            ratio=e*e/s
            prior=hazard if h==active else (1-hazard)*weights[h]
            logw[h]=math.log(max(1e-300,prior))-0.5*(math.log(s)+ratio)
            peak=max(peak,logw[h])
            weights[h]=(ratio-1)*R/s
            for i in range(rank):
                g=v[i]/s
                m[h,i]+=g*e
                for j in range(rank):
                    P[h,i,j]-=g*v[j]
            age[h]+=1
        total=0.
        short=0.
        worst=0
        for h in range(active+1):
            p=math.exp(logw[h]-peak)
            noise_grad+=weights[h]*p
            total+=p
            if age[h]<=3:
                short+=p
            weights[h]=p
            if logw[h]<logw[worst]:
                worst=h
        out[t,1]=short/total
        out[t,4]=weights[active]/total
        R=min(4.,max(0.0001,R*math.exp(.02*min(6.,noise_grad/total))))
        if active==heads:
            if worst!=active:
                age[worst]=age[active]
                weights[worst]=weights[active]
                m[worst]=m[active]
                P[worst]=P[active]
        else:
            active+=1
        weights[:active]/=weights[:active].sum()
        for i in range(n):
            for j in range(n):
                C[i,j]+=0.5*y*(X[t,i]*trace[j]+X[t,j]*trace[i])
        for i in range(n):
            trace[i]=decay*trace[i]+(1-decay)*y*X[t,i]
        steps+=1
    return out


def predict(X,Y,mode='net',reset=None):
    if reset is None:
        reset=np.zeros(len(Y),dtype=np.bool_)
    return _stream(X,Y,1 if mode=='single' else 6,mode!='linear',reset)
