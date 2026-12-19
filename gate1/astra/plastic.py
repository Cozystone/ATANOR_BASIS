"""Causal array kernel. Predict, observe, then update. No world metadata."""
import math
import numpy as np
from numba import njit


@njit(cache=True)
def _stream(X,Y,heads,learn,contam,reset,compress=False):
    T,n=X.shape
    Q=np.eye(n)
    C=np.zeros((n,n))
    trace=np.zeros(n)
    W=np.eye(n)
    gain=np.ones(n)
    z=np.zeros(n)
    drive=np.zeros(n)
    dg=np.zeros(n)
    dx=np.zeros(n)
    trust=np.zeros(heads+1)
    residual=np.zeros(heads+1)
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
            W=np.eye(n)
            gain.fill(1.)
            m=np.zeros((heads+1,n))
            P=np.zeros((heads+1,n,n))
        if steps and steps%2048==0:
            eig,U=np.linalg.eigh(C)
            # Keep data-supported modes above a relative spectral floor.
            r=1
            while r<n and eig[n-1-r]>0.055*eig[-1]:
                r+=1
            if eig[-1]>0:
                B=np.ascontiguousarray(U[:,n-r:])
                if r!=rank:
                    # No object count, duration or switch signal. Resize only
                    # when the spectrum changes its estimated dimension.
                    W=np.eye(r)
                    gain.fill(1.)
                    active=0
                    m=np.zeros((heads+1,r))
                    P=np.zeros((heads+1,r,r))
                else:
                    W=(B.T@Q)@W
                    for i in range(r):
                        W[:,i]/=max(1e-9,math.sqrt((W[:,i]**2).sum()))
                Q=B
                rank=r
        c=1.-(rank/n)**4 if compress else 1.
        for j in range(rank):
            z[j]=0.
            for k in range(n):
                z[j]+=X[t,k]*Q[k,j]*math.sqrt(n)
        for i in range(rank):
            u=0.
            for j in range(rank):
                u+=W[j,i]*z[j]
            g=c*gain[i]
            if g==0.:
                x[i]=u/math.sqrt(rank)
                continue
            a=math.tanh(g*u)
            norm=math.sqrt((1.+1.6*g*g)/rank)/g
            x[i]=norm*a
            dx[i]=norm*g*(1.-a*a)
            dg[i]=dx[i]*u-x[i]/(1.+1.6*g*g)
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
            P[active,i,i]=1.
        age[active]=0
        fresh=R
        for i in range(rank):
            fresh+=x[i]*x[i]
        shock=math.log(max(contam,1e-300))-.5*(math.log(fresh)+y*y/fresh)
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
            core=-0.5*(math.log(s)+ratio)
            trust[h]=1.
            if h!=active and contam>0:
                core+=math.log(1.-contam)
                top=max(core,shock)
                mix=top+math.log(math.exp(core-top)+math.exp(shock-top))
                trust[h]=math.exp(core-mix)
                core=mix
            residual[h]=e
            logw[h]=math.log(max(1e-300,prior))+core
            peak=max(peak,logw[h])
            weights[h]=trust[h]*(ratio-1)*R/s
            for i in range(rank):
                g=trust[h]*v[i]/s
                m[h,i]+=g*e
                for j in range(rank):
                    P[h,i,j]-=g*v[j]
            age[h]+=1
        drive.fill(0.)
        total=0.
        short=0.
        worst=0
        for h in range(active+1):
            p=math.exp(logw[h]-peak)
            noise_grad+=weights[h]*p
            # Updated posterior coefficients times prior residual.
            for i in range(rank):
                drive[i]+=p*trust[h]*residual[h]*m[h,i]
            total+=p
            if age[h]<=3:
                short+=p
            weights[h]=p
            if logw[h]<logw[worst]:
                worst=h
        if learn and c>0.:
            eta=c*.045/(1.+steps/50000.)
            for i in range(rank):
                d=eta*min(1.,max(-1.,drive[i]/total))
                gain[i]=min(5.,max(.03,gain[i]*math.exp(2.*d*dg[i])))
                norm2=0.
                for j in range(rank):
                    W[j,i]+=d*dx[i]*z[j]
                    norm2+=W[j,i]**2
                for j in range(rank):
                    W[j,i]/=max(1e-10,math.sqrt(norm2))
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
    return out, Q, W, gain


def predict(X,Y,mode='net',reset=None,compress=False):
    if reset is None:
        reset=np.zeros(len(Y),dtype=np.bool_)
    return _stream(X,Y,6,mode!='frozen',0. if mode=='plain' else .003,reset,compress)[0]
