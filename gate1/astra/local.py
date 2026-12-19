"""Causal array kernel. Predict, observe, then update. No world metadata."""
import math
import numpy as np
from numba import njit


@njit(cache=True)
def inhibit(Q):
    # Sequential pairwise lateral subtraction and single-cell normalization.
    for i in range(len(Q)):
        for j in range(i):
            Q[i]-=np.dot(Q[i],Q[j])*Q[j]
        Q[i]/=max(1e-12,math.sqrt(np.dot(Q[i],Q[i])))


@njit(cache=True)
def stream(X,Y,heads,contam,reset,initial):
    T,n=X.shape
    k=len(initial)
    Q=initial.copy()
    delta=np.zeros_like(Q)
    score=np.zeros(k)
    post=np.zeros(k)
    trace=np.zeros(n)
    W=np.eye(k)
    gain=np.ones(k)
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
    P=np.zeros((heads+1,n))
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
            Q[:]=initial
            delta.fill(0.)
            score.fill(0.)
            trace.fill(0.)
            W=np.eye(k)
            gain.fill(1.)
            m=np.zeros((heads+1,n))
            P=np.zeros((heads+1,n))
        if steps and steps%512==0:
            old=Q.copy()
            rate=min(.32,1600./steps)
            for i in range(k):
                score[i]+=np.dot(Q[i],delta[i])
                Q[i]+=rate*delta[i]
            delta.fill(0.)
            inhibit(Q)
            r=0
            for i in range(k):
                if score[i]>.12*score.max():
                    r=i+1
            if r==k or r==0 or steps<4096:
                r=n
            if r!=rank:
                W=np.eye(k)
                gain.fill(1.)
                active=0
                m=np.zeros((heads+1,r))
                P=np.zeros((heads+1,r if r==n else r*(r+1)//2))
            elif r<n:
                # Transport each field using only pairwise overlaps.
                for i in range(r):
                    field=np.zeros(n)
                    for j in range(r):
                        field+=W[i,j]*old[j]
                    for j in range(r):
                        W[i,j]=np.dot(Q[j],field)
                    W[i]/=max(1e-10,math.sqrt(np.dot(W[i],W[i])))
            rank=r
        c=1.-(rank/n)**4
        for j in range(k):
            post[j]=np.dot(X[t],Q[j])
            z[j]=post[j]*math.sqrt(n)
        if rank==n:
            x[:]=X[t]
        for i in range(0 if rank==n else rank):
            u=0.
            for j in range(rank):
                u+=W[i,j]*z[j]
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
            P[active,i if rank==n else i*(i+3)//2]=1.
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
                j0=i if rank==n else i*(i+1)//2
                v[i]=P[h,j0 if rank==n else j0+i]*x[i]
                if rank<n:
                    for j in range(i):
                        w=P[h,j0+j]
                        v[i]+=w*x[j]
                        v[j]+=w*x[i]
                e-=m[h,i]*x[i]
            for i in range(rank):
                s+=v[i]*x[i]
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
                if rank==n:
                    P[h,i]-=g*v[i]
                else:
                    for j in range(i+1):
                        P[h,i*(i+1)//2+j]-=g*v[j]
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
        if c>0.:
            eta=c*.045/(1.+steps/50000.)
            for i in range(rank):
                d=eta*min(1.,max(-1.,drive[i]/total))
                gain[i]=min(5.,max(.03,gain[i]*math.exp(2.*d*dg[i])))
                norm2=0.
                for j in range(rank):
                    W[i,j]+=d*dx[i]*z[j]
                    norm2+=W[i,j]**2
                for j in range(rank):
                    W[i,j]/=max(1e-10,math.sqrt(norm2))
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
        for i in range(k):
            a=.5*y*np.dot(trace,Q[i])
            b=.5*y*post[i]
            for j in range(n):
                delta[i,j]+=a*X[t,j]+b*trace[j]
        for j in range(n):
            trace[j]=decay*trace[j]+(1-decay)*y*X[t,j]
        steps+=1
    return out,Q,W,gain


def predict(X,Y,mode='net',reset=None,compress=False):
    if reset is None:
        reset=np.zeros(len(Y),dtype=np.bool_)
    n=X.shape[1]
    initial=np.random.default_rng(794).normal(size=(min(12,n-1),n))
    inhibit(initial)
    return stream(X,Y,6,.003,reset,initial)[0]
