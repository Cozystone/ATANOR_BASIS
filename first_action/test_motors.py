"""Deterministic policies. Only the imported public world uses randomness."""
from pathlib import Path
import sys, json, itertools
import numpy as np
from numba import njit
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'check'))
from learn import world, CONDITIONS

METHODS=['mean','optimistic','body_mean','sum','leaky','fatigue']
BILLS=[.5,0.,.2,.35,.65,.9]


@njit
def choose(v,f,bias):
    best=0
    top=-1.e100
    second=top
    for i in range(len(v)):
        score=v[i]-f[i]-bias*i
        if score>top:
            second=top
            top=score
            best=i
        elif score>second:
            second=score
    return best,top-second


@njit
def update(v,f,n,a,net,k,bill):
    n[a]+=1
    if k==3 or k==4:
        if k==4:
            v*=.95
        v[a]+=net-bill
    else:
        val=net-bill if k==2 else net
        v[a]+=(val-v[a])/n[a]
        if k==5:
            f*=.9
            f[a]+=.10


@njit
def twin(pay,k,bill,bias,change):
    v=np.full(5,1. if k==1 else 0.)
    f=np.zeros(5)
    n=np.zeros(5)
    latency=-1
    margin=0.
    pre=0
    last=0
    for t in range(384):
        a,gap=choose(v,f,bias)
        if t<128:
            pre+=int(a!=0)
        elif latency<0 and a!=0:
            latency=t-127
            margin=gap
        gain=.25 if change and t>=128 and a==0 else pay[a]
        last+=int(t>=320 and a!=0 and gain==.8)
        update(v,f,n,a,gain,k,bill)
    return pre,latency,margin,last/64


@njit
def stream(actions,motors,cost,size,hs,ys,signals,k,bill,bias):
    va=np.full((2,3),1. if k==1 else 0.)
    vb=np.full((2,3,2,2),1. if k==1 else 0.)
    na,fa=np.zeros_like(va),np.zeros_like(va)
    nb,fb=np.zeros_like(vb),np.zeros_like(vb)
    totals=np.zeros((2,3))
    first=-1
    gap=0.
    success=0
    energy=0.
    for t in range(len(hs)):
        h=hs[t]
        a,g=choose(va[h],fa[h],bias)
        # World translates motor index to a sensor, never passed to choice.
        act=actions[a]
        s=signals[t,act]
        m,_=choose(vb[h,a,s],fb[h,a,s],bias)
        got=int(motors[m]==ys[t])
        net=size*got-cost[a]
        update(va[h],fa[h],na[h],a,net,k,bill)
        update(vb[h,a,s],fb[h,a,s],nb[h,a,s],m,net,k,bill)
        if first<0 and act==2:
            first=t
            gap=g
        if t>=3*len(hs)//4:
            totals[h,act]+=1
            energy+=net
            if h==0 and act==2:
                success+=got
    return first,gap,totals,success,energy/(len(hs)//4)


def measure(args,k,bill,bias):
    actions,motors,cost,size,hs,ys,signals=args
    t,g,counts,success,e=stream(*args,k,bill,bias)
    return dict(first=t,eligible=bool(actions[0]!=2),strict=bool(g>1.e-10),
                rates=(counts/counts.sum(1,keepdims=True)).tolist(),
                accuracy=success/max(1.,counts[0,2]),energy=e)


def periodic():
    # Every combination of delay, hidden sign, sensor error and wait failure
    # repeats deterministically. No random generator in world or learner.
    t=np.arange(8192)
    h=t%2
    y=(t//2)%2
    signals=np.stack([np.zeros_like(t),h*y*((t//4)%25!=0),
                      y^(((t//4)*37)%100<9)],axis=1)
    for a,m,flip in itertools.product(itertools.permutations(range(3)),
                                        itertools.permutations(range(2)),[0,1]):
        s=signals.copy()
        s[:,2]^=flip
        yield np.array(a),np.array(m),np.array([0.,.04,.12])[list(a)],1.,h,y,s


def main():
    lives={}
    for seed in range(421,427):
        for c in CONDITIONS:
            a,m,cost,size,_,_,h,y,s,_,_=world(seed,c)
            lives[seed,c]=a,m,cost,size,h,y,s
    outputs=[]
    for k,name in enumerate(METHODS):
        for bill,bias in itertools.product(BILLS,[.001,0.]):
            twins=[]
            for p in itertools.permutations([.10,.15,.20,.80]):
                pay=np.array([.80,*p])
                pre,t,g,r=twin(pay,k,bill,bias,True)
                _,ct,_,_=twin(pay,k,bill,bias,False)
                twins.append(dict(pay=p,pre=pre,t=t,gap=g,late=r,control=ct,
                    passed=bool(pre==0 and 0<t<=32 and g>1.e-10 and ct<0 and r>=.95)))
            transfer=[]
            for seed in range(421,427):
                d={c:measure(lives[seed,c],k,bill,bias) for c in CONDITIONS}
                x=d['normal']
                ok=x['rates'][0][2]>=.8 and x['rates'][1][1]>=.8 and x['accuracy']>=.85
                ok=ok and x['rates'][1][2]<=.15 and all(max(i[2] for i in d[c]['rates'])<=.15
                      for c in CONDITIONS if c!='normal')
                transfer.append(dict(seed=seed,passed=bool(ok),cases=d))
            periods=[measure(z,k,bill,bias) for z in periodic()]
            outputs.append(dict(method=name,bill=bill,bias=bias,twins=twins,
                                transfer=transfer,periodic=periods))
            if bill==.5 and bias:
                normal=[u['cases']['normal'] for u in transfer]
                print(name,sum(u['passed'] for u in twins),twins[0]['t'],sum(u['passed'] for u in transfer),
                    np.round(np.mean([u['rates'] for u in normal],0),3).tolist(),
                    [(sum(u['first']>0 and u['strict'] and u['eligible'] for u in group),
                     sum(u['eligible'] for u in group)) for group in (normal,periods)])
    (ROOT/'results.json').write_text(json.dumps(outputs,allow_nan=False))


if __name__=='__main__':
    main()
