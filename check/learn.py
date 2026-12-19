"""Only observable arguments reach the learner. Energies in body units."""
import json
from pathlib import Path
import numpy as np

N=8192
CONDITIONS={'normal':(.5,.91,1.), 'blind':(.5,.5,1.),
            'skew':(.97,.91,1.), 'small':(.5,.91,.2)}
NAMES=['direct','wait','inspect']


def choose(v,u,temp):
    if temp:
        p=np.exp((v-v.max())/temp)
    else:
        p=(v==v.max()).astype(float)
    return int(np.searchsorted(p.cumsum(),u*p.sum(),side='right'))


class Learner:
    def __init__(self,method):
        self.method=method
        self.count=np.zeros((2,3,2,2,2)) # deadline, motor, fold, sensation, final motor
        self.mean=np.zeros_like(self.count)
        self.cost=np.zeros((2,3))
        self.ret=np.zeros((2,3))
        self.visits=np.zeros((2,3))

    def estimates(self,h):
        n=self.count[h]
        m=self.mean[h]
        count=n.sum(axis=1)
        value=(n*m).sum(axis=1)/np.maximum(1,count)
        if self.method=='returns':
            return self.ret[h],value
        if self.method=='plugin':
            prob=count.sum(-1)/np.maximum(1,self.visits[h,:,None])
            scores=(prob*value.max(-1)).sum(-1)
        else:
            # Each fold proposes a terminal motor, the other estimates
            # the benefit of switching vs a constant motor on its own data.
            prob=n.sum(-1)/np.maximum(1,n.sum((2,3))[:,:,None])
            d=m[:,:,:,1]-m[:,:,:,0]
            joint=prob*d
            gain=(np.sign(d[:,::-1])*joint).sum(-1)
            fixed=np.sign(joint[:,::-1].sum(-1))*joint.sum(-1)
            scores=.5*(gain-fixed).mean(1)
        return scores-self.cost[h],value

    def observe(self,h,a,s,b,expense,meal,fold):
        idx=h,a,fold,s,b
        self.count[idx]+=1
        self.mean[idx]+=(meal-self.mean[idx])/self.count[idx]
        self.visits[h,a]+=1
        self.cost[h,a]+=(expense-self.cost[h,a])/self.visits[h,a]
        self.ret[h,a]+=(meal-expense-self.ret[h,a])/self.visits[h,a]


def world(seed,cond):
    p,reliability,size=CONDITIONS[cond]
    r=np.random.default_rng(seed)
    actions=r.permutation(3)
    polarity=r.integers(2)
    motors=r.permutation(2)
    expense=np.array([0.,.04,.12])[actions]
    # joint[h,a,s,b] = P(s and terminal b would feed | h,a)
    joint=np.zeros((2,3,2,2))
    for h in range(2):
        for a,k in enumerate(actions):
            for b,y in enumerate(motors):
                signal=[0.,.96*h*y,reliability if y!=polarity else 1-reliability][k]
                joint[h,a,:,b]=np.array([1-signal,signal])*(p if y else 1-p)
    oracle=size*joint.max(-1).sum(-1)-expense
    ceiling={'normal':[.79,.94],'blind':[.50,.94],'skew':[.97,.97],'small':[.10,.156]}
    np.testing.assert_allclose(oracle.max(-1),ceiling[cond])
    h=r.integers(2,size=N)
    y=(r.random(N)<p).astype(int)
    arrival=np.where(y,np.where(r.random(N)<.96,24,64),np.inf)
    signal=np.stack([np.zeros(N),arrival<=np.where(h,32,8),
                     (y^polarity)^(r.random(N)>=reliability)],axis=1).astype(int)
    random=r.random((N,2))
    folds=r.integers(2,size=N)
    return actions,motors,expense,size,joint,oracle,h,y,signal,random,folds


def run(seed,cond,method):
    actions,motors,cost,size,joint,oracle,hs,ys,signals,random,folds=world(seed,cond)
    model=Learner(method)
    temp=0. if method=='greedy' else .25
    tail=np.zeros((2,3))
    net=0.
    for t,h in enumerate(hs):
        scores,values=model.estimates(h)
        a=choose(scores,random[t,0],temp)
        s=signals[t,actions[a]]
        b=choose(values[a,s],random[t,1],temp)
        meal=size*float(ys[t]==motors[b])
        model.observe(h,a,s,b,cost[a],meal,folds[t])
        if t>=3*N//4:
            tail[h,actions[a]]+=1
            net+=meal-cost[a]
    report=[]
    for h in range(2):
        score,val=model.estimates(h)
        # Exact uniform tie averaging, including never visited branches.
        policy=(score==score.max()).astype(float)
        policy/=policy.sum()
        final=(val==val.max(-1,keepdims=True)).astype(float)
        final/=final.sum(-1,keepdims=True)
        energy=size*(joint[h]*final).sum((1,2))-cost
        achieved=float(policy@energy)
        best=float(oracle[h].max())
        report.append(dict(deadline=[8,32][h],actions=policy[np.argsort(actions)].tolist(),
            scores=score[np.argsort(actions)].tolist(),late_actions=(tail[h]/tail[h].sum()).tolist(),
            energy=achieved,regret=best-achieved,oracle=best,
            fixed_oracle_motor=oracle[h,np.argsort(actions)].tolist()))
    return dict(condition=cond,seed=seed,method=method,late_energy=net/(N//4),rows=report)


if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=6) as pool:
        futures=[pool.submit(run,seed,c,m) for m in ('cross','plugin','returns','greedy')
                 for seed in range(401,407) for c in CONDITIONS]
        rows=[f.result() for f in futures]
    Path(__file__).with_name('results.json').write_text(json.dumps(rows,indent=1,allow_nan=False))
    for m in ('cross','plugin','returns','greedy'):
        subset=[z for z in rows if z['method']==m]
        for c in CONDITIONS:
            q=[z['rows'] for z in subset if z['condition']==c]
            print(m,c,np.mean([[i['actions'][2] for i in a] for a in q],0),
                  np.mean([i['regret'] for a in q for i in a]))
