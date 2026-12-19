"""Live action screen. Randomized estimates for all methods and both stages."""
from learn import Learner, world, N, CONDITIONS
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json


def run(seed,cond,method):
    actions,motors,cost,size,joint,oracle,hs,ys,signals,_,folds=world(seed,cond)
    perturb=np.random.default_rng([seed,37]).normal(size=(N,5))
    model=Learner(method)
    counts=np.zeros((4,2,3))
    food=np.zeros_like(counts)
    net=np.zeros(4)
    best=np.zeros(4)
    for t,h in enumerate(hs):
        scores,values=model.estimates(h)
        a=np.argmax(scores+perturb[t,:3]/np.sqrt(1+model.visits[h]))
        s=signals[t,actions[a]]
        visits=model.count[h,a,:,s].sum(0)
        b=np.argmax(values[a,s]+perturb[t,3:]/np.sqrt(1+visits))
        meal=size*float(ys[t]==motors[b])
        model.observe(h,a,s,b,cost[a],meal,folds[t])
        quarter=t//(N//4)
        counts[quarter,h,actions[a]]+=1
        food[quarter,h,actions[a]]+=meal/size
        net[quarter]+=meal-cost[a]
        best[quarter]+=oracle[h].max()
    return dict(seed=seed,method=method,condition=cond,counts=counts.tolist(),
                meals=food.tolist(),net=(net/(N//4)).tolist(),oracle=(best/(N//4)).tolist())


def summarize(rows,seed,method):
    group={x['condition']:x for x in rows if x['method']==method and x['seed']==seed}
    rates={}
    for c,row in group.items():
        n=np.array(row['counts'][-1])
        rates[c]=n/n.sum(1,keepdims=True)
    inspect=rates['normal'][0,2]
    wait=rates['normal'][1,1]
    accuracy=group['normal']['meals'][-1][0][2]/max(1,group['normal']['counts'][-1][0][2])
    worst=max([rates['normal'][1,2]]+[r[:,2].max() for c,r in rates.items() if c!='normal'])
    energy=np.mean([r['net'][-1] for r in group.values()])
    gap=np.mean([r['oracle'][-1] for r in group.values()])-energy
    passed=inspect>=.8 and wait>=.8 and worst<=.15 and accuracy>=.85 and gap<=.02
    return [inspect,wait,rates['normal'][1,2],worst,accuracy,energy,gap,float(passed)]


if __name__=='__main__':
    seeds=range(411,417)
    methods=('cross','plugin','returns')
    with ProcessPoolExecutor(max_workers=6) as pool:
        futures=[pool.submit(run,s,c,m) for m in methods for s in seeds for c in CONDITIONS]
        rows=[f.result() for f in futures]
    Path(__file__).with_name('live.json').write_text(json.dumps(rows,indent=1,allow_nan=False))
    for m in methods:
        scores=np.array([summarize(rows,s,m) for s in seeds])
        print(m,np.round(scores.mean(0),5),'passes',scores[:,-1].sum())
        if m=='cross':
            print(np.round(scores,4))
