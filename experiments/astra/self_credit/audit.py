"""Diagnostic. No state supplied by the oracle is used in the learner."""
import json, sys
from pathlib import Path
import numpy as np
from numba import njit
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "local_cross_1219"))
from worlds import World

GAIN = .25

@njit
def tags(X, Y, selected):
    # Output log is evaluator-only. Live state needs a rotating set of three tags.
    n = X.shape[1]
    u = np.zeros(n)
    out = np.empty((len(selected), 2, n))
    j = 0
    for t in range(len(Y)):
        if j < len(selected) and t == selected[j]:
            out[j,0] = u / max(np.sqrt(u@u), 1.e-12)
        u = .9*u + .1*Y[t]*X[t]
        if j < len(selected) and t == selected[j]:
            out[j,1] = u / max(np.sqrt(u@u), 1.e-12)
            j += 1
    return out

def score(X,Y,W):
    # Vectorized evaluation of consecutive nonoverlapping triples on the recorded tags.
    q = np.tanh(np.sqrt(X.shape[1]) * (X @ W.T))
    def pair(i,j):
        x,z = X[i::3],X[j::3]
        y = Y[i::3,None]
        r = Y[j::3,None] - y*np.sum(x*z, axis=1)[:,None]
        d = GAIN*y*q[i::3]*q[j::3]
        return np.mean(d*(2*r-d),axis=0)
    ab,bc = pair(0,1),pair(1,2)
    return ab+bc-pair(0,2), (ab+bc)/2

def reference(world,W,rng):
    # Integrate fresh independent Gaussian theta and zero-mean observation noise.
    n = W.shape[-1]
    x,z = rng.normal(size=(2,8192,n))
    for v in (x,z):
        v /= np.linalg.norm(v,axis=1,keepdims=True)
    f,g = world.features(x),world.features(z)
    cov = (f*g).sum(1)
    var = (f*f).sum(1)+world.noise**2
    target = cov-var*(x*z).sum(1)
    result = []
    for w in np.array_split(W.reshape(-1,n),8):
        delta = GAIN*np.tanh(np.sqrt(n)*(x@w.T))*np.tanh(np.sqrt(n)*(z@w.T))
        result.extend(np.mean(delta*(2*target[:,None]-var[:,None]*delta),axis=0))
    return np.array(result).reshape(-1,2)

def summarize(rows):
    weights = np.array([r['j'] for r in rows])
    ans={}
    for mode in ('after','change'):
        vals={}
        for name in ('ref','now','later','adjacent'):
            v=np.array([r[name] for r in rows])
            vals[name]=v[:,1] if mode=='after' else v[:,1]-v[:,0]
        ans[mode]={k:[float(np.average(a,weights=weights)),
                      float(np.average(np.sign(a)==np.sign(vals['ref']),weights=weights)),
                      float(np.average(abs(a-vals['ref']),weights=weights))]
                   for k,a in vals.items()}
    return ans

def life(seed):
    world=World('features',seed)
    l=world.life()
    X,Y=l['X'],l['Y']
    rng=np.random.default_rng([seed,33])
    ends=[0]
    while ends[-1]+3*len(ends)<=len(X):
        ends.append(ends[-1]+3*len(ends))
    js=range(1,len(ends)-2)
    selected=np.array([rng.integers(ends[j-1],ends[j]) for j in js])
    W=tags(X,Y,selected)
    ref=reference(world,W,rng)
    rows=[]
    for j,t,w,g in zip(js,selected,W,ref):
        now,_=score(X[t+1:t+4],Y[t+1:t+4],w)
        start,end=ends[j+1],ends[j+2]
        later,adj=score(X[start:end],Y[start:end],w)
        rows.append(dict(j=j,t=int(t),start=start,end=end,ref=g.tolist(),
                         now=now.tolist(),later=later.tolist(),adjacent=adj.tolist()))
    return dict(seed=seed,rows=rows,all=summarize(rows),
                mature=summarize([r for r in rows if 3*(r['j']+1)>=world.span[1]]))

if __name__=='__main__':
    runs=[life(seed) for seed in range(85001,85007)]
    for window in ('all','mature'):
        for mode in ('after','change'):
            z=np.array([[r[window][mode][k] for k in ('ref','now','later','adjacent')] for r in runs])
            print(window,mode,'ref/now/later/adj, means, sign, MAE')
            print(z.mean(0).round(6))
            print('per life',z[:,:,0].round(6))
            print('abs mean deviation',abs(z[:,:,0]-z[:,0:1,0]).mean(0))
    Path('scores.json').write_text(json.dumps(runs,allow_nan=False),encoding='utf8')
