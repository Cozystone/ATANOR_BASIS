"""The child in someone else's test: bsuite (google-deepmind/bsuite 028dede), the rooms untouched, lived in ONE uncut life with frozen weights.
The translator is mine, one and the same for every test, and fixed before any score was seen (12-27):
  what the test shows (a row of numbers) -> the sound of that look, through one fixed throw of the dice (eight tones, a new throw for every life)
  its acts -> things: act k is a thing with a look of its own, always at place k; places beyond its acts are empty; resting or an empty place = a coin decides the act
  its reward r -> food: +.2 r in the belly (below nought: harm).  The belly sinks .05 a look but not below .2, as in all exams
Nothing says where one round ends and the next begins.
python bench/small.py ROUNDS SEED FILE..     env WIPE=1: memory emptied at every look; RANDOM=1: a coin instead of the child"""
import sys, os, time; ARG=sys.argv[1:]; sys.path[:0]=['fast9','.','D:/ATANOR-experiments/benchmarks/bsuite']; sys.argv=['x','-']
import numpy as np, torch, anyroom as Y
from bsuite.environments import memory_chain, umbrella_chain, catch
from bsuite.experiments.memory_len import sweep as ML; from bsuite.experiments.memory_size import sweep as MS; from bsuite.experiments.umbrella_length import sweep as UL; from bsuite.experiments.umbrella_distract import sweep as UD
E,J,I,DEV=Y.E,Y.J,Y.I,Y.DEV; OP=1901858568; ROUNDS,SEED,F=int(ARG[0]),int(ARG[1]),ARG[2:]; M=len(F); WIPE,COIN=os.environ.get('WIPE')=='1',os.environ.get('RANDOM')=='1'
JOBS=[('memory length',s['memory_length'],lambda q,s=s:memory_chain.MemoryChain(seed=q,**s)) for s in ML.SETTINGS]+[('memory size',s['num_bits'],lambda q,s=s:memory_chain.MemoryChain(memory_length=2,seed=q,**s)) for s in MS.SETTINGS]+[('umbrella length',s['chain_length'],lambda q,s=s:umbrella_chain.UmbrellaChain(seed=q,**s)) for s in UL.SETTINGS]+[('umbrella noise',s['n_distractor'],lambda q,s=s:umbrella_chain.UmbrellaChain(chain_length=20,seed=q,**s)) for s in UD.SETTINGS]+[('catch',j,lambda q:catch.Catch(seed=q)) for j in range(20)]
n=len(JOBS); N=M*n; rng=np.random.RandomState(SEED); env=[JOBS[i%n][2](SEED*1000+i) for i in range(N)]; ts=[e.reset() for e in env]; acts=np.array([e.action_spec().num_values for e in env]); ears=[rng.randn(8,int(np.prod(e.observation_spec().shape))) for e in env]; ears=[w/np.linalg.norm(w,axis=0,keepdims=True) for w in ears]
g=torch.Generator(device=DEV).manual_seed(SEED); looks=torch.nn.functional.normalize(torch.randn(N,3,8,generator=g,device=DEV),dim=2)*(torch.arange(3,device=DEV)[None]<torch.tensor(acts,device=DEV)[:,None])[...,None]; p=E.named(E.load(F)); V=lambda x:x.view(M,n,*x.shape[1:]).float(); st=J.fresh(M,n,opts=OP); felt=torch.zeros(N,17,device=DEV); store=torch.full((N,),.5,device=DEV); al=torch.ones(N,device=DEV); lamp=torch.zeros(N,device=DEV); won=[[] for _ in range(N)]; t0=time.time(); t=0
with torch.no_grad():
    while min(map(len,won))<ROUNDS and t<ROUNDS*100:
        snd=torch.tensor(np.stack([np.tanh(w@np.asarray(x.observation).ravel()) for w,x in zip(ears,ts)]),dtype=torch.float32,device=DEV); st=J.fresh(M,n,opts=OP) if WIPE else st
        lg,_,_,st=J.beat(p,V(looks),V(store),V(lamp),V(snd),V(felt),st,OP); a=torch.randint(0,4,(N,),generator=g,device=DEV) if COIN else lg.reshape(N,4).argmax(1); ac=a.tolist(); coin=rng.randint(0,1<<30,N); r=np.zeros(N,dtype=np.float32)
        for i,e in enumerate(env):
            b=ac[i] if ac[i]<acts[i] else int(coin[i]%acts[i]); x=e.step(b); r[i]=x.reward
            if x.last(): won[i].append(1. if (x.reward>0) else 0.); ts[i]=e.reset()
            else: ts[i]=x
        dv=torch.tensor(r,device=DEV)*.2; store=(store+dv-.05).clamp(.2,1); felt=J.felt_of(looks,a,a,dv,al); t+=1
        if t%2000==0: print(f'   {t} looks, {time.time()-t0:.0f}s, fewest rounds {min(map(len,won))}',flush=True)
late=np.array([np.mean(w[ROUNDS//2:ROUNDS]) if len(w)>=ROUNDS else np.nan for w in won]).reshape(M,n); whole=np.array([np.mean(w[:ROUNDS]) for w in won]).reshape(M,n); names=[j[0] for j in JOBS]
print(f'one life of {ROUNDS} rounds, weights frozen, {"memory emptied" if WIPE else "a coin" if COIN else "the child"} | {t} looks'); BASE={'memory length':.5,'memory size':.5,'umbrella length':.5,'umbrella noise':.5,'catch':.2}; LINE={'memory length':.625,'memory size':.625,'umbrella length':.75,'umbrella noise':.75}
for k in dict.fromkeys(names):
    ix=[j for j,x in enumerate(names) if x==k]; print(f'{k:16s} chance about {BASE[k]} | right, all rounds',' '.join('%.2f'%v for v in whole[:,ix].mean(1)),'| later half',' '.join('%.2f'%v for v in np.nanmean(late[:,ix],1)),'| settings over the line of bsuite',' '.join(str(int((whole[m,ix]>LINE[k]).sum())) if k in LINE else '-' for m in range(M)),f'of {len(ix)}','| shortest five',' '.join('%.2f'%v for v in whole[:,ix[:5]].mean(1)))
