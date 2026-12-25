"""Gate 13, the virtual half (12-25): somebody talks to the being that lives in the old 3-D room.  When its hand has met a thing the thing's name is said; when the feeding thing has turned, the person calls once: the name of the thing that feeds now.
Names are sound waves (body/ear), other words and voices than those the ear was made with, heard through body/ear.py; three words a life, every saying another recording.  Brain, legs and eye are not touched.
python body/talk.py card|mujoco N SHEET GIFTS LEGS:BRAIN ..      -> of all calls (dead lives counted): the first thing the hand met after the call was the called one"""
import sys; ARG=sys.argv[1:]; sys.argv=sys.argv[:1]+['none']; sys.path[:0]=['body','fast9','.']
import torch, numpy as np, glob, re, legs as Lg, ear as Ea
from torch.nn import functional as F
DEV,J,K=Lg.DEV,Lg.J,3
def voices():
    out=[]
    for pat in ('v1_w*_p*','v2_w*_p*'):
        D=[(int(re.search(r'_w(\d+)_',f)[1]),Ea.shape(Ea.load(f))) for f in sorted(glob.glob(f'body/ear/{pat}.wav'))]; assert len(D)==108 and all(d[1] is not None for d in D); V=np.zeros((12,9,8))
        for w in range(12): V[w]=np.stack([d[1] for d in D if d[0]==w])@Ea.MIX[:,:8]
        out.append(V)
    return torch.tensor(np.stack(out),dtype=torch.float32,device=DEV)      # voice, word, recording, eight numbers
class Person:
    def __init__(s,n,seed,way): s.n,s.way=n,way; s.g=torch.Generator(device=DEV).manual_seed(seed); s.V=voices(); s.i=torch.arange(n,device=DEV); s.v=torch.randint(0,2,(n,),generator=s.g,device=DEV); s.w=torch.rand(n,12,generator=s.g,device=DEV).argsort(1)[:,:3]; s.m=torch.load('body/ear/mean0.pt').to(DEV).expand(n,8).clone(); s.k=torch.full((n,),20.,device=DEV)      # the ear is born with the average of another voice's other words (12-26 00:45), worth twenty sounds; before, the first name of a life sounded unlike itself later
    def say(s,t,thing):      # lives t hear the name of that thing
        if s.way=='shuffled': thing=torch.randint(0,3,thing.shape,generator=s.g,device=DEV)
        x=s.V[s.v[t],s.w[t,thing],torch.randint(0,9,(len(t),),generator=s.g,device=DEV)]; s.k[t]+=1; s.m[t]+=(x-s.m[t])/s.k[t][:,None]; x=x-s.m[t]*(s.k[t]>=2)[:,None]; x=1.4*F.normalize(x,dim=1); return x*(s.way!='silent')
@torch.no_grad()
def live(where,n,sheet,op,legsfile,brain,way):
    l=Lg.Legs().to(DEV); l.load_state_dict(torch.load(legsfile,map_location=DEV)); p=J.load([brain]) if way!='called' else J.load([brain])
    if where=='card':
        from room import Room; w=Room(n,sheet,dark=32,change=(10**6,10**6+1)); g=torch.Generator(device=DEV).manual_seed(sheet+9)
        def change(j): w.role=(w.role+1+torch.randint(0,2,(n,1),generator=g,device=DEV))%3; w.val=w.table[w.role]
    else:
        from grow9 import room; import pair10 as P; w=room(n,sheet,'color'); change=lambda j: P.change(w,'color',sheet+1000+j)
    food=lambda: (torch.as_tensor(w.role,device=DEV)==0).float().argmax(1); b=Lg.Being(p,op,[l],n,way=='wiped'); who=Person(n,sheet+77,way); hit1=[];again=[]; got=None; named=torch.zeros(n,3,dtype=torch.bool,device=DEV); nm=[]
    for t in range(768):
        if t and t%96==0:
            if got is not None: hit1.append(got==1); again.append(got!=0)
            change(t//96-1); f=food(); al=torch.as_tensor(w.alive,device=DEV).bool(); q=al.nonzero()[:,0]; b.moment(q); b.snd[q]=who.say(q,f[q]); b.lmp[q]=1.; b.need[q]=True; got=torch.zeros(n,dtype=torch.long,device=DEV); nm.append(named[who.i,f])
        x=b.see(w.picture(),w.store,w.body())
        if way=='called' and got is not None:      # the ceiling: one who always wishes the called thing, on these legs
            m=(b.hues[:,:,None]*Lg.eye8.unit(torch.as_tensor(w.col,device=DEV))[:,None]).sum(3).argmax(2); sc=(m==food()[:,None])&b.know; b.wish=torch.where(sc.any(1),sc.float().argmax(1),b.wish); x=b.see(w.picture(),w.store,w.body()); b.wish=torch.where(sc.any(1),sc.float().argmax(1),b.wish)
        a,_,_=b.step(x); r,h,_=w.step(a); b.feel(a,h,r,w.col); q=(h>=0).nonzero()[:,0]
        if len(q): b.snd[q]=who.say(q,h[q]); b.lmp[q]=0.; named[q,h[q]]=True
        if got is not None: f=food(); got=torch.where((got==0)&(h>=0),torch.where(h==f,1,2),got)
    hit1.append(got==1); again.append(got!=0); H=torch.stack(hit1).float(); N=torch.stack(nm).float()
    if hasattr(w,'pool'): w.pool.shutdown()
    return H.mean().item(),(H*N).sum().item()/N.sum().item(),torch.stack(again).float().mean().item(),torch.as_tensor(w.alive).float().mean().item()
if __name__=='__main__':
    where,n,sheet,op=ARG[0],int(ARG[1]),int(ARG[2]),int(ARG[3]); ways=__import__('os').environ.get('WAYS','true silent shuffled wiped').split(); print(where,'sheet',sheet,n,'lives | first met after a call was the called thing: of all calls, of calls whose name it had heard | met anything after a call | alive at the end',flush=True)
    for q in ARG[4:]:
        lf,br=q.split(':',1)
        for way in ways: print(br.split('/')[-1],f'{way:9s}',' '.join('%.3f'%v for v in live(where,n,sheet,op,lf,br,way)),flush=True)
