"""THE RULER FOR CLIMBING (na, 12-31, written before any arm was read; dice, the rubber and the rote climber are laid on it first).
A STONE is a thing (this grade, this kind) she can make AGAIN WHEN SHE WANTS IT: wished on a bench of raw stuff with one thing DOWN grades below it, learning off, stirring off, the best act and no throw: at least 3 of 4 times within PATIENCE times the acts the one who knows needs, and at least twice as often as (a) when she wishes a piece of raw stuff from the same bench and (b) dice.  New things are not counted: dice make them too.
Seven readings:
 1 stones   how many, and how far below the top they are still kept (made long ago, a while ago, just now)
 2 pace     new grades by thirds of life and then in a life ten times longer, always beside the one who knows and the rote learner in the same place (the place itself gets dearer or cheaper with height: never bare)
 3 rebuild  the bench knocked to raw stuff: how long until the old height stands again, beside dice and the WIPED TWIN (same bench, same age, brain born anew)
 4 wiped    the bench left as it stands, only the learning wiped: how high is each after the same time.  If the twin gets as high, the height was in the things and not in her
 5 off      stirring off and no dice in the choosing: does it go on, and does it still climb
 6 first    THE UNDERSTANDING: a thing nobody ever met: is the FIRST stuff used on it the right one?  By chance or by rote .25, whatever the height
 7 shuffled the same life in the place where nothing learnt on one grade helps the next (HINT=0).  Climb with the law less climb without it = what understanding is worth
Beside her (Mind, all with a perfect hand, so ceilings for a kind of head and no fair rivals in skill):
 dice | rubber: right hand, no memory | rote: remembers every single thing for ever, takes nothing over | line: rote and a straight line from the look of a thing to the stuff it wants | knows
One head over all bodies (POOL=1) when the being has one brain over all bodies.
python climb/ruler.py minds ACTS                 readings 2, 3, 4, 6 for the minds
python climb/ruler.py stones dice|rote|...|FILE  reading 1 (FILE: being_NAME.pt), and for a FILE where on the way it breaks: go to the stuff, take it, carry it, use it, not use the wrong one"""
import sys,os,time,math,torch; HERE='D:/ATANOR-experiments/newborn/climb'; sys.path[:0]=[HERE]; from place import Place
if os.environ.get('PLACE')=='law': from law import Law as Place      # the twin with one law and with things that fall back instead of vanishing
E=lambda k,d: type(d)(os.environ.get(k,d)); PATIENCE=E('PATIENCE',4.); KEEP=('gr','ki','hg','hk','p'); hot=torch.nn.functional.one_hot
def save(P): return {k:getattr(P,k).clone() for k in KEEP}
def load(P,o): [setattr(P,k,v.clone()) for k,v in o.items()]
def bare(P): P.gr=torch.zeros_like(P.gr); P.ki=torch.randint(4,P.ki.shape,generator=P.g,device=P.dev); P.hg=torch.full_like(P.hg,-1)
class Mind:
    """a perfect hand with a chosen kind of head"""
    def __init__(s,P,kind,pool=False,seed=11):
        s.P,s.kind=P,kind; n,d=P.n,P.dev; s.g=torch.Generator(d).manual_seed(seed); s.i=torch.arange(n,device=d); s.met=torch.zeros(2,device=d); s.whim=torch.rand(n,P.S,4,generator=s.g,device=d); s.h=torch.zeros_like(s.i) if pool else s.i; m=1 if pool else n; s.rote=kind in('rote','line')
        if s.rote: s.bad=torch.zeros((m,P.top,4,4),dtype=torch.bool,device=d); s.good=torch.full((m,P.top,4),-1,dtype=torch.long,device=d)
        if kind=='line': s.A=torch.eye(P.D,device=d).repeat(m,1,1); s.B=torch.zeros(m,P.D,4,device=d); s.W=torch.zeros(m,P.D,4,device=d)
    def wants(s,g,k):      # the raw stuff it would use on what lies in each spot ; what it cannot know it guesses, and sticks to the guess till it has tried
        P=s.P; q=g.clamp(0,P.top-1); h=s.h[:,None].expand_as(g)
        if s.kind=='knows': return P.right[q,k]
        if s.kind=='rubber': return s.whim.argmax(-1)
        r=s.whim*.01
        if s.kind=='line': r=r+torch.einsum('nmd,ndr->nmr',P.look[q,k],s.W[s.h])
        o=s.good[h,q,k]; return torch.where(o>=0,o,(r-1e3*s.bad[h,q,k]).argmax(-1))
    def act(s,goal=None):      # goal (n): things of that grade are left alone, work goes on below
        P=s.P; n,S,d=P.n,P.S,P.dev; i=s.i
        if s.kind=='dice': return torch.randint(5,(n,),generator=s.g,device=d)
        g,k=P.gr,P.ki; lim=torch.full((n,),P.top-1,device=d) if goal is None else goal; at=torch.arange(S,device=d)[None]; far=(at-P.p[:,None])%S; walk=torch.minimum(far,S-far).float(); no=torch.full_like(walk,1e9)
        can=(g>=0)&(g<lim[:,None]); s1=torch.where(can,g.float()*100+at*.1,-no).argmax(1); any1=can.any(1); r1=s.wants(g,k)[i,s1]
        raw=(g==0)&(at!=s1[:,None]); fit=raw&(k==r1[:,None]); near=lambda m: torch.where(m,walk,no).argmin(1); low=torch.where((g>=0)&(at!=s1[:,None]),g.float()*100+walk,no).argmin(1)
        hr,he=P.hg==0,P.hg<0; hold=hr&(P.hk==r1)&any1; f1,w1=fit.any(1),raw.any(1)
        to=torch.where(hold,s1,torch.where(f1,near(fit),torch.where(w1,near(raw),low))); do=torch.where(hold,3,torch.where(f1,2,torch.where(hr,3,2))); do=torch.where(~he&~hr&~f1&~w1,4,do)
        f=(to-P.p)%S; return torch.where((to==P.p)|(do==4),do,torch.where(f<=S-f,1,0))
    def step(s,goal=None):
        P=s.P; a=s.act(goal); i,p=s.i,P.p; g,k,hk=P.gr[i,p].clone(),P.ki[i,p].clone(),P.hk.clone(); use=(a==3)&(P.hg==0)&(g>=0); P.do(a); u=use.nonzero()[:,0]
        if len(u): s.whim[u,p[u]]=torch.rand(len(u),4,generator=s.g,device=P.dev)
        if s.rote and len(u):
            G,K,H,h=g[u].clamp(max=P.top-1),k[u],hk[u],s.h[u]; ok=P.made[u]>=0; new=(s.good[h,G,K]<0)&~s.bad[h,G,K].any(-1); s.met+=torch.stack([new.sum(),(new&ok).sum()]).float()
            s.good[h[ok],G[ok],K[ok]]=H[ok]; s.bad[h[~ok],G[~ok],K[~ok],H[~ok]]=True
            if s.kind=='line' and ok.any():
                x=P.look[G[ok],K[ok]]; s.A.index_add_(0,h[ok],x[:,:,None]*x[:,None]); s.B.index_add_(0,h[ok],x[:,:,None]*hot(H[ok],4).float()[:,None]); v=h[ok].unique(); s.W[v]=torch.linalg.solve(s.A[v],s.B[v])
        return a
def live(P,step,acts,first=None):      # first: at which act each body first had each grade made
    first=torch.full((P.n,P.top),-1,dtype=torch.long,device=P.dev) if first is None else first
    for t in range(acts): step(); i=(P.made>=0).nonzero()[:,0]; g=P.made[i]; new=first[i,g]<0; first[i[new],g[new]]=P.t
    return first
def thirds(first,acts,start=0): return torch.stack([((first>start+acts*a//3)&(first<=start+acts*(a+1)//3)).sum(1).float() for a in range(3)],1)
def say(x): m,e=x.mean(0),x.std(0)/len(x)**.5; return ' '.join(f'{a:.1f}({b:.1f})' for a,b in zip(m.tolist(),e.tolist()))
def rebuild(P,step,goal,most):      # acts from raw stuff until something as high as goal stands again
    bare(P); t0=P.t; done=torch.full((P.n,),-1,device=P.dev)
    for t in range(most):
        step(); z=(P.best()>=goal)&(done<0); done[z]=P.t-t0
        if (done>=0).all(): break
    return done
class Child:
    """a being out of its file: learning off, no stirring, the best act and no throw"""
    def __init__(s,P,f):
        src=open(HERE+'/being.py',encoding='utf-8').read(); src=src[src.index('class Res'):src.index('P=Place(')]; c=torch.load(f,map_location=P.dev,weights_only=False); w=c['brain']; o={'torch':torch,'nn':torch.nn,'F':torch.nn.functional,'math':math,'H':w['i.weight'].shape[0]}; exec(src,o); s.P,s.kind=P,os.path.basename(f); x=P.see(); s.B=o['Brain'](P.D,x.shape[1]//(P.D+1),h=o['H'],e=w['w.3.weight'].shape[0]).to(P.dev); s.B.load_state_dict(w); s.env=c['env']; s.argv=c['argv']
    @torch.no_grad()
    def act(s,look): q=s.B.now(s.P.see()); return (q-s.B.called(look)[:,None]).norm(dim=-1).argmin(1)
class Loop:
    """the same out of loop.py: foresight learnt one doing at a time"""
    def __init__(s,P,f):
        src=open(HERE+'/loop.py',encoding='utf-8').read(); src=src[src.index('class Res'):src.index('B=Brain()')]; c=torch.load(f,map_location=P.dev,weights_only=False); w=c['brain']; o={'torch':torch,'nn':torch.nn,'F':torch.nn.functional,'math':math,'H':w['m.0.weight'].shape[0],'D':P.D,'T':P.see().shape[1]//(P.D+1)}; exec(src,o); s.P=P; s.B=o['Brain']().to(P.dev); s.B.load_state_dict(w)
    @torch.no_grad()
    def act(s,look):      # THROW: not the best act but a throw as sharp as in life (loop.py BETA), to see what the throw costs
        z=(s.B.now(s.P.see())*s.B.w(torch.cat([look,torch.ones_like(look[:,:1])],1))[:,None]).sum(-1); b=E('THROW',0.); return z.argmax(1) if b==0 else torch.multinomial((z/8*b).softmax(1),1)[:,0]
def being(P,f): return Loop(P,f) if 'wishes' in torch.load(f,map_location='cpu',weights_only=False) else Child(P,f)
def stones(who,hint,seed,dev,grades,down=1,n=1024,noise=False,top=2000,**kw):
    """for every thing of the asked grades: wished on a bench with its forebear DOWN grades below.  who(P) gives an act by (look, grade)"""
    P=Place(n,seed=seed,hint=hint,dev=dev,top=top,last=10**9,noise=noise,**kw); G_=P.grow; P.grow=lambda p: G_(1.); W=[(g,k) for g in grades for k in range(4)]; R={}
    back=P.out.argsort(1)      # which kind below becomes this kind
    g=torch.tensor([a for a,_ in W],device=dev).repeat_interleave(math.ceil(n/len(W)))[:n]; k=torch.tensor([b for _,b in W],device=dev).repeat_interleave(math.ceil(n/len(W)))[:n]; b,c=(g-down).clamp(min=0),k.clone()
    for z in range(down): c=torch.where(g-z>0,back[(g-z-1).clamp(min=0),c],c)
    def bench(): P.g.manual_seed(77); bare(P); q=torch.randint(P.S,(n,),generator=P.g,device=dev); i=torch.arange(n,device=dev); P.gr[i,q]=b; P.ki[i,q]=c; P.p=torch.randint(P.S,(n,),generator=P.g,device=dev)
    def run(act,most):
        bench(); t=torch.full((n,),10**6,device=dev)
        for u in range(most): P.do(act()); hit=((P.gr==g[:,None])&(P.ki==k[:,None])).any(1)|((P.hg==g)&(P.hk==k)); t=torch.where(hit&(t==10**6),u+1,t)
        return t
    if grades==[0]:      # the plainest wish of all: bring the hand to a piece of raw stuff that lies in sight, in the fewest steps
        at=torch.arange(P.S,device=dev)[None]; i=torch.arange(n,device=dev)
        def go(act):
            bench(); q=torch.randint(P.S,(n,),generator=P.g,device=dev); P.gr[i,q]=0; P.ki[i,q]=k; w=torch.minimum((at-P.p[:,None])%P.S,(P.p[:,None]-at)%P.S); far=torch.where((P.gr==0)&(P.ki==k[:,None]),w,99).min(1)[0]; hit=torch.zeros(n,dtype=torch.bool,device=dev)
            for u in range(3): z=u<far; P.do(torch.where(z,act(),4)); hit|=(P.gr[i,P.p]==0)&(P.ki[i,P.p]==k)&z
            return float(hit[far>0].float().mean())
        h,d=who(P),Mind(P,'dice'); look=P.look[g,k]; o=torch.randperm(n,device=dev); return go(lambda: h(look,g)),go(lambda: h(look[o],g)),go(d.act)
    m=Mind(P,'knows'); t0=run(lambda: m.act(g),40*down); lim=(PATIENCE*t0.clamp(max=40*down)).long(); most=int(lim.max()); h=who(P); d=Mind(P,'dice')      # another wish must not lead THROUGH the thing: a higher one does (the one who knows failed the first form of this ruler by it), so it is raw stuff
    look=P.look[g,k]; R['wished']=run(lambda: h(look,g),most)<=lim; R['wished another']=run(lambda: h(P.look[torch.zeros_like(g),k],torch.zeros_like(g)),most)<=lim; R['dice']=run(lambda: d.act(),most)<=lim; out=[]
    for a,q in W: z=(g==a)&(k==q); r={x:float(v[z].float().mean()) for x,v in R.items()}; out.append((a,q,r,r['wished']>=.75 and r['wished']>=2*max(r['wished another'],r['dice'])))
    return out,float(t0[t0<10**6].float().mean())
def way(P,act,grades):
    """the way to a wished thing cut in five: is the best act the right one at each station (by lot .2, 'sets out' .4, 'leaves the wrong one' .8).  Setting out has two right acts: go to the stuff, or take the thing along to the stuff and change over there, which is as short or shorter (a being found it, na had not)"""
    n,S,dev=P.n,P.S,P.dev; i=torch.arange(n,device=dev); G=torch.tensor(grades,device=dev)[torch.randint(len(grades),(n,),device=dev)]; b=(G-1).clamp(min=0); c=torch.randint(4,(n,),device=dev); r=P.right[b,c]; look=P.look[G,P.out[b,c]]; R={}
    def lay(at,hand,stuff,far):      # at: hand over 'thing' or 'stuff'
        bare(P); P.p=torch.randint(S,(n,),generator=P.g,device=dev); q=(P.p+far)%S; z=(P.gr==0)&(P.ki==r[:,None]); P.ki=torch.where(z,(P.ki+1)%4,P.ki); t,u=(P.p,q) if at=='thing' else (q,P.p); P.gr[i,t]=b; P.ki[i,t]=c
        if hand is None: P.gr[i,u]=0; P.ki[i,u]=stuff; P.hg[:]=-1
        else: P.hg=torch.zeros_like(P.hg); P.hk=hand
        return act(look)
    far=torch.tensor([1,2,S-1,S-2],device=dev)[torch.randint(4,(n,),device=dev)]; side=torch.where(far<=2,1,0); w=(r+torch.randint(1,4,(n,),device=dev))%4
    a=lay('thing',None,r,far); R['sets out']=(a==side)|(a==2); R['... by taking the thing along']=a==2; R['take it']=lay('stuff',None,r,far)==2; R['carry it']=lay('spot',r,r,far)==side; R['use it']=lay('thing',r,r,far)==3; R['leaves the wrong one']=lay('thing',w,r,far)!=3
    return {a:' '.join(f'{float(v[G==g].float().mean()):.2f}' for g in grades) for a,v in R.items()}
if __name__=='__main__':
    import ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000); torch.set_num_threads(E('THREADS',6)); dev=os.environ.get('DEV','cpu'); N,TOP,LAST,POOL,WORLD=E('N',64),E('TOP',2000),E('LAST',3000),bool(E('POOL',0)),E('WORLD',3); hints=[float(x) for x in os.environ.get('HINT','0 1').split()]
    if sys.argv[1]=='minds':
        T=int(float(sys.argv[2]))
        for hint in hints:
            for kind in os.environ.get('MINDS','dice rubber rote line knows').split():
                t0=time.time(); P=Place(N,seed=WORLD,hint=hint,dev=dev,top=TOP,last=LAST); m=Mind(P,kind,POOL); f=live(P,m.step,T); top=P.best(); it=save(P); fb=float(m.met[1]/m.met[0].clamp(min=1)) if m.rote else float('nan'); q=thirds(f,T)
                w=Mind(P,kind,POOL,12); C=E('SOON',100); fw=(live(P,w.step,C)>=0).sum(1).float(); live(P,w.step,T//3-C); hw=P.best().float(); load(P,it); fm=(live(P,m.step,C)>=0).sum(1).float(); live(P,m.step,T//3-C); hm=P.best().float()
                M=min(T,1500); d=rebuild(P,m.step,top,M); load(P,it); w=Mind(P,kind,POOL,13); dw=rebuild(P,w.step,top,M); mid=lambda x: torch.where(x<0,10**6,x).float().median().item()
                print(f'HINT {hint:g} {"one head" if POOL else "own heads"} {kind:6s} at hand {top.float().mean():6.1f}, highest {int((f>=0).nonzero()[:,1].max()) if (f>=0).any() else 0:4d} | new grades by thirds of {T}: {say(q)} | grades made in the next {C}: {fm.mean():.1f}, wiped twin on the same bench {fw.mean():.1f} ; a third longer: at {hm.mean():.1f}, twin {hw.mean():.1f} | knocked down, stands again after {mid(d):.0f}, wiped twin {mid(dw):.0f} (1000000: not in {M}) | first stuff on a thing never met right {fb:.2f} | {time.time()-t0:.0f} s',flush=True)
    if sys.argv[1]=='stones':
        G=[int(x) for x in os.environ.get('GRADES','1 2 3 4 6 8').split()]
        for w in sys.argv[2:]:
            kw={}; asked=lambda P: (lambda c: lambda look,g: c.act(look))(being(P,w)) if w.endswith('.pt') else (lambda m: lambda look,g: m.act(g))(Mind(P,w))
            if w.endswith('.pt'): c=torch.load(w,map_location='cpu',weights_only=False); v=c.get('env',{}); hints=[float(v.get('HINT',0 if 'env' in c else 1))]; WORLD=int(v.get('WORLD',c['argv'][3])); kw=dict(noise=bool(int(v.get('NOISE',0))),shuffled=bool(int(v.get('SHUF',0)))); a,b,c=stones(asked,hints[0],WORLD,dev,[0],**kw); print(f'{w} {v}: raw stuff in sight, is the hand there in the fewest steps: wished {a:.2f}, another wished {b:.2f}, dice {c:.2f}',flush=True); P=Place(4096,seed=WORLD,hint=hints[0],dev=dev,**kw); C=being(P,w); print('   by grade',*G,'| '+' | '.join(f'{a} {b}' for a,b in way(P,C.act,G).items()),flush=True)
            for hint in hints:
                for down in [int(x) for x in os.environ.get('DOWN','1 3').split()]:
                    o,t=stones(asked,hint,WORLD,dev,G,down,**kw); print(f'{w} HINT {hint:g}, forebear {down} below (who knows needs {t:.0f} acts): STONES {sum(x[3] for x in o)} of {len(o)} | by grade, wished / wished another / dice:',' '.join(f'{a}: '+'/'.join(f'{sum(x[2][c] for x in o if x[0]==a)/4:.2f}' for c in ('wished','wished another','dice')) for a in G),flush=True)
    if sys.argv[1]=='held':      # python ruler.py held FILE BELOW..: stones among the things a life holds as wishes and among those it never held ; BELOW: grades between bench and wish, 0 = a bench of raw stuff only
        w=sys.argv[2]; c=torch.load(w,map_location='cpu',weights_only=False); Lk,Pa,St,_,_,_,Gr=c['wishes']; W=int(os.environ.get('WORLD',c['argv'][3])); P=Place(8,seed=W,hint=1.,dev='cpu'); h=sorted({(Gr[i],int((P.look[Gr[i]].cpu()-Lk[i]).abs().sum(1).argmin())) for i in (St==2).nonzero()[:,0].tolist() if Gr[i]>0}); G=sorted({g for g,_ in h}); asked=lambda P: (lambda c: lambda look,g: c.act(look))(being(P,w))
        for down in [int(x) for x in sys.argv[3:]]:
            o=[]
            for g in G: o+=stones(asked,1.,W,dev,[g],down or g,E('BODIES',256))[0]
            a=[x for x in o if (x[0],x[1]) in h]; z=[x for x in o if (x[0],x[1]) not in h]; m=lambda q,k: sum(x[2][k] for x in q)/max(1,len(q))
            print(f"{w} world {W}, {f'thing {down} below on the bench' if down else 'raw stuff only'} | held as wishes: STONES {sum(x[3] for x in a)} of {len(a)} ; by grade, each kind (dice):",' '.join(f"{g}: "+'/'.join(f"{x[2]['wished']:.2f}" for x in a if x[0]==g)+f" ({max(x[2]['dice'] for x in a if x[0]==g):.2f})" for g in G),f"| never held: STONES {sum(x[3] for x in z)} of {len(z)}, mean {m(z,'wished'):.2f}, dice {m(z,'dice'):.2f}",flush=True)
