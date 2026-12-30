"""THE JUDGE (na, not the lead): did DEATH choose the likings ?  Nothing is learnt here, nobody inherits, no arrow turns.
Arrows of several kinds are put into fresh bodies that live side by side in one world with one brain whose links stand still:
  left by death (living at the end of born) | left by lot (living at the end of lot) | never sorted (drawn now) | the first ones turned round (minus) | never sorted, again: against the other never sorted it must come out at 1, else the judge itself is not to be trusted
Seats are given by lot, one kind a seat for the whole reading ; every birth in a seat draws one arrow of its kind evenly.  Done once with born's brain and once with lot's: each brain is at home with its own arrows, so only what holds in BOTH counts.
BARS, written before any outcome (12-31, 04:4x KST):
  CHOSEN    in both brains bodies with arrows left by death live longer than those left by lot, and the whole span (95 in 100, drawn over bodies) lies above 1
  NOT HOME  if it holds only in born's brain, that brain is merely used to its own arrows: death chose nothing we can show
  NEEDS     it counts as knowing a need only if they also sip or eat more A THOUSAND DOINGS (not a life: who lives longer sips more anyway)
  One pair of lives is ONE throw, however many bodies are read ; the word "death chose" needs two throws.
python transplant.py PORT DOINGS_A_BODY BORN.pt LOT.pt [SEED]      env DEV OUT"""
import sys,os,json,torch,numpy as np; HERE=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[HERE+'/..',HERE]; from door import *; from child import canvas,eyeof; from born import Brain,D,NAMES,unit
PORT,T,FA,FB=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4]; SEED=int(sys.argv[5]) if len(sys.argv)>5 else 0; dev=os.environ.get('DEV','cuda'); rng=np.random.default_rng(1000+SEED); torch.manual_seed(1000+SEED); fa,fb=[torch.load(f,map_location=dev,weights_only=False) for f in(FA,FB)]
K=['left by death','left by lot','never sorted','death turned round','never sorted, again']; za,zb=fa['Z'].float(),fb['Z'].float(); sets=[za,zb,unit(torch.randn(4096,D,device=dev)),-za,unit(torch.randn(4096,D,device=dev))]
print('TRANSPLANT',sys.argv[1:],'| forms',fa['argv'][2],fb['argv'][2],'| lines alive',len(set(np.asarray(fa['line']).tolist())),len(set(np.asarray(fb['line']).tolist())),f"| mean arrow length {float(za.mean(0).norm()):.2f} {float(zb.mean(0).norm()):.2f}, angle between the two means {float(torch.cosine_similarity(za.mean(0),zb.mean(0),dim=0)):+.2f}",flush=True); assert fa['argv'][2]=='born' and fb['argv'][2]=='lot','first file must be born, second lot'
d=Door(PORT); N=d.N; F4=('sips','meals','woke','moves'); OUT={}
for home,f in (("born's brain",fa),("lot's brain",fb)):
    B=Brain(f['H']).to(dev); B.load_state_dict({k:(v.float() if v.is_floating_point() else v) for k,v in f['brain'].items()}); B.eval(); V=eyeof(N,dev,SEED+5); kind=rng.permutation(np.arange(N)%len(K)); Z=torch.zeros(N,D,device=dev); h=torch.zeros(N,B.H,device=dev); a=torch.full((N,),43,device=dev); live=np.zeros(N); C={k:np.zeros(N) for k in('n','dead')+F4+('food0','drink0','energy0','other')}; ages=[]
    def birth(w):
        for i in w: s=sets[kind[i]]; Z[i]=s[int(rng.integers(len(s)))]
        j=torch.from_numpy(np.asarray(w)).to(dev); h[j]=0; a[j]=43; V.eye.reset(j)
    # every seat starts with whatever body stands there ; what is lived before its first death is not counted, so that nobody profits from the body before
    birth(np.arange(N)); pic,x,o=d.now; o=o.copy()
    for t in range(T):
        with torch.no_grad(): e,at=V.look(canvas(pic,dev)); l,_,h=B.step(B.see(e,at,a),h,Z)
        h=h.float().clone(); a=torch.multinomial(l.float().softmax(1),1)[:,0]; act=a.cpu().numpy(); pic,x,q=d.do(act); q=q.copy(); gone=x>0; c=live>0; C['n'][c]+=1; same=c&~gone&(live>1); C['sips'][same]+=q[same,2]>o[same,2]+.5; C['meals'][same]+=q[same,1]>o[same,1]+.5; C['woke'][same]+=(o[same,5]>.5)&(q[same,5]<.5); C['moves'][same]+=np.abs(q[same,17:19]-o[same,17:19]).sum(1)>0; live[c]+=1
        for i in np.flatnonzero(gone):
            if c[i] and x[i]==1:
                C['dead'][i]+=1; ages.append((int(kind[i]),float(q[i,7]))); z=[n for n,k in(('food0',1),('drink0',2),('energy0',3)) if q[i,k]<=0]; [C[n].__setitem__(i,C[n][i]+1) for n in z or ['other']]
            live[i]=1
        if gone.any(): birth(np.flatnonzero(gone))
        o=q
    def ratio(n,m,g,w=None): w=np.ones(N) if w is None else w; k=kind==g; return (C[n][k]*w[k]).sum()/max(1e-9,(C[m][k]*w[k]).sum())
    R={}; print(f'\n{home}, links still, {T} doings a body, {N} bodies',flush=True); boots=[rng.multinomial(N,np.ones(N)/N).astype(float) for _ in range(2000)]
    for g,k in enumerate(K):
        L=ratio('n','dead',g); R[k]=dict(life=L,lives=int(C['dead'][kind==g].sum()),**{n:1000*ratio(n,'n',g) for n in F4},**{n:ratio(n,'dead',g) for n in('food0','drink0','energy0','other')}); r=R[k]; print(f"  {k:19s} a life lasts {L:5.0f} ({r['lives']} lives) | in 1,000 doings: sips {r['sips']:.2f} meals {r['meals']:.2f} wakes {r['woke']:.2f} steps {r['moves']:.0f} | at death stood at nothing: drink {r['drink0']:.2f} food {r['food0']:.2f} energy {r['energy0']:.2f} none {r['other']:.2f}",flush=True)
    for i,j in((0,1),(0,2),(1,2),(3,2),(4,2)):
        b=np.array([ratio('n','dead',i,w)/max(1e-9,ratio('n','dead',j,w)) for w in boots]); lo,hi=np.quantile(b,(.025,.975)); R[f'{K[i]} / {K[j]}']=(R[K[i]]['life']/R[K[j]]['life'],lo,hi); s=[ratio(n,'n',i,w)-ratio(n,'n',j,w) for n in('sips','meals') for w in boots[:500]]; s=np.array(s).reshape(2,-1); print(f"  {K[i]} against {K[j]}: life x{R[f'{K[i]} / {K[j]}'][0]:.2f} ({lo:.2f} to {hi:.2f}) | more sips in 1,000 {1000*s[0].mean():+.2f} ({1000*np.quantile(s[0],.025):+.2f} to {1000*np.quantile(s[0],.975):+.2f}), meals {1000*s[1].mean():+.2f} ({1000*np.quantile(s[1],.025):+.2f} to {1000*np.quantile(s[1],.975):+.2f})",flush=True)
    OUT[home]=R
key=f'{K[0]} / {K[1]}'; a_,b_=[OUT[h][key] for h in("born's brain","lot's brain")]; print('\nVERDICT of this one throw:','DEATH CHOSE: longer lives in both brains' if a_[1]>1 and b_[1]>1 else 'only at home: not shown that death chose' if a_[1]>1 else 'not shown that death chose',f'(x{a_[0]:.2f} from {a_[1]:.2f} ; x{b_[0]:.2f} from {b_[1]:.2f})'); json.dump(OUT,open(f"{os.environ.get('OUT',HERE)}/transplant_{os.path.basename(FA)[:-3]}_{os.path.basename(FB)[:-3]}_{SEED}.json",'w')); print('END',flush=True)
