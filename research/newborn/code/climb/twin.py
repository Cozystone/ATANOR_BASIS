"""TWINS OF loop.py (na): what of the height is in her LINKS, what in the LIST kept beside them, what in the things on the bench.  Reads loop.py as it stands and changes it only in memory ; loop.py itself is not touched.
python climb/twin.py FILE.pt|birth CUT BENCH ACTS SEED      FILE: go on from the end of that life ; birth: from the first moment
 CUT   full      nothing cut
       wiped     links and memory born anew, the list kept                    (is it the list that climbs?)
       roadcut   links and memory kept, the wishes kept, but not what each was made of      (does her own foresight know the way?)
       dice      everything kept, the hand thrown by lot                      (does the list climb with any hand?)
       trueroad  nothing cut, but every kept road put right from the place's own law (a look behind the curtain, for finding a cause only)
       both      links, memory and list born anew                             (the wiped twin of the ruler)
       noroad    (birth) no roads are ever kept
       flat      (birth) a list of all looks: no proving, no youngest, no restlessness
 BENCH kept | raw        LEARN=0: links stand still ; STIR=.99: restlessness held there whatever happens ; RESTLESS=5: goes on as restless as after 5 TAU without a child (0: as if one had just grown up)"""
import sys,os,ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000); H='D:/ATANOR-experiments/newborn/climb'; sys.path[:0]=[H]
F_,CUT,BENCH,ACTS,SEED_=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),sys.argv[5]; os.environ.setdefault('DEV','cpu'); os.environ.setdefault('SEE','100' if F_!='birth' else '1000'); import torch
if F_!='birth': z=torch.load(F_,map_location='cpu',weights_only=False); os.environ.setdefault('WORLD',z['argv'][3])
else: os.environ.setdefault('WORLD','1')
if CUT=='dice': os.environ['BETA']='0'
if CUT=='flat': os.environ.update(TEST='0',REST='0',YOUNG='0',CAP='9999')
if os.environ.get('LEARN','1')=='0': os.environ['K']='0'
sys.argv=['loop.py','twin','loop',SEED_,str(ACTS)]; s=open(H+'/loop.py',encoding='utf-8').read()
def rep(a,b,c=1):
    global s
    assert s.count(a)==c,('loop.py has changed, twin.py no longer fits',s.count(a),a[:60]); s=s.replace(a,b)
rep('for t in range(STEPS):','''T0=0; er=torch.tensor(0.); RALL={}
if F_!='birth':
    c=torch.load(F_,map_location=dev,weights_only=False); P.back(c['place'])
    if BENCH=='raw': P.gr[:]=0; P.ki=torch.randint(4,P.ki.shape,generator=P.g); P.hg[:]=-1
    if CUT!='both': Lk,Pa,St,Fo,Bo,Hit,Gr=c['wishes']; Lk,St,Fo=Lk.cpu(),St.cpu(),Fo.cpu()
    if CUT in('wiped','both'): Bo=[0]*Q; KID=[0]*Q
    else:
        B.load_state_dict(c['brain']); O.load_state_dict(c['old']); X=c['X'].to(dev); A=c['A'].to(dev); T0=c['t']; u=T0-256; KID=list(Bo); lastp=u-int(float(os.environ.get('RESTLESS','0'))*TAU)
        ks=torch.arange(MEM); ta=(T0-1-((T0-1-ks)%MEM)); o_=ta.argsort(); V_=X[:,:,:D].float().cpu()[:,o_]; ta=ta[o_]; ch=(V_[:,1:]-V_[:,:-1]).abs().sum(-1)>.1
        for i in ((St==1)|(St==2)).nonzero()[:,0].tolist():
            z_=(((V_[:,1:]-Lk[i]).abs().sum(-1)<.1)&ch).nonzero(); Ev[i]=[(int(b_),int(ta[int(k_)+1])) for b_,k_ in z_[torch.randperm(len(z_))[:16]]]
    if CUT=='roadcut': Pa=[-1]*Q
    if CUT=='trueroad':
        kd=lambda i:int((P.look[Gr[i]].cpu()-Lk[i]).abs().sum(1).argmin()); al=[i for i in range(Q) if St[i]>0]; at={(Gr[i],kd(i)):i for i in al}; old_=list(Pa)
        for i in al: Pa[i]=at.get((Gr[i]-1,int(P.out[Gr[i]-1].argsort()[kd(i)])),-1) if Gr[i]>0 else -1
        print('  roads put right:',sum(old_[i]!=Pa[i] for i in al),'of',len(al))
    with torch.no_grad(): lg=c['wishes'][0][c['wishes'][2]>0].to(dev); mx=lg+lg[torch.randperm(len(lg))]; mx=mx/mx.norm(dim=1,keepdim=True).clamp(min=1e-6)*D**.5; ref=float(strange(mx).mean())
    x=P.see(); prev=x[:,:D].clone(); START_=P.best().float().mean().item()
for t in range(T0,T0+STEPS):''')
if 'STIR' in os.environ: rep("stir=(1-math.exp(-(u-lastp)/TAU) if REST else 0.) if FORM=='loop' else","stir=float(os.environ['STIR']) if FORM=='loop' else")
if CUT=='noroad': rep("Pa[i]=j if j>=0 else (base[b] if t-bt[b]<=2*BEY and base[b]>=0 and St[base[b]]>0 else -1)","Pa[i]=-1")
rep("def tell(b,won):","WHO={}\ndef tell(b,won):\n    a_=WHO.setdefault((Gr[cur[b]],cur[b],int(St[cur[b]]),Gr[Pa[cur[b]]] if Pa[cur[b]]>=0 else None),[0,0]); a_[0]+=won; a_[1]+=1")
rep("rung.clear();","[RALL.__setitem__(k,[RALL.get(k,[0,0])[0]+v[0],RALL.get(k,[0,0])[1]+v[1]]) for k,v in rung.items()]; rung.clear();")
rep("print(f\"{t+1:6d}","(lambda *a,**k: None)(f\"{t+1:6d}"); rep("print('        rung","(lambda *a,**k: None)('        rung"); s=s[:s.index("json.dump(dict(log=LOG")]; s=s.replace("print('LOOP'","(lambda *a,**k: None)('LOOP'")
s+='''
g_=sorted(set(k[0] for k in RALL)); print(f"{os.path.basename(F_):16s} {CUT:8s} bench {BENCH:4s} learning {'off' if K==0 else 'on '} seed {SEED} world {os.environ['WORLD']} | at hand, every {SEE} acts: "+' '.join(f"{r['hand']:.2f}" for r in LOG)+f" | front {max((r['front'] for r in LOG[-3:]),default=0)} | one rung up, reached: "+' '.join(f"{g}:{RALL[(g,True)][0]/RALL[(g,True)][1]:.2f}" for g in g_ if RALL.get((g,True),[0,0])[1]>=20)+f" | wishes {int((St==2).sum())}, proved {sum(r['proved'] for r in LOG)}, left for want of room {sum(r['worn'] for r in LOG)} | {time.time()-t0:.0f} s",flush=True)
print('   aimed at most, (grade, cell, state, grade of its forebear): reached of tries: '+' | '.join(f'{k}: {v[0]} of {v[1]}' for k,v in sorted(WHO.items(),key=lambda z:-z[1][1])[:7]),flush=True)
'''
exec(compile(s,'loop.py in twin.py','exec'))
