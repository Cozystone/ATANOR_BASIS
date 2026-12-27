"""No new part (12-28): the child's own brain simply goes on learning while it lives, by the very lesson it was reared with, from its own two minutes only.  Reared brains stood still once grown; a person's never does.  Does it then find its way better?  python stay.py CHILD WANT_SEED N RATE STEPS,STEPS"""
import sys,copy,time,pickle,torch,numpy as np; from strokes import Strokes,lessons,wants; from brain import guess; O='D:/ATANOR-experiments/world-first/out/'; torch.cuda.set_per_process_memory_fraction(.5); torch.manual_seed(0)
base=Strokes().cuda(); base.load_state_dict(torch.load(O+sys.argv[1]+'.pt',weights_only=True)); X=pickle.load(open(O+f'want_{sys.argv[2]}.pkl','rb'))[:int(sys.argv[3])]; rate=float(sys.argv[4]); marks=[int(x) for x in sys.argv[5].split(',')]; R={k:[] for k in [0]+marks}; t0=time.time()
def past(m,e,a,d,T=80):
    """the life once through as it is; where every 80 looks began"""
    n=len(e)//T; H,M,Wa=[],[],[]; h=m.fresh(1,'cuda'); mem=m.start(1,'cuda')
    with torch.no_grad(),torch.autocast('cuda',torch.bfloat16):
        for s in range(0,n*T,T): H.append(h); M.append({k:v.clone() for k,v in mem.items()}); Wa.append(e[s-1] if s else e[0]); v,w=m.sense(e[s:s+T],a[s:s+T],e[s-1] if s else None); y,h=m.live(v,w,h,did=d[s:s+T]); h=h.float(); mem=m.keep(m.lay(mem,y,v,d[s:s+T]))
    return torch.cat(H,1),{k:torch.cat([x[k] for x in M],1) for k in M[0]},torch.cat(Wa)
for i,x in enumerate(X):
    E,A,D,five=x[:4]; e,a,d=torch.from_numpy(E).cuda()[:,None],torch.from_numpy(A).cuda()[:,None],torch.from_numpy(D).cuda().long()[:,None]; T=80; n=len(e)//T; m=copy.deepcopy(base); r=lambda: R_(m,x); R_=lambda m,x: wants(m,[x],960,16,2,how='plain'); R[0].append(r()); cut=lambda z:z[:n*T,0].view(n,T,*z.shape[2:]).transpose(0,1); e2,a2,d2=cut(e),cut(a),cut(d); nx=torch.cat([d[1:],d[-1:]]); w2=cut(nx); f5=torch.from_numpy(five).cuda().long().expand(T,n,5)
    opt=torch.optim.AdamW(m.parameters(),rate,betas=(.9,.98),weight_decay=0); m.train(); H,M,Wa=past(m,e,a,d)
    for u in range(marks[-1]):
        with torch.autocast('cuda',torch.bfloat16): v,b=[torch.cat(z) for z in zip(*[m.sense(e2[t:t+20],a2[t:t+20],e2[t-1] if t else Wa) for t in range(0,T,20)])]; y,_=m.live(v,b,H,did=d2); tr=m.lay(M,y,v,d2); z=m.about(y,w2,tr)
        l,_=guess(m,z.float(),v.float(),b.float())
        with torch.autocast('cuda',torch.bfloat16): c,_=lessons(m,y,v,d2,w2,f5,tr)
        opt.zero_grad(set_to_none=True); (l.mean()+c).backward(); g=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        if torch.isfinite(g): opt.step()
        if u+1 in R: R[u+1].append(r())
    if i%20==19 or i+1==len(X): q={k:np.array(v) for k,v in R.items()}; print(i+1,'lives; wanted moment after so many lessons of its own life:',{k:round(float(v.mean()),3) for k,v in q.items()},'| gain',{k:'%+.3f+-%.3f'%((v-q[0]).mean(),(v-q[0]).std()/len(v)**.5) for k,v in q.items() if k},f'| {time.time()-t0:.0f} s',flush=True)
