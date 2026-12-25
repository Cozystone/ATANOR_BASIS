"""probe (12-25, night): a sixth ear for the joined memory that hears what the core itself holds in mind (a learnt projection of its state), so that an episode is stamped and asked by thought too.  Six infants from the same three brains, the same lives and dice: 0..2 with the ear, 3..5 with it held shut.  Plain torch, slow.  python tmp/mind.py TAG UPDATES LIVES FROM"""
import sys, os, time; ARG=sys.argv[1:]; sys.argv=sys.argv[:1]+['-']; sys.path[:0]=['fast9','.']
import torch, inspect, anyroom as Y, roomR as R, infant2 as I
J=Y.J; DEV=Y.DEV; src=inspect.getsource(J.beat)
def r(a,b,n=1):
    global src; assert src.count(a)==n,(src.count(a),a[:70]); src=src.replace(a,b)
r("def joined(thing, near_, place, lamp_, tone, before_):","def joined(thing, near_, place, lamp_, tone, before_, held_):")
r("return u_ / ((u_ ** 2)","u_ = u_ * (1 + p['bank.mindear'].sigmoid()[:, None, :, None] * p['bank.may'][:, None, None, None] * (torch.tanh(ein(held_, p['bank.mind'])).view(M, n, GB, CB) - 1)); return u_ / ((u_ ** 2)")
r("lampw, tonew, fe_)","lampw, tonew, fe_, st[0])",2); r("lampl, sound, ctx_)","lampl, sound, ctx_, h)",2)
exec(src,J.__dict__)
torch.cuda.set_per_process_memory_fraction(float(os.environ.get('SHARE','.2'))); TAG,UPS,N,frm=ARG[0],int(ARG[1]),int(ARG[2]),ARG[3]; OP=1901858568; S=(4283,4284,4285); p=J.load([frm.replace('SEED',str(s)) for s in S+S]); M=6; g=torch.Generator(device=DEV).manual_seed(5); mw=.25*torch.randn(3,192,176,generator=g,device=DEV); p['bank.mind']=torch.cat([mw,mw]); p['bank.mindear']=torch.full((M,16),-1.5,device=DEV); MAY=torch.tensor([1.]*3+[0.]*3,device=DEV)
P={k:v.clone().requires_grad_(True) for k,v in p.items()}; m1={k:torch.zeros_like(v) for k,v in P.items()}; m2={k:torch.zeros_like(v) for k,v in P.items()}; it=0; LOG=open(f'trial/{TAG}.out','a')
def say(*x): s=' '.join(map(str,x)); print(s,flush=True); LOG.write(s+'\n'); LOG.flush()
full=lambda: {**P,'bank.may':MAY}
def gae(Rw,V,mk,gam=.95,lam=.95):      # V: M T n; mk alive before the look
    T=Rw.shape[1]; adv=torch.zeros_like(Rw); nx=torch.zeros_like(Rw[:,0]); 
    for t in reversed(range(T)): al=mk[:,t+1] if t+1<T else torch.zeros_like(nx); d=Rw[:,t]+gam*(V[:,t+1] if t+1<T else 0)*al-V[:,t]; nx=d+gam*lam*nx*al; adv[:,t]=nx
    return adv
def look(tag):
    with torch.no_grad():
        q=full(); a=Y.lives(q,[('2',400)],OP,881,True,floors=(.2,))['2'][0]; b=Y.lives(q,[('2',400)],OP,881,False,floors=(.2,))['2'][0]; out=[f'{tag} held pairs',' '.join('%.2f'%v for v in a),'| lived',' '.join('%.2f'%v for v in b)]
        for nm,kd in (('kind x sound-1*',(0,8)),('place x sound-1',(1,8)),('place x lamp-1*',(1,7)),('kind x lamp-1',(0,7)),('kind x mod4*',(0,5)),('place x lamp',(1,1))): R.Wr.only=kd; v=Y.lives(q,[('2',200)],OP,5,True,floors=(.2,))['2'][0]; out.append(f'| {nm} '+' '.join('%.2f'%x for x in v))
        R.Wr.only=None; say(time.strftime('%H:%M'),*out,'| ear',' '.join('%.2f'%v for v in P['bank.mindear'][:3].sigmoid().amax(1)))
look('start'); t0=time.time()
for u in range(1,UPS+1):
    with torch.no_grad(): _,Z=Y.lives(full(),[('2',N)],OP,770000+u,act=True,floors=(0.,.2),rec=True); X,a,LP,V,Rw,mk,*_=Z; mk=(mk&1).float(); adv=gae(Rw,V,mk); ret=adv+V; s=lambda x:x.sum((1,2),keepdim=True); mu=s(adv*mk)/s(mk); adv=(adv-mu)/((s((adv-mu)**2*mk)/s(mk)).sqrt()+1e-6); a=a.long()
    for _ in range(3):
        for q in torch.randperm(N,device=DEV).chunk(max(1,N//int(os.environ.get('PART','96')))):
            torch.cuda.empty_cache() if u==1 else None
            n=len(q); f=full(); st=J.fresh(M,n,opts=OP); x_=X[:,:,q].float(); loss=0.; c=mk[:,:,q].sum((1,2)).clamp(min=1)
            for t in range(64):
                x=x_[:,t]; lg,v,_,st=J.beat(f,x[...,:24].view(M,n,3,8),x[...,32],x[...,33],x[...,24:32],x[...,34:51],st,OP); lp=lg.log_softmax(2); l=lp.gather(2,a[:,t][:,:,q].unsqueeze(2) if a.dim()==4 else a[:,t][:,q][...,None])[...,0]; ra=(l-LP[:,t][:,q]).exp(); A_=adv[:,t][:,q]; k=mk[:,t][:,q]
                loss=loss+((-torch.minimum(ra*A_,ra.clamp(.8,1.2)*A_)+.5*(v-ret[:,t][:,q])**2+ENT*(lp.exp()*lp).sum(2))*k).sum(1)/c if (ENT:=float(os.environ.get('ENT','.01'))) is not None else 0
            G=torch.autograd.grad(loss.sum(),list(P.values()),allow_unused=True); it+=1
            with torch.no_grad():
                G=[torch.zeros_like(w) if z is None else z for z,w in zip(G,P.values())]; nr=sum((z.reshape(M,-1)**2).sum(1) for z in G).sqrt(); sc=(1/(nr+1e-6)).clamp(max=1.)
                for (k_,w),z in zip(P.items(),G): z=z*sc.view(-1,*[1]*(z.dim()-1)); m1[k_].lerp_(z,.1); m2[k_].mul_(.999).addcmul_(z,z,value=.001); w-=.0006*(m1[k_]/(1-.9**it))/((m2[k_]/(1-.999**it)).sqrt()+1e-8)
    if u==1: say('first update %.0f s, memory %.1f GB'%(time.time()-t0,torch.cuda.max_memory_allocated()/1e9))
    if u%10==0: look(f'{u}'); torch.save({k:v.detach().cpu() for k,v in P.items()},f'out/snap/{TAG}.pt')
