"""Before birth (blueprint v3, chapters 5 and 6): one small net is shaped over very many short lives, each in a body nobody has had before.  What went better than expected becomes a little more likely (PPO, Schulman 2017; the scale that says what was expected sees the truth of the world and is thrown away at birth), and what it foresees is mended by how wrong it was.
Better or worse is one thing only: what changed because of what it did, less the effort.  Nothing is paid for newness, surprise, being right, or trembling.  The child is never told the score.
python rear.py NAME RULE SEED MINUTES [LIVES]"""
import sys,os,time,math,json,torch,torch.nn as nn,torch.nn.functional as F
from light import *
from net import Brain
PRICE=.5; GAM=.99; LAM=.95; T=int(os.environ.get('T','64')); EPO=int(os.environ.get('EPO','3')); PARTS=4; FORE=float(os.environ.get('FORE','.5')); LR=float(os.environ.get('LR','3e-4'))
class Scale(nn.Module):      # what was to be expected from here on; knows what the child does not; only for the rearing
    def __init__(s,n): super().__init__(); s.f=nn.Sequential(nn.Linear(n,384),nn.ELU(),nn.Linear(384,256),nn.ELU(),nn.Linear(256,1))
    def forward(s,x): return s.f(x)[...,0]
def logp(a,m,l): return (-.5*((a-m)*torch.exp(-l))**2-l-.9189385).sum(-1)
def main():
    name,rule,seed,mins=sys.argv[1],sys.argv[2],int(sys.argv[3]),float(sys.argv[4]); B=int(sys.argv[5]) if len(sys.argv)>5 else 2048; dev='cuda'; torch.manual_seed(seed); g=torch.Generator(dev).manual_seed(seed+1); torch.backends.cuda.matmul.allow_tf32=True
    kw=json.loads(os.environ.get('NET','{}')); w=Light(B,seed*1000+7); net=Brain(rule,**kw).to(dev); o=w.start(); S=net.born(B,dev); ns=w.secret().shape[1]; sc=Scale(NO+ns+net.h).to(dev); opt=torch.optim.Adam([{'params':net.parameters()},{'params':sc.parameters(),'lr':1e-3}],lr=LR,eps=1e-5); wins=torch.randint(20,49,(B,),device=dev,generator=g); wins=(wins*torch.rand(B,device=dev,generator=g)).long()+1; left0=wins.clone(); rs=torch.ones((),device=dev)*5; fs=torch.ones(FEEL,device=dev)*.1; t0=time.time(); up=0; lr=LR; log=open(f'out/{name}.log','a'); A=torch.zeros(12,device=dev); print(name,rule,'links',sum(p.numel() for p in net.parameters()),'lives',B,flush=True)
    while time.time()-t0<mins*60:
        O=torch.empty(T+1,B,NO,device=dev); U=torch.empty(T,B,16,device=dev); P=torch.empty(T,B,device=dev); R=torch.empty(T,B,device=dev); V=torch.empty(T+1,B,device=dev); Z=torch.empty(T+1,B,NO+ns+net.h,device=dev); S0=S; Mm=torch.empty(T,B,16,device=dev); Ll=torch.empty(T,B,16,device=dev)
        with torch.no_grad():
            for t in range(T):
                x,m,l,S=net.step(o,S); a=m+torch.exp(l)*torch.randn(B,16,device=dev,generator=g); O[t]=o; U[t]=a; P[t]=logp(a,m,l); Mm[t]=m; Ll[t]=l; Z[t]=torch.cat([o,w.secret(),x],1); o,r,e=w.step(a,turn=t%8==0); R[t]=r-PRICE*e
                ti=(w.tl>=0).float(); lim=(w.go*w.part_).sum(1)/w.part_.sum(1).clamp(min=1)/(w.go.mean(1)+1e-4); se=w.since*DT; q=torch.stack([r,e,r*ti,ti,lim*ti*(se>20),ti*(se>20),lim*ti*(se<10)*(w.kind==2),ti*(se<10)*(w.kind==2),lim*ti*(se<10)*(w.kind==1)*(w.nth>2),ti*(se<10)*(w.kind==1)*(w.nth>2),e*(w.kind==3)*(se>30),((w.kind==3)*(se>30)).float()]); A+=q.sum(1)
            O[T]=o; x=net.step(o,S,hold=True)[0]; Z[T]=torch.cat([o,w.secret(),x],1); V=sc(Z)*rs; adv=torch.zeros(T,B,device=dev); g_=0.
            for t in range(T-1,-1,-1): g_=R[t]+GAM*V[t+1]-V[t]+GAM*LAM*g_; adv[t]=g_
            ret=adv+V[:T]; rs=.95*rs+.05*ret.std().clamp(min=.3); D=O[1:,:,:FEEL]-O[:T,:,:FEEL]; fs=.98*fs+.02*(D.reshape(-1,FEEL).std(0)+.01); adv=(adv-adv.mean())/(adv.std()+1e-6); kls=[]; fl=[]
        for ep in range(EPO):
            for i in torch.randperm(B,device=dev,generator=g).chunk(PARTS):
                x,m,l,_=net(O[:T,i].transpose(0,1),S0[i]); u=U[:,i].transpose(0,1); lp=logp(u,m,l); d=lp-P[:,i].T; k=torch.exp(d); ad=adv[:,i].T; act=-torch.min(k*ad,k.clamp(.8,1.2)*ad).mean(); v=sc(Z[:T,i]); vl=((v-ret[:,i]/rs)**2).mean(); f=net.foresee(x,u.clamp(-1,1)); fo=F.smooth_l1_loss(f,(D[:,i].transpose(0,1)/fs).clamp(-8,8)); loss=act+.5*vl+FORE*fo; opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); nn.utils.clip_grad_norm_(sc.parameters(),1.); opt.step()
                with torch.no_grad(): m0,l0=Mm[:,i].transpose(0,1),Ll[:,i].transpose(0,1); kls.append((l-l0+(torch.exp(2*l0)+(m0-m)**2)/(2*torch.exp(2*l))-.5).sum(-1).mean()); fl.append(fo.detach())
        kl=torch.stack(kls).mean().item(); lr=min(lr*1.2,1e-3) if kl<.01 else max(lr/1.3,3e-5) if kl>.03 else lr; opt.param_groups[0]['lr']=lr; up+=1; wins-=1; i=(wins<=0).nonzero()[:,0]
        if len(i): w.born(i); S=S.clone(); S[i]=0; wins[i]=torch.randint(20,49,(len(i),),device=dev,generator=g); o=w.feel()
        if up%20==0:
            a=A.tolist(); n=20*T*B; f=lambda x,y: a[x]/max(a[y],1); s=f'{(time.time()-t0)/60:5.1f} min up {up} got {a[0]/n-PRICE*a[1]/n:+.3f} ring {f(2,3):.3f} effort {a[1]/n:.3f} | aim after 20 s {f(4,5):.2f}, first 10 s: come back {f(6,7):.2f} never yet {f(8,9):.2f} | effort 30 s after the cut {f(10,11):.3f} | tremble {torch.exp(Ll).mean().item():.2f} foresee {torch.stack(fl).mean().item():.3f} kl {kl:.3f} lr {lr:.1e} looks/s {n*(up//20)/(time.time()-t0):.0f}'; print(s,flush=True); log.write(s+'\n'); log.flush(); A.zero_()
        if up%200==0: torch.save(dict(net=net.state_dict(),rule=rule,kw=kw,up=up,seed=seed),f'out/{name}.pt')
    torch.save(dict(net=net.state_dict(),rule=rule,kw=kw,up=up,seed=seed),f'out/{name}.pt'); print('done',up,'updates',up*T*B/1e6,'million looks',up*T*B*DT/86400,'days of life')
if __name__=='__main__': os.makedirs('out',exist_ok=True); main()
