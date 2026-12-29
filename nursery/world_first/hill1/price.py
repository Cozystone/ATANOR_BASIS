"""What would it be worth to remember which bell went with which limb?  Movers made by hand, as rulers only.  All but the first three share the same eyes for their own doing (given to them): they try limb after limb, about a second each, keep on with the one that answers, rest a while after a round in vain.
 search   no memory of bells: the order of trying is drawn anew each time
 last     begins with the limb that answered last
 tally    begins with the limbs that have answered most of late (three to five leaky numbers)
 recall   hears which bell it is and begins with the limb it hung on
 knows    needs no trying at all
python price.py [T1lo T1hi T2lo T2hi T0lo T0hi again shift]"""
import sys,torch,math
from light import *
def run(kind,seed=5,B=2048,secs=300,cfg=None,half=5,size=1.,TR=7,warm=40):
    w=Light(B,seed); 
    if cfg: w.T1,w.T2,w.T0,w.again,w.shift,w.long=cfg
    w.born(w.i); w.start(); dev=w.dev; g=torch.Generator(dev).manual_seed(seed+9); I=w.i; R=lambda *k: torch.rand(*k,device=dev,generator=g); z=lambda t=torch.long,*k: torch.zeros(B,*k,device=dev,dtype=t)
    pos=z(); tm=z(); found=z(torch.bool); rest=z(); rounds=z(); quiet=z(); heat=torch.zeros(B,ML,device=dev); lastl=z(); pr=torch.zeros(B,ML,device=dev); seg=torch.randint(0,15,(B,),device=dev,generator=g); A=torch.zeros(8,device=dev); order=R(B,ML).argsort(1); nl=lambda: w.nl
    def newround(m,first=None):      # draw a new order of trying for the lives m
        p=R(B,ML)+(torch.arange(ML,device=dev)>=w.nl[:,None])*-100.
        if kind=='last': p[I,lastl]+=10
        if kind=='tally': p=p*.15+heat+(torch.arange(ML,device=dev)>=w.nl[:,None])*-100.
        if first is not None: p=p+first
        o=p.argsort(1,descending=True); order[m]=o[m]; pos[m]=0; tm[m]=0; found[m]=False
    newround(torch.ones(B,dtype=torch.bool,device=dev)); n=int(secs/DT); lastkey=z()-1
    for t in range(n):
        cur=order[I,pos]; tied=(w.typ==1); L=w.limb; tl=(w.part_*L).sum(1)/w.part_.sum(1).clamp(min=1); tl=tl.long()
        if kind=='still': act=torch.zeros(B,16,device=dev)
        elif kind=='all': act=torch.ones(B,16,device=dev)
        elif kind=='knows': act=w.part_*tied[:,None]
        else:
            right=tied&(cur==tl)&(rest<=0); found=torch.where(right&(tm>=4),True,found); lost=found&~right; quiet=torch.where(lost,quiet+1,0); gone=quiet>=TR; heat=heat*math.exp(-DT/60); heat[I,cur]+=right.float()*DT/60; lastl=torch.where(right,cur,lastl)
            called=(w.since==3)&(w.tink>0)&(w.kind!=5)      # a bell tinkles as it is brought: everybody hears that
            byself=(w.typ==2)&(w.since==3)
            hm=(w.home*L).sum(1)/w.home.sum(1).clamp(min=1); hm=hm.long(); hh=w.home.sum(1)>0; first=torch.zeros(B,ML,device=dev); 
            if kind=='recall': first[I,hm]=10.*hh
            m=called|gone|(byself&~found); rounds=torch.where(called,0,torch.where(gone,0,rounds)); quiet=torch.where(m,0,quiet)
            if m.any(): newround(m,first if kind=='recall' else None); rest[m]=0
            tm=tm+1; nx=(~found)&(tm>=TR)&(rest<=0); pos=torch.where(nx,pos+1,pos); tm=torch.where(nx,0,tm); full=pos>=w.nl; rounds=rounds+full; rest=torch.where(full,(4/DT*(1.6**rounds.clamp(max=5))).long(),rest-1); 
            if full.any(): newround(full)
            cur=order[I,pos.clamp(max=ML-1)]; act=((L==cur[:,None])&(rest<=0)[:,None]).float()
        s_=1. if (t//half)%2 else -1.; u=act*s_*size if kind!='still' else act
        w.mark(seg%15==0); seg+=1; o,r,e=w.step(u,turn=t%2==0,ruler=True); tired=(1-w.E)**2
        if t*DT>warm: ti=(w.typ==1).float(); A+=torch.stack([w.mine,tired,e,ti,w.mine*ti,w.me*ti,((w.go*w.part_).sum(1)/w.part_.sum(1).clamp(min=1)/(w.go.mean(1)+1e-4))*ti,torch.ones_like(ti)]).sum(1)
    a=(A/A[-1]).tolist(); return dict(total=a[0]-a[1],mine=a[0],tired=a[1],effort=a[2],when_tied=a[4]/a[3],mobile=a[5]/a[3],aim=a[6]/a[3])
if __name__=='__main__':
    cf=[((3,15),(3,12),(2,8),.15,.1,.12),((3,10),(3,8),(2,5),.1,.05,.04)]
    for c in cf:
        print('stays',c)
        for k in ('still','all','search','tally','recall','knows'): r=run(k,cfg=c,B=1024,secs=160,TR=10,half=5); print(f'  {k:7s}',' '.join(f'{a} {b:+.3f}' for a,b in r.items()),flush=True)
