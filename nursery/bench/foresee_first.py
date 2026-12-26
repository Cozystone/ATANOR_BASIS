"""Rehearsal of plan B (12-27): does a brain that first grew only by foreseeing its next senses learn a room with food sooner than a blank one of the same birth?
A plain GRU (no notebooks, no organs).  Childhood: it lives in rooms of many kinds with its untaught choosing (which no push touches) and learns only to foresee the next look, sound, lamp, belly and feeling from what it has lived and the act it did.  Right or wrong foresight pays nothing.
Then both are reared with food (PPO on whole lives) in one room whose kind was not among those.  Arms: blank | grown (foresaw) | jumbled (the same childhood, but what comes next is taken from another life: same work, nothing to understand)
python bench/foresee_first.py ROOMS(letters) BIRTHS(comma) CHILDHOOD_UPDATES REAR_UPDATES H"""
import sys, time; ARG=sys.argv[1:]; sys.path[:0]=['fast9','.']; sys.argv=['x','-']
import torch, torch.nn as nn, torch.nn.functional as F, plain_5 as J, infant2 as I, roomsS, roomM, roomsQ, roomW, roomX, room8n, roomR, roomN
DEV,A=I.DEV,I.A; KINDS='yIL892GHKNPRJm'; ROOM,BIRTHS,CU,RU,H=ARG[0],[int(x) for x in ARG[1].split(',')],int(ARG[2]),int(ARG[3]),int(ARG[4]); assert not set(ROOM)&set(KINDS); N,T=512,64
class Net(nn.Module):
    def __init__(s): super().__init__(); s.cell=nn.GRU(51,H,batch_first=False); s.act=nn.Linear(H,A); s.val=nn.Linear(H,1); s.next=nn.Sequential(nn.Linear(H+A,256),nn.Tanh(),nn.Linear(256,51)); nn.init.normal_(s.act.weight,std=.01); nn.init.zeros_(s.act.bias)
def live(net,plan,seed,act=True,hid=False,reset=False,floors=(0.,.2)):
    g=torch.Generator(device=DEV).manual_seed(seed); ws=[]
    for k,c in plan:
        for j,fl in enumerate(floors): w=I.WORLDS[k](c//len(floors),g,hid); w.floor=fl; ws.append(w)
    n=sum(w.n for w in ws); cut=[w.n for w in ws]; felt=torch.zeros(n,17,device=DEV); h=torch.zeros(1,n,H,device=DEV); Z=[[] for _ in range(6)]; ok_=q=0.
    with torch.no_grad():
        for t in range(T):
            for w in ws: w.sense()
            c=lambda k,d:torch.cat([getattr(w,k).float() if torch.is_tensor(getattr(w,k)) else torch.zeros(w.n,*d,device=DEV) for w in ws]); look=c('look',(3,8)); al=c('alive',()); x=torch.cat([look.flatten(1),c('sound',(8,)),c('store',())[:,None],c('lamp',())[:,None],felt],1)
            y,h=net.cell(x[None],h*0 if reset else h); lp=net.act(y[0]).log_softmax(1); a=torch.multinomial(lp.exp(),1,generator=g)[:,0] if act else lp.argmax(1); v=net.val(y[0])[:,0]
            r,e,ok,pr,_=map(torch.cat,zip(*[w.step(b) for w,b in zip(ws,a.split(cut))])); s=torch.cat([w.savour if hasattr(w,'savour') else torch.zeros(w.n,device=DEV) for w in ws]); felt=J.felt_of(look,e,a,s,al); ok_=ok_+(ok&pr).float().sum(); q=q+pr.float().sum()
            for z,u in zip(Z,(x,a,lp.gather(1,a[:,None])[:,0],v,r,al)): z.append(u)
    return [torch.stack(z) for z in Z],(ok_/q.clamp(min=1)).item()
def foresee(net,opt,Z,jumble):
    X,a,_,_,_,al=Z; tot=0
    for b in torch.randperm(X.shape[1],device=DEV).chunk(4):
        y,_=net.cell(X[:,b]); aim=X[1:,b]; aim=aim[:,torch.randperm(len(b),device=DEV)] if jumble else aim; m=al[1:,b][...,None]; loss=((net.next(torch.cat([y[:-1],F.one_hot(a[:-1,b],A).float()],2))-aim)**2*m).sum()/m.sum()/51
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); tot+=loss.item()/4
    return tot
def food(net,opt,Z,gam=.95,lam=.95):
    X,a,lp0,v,r,al=Z; adv=torch.zeros_like(r); l=0.; nv=torch.cat([v[1:],v[:1]*0]); na=torch.cat([al[1:],al[:1]*0])
    for t in reversed(range(T)): d=r[t]+gam*nv[t]*na[t]-v[t]; l=d+gam*lam*na[t]*l; adv[t]=l
    ret=adv+v; m=al; mu=(adv*m).sum()/m.sum(); adv=(adv-mu)/(((adv-mu)**2*m).sum()/m.sum()).sqrt().clamp(min=1e-6)
    for _ in range(4):
        for b in torch.randperm(X.shape[1],device=DEV).chunk(4):
            y,_=net.cell(X[:,b]); lp=net.act(y).log_softmax(2).gather(2,a[:,b][...,None])[...,0]; k=(lp-lp0[:,b]).exp(); M=m[:,b]; pi=-torch.min(k*adv[:,b],k.clamp(.8,1.2)*adv[:,b]); vl=(net.val(y)[...,0]-ret[:,b])**2; loss=((pi+.5*vl)*M).sum()/M.sum(); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step()
def childhood():      # what an untaught infant does is as good as chance (its choosing starts at .01), so one bank of such lives serves every birth
    net=Net().to(DEV); out=[]
    for u in range(CU): Z,_=live(net,[(k,72) for k in KINDS],777000+u); out.append([z.to('cpu',torch.float16 if z.is_floating_point() else torch.uint8) for z in (Z[0],Z[1],Z[5])])
    return out
t0=time.time(); torch.manual_seed(1); BANK=childhood(); print('lived %d lives of childhood once, %.0f s'%(CU*1008,time.time()-t0),flush=True)
for s in BIRTHS:
    torch.manual_seed(s); first=Net().to(DEV).state_dict(); first={k:v.clone() for k,v in first.items()}; start={'blank':first}
    for arm in ('grown','jumbled'):
        net=Net().to(DEV); net.load_state_dict(first); opt=torch.optim.Adam([p for k,p in net.named_parameters() if k[:3] in ('cel','nex')],lr=1e-3); ls=[]; torch.manual_seed(s+5)
        for X,a_,al in BANK: ls.append(foresee(net,opt,[X.to(DEV).float(),a_.to(DEV).long(),0,0,0,al.to(DEV).float()],arm=='jumbled'))
        start[arm]={k:v.clone() for k,v in net.state_dict().items()}; print(time.strftime('%H:%M'),f'birth {s} {arm} foresight error first %.4f last %.4f'%(ls[0],sum(ls[-10:])/len(ls[-10:])),flush=True)
    for R_ in ROOM:
        FL={'A':.61,'D':0.,'l':.5}[R_]
        for arm,w0 in start.items():
            t0=time.time(); net=Net().to(DEV); net.load_state_dict(w0); torch.manual_seed(s+9); opt=torch.optim.Adam(net.parameters(),lr=7e-4); sc=[]
            for u in range(RU+1):
                if u%10==0: a_=live(net,[(R_,1024)],880000+u,False,True,False,(.2,))[1]; w_=live(net,[(R_,1024)],880000+u,False,True,True,(.2,))[1]; sc.append((a_,a_-max(w_,FL)))
                Z,_=live(net,[(R_,N)],s*2000+u); food(net,opt,Z)
            hit=next((i*10*N for i in range(len(sc)-2) if all(x[1]>=.15 for x in sc[i:i+3])),None); print(time.strftime('%H:%M'),f'room {R_} birth {s} {arm:8s}','| learnt after',hit,'lives | right, every fifth reading',' '.join('%.2f'%x[0] for x in sc[::5]),'| %.0f s'%(time.time()-t0),flush=True)
