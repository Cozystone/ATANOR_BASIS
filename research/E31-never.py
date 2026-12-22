"""An infant in a room it never lived in: against itself without memory, a newborn, a stranger to all but one room; and how it gets better inside one life.   python never.py CHECKPOINT ROOM SEED"""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, flock as F, infant2 as I
torch.set_num_threads(3); f,k,seed=sys.argv[1],sys.argv[2],int(sys.argv[3])
def run(p,wipe=False,n=3000,scr=False):
    g=torch.Generator().manual_seed(seed); I.Base.floor=.2; w=I.WORLDS[k](n,g,True); h=torch.zeros(1,n,F.HID['hebb']); felt=torch.zeros(n,I.D+2*I.A+1); eye=torch.eye(I.A); hit=torch.zeros(I.L); tot=torch.zeros(I.L); i=torch.arange(n); al=[0,0]
    with torch.no_grad():
        for t in range(I.L):
            w.sense(); V=lambda x:x.view(1,1,n,*x.shape[1:]); h,lg,_,_=F.fwd('hebb',p,V(w.look),V(torch.stack([w.store,w.lamp],1)),V(felt),V(w.sound),h*0 if wipe else h); a=lg.view(n,I.A).argmax(1); fresh=t%4==0; hit[t]=float((a==w.best).float().mean()) if fresh else 0; tot[t]=fresh; look=w.look; r,e,ok,pr,_=w.step(a); al[0]+=int((ok&pr).sum()); al[1]+=int(pr.sum())
            if scr: r=r[torch.randperm(n,generator=g)]      # what it feels belongs to someone else's touch
            felt=torch.cat([torch.nn.functional.pad(look,(0,0,0,1))[i,e],eye[e],eye[a],r[:,None]*10],1)
    I.Base.floor=0.; b=lambda x,y: round(float(hit[x:y].sum()/tot[x:y].sum()),2); return f'{al[0]/al[1]:.3f} | by seconds in this life 0-8 {b(0,8)} 8-16 {b(8,16)} 16-32 {b(16,32)} 32-64 {b(32,64)}'
p={q:v.float()[None] for q,v in torch.load(f'out/inf{f}.pt',weights_only=True).items() if q!='eye'}
print(f'{f} in {k}, seed {seed}'); print('  as it is            ',run(p)); print('  memory wiped        ',run(p,True)); print('  feelings swapped    ',run(p,scr=True))
nb=F.make('hebb',90+seed).state_dict(); print('  newborn             ',run({q:v.float()[None] for q,v in nb.items() if q!='eye'}),flush=True)
