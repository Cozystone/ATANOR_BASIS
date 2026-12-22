"""J, by the rule as it was written: is the FIRST BITE after hunger comes the good one? and does it look once and then stop? Controls: memory wiped; what the look showed belongs to someone else's life; the look shows nothing.   python bite.py CHECKPOINT [SEED]"""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, flock as F, infant2 as I
torch.set_num_threads(4); f=sys.argv[1]; net='hebb' if 'hebb' in f else 'gru'; p={k:v.float()[None] for k,v in torch.load(f'out/inf{f}.pt',weights_only=True).items() if k!='eye'}
def go(hid,how,n=2500,seed=int(sys.argv[2]) if len(sys.argv)>2 else 4):
    g=torch.Generator().manual_seed(seed); W=I.WORLDS['J'](n,g,hid); h=torch.zeros(1,n,F.HID[net]); felt=torch.zeros(n,I.D+2*I.A+1); eye=torch.eye(I.A); i=torch.arange(n); bit=torch.zeros(n,dtype=torch.bool); good=torch.zeros(n,dtype=torch.bool); wait=torch.zeros(n); c=[0,0,0,0]; pr0=None
    with torch.no_grad():
        for t in range(I.L):
            W.sense(); snd,look=W.sound,W.look
            if how=='swapped' and t<40: q=torch.randperm(n,generator=g); calm=~W.hungry; snd=torch.where(calm[:,None],snd[q],snd); 
            V=lambda x:x.view(1,1,n,*x.shape[1:]); lamp=W.lamp
            if how=='swapped': lamp=torch.where(~W.hungry,lamp[q] if t<40 else lamp,lamp)
            h,lg,_,_=F.fwd(net,p,V(look),V(torch.stack([W.store,lamp],1)),V(felt),V(snd),h*0 if how=='wiped' else h); a=lg.view(n,I.A).argmax(1); T=a<I.K; hu=W.hungry.clone(); kn=W.know.clone(); b=W.best.clone(); al=W.alive.clone(); c[0]+=int((T&~hu&~kn).sum()); c[1]+=int((~hu&~kn).sum()); c[2]+=int((T&~hu&kn).sum()); c[3]+=int((~hu&kn).sum())
            fb=T&hu&~bit&al; good|=fb&(a==b); wait+=(hu&~bit&~T).float(); bit|=fb; look0=W.look; r,e,*_=W.step(a); felt=torch.cat([torch.nn.functional.pad(look0,(0,0,0,1))[i,e],eye[e],eye[a],r[:,None]*10],1)
    return f'first bite good {float(good.sum())/max(1,int(bit.sum())):.2f} (bit {float(bit.float().mean()):.2f}, waited {float(wait[bit].mean()):.1f} beats) alive {float(W.alive.float().mean()):.2f} | calm touches a beat: before knowing {c[0]/max(1,c[1]):.2f}, after {c[2]/max(1,c[3]):.3f}'
print(f); [print(f'  {"exam " if h else "lived"} {w:9s}',go(h,w),flush=True) for h,w in ((False,'as it is'),(True,'as it is'),(True,'wiped'))]
