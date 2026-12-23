"""D: which way do my hands go? For every wiring of the four acts (reach left, middle, right, rest): right after beat 24, reared wirings and exam wirings; how many different acts it tries in the first 12 beats; and what it does when wrong: repeats what it wants (as if its hands were straight) or something else.   python handD.py CHECKPOINT"""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, flock as F, infant2 as I
torch.set_num_threads(5); f=sys.argv[1]; net='big' if '-big' in f else 'hebb' if '-hebb' in f else 'gru'; p={k:v.float()[None] for k,v in torch.load(f'out/{f}.pt',weights_only=True,map_location='cpu').items() if k!='eye'}; n=2400; K,A=I.K,I.A; eye=torch.eye(A); i=torch.arange(n); wid=torch.arange(n)%24
g=torch.Generator().manual_seed(4); I.Base.floor=.2; W=I.WORLDS['D'](n,g,True); W.wire=I.PERMS[wid]; h=torch.zeros(1,n,F.HID[net]); felt=torch.zeros(n,I.D+2*A+1); R=torch.zeros(24); C=torch.zeros(24); used=torch.zeros(n,A); straight=[0,0]; early=torch.zeros(24)
with torch.no_grad():
    for t in range(I.L):
        W.sense(); V=lambda x:x.view(1,1,n,*x.shape[1:]); look=W.look; h,lg,_,_=F.fwd(net,p,V(look),V(torch.stack([W.store,W.lamp],1)),V(felt),V(W.sound),h); a=lg.view(n,A).argmax(1); e=W.wire[i,a]; ok=(e==W.best).float()
        if t<12: used[i,a]=1
        if t>=24: R.index_add_(0,wid,ok); C.index_add_(0,wid,torch.ones(n)); w=ok==0; straight[0]+=int((w&(a==W.best)).sum()); straight[1]+=int(w.sum())
        r,e,*_=W.step(a); felt=torch.cat([torch.nn.functional.pad(look,(0,0,0,1))[i,e],eye[e],eye[a],r[:,None]*10],1)
s=(R/C); PH=I.PH; name=lambda q:''.join('lmr.'[x] for x in I.PERMS[q].tolist()); moved=lambda q:sum(x!=j for j,x in enumerate(I.PERMS[q].tolist()))
print(f, f'reared wirings {float(s[~PH].mean()):.2f} exam wirings {float(s[PH].mean()):.2f} | acts tried in the first 12 beats {float(used.sum(1).mean()):.1f} of 4 | when wrong, reached as if straight {straight[0]/max(1,straight[1]):.2f}')
for lab,m in (('reared',~PH),('exam  ',PH)): print('  ',lab,' '.join(f'{name(q)}{"" if I.PERMS[q][3]==3 else "*"}:{float(s[q]):.2f}' for q in torch.where(m)[0].tolist()))
