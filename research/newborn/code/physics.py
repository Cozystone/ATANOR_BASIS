"""The infant physics exam made by others (IntPhys dev).  python physics.py practice|closed NAME[,NAME..] [RUNS]
A film of 100 pictures at 15 a second is seen at 5 looks a second through the same round view and the same newborn eye; silence for the ear.  Surprise at a look = how far what is seen where the eye was looking lies from what it foresaw there 1, 2 and 4 looks before.  Of a film: its strongest look, and also its mean.  The four films of a scene get the same chance jumps.  The mindless answers go through the same eye.  A scene is right when the two impossible films together surprise more than the two possible ones.
'closed' refuses to run twice for the same brain."""
import sys, os, io, json, tarfile, pickle, numpy as np
R='D:/ATANOR-experiments/newborn/'; TAR=R+'exam/dev.tar.gz'
def pack():
    """pictures of every scene -> two files, practice (1-10) and closed (11-30); nothing is looked at"""
    import cv2; F={}; J={}
    with tarfile.open(TAR,'r|gz') as t:
        for m in t:
            p=m.name.split('/')
            if len(p)<5: continue
            k=(p[1],int(p[2]),int(p[3]))
            if p[4]=='scene' and p[-1].endswith('.png'): F.setdefault(k,{})[int(p[-1][:-4].split('_')[-1])]=cv2.resize(cv2.imdecode(np.frombuffer(t.extractfile(m).read(),np.uint8),1)[...,::-1],(256,256),interpolation=cv2.INTER_AREA)
            elif p[4]=='status.json': J[k]=json.loads(t.extractfile(m).read())
    for n,sel in (('practice',lambda s:s<=10),('closed',lambda s:s>10)):
        ks=sorted(k for k in F if sel(k[1])); X=np.stack([np.stack([F[k][i] for i in sorted(F[k])]) for k in ks]); y=[bool(J[k]['header']['is_possible']) for k in ks]; np.save(f'{R}exam/{n}.npy',X); pickle.dump((ks,y),open(f'{R}exam/{n}.pkl','wb')); print(n,X.shape,sum(y),'possible of',len(y),flush=True)
def score(v,ks,y):
    """v: surprise per film -> scenes right, per kind"""
    d={}
    for a,k,p in zip(v,ks,y): d.setdefault(k[:2],[0.,0.])[int(p)]+=a
    o={}
    for (b,_),(imp,pos) in d.items(): o.setdefault(b,[]).append(1. if imp>pos else .5 if imp==pos else 0.)
    return {b:(sum(x),len(x)) for b,x in sorted(o.items())}
def main():
    import torch; from brain import Brain, View, Ear, AHEAD, NS, NE, D, restage; import torch.nn.functional as FF; from live import full
    which,names=sys.argv[1],sys.argv[2].split(','); runs=int(sys.argv[3]) if len(sys.argv)>3 else 4; dev='cuda'; X=np.load(f'{R}exam/{which}.npy',mmap_mode='r'); ks,y=pickle.load(open(f'{R}exam/{which}.pkl','rb')); N=len(X); say=lambda *x:print(*x,flush=True)
    def tell(n,v): s=score(v,ks,y); say(f'{n:46s} {sum(a for a,_ in s.values()):5.1f} of {sum(c for _,c in s.values())}',{k:v[0] for k,v in s.items()})
    df=np.stack([np.abs(np.diff(X[i][::3].astype(np.float32),axis=0)).mean((1,2,3)) for i in range(N)]); tell('mindless: strongest change of the picture',df.max(1)); tell('mindless: mean change',df.mean(1))
    for q,n in enumerate(names):
        if which=='closed':
            f=f'{R}exam/read_{n}.txt'
            if os.path.exists(f): say(n,'was read already'); continue
            open(f,'w').write('read once')
        torch.manual_seed(int(n[6:] or 0) if n.startswith('unborn') else 0); m=Brain().to(dev); slow=m
        if not n.startswith('unborn'): o=torch.load(f'{R}out/{n}.pt',weights_only=True,map_location=dev); m.load_state_dict(o['m']); slow=Brain().to(dev); slow.load_state_dict(o['slow']); slow.eval()
        m.eval(); tot={}
        for r in range(runs):
            Z=np.zeros((N,34,3,6),np.float32)
            for b in range(0,N//4,30):
                for film in range(4):      # the same film number of thirty scenes together, so that chance is the same for a scene's four films
                    ix=np.arange(b,min(b+30,N//4))*4+film; torch.manual_seed(100+r+1000*b); q_=torch.from_numpy(np.array(X[ix])[:,r%3::3]).to(dev).float(); B,T=q_.shape[:2]; v=View(B,dev); quiet=Brain.cut_ear(Ear(dev)(torch.zeros(B,3200,device=dev)).flatten(0,1))
                    with torch.no_grad(),torch.autocast('cuda',torch.bfloat16):
                        mood=m.fresh(B,dev); keep=[]
                        for t in range(-5,T):      # it looks at the first picture for a second before the film goes on
                            e,g=v.look(q_[:,max(t,0)]); x=Brain.cut_eye(e)
                            for j,k in enumerate(AHEAD[:3]):
                                if t>=k:
                                    M,x0,g0=keep[-k]; p,_,f,_=m.foresee(M,g0,g0,j,x0); y1=v.peek(v.now,g0); tz=FF.layer_norm(slow.sense(full(y1),quiet,g0)[:,:NE].float(),(D,)); o_=FF.layer_norm(m.own(f).float(),(D,))[:,:NE]; a=((o_-tz)**2).mean(2); d=((p.float()-(y1*2-1))**2).mean(2); h=((restage(x0[...,:48],g0,g0)-y1)**2).mean(2)*4
                                    Z[ix,t,j]=torch.stack([a.mean(1),a.amax(1),d.mean(1),d.amax(1),h.mean(1),h.amax(1)],1).float().cpu().numpy()
                            mood=m.live(m.sense(x,quiet,g),mood).float(); keep=(keep+[(mood,x,g)])[-4:]
            for a,an in enumerate(('own terms, whole','own terms, one place','drawn, whole','drawn, one place','(mindless, through the eye) whole','(mindless, through the eye) one place')):
                for h,hn in ((lambda z:z.max(1),'strongest look'),(lambda z:z.mean(1),'mean')): tot[an+', '+hn]=tot.get(an+', '+hn,0)+h(Z[...,a].mean(2)[:,4:33])
        for k,v_ in tot.items():
            if k[0]!='(' or q==0: tell(f'{n}: {k}',v_)
if __name__=='__main__': pack() if sys.argv[1]=='pack' else main()
