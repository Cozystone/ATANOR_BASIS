"""The infant physics exam made by others (IntPhys dev).  python physics.py practice|closed NAME[,NAME..] [RUNS]
A film of 100 pictures at 15 a second is seen at 5 looks a second through the same round view and the same newborn eye; silence for the ear.  Surprise at a look = how far, in its own terms, what came lies from what it foresaw 1, 2 and 4 looks before.  Of a film: its strongest look, and also its mean.  A scene is right when the two impossible films together surprise more than the two possible ones.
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
    import torch; from brain import Brain, View, Ear, AHEAD, NS, D; import torch.nn.functional as FF
    which,names=sys.argv[1],sys.argv[2].split(','); runs=int(sys.argv[3]) if len(sys.argv)>3 else 4; dev='cuda'; X=np.load(f'{R}exam/{which}.npy',mmap_mode='r'); ks,y=pickle.load(open(f'{R}exam/{which}.pkl','rb')); N=len(X); say=lambda *x:print(*x,flush=True)
    ch=np.zeros(N)      # the mindless answer: how much the picture changes, strongest and mean
    df=np.stack([np.abs(np.diff(X[i][::3].astype(np.float32),axis=0)).mean((1,2,3)) for i in range(N)]); say('mindless, strongest change:',score(df.max(1),ks,y),'| mean change:',score(df.mean(1),ks,y),'| second change:',score(np.abs(np.diff(df,axis=1)).max(1),ks,y))
    for n in names:
        if which=='closed':
            f=f'{R}exam/read_{n}.txt'
            if os.path.exists(f): say(n,'was read already'); continue
            open(f,'w').write('read once')
        torch.manual_seed(11); m=Brain().to(dev)
        if not n.startswith('unborn'): m.load_state_dict(torch.load(f'{R}out/{n}.pt',weights_only=True,map_location=dev)['m'])
        else: torch.manual_seed(int(n[6:] or 0)); m=Brain().to(dev)
        m.eval(); tot={}
        for r in range(runs):
            torch.manual_seed(100+r); Z=[]
            for b in range(0,N,40):
                q=torch.from_numpy(np.array(X[b:b+40])[:,r%3::3]).to(dev).float(); B,T=q.shape[:2]; v=View(B,dev); ear=Ear(dev); quiet=Brain.cut_ear(ear(torch.zeros(B,3200,device=dev)).flatten(0,1))
                with torch.no_grad(),torch.autocast('cuda',torch.bfloat16):
                    mood=m.fresh(B,dev); keep=[]; S=torch.zeros(B,T,3,4,device=dev)
                    for t in range(-5,T):      # it looks at the first picture for a second before the film goes on
                        e,g=v.look(q[:,max(t,0)]); x=Brain.cut_eye(e); z=m.sense(x,quiet,g); tz=FF.layer_norm(z[:,:80].float(),(D,)); tx=x[...,:48]*2-1
                        for j,k in enumerate(AHEAD[:3]):
                            if t>=0 and len(keep)>=k:
                                M,x0,g0=keep[-k]; p,_,f,_=m.foresee(M,g0,g,j,x0); o=FF.layer_norm(m.own(f).float(),(D,))[:,:80]; a=((o-tz)**2).mean(2); d=((p-tx)**2).mean(2); S[:,t,j]=torch.stack([a.mean(1),a.amax(1),d.mean(1),d.amax(1)],1)
                        mood=m.live(z,mood).float(); keep=(keep+[(mood,x,g)])[-4:]
                Z.append(S)
            Z=torch.cat(Z).cpu().numpy()      # film, look, while, (own mean, own strongest place, drawn mean, drawn strongest place)
            for a,an in enumerate(('own terms, whole','own terms, one place','drawn, whole','drawn, one place')):
                for h,hn in ((lambda z:z.max(1),'strongest look'),(lambda z:z.mean(1),'mean')): tot[an+', '+hn]=tot.get(an+', '+hn,0)+h(Z[...,a].mean(2)[:,4:])
        for k,v_ in tot.items(): s=score(v_,ks,y); say(f'{n:10s} {k:38s} {sum(a for a,_ in s.values()):.1f} of {sum(c for _,c in s.values())}',s)
if __name__=='__main__': pack() if sys.argv[1]=='pack' else main()
