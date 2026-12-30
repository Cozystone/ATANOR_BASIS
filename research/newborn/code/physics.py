"""The infant physics exam made by others (IntPhys dev).
  python physics.py pack                      scenes 1-10 of each kind out of the archive, for practice.  11-30 are not even unpacked
  python physics.py practice NAME[,NAME..]    NAME: a brain in out/, or unborn0, unborn1 ..
  python physics.py freeze READING NAME NAME  the method is frozen: which reading counts, which two births
  python physics.py closed                    only after freeze, only if both births have 18 of 30 in that reading, and six in ten of those that hide the thing; once
A film of 100 pictures at 15 a second is seen at 5 looks a second through the same round view and the same newborn eye; silence for the ear.  Surprise at a look = how far what is seen, at a place fixed before, lies from what was foreseen there 1, 2 and 4 looks earlier.  The four films of a scene get the same chance jumps.  A scene is right when the two impossible films together surprise more than the two possible ones; the same, or apart by less than .01 % of the surprise (FLOOR), = half.  Everything is read twice, as it is and with the makers' grain washed out (washed): both must hold and agree.
Two readings may count, both named before any brain was read (12-30): the MEAN surprise of a film over all places, in its own terms (OWN) or as drawn (DRAWN).  Mean because the only precedent (V-JEPA, arXiv 2502.11831, A.7) uses the mean for pairs.  All other numbers are for looking only."""
import sys, os, io, json, time, inspect, hashlib, tarfile, numpy as np
R='D:/ATANOR-experiments/newborn/'; X_=os.environ.get('EXAM',R+'exam/'); TAR=X_+'dev.tar.gz'; MD5='6a72715007f2f3b0e9546bfa8d8fc39b'; DEV=os.environ.get('DEV','cuda'); RUNS=int(os.environ.get('RUNS','3'))
WASHED=' (washed)'; COUNTS={'OWN':'own terms, whole, mean','DRAWN':'drawn, whole, mean'}; KINDS=('O1','O2','O3'); PLACES=[(x,y) for y in (.2,.5,.8) for x in (.2,.5,.8)]
say=lambda *x:print(*x,flush=True)
def sha(f,h=hashlib.sha256):
    h=h()
    with open(f,'rb') as o:
        for b in iter(lambda:o.read(1<<24),b''): h.update(b)
    return h.hexdigest()
def frozen():
    """the two births may sit the closed scenes only if the method was frozen and practice was good enough"""
    z=json.load(open(X_+'frozen.json')); assert len(set(z['births']))==2 and z['reading'] in COUNTS
    import torch; F=[torch.load(f'{R}out/{n}.pt',weights_only=True,map_location='cpu') for n in z['births']]; form=[{k:v for k,v in o['form'].items() if k!='BIRTH'} for o in F]; assert form[0]==form[1] and F[0]['form']['BIRTH']!=F[1]['form']['BIRTH'],f'not two births of one form: {form}'; assert z['reading']==('OWN' if form[0]['own_terms_teach'] else 'DRAWN'),'the reading that counts is the one she is taught by: OWN only if her own terms taught her'; ages=[o['age']/3600 for o in F]; assert min(ages)>=999,f'the exam is sat at the last age, 1,000 h, not at the best one: {ages}'; del F      # 12-31, fixed before the lives began
    for n in z['births']:
        p=json.load(open(f'{X_}practice_{n}.json')); assert sha(f'{R}out/{n}.pt')==z['sha'][n]==p['sha'],f'{n} is not the brain that was frozen'; k=COUNTS[z['reading']]; both=[p['right'][k],p['right'][k+WASHED]]
        for a,h in both: assert a>=18 and h>=.6*p['hidden'],f'{n} has not reached 18 of 30 with six in ten of the scenes that hide the thing, both ways: {both} of {p["scenes"]}, {p["hidden"]}'
        assert abs(both[0][0]-both[1][0])<=2,f'{n}: with and without grain differ by more than two scenes: {both}'
    return z
def pack(which='practice'):
    """pictures -> one file.  Says nothing about what is in them"""
    import cv2
    want=range(1,11) if which=='practice' else range(11,31)
    if which!='practice': frozen()
    if 'EXAM' not in os.environ: assert sha(TAR,hashlib.md5)==MD5,'the archive is not whole'
    ks=[(b,s,f) for b in KINDS for s in want for f in (1,2,3,4)]; at={k:i for i,k in enumerate(ks)}; f=f'{X_}{which}.npy'; X=np.lib.format.open_memmap(f+'.part','w+',np.uint8,(len(ks),100,256,256,3)); got=np.zeros((len(ks),100),bool); y=[None]*len(ks)
    with tarfile.open(TAR,'r|gz') as t:
        for m in t:
            p=[q for q in m.name.split('/') if q not in('.','')]
            if not m.isfile() or len(p)<5 or p[1] not in KINDS or (p[1],int(p[2]),int(p[3])) not in at: continue
            i=at[p[1],int(p[2]),int(p[3])]
            if p[4]=='scene' and p[-1].endswith('.png'):
                n=int(p[-1][:-4].split('_')[-1])-1; X[i,n]=cv2.resize(cv2.imdecode(np.frombuffer(t.extractfile(m).read(),np.uint8),1)[...,::-1],(256,256),interpolation=cv2.INTER_AREA); got[i,n]=True
            elif p[4]=='status.json': y[i]=bool(json.loads(t.extractfile(m).read())['header']['is_possible'])
    assert got.all(),f'{int((~got).sum())} pictures missing'; assert all(sum(y[i:i+4])==2 for i in range(0,len(y),4)),'not two and two in every scene'
    X.flush(); del X; os.replace(f+'.part',f); json.dump([ks,y],open(f'{X_}{which}.json','w')); say(which,'packed and whole:',len(ks)//4,'scenes')
FLOOR=.0001      # a scene whose impossible pair surprises more or less by under .01 % of the whole says nothing: half.  Why (12-31 00:08, before any brain that had lived was read): every film was drawn anew by the makers' machine and differs from its twin in half of its dots by 1 of 255; an impossible film is two drawings joined, so at the joint that grain changes too, and ONLY there.  Without a floor plain change reads 25 to 26 of 30 from it (22 of 26 where the thing is hidden), with leans under .002 %; with a floor anywhere from .001 % to .1 % it stands at 16 to 18, where it belongs
def score(v,y):
    """v: surprise per film, four films a scene -> each scene 1, 0 or .5, and how far apart"""
    v,y=np.asarray(v,float).reshape(-1,4),np.asarray(y).reshape(-1,4); imp,pos=(v*~y).sum(1),(v*y).sum(1); d=(imp-pos)/(imp+pos+1e-12); return np.where(np.abs(d)<FLOOR,.5,np.where(d>0,1.,0.)),d
HID=None      # which scenes hide the thing: plain change of the picture leans there by less than 1 % (practice: 26 of 30; the other four leap in plain view, and there no memory is needed)
def hidden(X,y):
    v=[((np.diff(np.asarray(X[i])[::3].astype(np.float32),axis=0)/127.5)**2).mean() for i in range(len(X))]; return np.abs(score(v,y)[1])<.01
def line(n,v,ks,y,mark=''):
    r,d=score(v,y); b=np.array([k[0] for k in ks[::4]]); se=d.std(ddof=1)/len(d)**.5 if len(d)>1 else 0; say(f'{mark:2s}{n:56s} {r.sum():5.1f} of {len(r)}  ',' '.join(f'{k} {r[b==k].sum():4.1f}' for k in KINDS if (b==k).any()),f'  hidden {r[HID].sum():4.1f} of {int(HID.sum())}  middle lean {np.median(d)*100:+.3f}%'); return float(r.sum()),float(r[HID].sum())
def washed(A,lim=12):
    """A: scenes, 4 films, looks, h, w, 3 (torch, 0..255).  Wherever the four films of a scene differ by no more than lim, all four get their mean: the makers' grain is gone from all alike, and at the joint of an impossible film nothing changes but the thing itself.  Knows nothing of which film is possible.
    (Fresh grain laid over the films does not do it: plain change still reads 23 to 26 of 30 through it, measured 12-31 00:14)"""
    return torch_where((A.amax(1,keepdim=True)-A.amin(1,keepdim=True)).amax(-1,keepdim=True)<=lim,A.mean(1,keepdim=True).round(),A)
def torch_where(a,b,c): import torch; return torch.where(a,b,c)
def watch(m,slow,X,runs=RUNS,rv=None,wash=False):
    """a brain sees every film with its own eye, and is asked at every look about the same nine places of the view -> run, film, look, while, reading (mean over all / strongest place): own terms, as drawn, plain change of the picture there, plain change there in its own terms.
    Nine fixed places, not where its eye happened to be: the reflex runs after whatever moves, so its path differs from film to film, and that alone drowned a leap in plain view (made-up films, 12-30: 3 to 4 of 6; nine places: see board)"""
    import torch, torch.nn.functional as FF; from brain import Brain, View, Ear, AHEAD, NE, D, restage; from live import full, alone
    N=len(X); P=len(PLACES); O=np.zeros((runs,N,29,3,10),np.float32); ln=lambda z:FF.layer_norm(z.float(),(D,)); before='was' in inspect.signature(m.foresee).parameters      # does its drawing start from the last two looks?
    for r in range(runs):
        for b in range(0,N//4,10):      # ten scenes at once, always ten: small enough to slip in beside a running life, and the chance jumps stay the same for every brain
            if wash: s4=np.arange(b,min(b+10,N//4)); W4=np.stack([washed(torch.from_numpy(np.stack([np.array(X[4*s+f][r%3::3][:33]) for f in range(4)])[None]).to(DEV).float())[0].byte().cpu().numpy() for s in s4])
            for film in range(4):      # the same film number of ten scenes together, so that chance is the same for a scene's four films
                ix=np.arange(b,min(b+10,N//4))*4+film; torch.manual_seed(100+r+1000*b); q=torch.from_numpy(W4[:,film] if wash else np.array(X[ix])[:,r%3::3][:,:33]).to(DEV).float(); B,T=q.shape[:2]; v,far=View(B,DEV,seed=100+r+1000*b),View(B*P,DEV); quiet=Brain.cut_ear(Ear(DEV)(torch.zeros(1,3200,device=DEV)).flatten(0,1)); at=torch.tensor(PLACES,device=DEV).repeat(B,1); nine=lambda z:z.repeat_interleave(P,0); hush=lambda n:quiet.expand(n,-1,-1)
                with torch.no_grad(),torch.autocast(DEV,torch.bfloat16):
                    mood=m.fresh(B,DEV); keep=[]
                    for t in range(-5,T):      # it looks at the first picture for a second before the film goes on
                        e,g=v.look(q[:,max(t,0)]); x=Brain.cut_eye(e); y1=far.peek(nine(v.now),at); tz=ln(alone(slow,full(y1),hush(B*P),at)[:,:NE])
                        if t>=4:
                            for j,k in enumerate(AHEAD[:3]):
                                M,x0,g0,y0,z0=keep[-k]; xb,gb=keep[-k-1][1:3]; was=restage(nine(xb)[...,:48],nine(gb),at); p,_,f,_=m.foresee(nine(M),nine(g0),at,j,nine(x0),hush(B*P),**(dict(was=was) if before else {})); o=ln(m.own(f))[:,:NE]
                                E=[((o-tz)**2).mean(2),((p.float()-(y1*2-1))**2).mean(2),((y0-y1)**2).mean(2)*4,((z0-tz)**2).mean(2)]; E.append(E[2]*0 if rv is None else ((rv.says(restage(nine(x0)[...,:48],nine(g0),at),was,j)-y1)**2).mean(2)*4); O[r,ix,t-4,j]=torch.stack([w for h in E for w in (h.view(B,-1).mean(1),h.view(B,-1).amax(1))],1).float().cpu().numpy()
                        mood=m.live(m.sense(x,hush(B),g),mood).float(); keep=(keep+[(mood,x,g,y1,tz)])[-5:]
    return O
def born(n):
    import torch; from brain import Brain
    if n.startswith('unborn'): torch.manual_seed(int(n[6:] or 0)); m=Brain().to(DEV).eval(); return m,m,None
    o=torch.load(f'{R}out/{n}.pt',weights_only=True,map_location=DEV); m,s=Brain().to(DEV).eval(),Brain().to(DEV).eval(); m.load_state_dict(o['m']); s.load_state_dict(o['slow']); rv=None
    if 'rival' in o: from rival import Rival; from live import Scale; rv=Rival(DEV); rv.load(o['rival']); rv.S=Scale(); rv.S.load(o['S']); rv=rv if rv.u else None
    return m,s,rv
def readings(O):
    o={}
    for a,an in enumerate(('own terms, whole','own terms, one place','drawn, whole','drawn, one place','plain change of the picture, whole','plain change of the picture, one place','plain change in its own terms, whole','plain change in its own terms, one place','the small rival, whole','the small rival, one place')):
        for hn,h in (('mean',lambda z:z.mean(2)),('strongest look',lambda z:z.max(2))): o[f'{an}, {hn}']=h(O[...,a].mean(3)).mean(0)      # whiles, looks, runs
    return o
def mindless(X,ks,y):
    df=np.stack([np.abs(np.diff(np.asarray(X[i])[::3].astype(np.float32),axis=0)).mean((1,2,3)) for i in range(len(X))]); return {'the whole picture: mean change':df.mean(1),'the whole picture: strongest change':df.max(1)}
def read(which,names,only=None):
    global HID; X=np.load(f'{X_}{which}.npy',mmap_mode='r'); ks,y=json.load(open(f'{X_}{which}.json')); out={}; HID=hidden(X,y)
    P={k:line('mindless, '+k,v,ks,y) for k,v in mindless(X,ks,y).items()}
    for q,n in enumerate(names):
        t0=time.time(); m,slow,rv=born(n); r={}
        for wash in (False,True):      # every number twice: the films as they are, and with the makers' grain washed out
            O=watch(m,slow,X,1 if n.startswith('unborn') else RUNS,rv,wash); w=WASHED*wash; which=='practice' and np.save(f'{X_}practice_{n}{"_washed"*wash}.npy',O)
            for k,v in readings(O).items():
                mind='' if k.startswith(('own','drawn')) else 'mindless: '
                if (k.startswith('the small') and rv is None) or (not mind and only is not None and k!=only) or (k.startswith('plain change of') and q) or (wash and not k.endswith('mean')): continue
                a=line(f'{"" if k.startswith("plain change of") else n+", "}{mind}{k}{w}',v,ks,y,'>>' if k in COUNTS.values() else '')
                if k.startswith('plain change of'): P[k+w]=a
                else: r[k+w]=a
        out[n]=r; say(f'   {time.time()-t0:.0f} s')
        if which=='practice' and not n.startswith('unborn'): json.dump(dict(sha=sha(f'{R}out/{n}.pt'),scenes=len(HID),hidden=int(HID.sum()),right=r,mindless=P,when=time.strftime('%m-%d %H:%M')),open(f'{X_}practice_{n}.json','w'))
    return out,P
def main():
    a=sys.argv[1:]
    if a[0]=='pack': pack()
    elif a[0]=='practice': read('practice',a[1].split(','))
    elif a[0]=='freeze':
        assert not os.path.exists(X_+'frozen.json'),'frozen already'; z=dict(reading=a[1],births=a[2:4],sha={n:sha(f'{R}out/{n}.pt') for n in a[2:4]},when=time.strftime('%m-%d %H:%M')); json.dump(z,open(X_+'frozen.json.part','w')); os.replace(X_+'frozen.json.part',X_+'frozen.json')
        try: frozen()
        except Exception as e: os.replace(X_+'frozen.json',X_+'frozen_refused.json'); say('refused:',e); return
        say('frozen',z)
    elif a[0]=='closed':
        z=frozen(); f=X_+'closed_read.json'; assert not os.path.exists(f),'the closed scenes were read already'
        if not os.path.exists(X_+'closed.npy'): pack('closed')
        json.dump(dict(begun=time.strftime('%m-%d %H:%M')),open(f,'w')); k=COUNTS[z['reading']]; o,P=read('closed',z['births']+[f'unborn{i}' for i in range(8)],k); ok,two=[],{}
        for w in ('',WASHED):
            t=[o[n][k+w][0] for n in z['births']]; own=z['births']; named=[P[f'plain change of the picture, one place, mean{w}'][0],P[f'plain change of the picture, whole, mean{w}'][0]]+[o[n][q+w][0] for n in own for q in ('plain change in its own terms, whole, mean','the small rival, whole, mean') if q+w in o[n]]; bar=max([o[f'unborn{i}'][k+w][0] for i in range(8)]+named)      # named 12-31 00:58 by the lead, before any counted birth: the mindless answers asked the SAME way as the child (plain change over the whole, the small rival that learnt beside it), and the one that was strongest on practice (plain change at the strongest place, mean over the looks: 21 of 30).  Not the best of twelve picked on the closed scenes
            ok.append(min(t)>=36 and sum(t)>=80 and min(t)>=bar+6); two[w or 'as it is']=t; say('THE LINE',w or '(as it is)',t,'each at least 36, together at least 80, each at least 6 above',bar,'->',ok[-1],'| of the scenes that hide the thing:',[o[n][k+w][1] for n in z['births']],'of',int(HID.sum()))
        same=all(abs(a-b)<=4 for a,b in zip(*two.values())); say('with and without grain agree to within four of 60:',same); say('PASSED' if all(ok) and same else 'NOT PASSED'); json.dump(dict(z,two=two,passed=all(ok) and same,all=o,mindless=P),open(f,'w'))
if __name__=='__main__': main()
