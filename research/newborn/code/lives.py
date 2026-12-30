"""Many lives at once, each one lived in order: 64 streams of real first-person days (six people, one house, one week), every stream going on from where it was.
A stream never skips about: it walks through one person's week piece by piece and, at the end, begins that week again.  What it hands over is what a head receives: a round view (256x256, 5 looks a second) and the sound at that head (16 kHz).
Held out and never lived by any of the six: the seventh day (HELD).  (Until 12-30 22:50 two single days were held out, which housemates had lived: found by the breaker.)"""
import os, glob, threading, queue, time, numpy as np
from concurrent.futures import ThreadPoolExecutor
R='D:/ATANOR-experiments/newborn/lives/'; HZ=5; SR=16000; PER=SR//HZ; HELD='DAY7'; WHO=['A1_JAKE','A2_ALICE','A3_TASHA','A4_LUCIA','A5_KATRINA','A6_SHURE']
def clock(f): h=os.path.basename(f)[:-4].split('_')[-1]; d=int(os.path.basename(f)[3]); return d*86400+int(h[:2])*3600+int(h[2:4])*60+int(h[4:6])+int(h[6:8])/20
def week(who,held=False):
    if held and os.path.exists(R+'../day7.txt'): return [R+l for l in open(R+'../day7.txt').read().split() if l.startswith(who)]      # the same film for every birth that is asked
    o=[]
    for d in sorted(glob.glob(R+who+'/DAY*')):
        if (os.path.basename(d)==HELD)==held and (held or os.path.basename(d) in os.environ.get('DAYS',os.path.basename(d))): o+=sorted(glob.glob(d+'/*.mkv'))
    return o
def piece(f,phase=0):
    """one piece -> looks [L,384,256] (yuv420), sound [L*3200] int16"""
    import av
    c=av.open(f); v=c.streams.video[0]; v.thread_type='NONE'; e=[]
    for k,x in enumerate(c.decode(video=0)):
        if k%2==phase: e.append(x.to_ndarray(format='yuv420p'))
    c.close(); c=av.open(f); r=av.AudioResampler(format='s16',layout='mono',rate=SR); s=[]
    if c.streams.audio:
        for x in c.decode(audio=0): s+=[y.to_ndarray()[0] for y in r.resample(x)]
    c.close(); L=len(e); s=np.concatenate(s) if s else np.zeros(0,np.int16); s=np.pad(s[:L*PER],(0,max(0,L*PER-len(s)))); return np.stack(e),s
class Lives:
    def __init__(s,n=64,T=15,seed=0,held=False,threads=1,ahead=2,part=(0,1)):
        s.n,s.T,s.held=n,T,held; s.r=np.random.default_rng(seed); s.who=[w for w in WHO if week(w,held)]; s.who=[s.who[i%len(s.who)] for i in range(n)]
        s.weeks={w:week(w,held) for w in set(s.who)}; s.at=[]; same={}
        for i,w in enumerate(s.who): k=same.setdefault(w,0); same[w]+=1; s.at.append((k,s.who.count(w)))      # spread evenly over the week
        s.at=[int(len(s.weeks[w])*(k+s.r.random())/m) for w,(k,m) in zip(s.who,s.at)]; s.last=[None]*n; s.lived=0; s.mine=range(n)[part[0]::part[1]]
        s.buf=[[] for _ in range(n)]; s.pool=ThreadPoolExecutor(threads); s.todo=[[] for i in range(n)]; [s.todo[i].append(s.ask(i)) for _ in range(ahead) for i in s.mine]
        s.q=queue.Queue(3); threading.Thread(target=s.go,daemon=True).start()
    def ask(s,i):
        W=s.weeks[s.who[i]]
        if s.at[i]>=len(W): s.weeks[s.who[i]]=W=week(s.who[i],s.held); s.at[i]%=len(W)      # the week again, with what has arrived since
        f=W[s.at[i]]; s.at[i]+=1; c=clock(f); go=s.last[i] is not None and 0<c-s.last[i]<31; s.last[i]=c; return s.pool.submit(s.read,f,go)
    def read(s,f,go):
        for _ in range(3):
            try: e,a=piece(f); return e,a,go
            except Exception as x: err=x; time.sleep(.5)
        print('unread',f,repr(err)[:100],flush=True); return None
    def stretch(s,i):
        need=s.T; E,A,C=[],[],[]
        while need:
            if not s.buf[i]:
                o=s.todo[i].pop(0).result(); s.todo[i].append(s.ask(i))
                if o is None or not len(o[0]): continue
                s.buf[i]=[o[0],o[1],not o[2]]
            e,a,cut=s.buf[i]; k=min(need,len(e)); E.append(e[:k]); A.append(a[:k*PER]); z=np.zeros(k,bool); z[0]=cut; C.append(z); need-=k; s.buf[i]=[e[k:],a[k*PER:],False] if k<len(e) else []
        return np.concatenate(E),np.concatenate(A),np.concatenate(C)
    def go(s):
        try: s.go_()
        except RuntimeError: pass      # the house is closing
    def go_(s):
        import torch
        while True:
            o=[s.stretch(i) for i in s.mine]; e,a,c=[np.stack(x) for x in zip(*o)]; s.q.put([torch.from_numpy(x) for x in (e,a,c)])      # looks N T 384 256 | sound N T*3200 | cut: this look does not follow the one before
    def next(s): s.lived+=s.n*s.T; return s.q.get()
def _house(q,w,part):
    import torch, multiprocessing as mp
    def gone():
        mp.parent_process().join(); os._exit(0)      # when the brain's process ends, so does the reading
    threading.Thread(target=gone,daemon=True).start(); L=Lives(*w,part=part)
    while True: q.put(L.q.get())
class Apart:
    """the same, read in K houses of their own, so that reading does not hold up the brain"""
    def __init__(s,n,T,seed,held=False,K=4):
        import torch.multiprocessing as mp
        c=mp.get_context('spawn'); s.K=K; s.q=[c.Queue(3) for _ in range(K)]; s.p=[c.Process(target=_house,args=(s.q[k],(n,T,seed,held),(k,K)),daemon=True) for k in range(K)]; [p.start() for p in s.p]; s.r=queue.Queue(3); s.n,s.T=n,T; threading.Thread(target=s.go,daemon=True).start()
    def go(s):
        import torch
        while True:
            o=[q.get() for q in s.q]; h=[]
            for j in range(3):
                x=torch.empty((s.n,*o[0][j].shape[1:]),dtype=o[0][j].dtype,pin_memory=True)
                for k in range(s.K): x[k::s.K]=o[k][j]
                h.append(x)
            s.r.put(h)
    def next(s): return s.r.get()
