"""Many lives at once, each one lived in order: 64 streams of real first-person days (six people, one house, one week), every stream going on from where it was.
A stream never skips about: it walks through one person's week piece by piece and, at the end, begins that week again.  What it hands over is what a head receives: a round view (256x256, 5 looks a second) and the sound at that head (16 kHz).
Held out and never lived by any of the six: the seventh day (HELD).  (Until 12-30 22:50 two single days were held out, which housemates had lived: found by the breaker.)"""
import os, sys, glob, threading, queue, time, numpy as np
from concurrent.futures import ThreadPoolExecutor
R='D:/ATANOR-experiments/newborn/lives/'; HZ=5; SR=16000; PER=SR//HZ; HELD='DAY7'; WHO=['A1_JAKE','A2_ALICE','A3_TASHA','A4_LUCIA','A5_KATRINA','A6_SHURE']
def clock(f): h=os.path.basename(f)[:-4].split('_')[-1]; d=int(os.path.basename(f)[3]); return d*86400+int(h[:2])*3600+int(h[2:4])*60+int(h[4:6])+int(h[6:8])/20
def week(who,held=False):
    if held and os.path.exists(R+'../day7.txt'): return [R+l for l in open(R+'../day7.txt').read().split() if l.startswith(who)]      # the same film for every birth that is asked
    days=os.environ.get('DAYS','')
    if not held and os.path.exists(R+'../weeks.txt'): return [R+l for l in open(R+'../weeks.txt').read().split() if l.startswith(who+'/') and l.split('/')[1] in (days or l)]      # one list for every counted birth, written down when the gathering had ended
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
    def __init__(s,n=64,T=15,seed=0,held=False,threads=1,ahead=2,part=(0,1),at=None):
        s.n,s.T,s.held=n,T,held; s.r=np.random.default_rng(seed); s.who=[w for w in WHO if week(w,held)]; s.who=[s.who[i%len(s.who)] for i in range(n)]
        s.weeks={w:week(w,held) for w in set(s.who)}; s.at=[]; same={}
        for i,w in enumerate(s.who): k=same.setdefault(w,0); same[w]+=1; s.at.append((k,s.who.count(w)))      # spread evenly over the week
        s.at=[int(len(s.weeks[w])*(k+s.r.random())/m) for w,(k,m) in zip(s.who,s.at)]; s.last=[None]*n; s.lived=0; s.mine=range(n)[part[0]::part[1]]; s.off=[None]*n
        if at is not None:      # go on exactly from where every life stood: which piece, how many looks of it are gone
            s.at=[int(x) for x in at[:,0]]; s.off=[int(x) for x in at[:,1]]
        s.now=[(0,0)]*n; s.names=[[] for _ in range(n)]
        s.buf=[[] for _ in range(n)]; s.pool=ThreadPoolExecutor(threads); s.todo=[[] for i in range(n)]; [s.todo[i].append(s.ask(i)) for _ in range(ahead) for i in s.mine]
        s.q=queue.Queue(3); threading.Thread(target=s.go,daemon=True).start()
    def ask(s,i):
        W=s.weeks[s.who[i]]
        if s.at[i]>=len(W): s.weeks[s.who[i]]=W=week(s.who[i],s.held); s.at[i]%=len(W)      # the week again, with what has arrived since
        f=W[s.at[i]]; s.names[i].append(s.at[i]); s.at[i]+=1; c=clock(f); go=s.last[i] is not None and 0<c-s.last[i]<31; s.last[i]=c; return s.pool.submit(s.read,f,go)
    def read(s,f,go):
        for _ in range(3):
            try: e,a=piece(f); return e,a,go
            except Exception as x: err=x; time.sleep(.5)
        print('unread',f,repr(err)[:100],flush=True,file=sys.stderr); return None
    def stretch(s,i):
        need=s.T; E,A,C=[],[],[]
        while need:
            if not s.buf[i]:
                o=s.todo[i].pop(0).result(); s.todo[i].append(s.ask(i)); s.now[i]=(s.names[i].pop(0),0)
                if o is None or not len(o[0]): continue
                s.buf[i]=[o[0],o[1],not o[2]]
                if s.off[i] is not None:
                    u,s.off[i]=s.off[i],None; s.now[i]=(s.now[i][0],u); s.buf[i]=[o[0][u:],o[1][u*PER:],False] if u<len(o[0]) else []
                    if not s.buf[i]: continue
            e,a,cut=s.buf[i]; k=min(need,len(e)); E.append(e[:k]); A.append(a[:k*PER]); z=np.zeros(k,bool); z[0]=cut; C.append(z); need-=k; s.now[i]=(s.now[i][0],s.now[i][1]+k); s.buf[i]=[e[k:],a[k*PER:],False] if k<len(e) else []
        return np.concatenate(E),np.concatenate(A),np.concatenate(C),np.array(s.now[i],np.int64)
    def go(s):
        try: s.go_()
        except RuntimeError: pass      # the house is closing
    def go_(s):
        while True:
            o=[s.stretch(i) for i in s.mine]; s.q.put([np.stack(x) for x in zip(*o)])      # looks N T 384 256 | sound N T*3200 | cut: this look does not follow the one before
    def next(s):
        import torch
        s.lived+=s.n*s.T; o=s.q.get(); s.stand=o[3]; return [torch.from_numpy(x) for x in o[:3]]
def _slots(name,m,T,new,S=3):      # S stretches side by side in memory that two programs see
    from multiprocessing.shared_memory import SharedMemory
    F=[((m,T,384,256),np.uint8),((m,T*PER),np.int16),((m,T),np.bool_),((m,2),np.int64)]; b=[int(np.prod(f))*np.dtype(d).itemsize for f,d in F]; M=SharedMemory(name,create=new,size=S*sum(b)) if new else SharedMemory(name); o=[]
    for k in range(S):
        p=k*sum(b); o.append([np.ndarray(f,d,M.buf,p+sum(b[:j])) for j,(f,d) in enumerate(F)])
    return M,o
def house(n,T,seed,held,k,K,name,at=None):      # a reader by itself: no torch in it (that alone promised 2.5 GB a reader); it ends when the brain's program closes the line
    free=queue.Queue(); m=len(range(n)[k::K]); M,S=_slots(name,m,T,False)
    def hear():
        for l in sys.stdin: free.put(int(l))
        os._exit(0)
    threading.Thread(target=hear,daemon=True).start(); L=Lives(n,T,seed,held,part=(k,K),at=None if at is None else np.load(at))
    while True:
        o=L.q.get(); i=free.get()
        for x,y in zip(S[i],o): x[:]=y
        print(i,flush=True)
class Apart:
    """the same, read in K houses of their own, so that reading does not hold up the brain"""
    def __init__(s,n,T,seed,held=False,K=4,at=None):      # at: what .stand was (n x 2), to go on from there
        import subprocess; f=None
        if at is not None: f=os.path.join(os.environ.get('TEMP','.'),f'lives_at_{os.getpid()}_{id(s)}.npy'); np.save(f,np.asarray(at,np.int64))
        s.K=K; s.r=queue.Queue(3); s.n,s.T=n,T; s.h=[]
        for k in range(K):
            name=f'lives_{os.getpid()}_{id(s)}_{k}'; M,S=_slots(name,len(range(n)[k::K]),T,True); p=subprocess.Popen([sys.executable,'-B',os.path.abspath(__file__),'house',*map(str,(n,T,seed,int(held),k,K,name)),*([f] if f else [])],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)); [p.stdin.write(f'{i}\n') for i in range(len(S))]; p.stdin.flush(); s.h.append((M,S,p))
        threading.Thread(target=s.go,daemon=True).start()
    def go(s):
        import torch; pin=torch.cuda.is_available()
        while True:
            h=None
            for k,(M,S,p) in enumerate(s.h):
                l=p.stdout.readline()
                if not l: s.r.put(None); return
                i=int(l)
                if h is None: h=[torch.empty((s.n,*x.shape[1:]),dtype=torch.from_numpy(x[:1].copy()).dtype,pin_memory=pin) for x in S[i]]
                for x,y in zip(h,S[i]): x[k::s.K]=torch.from_numpy(y)
                try: p.stdin.write(f'{i}\n'); p.stdin.flush()
                except OSError: s.r.put(None); return      # the reader is gone: closed on purpose, or it ended (next() then says so)
            s.r.put(h)
    stand=None      # where every life stands in its film after the stretch handed over last
    def next(s):
        o=s.r.get()
        if o is None:
            if s.shut: threading.Event().wait()      # closed on purpose: whoever still asks just waits
            raise RuntimeError('a reader has ended')
        s.stand=o[3].numpy().copy(); return o[:3]
    shut=False
    def close(s): s.shut=True; [p.kill() for _,_,p in s.h]      # when nothing more is to be read
if __name__=='__main__' and sys.argv[1]=='house': house(*map(int,sys.argv[2:8]),*sys.argv[8:10])
