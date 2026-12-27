"""Worlds that answer to one's own acts (step two): the 108 game worlds that come with ale-py, none of them made by us.  Eye 64x64 colour, 7.5 looks a second (8 frames a look); ear from the console's own sound, the same 64 bands and 10 slices a look; hand: the 18 stick-and-button acts, held for a look.
No score is handed on.  A world that ends begins again; the child is not told, it only sees it.  Which world comes next is drawn by lot, a stay lasts 30 to 90 s.
KEPT: worlds never lived in rearing, for the exams."""
import numpy as np, multiprocessing as mp
SKIP={'tic_tac_toe_3d','video_chess','video_checkers','othello','backgammon','blackjack','casino','video_cube','hangman','basic_math','skiing','lost_luggage','word_zapper'}      # board and number games: almost nothing moves by itself
KEPT=['breakout','ms_pacman','freeway','seaquest','qbert','enduro','boxing','frostbite','montezuma_revenge','tennis','kangaroo','space_invaders','pitfall','road_runner','bowling','hero']
def all_worlds():
    import ale_py; from ale_py import roms; return [r for r in roms.get_all_rom_ids() if r not in SKIP and r not in ('combat','joust','maze_craze','space_war','surround','warlords','flag_capture')]
def lived(): return [w for w in all_worlds() if w not in KEPT]
SR=31400
def mel():
    f=np.linspace(0,SR/2,513); m=lambda x:2595*np.log10(1+x/700); p=np.linspace(m(50),m(7600),66); h=700*(10**(p/2595)-1); B=np.zeros((64,513),np.float32)
    for i in range(64): B[i]=np.maximum(0,np.minimum((f-h[i])/(h[i+1]-h[i]),(h[i+2]-f)/(h[i+2]-h[i+1])))
    return B/np.maximum(B.sum(1,keepdims=True),1e-6)
M=mel(); WIN=np.hanning(1024).astype(np.float32)
class World:
    def __init__(s,names,seed):
        import ale_py,cv2; ale_py.ALEInterface.setLoggerMode(ale_py.LoggerMode.Error); cv2.setNumThreads(1); s.cv=cv2; s.names=names; s.g=np.random.default_rng(seed); s.ale=None; s.left=0; s.tail=np.zeros(1024,np.float32); s.go()
    def go(s):
        import ale_py; from ale_py import roms; s.name=s.names[s.g.integers(len(s.names))]; s.ale=ale_py.ALEInterface(); s.ale.setInt('random_seed',int(s.g.integers(1<<30))); s.ale.setFloat('repeat_action_probability',0.); s.ale.setBool('sound_obs',True); s.ale.loadROM(roms.get_rom_path(s.name)); s.ale.reset_game(); s.acts=s.ale.getLegalActionSet(); s.left=int(s.g.integers(225,676)); s.tail[:]=0
        for _ in range(int(s.g.integers(1,60))): s.ale.act(0)
    def look(s,a):
        snd=[]; r=0
        for k in range(8):
            r+=s.ale.act(s.acts[a]); snd.append(np.asarray(s.ale.getAudio(),np.float32).ravel())
            if k==6: last=s.ale.getScreenRGB()
        over=s.ale.game_over(); f=s.big=np.maximum(last,s.ale.getScreenRGB()); f=s.cv.resize(f,(64,64),interpolation=s.cv.INTER_AREA); x=np.concatenate(snd); x=np.concatenate([s.tail,(x-x.mean())/128]); s.tail=x[-1024:]; n=len(x)-1024; at=(np.arange(1,11)*n//10); p=np.abs(np.fft.rfft(np.stack([x[i:i+1024] for i in at])*WIN,axis=1))**2; e=np.clip((np.log10(p@M.T+1e-6)+6)*28,0,255).astype(np.uint8); lives=s.ale.lives()
        if over: s.ale.reset_game()
        s.left-=1
        if s.left<=0: s.go()
        return f,e,r,lives,over
def forked(names,seed,n,warm=120):
    """n lives in worlds of these names, each moving by itself for warm looks; then from the very same moment two different acts, and what comes of each.  Kept only where the two pictures differ.  For the exam of the hand."""
    from hands import Hand; g=np.random.default_rng(seed); out=[]; tries=0
    while len(out)<n and tries<n*12:
        tries+=1; w=World([names[tries%len(names)]],int(g.integers(1<<30))); w.left=10**9; h=Hand(1,int(g.integers(1<<30))); E,A,D=[],[],[]; a=0
        for _ in range(warm): f,e,*_x=w.look(a); E.append(f); A.append(e); D.append(a); a=int(h.next()[0])
        x,y=g.choice(18,2,replace=False); st=w.ale.cloneState(include_rng=True); tail=w.tail.copy(); fx=w.look(x)[0]; w.ale.restoreState(st); w.tail=tail; fy=w.look(y)[0]
        if (np.abs(fx.astype(int)-fy).max(2)>40).sum()>=6: out.append((np.stack(E),np.stack(A),np.array(D),x,y,fx,fy,w.name))
    return out
def work(c,n,names,seed):
    w=[World(names,seed+i) for i in range(n)]; hand=None
    while True:
        a=c.recv()
        if a is None: return
        if isinstance(a,int):      # play a whole stretch by yourselves, each with its own restless hand (while the mind does not steer yet)
            if hand is None: from hands import Hand; hand=Hand(n,seed); did=np.zeros(n,int)
            E,A,D,N=np.empty((a,n,64,64,3),np.uint8),np.empty((a,n,10,64),np.uint8),np.empty((a,n),int),np.empty((a,n),int)
            for t in range(a):
                for i,x in enumerate(w): E[t,i],A[t,i]=x.look(int(did[i]))[:2]
                D[t]=did; did=hand.next(); N[t]=did
            c.send((E,A,D,N)); continue
        o=[x.look(int(y)) for x,y in zip(w,a)]; c.send((np.stack([x[0] for x in o]),np.stack([x[1] for x in o]),np.array([x[2:] for x in o],np.float32),[x.name for x in w]))
class Many:
    def __init__(s,n,names,seed,procs=16):
        s.cut=[len(x) for x in np.array_split(np.arange(n),procs)]; s.c=[]; at=0
        for k in s.cut: a,b=mp.Pipe(); p=mp.Process(target=work,args=(b,k,names,seed*1000+at),daemon=True); p.start(); s.c.append(a); at+=k
    def stretch(s,T):
        for c in s.c: c.send(T)
        o=[c.recv() for c in s.c]; return [np.concatenate([x[i] for x in o],1) for i in range(len(o[0]))]
    def step(s,a):
        at=0
        for c,k in zip(s.c,s.cut): c.send(a[at:at+k]); at+=k
        o=[c.recv() for c in s.c]; return np.concatenate([x[0] for x in o]),np.concatenate([x[1] for x in o]),np.concatenate([x[2] for x in o]),sum((x[3] for x in o),[])
if __name__=='__main__':
    import time; W=all_worlds(); print(len(W),'worlds,',len(lived()),'lived'); bad=[]
    for n in W:
        try: w=World([n],1); o=[w.look(i%18) for i in range(20)]; d=np.mean([np.abs(o[i+1][0].astype(int)-o[i][0]).mean() for i in range(19)]); s_=np.std([x[1] for x in o]); (d<.05 or s_<1) and bad.append((n,round(float(d),2),round(float(s_),1)))
        except Exception as e: bad.append((n,str(e)[:80]))
    print('still, silent or broken:',bad,flush=True); v=Many(96,lived(),1); v.step(np.zeros(96)); t=time.time(); [v.step(np.random.randint(0,18,96)) for _ in range(40)]; print('looks a second, 96 lives: %.0f'%(96*40/(time.time()-t)),flush=True)
