"""What an eye and an ear would receive from the real clips (VGGSound, already on this disk; 10 s each).  Eye: 64x64 colour, 8 looks a second.  Ear: 64 bands of a cochlea-like scale, 80 slices a second (10 to a look), loudness in logs.
No labels here; the kinds go to a file of their own that only the exams read.      python prep.py WORKERS"""
import sys, os, glob, csv, random, numpy as np, multiprocessing as mp
S,FPS,SEC,SR,HOP,MEL=64,8,10,16000,200,64; T=FPS*SEC; ROOT='D:/ATANOR-experiments/world-first/data/'
def mel():
    f=np.linspace(0,SR/2,257); m=lambda x:2595*np.log10(1+x/700); p=np.linspace(m(50),m(7600),MEL+2); h=700*(10**(p/2595)-1); B=np.zeros((MEL,257),np.float32)
    for i in range(MEL): B[i]=np.maximum(0,np.minimum((f-h[i])/(h[i+1]-h[i]),(h[i+2]-f)/(h[i+2]-h[i+1])))
    return B/np.maximum(B.sum(1,keepdims=True),1e-6)
M=mel(); WIN=np.hanning(512).astype(np.float32)
def one(x):
    import av, cv2; cv2.setNumThreads(1)
    try:
        c=av.open(x); v=c.streams.video[0]; v.thread_type='NONE'; fr=np.zeros((T,S,S,3),np.uint8); at=0; last=None
        for f in c.decode(v):
            t=float(f.pts*v.time_base) if f.pts is not None else at/FPS
            if last is not None and t*FPS<at: continue
            w,h=f.width,f.height; z=f.to_ndarray(format='rgb24',width=max(S,round(w*S/min(w,h)))//2*2,height=max(S,round(h*S/min(w,h)))//2*2); H,W=z.shape[:2]; z=z[(H-S)//2:(H-S)//2+S,(W-S)//2:(W-S)//2+S]; last=z
            while at<T and at<=t*FPS: fr[at]=z; at+=1
            if at>=T: break
        if at<T*.8: return None
        fr[at:]=last; c.close(); hasattr(x,'seek') and x.seek(0); c=av.open(x); a=c.streams.audio[0]; r=av.AudioResampler(format='flt',layout='mono',rate=SR); s=[]
        for f in c.decode(a): s+=[y.to_ndarray()[0] for y in r.resample(f)]
        s=np.concatenate(s)[:SR*SEC]; 
        if len(s)<SR*SEC*.8: return None
        s=np.pad(s,(256,SR*SEC-len(s)+256)); n=SEC*SR//HOP; ix=np.arange(512)[None]+HOP*np.arange(n)[:,None]; p=np.abs(np.fft.rfft(s[ix]*WIN,axis=1))**2; e=np.log10(p@M.T+1e-6)      # about -6 .. 3
        return fr,np.clip((e+6)*28,0,255).astype(np.uint8)
    except Exception: return None
if __name__=='__main__':
    fs=sorted(glob.glob('D:/atanor_data/vggsound/*.mp4')+glob.glob('D:/atanor_data/vggsound_direct/**/*.mp4',recursive=True)); seen={}; [seen.setdefault(os.path.basename(f),f) for f in fs]; fs=sorted(seen.values()); random.Random(1).shuffle(fs); N=len(fs); print(N,flush=True)
    E=np.lib.format.open_memmap(ROOT+'eye.npy','w+',np.uint8,(N,T,S,S,3)); A=np.lib.format.open_memmap(ROOT+'ear.npy','w+',np.uint8,(N,SEC*SR//HOP,MEL)); names=[]; k=0
    with mp.Pool(int(sys.argv[1])) as p:
        for f,o in zip(fs,p.imap(one,fs,chunksize=8)):
            if o is None: continue
            E[k],A[k]=o; names.append(os.path.basename(f)); k+=1
            if k%2000==0: print(k,flush=True)
    E.flush(); A.flush(); open(ROOT+'names.txt','w').write('\n'.join(names)); print('END',k,flush=True)
