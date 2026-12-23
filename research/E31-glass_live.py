import numpy as np, time, resource, sys
d=np.load(sys.argv[1]); w={k[2:]:d[k] for k in d.files if k[:2]=='w:'}; g=lambda k:(w[k+'.weight'],w.get(k+'.bias',0)); sg=lambda x:1/(1+np.exp(-x)); lin=lambda k,x:g(k)[0]@x+g(k)[1]; H,P,Q=176,24,12
Wx,Wh,bx,bh=(w[f'cell.{q}_l0'] for q in ('weight_ih','weight_hh','bias_ih','bias_hh')); see,seeb=g('see'); th,thb=g('thing.1'); lk=w['look.weight']; rd=w['read.weight']; wh=w['where']
def beat(L,rest,felt,snd,h,S):
    x=np.concatenate([L.ravel(),snd,rest,felt]); a=Wx@x+bx; b=Wh@h+bh; r=sg(a[:H]+b[:H]); z=sg(a[H:2*H]+b[H:2*H]); c=np.tanh(a[2*H:]+r*b[2*H:]); h=(1-z)*c+z*h
    p=np.tanh(lin('pre',np.concatenate([h,x]))); p=p/np.sqrt(p@p); q,keep=sg(lin('gate',h)); S=S*keep+np.outer((np.tanh(lin('post',h))-S@p)*q,p)
    o=np.tanh(L@see.T+seeb+wh+lin('ctx',np.concatenate([h,snd]))+(L@lk.T)@S.T@rd.T)@th.T+thb; l=lin('act.2',np.tanh(lin('act.0',h))).reshape(4,2)[:,0].copy(); l[:3]+=o[:,0]; return l,h,S
look,rest,felt,snd,lg=(d[k] for k in ('look','rest','felt','sound','lg')); T=[]; worst=0; same=n=0
def life(j,pace=0):
    global worst,same,n
    h=np.zeros(H,np.float32); S=np.zeros((Q,P),np.float32)
    for t in range(64):
        t0=time.perf_counter(); l,h,S=beat(look[t,j],rest[t,j],felt[t,j],snd[t,j],h,S); T.append(time.perf_counter()-t0); worst=max(worst,float(abs(l-lg[t,j]).max())); same+=l.argmax()==lg[t,j].argmax(); n+=1
        if pace: time.sleep(max(0,pace-(time.perf_counter()-t0)))
for _ in range(8):
    for j in range(5): life(j)
s=np.sort(T)*1e3; print('beats',n,'| same choice as on the PC',same/n,'| largest difference',round(worst,6),'| one beat ms: middle',round(s[len(s)//2],2),'slowest 1 in 100',round(s[int(len(s)*.99)],2))
c0=time.process_time(); t0=time.perf_counter()
for j in range(5): life(j,.1)
print('ten beats a second for',round(time.perf_counter()-t0),'s: share of one core',round((time.process_time()-c0)/(time.perf_counter()-t0),4),'| whole program MB',round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
