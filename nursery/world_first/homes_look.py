import sys,os,numpy as np,homes,longbrain as L,manyread as M
B,D,W=M.load('practice',200); Y=M.target(B); P={}; nm='keeps_11'
def look(Z,N,W):
    home=Z%N; r=dict(kept=0,back=0,own=0,split=0); 
    for i in range(len(W)):
        w=W[i,1:]; ends={}; 
        for k in range(1,len(w)+1):
            if k==len(w) or w[k]!=w[k-1]:
                b=w[k-1]; hk=home[i,k-1]
                if b in ends: r['back']+=1; r['own']+=ends[b][0]==hk and not any(home[i,q]==hk and Z[i,q]>=N for q in range(ends[b][1]+1,k))
                ends[b]=(hk,k-1)
    return r['own']/r['back']
for o in((4,4,1,.8),(4,8,2,.8),(4,8,1,.8),(6,8,2,.8),(6,4,1,.8),(4,8,2,.85)):
    k=dict(zip(('PLACES','LAG','EDGE','SLOW'),o)); P[str(o)[1:-1].replace(' ','')],Z=homes.says(nm,B,D,tell=True,**k); print(o,'opened %.1f'%(Z>=o[0]).sum(1).mean(),'returns that end in the place they left %.2f'%look(Z,o[0],W),flush=True)
for N,lag in((4,4),(6,4)): P[f'told {N},{lag}'],Z=homes.says(nm,B,D,tell=True,truth=W[:,1:],PLACES=N,LAG=lag); print('told',N,'opened %.1f'%(Z>=N).sum(1).mean(),'%.2f'%look(Z,N,W))
for o in('0:12','4:36','24:12'): os.environ['SLOTS'],os.environ['EVERY']=o.split(':'); os.environ.pop('NOKEEP',None); os.environ.update(dict(NOKEEP='1',SLOTS='8') if o[0]=='0' else {}); P['clock '+o]=L.says(nm,B,D)
M.table(P,Y,W)
