import sys,numpy as np
K=('share','silent','goodstays','badstays','goodlen','badlen','pushgood','pushbad','now','settled','nnow','nsettled')
for f in sys.argv[1:]:
    a=[]
    for l in open(f):
        p=l.split(); d=dict(zip(p[1::2],p[2::2])); a.append([float(d[x]) for x in K])
    a=np.array(a); print('%-22s n %d | '%(f,len(a))+' '.join('%s %.2f'%(x,np.mean(a[:,i])) for i,x in enumerate(K))+' | settled err %.3f'%(a[:,9].std(ddof=1)/len(a)**.5))
