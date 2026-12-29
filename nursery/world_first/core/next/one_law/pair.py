"""own life against every other life, birth by birth (same birth, same box) : mean difference, its error, births won / equal / lost"""
import sys, numpy as np
def read(f):
    R={}
    for l in open(f):
        p=l.split(); R[p[0]]={a:float(b) for a,b in zip(p[1::2],p[2::2])}
    return R
for H in (2,8):
    own=read('final/h%d_own.txt'%H); print('life of %d hours, %d births'%(H,len(own)))
    for who in ('lot','copy','stay','turn','same','off','clock','listen','twin','tape','table','perfect','shaky'):
        o=read('final/h%d_%s.txt'%(H,who)); out=[]
        for k in ('knows','limbs','goes','alone'):
            d=np.array([own[b][k]-o[b][k] for b in own]); out.append('%s %+.2f +- %.2f (%d/%d/%d)'%(k,d.mean(),d.std(ddof=1)/len(d)**.5,(d>0).sum(),(d==0).sum(),(d<0).sum()))
        print('  own - %-8s'%who,' | '.join(out))
own2=read('final/h2_own.txt'); lot8=read('final/h8_lot.txt'); d=np.array([own2[b]['knows']-lot8[b]['knows'] for b in own2]); l=np.array([own2[b]['looks'] for b in own2]); m=np.array([lot8[b]['looks'] for b in own2])
print('own 2 h (%.0f sounding looks) - lottery 8 h (%.0f sounding looks) : knows %+.2f +- %.2f, births won %d of %d'%(l.mean(),m.mean(),d.mean(),d.std(ddof=1)/len(d)**.5,(d>0).sum(),len(d)))
