import sys,numpy as np,os
def rd(f):
    R={}
    if not os.path.exists(f): return R
    for l in open(f):
        p=l.split(); R.setdefault(p[2],{})[int(p[0])]={k:float(x) for k,x in zip(p[3::2],p[4::2])}
    return R
print('%-9s | %-28s | %-21s | %-21s | %-15s | %-15s | %-15s | wins: own>lottery own>other gear>unsettled'%('room','own hand: new settled (share of time on new)','unsettled echo','tired echo','other birth','lottery','perfect'))
for lab in sys.argv[1:]:
    g=rd('r_Z_%s_gear.txt'%lab); u=rd('r_Z_%s_unsettled.txt'%lab); t=rd('r_Z_%s_tired.txt'%lab)
    if not g: continue
    S=sorted(g['own']); v=lambda R,w,k='setnew':np.array([R[w][s][k] for s in S])
    e=lambda a:'%.3f (%.3f)'%(a.mean(),a.std(ddof=1)/len(a)**.5)
    o=v(g,'own')
    print('%-9s | %s time %.2f knew %.2f     | %s time %.2f | %s time %.2f | %s | %s | %s knew %.2f | %d %d %d of %d'%(lab,e(o),v(g,'own','tnew').mean(),v(g,'own','knew').mean(),e(v(u,'own')),v(u,'own','tnew').mean(),e(v(t,'own')),v(t,'own','tnew').mean(),e(v(g,'other')),e(v(g,'lottery')),e(v(g,'perfect')),v(g,'perfect','knew').mean(),(o>v(g,'lottery')).sum(),(o>v(g,'other')).sum(),(o>v(u,'own')).sum(),len(S)))
