import sys,glob,numpy as np
def rd(f):
    R={}
    for l in open(f):
        p=l.split(); R.setdefault(p[2],{})[int(p[0])]={k:float(x) for k,x in zip(p[3::2],p[4::2])}
    return R
for l in sys.argv[1:]:
    g=rd('r_RG_%s.txt'%l); S=sorted(g['own']); v=lambda w,k='setnew':np.array([g[w][s][k] for s in S]); o=v('own')
    print('%-12s own %.3f lottery %.3f other birth %.3f perfect %.3f | own>lottery %d own>other %d of %d | time new %.2f old %.2f hiss %.2f quiet %.2f stays at new %4.0f'%(l,o.mean(),v('lottery').mean(),v('other').mean(),v('perfect').mean(),(o>v('lottery')).sum(),(o>v('other')).sum(),len(S),v('own','tnew').mean(),v('own','told').mean(),v('own','thiss').mean(),v('own','quiet').mean(),v('own','lnew').mean()))
