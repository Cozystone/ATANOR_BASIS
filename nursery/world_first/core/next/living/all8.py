# all eight tunes together, settled: does the own life win on the whole, not only on the new ones?   and paired comparisons between programs
import sys,numpy as np
def rd(f):
    R={}
    for l in open(f):
        p=l.split(); R.setdefault(p[2],{})[int(p[0])]={k:float(x) for k,x in zip(p[3::2],p[4::2])}
    return R
def pr(n,q): print('   %-34s %+.3f (%.3f)  better in %d of %d'%(n,q.mean(),q.std(ddof=1)/len(q)**.5,(q>0).sum(),len(q)))
for r in 'AB':
    g=rd('r_Q%s_gear.txt'%r); S=sorted(g['own']); al=lambda R,w:np.array([(R[w][s]['setnew']+R[w][s]['setold'])/2 for s in S]); nw=lambda R,w:np.array([R[w][s]['setnew'] for s in S])
    print('ROOM',r,'all eight tunes, settled:',' '.join('%s %.3f'%(w,al(g,w).mean()) for w in ('start','own','lottery','turn','other','shuffled','same','perfect')))
    for w in ('start','lottery','turn','other','shuffled','same','perfect'): pr('all eight: own less '+w,al(g,'own')-al(g,w))
    for n in ('tape','unsettled','rest','echo','surprise','ahead','dice','whole','turned'):
        u=rd('r_Q%s_%s.txt'%(r,n)); pr('new ones: my hand less '+n,nw(g,'own')-nw(u,'own'))
    import glob
    best=max(glob.glob('r_Q%s_*tire_*.txt'%r),key=lambda f:np.mean([rd(f)['own'][s]['setnew'] for s in S])); pr('new ones: less best tired '+best[6:-4],nw(g,'own')-nw(rd(best),'own'))
