"""python sum_noise.py [DAYS] : mean over births, per noise and per threshold; reads the finished file or the parts"""
import re,sys,glob,collections
D=collections.defaultdict(list); want=[float(x) for x in sys.argv[1].split(',')] if len(sys.argv)>1 and sys.argv[1]!='-' else None
files=sys.argv[2:] or glob.glob('noise1.txt') or glob.glob('part_*.txt')
for f in files:
    for l in open(f):
        m=re.search(r'how (\S+) open (\S+) N (\d+) seed (\d+) day (\S+) \| familiar \S+ (\S+) worst (\S+) .*never \S+ (\S+) \| learnt \S+ then (\S+) \| level (\S+) (\S+) .*noise (\S+) trust (\S+) counts (\S+)',l)
        if not m: continue
        d=float(m[5])
        if want and d not in want: continue
        D[(float(m[12]),m[2].split(',')[-1],int(m[3]),d)].append([float(m[i]) for i in (6,9,8,10,11,13,14)])
for k in sorted(D):
    v=D[k]; n=len(v); print('noise %g threshold %-6s N %d day %-4g lives %d | familiar %.3f (lowest %.2f) brand-new %.3f never %.2f | level %.2f-%.2f | settled at %.2g, counts %.2f'%(*k,n,sum(r[0] for r in v)/n,min(r[0] for r in v),sum(r[1] for r in v)/n,sum(r[2] for r in v)/n,min(r[3] for r in v),max(r[4] for r in v),sum(r[5] for r in v)/n,sum(r[6] for r in v)/n))
