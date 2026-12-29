"""python sumd.py TAG DAYS : means over births; goes on by itself, fills in the half, how wrong the half is against saying nothing (1)"""
import glob,re,collections,sys
D=collections.defaultdict(list); days=[float(x) for x in sys.argv[2].split(',')]
for f in glob.glob(f'r_{sys.argv[1]}_*.txt'):
    p=f[:-4].split('_'); nz=p[2]; what='_'.join(p[3:-1])
    for l in open(f):
        m=re.search(r'N (\d+) seed (\d+) day (\S+) \| familiar (\S+) (\S+) worst (\S+) .*never \S+ (\S+) \| learnt \S+ then (\S+) \| level (\S+) (\S+) .*trust (\S+) .*half: familiar (\S+) brand-new (\S+) never (\S+) \| wrong: (\S+) (\S+)',l)
        if m and float(m[3]) in days: D[(float(nz),m[1],what,float(m[3]))].append([float(m[i]) for i in (5,8,7,12,13,14,15,16,9,10,11)])
        elif 'BROKE' in l: print('BROKE',f,l[:140])
for k in sorted(D): v=D[k]; n=len(v); a=[sum(r[i] for r in v)/n for i in range(11)]; print('noise %g N %s %s day %g lives %d | goes on: familiar %.2f (lowest %.2f) new %.2f never %.2f | half: familiar %.2f (lowest %.2f) new %.2f never %.2f | wrong %.2f %.2f | level %.2f-%.2f | R %.2g'%(*k,n,a[0],min(r[0] for r in v),a[1],a[2],a[3],min(r[3] for r in v),a[4],a[5],a[6],a[7],min(r[8] for r in v),max(r[9] for r in v),a[10]))
