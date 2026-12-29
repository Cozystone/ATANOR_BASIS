import glob,re,collections,sys
D=collections.defaultdict(list); days=[float(x) for x in sys.argv[2].split(',')]
for f in glob.glob(f'r_{sys.argv[1]}_*.txt'):
    p=f[:-4].split('_'); nz,sp,un,fl,s=p[2:7]
    for l in open(f):
        m=re.search(r'day (\S+) \| familiar (\S+) (\S+) worst (\S+) .*never \S+ (\S+) \| learnt \S+ then (\S+) \| level (\S+) (\S+) .*half: familiar (\S+) brand-new (\S+) never (\S+) \| wrong: (\S+) (\S+)',l)
        if m and float(m[1]) in days: D[(float(nz),int(sp),float(un),float(fl),float(m[1]))].append([float(m[i]) for i in (3,6,5,9,10,11,12,13,7,8)])
        elif 'BROKE' in l: print('BROKE',f)
for k in sorted(D): v=D[k]; n=len(v); a=[sum(r[i] for r in v)/n for i in range(10)]; print('noise %g spread %d unrest %g floor %g day %g lives %d | goes on: familiar %.2f (lowest %.2f) new %.2f never %.2f | half: familiar %.2f (lowest %.2f) new %.2f never %.2f | wrong %.2f %.2f | level %.2f-%.2f'%(*k,n,a[0],min(r[0] for r in v),a[1],a[2],a[3],min(r[3] for r in v),a[4],a[5],a[6],a[7],min(r[8] for r in v),max(r[9] for r in v)))
