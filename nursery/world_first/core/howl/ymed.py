import sys,re,numpy as np
for f in sys.argv[1:]:
    R={}; br=0
    for l in open(f):
        if 'BROKE' in l: br+=1; continue
        if not l.startswith('mode'): continue
        n=[float(x) for x in re.findall(r'-?\d+\.\d+|-?\d+',l)]; d=n[2]; R.setdefault(d,[]).append(n)
    print(f,'broken',br)
    for d in sorted(R):
        a=np.array(R[d]); m=np.median(a,0); print('   day %5g n %d familiar fancy %.3f (%.2f) hand %.3f (%.2f) | new fancy %.3f hand %.3f (%.2f) | never fancy %.3f hand %.3f | level %.2f..%.2f loud %.2f'%(d,len(a),m[3],a[:,3].min(),m[4],a[:,4].min(),m[5],m[6],a[:,6].min(),m[7],m[8],a[:,9].min(),a[:,10].max(),m[12]))
