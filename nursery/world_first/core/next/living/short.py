import sys,numpy as np
K=('share','silent','goodlen','badlen','pushgood','pushbad','now','settled','nnow','nsettled')
def rd(f):
    R={}
    for l in open(f):
        p=l.split(); d=dict(zip(p[1::2],p[2::2])); R[int(p[0])]=[float(d[x]) for x in K]
    return R
base=None
for f in sys.argv[1:]:
    R=rd(f); a=np.array([R[s] for s in sorted(R)]); m=a.mean(0); e=a.std(0,ddof=1)/len(a)**.5
    print('%-26s n%d share %.2f silent %.2f len %4.0f/%4.0f push %.2f/%+.2f | now %.2f (%.2f) settled %.3f (%.3f) | known now %.2f settled %.2f of 4'%(f[2:-4],len(a),m[0],m[1],m[2],m[3],m[4],m[5],m[6],e[6],m[7],e[7],m[8],m[9]))
