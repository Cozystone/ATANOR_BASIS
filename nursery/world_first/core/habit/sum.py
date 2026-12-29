import sys,numpy as np
for f in sys.argv[1:]:
    R=[]
    for l in open(f):
        p=l.split('|')[0].split(); R.append({a:float(b) for a,b in zip(p[1::2],p[2::2])})
    v=lambda k:np.array([d[k] for d in R]); a=v('plays')>=40
    print('%-16s births %d plays %.0f | inside %.2f, boxes known inside %.2f of 4 ; by hand %.2f, kinds %.2f | first half: follow %.2f luck %.2f | second: follow %.2f old %.2f luck %.2f same %.2f sure %.2f'%(f,a.sum(),np.median(v('plays')),v('inside')[a].mean(),v('insides')[a].mean(),v('know')[a].mean(),v('kinds')[a].mean(),v('follow1')[a].mean(),v('luck1')[a].mean(),v('follow2')[a].mean(),v('old2')[a].mean(),v('luck2')[a].mean(),v('same2')[a].mean(),v('sure2')[a].mean()))
