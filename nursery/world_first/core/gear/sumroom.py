import sys,numpy as np
for fn in sys.argv[1:]:
    R={}
    for l in open(fn):
        p=l.split(); d={'seed':p[0]}; i=1
        while i<len(p):
            if p[i] in('third','fourth'): d[p[i]]=sum(map(int,p[i+1:i+5])); i+=5; continue
            d[p[i]]=p[i+1]; i+=2
        R[int(p[0])]=d
    v=lambda k:np.array([float(d[k]) for d in R.values()])
    pl=v('plays'); act=pl>=20; know=[]; notknow=[]
    for d in R.values():
        for b in 'ABCD': (know if int(d[b])>=5 else notknow if int(d[b])==0 else []).append(float(d['know'+b]))
    print(f"{fn:22s} births {len(R)} plays median {np.median(pl):.0f} ({pl.min():.0f}..{pl.max():.0f}) set >=20: {act.sum()}  still going in the last quarter: {(v('fourth')>0).sum()} | inside median {np.median(v('inside')):.4f} max {v('inside').max():.4f} wires median {np.median(v('wires')):.4f} max {v('wires').max():.4f} | knows boxes it played>=5: {np.median(know) if know else float('nan'):.2f} (n {len(know)}) never played: {np.median(notknow) if notknow else float('nan'):.2f} (n {len(notknow)}) | goes on {np.median(v('goeson')[act]) if act.any() else float('nan'):.2f} | own share {np.median(v('own')):.2f}")
