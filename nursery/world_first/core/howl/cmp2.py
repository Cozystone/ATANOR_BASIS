import numpy as np
def T(f):
    R={}
    for l in open(f):
        p=l.split()
        for a,b in zip(p[1::2],p[2::2]): R.setdefault(a,[]).append(float(b))
    return R
V=[('howl 15:55',('h_wires.txt','h_ill.txt')),('ring',('../gear/i_wires.txt','../gear/ii_wires.txt')),('now',('g_ring2.txt','g_ill.txt')),('now, tape',('g_ring2_tape.txt','g_ill_tape.txt'))]
D=[]
for n,fs in V:
    d={}
    for f in fs: d.update(T(f))
    D.append(d); print(n,len(next(iter(d.values()))),'births')
print('%-18s'%''+''.join('%26s'%v[0] for v in V))
for k in D[2]:
    if k in('teeth','tied','teethsung','teethout','nolearnteeth'): continue
    print('%-18s'%k+''.join('%26s'%('%.3f (%.3f..%.3f)'%(np.median(d[k]),min(d[k]),max(d[k]))) if k in d else '%26s'%'-' for d in D))
