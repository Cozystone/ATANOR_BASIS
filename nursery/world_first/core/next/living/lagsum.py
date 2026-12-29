import sys,numpy as np
for f in sys.argv[1:]:
    R={}
    for l in open(f):
        p=l.split()
        for a,b in zip(p[1::2],p[2::2]):
            R.setdefault(a,[]).append(float('nan') if 'nan' in b or 'inf' in b else float(b))
    print('==',f)
    for z in ('new','old','hiss'):
        for q,n in (('y','quick less slow'),('w','quick alone   '),('s','slow alone    ')):
            print(z.ljust(5),n,' with the toy j looks later:',' '.join('%+.3f'%np.nanmean(R['%s_%s%d'%(z,q,j)]) for j in range(7)))
        print(z.ljust(5),'likeness of the slow foretelling with the sound of just now: %.3f'%np.nanmean(R[z+'_slowlikejustnow']))
