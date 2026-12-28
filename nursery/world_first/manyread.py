"""Reading longer lives with many bodies: how well is each stay foreseen, by whether the body is new or back, and how long it was away (12-28)"""
import sys,os,numpy as np,longbrain as L
from longexam import share,over,doubts
def load(nm,n=None): z=np.load(L.O+f'many_{nm}.npz'); return [z[k][:n] for k in('B','D','W')]
def target(B): s=B[:,7::8,32:].astype(float).sum(2); return s[:,1:]-s[:,:-1]
KIND=('first','new','back <=50','back 51-96','back 97+'); PART=((1,3),(4,10),(11,20))
def places(W):
    """stroke k+1 of the life is column k; for each column: kind of stay (0 first, 1 new, 2.. back by absence) and which stroke of the stay it is, from 1"""
    n,S=W.shape; G=np.zeros((n,S),int); Q=np.zeros((n,S),int)
    for i in range(n):
        last={}; g=0; q=0
        for k in range(S):
            w=W[i,k]
            if k==0 or w!=W[i,k-1]: q=0; g=0 if k==0 else 1 if w not in last else 2 if k-last[w]-1<=50 else 3 if k-last[w]-1<=96 else 4
            q+=1; last[w]=k; G[i,k]=g; Q[i,k]=q
    return G[:,1:],Q[:,1:]
def masks(W): G,Q=places(W); return {(KIND[g],p):(G==g)&(Q>=p[0])&(Q<=p[1]) for g in range(5) for p in PART}
def share1(P,Y,m): v=((Y-P)**2*m).sum(1); t=((Y-Y[m].mean())**2*m).sum(1); return v/t.mean()      # lives that lack the place count nothing on either side
def table(P,Y,W):
    M=masks(W); print(' '*22+' '.join(f'{k:>11s}' for k in P)); R={}
    for (g,p),m in M.items(): R[g,p]={k:share1(q,Y,m) for k,q in P.items()}; print(f'{g:11s} {p[0]:2d} to {p[1]:2d}  '+' '.join(f'{1-v.mean():11.3f}' for v in R[g,p].values()),flush=True)
    return R
if __name__=='__main__':
    B,D,W=load('practice',int(os.environ.get('N','300'))); Y=target(B); P={}
    for a in sys.argv[1:]:      # NAME[:SLOTS:EVERY]
        n,*o=a.split(':'); o=o or['8','12']; os.environ['SLOTS'],os.environ['EVERY']=o; os.environ.pop('NOKEEP',None)
        if o[0]=='0': os.environ['SLOTS']='8'; os.environ['NOKEEP']='1'
        P[a.replace('keeps_','k')]=L.says(n,B,D)
    table(P,Y,W)
