"""Lives of 960 looks in which the hand carries each movement through (16 looks), a new body each (names drawn anew, mirrored, colours changed).  Only the look before and the last look of every stroke are kept.  python lives.py SEED N"""
import sys,pickle,numpy as np,multiprocessing as mp; from worlds import lived; from bodies import Body; O='D:/ATANOR-experiments/world-first/out/'
def one(x):
    seed,n,hold=x; g=np.random.default_rng(seed); names=lived(); w=Body([names[seed%len(names)]],int(g.integers(1<<30)),False); w.left=10**9; e=w.move(0)[0]; F=[e]; J=[]; bag=[]
    for _ in range(n):
        if not bag: bag=list(g.permutation(5))
        j=int(bag.pop())
        for _ in range(hold): e=w.move(j)[0]
        F.append(e); J.append(j)
    return np.stack(F),np.array(J),w.name
if __name__=='__main__':
    S,n=int(sys.argv[1]),int(sys.argv[2])
    with mp.Pool(14) as p: X=p.map(one,[(S*100000+i,60,16) for i in range(n)],chunksize=4)
    np.savez(O+f'lives_{S}.npz',F=np.stack([x[0] for x in X]),J=np.stack([x[1] for x in X]),W=np.array([x[2] for x in X])); print(len(X),'lives; worlds',len({x[2] for x in X}))
