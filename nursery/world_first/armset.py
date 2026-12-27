import sys,pickle,numpy as np,multiprocessing as mp,arm,time
if __name__=='__main__':
    t=time.time(); f,seed,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); j=[([seed*100000+i for i in k],seed*1000+q) for q,k in enumerate(np.array_split(np.arange(n),42))]
    with mp.Pool(14) as p: X=sum(p.map(getattr(arm,f),j,chunksize=1),[])
    if f=='pair': pickle.dump((X[:n*2//3],X[n*2//3:]),open('D:/ATANOR-experiments/world-first/out/arms.pkl','wb'))
    else: pickle.dump(X,open(f'D:/ATANOR-experiments/world-first/out/armprice_{seed}.pkl','wb')); arm.tallies(X)
    print(f,seed,len(X),round(time.time()-t),'s')
