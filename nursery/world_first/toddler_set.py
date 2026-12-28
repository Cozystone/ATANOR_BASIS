import sys,pickle,numpy as np,multiprocessing as mp,toddler,time
O='D:/ATANOR-experiments/world-first/out/'
if __name__=='__main__':
    t=time.time(); f,seed,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); j=[([seed*100000+i for i in k],seed*1000+q) for q,k in enumerate(np.array_split(np.arange(n),42))]
    with mp.Pool(14) as p: X=sum(p.map(getattr(toddler,f),j,chunksize=1),[])
    pickle.dump((X[:n*2//3],X[n*2//3:]) if f=='pair' else X,open(O+('toddlers.pkl' if f=='pair' else f'ask_{seed}.pkl'),'wb')); print(f,seed,len(X),round(time.time()-t),'s')
