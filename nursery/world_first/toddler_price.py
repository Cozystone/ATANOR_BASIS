import sys,time,numpy as np,multiprocessing as mp,toddler as T
def auc(p,y): 
    from scipy.stats import rankdata; r=rankdata(p); n=y.sum(); return (r[y].sum()-n*(n+1)/2)/max(n*(~y).sum(),1)
if __name__=='__main__':
    seed,n=int(sys.argv[1]),int(sys.argv[2]); t=time.time(); j=[([seed*100000+i for i in k],seed*1000+q) for q,k in enumerate(np.array_split(np.arange(n),42))]
    with mp.Pool(14) as p: R=sum(p.map(T.price,j,chunksize=1),[])
    L=np.array([r[1:] for r in R if r[0]=='life'],float); M=[r for r in R if r[0]!='life']; X=np.array([q for r in M for q in r[:5]],float); who=np.repeat([r[5] for r in M],5)
    print(n,'lives',round(time.time()-t),'s | in a restless life: of its movements %.2f shift a thing > 5 mm | hand feels something in %.2f of looks, any skin %.2f | sound lives %.2f | things fallen off a life %.2f'%tuple(L.mean(0)))
    y=X[:,2]>.5; print('against doing nothing: %.2f of movements shift a thing > 5 mm, %.2f > 2 mm, %.2f change 6 dots or more'%(y.mean(),(X[:,2]>.2).mean(),(X[:,3]>=6).mean()))
    k=(X[:,0]*2+(X[:,1]>0)).astype(int); half=who%2==0; P=np.zeros(len(y)); 
    for a in(half,~half):
        for c in range(32): z=(~a)&(k==c); P[a&(k==c)]=(y[z].sum()+.5)/(z.sum()+2)
    print('knowing only which joint and way (hidden, learnt on other lives): area %.3f'%auc(P,y)); len(sys.argv)>3 and [print('   %-28s'%T.MOT[i],'shifts a thing %.2f | dots %4.0f'%((X[X[:,0]==i,2]>.5).mean(),np.median(X[X[:,0]==i,3]))) for i in range(16)]
