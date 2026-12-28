"""The exam in long lives, lines fixed before it was drawn (E32, 12-28).   python longexam.py NAME BIRTHS(keeps, comma) GRU PAGES"""
import sys,os,pickle,numpy as np,longbrain as L
def share(P,Y,m): return ((Y-P)**2*m).sum(1)/(((Y-Y[m].mean())**2*m).sum(1).mean())      # of each life; 1 - mean = share foreseen
def over(a,b): d=b-a; return d.mean(),d.mean()/(d.std()/len(d)**.5+1e-12)      # a, b: what was missed
if __name__=='__main__':
    nm,B4,g,pg=sys.argv[1],sys.argv[2].split(','),sys.argv[3],sys.argv[4]; f=pickle.load(open(L.O+'long_trees.pkl','rb')); K={}; import multiprocessing as mp
    for e in(nm,nm+'3'):
        B,D,C=L.load((e,)); s=B[:,7::8,32:].astype(float).sum(2); Y=s[:,1:]-s[:,:-1]
        with mp.Pool(5) as p: X=np.stack([x[0] for x in p.map(L.page,list(zip(B,D)),chunksize=20)])
        P={'trees':f.predict(X.reshape(-1,X.shape[-1])).reshape(Y.shape),'still':L.says(g,B,D),'pages':L.says(pg,B,D)}
        for b in B4: P[f'keeps {b}']=L.says(f'keeps_{b}',B,D); os.environ['NOKEEP']='1'; P[f'off {b}']=L.says(f'keeps_{b}',B,D); del os.environ['NOKEEP']
        M=L.spans(C); K[e]={(k,i):share(p,Y,m) for k,p in P.items() for i,m in enumerate(M)}; print('\n'+('COMES BACK' if e==nm else 'A THIRD BODY'),len(B),'lives'); print(' '*33+' '.join(f'{k:>9s}' for k in P))
        for i,p in enumerate(L.PH): print(f'{p[0]:33s}'+' '.join(f'{1-K[e][k,i].mean():9.3f}' for k in P))
    a,t=K[nm],K[nm+'3']; ok=dict(A=1,B=1,C=1); T=7
    print('\nA. the first body is back, strokes 4 to 10: above every rival and above itself without its copies, by more than 2 doubts')
    for b in B4:
        r={k:over(a[f'keeps {b}',T],a[k,T]) for k in('trees','still','pages',f'off {b}')}; ok['A']&=all(v[1]>2 for v in r.values()); print('  birth',b,' '.join(f'{k} {v[0]:+.3f} ({v[1]:.1f})' for k,v in r.items()))
    print('B. it is memory, not only quick learning: what the copies add when the first body is back, less what they add when a third comes, by more than 2 doubts')
    for b in B4: x=(a[f'off {b}',T]-a[f'keeps {b}',T])-(t[f'off {b}',T]-t[f'keeps {b}',T]); z=x.mean()/(x.std()/len(x)**.5); ok['B']&=z>2; print('  birth',b,f'{x.mean():+.3f} ({z:.1f})')
    print('C. it knows its body better: last 10 of the first and strokes 16 to 25 of the second, above trees and still links by more than 2 doubts')
    for b in B4: r={(k,i):over(a[f'keeps {b}',i],a[k,i]) for k in('trees','still') for i in(2,5)}; ok['C']&=all(v[1]>2 for v in r.values()); print('  birth',b,' '.join(f'{k[0]}/{("first","second")[k[1]==5]} {v[0]:+.3f} ({v[1]:.1f})' for k,v in r.items()))
    print({k:('met' if v else 'MISSED') for k,v in ok.items()}); pickle.dump(K,open(L.O+f'longexam_{nm}.pkl','wb'))
