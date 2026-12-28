"""The exam in long lives, lines fixed before it was drawn (E32, 12-28).   python longexam.py NAME BIRTHS(keeps, comma) GRU PAGES"""
DEV=__import__('os').environ.get('DEV','cuda')
import sys,os,pickle,numpy as np,longbrain as L
def share(P,Y,m): return ((Y-P)**2*m).sum(1)/(((Y-Y[m].mean())**2*m).sum(1).mean())      # of each life; 1 - mean = share foreseen
def over(a,b): d=b-a; return d.mean(),doubts(d)      # a, b: what was missed
def doubts(d): g=d.reshape(-1,10).mean(1); return d.mean()/max(d.std()/len(d)**.5,g.std(ddof=1)/len(g)**.5,1e-12)      # ten lives in a row share their things (auditor G): the larger of the two doubts, over lives and over tens
if __name__=='__main__':
    nm,B4,g,pg=sys.argv[1],sys.argv[2].split(','),sys.argv[3],sys.argv[4]; f=pickle.load(open(L.O+'long_trees.pkl','rb')); K={}; import multiprocessing as mp
    for e in(nm,nm+'3'):
        B,D,C=L.load((e,)); w=[(b[:200].tobytes(),d[:200].tobytes()) for b,d in zip(B,D)]
        if e==nm: first={k:i for i,k in enumerate(w)}; assert len(first)==len(B)
        else: o=np.argsort([first[k] for k in w]); B,D,C=B[o],D[o],C[o]      # twins side by side (auditor G: the files are written in the order the work was finished)
        s=B[:,7::8,32:].astype(float).sum(2); Y=s[:,1:]-s[:,:-1]
        with mp.Pool(5) as p: X=np.stack([x[0] for x in p.map(L.page,list(zip(B,D)),chunksize=20)])
        P={'trees':f.predict(X.reshape(-1,X.shape[-1])).reshape(Y.shape),'still':L.says(g,B,D,DEV),'pages':L.says(pg,B,D,DEV)}
        for b in B4: P[f'keeps {b}']=L.says(f'keeps_{b}',B,D,DEV); os.environ['NOKEEP']='1'; P[f'off {b}']=L.says(f'keeps_{b}',B,D,DEV); del os.environ['NOKEEP']
        M=L.spans(C); K[e]={(k,i):share(p,Y,m) for k,p in P.items() for i,m in enumerate(M)}; a=D[:,8::8].astype(int); at=C[:,1]//8-1; m=np.zeros(Y.shape,bool)
        for i in range(len(a)): m[i]=[at[i]<=q<at[i]+12 and a[i,q] not in a[i,at[i]:q] for q in range(Y.shape[1])]
        K[e].update({(k,'new'):share(p,Y,m) for k,p in P.items()}); print('\n'+('COMES BACK' if e==nm else 'A THIRD BODY'),len(B),'lives'); print(' '*33+' '.join(f'{k:>9s}' for k in P))
        for i,p in enumerate(L.PH): print(f'{p[0]:33s}'+' '.join(f'{1-K[e][k,i].mean():9.3f}' for k in P))
    print('\nAdded at auditor G\'s word before the exam was read, no line: movements not yet made since the second moment (within 12 strokes)')
    for e in(nm,nm+'3'): print(f'  {"first body back" if e==nm else "a third body":31s}'+' '.join(f'{1-K[e][k,"new"].mean():9.3f}' for k in P))
    a,t=K[nm],K[nm+'3']; ok=dict(A=1,B=1,C=1); T=7
    print('\nA. the first body is back, strokes 4 to 10: above every rival and above itself without its copies, by more than 2 doubts')
    for b in B4:
        r={k:over(a[f'keeps {b}',T],a[k,T]) for k in('trees','still','pages',f'off {b}')}; ok['A']&=all(v[1]>2 for v in r.values()); print('  birth',b,' '.join(f'{k} {v[0]:+.3f} ({v[1]:.1f})' for k,v in r.items()))
    print('B. it is memory, not only quick learning: what the copies add when the first body is back, less what they add when a third comes, by more than 2 doubts')
    for b in B4: x=(a[f'off {b}',T]-a[f'keeps {b}',T])-(t[f'off {b}',T]-t[f'keeps {b}',T]); z=doubts(x); ok['B']&=z>2; print('  birth',b,f'{x.mean():+.3f} ({z:.1f})')
    print('C. it knows its body better: last 10 of the first and strokes 16 to 25 of the second, above trees and still links by more than 2 doubts')
    for b in B4: r={(k,i):over(a[f'keeps {b}',i],a[k,i]) for k in('trees','still') for i in(2,5)}; ok['C']&=all(v[1]>2 for v in r.values()); print('  birth',b,' '.join(f'{k[0]}/{("first","second")[k[1]==5]} {v[0]:+.3f} ({v[1]:.1f})' for k,v in r.items()))
    print({k:('met' if v else 'MISSED') for k,v in ok.items()}); pickle.dump(K,open(L.O+f'longexam_{nm}.pkl','wb'))
