"""The exam in five-minute lives (lines D, E, F fixed in E32 before these lives were drawn).   python manyexam.py NAME BIRTHS"""
import sys,os,pickle,numpy as np,longbrain as L,manyread as M,manybrain as Q
from longexam import doubts
G0,G4,P0='new','back 97+',(4,10)
def env(**k):
    for a in('SLOTS','EVERY','NOKEEP','PLACES','LAG','EDGE','SLOW'): os.environ.pop(a,None)
    os.environ.update({a:str(b) for a,b in k.items()})
def left(Z,N,W):
    """of every life: returning stays, and how many of them end in the place the same body had left, that place not having been opened anew for another meanwhile"""
    R=np.zeros((len(W),2)); home=Z%N
    for i in range(len(W)):
        w=W[i,1:]; ends={}
        for k in range(1,len(w)+1):
            if k==len(w) or w[k]!=w[k-1]:
                b,h=w[k-1],home[i,k-1]
                if b in ends: q,e=ends[b]; R[i]+=1,(q==h and not any(home[i,z]==h and Z[i,z]>=N for z in range(e+1,k)))
                ends[b]=(h,k-1)
    return R
if __name__=='__main__':
    nm,B4=sys.argv[1],sys.argv[2].split(','); B,D,W=M.load(nm); Y=M.target(B); P={}; F={}; HO=dict(PLACES=4,LAG=8,EDGE=2,SLOW=.8)
    import treesm; P['trees']=treesm.says(B,D)
    env(); P['still']=Q.says('gru','grum_21',B,D); P['pages']=Q.says('pages','pagesm_21',B,D)
    for b in(11,12): env(SLOTS=4,EVERY=36); P[f'clock4 {b}']=Q.says('keeps',f'clockfour_{b}',B,D)
    env(SLOTS=8,EVERY=12); P['clock8 11']=Q.says('keeps','clockeight_11',B,D); env(SLOTS=24,EVERY=12); P['all24 11']=Q.says('keeps','clockeight_11',B,D)
    rivals=list(P); rivals.remove('all24 11')
    for b in B4:
        env(**HO); P[f'homes {b}'],Z=Q.says('homes',f'homesm_{b}',B,D,tell=True); F[b]=(left(Z,4,W),(Z>=4).sum(1)); env(**HO,NOKEEP=1); P[f'off {b}']=Q.says('homes',f'homesm_{b}',B,D); env(**dict(HO,PLACES=6)); P[f'six {b}'],Z=Q.says('homes',f'homesm_{b}',B,D,tell=True); F[b]+=(left(Z,6,W),)
    H=L.O+f'rivalm_{nm}.npy'
    if os.path.exists(H): P['H']=np.load(H)
    print(nm,len(B),'lives'); K=M.table(P,Y,W); pickle.dump((K,F),open(L.O+f'manyexam_{nm}.pkl','wb')); a,n=K[G4,P0],K[G0,P0]; ok=dict(D=1,E=1,F=1)
    print('\nD. back after 97 strokes or more, strokes 4 to 10: above every rival and above itself with its places out of reach, by more than 2 doubts')
    for b in B4: r={k:a[k]-a[f'homes {b}'] for k in rivals+[f'off {b}']}; ok['D']&=all(doubts(v)>2 for v in r.values()); print('  birth',b,' '.join(f'{k} {v.mean():+.3f} ({doubts(v):.1f})' for k,v in r.items()))
    print('E. what the places add there, less what they add when a body is new, above zero by more than 2 doubts')
    for b in B4: x=(a[f'off {b}']-a[f'homes {b}'])-(n[f'off {b}']-n[f'homes {b}']); ok['E']&=doubts(x)>2; print('  birth',b,f'{x.mean():+.3f} ({doubts(x):.1f})')
    print('F. returning stays that end in the place they had left: above .60')
    for b in B4: r,o,r6=F[b]; s=r[:,1].sum()/r[:,0].sum(); ok['F']&=s>.6; print('  birth',b,f'{s:.2f}  places opened in a life {o.mean():.1f}, bodies met {np.mean([len(set(w)) for w in W]):.1f}; with six places {r6[:,1].sum()/r6[:,0].sum():.2f}')
    if 'H' in P: print('beside it, no line: birth less H '+' '.join(f'{b} {(a["H"]-a[f"homes {b}"]).mean():+.3f} ({doubts(a["H"]-a[f"homes {b}"]):.1f})' for b in B4))
    print({k:('met' if v else 'MISSED') for k,v in ok.items()})
