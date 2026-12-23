"""G score against million lives in G, for the pairs, the returned infants and G alone.   python pairs.py"""
import json,os; os.environ.update(CUDA_VISIBLE_DEVICES='-1',BARS='A.61')
import flock as F
def row(f,B,every,kinds):
    H=json.load(open(f)); tot=0; sh=1/len(kinds); u0=0; out=[]
    for e in H:
        tot+=B*sh*(e['u']-u0)/1e6; u0=e['u']; z={k:1/(.1+max(0,min(.4,F.gap(e,k)))) for k in kinds}; sh=z['G']/sum(z.values()); out.append((e['u'],round(tot,2),*[f"{k} {e['hidden_fed'][k]:.2f}" for k in kinds]))
    return out
for n,k in (('back','G'),('pair','GP'),('pair','AG'),('pair','GK'),('pair','GR')):
    for s in (81,82) if n=='back' else (61,62,63):
        f=f'out/inf{n}-unit_{k}_{s}.json'
        if os.path.exists(f): print(n,k,s,row(f,2048,60,k))
for s in (61,62): print('corr GK',s,row(f'out/infpair-corr_GK_{s}.json',2048,60,'GK'))
for s in (61,62,63): print('alone',s,row(f'out/infshort-unit_G_{s}.json',2048,60,'G'))
