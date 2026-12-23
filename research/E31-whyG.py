"""Why does inference not grow in a mixed life? Counts, from the kept records: lives spent in G so far, how sharp harm was at that time, G's score. Then what a life in G is like in rearing (act by chance, harm as it was): share alive at beat 44, where inference is first asked, and right by stretch."""
import os,json,glob; os.environ.update(CUDA_VISIBLE_DEVICES='-1',BARS='A.61')
import torch, flock as F
torch.set_num_threads(4)
def book(f,B,care,kinds,every):
    H=json.load(open(f)); tot=0; share=1/len(kinds); out=[]
    for e in H:
        tot+=B*share*every/1e6; out.append((e['u'],round(tot,2),round(min(1,e['u']*B/1e6/care),2),e['hidden_fed']['G'],e['hidden_alive']['G'])); G={k:F.gap(e,k) for k in kinds}
        if len(kinds)>1: z={k:1/(.1+max(0,min(.4,G[k]))) for k in kinds}; share=z['G']/sum(z.values())
    return out
print('(update, million lives in G, harm, G right, alive)')
for s in (61,62,63): print('alone',s,book(f'out/infunit-unit_G_{s}.json' if os.path.exists(f'out/infunit-unit_G_{s}.json') else f'out/keep/infunit-unit_G_{s}.json',2048,1,'G',60))
for s in (81,82,83): print('mixed',s,book(f'out/infall-unit_ADGHKNPR_{s}.json',8192,2,'ADGHKNPR',37))
def life(name,f,harm):
    p={k:v.float()[None] for k,v in torch.load(f,weights_only=True).items() if k!='eye'}
    Z=F.live('unit',p,[{'G':900}],torch.Generator().manual_seed(1),harm=torch.tensor([harm]),act=True); a,al,ok=Z[4][0],Z[8][0],Z[9][0]; r=lambda x,y:round(float((ok[x:y]*al[x:y]).sum()/al[x:y].sum().clamp(min=1)),2)
    print(f"{name:12s} harm {harm:.2f} alive at 20/44/63: {float(al[20].mean()):.2f} {float(al[44].mean()):.2f} {float(al[63].mean()):.2f} | right 0-20 {r(0,20)} 20-44 {r(20,44)} 44-64 {r(44,64)}",flush=True)
for h in (.3,.5,1.): life('mixed 82','out/infall-unit_ADGHKNPR_82.pt',h); life('alone 61','out/Funit61.pt',h)
