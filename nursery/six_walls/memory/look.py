import os, sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch
for f in sys.argv[1:]:
    L=torch.load(f+'.pt',map_location='cpu'); G=list(dict.fromkeys(zip(L['name'],L['step']))); idx={x:[i for i,y in enumerate(zip(L['name'],L['step'])) if y==x] for x in G}
    print(f, L['kinds'], 'looks', L['look'])
    for j,k in enumerate(L['kinds']):
        print(' ',j+1,k,'at first %.3f'%L['b_new'][k].mean())
        for x in G:
            i=idx[x]; o=L['old'][j][i]; n=L['new'][j][:,i]; s=L['now'][j][:,i]
            print(f'   {x[0]:5s} {x[1]:.0e} ', ' '.join('%.3f'%v for v in n.mean(1)), '| spread at the end %.3f'%n[-1].std(), '| old', ' '.join('%+.3f'%v for v in o), '= %+.3f'%o.mean(), '| steadiness', ' '.join('%.3f'%q.mean() for q in s.chunk(8)))
    print('  left at the end', *(f'| {x[0]} {x[1]:.0e} '+' '.join('%s %.3f'%(k,L['keep'][k][idx[x]].mean()) for k in L['kinds']) for x in G))
