"""which set of links speaks, by place in a life.   python watch.py BIRTH"""
import sys,longbrain as L,torch,numpy as np
for nm in('practice','practice3'):
    B,D,C=L.load((nm,)); m=L.net('bodies'); m.load_state_dict(torch.load(L.O+f'long_bodies_{sys.argv[1]}.pt',weights_only=True)); m.eval(); W=[]
    with torch.no_grad():
        for i in range(0,len(B),100): m(torch.from_numpy(B[i:i+100]).cuda(),torch.from_numpy(D[i:i+100]).cuda().long()); W.append(m.watch.cpu())
    W=torch.cat(W).numpy(); S=L.spans(C); lead=lambda i,s: W[i][s[i]].mean(0).argmax(); print(nm)
    for p,s in zip(L.PH,S): print('  %-32s'%p[0],np.round(W[s].mean(0),2),' leader same as in the first body: %.2f'%np.mean([lead(i,s)==lead(i,S[2]) for i in range(len(B))]))
print('sure',torch.nn.functional.softplus(m.sure).item(),'fade',m.fade.sigmoid().item(),'first',[round(x,2) for x in m.first.tolist()])
