"""where is the hand lost?  the plain habit (mean change per movement) run on pixels, on what the eye gives, and on what foresight aims at; same moments"""
import sys,pickle,torch,numpy as np,torch.nn.functional as F; from recall import Recalling; from hands import Handed; D='D:/ATANOR-experiments/world-first/out/'; X=pickle.load(open(D+'bodies.pkl','rb'))[0]; torch.cuda.set_per_process_memory_fraction(.25)
def hab(E,Dd,x,y,a,b):
    E=E.float();c=E[1:]-E[:-1];m=[c[Dd[1:]==k].mean(0) for k in (x,y)];return float(((m[0]-m[1])*(a-b)).sum()>0)
for n in sys.argv[1:]:
    m=(Recalling if n[0] in 'm' or n=='h3' else Handed)().cuda(); m.load_state_dict(torch.load(D+n+'.pt',weights_only=True)); m.eval(); r={k:[] for k in('pixels','pixels 16x16','eye','aim')}; cos=[]; go=[]
    with torch.no_grad():
        for o in X:
            e=torch.from_numpy(o[0]).cuda()[:,None]; a=torch.from_numpy(o[1]).cuda()[:,None]; d=torch.from_numpy(o[2]).cuda(); f=[torch.from_numpy(z.copy()).cuda()[None,None] for z in o[5:7]]
            with torch.autocast('cuda',torch.bfloat16): v=torch.cat([m.sense(e[k:k+40],a[k:k+40],e[k-1] if k else None)[0] for k in range(0,240,40)]).float()[:,0]; w=[m.sense(z,a[-1:],e[-1])[0].float()[0,0] for z in f]
            g=lambda z:F.normalize(m.is_eye(z).float(),dim=-1); p=e[:,0].float(); q=[z[0,0].float() for z in f]; s=lambda z:F.avg_pool2d(z.reshape(-1,64,64,3).permute(0,3,1,2),4); 
            r['pixels'].append(hab(p,d,o[3],o[4],*q)); sp=s(p); r['pixels 16x16'].append(hab(sp,d,o[3],o[4],s(q[0])[0],s(q[1])[0])); r['eye'].append(hab(v,d,o[3],o[4],*w)); r['aim'].append(hab(g(v),d,o[3],o[4],g(w[0]),g(w[1]))); cos.append(float((g(w[0])*g(w[1])).sum())); G=g(v); go.append(float((G[1:]*G[:-1]).sum(1).mean()))
    print(n,{k:round(float(np.mean(x)),3) for k,x in r.items()},'likeness of the two outcomes %.3f, of one look and the next %.3f'%(np.mean(cos),np.mean(go)),flush=True)
