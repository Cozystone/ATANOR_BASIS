"""The strongest mindless answer so far, found by the auditor of 12-28 and written again here from the description alone, to check it: the same 240 looks, each movement's change averaged, but a past look counts the more the likelier its picture is to the present one.  No learning, no neurons.
python near.py SEED...      width .3 of the middle distance, pictures at 32x32: the auditor's choice, made on other moments and not touched"""
import sys,pickle,numpy as np,torch,torch.nn.functional as F
O='D:/ATANOR-experiments/world-first/out/'
def score(o,width=.3):
    e=torch.from_numpy(np.concatenate([o[0][-240:],o[5][None],o[6][None]])).float().permute(0,3,1,2); z=F.avg_pool2d(e,2).flatten(1); d=np.asarray(o[2])[-240:][1:]; ch=z[1:240]-z[:239]; far=((z[:239]-z[239])**2).sum(1); r=[]
    for w in (torch.ones(239),torch.exp(-(far-far.min())/(far.median()+1e-6)/width)+1e-6):
        q=lambda a:((w[d==a,None]*ch[d==a]).sum(0)/w[d==a].sum()) if (d==a).any() else ch[0]*0
        g=float((q(int(o[3]))-q(int(o[4])))@(z[240]-z[241])); r.append(.5+.5*np.sign(g))
    return r
if __name__=='__main__':
    for s in sys.argv[1:]:
        X=pickle.load(open(O+f'fresh_{s}.pkl','rb')); R=np.array([score(o) for o in X]); W=np.array([o[-1] for o in X]); ws=sorted(set(W)); D=np.array([(R[W==w,1]-R[W==w,0]).mean() for w in ws]); print(f'seed {s}: {len(X)} moments, plain average {R[:,0].mean():.3f}, by likeness to now {R[:,1].mean():.3f}, gain over worlds {D.mean():+.3f}+-{D.std(ddof=1)/len(ws)**.5:.3f}',flush=True)
