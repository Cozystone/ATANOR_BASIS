"""python judge.py SEED WITH WITHOUT    the published verdict: as life is, by the change foreseen"""
if __name__=='__main__':
    import sys,pickle,torch; from cere import Cere; from change import ChRecalling; from lived import on; D='D:/ATANOR-experiments/world-first/out/'; torch.cuda.set_per_process_memory_fraction(.25); X=pickle.load(open(D+f'fresh_{sys.argv[1]}.pkl','rb')); R={}
    for n,c in ((sys.argv[2],Cere),*([(sys.argv[3],ChRecalling)] if len(sys.argv)>3 else [])):
        m=c().cuda(); m.load_state_dict(torch.load(D+n+'.pt',weights_only=True)); R[n]=[on(m,X,k) for k in (4,30,120,240)]; print(n,'looks into the new stay 4 30 120 240:',' '.join('%.3f'%x for x in R[n]),flush=True)
    a,b=R[sys.argv[2]],R.get(sys.argv[3] if len(sys.argv)>3 else '',[float('nan')]*4); print('line 1 (.70): %.3f %s | line 2 (+.15 over its own 4 looks): %+.3f %s | line 3 (+.05 over the twin): %+.3f %s'%(a[3],a[3]>=.70,a[3]-a[0],a[3]-a[0]>=.15,a[3]-b[3],a[3]-b[3]>=.05))
