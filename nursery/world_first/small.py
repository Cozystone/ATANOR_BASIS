"""where does it fail?  by how much of the picture its movement changes, and by world (moments already used up)"""
import pickle,torch,numpy as np; from strokes import Strokes; D='D:/ATANOR-experiments/world-first/out/'; torch.cuda.set_per_process_memory_fraction(.25); m=Strokes().cuda(); m.load_state_dict(torch.load(D+'s5.pt',weights_only=True)); m.eval()
def life(o):
    t=lambda i:torch.from_numpy(np.stack([x[i] for x in o])).cuda(); e,a,d=[t(i).transpose(0,1)[-240:] for i in (0,1,2)]; d=d.long(); B=len(o)
    with torch.autocast('cuda',torch.bfloat16): v,s=[torch.cat(z) for z in zip(*[m.sense(e[j:j+20],a[j:j+20],e[j-1] if j else None) for j in range(0,240,20)])]; h,_=m.live(v,s,m.fresh(B,'cuda'),did=d); mem=m.lay(m.start(B,'cuda'),h,v,d)
    return e,a,v[-1].float(),h[-1],mem
with torch.no_grad():
    X=pickle.load(open(D+'fresh_1304.pkl','rb')); ok,sz,nm=[],[],[]
    for b in range(0,len(X),25):
        o=X[b:b+25]; e,a,v,h,mem=life(o); q=[m.coming(m.about(h,torch.tensor([x[i] for x in o]).cuda(),mem).float(),0) for i in (3,4)]; f=[m.sense(torch.from_numpy(np.stack([x[i] for x in o]))[None].cuda(),a[-1:],e[-1])[0][0].float() for i in (5,6)]; p=[m.came(k-v) for k in f]; ok+=(((q[0]-q[1])*(p[0]-p[1])).sum(1)>0).tolist(); nm+=[x[7] for x in o]; sz+=[int((np.abs(x[5].astype(int)-x[6]).max(2)>40).sum()) for x in o]
    ok,sz=np.array(ok,float),np.array(sz); print('whose doing, two movements (.50 blind), by dots that differ:'); [print('   %4d to %4d dots  %.3f  of %d'%(lo,hi,ok[(sz>=lo)&(sz<hi)].mean(),((sz>=lo)&(sz<hi)).sum())) for lo,hi in ((6,10),(10,16),(16,30),(30,80),(80,4096)) if ((sz>=lo)&(sz<hi)).any()]
    print('   by world:',', '.join('%s %.2f (%d)'%(w,ok[[n==w for n in nm]].mean(),sum(n==w for n in nm)) for w in sorted(set(nm),key=lambda w:-ok[[n==w for n in nm]].mean())))
    # how near do the two real ends lie to each other in its eye, against how far one look moves it
