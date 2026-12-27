"""python read5.py NAMES..    any saved brain on the exam of new bodies"""
import sys,pickle,torch; from hands import Handed; from grow import whose5; D='D:/ATANOR-experiments/world-first/out/'; X,Y=pickle.load(open(D+'bodies.pkl','rb')); torch.cuda.set_per_process_memory_fraction(.25)
for n in sys.argv[1:]: m=Handed().cuda(); m.load_state_dict(torch.load(D+n+'.pt',weights_only=True),strict=False); print(n,'never lived, after 4 30 120 240 looks:',' '.join(f'{whose5(m,X,k):.3f}' for k in (4,30,120,240)),'| lived',' '.join(f'{whose5(m,Y,k):.3f}' for k in (4,240)),flush=True)
