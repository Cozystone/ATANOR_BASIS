import pickle,torch,strokes; from strokes import Strokes, wants; D='D:/ATANOR-experiments/world-first/out/'; X=pickle.load(open(D+'want_6.pkl','rb')); torch.cuda.set_per_process_memory_fraction(.4); m=Strokes().cuda(); m.load_state_dict(torch.load(D+'s4.pt',weights_only=True)); m.eval()
for p in (.04,.015,.006):
    strokes.PACE=p; print('pace',p,' '.join(f'{L} looks lived here: {wants(m,X,L,16,2,how="plain"):.3f}' for L in (80,240,480,960)),flush=True)
