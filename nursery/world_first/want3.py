import sys,pickle,torch; from strokes import Strokes, wants; D='D:/ATANOR-experiments/world-first/out/'; X=pickle.load(open(D+f'want_{sys.argv[1]}.pkl','rb')); torch.cuda.set_per_process_memory_fraction(.2)
for n in sys.argv[2:]:
    m=Strokes().cuda(); g=m.load_state_dict(torch.load(D+n+'.pt',weights_only=True),strict=False)
    if g.missing_keys: [f.load_state_dict(m.alter.state_dict()) for f in m.far]
    for how in ('plain','own','five'): print(n,how,' '.join(f'{o} looks off, stroke {k}: {wants(m,X,240,o,k,how=how):.3f}' for o,k in ((4,1),(8,2),(16,2))),flush=True)
