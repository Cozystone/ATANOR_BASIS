import torch, time, sys, flock as Fl, infant2 as I, infant3 as X
g=torch.Generator(device=I.DEV).manual_seed(0)
for net in ('gru','hebb'):
    ns=[Fl.make(net,s).to(I.DEV) for s in (1,2,3)]; p={k:torch.stack([n.state_dict()[k] for n in ns]) for k in ns[0].state_dict() if k!='eye'}
    Z=Fl.live(net,p,[{'C':64},{'A':40,'H':24},{'D':64}],g,act=True); h=torch.zeros(3,64,Fl.HID[net],device=I.DEV); _,lg,v,fo=Fl.fwd(net,p,*Z[:4],h); print(net,'step = life',float((v-Z[6]).abs().max()))
    for m,n in enumerate(ns): _,l1,v1,f1=n(*[z[m] for z in Z[:4]],h[m][None]); print('  same as alone',m,float((l1-lg[m]).abs().max()),float((v1-v[m]).abs().max()),float((f1-fo[m]).abs().max()))
S=lambda:(torch.cuda.synchronize(),time.time())[1]
for M in (1,4,8):
    f=Fl.Flock('hebb'); f.add([dict(tag='t',net='hebb',seed=s,ups=9999,kinds='CDGH'[s%4],pat=1,every=9999) for s in range(M)]); f.turn(g); a=S()
    for _ in range(3): f.turn(g)
    print('infants',M,'seconds per round',round((S()-a)/3,2),'memory',torch.cuda.max_memory_allocated()//2**20,'MB',flush=True)
