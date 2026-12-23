"""NET=corr: what was lived and what is learnt from must agree; the old nets must be untouched; weights; speed of one learning step on the CPU."""
import os; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, time, importlib.util, flock as F
torch.set_num_threads(8); sp=importlib.util.spec_from_file_location('old','trial/done/flock_before_corr.py'); O=importlib.util.module_from_spec(sp); sp.loader.exec_module(O)
for net in ('gru','hebb','corr','unit'):
    ps=[F.make(net,s).state_dict() for s in (1,2)]; p={k:torch.stack([q[k] for q in ps]) for k in ps[0] if k!='eye'}
    Z=F.live(net,p,[{'G':64},{'G':64}],torch.Generator().manual_seed(1),harm=torch.ones(2),act=True); look,rest,felt,sound,a,lp0,V=Z[:7]
    _,lg,v,_=F.fwd(net,p,look,rest,felt,sound,torch.zeros(2,64,F.HID[net])); lp=lg.log_softmax(3).gather(3,a[...,None])[...,0]
    msg=f"{net}: lived vs learnt-from differ by {float((lp-lp0).abs().max()):.1e}, weights {sum(x[0].numel() for x in p.values())}"
    if net in ('gru','hebb'): _,l2,_,_=O.fwd(net,p,look,rest,felt,sound,torch.zeros(2,64,F.HID[net])); msg+=f", same as before the change: {float((lg-l2).abs().max()):.1e}"
    t=time.time(); F.learn(net,dict(p),F.Adam(p),Z,torch.Generator().manual_seed(2)); print(msg,f", learning step {time.time()-t:.1f}s",flush=True)
