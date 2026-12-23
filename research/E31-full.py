"""Cannot, or does not care when full? The exam form as always, and the same with twice the hunger; right split by how full it is at that moment; and what it does when full and not right: rests / touches.   python full.py CHECKPOINT"""
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, flock as F, infant2 as I
torch.set_num_threads(4); f=sys.argv[1]; p={k:v.float()[None] for k,v in torch.load(f'out/{f}.pt',weights_only=True).items() if k!='eye'}; n=1200; out=[]
for k in 'ADPV':
    row=[]
    for hx in (1.,2.):
        C=I.WORLDS[k]; old=C.sense
        def sense(s,old=old,hx=hx):
            old(s); s.drain=.05*hx
        C.sense=sense; I.Base.floor=.2; Z=F.live('hebb',p,[{k:n}],torch.Generator().manual_seed(4),True); I.Base.floor=0.; C.sense=old
        st,a,ok,pr=Z[1][0,:,:,0],Z[4][0],Z[9][0],Z[10][0]>0; r=lambda m: f'{float(ok[m&pr].mean()):.2f}' if int((m&pr).sum())>40 else ' -  '; full=st>.85; low=st<.5; w=full&pr&(ok==0)
        row.append(f'x{hx:.0f}: {r(pr)} (full {r(full)} low {r(low)}; full share {float((full&pr).sum()/pr.sum()):.2f}, of full misses rests {float((a[w]==I.K).float().mean()) if int(w.sum()) else 0:.2f})')
    out.append(f'  {k} '+' | '.join(row))
print(f+'\n'+'\n'.join(out),flush=True)
