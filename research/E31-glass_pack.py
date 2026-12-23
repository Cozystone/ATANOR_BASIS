"""Pack the real infant (unit, seed 61) and five whole lives as it lived them on the PC (what came in, what it chose), to live them again on the glasses."""
import os; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, numpy as np, flock as F
torch.set_num_threads(4); q={k:v.float() for k,v in torch.load('out/Funit61.pt',weights_only=True).items() if k!='eye'}; p={k:v[None] for k,v in q.items()}
import infant2 as I
I.Base.floor=.2; Z=F.live('unit',p,[{'G':3,'R':2}],torch.Generator().manual_seed(5),True); look,rest,felt,sound,a=[z[0] for z in Z[:5]]
_,lg,_,_=F.fwd('unit',p,look[None],rest[None],felt[None],sound[None],torch.zeros(1,5,F.HID['unit']))
np.savez('glass/unit61.npz',**{'w:'+k:v.numpy() for k,v in q.items()},look=look.numpy(),rest=rest.numpy(),felt=felt.numpy(),sound=sound.numpy(),lg=lg[0].numpy()); print({k:tuple(v.shape) for k,v in q.items()}); print(os.path.getsize('glass/unit61.npz'))
