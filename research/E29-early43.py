"""Early look fixed in E29: update 300, whole being, unseen Rooms (seed 61500000), mean wholeness; T against B and against X."""
import sys, gc
from rear43 import *
i = int(sys.argv[1]); net, opt, gen, genes, th = load(i); start = {k: v.clone() for k, v in net.state_dict().items()}
with torch.no_grad():
    for core in 'XTB':
        net.load_state_dict(start if core == 'X' else torch.load(R43 / f'{core}{i}_300.pt', map_location='cpu', weights_only=True)); net.eval()
        Y = []; A = []; L = []
        for h in range(2):
            w = Rooms(512, 61500000 + h); y, l = G.live(Being(net, 512, genes, 'on').bind(th), w, 384); w.pool.shutdown(); w.d = None; del w; gc.collect(); Y.append(y.cpu().numpy()); A.append(l[:, -1, 2].cpu().numpy()); L.append(l[:, :, 0].float().sum(1).cpu().numpy())
        y, a, b = map(np.concatenate, (Y, A, L)); np.savez(R43 / f'early_{core}{i}.npz', y=y, a=a, b=b); print(core, i, f"wholeness {y.mean():.4f} alive at end {100*a.mean():.2f} beats lived {b.mean():.0f}", flush=True)
