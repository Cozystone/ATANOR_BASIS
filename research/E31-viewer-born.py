"""exam of a newborn (nothing learnt), once, for the viewer: born.json"""
import os, sys, json; os.environ.update(CUDA_VISIBLE_DEVICES='-1', BARS='A.61'); N='D:/claude-tmp/claude/s/395610002517/scratchpad/nursery'; sys.path.insert(0, N)
import torch, flock as F; torch.set_num_threads(4); o = {}
with torch.no_grad():
    for net, ks in (('unit', 'ADGHKNPR'), ('corr', 'g')):
        p = {k: v[None] for k, v in F.make(net, 1).state_dict().items() if k != 'eye'}
        for k in ks: e = F.exam(net, p, [k], 500)[0]; o[k] = dict(me=(e['hidden'] if k == 'H' else e['hidden_fed'])[k], alive=e['hidden_alive'][k])
json.dump(o, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'born.json'), 'w')); print(o)
