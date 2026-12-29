import os, sys, json; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; sys.argv = ['x', '-']; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import torch, mouth as M; from speakers import Speaker; torch.set_num_threads(6); net = M.Mouth(); R = {}
for k in ('echo', 'any', 'ledger'): R[k] = M.exam(net, 4096, 99, 'true', speaker=Speaker(k)); print(f'{k:8s}', {q: R[k][q] for q in ('called', 'first_call', 'belly_end')}, flush=True)
json.dump(R, open(os.path.join(HERE, 'mindless.json'), 'w'), indent=1)
