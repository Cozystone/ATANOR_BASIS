"""checker: is the slow judge (plain_5) really a little kinder than the fast one in room G?  every infant with its own dice, so that the sixteen gaps are independent.  processor only.
   python v_slowG.py ROOM LIVES SEED OUT.json"""
import os, sys, json, time
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; ARG = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.dont_write_bytecode = True
NUR = 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery'; sys.path[:0] = [NUR + '/fast4', NUR]
import torch; torch.set_num_threads(6)
import plain_5 as J
assert J.DEV == 'cpu'
G = {**{b: 18352385 for b in range(4271, 4275)}, **{b: 18353409 for b in range(4275, 4279)}, **{b: 18353417 for b in range(4279, 4283)}, **{b: 18615561 for b in range(4283, 4287)}}
room, n, seed, out, t0 = ARG[0], int(ARG[1]), int(ARG[2]), {}, time.time()
for b, g in G.items():
    p = J.load([f'{NUR}/out/snap/tp_ADGHKNPR_{b}_u600.pt']); out[b] = float(J.sit(p, room, n, seed + 31 * b, g, fed=room != 'H')[0]); print(b, round(out[b], 4), round(time.time() - t0), 's', flush=True)
json.dump(out, open(ARG[3], 'w'))
