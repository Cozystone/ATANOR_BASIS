"""does the plan of moves do what it says: visits of 64 looks, rooms made anew at every visit (as home_flock5.py does), a scripted hand      python try_plan.py"""
import sys, os; D_ = 'WORK/life_home'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; S = dict(x.split('=', 1) for x in open(D_ + '/move1.set', encoding='utf-8').read().split('\n') if '=' in x); os.environ.update(LOAD=S['LOAD'], MOVE=S['MOVE'].replace('DWELL=1024', 'DWELL=128')); os.chdir('WORK/nursery'); sys.path[:0] = ['fast9', '.', 'body', D_ + '/rooms']; sys.argv = ['x', '-']
import torch, plain_5, infant2 as I, home_room as H, home_move as M; torch.set_num_threads(2); torch.set_grad_enabled(False); K = I.K; g = torch.Generator().manual_seed(3); who = torch.arange(12); store = torch.full((12,), .5); NAMES = M.Move.HOUSES.split(','); seen = [[] for _ in range(12)]; left = []
for v in range(24):
    w = M.Move(12, g, False); w.floor, w.harm = .2, 1.; w.store = store.clone(); w.came(who); [seen[j].append(NAMES[int(w.house[j])]) for j in range(12)]; left.append(int(w.age.max()))
    for t in range(64): w.sense(); fd = w.role.argmin(1); a = (w.o == fd[:, None]).float().argmax(1); w.hear(torch.zeros(12), torch.zeros(12, 8)); w.step(a)
    store = w.store.clone()
for j in range(12): print(j, ' '.join(seen[j][::2]), '| changed inside a stay', sum(a != b for a, b in zip(seen[j][::2], seen[j][1::2])))
print('oldest age on coming in, visit by visit', left, '| houses written down', len(M.Move.BOOK))
