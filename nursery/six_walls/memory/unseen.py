"""(12-30, seat 기억) What the turned rule does to skills nobody watched: the final brains of a run of pair.py in all the kinds of room that neither childhood nor the run ever lived, against the brain at birth.  Also: the new kinds with the memory wiped before every look (what can be done without a mind).
python unseen.py RUN(t1) ROOMS"""
import sys, os, time; RUN, N = sys.argv[1], int(sys.argv[2]); os.chdir('WORK/nursery'); sys.dont_write_bytecode = True; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'tmp']; sys.argv = ['x', '-']
import torch, anyroom as Y
E, DEV = Y.E, Y.DEV; torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); torch.set_grad_enabled(False); t0 = time.time(); OP = 1901858568; CH = 'yIL892ADGHKNPRJm'
L = torch.load(f'../memory_seat/{RUN}.pt'); birth = E.load([os.environ.get('BRAIN', 'out/snap/sib1_yIL892ADGHKNPRJm_4286_u24.pt')]); G = list(dict.fromkeys(zip(L['name'], L['step']))); idx = {x: [i for i, y in enumerate(zip(L['name'], L['step'])) if y == x] for x in G}
far = [k for k in Y.I.WORLDS if k not in CH + L['kinds'] + 'zlCES~_^=!#%' and len(k) == 1]; th = torch.cat([birth, L['th'].to(DEV)]); M = len(th); out = {}
def ex(m, kinds, n, seed, reset=False): r = Y.lives(E.named(th[m:m + 1]), [(k, n) for k in kinds], OP, seed, True, floors=(.2,), reset=reset); return torch.stack([r[k][0][0] for k in kinds]).cpu()
ok = []
for k in far:
    try: Y.lives(E.named(birth), [(k, 2)], OP, 1, True, floors=(.2,)); ok.append(k)
    except Exception as e: print('left out', k, type(e).__name__)
A = torch.stack([torch.cat([ex(m, ok[i:i + 11], N, 616000 + i) for i in range(0, len(ok), 11)]) for m in range(M)]); C = torch.stack([ex(m, CH, N, 616500) for m in range(M)]); W = torch.stack([ex(m, L['kinds'], 600, 616600, True) for m in range(M)]); print(len(ok), 'kinds never lived:', ''.join(ok), '| at birth %.3f, childhood %.3f, new kinds with the memory wiped ' % (A[0].mean(), C[0].mean()) + ' '.join('%s %.2f' % (k, W[0, i]) for i, k in enumerate(L['kinds'])), '%.0f s' % (time.time() - t0))
for x in G:
    i = [q + 1 for q in idx[x]]; d = A[i] - A[0]; m = d.mean(0); o = m.argsort(); print(f'  {x[0]:8s}{x[1]:.0e} never lived {d.mean():+.4f} (copies {" ".join("%+.3f" % v for v in d.mean(1))}) worse by .03 in {int((m < -.03).sum())}, better in {int((m > .03).sum())} | worst ' + ' '.join('%s%+.2f' % (ok[j], m[j]) for j in o[:5]) + ' best ' + ' '.join('%s%+.2f' % (ok[j], m[j]) for j in o.flip(0)[:5]) + f' | childhood, other sheet {(C[i] - C[0]).mean():+.3f} | memory wiped ' + ' '.join('%s %.2f' % (k, W[i][:, j].mean()) for j, k in enumerate(L['kinds'])), flush=True)
print('%.0f s' % (time.time() - t0))
