"""chance error of the pace reading and of the timing ruler, by the project's own functions with dice of my own (never 5521 or 5522); short runs on the card.
   python card.py paces N SEED OUT.json FILE:GIFTS ..      a life's pull on (right at the worst pace - right at one look a second), the lives being the same ones at 1, 2 and 4 looks a second
   python card.py clock N SEED OUT.json FILE:GIFTS ..      the ruler with REP different dice; the spread between them is the chance error at N lives"""
import sys, os, json, time; ARG = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.dont_write_bytecode = True
MINE = os.path.dirname(os.path.abspath(__file__)); NUR = 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery'; sys.path[:0] = [NUR + '/fast4', NUR]
import torch; torch.cuda.set_per_process_memory_fraction(1.5 / 16)
import engine as E, paces as PC, clockN as CN
from engine import *
t0 = time.time(); what, n, seed = ARG[0], int(ARG[1]), int(ARG[2]); F_ = [a.rsplit(':', 1) for a in ARG[4:]]; assert seed not in (5521, 5522); os.chdir(NUR); th = load([f for f, _ in F_]); opts = torch.tensor([int(o) for _, o in F_], dtype=torch.int32, device=DEV); M = len(th); w = pack(th); out = {}
name = [os.path.basename(f)[:-3] for f, _ in F_]
if what == 'paces':
    PUB = dict(G=24000)
    for i, k in enumerate('ADGHKPR'):
        c = n * (3 if k == 'G' else 1); kd = rooms([{k: c}] * M); Q, Z = [], []
        for (_, gap, T) in PC.PACE:
            e = live(th, kd, seed + 31 * i, HID | GREEDY, floor=0. if k == 'H' else .2, packed=w, opts=opts, gap=gap, span=64., T=T)[6].view(M, c, 8).double(); h, a = e[..., 0], e[..., 1]; q = h.sum(1) / a.sum(1); Q.append(q); Z.append((h - q[:, None] * a) / a.sum(1)[:, None])
        Q, Z = torch.stack(Q), torch.stack(Z); f = (c / PUB.get(k, 4000)) ** .5; one = (Z ** 2).sum(2).sqrt() * f; dif = ((Z[1:] - Z[:1]) ** 2).sum(2).sqrt() * f; un = (one[1:] ** 2 + one[:1] ** 2).sqrt()
        for m in range(M): out.setdefault(name[m], {})[k] = dict(right=Q[:, m].tolist(), se_one=one[:, m].tolist(), se_fall=dif[:, m].tolist(), se_fall_if_unpaired=un[:, m].tolist())
        fall = Q[1:] - Q[:1]; print(k, f'{time.time() - t0:.0f} s | right at 1/s', ' '.join(f'{x:.3f}' for x in Q[0].tolist()), '| worst fall', ' '.join(f'{x:+.3f}' for x in fall.amin(0).tolist()), '| standard error of a fall at the published lives: 2/s %.4f 4/s %.4f uneven %.4f (largest %.4f)' % (*dif.mean(1).tolist(), float(dif.max())), flush=True)
else:
    REP = int(os.environ.get("REP", 8)); R, W_ = [], []
    for r in range(REP):
        R.append(CN.clock(th, opts, n, seed + 1000 * r)[:, :, 0]); W_.append(CN.clock(th, opts, n, seed + 1000 * r, flags=WIPE)[:, :, 0])
    R, W_ = torch.stack(R), torch.stack(W_)
    for m in range(M):
        out[name[m]] = dict(ruler=R[:, m].tolist(), wiped=W_[:, m].tolist()); mx = R[:, m].amax(1); mn = W_[:, m].amin(1); print(name[m], '| ruler', '/'.join('%.4f' % x for x in R[:, m].mean(0).tolist()), 'spread between dice', '/'.join('%.4f' % x for x in R[:, m].std(0).tolist()), '| worst pace %.4f +- %.4f' % (float(mx.mean()), float(mx.std())), '| wiped, lowest pace %.4f +- %.4f' % (float(mn.mean()), float(mn.std())), f'{time.time() - t0:.0f} s', flush=True)
json.dump(out, open(os.path.join(MINE, ARG[3]), 'w'), indent=1); print(f'{time.time() - t0:.0f} s, most memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB')
