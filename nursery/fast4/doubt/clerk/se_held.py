"""chance error of the slow judge's readings (belly held, one look a second), unit = the life.  Uses plain_5's own rooms and net; processor only.
   python se_held.py LIVES SEED OUT.json FILE:GIFTS .."""
import os, sys, json, time
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; ARG = sys.argv[1:]; sys.argv = sys.argv[:1]
NUR = 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery'; sys.path[:0] = [NUR + '/fast4', NUR]; sys.dont_write_bytecode = True
import torch; torch.set_num_threads(6)
import plain_5 as J
from plain_5 import I, DEV, A, L
assert DEV == 'cpu'
@torch.no_grad()
def sit(p, room, n, seed, opts, wipe=False, fed=True, say='true'):
    M = len(p['where']); N = M * n; g = torch.Generator().manual_seed(seed); I.Base.floor = .2 if fed else 0.; I.WH.say = say; w = I.WORLDS[room](N, g, True); V = lambda x: x.view(M, n, *x.shape[1:]).float(); st = J.fresh(M, n, opts=opts); felt = torch.zeros(N, 17); hit, ask = torch.zeros(N), torch.zeros(N); i = torch.arange(N); eye = torch.eye(A)
    for _ in range(L):
        w.sense(); st = J.fresh(M, n, opts=opts) if wipe else st; look, al, was = w.look, w.alive.float(), w.alive.clone(); lg, _, _, st = J.beat(p, V(look), V(w.store), V(w.lamp), V(w.sound), V(felt), st, opts); a = lg.reshape(N, A).argmax(1); r, e, ok, pr, _ = w.step(a); hit += (ok & pr).float(); ask += pr.float(); felt = J.felt_of(look, e, a, r, al); led = st[3].view(N, A, A); led[i[was], a[was]] = eye[e[was]]
    I.Base.floor = 0.; I.WH.say = 'true'; return hit.view(M, n).double(), ask.view(M, n).double()
def share(h, k): q = h.sum(1) / k.sum(1).clamp(min=1); return q, ((h - q[:, None] * k) ** 2).sum(1).sqrt() / k.sum(1).clamp(min=1)
n, seed, out = int(ARG[0]), int(ARG[1]), {}; files = [x.rsplit(':', 1) for x in ARG[3:]]; t0 = time.time()
for op in dict.fromkeys(o for _, o in files):
    fs = [f for f, o in files if o == op]
    for i in range(0, len(fs), 4):
        q = fs[i:i + 4]; p = J.load(q)
        for k in 'ADGHKNPR':
            m = n * (4 if k == 'G' else 1); h, a = sit(p, k, m, seed + ord(k), int(op), fed=k != 'H'); r, s = share(h, a)
            for b, f in enumerate(q): out.setdefault(os.path.basename(f)[:-3], {})[k] = dict(right=float(r[b]), se=float(s[b]), lives=m, asked=float(a[b].mean()))
        print(round(time.time() - t0), 's', [os.path.basename(f)[:-3] for f in q], flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), ARG[2]), 'w'), indent=1)
PUB = dict(A=8000, D=8000, G=16000, H=8000, K=8000, N=8000, P=8000, R=8000)
print('room | mean right | standard error at the published number of lives (mean over infants, largest) | spread between infants (SD)')
for k in 'ADGHKNPR':
    r = torch.tensor([v[k]['right'] for v in out.values()]); s = torch.tensor([v[k]['se'] * (v[k]['lives'] / PUB[k]) ** .5 for v in out.values()]); print(f"{k} | {float(r.mean()):.4f} | {float(s.mean()):.5f} {float(s.max()):.5f} | {float(r.std()) if len(r) > 1 else 0:.4f} | asked a life {sum(v[k]['asked'] for v in out.values()) / len(out):.2f}")
