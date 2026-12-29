"""Can the name be read backwards out of the child's HEARING brain?  (12-30, speech)   Copies only, processor only.
The thing she wants is in view.  We look for the sound which, if she heard it as a call, would make her go to that thing -- and ask whether that sound is the thing's name.
Nothing is learnt; the brain is not changed.      python backwards.py LIFE_COPY OUT.json"""
import os, sys, json, time
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; sys.dont_write_bytecode = True
LIFE, OUT = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
NURSERY = 'WORK/nursery'; os.chdir(NURSERY); sys.path[:0] = ['fast9', '.', 'body']; sys.argv = ['x', '-']
import torch, glob, re, numpy as np, plain_5 as J, eye8, ear as Ea
from torch.nn import functional as F
torch.set_num_threads(8); assert str(J.DEV) == 'cpu', J.DEV
D = [(int(re.search(r'_w(\d+)_', f)[1]), Ea.shape(Ea.load(f))) for f in sorted(glob.glob('body/ear/v2_w*_p*.wav'))]; V = torch.tensor(np.stack([np.stack([x for w, x in D if w == k]) @ Ea.MIX[:, :8] for k in range(12)]), dtype=torch.float32)
OP = 1901858568; COL = ['red', 'blue', 'yellow']; WORD_OF = [0, 1, 3]; Z = torch.load(LIFE, map_location='cpu', weights_only=False); P = J.load([Z['brain']]); M0 = torch.load('body/ear/mean0.pt', map_location='cpu')
BASE = eye8.look(torch.tensor([[1., .1, .1], [.1, .2, 1.], [1., .9, .1]])); mean = Z['mean']; off = (20 * M0 + 60 * mean.mean(0)) / 80
E = 1.4 * F.normalize(V - off, dim=2)      # 12 words x 9 recordings as she hears them now
names = 1.4 * F.normalize(E[WORD_OF].mean(1), dim=1); allw = 1.4 * F.normalize(E.mean(1), dim=1)
cos = lambda a, b: F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T
print('names against each other (cos)', [[round(float(x), 2) for x in r] for r in cos(names, names)], '| one recording against its own name', round(float((F.normalize(E[WORD_OF], dim=2) * F.normalize(names, dim=1)[:, None]).sum(2).mean()), 2))
R, COPIES = 24, 6; n = 3 * R * COPIES; want = torch.arange(3).repeat_interleave(R * COPIES); g = torch.Generator().manual_seed(1); order = torch.stack([torch.randperm(3, generator=g) for _ in range(COPIES)])[torch.arange(R * COPIES) % COPIES].repeat(3, 1)
st = tuple(x.expand(x.shape[0], n, *x.shape[2:]) for x in Z['st']); felt = Z['felt'].expand(n, 17); see = BASE[order]; store = Z['store'].expand(n); u = lambda x: x[None].float(); at = (order == want[:, None]).long().argmax(1)
def lean(s, flag=1.): lg = J.beat(P, u(see), u(store), u(torch.full((n,), flag)), u(s), u(felt), st, OP)[0][0]; return lg.log_softmax(1)[torch.arange(n), at]
with torch.no_grad():
    base = lean(torch.zeros(n, 8)).exp(); true = lean(names[want]).exp(); print('goes to the wanted thing | silent-called', [round(float(base[want == k].mean()), 2) for k in range(3)], '| its true name', [round(float(true[want == k].mean()), 2) for k in range(3)])
s = F.normalize(torch.randn(n, 8, generator=g), dim=1).requires_grad_(); opt = torch.optim.Adam([s], .08); t0 = time.time(); res = {}
def report(tag):
    with torch.no_grad():
        x = 1.4 * F.normalize(s, dim=1); p = lean(x).exp(); c3 = cos(x, names); c12 = cos(x, allw); near = c3.argmax(1) == want; own = c3[torch.arange(n), want]; best = []
        for k in range(3):
            for c in range(COPIES): m = ((want == k) & (torch.arange(n) % COPIES == c)).nonzero()[:, 0]; best.append(int(m[p[m].argmax()]))
        best = torch.tensor(best); res[tag] = dict(goes=round(float(p.mean()), 3), nearest_of_three=round(float(near.float().mean()), 3), cos_own=round(float(own.mean()), 3), by_name=[round(float(own[want == k].mean()), 3) for k in range(3)], near_by_name=[round(float(near[want == k].float().mean()), 3) for k in range(3)], understood_06=round(float((near & (own > .6)).float().mean()), 3), nearest_of_twelve=round(float((c12.argmax(1) == torch.tensor(WORD_OF)[want]).float().mean()), 3), best_goes=round(float(p[best].mean()), 3), best_nearest=round(float(near[best].float().mean()), 3), best_cos=round(float(own[best].mean()), 3)); print(f'{tag:>5}', res[tag], round(time.time() - t0), 's', flush=True)
report('0')
for i in range(1, 121):
    loss = -lean(1.4 * F.normalize(s, dim=1)).sum(); opt.zero_grad(); loss.backward(); opt.step()
    if i in (10, 30, 60, 120): report(str(i))
json.dump(res, open(OUT, 'w'), indent=1)
