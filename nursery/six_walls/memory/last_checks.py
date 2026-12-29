"""(12-30, seat 기억) Last checks, on the newest program (twenty3.py).  His lines are run from his file, the mend is made in memory only.
python last_checks.py VISITS"""
import sys, os, subprocess; VIS = int(sys.argv[1])
SCR = 'WORK'; os.chdir(SCR + '/nursery'); sys.dont_write_bytecode = True
os.environ.update(KINDS='c,7', GB='3', SLOW='0', AGAIN='0', PYTHONDONTWRITEBYTECODE='1'); [os.environ.pop(k, None) for k in ('LRS', 'RESUME', 'DEEP', 'SEE', 'EVE', 'EXAM2')]
src = open('night/live/twenty3.py', encoding='utf-8').read().split('\n'); cut = next(i for i, x in enumerate(src) if x.startswith('brain = lambda')); top = '\n'.join(src[:cut]); raw = 'E.gae(r, v, mk, .95, .95, one)'; print('twenty3.py: the raw mask stands in line', [i + 1 for i, x in enumerate(src) if raw in x]); assert top.count(raw) == 1
keep = ['twenty3', '../../../memory_seat/t', '1', '1024', '512', '0', '4', '5', 'out/snap/sib1_yIL892ADGHKNPRJm_4286_u24.pt']; AS, OK = {'__name__': 'as_is'}, {'__name__': 'mended'}
for N, t in ((AS, top), (OK, top.replace(raw, 'E.gae(r, v, mk.contiguous(), .95, .95, one)'))): sys.argv = list(keep); exec(compile(t, N['__name__'], 'exec'), N)
torch, np, E, DEV = AS['torch'], AS['np'], AS['E'], AS['DEV']; from multiprocessing.connection import Listener; f = lambda v, d=3: ' '.join(f'%.{d}f' % float(x) for x in v)
pipe = r'\\.\pipe\memory_seat_%d' % os.getpid(); hear = Listener(pipe, family='AF_PIPE', backlog=2); ps = [subprocess.Popen([sys.executable, 'night/live/walker2.py', pipe, str(m), '277']) for m in range(2)]; C = {}
for _ in range(2): c = hear.accept(); C[c.recv()] = c
CH = AS['CHILD']; mix = [[(('c7'[m] if i % 2 else CH[(i // 2) % 16])) for i in range(VIS)] for m in range(2)]
for m in range(2): C[m].send(({k: v[m].cpu().numpy() for k, v in E.named(AS['th']).items()}, mix[m]))
L = np.stack([C[m].recv()[0] for m in range(2)]); [C[m].send(None) for m in range(2)]; [q.wait() for q in ps]; print('lived', L.shape)

heard, push0 = [], E.push
def push_(*a, **k): heard.append((a[4].clone(), a[5].clone())); return push0(*a, **k)
E.push = push_; th0 = AS['th'].clone(); cos = lambda x, y: torch.nn.functional.cosine_similarity(x, y, 1).tolist()
def go(N, slow, span, lr): N['th'].copy_(th0); N['opt'] = E.Adam(N['th']); N['g'].manual_seed(3); N['learn'].run = None; N['SLOW'] = slow; N['LR'] = lr; heard.clear(); N['learn'](span); return N['th'] - th0
W = go(AS, 0, L[:, :768], 2e-4); print('a. twenty3, SLOW=span against within (cosine): as it is', f(cos(W, go(AS, 512., L[:, :768], 2e-4))), '| mended', f(cos(W, go(OK, 512., L[:, :768], 2e-4))))

# ---- the surprise worked out by hand, look by look, with the end mended as he did it, against his kernel fed in order and fed raw
at = (torch.arange(2) * 256)[:, None] + torch.arange(512); q = torch.from_numpy(L[:, :769]); s = q[:, at].transpose(1, 2); r, v = s[..., 52].numpy().astype(np.float64).copy(), s[..., 58].numpy().astype(np.float64); r[:, -1] = v[:, -1] / 10; hand = np.zeros_like(r)
for m in range(2):
    for j in range(2):
        last = 0.
        for t in range(511, 255, -1): ahead = .95 * v[m, t + 1, j] if t < 511 else 0.; last = 10 * r[m, t, j] + ahead - v[m, t, j] + .95 * .95 * last; hand[m, t, j] = last
S = s.to(DEV); a = S[..., 51].to(torch.uint8); mk = torch.ones_like(a); mk[:, :256] = 0; R, V = torch.from_numpy(r).float().to(DEV).contiguous(), S[..., 58].contiguous(); one = torch.ones_like(R); k_ok, k_raw = (E.gae(R, V, x, .95, .95, one)[:, 256:].cpu().numpy() for x in (mk.contiguous(), mk))
print('b. surprise by hand against the kernel: largest difference, fed in order %.1e, fed raw %.2f (spread of the true surprise %.2f)' % (np.abs(k_ok - hand[:, 256:]).max(), np.abs(k_raw - hand[:, 256:]).max(), hand[:, 256:].std()))
true = hand.copy()      # what a stretch that saw one look further would say: is his mended ending right?
for m in range(2):
    for j in range(2):
        nxt = float(q[m, at[j, -1] + 1, 58]) if at[j, -1] + 1 < q.shape[1] else None; last = 10 * float(s[m, 511, j, 52]) + .95 * nxt - v[m, 511, j]; true[m, 511, j] = last
        for t in range(510, 255, -1): last = 10 * float(s[m, t, j, 52]) + .95 * v[m, t + 1, j] - v[m, t, j] + .95 * .95 * last; true[m, t, j] = last
print('c. his mended ending against a stretch that sees one look further: share of the squared surprise left wrong %.4f' % (((hand - true)[:, 256:] ** 2).sum() / (true[:, 256:] ** 2).sum()))

# ---- how far every push moves the links, from a fresh Adam, rate held the same
N = OK; N['th'].copy_(th0); N['opt'] = E.Adam(N['th']); N['g'].manual_seed(3); N['learn'].run = None; N['SLOW'] = 0; N['LR'] = 1e-4; moved, step0 = [], E.Adam.step
def step_(o, th, g, lr, **k): was = th.clone(); step0(o, th, g, lr, **k); moved.append((th - was).square().sum(1).sqrt())
E.Adam.step = step_
for i in range((L.shape[1] - 256) // 512): N['learn'](L[:, i * 512:i * 512 + 768])
mv = torch.stack(moved).mean(1).cpu(); e = float(mv[-40:].mean()); print('d. %d pushes; how far one push moves the links, against the last forty: push 1, 2, 3, 5, 10, 20, 40, 80:' % len(mv), f([mv[min(i, len(mv)) - 1] / e for i in (1, 2, 3, 5, 10, 20, 40, 80)], 2), '| share of the whole path walked in the first 20 pushes %.2f (even would be %.2f)' % (float(mv[:20].sum() / mv.sum()), 20 / len(mv)))
