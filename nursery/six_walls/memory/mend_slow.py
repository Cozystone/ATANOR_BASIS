"""(12-30, seat 기억) The SLOW branch of night/live/twenty2.py as it stands and with one word mended.  The lead's own lines are run from his file; the mend is made in memory only, his file is not touched.
python mend_slow.py VISITS"""
import sys, os, subprocess, time; VIS = int(sys.argv[1])
SCR = 'WORK'; os.chdir(SCR + '/nursery'); sys.dont_write_bytecode = True
os.environ.update(KINDS='c,7', GB='3', SLOW='0', AGAIN='0', PYTHONDONTWRITEBYTECODE='1'); os.environ.pop('LRS', None); os.environ.pop('RESUME', None)
src = open('night/live/twenty2.py', encoding='utf-8').read().split('\n'); cut = next(i for i, x in enumerate(src) if x.startswith('brain = lambda')); top = '\n'.join(src[:cut]); raw = 'E.gae(r, v, mk, .95, .95, one)'; assert top.count(raw) == 1, 'the line has changed since I read it'
sys.argv = ['twenty2', '../../../memory_seat/t', '1', '1024', '512', '0', '4', '5', 'out/snap/sib1_yIL892ADGHKNPRJm_4286_u24.pt']; keep = list(sys.argv)
AS, OK = {'__name__': 'as_is'}, {'__name__': 'mended'}; exec(compile(top, 'as_is', 'exec'), AS); sys.argv = keep; exec(compile(top.replace(raw, 'E.gae(r, v, mk.contiguous(), .95, .95, one)'), 'mended', 'exec'), OK)
torch, np, E, DEV = AS['torch'], AS['np'], AS['E'], AS['DEV']; from multiprocessing.connection import Listener; cos = lambda x, y: torch.nn.functional.cosine_similarity(x, y, 1).tolist(); f = lambda v: ' '.join('%.3f' % float(x) for x in v)

# ---- a true stretch of life, lived by the lead's own walker
t0 = time.time(); pipe = r'\\.\pipe\memory_seat_%d' % os.getpid(); hear = Listener(pipe, family='AF_PIPE', backlog=2); ps = [subprocess.Popen([sys.executable, 'night/live/walker2.py', pipe, str(m), '177']) for m in range(2)]; C = {}
for _ in range(2): c = hear.accept(); C[c.recv()] = c
pl = [[('c7'[m] if i % 2 else AS['CHILD'][(i // 2) % 16]) for i in range(VIS)] for m in range(2)]; mix = [[p[i] for i in torch.randperm(VIS, generator=torch.Generator().manual_seed(9 + m)).tolist()] for m, p in enumerate(pl)]
for m in range(2): C[m].send(({k: v[m].cpu().numpy() for k, v in E.named(AS['th']).items()}, mix[m]))
L = np.stack([C[m].recv()[0] for m in range(2)]); [C[m].send(None) for m in range(2)]; [q.wait() for q in ps]; print('lived', L.shape, '%.0f s' % (time.time() - t0))

# ---- 1. how the mask lies in memory
q = torch.from_numpy(L[:, :768])[:, (torch.arange(2) * 256)[:, None] + torch.arange(512)].transpose(1, 2).to(DEV); a = q[..., 51].to(torch.uint8); mk = torch.ones_like(a); print('1. mask: shape', tuple(mk.shape), 'steps in memory', mk.stride(), 'a kernel reading plain memory needs', mk.contiguous().stride(), '| in order:', mk.is_contiguous())

# ---- the pushes, listened to
heard, push0, step0 = [], E.push, E.Adam.step
def push_(*a, **k): heard.append(('in', a[4].clone(), a[5].clone(), a[7].clone())); return push0(*a, **k)      # adv, ret, mask as they go in
def step_(s, th, g, lr, **k): heard.append(('norm', g.square().sum(1).sqrt().clone())); s.first = getattr(s, 'first', None); return step0(s, th, g, lr, **k)
E.push, E.Adam.step = push_, step_; th0 = AS['th'].clone()
def go(N, slow, span, lr=.0002): N['th'].copy_(th0); N['opt'] = E.Adam(N['th']); N['g'].manual_seed(3); N['learn'].run = None; N['SLOW'] = slow; N['LR'] = lr; heard.clear(); N['learn'](span); return N['th'] - th0, [h for h in heard if h[0] == 'in'], [h[1] for h in heard if h[0] == 'norm']
W, A_, B_ = go(AS, 0, L[:, :768]), go(AS, 512., L[:, :768]), go(OK, 512., L[:, :768])
print('2. SLOW as long as the span must be the within weighing: change of the links agrees (cosine, a copy each) as it is', f(cos(W[0], A_[0])), '| mended', f(cos(W[0], B_[0])), '| largest difference as it is %.1e, mended %.1e, of a largest change %.1e' % (float((W[0] - A_[0]).abs().max()), float((W[0] - B_[0]).abs().max()), float(W[0].abs().max())))

# ---- 3. the surprises themselves, over the whole stretch, span by span
rows = []
for i in range((L.shape[1] - 256) // 512):
    sp = L[:, i * 512:i * 512 + 768]; q = torch.from_numpy(sp)[:, (torch.arange(2) * 256)[:, None] + torch.arange(512)].transpose(1, 2).to(DEV); mk = torch.ones_like(q[..., 51].to(torch.uint8)); mk[:, :256] = 0; r, v = q[..., 52].contiguous(), q[..., 58].contiguous(); one = torch.ones_like(r)
    rows.append((E.gae(r, v, mk, .95, .95, one)[:, 256:], E.gae(r, v, mk.contiguous(), .95, .95, one)[:, 256:], v[:, 256:]))
x, y, v = (torch.cat([z[i] for z in rows], 2) for i in range(3)); sd = y.std(); off = (x - y).abs() / sd
print('3. looks learnt from whose surprise is off by more than .1 of a spread: %.2f; in the first half of a stretch %.2f, in the second %.2f | agreement with the true surprise (r): first half %.2f, second half %.2f | first half: surprise as it is %.2f times as big' % (float((off > .1).float().mean()), float((off[:, :128] > .1).float().mean()), float((off[:, 128:] > .1).float().mean()), float(np.corrcoef(x[:, :128].flatten().cpu(), y[:, :128].flatten().cpu())[0, 1]), float(np.corrcoef(x[:, 128:].flatten().cpu(), y[:, 128:].flatten().cpu())[0, 1]), float(x[:, :128].pow(2).mean().sqrt() / y[:, :128].pow(2).mean().sqrt())))
print('   what the worth is taught (surprise + worth) against the true lesson: agreement first half %.2f, second half %.2f' % (float(np.corrcoef((x + v)[:, :128].flatten().cpu(), (y + v)[:, :128].flatten().cpu())[0, 1]), float(np.corrcoef((x + v)[:, 128:].flatten().cpu(), (y + v)[:, 128:].flatten().cpu())[0, 1])))

# ---- 4. how loud the pushes are, before Adam cuts every push to a length of one (the brain is held still: rate 0)
def life(N, slow):
    N['th'].copy_(th0); N['opt'] = E.Adam(N['th']); N['g'].manual_seed(3); N['learn'].run = None; N['SLOW'] = slow; N['LR'] = 0.; EP, N['EP'] = N['EP'], 1; out, sds = [], []
    for i in range((L.shape[1] - 256) // 512): heard.clear(); N['learn'](L[:, i * 512:i * 512 + 768]); out.append(torch.stack([h[1] for h in heard if h[0] == 'norm']).mean(0)); sds.append((N['learn'].run[1] - N['learn'].run[0] ** 2).clamp(min=0).sqrt() if N['learn'].run is not None else torch.zeros(2, device=DEV))
    N['EP'] = EP; return torch.stack(out).cpu(), torch.stack(sds).cpu()
now = torch.stack([z[1].flatten(1).std(1) for z in rows]).cpu(); nW, _ = life(OK, 0.); nS, sS = life(OK, 12800.); Q = lambda t: ' '.join('%.1f' % float(t.flatten().quantile(p)) for p in (0, .1, .5, .9, 1))
print('4. spread of the surprises in one span of 512 looks (least, 10%%, half, 90%%, most): %s | how loud a push is, within: %s | slow: %s | pushes cut to a length of one: within %.2f, slow %.2f' % (Q(now), Q(nW), Q(nS), float((nW > 1).float().mean()), float((nS > 1).float().mean())))
lo, hi = now <= now.quantile(.25), now >= now.quantile(.75); print('   the quietest quarter of spans against the loudest: before the cut, within %.2f, slow %.2f; after the cut, within %.2f, slow %.2f (length of push, quiet / loud)' % tuple(float(n[lo].mean() / n[hi].mean()) for n in (nW, nS, nW.clamp(max=1), nS.clamp(max=1))))

# ---- 5. what the first minutes do to the slow spread
true = torch.stack([y[m].std() for m in range(2)]).cpu(); print('5. slow spread over the true spread of this whole life, after span 1, 2, 5, 10, 25, last:', ' | '.join(f(sS[min(i, len(sS)) - 1] / true) for i in (1, 2, 5, 10, 25, 10 ** 6)))
hand, bet = None, []
for i, z in enumerate(rows): n_ = torch.stack([z[1].flatten(1).mean(1), z[1].flatten(1).pow(2).mean(1)]); hand = n_ if hand is None else hand.lerp(n_, max(.04, 1 / (i + 1))); bet.append((hand[1] - hand[0] ** 2).clamp(min=0).sqrt().cpu())
print('   the same if the weight of the k-th call is max(w, 1/k):', ' | '.join(f(bet[min(i, len(bet)) - 1] / true) for i in (1, 2, 5, 10, 25, 10 ** 6)))

# ---- 6. the end of every stretch, on the longer life
n = (L.shape[1] - 257) // 256; at = (torch.arange(n) * 256)[:, None] + torch.arange(512); s = torch.from_numpy(L)[:, at].transpose(1, 2).to(DEV); R, V = s[..., 52].contiguous(), s[..., 58].contiguous(); m_ = torch.ones(2, 512, n, dtype=torch.uint8, device=DEV); m_[:, :256] = 0; ad = E.gae(R, V, m_, .95, .95, torch.ones(2, 512, n, device=DEV)); nx = torch.from_numpy(L)[:, at[:, -1] + 1, 58].to(DEV); add = torch.stack([.95 * nx * (.95 * .95) ** (511 - t) for t in range(256, 512)], 1); tru = ad[:, 256:] + add
print('6. end of a stretch (%d of them): the worth of the look after is left out; share of the squared surprise that is only this %.4f; last look: off by %.2f of a spread on average (size), looks off by more than .1: %.3f' % (2 * n, float(add.pow(2).sum() / tru.pow(2).sum()), float(add[:, -1].abs().mean() / tru.std()), float((add.abs() / tru.std() > .1).float().mean())))
print('card at most %.2f GB' % (torch.cuda.max_memory_allocated() / 2 ** 30))
