"""(12-30, seat 기억) 1. is 'worst' of the sound run (ch_within, rate .00003, day 3) a true loss or chance?  2. how much of a push made from a few minutes is noise?
Reads the lead's day files, writes nothing of his.   python noise.py VISITS"""
import sys, os, subprocess, time; VIS = int(sys.argv[1])
SCR = 'WORK'; os.chdir(SCR + '/nursery'); sys.dont_write_bytecode = True
os.environ.update(KINDS='c,7', GB='4', SLOW='0', AGAIN='0', PYTHONDONTWRITEBYTECODE='1'); [os.environ.pop(k, None) for k in ('LRS', 'RESUME')]
src = open('night/live/twenty2.py', encoding='utf-8').read().split('\n'); cut = next(i for i, x in enumerate(src) if x.startswith('brain = lambda')); N = {'__name__': 'read'}
sys.argv = ['twenty2', '../../../memory_seat/t', '1', '1024', '512', '0', '1', '5', 'out/snap/sib1_yIL892ADGHKNPRJm_4286_u24.pt']; exec(compile('\n'.join(src[:cut]), 'twenty2_top', 'exec'), N)
torch, np, E, Y, DEV, CH = N['torch'], N['np'], N['E'], N['Y'], N['DEV'], N['CHILD']; from multiprocessing.connection import Listener; t0 = time.time()
pipe = r'\\.\pipe\memory_seat_%d' % os.getpid(); hear = Listener(pipe, family='AF_PIPE', backlog=2); ps = [subprocess.Popen([sys.executable, 'night/live/walker2.py', pipe, str(m), '377']) for m in range(2)]; C = {}
for _ in range(2): c = hear.accept(); C[c.recv()] = c
for m in range(2): C[m].send(({k: v[m].cpu().numpy() for k, v in E.named(N['th']).items()}, [('c7'[m] if i % 2 else CH[(i // 2) % 16]) for i in range(VIS)]))

# ---- 1. the same three brains on four sheets nobody uses
row = lambda d: torch.cat([d[k].reshape(-1) for k, _ in E.SPEC])[None].to(DEV); day = torch.load('night/live/ch_within/d3.pt', map_location='cpu', weights_only=False); B = {'before': N['th'][:1].clone(), 'after three days with c': row(day[0]), 'after three days with 7': row(day[4])}; SH = (990011, 990012, 990013, 990014); R = {}
with torch.no_grad():
    for n, th in B.items(): R[n] = torch.stack([torch.cat([Y.lives(E.named(th), [(k, 150) for k in CH], N['OP'], s, True, floors=(.2,))[k][0] for k in CH]) if False else (lambda x: torch.cat([x[k][0] for k in CH]))(Y.lives(E.named(th), [(k, 150) for k in CH], N['OP'], s, True, floors=(.2,))) for s in SH]).cpu()
b = R['before']; pairs = [(b[i] - b[j]).min().item() for i in range(4) for j in range(4) if i != j]; print('1. worst of 16 kinds between two sheets, a brain that has NOT changed: on average %.2f, from %.2f to %.2f (150 lives a kind)' % (np.mean(pairs), min(pairs), max(pairs)))
for n in list(B)[1:]:
    d = R[n] - b; me = d.mean(0); print('   %s, rate .00003: worst on each sheet' % n, ' '.join('%s %.2f' % (CH[int(x.argmin())], x.min()) for x in d), '| all four together (600 lives a kind): childhood %.3f -> %.3f, worst' % (b.mean(), R[n].mean()), ' '.join('%s %.2f' % (CH[i], me[i]) for i in me.argsort()[:3].tolist()), '| kinds down by more than .03: %d, up by more than .03: %d' % (int((me < -.03).sum()), int((me > .03).sum())))
print('%.0f s' % (time.time() - t0), flush=True)

# ---- 2. the pushes that the sound branch really makes, the brain held still
L = np.stack([C[m].recv()[0] for m in range(2)]); [C[m].send(None) for m in range(2)]; [q.wait() for q in ps]; got, push0 = [], E.push
def push_(*a, **k): d = push0(*a, **k); got.append(d.clone()); return d
E.push = push_
for i in range((L.shape[1] - 256) // 512): N['learn'](L[:, i * 512:i * 512 + 768])
G = torch.stack(got); k = len(G); full = G.square().sum(2).mean(0); sig = (G.sum(0).square().sum(1) - G.square().sum(2).sum(0)) / (k * (k - 1)); share = (sig / full).clamp(min=0); c_ = lambda n: (sig.clamp(min=0) / (sig.clamp(min=0) + (full - sig) / n)).sqrt().tolist()
f = lambda v: ' '.join('%.2f' % x for x in v); print('2. %d pushes of 256 looks (4 rooms), two copies: length on average' % k, f(full.sqrt().tolist()), '| the part that all of them share', f(sig.clamp(min=0).sqrt().tolist()), '| how well one push points where the whole life points (1 = wholly):', f(c_(1)), '| averaged as Adam does now (b1 .9, about 19 pushes):', f(c_(19)), '| with b1 .99 (about 199 pushes, two hours of life):', f(c_(199)))
print('%.0f s, card at most %.2f GB' % (time.time() - t0, torch.cuda.max_memory_allocated() / 2 ** 30))
