"""(12-30, seat 기억) Checks on night/live/twenty2.py.  The program's own lines are run, not a copy of them; nothing of the lead's is written to.
python read_twenty2.py"""
import sys, os, io, time, subprocess
SCR = 'WORK'; os.chdir(SCR + '/nursery'); sys.dont_write_bytecode = True
os.environ.update(KINDS='c,7', GB='3', SLOW='0', AGAIN='0', PYTHONDONTWRITEBYTECODE='1'); os.environ.pop('LRS', None); os.environ.pop('RESUME', None)
src = open('night/live/twenty2.py', encoding='utf-8').read().split('\n'); cut = next(i for i, x in enumerate(src) if x.startswith('brain = lambda')); loop = next(i for i, x in enumerate(src) if x.startswith('tail = k[')); end = next(i for i, x in enumerate(src) if x.startswith('[C[m].send(None)'))
sys.argv = ['twenty2', '../../../memory_seat/t', '1', '1024', '512', '.0002', '2', '5', 'out/snap/sib1_yIL892ADGHKNPRJm_4286_u24.pt']; N = {'__name__': 'read'}; exec(compile('\n'.join(src[:cut]), 'twenty2_top', 'exec'), N)
torch, np, E, J, DEV, A = N['torch'], N['np'], N['E'], N['J'], N['DEV'], N['A']; from multiprocessing.connection import Listener
f = lambda x: ' '.join('%+.3f' % float(v) for v in x)

# ---- 1. the clock: which brain lived which minutes, and when every look is learnt from (the program's own loop, with counting stand-ins)
class Conn:
    def __init__(s, m): s.m, s.out, s.sent = m, [], []
    def send(s, x):
        if isinstance(x, tuple) and isinstance(x[0], int): s.sent.append((x[0], len(x[1]))); n = len(x[1]) * 64; a = np.zeros((n, 59), np.float32); a[:, 0] = clock[s.m] + np.arange(n); a[:, 1] = x[0]; a[:, 55] = ord('c'); clock[s.m] += n; s.out.append((a, 0))
        elif x == 'state': s.out.append(b'')
    def recv(s): return s.out.pop(0)
def trace(DAY, SPAN, days=2):
    global clock
    N['DAY'] = DAY      # plan() reads the program's own DAY
    clock = [0, 0]; ver = [0]; seen = {}; B = dict(N); B.update(DAY=DAY, SPAN=SPAN, DAYS=days, M=2, first=1, k=None, C={0: Conn(0), 1: Conn(1)}, brain=lambda m: ver[0], tell=lambda *a: None)
    def learn(L):
        n = (L.shape[1] - N['WARM']) // N['LEN']; at = (torch.arange(n) * N['LEN'])[:, None] + torch.arange(N['WARM'] + N['LEN']); ver[0] += 1
        for look, by in L[0][at[:, N['WARM']:].reshape(-1).numpy()][:, :2]: seen.setdefault(int(look), []).append((ver[0], int(by)))
    learn.run = None; B['learn'] = learn; S0, R0 = torch.save, os.replace; torch.save = lambda *a, **k: None; os.replace = lambda *a: None
    try: exec(compile('\n'.join(src[loop:end]), 'twenty2_loop', 'exec'), B)
    finally: torch.save, os.replace = S0, R0
    tot = DAY * days; never = [i for i in range(tot) if i not in seen]; twice = [i for i in seen if len(seen[i]) > 1]; lag = {}
    for i, v in seen.items(): lag.setdefault(v[0][0] - v[0][1], 0); lag[v[0][0] - v[0][1]] += 1
    print(f'  span {SPAN:5d}: looks never learnt from {len(never)} (first ones {never[:1]}..{never[-1:]}), learnt from twice {len(twice)} | changes made between a brain living a look and that look changing the links: {lag} | brains sent {[c for c, _ in B["C"][0].sent][:6]}..')
print('1. THE CLOCK (two days of 5120 looks)'); trace(5120, 512); trace(5120, 5120)

# ---- a true stretch of life from the lead's own walker (two copies, 20 visits)
pipe = r'\\.\pipe\memory_seat_%d' % os.getpid(); hear = Listener(pipe, family='AF_PIPE', backlog=2); ps = [subprocess.Popen([sys.executable, 'night/live/walker2.py', pipe, str(m), '77']) for m in range(2)]; C = {}
for _ in range(2): c = hear.accept(); C[c.recv()] = c
CH = N['CHILD']; kinds = [CH[(i // 2) % 16] if i % 2 else 'c7'[(i // 2) % 2] for i in range(20)]; br = lambda m: {k: v[m].cpu().numpy() for k, v in E.named(N['th']).items()}
for m in range(2): C[m].send((br(m), kinds))
life = [C[m].recv()[0] for m in range(2)]; [C[m].send(None) for m in range(2)]; [q.wait() for q in ps]; L = np.stack(life); print('lived', L.shape)

# ---- 2. SLOW with a memory just as long as the span must be the same push, bit for bit, as weighing within the span
th0 = N['th'].clone()
def push(slow, L_, steps=1, lr=.0002):
    N['th'].copy_(th0); N['opt'] = E.Adam(N['th']); N['g'].manual_seed(3); N['learn'].run = None; N['SLOW'] = slow; N['LR'] = lr
    for _ in range(steps): N['learn'](L_)
    return N['th'].clone() - th0
a, a2, b = push(0, L[:, :768]), push(0, L[:, :768]), push(512., L[:, :768]); cs = lambda x, y: float(torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), 0)); print('2. moves: within twice agree %.4f; within against SLOW=512 agree %.4f (cosine; 1 = the same push)' % (cs(a, a2), cs(a, b)))
a3 = push(12800., L[:, :768]); b3 = push(12800., L[:, :768] * np.where(np.arange(59) == 52, 5, 1)); a4 = push(0, L[:, :768] * np.where(np.arange(59) == 52, 5, 1)); print('   the same minutes with every surprise five times as loud: moves of within', '%.2f' % float(a4.norm() / a.norm()), 'times, of SLOW (its slow memory full of quiet minutes) see below')

# ---- 3. the running mean and spread against the plain formula
N['learn'].run = None; N['SLOW'] = 1024.; N['th'].copy_(th0); N['opt'] = E.Adam(N['th']); hand = None
for i in range(2):
    X = L[:, i * 512:i * 512 + 768]; q = torch.from_numpy(X)[:, (torch.arange(2) * 256)[:, None] + torch.arange(512)].transpose(1, 2).to(DEV); mk = torch.ones(2, 512, 2, dtype=torch.uint8, device=DEV); mk[:, :256] = 0
    ad = E.gae(q[..., 52].contiguous(), q[..., 58].contiguous(), mk, .95, .95, torch.ones(2, 512, 2, device=DEV))[:, 256:]; now = torch.stack([ad.mean((1, 2)), (ad ** 2).mean((1, 2))]); hand = now if hand is None else .5 * hand + .5 * now; N['learn'](X)
print('3. running mean and square, program against formula: largest difference %.1e' % float((N['learn'].run - hand).abs().max()))
print('   program', N['learn'].run.cpu().numpy().round(3).tolist(), 'formula', hand.cpu().numpy().round(3).tolist())

# ---- 4. the end of a stretch: is the look after it left out?
q = torch.from_numpy(L); T = 512; n = (L.shape[1] - 257) // 256; at = (torch.arange(n) * 256)[:, None] + torch.arange(T); s = q[:, at].transpose(1, 2).to(DEV); R, V = s[..., 52].contiguous(), s[..., 58].contiguous(); mk = torch.ones(2, T, n, dtype=torch.uint8, device=DEV); mk[:, :256] = 0; ad = E.gae(R, V, mk, .95, .95, torch.ones(2, T, n, device=DEV))
nx = q[:, at[:, -1] + 1, 58].to(DEV); tru = ad.clone()
for t in range(T): tru[:, t] += .95 * nx * (.95 * .95) ** (T - 1 - t)      # what the look after the stretch would have added
m = slice(256, T); sd = ad[:, m].std(); print('4. THE END OF A STRETCH: worth of the look after it %.2f on average; spread of the surprises %.2f' % (float(nx.mean()), float(sd)))
print('   mean surprise by looks before the end (0, 1, 2, 4, 8, 16, 32): as it is', f([ad[:, T - 1 - k].mean() / sd for k in (0, 1, 2, 4, 8, 16, 32)]), '| with the next look counted', f([tru[:, T - 1 - k].mean() / sd for k in (0, 1, 2, 4, 8, 16, 32)]), '(in spreads)')
print('   share of the squared surprise that is only this:', '%.3f' % float(((ad - tru)[:, m] ** 2).sum() / (tru[:, m] ** 2).sum()))
in_ = [t for t in range(256, T) if t % 64 == 63 and t != T - 1]; print('   at the inner doors (last look of a visit, not of a stretch)', f([ad[:, t].mean() / sd for t in in_]))
