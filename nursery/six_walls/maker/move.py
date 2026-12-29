"""seat maker, 12-30: may the home child move into the mended brain?  Copies of its saved life only; the home is not touched.
The home's own room, eye, ear, voices, naming habit and nap rule (parent/home.py), many copies at once.
minds: which brain, with which memory.   own = the memory as saved | blank = nothing in it | nap = as saved, the thinking core laid down blank (what the home does by itself after five quiet minutes)
tells  = the food moves to another thing and at that very look its name is called (childhood's form; the form of the .34 of 12-26: mean of the first 14 calls, every 4th look)
silent = the food moves the same way, nobody speaks      stays = the food stays, another thing is called (an untrue word)
knows  = the things change places, nobody speaks: is the first thing it goes for the one that feeds?
python maker/move.py N LIFE.."""
import sys, os, time; ARG = sys.argv[1:]; HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(os.path.join(os.path.dirname(HERE), 'nursery')); sys.path[:0] = ['fast9', '.', 'body']; sys.argv = ['x', '-']
import torch; torch.cuda.set_per_process_memory_fraction(1.8 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
import plain_5 as J, infant2 as I, room8n as R8, eye8, talk
from torch.nn import functional as F
DEV, OP, N = I.DEV, 1901858568, int(ARG[0]); OLD, NEW = 'out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt', 'out/snap/sib1_yIL892ADGHKNPRJm_4286_u24.pt'; P = {'old': J.load([OLD]), 'new': J.load([NEW])}; V = talk.voices()[1]; M0 = torch.load('body/ear/mean0.pt').to(DEV); WID = torch.tensor([0, 1, 3], device=DEV); i = torch.arange(N, device=DEV); COL = ('red', 'blue', 'yellow'); T0 = time.time()
rep = lambda x: x.to(DEV).repeat(N, *[1] * (x.dim() - 1)); wide = lambda st: tuple(x.to(DEV).repeat(1, N, *[1] * (x.dim() - 2)) for x in st)
def first(z): return dict(role=rep(z['role']), o=rep(z['o']), store=rep(z['store']), felt=rep(z['felt']), mean=z['mean'].to(DEV)[None].repeat(N, 1, 1), heard=torch.tensor(z['heard'], device=DEV).float()[None].repeat(N, 1), met=torch.full((N,), -1, device=DEV))
def memory(z, how):
    st = J.fresh(1, N, opts=OP) if how == 'blank' else wide(z['st']); return (torch.zeros_like(st[0]), *st[1:]) if how == 'nap' else st
class Home:
    """N copies of one life.  minds: [(brain, memory state)], all of them hear, see and feel the same body; minds[hand] moves it"""
    def __init__(s, body, minds, seed, hand=0):
        s.g = torch.Generator(device=DEV).manual_seed(seed); w = s.w = R8.W8(N, s.g, True); w.base = eye8.look(torch.tensor([[1., .1, .1], [.1, .2, 1.], [1., .9, .1]], device=DEV).expand(N, 3, 3).clone()); w.slip[:] = 0; w.haz[:] = 0; w.know[:] = 1; w.stay[:] = True; w.drain[:] = .05; w.floor = .2
        w.role, w.o, w.store = body['role'].clone(), body['o'].clone(), body['store'].clone(); s.felt, s.mean, s.heard, s.met = (body[k].clone() for k in ('felt', 'mean', 'heard', 'met')); s.minds = [[b, tuple(x.clone() for x in st)] for b, st in minds]; s.hand = hand; s.quiet_ = 0
    def body(s): return dict(role=s.w.role, o=s.w.o, store=s.w.store, felt=s.felt, mean=s.mean, heard=s.heard, met=s.met)
    @torch.no_grad()
    def look(s, called=None):
        w, g = s.w, s.g; said = s.met.clone() if called is None else called; on = said >= 0; k = said.clamp(min=0); x = V[WID[k], torch.randint(0, 9, (N,), generator=g, device=DEV)]; s.heard[i, k] += on.float(); s.mean[i, k] += (x - s.mean[i, k]) / s.heard[i, k].clamp(1, 20)[:, None] * on[:, None]; x = x - (20 * M0 + 60 * s.mean.mean(1)) / 80; snd = 1.4 * F.normalize(x, dim=1) * on[:, None]
        w.t = 0 if w.t > 60 else w.t; w.sense(); o, lk, al = w.o.clone(), w.look.clone(), w.alive.clone(); ev = lambda x: x.view(1, N, *x.shape[1:]).float(); lamp = torch.full((N,), float(called is not None), device=DEV)
        for j, q in enumerate(s.minds):
            lg, _, _, q[1] = J.beat(P[q[0]], ev(w.look), ev(w.store), ev(lamp), ev(snd), ev(s.felt), q[1], OP)
            if j == s.hand: a = lg.reshape(N, 4).argmax(1); s.lean = lg.reshape(N, 4).softmax(1)
        r, e, *_ = w.step(a); s.felt = J.felt_of(lk, e, a, w.savour, al); s.met = torch.where(e < 3, o[i, e.clamp(max=2)], -1); return s.met
    def alone(s, T):      # nobody comes: it lives on, its own finds are named to it, and it naps every 300 looks
        for _ in range(T):
            s.quiet_ += 1
            if s.quiet_ % 300 == 0:
                for q in s.minds: q[1] = (torch.zeros_like(q[1][0]), *q[1][1:])
            s.look()
    def food(s): return s.w.role.argmin(1)
    def feed(s, k): d = (torch.arange(3, device=DEV)[None] - k[:, None]) % 3; s.w.role = torch.where(d == 0, 0, 1 + d // 2)
    def other(s): return (s.food() + 1 + torch.randint(0, 2, (N,), generator=s.g, device=DEV)) % 3
def calls(h, way, n, gap=4, pre=8):
    for _ in range(pre): h.look()
    by, right, asked = [], torch.zeros(3, device=DEV), torch.zeros(3, device=DEV); left = []
    for _ in range(n):
        f = h.food(); k = h.other()
        if way != 'stays': h.feed(k)
        m = h.look(None if way == 'silent' else k); by.append((m == k).float().mean().item()); left.append((m != f).float().mean().item()); right += F.one_hot(k, 3)[m == k].sum(0); asked += F.one_hot(k, 3).sum(0)
        for _ in range(gap - 1): h.look()
    return by, (right / asked.clamp(min=1)).tolist(), left
def knows(body, minds, seed, hand):
    out = []
    for q in range(2):
        h = Home(body, minds, seed + q, hand); h.w.o = torch.rand(N, 3, generator=h.g, device=DEV).argsort(1); h.met[:] = -1; f = h.food(); m = h.look(); out.append((m == f).float().mean().item())
    return sum(out) / 2
f2 = lambda x: ' '.join('%.2f' % v for v in x); mean = lambda x: sum(x) / max(len(x), 1)
def test(name, body, minds, hand=0, seed=31):
    a, col, _ = calls(Home(body, minds, seed, hand), 'tells', 24); s, _, _ = calls(Home(body, minds, seed + 1, hand), 'silent', 8); v, _, lv = calls(Home(body, minds, seed + 2, hand), 'stays', 4); k = knows(body, minds, seed + 3, hand)
    print(f'{name:44s} | true calls 1st {a[0]:.2f} 2nd {a[1]:.2f} 3rd {a[2]:.2f}, first 14 {mean(a[:14]):.2f}, 15-24 {mean(a[14:]):.2f} ({" ".join("%s %.2f" % (c, x) for c, x in zip(COL, col))}) | moved silently {mean(s[:8]):.2f} | untrue word, went to the named {f2(v)} | knows what feeds, places changed {k:.2f} | {time.time() - T0:.0f} s', flush=True); return a
if __name__ == '__main__':
    print(time.strftime('%F %H:%M:%S'), 'copies', N, 'GPU limit 1.8 GB', flush=True)
    for LIFE in ARG[1:]:
        z = torch.load(LIFE, map_location='cpu', weights_only=False); b = first(z); assert z['brain'] == OLD; print('\nLIFE', LIFE, 'looks', z['looks'], 'food on', COL[int(z['role'].argmin())], flush=True)
        for br, how in (('old', 'own'), ('old', 'nap'), ('old', 'blank'), ('new', 'own'), ('new', 'nap'), ('new', 'blank')): test(f'{br} brain, memory {how}', b, [(br, memory(z, how))])
    print('GPU GB', round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
