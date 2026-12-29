"""seat life, 12-30 04:50.  Processor only.  Can what a day's memory knows about the NAMES of the things at home go into the links by night?  (LAW=bed of ga's keep_home3.py, asked with words too)
Lying down, the child is asked in rooms it dreams, with the memory it has now, what it would do: its own three things in any order, any belly; in half of them nothing is heard, in half it is called by one of the names of its home (lamp and voice, as at home).  The links learn to do that with an EMPTY memory.  Nobody says what is right.
  LIFE=home      the child's own memory (maker/life_now.pt), in which red is moloo, blue keeto, yellow bola
  LIFE=other     a newborn memory that has just lived 640 looks in a home where the names go round by one (red is keeto ..): the links must learn THAT, or it is not the memory that taught them
  LIFE=none      a newborn memory teaches: nothing should be learnt
python bed_names.py NIGHTS STEPS LR SEED
Read, first look after the call, all orders, all nine voices:  EMPTY memory, called by a name: goes to the thing that bears it at home (moloo=red ..) | to the one that bears it in the other home | rests.  With its own memory: the same, so that nothing is lost.  Not called: where it goes."""
import sys, os, time, itertools; NIGHTS, STEPS, LR, SEED = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]); HERE = os.path.dirname(os.path.abspath(__file__)); LIFE = os.environ.get('LIFE', 'home'); BATCH = int(os.environ.get('BATCH', 32)); SAVE = os.environ.get('SAVE'); os.chdir('WORK/nursery'); sys.path[:0] = ['fast9', '.', 'body']; sys.argv = ['x', '-']
import torch, plain_5 as J, infant2 as I, home_room as H, talk, eye8; from torch.nn import functional as F
torch.set_num_threads(int(os.environ.get('THREADS', 3))); OP = 1901858568; Z = torch.load('WORK/maker/life_now.pt', map_location='cpu', weights_only=False); P0 = J.load([Z['brain']]); g = torch.Generator().manual_seed(SEED); t0 = time.time()
THINGS = eye8.look(torch.tensor([[1., .1, .1], [.1, .2, 1.], [1., .9, .1]])); V = talk.voices()[1]; WID = [0, 1, 3]; OFF = (20 * torch.load('body/ear/mean0.pt', map_location='cpu') + 60 * Z['mean'].mean(0)) / 80; REC = 1.4 * F.normalize(torch.stack([V[w] for w in WID]) - OFF, dim=2); PERM = torch.tensor(list(itertools.permutations(range(3))))      # REC: word x voice x 8
def beat(p, lk, bl, lamp, snd, st, n): return J.beat(p, lk[None], bl[None], lamp[None], snd[None], torch.zeros(1, n, 17), tuple(x.expand(1, n, *x.shape[2:]) for x in st), OP)[0][0]
@torch.no_grad()
def live(p, turn, T=640, n=1):      # a home whose thing j bears word (j + turn) % 3, from a newborn memory; whoever touches a thing hears its name, now and then it is called, truly; food moves one touch in thirty
    st, felt, o, food, bl, met = J.fresh(1, n, opts=OP), torch.zeros(n, 17), torch.arange(3)[None].repeat(n, 1), torch.randint(0, 3, (n,), generator=g), torch.full((n,), .6), torch.full((n,), -1)
    for t in range(T):
        call = torch.rand(n, generator=g) < .1; say = torch.where(call, food, met); snd = REC[(say.clamp(min=0) + turn) % 3, torch.randint(0, 9, (n,), generator=g)] * (say >= 0)[:, None]; lk = THINGS[o]; lg, _, _, st = J.beat(p, lk[None], bl[None], call.float()[None], snd[None], felt[None], st, OP); a = torch.multinomial(lg[0].softmax(1), 1, generator=g)[:, 0]; met = torch.where(a < 3, o.gather(1, a.clamp(max=2)[:, None])[:, 0], -1); dv = torch.where(met == food, .3, 0.) + torch.where(met == (food + 1) % 3, -.1, 0.); bl = (bl + dv - .05).clamp(.2, 1.); one = F.one_hot(a, 4).float(); felt = torch.cat([torch.where((a < 3)[:, None], lk.gather(1, a.clamp(max=2)[:, None, None].expand(n, 1, 8))[:, 0], torch.zeros(n, 8)), one, one, dv[:, None] * 10], 1); food = torch.where((met == food) & (torch.rand(n, generator=g) < 1 / 30), (food + torch.randint(1, 3, (n,), generator=g)) % 3, food)
    return st
@torch.no_grad()
def ask(p, st, called=True):      # all orders, words, voices at three bellies
    o, w, v, b = (x.flatten() for x in torch.meshgrid(torch.arange(6), torch.arange(3), torch.arange(9), torch.tensor([0, 1, 2]), indexing='ij')); n = len(o); pr = beat(p, THINGS[PERM[o]], torch.tensor([.3, .6, 1.])[b], torch.full((n,), float(called)), REC[w, v] * called, st, n).softmax(1); q = torch.zeros(n, 3).scatter_(1, PERM[o], pr[:, :3]); f = lambda x: float(x.mean())
    return [f(q.gather(1, w[:, None])), f(q.gather(1, ((w + 2) % 3)[:, None])), f(pr[:, 3])] if called else [f(q[:, k]) for k in range(3)] + [f(pr[:, 3])]
none = J.fresh(1, 1, opts=OP); mem = {'home': lambda: Z['st'], 'other': lambda: live(P0, 1), 'none': lambda: none}[LIFE](); P = {k: v.detach().clone().requires_grad_(v.is_floating_point()) for k, v in P0.items()}; opt = torch.optim.Adam([v for v in P.values() if v.requires_grad], LR)
if LIFE == 'other': print('the memory of the other home, asked itself: goes to the thing of that home / of its own', '%.2f / %.2f' % tuple(ask(P0, mem)[1::-1]))
print(f"{'':8s} | EMPTY memory, called: home's own bearer, the other home's, rests | not called: red blue yellow rest | with its memory, called: the same three | how far the empty mind was from the full one", flush=True); f = lambda x: ' '.join('%.2f' % y for y in x)
for d in range(NIGHTS + 1):
    if d:
        T1 = {k: v.detach().clone() for k, v in P.items()}; e = []
        for k in range(STEPS):
            lk = THINGS[torch.rand(BATCH, 3, generator=g).argsort(1)]; bl = torch.rand(BATCH, generator=g) * .8 + .2; on = torch.rand(BATCH, generator=g) < .5; snd = REC[torch.randint(0, 3, (BATCH,), generator=g), torch.randint(0, 9, (BATCH,), generator=g)] * on[:, None]
            with torch.no_grad(): want = beat(T1, lk, bl, on.float(), snd, mem, BATCH).softmax(1)
            lg = beat(P, lk, bl, on.float(), snd, none, BATCH); loss = -(want * lg.log_softmax(1)).sum(1).mean(); opt.zero_grad(); loss.backward(); opt.step(); e.append(float((loss + (want * want.clamp(min=1e-9).log()).sum(1).mean())))
    if d in (0, 1, 2, 3, 5, 7, 10, 14, 20, 30): print(f"night {d:2d} | {f(ask(P, none))} | {f(ask(P, none, False))} | {f(ask(P, mem))} |", f"{sum(e[:5]) / 5:.2f} -> {sum(e[-5:]) / 5:.2f}" if d else '', f'| {time.time() - t0:.0f} s', flush=True)
SAVE and (os.makedirs(os.path.dirname(f'{HERE}/{SAVE}'), exist_ok=True), torch.save([{k: v[0].detach().clone() for k, v in P.items()}], f'{HERE}/{SAVE}'))
