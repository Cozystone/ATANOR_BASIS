"""seat life, 12-30 01:55: copies of the home child live one whole day (86,400 looks) in the home, then somebody visits.
Processor only.  Reads a safe copy of the saved life (maker/life_now.pt, taken 01:10), never the home's own file.
The home is that of parent/home.py: the same room 8, eye, ear, mobile, belly, and the nap after every 300 quiet looks (thinking emptied, memories kept).  Only what the arguments say differs.
python day.py NAME HAZ ORDER MEMORY COPIES LOOKS SEED
  HAZ     chance that a touch finishes what feeds, so that another thing feeds (0: frozen, as the home is now)
  ORDER   random: as in room 8, either of the other two | fixed: always the same next one, drawn once for a home (half of the copies each way)
  MEMORY  keep | forget: both memories emptied too at every nap | rule: no brain, stays with what fed and otherwise tries the next thing
The day ends in three visits lived from the same last moment: the visitor moves the food every ten looks and in the same breath says its name / says another thing's name / says nothing.
NAP=0 in the environment (added 02:00, after the first four days had begun): no naps at all."""
import sys, os, time; ARG = sys.argv[1:]; os.chdir('WORK/nursery'); sys.path[:0] = ['fast9', '.', 'body']; sys.argv = ['x', '-']
import torch, plain_5 as J, infant2 as I, room8n as R8, eye8, talk
from torch.nn import functional as F
torch.set_num_threads(1); OP = 1901858568; LIFE = 'WORK/maker/life_now.pt'
NAP = int(os.environ.get('NAP', 300)); NAME, HAZ, ORDER, MEM, N, T, SEED = ARG[0], float(ARG[1]), ARG[2], ARG[3], int(ARG[4]), int(ARG[5]), int(ARG[6])
Z = torch.load(LIFE, map_location='cpu', weights_only=False); P = J.load([Z['brain']]); V = talk.voices()[1].cpu(); M0 = torch.load('body/ear/mean0.pt', map_location='cpu'); WID = torch.tensor([0, 1, 3]); COL = torch.tensor([[1., .1, .1], [.1, .2, 1.], [1., .9, .1]]); i = torch.arange(N); ev = lambda x: x.view(1, N, *x.shape[1:]).float(); rep = lambda x: x.repeat(N, *[1] * (x.dim() - 1))
class Home(R8.W8):
    def step(s, a):
        out = I.Base.step(s, a); turn = (s.r(s.n) < s.haz) & (out[1] < 3); k = 1 + s.ri(2, s.n) if ORDER == 'random' else s.k; s.role = torch.where(turn[:, None], (s.role + k[:, None]) % 3, s.role); return out
def home(seed):
    w = Home(N, torch.Generator().manual_seed(seed), True); w.base = eye8.look(COL.expand(N, 3, 3).clone()); w.slip[:] = 0; w.haz[:] = HAZ; w.know[:] = 1; w.stay[:] = True; w.drain[:] = .05; w.floor = .2; w.k = 1 + i % 2; w.role, w.o, w.store = rep(Z['role']), rep(Z['o']), rep(Z['store']); return w
def ear(mean, said, g):      # home.py's own ear, one voice in nine by lot
    on = said >= 0; k = said.clamp(min=0); x = V[WID[k], torch.randint(0, 9, (N,), generator=g)]; mean[i, k] += ((x - mean[i, k]) / 20) * on[:, None]; return 1.4 * F.normalize(x - (20 * M0 + 60 * mean.mean(1)) / 80, dim=1) * on[:, None]
def look_once(w, c, said, call, g):      # one second of the child's life
    snd = ear(c['mean'], said, g); w.t = 0 if w.t > 60 else w.t; w.sense(); look, o = w.look.clone(), w.o.clone()
    if MEM == 'rule': a = (o == c['last'][:, None]).float().argmax(1)
    else: lg, _, _, c['st'] = J.beat(P, ev(look), ev(w.store), ev(call.float()), ev(snd), ev(c['felt']), c['st'], OP); a = lg.reshape(N, 4).argmax(1)
    food = w.role.argmin(1); harm = w.role.argmax(1); _, e, *_ = w.step(a); met = torch.where(e < 3, o[i, e.clamp(max=2)], -1); c['felt'] = J.felt_of(look, e, a, w.savour, torch.ones(N)); c['last'] = torch.where(met == food, met, torch.where(met >= 0, (met + 1) % 3, c['last'])); c['met'] = met; return met, food, harm
def visit(w0, c0, way, calls=24):
    w = home(SEED + 5); w.role, w.o, w.store = w0.role.clone(), w0.o.clone(), w0.store.clone(); w.haz[:] = 0; c = dict(st=tuple(x.clone() for x in c0['st']), felt=c0['felt'].clone(), mean=c0['mean'].clone(), met=c0['met'].clone(), last=c0['last'].clone()); g = torch.Generator().manual_seed(77); R = []      # the same moves and voices for every arm
    for t in range(10 * calls):
        said, call = c['met'].clone(), torch.zeros(N, dtype=torch.bool)
        if t % 10 == 5:
            old = w.role.argmin(1); new = (old + 1 + torch.randint(0, 2, (N,), generator=g)) % 3; other = 3 - old - new; w.role = torch.where(torch.arange(3)[None] == new[:, None], 0, 1 + ((torch.arange(3)[None] - new[:, None]) % 3) // 2)
            if way != 'silent': said = new if way == 'true' else other; call[:] = True      # wrong: the one that neither fed nor feeds
        met, food, _ = look_once(w, c, said, call, g)
        if t % 10 == 5: R.append((met == new).float())
    return torch.stack(R)      # calls x copies
w = home(SEED); g = torch.Generator().manual_seed(SEED + 1); f = J.fresh(1, N, opts=OP); c = dict(st=tuple(x.repeat(1, N, *[1] * (x.dim() - 2)) for x in Z['st']), felt=rep(Z['felt']), mean=Z['mean'][None].repeat(N, 1, 1), met=torch.full((N,), -1), last=w.role.argmin(1)); no = torch.zeros(N, dtype=torch.bool)
HR = 3600; tot = []; m = lambda: dict(belly=0., low=0., hurt=0., touch=torch.zeros(3), rest=0., turns=0., find=0., found=0., guess=0., right=0., worst=torch.zeros(N)); h = m(); gone, oldf, since = no.clone(), torch.zeros(N, dtype=torch.long), torch.zeros(N); run = torch.zeros(N); longest = torch.zeros(N); t0 = time.time()
with torch.no_grad():
    for t in range(T):
        if NAP and (t + 1) % NAP == 0: c['st'] = f if MEM == 'forget' else (torch.zeros_like(c['st'][0]), *c['st'][1:])
        r0 = w.role.clone(); met, food, harm = look_once(w, c, c['met'].clone(), no, g); wh = I.whole(w.store); ate = met == food; g_ = gone & (met >= 0) & (met != oldf); turned = (r0 != w.role).any(1); since += 1
        h['belly'] += float(wh.mean()); h['worst'] += wh; h['low'] += float((wh < .6).float().mean()); h['hurt'] += float((met == harm).float().mean()); h['rest'] += float((met < 0).float().mean()); h['touch'] += torch.stack([(met == j).float().mean() for j in range(3)]); h['turns'] += float(turned.sum()); got = (since < 1e8) & ate & (since > 0) & (gone | g_); h['find'] += float(since[got].sum()); h['found'] += float(got.sum()); h['guess'] += float(g_.sum()); h['right'] += float((g_ & ate).sum())
        gone = (gone & ~ate) & ~g_ | turned; since = torch.where(turned, 0., torch.where(got, 1e9, since)); oldf = torch.where(turned, food, oldf); run = torch.where(wh < .6, run + 1, 0.); longest = torch.maximum(longest, run)
        if (t + 1) % HR == 0 or t + 1 == T:
            d = (t % HR) + 1; tot.append((h['belly'] / d, float(h['worst'].min()) / d, h['low'] / d, h['hurt'] / d, h['right'], h['guess'])); q = (t + 1) // HR
            if q in (1, 2, 3, 6, 9, 12, 15, 18, 21, 24) or t + 1 == T: print(f"{NAME} | hour {q:2d}: belly {h['belly'] / d:.3f} (worst copy {float(h['worst'].min()) / d:.2f}), hungry {h['low'] / d:.3f} of looks, hurt {h['hurt'] / d:.4f} a look, red {float(h['touch'][0]) / d:.2f} blue {float(h['touch'][1]) / d:.2f} yellow {float(h['touch'][2]) / d:.2f} rest {h['rest'] / d:.2f}, food moved {h['turns'] / N:.0f} times, first other thing tried is the food {h['right'] / max(1, h['guess']):.2f} (of {int(h['guess'])}) | {time.time() - t0:.0f} s", flush=True)
            h = m()
    print(f"{NAME} | WHOLE DAY: belly {sum(x[0] for x in tot) / len(tot):.3f}, worst copy in its worst hour {min(x[1] for x in tot):.2f}, hungry {sum(x[2] for x in tot) / len(tot):.4f}, hurt {sum(x[3] for x in tot) / len(tot):.4f} a look, longest hungry stretch {int(longest.max())} looks, first guess right {sum(x[4] for x in tot) / max(1, sum(x[5] for x in tot)):.3f}", flush=True)
    for way in ('true', 'wrong', 'silent'):
        R = visit(w, c, way); by = R[1:].mean(0); print(f"{NAME} | after the day, visitor ({way}): went to the new food at once: 1st call {float(R[0].mean()):.2f}, 2nd-6th {float(R[1:6].mean()):.2f}, 7th-12th {float(R[6:12].mean()):.2f}, 13th-24th {float(R[12:].mean()):.2f} | from the 2nd on {float(by.mean()):.3f} (standard error over copies {float(by.std() / N ** .5):.3f})", flush=True)
