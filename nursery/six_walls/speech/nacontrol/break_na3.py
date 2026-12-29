"""Seat of speech tries to break na's board of pairs (12-30).  Nothing of his is changed; his folder pair_gift is only read.   run from the nursery:  python ../mouth/nacontrol/break_na3.py N WHAT BRAIN..
WHAT, by commas: plain other dice | crowded: looks not at right angles | blur: every look shaken by .2 a number | turn: at look 32 what goes with what is dealt anew, nobody says so | shut: the clue that ought to count is hidden from the board (a leak would show) """
import sys, os, math, time; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check']; sys.argv = ['x', '-']
import gift, torch, plain_5 as J, anyroom as Y, roomLot as RL, infant2 as I; from torch.nn import functional as F
torch.set_num_threads(int(os.environ.get('TH', 5))); N, WHAT, FILES = int(ARG[0]), ARG[1].split(','), ARG[2:]; M = len(FILES); p = J.load(FILES); ON = gift.OP; p['bank.trust'][:, 0].fill_(math.log(.3)); ROOMS = os.environ.get('ROOMS', 'SC,SP,SL,SN,CP,CL,CN,PL,PN').split(','); f = lambda x: ' '.join('%.2f' % float(v) for v in x); seen = []; _b = J.beat
def beat(*a, **k): o = _b(*a, **k); seen.append((o[0].float().cpu(), a[2].float().cpu())); return o
J.beat = beat; SEED = int(os.environ.get('DICE', 911))
print(time.strftime('%H:%M:%S'), 'patches', J.PAT, 'sheets', J.GB, 'brains', M, 'lives', N, 'dice', SEED, flush=True)
def one(rm, what):
    c = ['SCPLNB'.index(x) for x in rm]; keep = []; base = type('q', (RL.Lot,), dict(only=(c[0], c[1] if len(c) > 1 else RL.O)))
    class Q(base):
        def start(s):
            super().start(); s.b = []; keep.append(s)
            if what == 'crowded': s.shape, s.colour = (F.normalize(torch.randn(s.n, 3, 4, generator=s.g, device=I.DEV), dim=2) * .7 for _ in range(2))
        def sense(s):
            if what == 'turn' and s.t == 32: s.tab = RL.PERM3[(s.ri(6, s.n))]
            if what == 'norule': s.tab = RL.PERM3[(s.ri(6, s.n))]      # dealt anew at every look: nothing can be known, more than .33 would be a leak
            super().sense()
            if what == 'blur': s.look = s.look + .2 * torch.randn(s.look.shape, generator=s.g, device=I.DEV)
        def step(s, a): s.b.append(s.best.clone()); return super().step(a)
    I.WORLDS['~'] = Q; seen.clear()
    with torch.no_grad(): Y.lives(p, [('~', N)], ON, SEED, True, floors=(.2,))
    b = torch.stack(keep[0].b).view(-1, M, N).cpu(); lg = torch.stack([x[0] for x in seen]).view(len(b), M, N, -1); sto = torch.stack([x[1] for x in seen]).view(len(b), M, N); hand, take = lg.argmax(-1), lg[..., :3].argmax(-1); T = len(b); late = slice(T // 2, T); q = lambda z, m=None: torch.stack([(z[:, k][m[:, k]] if m is not None else z[:, k]).float().mean() for k in range(M)]); hungry = sto[late] < .75
    return dict(hand=q((hand == b)[late]), one=q((take == b)[late]), hungry_hand=q((hand == b)[late], hungry), hungry_one=q((take == b)[late], hungry), share_hungry=q(hungry), last8=q((take == b)[-8:]), first_after_turn=q((take == b)[T // 2:T // 2 + 8]))
for what in WHAT:
    A = {}
    for rm in ROOMS: A[rm] = one(rm, what)
    m = {k: torch.stack([A[r][k] for r in ROOMS]).nanmean(0) for k in A[ROOMS[0]]}; print(time.strftime('%H:%M:%S'), f'{what:8s}', 'mean of', len(ROOMS), 'pairs | hand', f(m['hand']), '| had to take one', f(m['one']), '| only when the belly is under .75: hand', f(m['hungry_hand']), 'take one', f(m['hungry_one']), 'share', f(m['share_hungry']), '| last 8', f(m['last8']), '| first 8 of the second half', f(m['first_after_turn'])); print('      take one, each pair, mean of brains:', ' '.join('%s %.2f' % (r, float(A[r]['one'].mean())) for r in ROOMS), '| hand:', ' '.join('%s %.2f' % (r, float(A[r]['hand'].mean())) for r in ROOMS), flush=True)
