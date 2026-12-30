"""seat maker, 12-30 10:40: the lead's brain 4286 taught in his how rooms (how1/d40.pt) keeps .98 of the ways when left to itself THERE, and nothing at my table (clean codes, lamp: TELLS -.02, eats .08 ; as born +.79, .12).  Between his room and my table lie seven differences.  Which of them takes it away?   Each life has its own room: all as at the table with one thing as in his room, and the other way about.  In the engine these brains were taught in, on the processor.      bash bridge.sh
  FALL   it closes after every meal (his) / after one in two, and food moves on one touch in 24 (mine): between two closings there are looks at which nothing is closed
  HAND   the hand lands where it wishes always / .91
  SLIDE  a hand on the closed thing feels the thing and gets nothing (his) / slides off and feels that it touched nothing (mine, as the true hand would)
  MOVE   the thing that feeds stays the same / changes (1/24 a touch)
  MEM    an empty memory at every table (his) / one life over the tables, the same way all along (mine)
  REST   worths, hunger, the places anew after every meal, the belly not set to one half"""
import sys, os, math, time; HERE_ = 'WORK/'; sys.path[:0] = [HERE_ + 'nursery/fast9', HERE_ + 'nursery', HERE_ + 'nursery/gates', HERE_ + 'nursery/body', HERE_ + 'maker/day']; sys.path.append(HERE_ + 'na_check'); os.environ['FOOD'] = '1'
import torch, gift; torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 3))); exec(compile(open(HERE_ + 'maker/day/exam_how.py', encoding='utf-8').read(), 'exam_how', 'exec'), globals()); OP = gift.OP; import table_how as TH; t0 = time.time()
MINE = dict(FALL=.5, HAND=.91, SLIDE=1., MOVE=1 / 24, MEM=0., REST=0.); HIS = dict(FALL=1., HAND=1., SLIDE=0., MOVE=0., MEM=1., REST=1.); ONE = lambda base, other, k: {**base, k: other[k]}
VARS = [('my table', MINE)] + [(f'my table, {k} as his', ONE(MINE, HIS, k)) for k in HIS] + [('his room', HIS)] + [(f'his room, {k} as mine', ONE(HIS, MINE, k)) for k in HIS]
class Bridge(TH.HowClearLamp):
    NPER = 1
    def start(s):
        super().start(); w = s.i // s.NPER % len(VARS); get = lambda k: torch.tensor([v[k] for _, v in VARS], device=DEV)[w]; s.FALL, s.HAND, s.SLIDE, s.MOVE, s.REST = get('FALL'), get('HAND'), get('SLIDE') > 0, get('MOVE'), get('REST') > 0; s.good, s.bad = .16 + .1 * s.r(s.n), .01 + .02 * s.r(s.n); s.drain = torch.where(s.REST, .03 + .02 * s.r(s.n), s.drain)
    def sense(s): super().sense(); s.v = torch.where(s.REST[:, None], torch.where(s.isfood, (s.good * ~s.shut)[:, None], -s.bad[:, None]), s.v)
    def eff(s, a): e = Td.Table.eff(s, a); s.slid = s.shut & (e < K) & s.isfood[s.i, e.clamp(max=K - 1)]; s.other = (e < K) & ~s.slid; return torch.where(s.slid & s.SLIDE, torch.full_like(e, K), e)
    def step(s, a): b0 = s.store.clone(); out = super().step(a); s.store = torch.where(s.closes & s.REST, (b0 + s.savour - s.drain).clamp(s.floor, 1), s.store); o = s.order(); s.at = torch.where((s.REST & (s.savour > 0))[:, None], o, s.at); return out
I.WORLDS['다'] = Bridge; I.FLOOR['다'] = 1 / 3; n = int(os.environ.get('LIVES', 160)); Bridge.NPER = n; V = len(VARS)
P = stack([BIRTHS[0], HERE_ + 'nursery/night/live/how1/d40.pt'] if os.environ.get('WHO') is None else os.environ['WHO'].split(',')); names = os.environ.get('NAMES', '4286 as born,4286 taught').split(','); pick = [int(x) for x in os.environ.get('PICK', '0,1').split(',')]; P['bank.trust'][:, 0] = math.log(.3); P = {k: v[pick].repeat_interleave(V, 0) for k, v in P.items()}; M = len(pick) * V; anew = torch.tensor([v['MEM'] > 0 for _, v in VARS], device=DEV).repeat(len(pick)).repeat_interleave(n)
D = how(P, letter='다', n=n, anew=anew); X = how.more; h = how(None, letter='다', n=V * n, hand='finds', anew=None)
print(f'{DEV}, {M * n} lives, {time.time() - t0:.0f} s | asked at one look of tables 2 to 6: a new closing, what first', flush=True)
def tells(m, sel): Y, W_ = X['QN'][m][:, 1:], X['way'][m]; q = lambda l, c: float(((Y == c) & sel & (W_ == l)[:, None]).sum() / ((Y >= 0) & sel & (W_ == l)[:, None]).sum().clamp(min=1)); return .5 * (q(1, 1) - q(2, 1)) + .5 * (q(2, 2) - q(1, 2)), int(((Y >= 0) & sel).sum())
for b, nb in enumerate(names):
    print('---', nb)
    for k, (nm, _) in enumerate(VARS):
        d = D[b * V + k]; m = slice((b * V + k) * n, (b * V + k + 1) * n); G = X['gap'][m][:, 1:]; print(f"{nm:28s} TELLS {d['new'][2]:+.2f}  right {np.mean(d['new'][0]):.2f} (again leave other {' '.join('%.2f' % x for x in d['new'][0])})  does {' '.join('%.2f' % x for x in d['new'][1])} | after sliding off {d['slid'][2]:+.2f} | eats {d['eats']:.3f} ({' '.join('%.2f' % x for x in d['by'])}), opened {d['opened']:.0f} | looks since the last opening, half of them under {float(G.float().median()):.0f} ; TELLS at 0-2, 3-8, 9+ " + ' '.join(f'{x:+.2f} ({c})' for x, c in (tells(m, s_) for s_ in (G < 3, (G > 2) & (G < 9), G > 8))), flush=True)
