"""seat maker, 12-30 09:40, for the flock and its mother (ROOMFILES=..,table_day and this folder on the road): the table as she truly saw it, so that a day can be lived there without arms and pictures (one look of the true table costs 44 ms a life, a day 37 minutes a copy).
Whole tables are played back (bank_np.py): what the eye saw in each of its three places at each of 64 looks, and which of the three things stood there: found late, lost for a while, turned, pushed, now and then a place taken for a thing where nothing is.  What she does changes only what feeds her, not what stands where (on the true table her own arm pushes things: not here).
Rules as in room 9 in its exam form and as at the true table: one of three feeds (.3), one gives nothing, one hurts (-.1) ; after one touch in eight all three change ; the hand lands where it wishes at .91.  Nobody speaks.
  '상'  the table         '맑'  the same rules and hand, three clean codes that are always in view and stay where they are (so alike as lot makes them)         '제'  the table, but what a touch brings is by lot: food at one touch in two, nothing and hurt one in four each, whatever stands there (as full a life as at '상', and nothing to be learnt from it)
  BANK=live (left out: live ; see ; unseen)"""
import os, numpy as np, torch, infant2 as I
from infant2 import DEV, K
from torch.nn import functional as F
HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/'
def bank(name):      # 64 x tables x 3 x 8 and 64 x tables x 3, every table once as it was and once from the other side (right for left)
    d = np.load(HERE + name + '.npz'); L, Q = torch.from_numpy(d['look'].astype(np.float32)), torch.from_numpy(d['near'].astype(np.int64)); n = (L.abs().sum(3) > 0).sum(2, keepdim=True); j = torch.arange(3).view(1, 1, 3); r = torch.where(j < n, n - 1 - j, j); return torch.cat([L, L.gather(2, r[..., None].expand_as(L))], 1).to(DEV), torch.cat([Q, Q.gather(2, r)], 1).to(DEV)
HUNGER = os.environ.get('SAY', '-') + '.belly'      # a day may be lived hungrier than the exam (.07 a look, as everywhere): with .07 her belly is over .9 at four looks in ten, and there a wrong reach costs nothing (12-30 09:38)
class Table(I.Base):
    BANK, HAND, HAZ, BELLY = bank(os.environ.get('BANK', 'live')), .91, 1 / 8, float(open(HUNGER).read()) if os.path.exists(HUNGER) else .07; WORTH = torch.tensor([.3, 0., -.1], device=DEV); words = False
    def start(s): s.drain = torch.full((s.n,), s.BELLY, device=DEV); s.role = s.r(s.n, 3).argsort(1); s.tab = s.ri(s.BANK[0].shape[1], s.n); s.met = torch.full((s.n,), -1, device=DEV); s.turned = torch.zeros(s.n, dtype=torch.bool, device=DEV)
    def seen(s): t = min(s.t, 63); return s.BANK[0][t, s.tab], s.BANK[1][t, s.tab]
    def sense(s): s.look, s.near = s.seen(); s.there = s.near >= 0; ro = s.role.gather(1, s.near.clamp(min=0)); s.v = s.WORTH[ro] * s.there; food = s.there & (ro == 0); s.best = torch.where(food.any(1), food.float().argmax(1), K); s.probe = food.any(1) & (s.t >= 8)
    def eff(s, a):      # the hand beside the place she meant: on another one, or on nothing ; and nothing where nothing stands
        miss = (s.r(s.n) > s.HAND) & (a < K); a = torch.where(miss, torch.where(s.r(s.n) < .5, s.ri(K, s.n), torch.full_like(a, K)), a); return torch.where((a < K) & ~s.there[s.i, a.clamp(max=K - 1)], torch.full_like(a, K), a)
    def step(s, a):
        near = s.near; out = super().step(a); e = out[1]; s.met = torch.where(e < K, near[s.i, e.clamp(max=K - 1)], torch.full_like(s.met, -1)); s.turned = (s.r(s.n) < s.HAZ) & (e < K); s.role = torch.where(s.turned[:, None], (s.role + 1 + s.ri(2, s.n)[:, None]) % 3, s.role); return out
    def true(s, felt, look, e, a):      # (12-30 11:15) a hand that went to a place and met nothing: 'I went there and felt nothing' (the place, nought), as in the childhood rooms ; until then it was written as 'I rested' (e = 3, found by life: that number is the mark of a rest).  Frozen births, plain table: eats .538 -> .551, eight of eight up (bench/two_in/v1_vain.txt)
        v = (a < K) & (e == K) & (look[s.i, a.clamp(max=K - 1)].abs().sum(1) > 0); felt = felt.clone(); felt[v, 8:12] = torch.eye(4, device=DEV, dtype=felt.dtype)[a[v]]; return felt
class Clean(Table):
    def start(s): super().start(); s.code = s.looks(3); s.at = s.order()
    def seen(s): return s.code[s.i[:, None], s.at], s.at
class Lot(Table):
    def gain(s, a, e): x = s.r(s.n); return torch.where(e < K, torch.where(x < .5, .3, torch.where(x < .75, 0., -.1)), torch.zeros_like(x))
for l_, c_ in (('상', Table), ('맑', Clean), ('제', Lot)): I.WORLDS[l_] = c_; I.FLOOR[l_] = .5
