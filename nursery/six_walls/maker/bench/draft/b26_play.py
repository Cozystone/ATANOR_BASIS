# A quick stand-in for the true table (07:46): the codes chain, but every thing looks as it truly looked on 320 exam tables (diaries 23 and 29: turned, pushed, sometimes not seen at all, the hand landing where it wishes at .91).  Here the strength of the ear's pull is picked, and what an eye that knows turned things again is worth; the claim itself is made on the true table, other dice.
# The form (b28): what is said TO her goes to her ear only.  The brain never hears a call (one thought a look, no trace in memory); the ear's sheet pulls the hand by trust.
import torch; torch.set_num_threads(3)
exec(compile(open('WORK/maker/bench/draft/lib_trust.py', encoding='utf-8').read(), 'lib_trust', 'exec'), globals()); go_ = go; go = lambda rule, own=False, **kw: go_(rule, own=own, keep='unheard' if own else 'heard', **kw)
HD_ = S0 + 'maker/hand/'
def tables(look, near, nb):      # T x N x 3 x 8 by place -> 64 x tables x 3 x 8 by thing, nought where it was not seen
    T_, N_ = nb.shape; Z = np.zeros((T_, N_, 3, 8), np.float32)
    for j in range(3): t_, i_ = np.where((near[:, :, j] >= 0) & (j < nb)); Z[t_, i_, near[t_, i_, j]] = look[t_, i_, j]
    return torch.from_numpy(np.concatenate([Z[v * 64:v * 64 + 64] for v in range(T_ // 64)], 1))
class Screen_:
    def __init__(s, w): s.w = w
    def __getitem__(s, _): return s.w.TAB[min(int(s.w.t), 63), s.w.tab]
class Play(Caller):
    TAB, visit = None, 0; hand = .91; chat_ = .2
    def start(s): super().start(); s.tab = (torch.arange(s.n) * 7 + 97 * type(s).__mro__[1].visit) % s.TAB.shape[1]; s.swap = (0, Screen_(s))
    def eff(s, a): blank = (a < K) & (s.look[s.i, a.clamp(max=2)].abs().sum(1) == 0); return super().eff(torch.where(blank, torch.full_like(a, K), a))
if __name__ == '__job__' and 'JUST_LOAD' not in globals():
    D_ = [np.load(HD_ + f) for f in ('diary_body_g5_23.npz', 'diary_pieces_body_g5_29.npz')]; Play.TAB = torch.cat([tables(d['look'].astype(np.float32), d['near'], d['nb']) for d in D_], 1); ROOM = Play; print('tables', tuple(Play.TAB.shape), f'seen {float((Play.TAB.abs().sum(3) > 0).float().mean()):.2f}', flush=True); MIX = (ix % 2 == 0).float()
    say('caller ALWAYS right | the brain hears the call, sheet wholly', go(('fixed', 1000.), true_=1.)); say('caller ALWAYS right | no brain, sheet wholly', go(('fixed', 1000.), brain=False, true_=1.)); say('caller ALWAYS right | her own mind, no ear', go(('fixed', 0.), own=True, true_=1.))
    for G_ in (16., 32., 64.):
        for half, what in ((0, 'caller ALWAYS right'), (1, 'caller NEVER right')): say(f'{what} | trust learnt, her own mind, strength {G_:g}', go(('learn', G_, 1.2, .1, .25), own=True, only=half, true_=MIX))
        say(f'caller names ANY | trust learnt, her own mind, strength {G_:g}', go(('learn', G_, 1.2, .1, .25), own=True, true_=1 / 3))
    say('caller names ANY | trust learnt, no brain, strength 32', go(('learn', 32., 1.2, .1, .25), brain=False, true_=1 / 3)); say('caller names ANY | her own mind, no ear', go(('fixed', 0.), own=True, true_=1 / 3)); say('caller names ANY | the brain hears the call, sheet wholly', go(('fixed', 1000.), true_=1 / 3))
