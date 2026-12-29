"""seat maker, 12-30 07:56, walls 4 and 5: what the hand does when somebody calls.  One look, one thought: whatever is said TO her goes to her ear's sheet only; the brain neither hears it nor keeps it (seat speech found at 07:39 that a word she does not follow must not stay in memory).
    T = Trust(n)
    a = T.hand(lg, like, there, lamp)      lg n x 4: the brain's leaning to the three things and to rest, thought WITHOUT the call; like n x 3: how well each thing's own sound goes with what is heard (sheet.py, .hear); there n x 3: is anything seen there; lamp n: is it said to her
    T.learn(e, savour)                     e: what she touched (3 = nothing); savour: what the belly felt (.3 = fed)
The hand goes where  leaning + 16 * trust * (how clearly the ear points there, less the mean of the things in view)  is most.  Trust is one number a life, learnt from the belly: what a touch at a call gave, less what was foretold (base + trust * the ear's pointing), times the pointing (Rescorla and Wagner).
Given by us: this rule, its strength 16 and two steps (.1, .25), the start (trust 1.2, base .3: born trusting), that a word said to her is marked by the lamp.  Learnt in life: two numbers.
Tried and left out (trust_np.py, 08:24): steps as big as it does not know yet (the sheet's own law): no better with a caller who names any, slower when the caller changes; smaller steps (b31): the same.
Tried and left out (b29): the brain's leaning as a second cue under one foretelling, so that no strength need be given: one number more and no better."""
import torch
class Trust:
    def __init__(s, n, ear=1.2, base=.3, slow=.1, step=.25, strength=16.): s.n, s.slow, s.step, s.G = n, slow, step, strength; s.ear, s.base, s.ix = torch.full((n,), ear), torch.full((n,), base), torch.arange(n); s.k, s.told = torch.zeros(n, 3), torch.zeros(n, dtype=torch.bool)
    def hand(s, lg, like, there, lamp): return s.lean(lg, like, there, lamp).argmax(1)
    def lean(s, lg, like, there, lamp): there = there.float(); s.k = (like - (like * there).sum(1, keepdim=True) / there.sum(1, keepdim=True).clamp(min=1)) * there; s.told = (lamp > 0) & (s.k.abs().sum(1) > .02); return torch.cat([lg[:, :3] + s.G * (s.ear * s.told)[:, None] * s.k, lg[:, 3:]], 1)      # the leaning with the ear's pull in it, for whoever draws the act by lot
    def learn(s, e, savour, who=None): j = s.told & (e < 3) & (True if who is None else who); k = s.k[s.ix, e.clamp(max=2)]; er = savour.float() / .3 - (s.base + s.ear * k); s.base = torch.where(j, s.base + s.slow * er, s.base); s.ear = torch.where(j, s.ear + s.step * er * k / (.05 + k * k), s.ear)      # who: the lives that learn (all)
    def keep(s): return torch.stack([s.ear, s.base])
    def back(s, x): s.ear, s.base = (y.clone() for y in x)
if __name__ == '__main__':
    g = torch.Generator().manual_seed(0); n = 400      # a small room without pictures: she knows with .8 what feeds, a caller is right with TRUE; how often is she fed at a call, by herself, by the ear alone, by both?
    for true in (1., .8, 1 / 3, 0.):
        T = Trust(n); got = torch.zeros(60, 3)
        for t in range(60): food = torch.randint(3, (n,), generator=g); wrong = lambda p: torch.where(torch.rand(n, generator=g) < p, food, (food + torch.randint(1, 3, (n,), generator=g)) % 3); mine, said = wrong(.8), wrong(true); lg = torch.zeros(n, 4); lg[T.ix, mine] = 4. * torch.rand(n, generator=g) + 2; lg[:, 3] = -4; like = torch.zeros(n, 3); like[T.ix, said] = .5 + .4 * torch.rand(n, generator=g); a = T.hand(lg, like, torch.ones(n, 3), torch.ones(n)); T.learn(a, torch.where(a == food, .3, 0.)); got[t] = torch.stack([(x == food).float().mean() for x in (a, mine, said)])
        print(f'caller right {true:.2f} | fed at a call: first ten {got[:10, 0].mean():.2f}, last twenty {got[-20:, 0].mean():.2f} | by herself {got[:, 1].mean():.2f} | the called one {got[:, 2].mean():.2f} | trust {T.ear.mean():.2f} base {T.base.mean():.2f}')
