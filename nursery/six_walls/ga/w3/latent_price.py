"""latent_price.py (ga, 12-30 09:45, the lead 09:28): A HOUSE IN WHICH WHAT SHE FOUND OUT WHEN FULL FEEDS HER WHEN HUNGRY: what is finding out worth there?   Hands without a brain ; belly as in her rooms (food +.3, nothing 0, the third -.1, floor .2, whole = 1 - (1 - s)^2).  Nothing is rewarded but the belly.
   HOUSE A: her own home, only she moves often.  Three things, each with a name she hears when she touches it.  Food moves at one touch in 1/HAZ to one of the other two ; with chance SHARE it then stands under a glass till its name is called (or LONG looks).  Whoever has never touched that thing does not know its name.  After H looks a new house: other things, other names
     rest   hungry (belly < .75): to where it last fed, then the others ; full: rests                       know   the same, but when full it touches what it has not touched yet, once
     seek   never waits to be hungry (belly < .95) and tries everything that is open while the food is shut away (the third hand of the lead)             true   knows all names from the first look (the ceiling)
   HOUSE B: mealtimes.  Food moves by itself (chance E a look) ; it feeds only in O looks of every S ; a touch between meals tells what lies there and gives nothing
     rest   touches only at mealtimes ; know   between meals goes and looks where the food is (every G looks) ; seek   touches whenever its belly is below .95, mealtime or not ; true
   python latent_price.py"""
import numpy as np, itertools; PAY = np.array([.3, 0., -.1]); whole = lambda s: 1 - (1 - s) ** 2
def A(hand, H=200, share=.25, haz=.125, long=60, busy=4, belly=.05, T=2000, N=600, seed=0):
    rs = np.random.RandomState(seed); i = np.arange(N); s = np.full(N, .8); W = np.zeros(N); un_ = 0; ncov = 0
    def new(): return np.stack([rs.permutation(3) for _ in range(N)]), np.zeros((N, 3), bool), np.zeros((N, 3), bool), np.full(N, -1), np.zeros(N, int), np.zeros(N, int)
    for t in range(T):
        if t % H == 0: role, known, tried, last, left, bz = new(); known |= hand == 'true'; stuck = np.full(N, -1)
        food = role.argmin(1); cov = left > 0; line = .95 if hand == 'seek' else .75; need = s < line
        r = rs.rand(N, 3) + 9 * tried; aim = np.where((last >= 0) & ~tried[i, np.maximum(last, 0)], last, r.argmin(1))
        call = need & (stuck >= 0) & (bz == 0) & known[i, np.maximum(stuck, 0)]; aim = np.where(call, stuck, aim); wait = (stuck >= 0) & ~call & (tried.sum(1) >= (3 if hand == 'seek' else 0)); act = need & ~(wait & (rs.rand(N) < .8))
        if hand == 'know': ex = ~need & ~known.all(1); cand = (rs.rand(N, 3) + 9 * known).argmin(1); aim = np.where(ex, cand, aim); act = act | ex
        came = call & (stuck == food); left = np.where(came, 0, left); bz = np.where(call, busy, np.maximum(bz - 1, 0)); isc = (left > 0) & (aim == food)
        met = act & ~isc; slid = act & isc; dv = np.where(met, PAY[role[i, aim]], 0.); s = np.clip(s + dv - belly, .2, 1); known[i[met], aim[met]] = True; fed = met & (aim == food); miss = met & ~fed
        last = np.where(fed, food, last); tried[fed] = False; tried[i[miss & need], aim[miss & need]] = True; tried[i[slid], aim[slid]] = True; stuck = np.where(slid, aim, np.where(fed, -1, stuck)); al = tried.all(1); tried[al] = False
        mv = fed & (rs.rand(N) < haz); k = 1 + rs.randint(0, 2, N); f2 = (food + k) % 3; g = i[mv]; role[g] = np.stack([rs.permutation(3) for _ in range(len(g))]) if len(g) else role[g]
        for x in g:      # the food goes to f2, the other two by lot
            o_ = [q for q in range(3) if q != f2[x]]; rs.shuffle(o_); role[x, f2[x]], role[x, o_[0]], role[x, o_[1]] = 0, 1, 2
        sh = mv & (rs.rand(N) < share); ncov += sh.sum(); un_ += (sh & ~known[i, f2]).sum(); left = np.where(sh, long, np.maximum(left - 1, 0))
        if t >= H: W += whole(s)
    return W.mean() / (T - H), un_ / max(ncov, 1)
def B(hand, S=30, O=3, E=.05, G=6, belly=.03, T=3000, N=400, seed=0):
    rs = np.random.RandomState(seed); i = np.arange(N); s = np.full(N, .8); W = 0; food = rs.randint(0, 3, N); last = food.copy(); tried = np.zeros((N, 3), bool); since = np.zeros(N); look = np.zeros(N, bool)
    for t in range(T):
        mv = rs.rand(N) < E; food = np.where(mv, (food + 1 + rs.randint(0, 2, N)) % 3, food); op = t % S >= S - O; r = rs.rand(N, 3) + 9 * tried; aim = np.where(~tried[i, last], last, r.argmin(1))
        look = look | (since >= G); act = np.full(N, op) & (s < .95) if hand in ('rest', 'true') else (np.full(N, op) & (s < .95)) | look if hand == 'know' else s < .95
        if hand == 'true': aim = food
        hit = act & (aim == food); miss = act & (aim != food); s = np.clip(s + np.where(hit & op, .3, 0.) - belly, .2, 1); last = np.where(hit, food, last); tried[hit] = False; tried[i[miss], aim[miss]] = True; tried[tried.all(1)] = False; since = np.where(hit, 0, since + 1); look = look & ~hit
        if t >= S: W += whole(s).mean()
    return W / (T - S)
if __name__ == '__main__':
    print('HOUSE A, her own home, moving often (whole ; in brackets: how often the food was shut away under a name never heard)')
    for H, sh, lg in itertools.product((60, 120, 240), (.25, .5, 1.), (60, 30)): q = {h: A(h, H, sh, long=lg) for h in ('rest', 'seek', 'know', 'true')}; print(f'  a house lasts {H:3d}, glass at {sh:4.2f} of the moves, {lg} looks | ' + ' | '.join(f'{h} {a:.3f} ({b:.2f})' for h, (a, b) in q.items()) + f" | know less rest {q['know'][0] - q['rest'][0]:+.3f}, less seek {q['know'][0] - q['seek'][0]:+.3f}", flush=True)
    print('HOUSE B, mealtimes')
    for S, O, E, b in ((30, 3, .05, .03), (30, 2, .05, .02), (30, 3, .01, .03), (60, 3, .05, .015), (20, 2, .05, .03)): q = {h: B(h, S, O, E, belly=b) for h in ('rest', 'seek', 'know', 'true')}; print(f'  every {S} looks {O} of food, it moves {E} a look, belly {b} | ' + ' | '.join(f'{h} {a:.3f}' for h, a in q.items()) + f" | know less rest {q['know'] - q['rest']:+.3f}, less seek {q['know'] - q['seek']:+.3f}", flush=True)
