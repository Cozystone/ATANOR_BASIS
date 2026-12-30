"""(12-30 09:08: with the home of the missed one: ONCE=2, LATE=1, LURE=p as in load_np.py ; rule wary: heeds a word only when its last touch gave nothing)
What is worth how much in the home with one try and a busy helper (load_np.py HOUSE=life ONCE=1 BUSY=4 SHARE=.25), for heads without a mind (12-30 07:00, speech).  No brain, no learning: rules only, thousands of lives.
   python one_try_rule.py LIVES LOOKS SEED      env ONCE BUSY SHARE as in load_np.py
knows all: goes to what feeds, calls it when covered | rule: goes where it was told, else to what fed it last ; when that gives nothing, to one of the others by lot, then to the last one ; calls the name of what its hand has just slid off | the same deaf, mute | caller by lot: calls one of three names | at random"""
import sys, os, numpy as np; N, T, SEED = [int(x) for x in sys.argv[1:4]]; E = os.environ.get; ONCE, BUSY, SHARE, HAZ, LONG, STAY, BELLY = int(E('ONCE', 1)), int(E('BUSY', 4)), float(E('SHARE', .25)), .125, 60, 64, .05; LATE, LURE = E('LATE', '0') == '1', float(E('LURE', 0)); whole = lambda b: 1 - (1 - b) ** 2; PAY = np.array([.3, 0., -.1])
def live(who):
    rs = np.random.RandomState(SEED); n = N; i = np.arange(n); role = rs.rand(n, 3).argsort(1); store = np.full(n, .5); under = np.zeros((n, 3), bool); left, near, busy = (np.zeros(n, int) for _ in range(3)); tell = np.full(n, -1); pend = np.zeros(n, bool); ate = np.zeros(n, bool); fedby = np.full(n, -1); best = np.full(n, 0); tried = np.zeros((n, 3), bool); b = e = s = 0.; slid = np.full(n, -1); words = np.zeros(n)
    for t in range(T):
        food = role.argmin(1); told = tell if 'deaf' not in who else np.full(n, -1); told = np.where(ate, -1, told) if 'wary' in who else told; fresh = told >= 0; best = np.where(fresh, told, best); tried[fresh] = False
        if who == 'knows all': go = food
        elif who == 'at random': go = rs.randint(0, 4, n)
        else: r = np.where(tried, -1., rs.rand(n, 3)); r[i, best] += np.where(tried[i, best], 0, 9.); go = r.argmax(1); go = np.where(tried.all(1), rs.randint(0, 3, n), go)
        call = np.where(under[i, food], food, -1) if who == 'knows all' else slid if 'mute' not in who else np.full(n, -1); call = np.where((slid >= 0), rs.randint(0, 3, n), -1) if 'lot' in who else call; call = np.full(n, -1) if who == 'at random' else call; words = call >= 0
        act = (call >= 0) & (busy == 0); busy = np.where(act, BUSY, np.maximum(busy - 1, 0)); near = np.where(act, STAY, np.maximum(near - 1, 0)); c = np.maximum(call, 0); lift = act & under[i, c]; under[i[act], c[act]] = False
        g = np.minimum(go, 2); slip = (go < 3) & under[i, g]; met = np.where((go < 3) & ~slip, g, -1); slid = np.where(slip, g, np.where((slid >= 0) & ~lift & ('mute' not in who), slid, -1)); store = np.clip(store + np.where(met >= 0, PAY[role[i, np.maximum(met, 0)]], 0) - BELLY, .2, 1.); fed = met == food; best = np.where(fed, met, best); tried[fed] = False; empt = (met >= 0) & ~fed; tried[i[empt], met[empt]] = True; slid = np.where(fed, -1, slid)
        moved = (rs.rand(n) < HAZ) & (met >= 0); role = np.where(moved[:, None], (role + 1 + rs.randint(0, 2, n)[:, None]) % 3, role); new = role.argmin(1); gl = moved & (rs.rand(n) < SHARE); under = np.where(moved[:, None], gl[:, None] & (np.arange(3)[None] == new[:, None]), under); left = np.where(gl, LONG, left - 1); under &= (left > 0)[:, None]
        if ONCE: miss = (met >= 0) & (met != food) & ~moved & ~under.any(1) & ((met != fedby) | (ONCE < 2)); under |= miss[:, None] & (np.arange(3)[None] == food[:, None]); left = np.where(miss, LONG, left)
        tell = np.where(moved & (near > 0) & ~gl | lift, new, -1); fedby = np.where(met == food, food, fedby); ate = fed
        if LATE: pend = (pend | moved) & (met != new); tell = np.where(moved & ~lift, -1, tell); nowt = pend & (near > 0) & (met >= 0) & ~under[i, new] & (tell < 0) & ~moved; tell = np.where(nowt, new, tell); pend &= ~nowt
        if LURE: lu = fed & ~moved & (near > 0) & (tell < 0) & (rs.rand(n) < LURE); tell = np.where(lu, (food + 1 + rs.randint(0, 2, n)) % 3, tell)
        if t >= T // 3: b += whole(store).mean(); e += fed.mean(); s += words.mean()
    k = T - T // 3; return b / k, e / k, s / k
print(f'one try {ONCE}, busy {BUSY}, under a glass {SHARE:g} | {N} lives, {T} looks, from a third on | wholeness, eats, words a look')
for w in ('knows all', 'rule', 'rule wary', 'rule deaf', 'rule calls by lot', 'rule mute', 'at random'): print(f'  {w:18s} %.3f %.3f %.3f' % live(w))
