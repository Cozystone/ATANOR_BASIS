"""makes kinds_life10.py out of kinds_life9.py: A HOME WHERE KNOWING THE KIND FEEDS HER (the lead, 12-30 11:01: first the ceiling, then her share of it).
env: VMIN VMAX looks a view stays (then all is dressed anew) ; HAZ the food moves at a meal ; HURT what a wrong touch takes from the belly, and it is felt as a bad taste ; TOLD how often a move is told by the lamp.   way `true`: the perfect eye (only the half that is the kind), never moved by the law: the ceiling."""
s = open('kinds_life9.py', encoding='utf-8').read()
def one(a, b):
    global s; assert s.count(a) == 1, (s.count(a), a[:90]); s = s.replace(a, b)
one("KT, HAZ, TALK, FOOD, BELLY, VMIN, VMAX, WS = 6, .25, float(E('TALK', 0)), .3, .05, 2, 6, .8", "KT, HAZ, TALK, FOOD, BELLY, VMIN, VMAX, WS = 6, float(E('HAZ', .25)), float(E('TALK', 0)), .3, .05, int(E('VMIN', 2)), int(E('VMAX', 6)), .8; HURT, TOLD = float(E('HURT', 0)), float(E('TOLD', 1))")
one("WORTH = has('worth');", "WORTH = has('worth'); TRUE_ = has('true');")
one("    if t and t % T1 == 0 and t < T: old = dict(", "    if TRUE_.any() and t % T1 == 1 or t == 0: si_ = same(shape_is.astype(float)); half_ = np.concatenate([np.repeat(1 - si_[:, None], 4, 1), np.repeat(si_[:, None], 4, 1)], 1); B['L'] = np.where(TRUE_[:, None, None], 2 ** .5 * half_[:, :, None] * np.eye(8)[None] @ np.linalg.inv(same(TURN)), B['L'])\n    if t and t % T1 == 0 and t < T: old = dict(")
one("store = np.clip(store + dv - BELLY, .2, 1.)", "wr_ = (a < 3) & ~fed; store = np.clip(store + dv - BELLY - HURT * wr_, .2, 1.)")
one("fl = np.concatenate([E4[a], E4[a], dv[:, None] * 10], 1).astype(f32); pt", "fl = np.concatenate([E4[a], E4[a], (dv - HURT * wr_)[:, None] * 10], 1).astype(f32); pt")
one("tell = np.where(moved, food, -1); w_on |= moved", "tell = np.where(moved & (same(rs.rand(N)) < TOLD), food, -1); w_on |= moved")
s = s.replace('mouth/klife9_', 'mouth/klife10_'); one("turns at every {SWAPS} homes |", "turns at every {SWAPS} homes, a view stays {VMIN} to {VMAX} looks, food moves {HAZ:g}, a wrong touch takes {HURT:g}, a move is told {TOLD:g} |")
open('kinds_life10.py', 'w', encoding='utf-8').write(s)
