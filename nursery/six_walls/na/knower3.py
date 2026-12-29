"""How right one can be in a room of three clues within sixty-four looks (12-30 07:50, seat na), by what one touched oneself.  No brain in it.
   form    he knows which three count and how they go together, and weighs what is left to this life (6 tables; with stairs 108)
   cells   he knows which three count, no more: a table of 27 cells (18 with the lamp), filled by touching      -> the lead's first question
   finds   he does not know which: he weighs every company of three, two and one of this form                  -> the lead's second question
   two     the best table of two of the three clues (nine cells, filled by touching)      one: of one clue
   CPU=1 .. ROOMFILES=.. python ../na_check/knower3.py [LIVES]   (from nursery) -> na_check/knower.json (letter: cells), aloud only the rooms of practice"""
import sys, os, json, itertools; N = int(sys.argv[1]) if len(sys.argv) > 1 else 1500; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check']; sys.argv = ['x', '-']
import torch, infant2 as I, roomLot as RL, three_clues as TC; torch.set_grad_enabled(False); torch.set_num_threads(3); DEV = I.DEV; P3 = RL.PERM3; ALL3 = [tuple(I.WORLDS[k].three) for k in {**TC.PRACTICE3, **TC.CLOSED3}]
def rules(three, soft):      # every rule of this form on these three clues: a function of the cue (n 3 6) -> n rules 3
    a, b, c = three
    if not soft: return lambda q: torch.stack([q[..., a] == P3[j][(q[..., b] + q[..., c]) % 3] for j in range(6)], 1)
    H = torch.tensor(list(itertools.product(range(3), range(2 if b == RL.L_ else 3), range(2 if c == RL.L_ else 3), (1, 2), (1, 2))), device=DEV); return lambda q: TC.good(q, three, *(H[:, j][None] for j in range(5)))
def fewer():      # rules of two and of one
    out = []
    for (a, b) in RL.ALL: out += [lambda q, a=a, b=b, j=j: q[..., a] == P3[j][q[..., b]] for j in range(6)]
    for (a, _) in RL.ONES: out += [lambda q, a=a, j=j: q[..., a] == j for j in range(3)]
    return lambda q: torch.stack([f(q) for f in out], 1)
def price(k, how, n, seed=880000):
    w = I.WORLDS[k](n, torch.Generator(device=DEV).manual_seed(seed + ord(k)), True); w.floor = .2; i = torch.arange(n, device=DEV); three = tuple(w.three); soft = isinstance(w, TC.Stairs); ok = on = 0; by = []
    if how in ('form', 'finds'): R = [rules(three, soft)] if how == 'form' else [rules(t, soft) for t in ALL3] + [fewer()]; L = None
    else: sets = [three] if how == 'cells' else list(itertools.combinations(three, 2)) if how == 'two' else [(c,) for c in three]; T = torch.zeros(len(sets), n, 27, 2, device=DEV); say_ = torch.zeros(len(sets), n, 64, device=DEV); on_ = torch.zeros(n, 64, device=DEV)
    if how in ('two', 'one'):      # each such mind lives its own life; the best one counts
        return max((price_table(k, s_, n, seed) for s_ in sets), key=lambda x: x[0])
    if how == 'cells': return price_table(k, three, n, seed)
    for t in range(64):
        w.sense(); G = torch.cat([r(w.cue) for r in R], 1).float(); L = torch.zeros(n, G.shape[1], device=DEV) if L is None else L; a = ((L.softmax(1)[:, :, None] * G).sum(1) + 1e-3 * w.r(n, 3)).argmax(1); best = w.best.clone(); *_, pr, _ = w.step(a); u = pr.float() * (best < 3).float(); z = (best < 3).float(); r = (a == best).float(); ok, on = ok + (r * u).sum(), on + u.sum(); by.append(float((r * z).sum() / z.sum().clamp(min=1))); L += torch.where((G[i, :, a] > 0) == (a == best)[:, None], 0., -9.)
    return float(ok / on), sum(by[:8]) / 8, sum(by[8:32]) / 24, sum(by[32:]) / 32
def price_table(k, clues, n, seed):
    w = I.WORLDS[k](n, torch.Generator(device=DEV).manual_seed(seed + ord(k)), True); w.floor = .2; i = torch.arange(n, device=DEV); T = torch.zeros(n, 27, 2, device=DEV); ok = on = 0; by = []
    for t in range(64):
        w.sense(); c = sum(w.cue[..., q] * 3 ** j for j, q in enumerate(clues)); g = T[i[:, None], c]; p = (g[..., 0] + 1 / 3) / (g.sum(2) + 1); a = (p + 1e-3 * w.r(n, 3)).argmax(1); best = w.best.clone(); *_, pr, _ = w.step(a); u = pr.float() * (best < 3).float(); z = (best < 3).float(); r = (a == best).float(); ok, on = ok + (r * u).sum(), on + u.sum(); by.append(float((r * z).sum() / z.sum().clamp(min=1))); T[i, c[i, a], (a != best).long()] += 1
    return float(ok / on), sum(by[:8]) / 8, sum(by[8:32]) / 24, sum(by[32:]) / 32
here = os.path.dirname(os.path.abspath(__file__)); out = dict(k=.93, p=.84, r=1., w=.86, z=.91); s4 = lambda x: '%.2f (%.2f %.2f %.2f)' % x      # the lead's own, 12-30 07:21
print('right in the looks the exam asks about, the last thirty-two (in brackets, whether asked or not: the first eight looks, 9-32, 33-64)', flush=True)
for d in (TC.PRACTICE3, TC.SOFT3):
    for k, nm in d.items(): print(k, nm, '| ' + ' | '.join(f'{h} {s4(price(k, h, N if h != "finds" else min(N, 400)))}' for h in ('form', 'cells', 'finds', 'two', 'one')), flush=True)
for d in (TC.PRACTICE3, TC.CLOSED3, TC.SOFT3, TC.SHUT3):
    for k in d: out[k] = round(price(k, 'cells', N)[0], 3)
json.dump(out, open(f'{here}/knower.json', 'w', encoding='utf-8'), ensure_ascii=False); print('kept', len(out))
