"""Is the kept picture good enough? Infants grown on always-seen (blurred) looks are set, without learning, in worlds where things are seen rarely, with or without keeping. Also: how often is the kept thing at the hand really the one at the hand.      BLINK=.43,.43 BLUR=1,1 HOLD=1 HAND=1 python keptworth.py NAME"""
import sys, torch, given as G
sd = [torch.load(f'out/keep/{f}.pt', weights_only=True, map_location=G.DEV) for f in ('givensplit_117_u120', 'givenswap_118_u120')]; p = {k: torch.stack([s[k] for s in sd]).float() for k in sd[0] if not k.startswith('eye')}
raw, near = G.by_hand, []
def by_hand(look, at, yaw):
    out = raw(look, at, yaw)
    if by_hand.true is not None: near.append(((out[:, 0] * by_hand.true(at, yaw)).sum(1), out[:, 0].abs().sum(1) > 0))
    return out
by_hand.true = None; G.by_hand = by_hand; keep = G.dimmed
def dimmed(look, M, g):      # look here is the true look, by place, when HOLD is on
    if G.HOLD: by_hand.true = lambda at, yaw: raw(look, at, yaw)[:, 0]
    return keep(look, M, g)
G.dimmed = dimmed
for nm, kw in dict(sees={}, shut=dict(shut=True)).items():
    near.clear(); Z = G.live(p, 512, None, 880000, **kw); c = G.live.count.sum(1); s = ''
    if near and nm == 'sees':
        T = torch.stack([a for a, _ in near]).cpu(); S = torch.stack([b for _, b in near]).cpu(); s = ' | thing at the hand: told .. of beats, and the right one (likeness > .5) .. of those: ' + ' '.join(f'{S[a:b].float().mean():.2f}/{((T[a:b] > .5) & S[a:b]).float().sum() / S[a:b].float().sum():.2f}' for a, b in ((0, 5), (5, 20), (20, len(T))))
    print(sys.argv[1], nm, 'food', [round(float(x) / 512, 1) for x in c[:, 0]], 'right', [round(float(c[m, 0] / c[m].sum()), 2) for m in range(2)], 'alive', [round(float(x), 2) for x in G.live.alive.mean(1)], s, flush=True)
