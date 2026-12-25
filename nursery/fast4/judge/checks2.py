"""more checks of slow5, with the infants in it
 5 wiped (all rooms), and room H silent and with swapped words: judge() against the official sit() at one look a second
 6 an infant that closes its eyes at every look but the first of a second, and holds its act: at .5 and .25 it must score as at one look a second (all rooms but N)
 7 how the infants act at first and later looks in room K (why the score falls)
 8 is the standard error honest: spread of the score over eight sets of dice against the standard error given
   python checks2.py [5678]"""
import sys
import slow5 as S
from slow5 import torch, I, Pl, K, A
WHAT = sys.argv[1] if len(sys.argv) > 1 else '5678'
FILES = [f'out/snap/g3b_ADGHKNPR_{b}_u2000.pt' for b in (3101, 3102, 3103, 3109, 3110, 3111)]


@torch.no_grad()
def blinks(p, room, n, seed, opts, pace):
    """as judge(), but between the first looks of two seconds the infant neither looks nor changes its hand; what it then feels is the whole second's change"""
    M = len(p['where']); B = M * n; w = S.ROOMS[room](B, torch.Generator().manual_seed(seed), 0. if room == 'H' else .2); V = lambda x: x.view(M, n, *x.shape[1:]).float(); i = torch.arange(B); st = Pl.fresh(M, n, opts=opts); felt = torch.zeros(B, 17); hits, asks = torch.zeros(B), torch.zeros(B); on, d = torch.ones(B, dtype=torch.bool), torch.full((B,), pace)
    for t in range(64):
        for k in range(int(1 / pace)):
            w.sense(torch.full((B,), t + k * pace, dtype=torch.double), on)
            if k == 0: al = w.alive.float(); look = w.look; wish, _, _, st = Pl.beat(p, V(look), V(w.store), V(w.lamp), V(w.sound), V(felt), st, opts); a = wish.reshape(B, A).argmax(1); sum_ = 0.
            r, e, hit, ask = w.step(a, d, on); sum_ = sum_ + r * pace; hits += hit; asks += ask
        felt = Pl.felt_of(look, e, a, sum_, al); led = st[3].view(B, A, A); q = al > 0; led[i[q], a[q]] = torch.eye(A)[e[q]]
    return hits.view(M, n), asks.view(M, n)


if '5' in WHAT:
    p = Pl.load(FILES)
    for room in 'ADGHKNPR':
        n = 1200 if room == 'G' else 300; hit, ask, _ = S.judge(p, room, n, 6, 3, 1., wipe=True); mine = hit.sum(1) / ask.sum(1); off = Pl.sit(p, room, n, 6, 3, wipe=True, fed=room != 'H'); print(f'5 {room} wiped: largest |mine - sit| over six infants {float((mine - off).abs().max()):.1e}   mine', ' '.join(f'{float(x):.3f}' for x in mine), flush=True)
    for say in ('silent', 'swapped'):
        S.SecH.say = say; hit, ask, _ = S.judge(p, 'H', 300, 6, 3, 1.); S.SecH.say = 'true'; mine = hit.sum(1) / ask.sum(1); off = Pl.sit(p, 'H', 300, 6, 3, say=say); print(f'5 H {say}: largest |mine - sit| over six infants {float((mine - off).abs().max()):.1e}   mine', ' '.join(f'{float(x):.3f}' for x in mine), flush=True)

if '6' in WHAT:
    p = Pl.load(FILES)
    for room in 'ADGHKPR':
        n = 2000 if room == 'G' else 500; h1, a1, _ = S.judge(p, room, n, 7, 3, 1.); out = []
        for pace in (.5, .25): h, a = blinks(p, room, n, 7, 3, pace); out.append(f'{pace}: ' + ' '.join(f'{float(x):.4f}' for x in h.sum(1) / a.sum(1)) + f' ({int((h != h1).sum())} of {h.numel()} lives differ)')
        print(f'6 {room} once a second', ' '.join(f'{float(x):.4f}' for x in h1.sum(1) / a1.sum(1)), '| blinking at', ' | '.join(out), flush=True)

if '7' in WHAT:
    p = Pl.load(FILES)
    for pace in (1., .5, .25):
        n = 500; T = {}
        def spy(w, c, d, on, a, e, r, hit, ask, look, store, felt, el):
            asked = w.probe & on; strange = w.best == K; good = w.v.argmax(1); bad = w.v.argmin(1); first = w.fresh
            for nm, m in (('home pair, first look', asked & ~strange & first), ('new pair, first look', asked & strange & first), ('home pair, later looks', asked & ~strange & ~first), ('new pair, later looks', asked & strange & ~first), ('shown alone (lamp), first look', ~w.probe & on & first), ('shown alone (lamp), later looks', ~w.probe & on & ~first)):
                x = T.setdefault(nm, [0, 0, 0, 0]); lone = (look.abs().sum(2) > 1e-6).long().argmax(1); g_ = lone if 'alone' in nm else good
                x[0] += int((m & (e == g_)).sum()); x[1] += int((m & (e == bad)).sum()) if 'alone' not in nm else 0; x[2] += int((m & (e == K)).sum()); x[3] += int(m.sum())
        S.judge(p, 'K', n, 8, 3, pace, spy=spy); print(f'7 K at {pace} s a look:', ' | '.join(f'{k}: takes the good (or lone) one {x[0] / max(1, x[3]):.2f}, the bad one {x[1] / max(1, x[3]):.2f}, rests {x[2] / max(1, x[3]):.2f}' for k, x in T.items() if x[3]), flush=True)

if '8' in WHAT:
    p = Pl.load(FILES[:3])
    for room, pace in (('A', 1.), ('N', .25), ('N', 'u'), ('G', .5), ('K', 'u')):
        n = 2400 if room == 'G' else 600; Q, E, Md, Me = [], [], [], []
        for seed in range(20, 32):
            hit, ask, w = S.judge(p, room, n, seed, 3, pace); z = [S.share(h, a) for h, a in zip(hit, ask)]; Q.append([x[0] for x in z]); E.append([x[1] for x in z])
            if room == 'N': u = [S.ruler(w, m, n) for m in range(3)]; Md.append([x['middle'] for x in u]); Me.append([x['se'] for x in u])
        f = lambda x: ' '.join(f'{float(y):.4f}' for y in x); print(f'8 {room} {pace}: over 12 sets of dice the score spreads by', f(torch.tensor(Q).std(0)), '| standard error given', f(torch.tensor(E).mean(0)), *((f'|| middle timing error spreads by {f(torch.tensor(Md).std(0))} | given {f(torch.tensor(Me).mean(0))}',) if Md else ()), flush=True)
