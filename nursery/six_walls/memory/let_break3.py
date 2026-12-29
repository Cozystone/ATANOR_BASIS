"""(12-30 05:57, seat 기억, second name asked for by na) Does letting go (na_check/pair_one, LETNUM) let go in vain?  Her own way of living and counting (door3.py), my rooms, my dice, brains she never used.
   rooms   SC+..+PN  the nine pairs as they are ; slip q: with chance q the hand lands on another of the three than it wished, and what it met is felt ; noise q: with chance q a touch pays the opposite of what it should ; 8: the rule turns by itself after some touches, the hand slips too
   arms    -  nothing let go | own  her form, numbers measured for this very brain (door3.py, measure) | 4286  her form with the one line of the environment (1.33,.23,.836) | met  as own, but what was foretold is asked for the thing that was MET, not for the one that was wished (if slips do harm)
   lives   uncut: three rooms of 64 looks one after another ; long: one room of 192 looks in which nothing changes (all that is let go there is let go in vain)
   CPU=1 GIFTDIR=pair_one PAIRS=1 SHEETS=16 FOOD=1 python let_break.py STRANDS DICE BRAIN.."""
import os, sys; ARG = sys.argv[1:]; os.chdir('WORK/nursery'); sys.dont_write_bytecode = True; sys.argv = ['x', ARG[0], '3', ARG[1], 'child', *ARG[2:]]; SRC = open('../na_check/door3.py', encoding='utf-8').read(); os.environ['TH'] = '2'; SRC = SRC.replace('def writer(p, Fe, Pd, felt, did, late): E = ((J.belief(p, Fe)[..., None] * Pd).sum(2) * felt[..., J.D + J.A:J.D + 2 * J.A]).sum(2, keepdim=True);', 'def writer(p, Fe, Pd, felt, did, late, aw=1.): b_ = J.belief(p, Fe) * aw; E = (b_ * Pd).sum(2, keepdim=True) / b_.sum(2, keepdim=True);'); exec(compile(SRC.split('# 2. the arms')[0].replace("ga, st_ = measure(0), measure(1)", "ga = measure(0); st_ = ga").replace("torch.save({**OWN, 'files': FILES}, f'../na_check/let_{DICE}.pt')", ''), 'door3', 'exec')); import room8n; torch.set_num_threads(2)
p['bank.trust'][:, 0] = math.log(.3); f = lambda x: '%.2f' % float(x); base_let = J.let_go; A_, D_ = J.A, J.D; NINE = [RL.NAME(r) for r in RL.PAIRS]; HOW = {}; MET = [None]
def let(p_, Fe, Pd, felt, did, late):
    return base_let(p_, Fe, Pd, felt, did, late)
def bent(k, slip, noise):      # one of the nine pairs, bent
    class Q(RL.Lot):
        only = RULES[k]
        def eff(s, a): return torch.where((s.r(s.n) < slip) & (a < I.K), s.ri(I.K, s.n), a)
        def gain(s, a, e): dv = super().gain(a, e); return torch.where(s.r(s.n) < noise, -dv, dv)
    return Q
def one_room(k): return bent(k, *HOW['x']) if k in RULES else I.WORLDS[k]
ARMS = ['-', 'own', '4286']; HERS = torch.tensor([0., 0., 1 / 64, 1.33, 1.33, .23, .836, 1., 0.]); al = [(a, b) for b in range(B) for a in ARMS]; q = {k: torch.cat([v[b:b + 1] for _, b in al]) for k, v in p.items()}; NONE = torch.tensor([0., 0., 1e-9, 1.33, 1.33, .23, .836, 1., 0.])
q['pair.let'] = torch.stack([NONE if a == '-' else HERS if a == '4286' else ga(1)[b] for a, b in al]).to(DEV); MET[0] = None; left = []
say('strands', S, 'dice', DICE, '| a share of rooms that change of one in 1e9 stands for nothing let go')
for name, names, how in (('the nine pairs as they are', NINE, (0., 0.)), ('D, the crossed hand', ['D'], (0., 0.)), ('slip .1', NINE, (.1, 0.)), ('slip .3', NINE, (.3, 0.)), ('noise .1', NINE, (0., .1)), ('room 8', ['8'], (0., 0.))):
    HOW['x'] = how; mu, ha = live(q, [False] * len(al), names, DICE, 3); m2, h2 = live(q, [False] * len(al), names, DICE + 1, 1, 192); say(name)
    for i, (a, b) in enumerate(al): c = lambda x, u, v, w=slice(1, None): f(x[w, u:v, i].mean()); print(f'  {SHORT[b]} {a:5s} uncut, had to take one: first room last half {c(mu, 32, 64, 0)} | later rooms 4-8 {c(mu, 4, 8)} 8-16 {c(mu, 8, 16)} 16-32 {c(mu, 16, 32)} last half {c(mu, 32, 64)} by the hand {c(ha, 32, 64)} | long room 32-64 {c(m2, 32, 64, 0)} 64-128 {c(m2, 64, 128, 0)} 128-192 {c(m2, 128, 192, 0)} by the hand {c(h2, 128, 192, 0)}', flush=True)
say('END %.0f s' % (time.time() - t0))
