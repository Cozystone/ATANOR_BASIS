"""Growth without pushing any link (12-30 03:00, wall 1, lead; standing on na's two findings: a sheet is trusted by the food it foretold in this life; newborn sheets, wires by lot, solve what no grown sheet holds).
The thought: every sheet of the joined memory is a guess about WHICH clues belong together.  Within a life the food decides which guess is believed (na).  Between lives nothing was carried over: every new room begins with the same leaning.  Here the evening writes down, for each sheet, how much it was believed during the day, and the next day begins with that leaning.
    lean <- log((1 - ETA) * what it was + ETA * share of belief in the day just lived)          one number a sheet, 64 numbers in all; no other link changes
Family: the weights of a mixture learnt by EM / empirical Bayes; overhypotheses (Kemp, Perfors, Tenenbaum 2007); representation search by generate and test (Mahmood, Sutton 2013).  Given by us: that the evening does this, ETA, the floor.  Learnt: which guesses to begin with.
   GBX=64 CPU=1 python night/prior/prior.py TAG BRAIN DAYS LIVES ETA DICE KINDS..       each KINDS = one copy's world: names of pairs (SP, SC, ..) lived by lot, joined by +   a world may also be a room letter (c, 7, w ..: the drawn rooms).  MIX: how much of tomorrow's first belief is what the days have taught; the rest stays as at birth, so nothing old costs more than log(1 / (1 - MIX)) to be believed again"""
import sys, os, time, math; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body']; sys.argv = ['x', '-']; sys.path.insert(0, '../na_check')
import torch, plain_5, drawrooms, roomsX, roomO, infant2 as I, roomLot as RL, anymind as Y; J = Y.J; torch.set_num_threads(int(os.environ.get('TH', 6))); OP = 1901858568
TAG, FILE, DAYS, N, ETA, DICE, KINDS = ARG[0], ARG[1], int(ARG[2]), int(ARG[3]), float(ARG[4]), int(ARG[5]), ARG[6:]; M, G = len(KINDS), J.GB; X = G - 16; FLOOR = float(os.environ.get('PIMIN', 1e-3)) / G; f = lambda x: ' '.join('%.2f' % float(v) for v in x)
exec(open('../na_check/newborn.py', encoding='utf-8').read().split('def bank_born')[1].join(['def bank_born', '']).split('p = plain_5.load')[0])      # na's birth of sheets, word for word
p = {k: v.cpu() for k, v in plain_5.load([FILE] * M).items()}; new = bank_born(DICE, X) if X else None
if X:
    for k in ('look', 'near', 'place', 'lamp', 'sound', 'past', 'rest'): p['bank.' + k] = torch.cat([p['bank.' + k], torch.stack([new['bank.' + k]] * M)], 1)
    for k in ('ear', 'pace'): p['bank.' + k] = torch.cat([p['bank.' + k], torch.stack([new['bank.' + k]] * M)], 2)
    lean = p['bank.trust'][:, 1:]; p['bank.trust'] = torch.cat([p['bank.trust'], lean.mean(1, keepdim=True).expand(M, X)], 1); p['bank.mear'] = torch.zeros(M, G); p['bank.mind'] = torch.zeros(M, J.PB, 176)
p = {k: v.to(I.DEV) for k, v in p.items()}; SHARP = float(os.environ.get('SHARP', .3)); p['food'] = torch.tensor([[math.log(SHARP), 0.]] * M, device=I.DEV); PI = p['bank.trust'][:, 1:].softmax(1).clone(); base = PI.clone(); seen = []; _beat = J.beat
def beat(*a, **k): o = _beat(*a, **k); seen.append(o[3][5][..., G:2 * G].float()); return o
J.beat = beat; RULES = {RL.NAME(r): r for r in RL.PAIRS + RL.ONES}; MIX = float(os.environ.get('MIX', 1))
def lean_(pi): p['bank.trust'] = torch.cat([p['bank.trust'][:, :1], ((1 - MIX) * base + MIX * pi).log()], 1)
def one_room(name):      # a lottery pair or a drawn room, every look written down: was it right, was it asked
    W0 = type('q', (RL.Lot,), dict(only=RULES[name])) if name in RULES else I.WORLDS[name]
    class Q(W0):
        def start(s): s.every_look_right, s.pr_ = [], []; super().start(); keep_.append(s)
        def step(s, a): b = s.best.clone(); out = super().step(a); s.every_look_right.append(out[1] == b); return out
    return Q
keep_ = []
@torch.no_grad()
def live(names, sheet, n):      # names: for every copy the rooms its lives are dealt from -> right at every look (T M), share of belief of every sheet (M G)
    al = sorted({x for nm in names for x in nm}); R, B, C_ = torch.zeros(64, M, device=I.DEV), torch.zeros(M, G, device=I.DEV), torch.zeros(M, device=I.DEV)
    for x in al:      # lived only by the copies whose world it is
        keep_.clear(); seen.clear(); k = n // max(len(nm) for nm in names if x in nm); I.WORLDS['~'] = one_room(x); ix = torch.tensor([i for i, nm in enumerate(names) if x in nm], device=I.DEV); pp = {k_: v[ix] for k_, v in p.items()}; Y.lives(pp, [('~', k)], OP, sheet, False, floors=(.2,)); r = torch.stack(keep_[0].every_look_right).float().view(64, len(ix), k).mean(2); Fe = torch.stack(seen)[8:]; b = (-SHARP * Fe + pp['bank.trust'][None, :, None, 1:]).softmax(3).mean((0, 2)); R[:, ix] += r; B[ix] += b; C_[ix] += 1
    return R / C_, B / C_[:, None]
def exam(tag):
    for nm in os.environ.get('ASK', 'SC,SP,SL,SN,CP,CL,CN,PL,PN,S').split(','): r, _ = live([[nm]] * M, 731555, 200); print(f'   {tag:8s} {nm:3s}', '| looks 8-16', f(r[8:16].mean(0)), '| 16-32', f(r[16:32].mean(0)), '| last half', f(r[32:].mean(0)), flush=True)
    c = Y.lives(p, [(k, 60) for k in 'yIL892ADGHKNPRJm'], OP, 515002, True, floors=(.2,)); print(f'   {tag:8s} childhood', f(torch.stack([v[0] for v in c.values()]).mean(0)), flush=True)
print(time.strftime('%F %H:%M:%S'), 'START', ARG, 'sheets', G, 'sharp', SHARP, flush=True); W = [k.split('+') for k in KINDS]; ex = os.environ.get('EXAM', '1') == '1'
if ex: exam('before')
for d in range(1, DAYS + 1):
    r, b = live(W, DICE * 1000 + d, N); PI = ((1 - ETA) * PI + ETA * b).clamp(min=FLOOR); PI /= PI.sum(1, keepdim=True); lean_(PI)
    print(time.strftime('%H:%M:%S'), TAG, 'day', d, '| looks 8-16', f(r[8:16].mean(0)), '| 16-32', f(r[16:32].mean(0)), '| last half', f(r[32:].mean(0)), '| sheets that carry the belief', f((-(PI * PI.log()).sum(1)).exp()), '| the best sheet', f(PI.max(1)[0]), flush=True)
if ex: exam('after')
torch.save(dict(PI=PI, base=base, dice=DICE, arg=ARG), f'night/prior/{TAG}.pt'); print('END', TAG, time.strftime('%H:%M:%S'), flush=True)
