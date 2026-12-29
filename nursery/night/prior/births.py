"""Births by night (12-30 03:15, wall 1 + 2, lead): prior.py, and every evening the newborn sheets that were believed least give up their place: half of the places go to sheets thrown anew by lot, half to children of the sheets believed most (a little changed, or the ears of one with the ears of another).  The sixteen grown sheets are never touched.  Every sheet foretells silently at every look, so all of them are tried at once, whatever the child does.
Family: generate and test (Mahmood, Sutton 2013), neural Darwinism (Edelman), birth of granule cells in the dentate gyrus; continual backprop (Dohare 2024) replaces the least used in the same way.  Given by us: the births, how many, the size of the change.  Learnt: which sheets stay
   BORN=.5 share of the newborn places given up each evening; CHANGE=.3"""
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
        def start(s): s.ok_, s.pr_ = [], []; super().start(); keep_.append(s)
        def step(s, a): b = s.best.clone(); out = super().step(a); s.ok_.append(out[1] == b); return out
    return Q
keep_ = []
@torch.no_grad()
def live(names, sheet, n):      # names: for every copy the rooms its lives are dealt from -> right at every look (T M), share of belief of every sheet (M G)
    al = sorted({x for nm in names for x in nm}); R, B, C_ = torch.zeros(64, M, device=I.DEV), torch.zeros(M, G, device=I.DEV), torch.zeros(M, device=I.DEV)
    for x in al:      # lived only by the copies whose world it is
        keep_.clear(); seen.clear(); k = n // max(len(nm) for nm in names if x in nm); I.WORLDS['~'] = one_room(x); ix = torch.tensor([i for i, nm in enumerate(names) if x in nm], device=I.DEV); pp = {k_: v[ix] for k_, v in p.items()}; Y.lives(pp, [('~', k)], OP, sheet, False, floors=(.2,)); r = torch.stack(keep_[0].ok_).float().view(64, len(ix), k).mean(2); Fe = torch.stack(seen)[8:]; b = (-SHARP * Fe + pp['bank.trust'][None, :, None, 1:]).softmax(3).mean((0, 2)); R[:, ix] += r; B[ix] += b; C_[ix] += 1
    return R / C_, B / C_[:, None]
def exam(tag):
    for nm in os.environ.get('ASK', 'SC,SP,SL,SN,CP,CL,CN,PL,PN,S').split(','): r, _ = live([[nm]] * M, 731555, 200); print(f'   {tag:8s} {nm:3s}', '| looks 8-16', f(r[8:16].mean(0)), '| 16-32', f(r[16:32].mean(0)), '| last half', f(r[32:].mean(0)), flush=True)
    c = Y.lives(p, [(k, 60) for k in 'yIL892ADGHKNPRJm'], OP, 515002, True, floors=(.2,)); print(f'   {tag:8s} childhood', f(torch.stack([v[0] for v in c.values()]).mean(0)), flush=True)
BORN, CHANGE = float(os.environ.get('BORN', .5)), float(os.environ.get('CHANGE', .3)); KEYS = ('look', 'near', 'place', 'lamp', 'sound', 'past', 'rest'); q_ = torch.Generator().manual_seed(DICE + 5); age = torch.zeros(M, G); luck = torch.zeros(M, G)
def births(day, share):      # share: how much each sheet was believed today (M G)
    n = int(BORN * X); C12 = 12; B_ = {k: p['bank.' + k].cpu().clone() for k in KEYS + ('ear', 'pace')}; rn = lambda *z: torch.randn(*z, generator=q_); ru = lambda: float(torch.rand(1, generator=q_)); sh = share.cpu()
    for m in range(M):
        val = sh[m]; young = val[16:]; gone = (16 + young.argsort()[:n]).tolist(); par = val.clone(); par[torch.tensor(gone)] = 0; par = par / par.sum(); fresh = bank_born(DICE * 7919 + day * 131 + m, n)
        for j, g in enumerate(gone):
            sl = slice(g * C12, g * C12 + C12)
            if j % 2 == 0:      # by lot, as at birth
                for k in KEYS: B_[k][m, sl] = fresh['bank.' + k][j * C12:j * C12 + C12]
                for k in ('ear', 'pace'): B_[k][m, :, g] = fresh['bank.' + k][:, j]
            else:      # a child of two believed ones: every sense from the one or the other, a little changed
                a, b = torch.multinomial(par, 2, replacement=True, generator=q_).tolist(); size = CHANGE * ru() * 2
                for k in KEYS:
                    w = a if ru() < .7 else b; x = B_[k][m, w * C12:w * C12 + C12].clone(); B_[k][m, sl] = x + size * x.abs().mean().clamp(min=.1) * rn(x.shape)
                    if k in ('look', 'place', 'lamp', 'sound', 'past'): ee = ('look', 'place', 'lamp', 'sound', 'past').index(k); B_['ear'][m, ee, g] = B_['ear'][m, ee, w] + size * 2 * float(rn(1)) if ru() > .1 else -B_['ear'][m, ee, w]
                B_['pace'][m, :, g] = B_['pace'][m, :, a] + size * rn(2) * .5
            PI[m, g] = base[m, g]; age[m, g] = 0
        PI[m] /= PI[m].sum(); age[m] += 1
    for k, v in B_.items(): p['bank.' + k] = v.to(I.DEV)
print(time.strftime('%F %H:%M:%S'), 'START', ARG, 'sheets', G, 'sharp', SHARP, 'mix', MIX, 'born', BORN, 'change', CHANGE, flush=True); W = [k.split('+') for k in KINDS]; ex = os.environ.get('EXAM', '1') == '1'; EV = int(os.environ.get('EVERY', 5))
if ex: exam('before')
for d in range(1, DAYS + 1):
    r, b = live(W, DICE * 1000 + d, N); PI = ((1 - ETA) * PI + ETA * b).clamp(min=FLOOR); PI /= PI.sum(1, keepdim=True)
    if d % EV == 0 or d < 3: print(time.strftime('%H:%M:%S'), TAG, 'day', d, '| looks 8-16', f(r[8:16].mean(0)), '| 16-32', f(r[16:32].mean(0)), '| last half', f(r[32:].mean(0)), '| sheets that carry the belief', f((-(PI * PI.log()).sum(1)).exp()), '| the best sheet', f(PI.max(1)[0]), '| belief in the grown', f(PI[:, :16].sum(1)), '| age of the best newborn', f(age.gather(1, 16 + PI[:, 16:].argmax(1, keepdim=True).cpu())[:, 0]), flush=True)
    if d < DAYS and BORN > 0: births(d, PI)
    lean_(PI)
if ex: exam('after')
torch.save(dict(PI=PI, base=base, dice=DICE, arg=ARG, bank={k: v.cpu() for k, v in p.items() if k.startswith('bank.')}), f'night/prior/{TAG}.pt'); print('END', TAG, time.strftime('%H:%M:%S'), flush=True)
