"""Births by night (12-30, walls 1 and 2, lead), on na's wide memory (../na_check/wide_gift: sheets trusted by the food they foretold in this life; newborn sheets with two or three feet).
Every sheet of the joined memory is a guess about WHICH clues belong together, and it foretells silently at every look, whether it is heard or not: all guesses are tried at once, whatever the child does.  In the evening
  1 the share of belief each sheet had today is written into the leaning it begins with tomorrow      lean = log((1 - MIX) x as at birth + MIX x what the days taught)
  2 the newborn sheets believed least give up their places (BORN of them): half go to sheets thrown anew by lot, half to children of believed ones (a parent a little changed | the feet of two parents together | one foot more or less)
The sixteen grown sheets and every other link stay as they are: nothing is pushed.
Family: weights of a mixture by EM, empirical Bayes; generate and test (Mahmood, Sutton 2013); continual backprop (Dohare 2024) also replaces the least used; neural Darwinism; granule cells born in the dentate gyrus.
Given by us: the feet, the births, how many, the size of a change, MIX, ETA.  Learnt by living: which guesses stay and which are believed first.      A world may begin with a way: lot:SP+SC = the mindless twin, who stays and who has children is drawn by lot instead of by belief; lean:.. only what is believed first; none:.. nothing
   SHEETS=64 CPU=1 python night/prior/births2.py TAG BRAIN DAYS LIVES DICE WORLD..       WORLD: rooms joined by +  (SP SC .. PN: lottery pairs; SPN: three at once; letters: drawn rooms)"""
import sys, os, time, math; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check']; sys.argv = ['x', '-']
import gift, torch, plain_5 as J, anyroom as Y, infant2 as I, roomLot as RL, drawrooms, roomsX, roomO; torch.set_num_threads(int(os.environ.get('TH', 2))); OP, DEV, G, CB = gift.OP, I.DEV, J.GB, J.CB; E_ = lambda k, d: float(os.environ.get(k, d))
TAG, FILE, DAYS, N, DICE, WORLD = ARG[0], ARG[1], int(ARG[2]), int(ARG[3]), int(ARG[4]), [w.split(':')[-1].split('+') for w in ARG[5:]]; HOW_ = [w.split(':')[0] if ':' in w else 'births' for w in ARG[5:]]; M, X = len(WORLD), G - 16; ETA, MIX, BORN, SHARP, SIZE = E_('ETA', .5), E_('MIX', .8), E_('KILL', .5), E_('SHARP', .3), E_('SIZE', .3); f = lambda x: ' '.join('%.2f' % float(v) for v in x)
DEV.startswith('cuda') if isinstance(DEV, str) else None; torch.cuda.is_available() and torch.cuda.set_per_process_memory_fraction(E_('GB', 2.5) / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); p = J.load([FILE] * M); p['bank.trust'][:, 0] = math.log(SHARP); PI = p['bank.trust'][:, 1:].softmax(1); base = PI.clone(); RULES = {RL.NAME(r): r for r in RL.PAIRS + RL.ONES}; seen, keep_ = [], []; _beat = J.beat; q_ = torch.Generator().manual_seed(DICE + 5); age = torch.zeros(M, G); CELLS, SENSE = ('look', 'near', 'place', 'lamp', 'sound', 'past', 'rest', 'look2', 'rest2'), {'look': 0, 'place': 1, 'lamp': 2, 'sound': 3, 'past': 4}
def beat(*a, **k): o = _beat(*a, **k); seen.append(o[3][5][..., G:2 * G].float()); return o
J.beat = beat; lean_ = lambda: p.__setitem__('bank.trust', torch.cat([p['bank.trust'][:, :1], ((1 - MIX) * base + MIX * PI).log()], 1))
def one_room(name):      # a room with every look written down: was the right thing taken
    W0 = type('q', (RL.Lot,), dict(only=RULES[name])) if name in RULES else RL.Lot3 if name == 'SPN' else I.WORLDS[name]
    class Q(W0):
        def start(s): s.every_look_right = []; super().start(); keep_.append(s)
        def step(s, a): b = s.best.clone(); out = super().step(a); s.every_look_right.append(out[1] == b); return out
    return Q
@torch.no_grad()
def live(names, sheet, n):      # n lives of 64 looks for every copy, dealt evenly over its rooms -> right at every look (64 M), share of belief of every sheet (M G)
    R, B, C_ = torch.zeros(64, M, device=DEV), torch.zeros(M, G, device=DEV), torch.zeros(M, device=DEV)
    for x in sorted({x for nm in names for x in nm}):
        keep_.clear(); seen.clear(); k = n // max(len(nm) for nm in names if x in nm); I.WORLDS['~'] = one_room(x); ix = torch.tensor([i for i, nm in enumerate(names) if x in nm], device=DEV); pp = {k_: v[ix] for k_, v in p.items()}; Y.lives(pp, [('~', k)], OP, sheet, False, floors=(.2,)); r = torch.stack(keep_[0].every_look_right).float().view(64, len(ix), k).mean(2); b = (-SHARP * torch.stack(seen)[8:] + pp['bank.trust'][None, :, None, 1:]).softmax(3).mean((0, 2)); R[:, ix] += r; B[ix] += b; C_[ix] += 1
    return R / C_, B / C_[:, None]
def births(day, share):
    n = int(BORN * X); B_ = {k: p['bank.' + k].cpu().clone() for k in CELLS + ('ear', 'pace', 'two')}; rn = lambda *z: torch.randn(*z, generator=q_); ru = lambda: float(torch.rand(1, generator=q_)); sh = share.cpu().clone(); lot_ = torch.tensor([h == 'lot' for h in HOW_]); sh[lot_] = torch.rand(int(lot_.sum()), G, generator=q_)
    for m in range(M):
        if HOW_[m] in ('lean', 'none'): continue
        gone = (16 + sh[m, 16:].argsort()[:n]).tolist(); par = sh[m].clone(); par[torch.tensor(gone)] = 0; par = par / par.sum(); new = J.newborn_sheets(n, DICE * 7919 + day * 131 + m)
        for j, g in enumerate(gone):
            to = slice(g * CB, g * CB + CB)
            if j % 2 == 0:
                for k in CELLS: B_[k][m, to] = new['bank.' + k][j * CB:j * CB + CB]
                for k in ('ear', 'pace'): B_[k][m, :, g] = new['bank.' + k][:, j]
                B_['two'][m, g] = new['bank.two'][j]
            else:
                a, b = torch.multinomial(par, 2, replacement=True, generator=q_).tolist(); how = ru(); size = SIZE * 2 * ru(); fa, fb = slice(a * CB, a * CB + CB), slice(b * CB, b * CB + CB)
                for k in CELLS: x = B_[k][m, fa].clone(); x = x * (size * rn(1, x.shape[1])).exp() if x.dim() == 2 and k != 'near' else x; B_[k][m, to] = x + size * x.abs().mean().clamp(min=.05) * rn(x.shape) * (k != 'near')
                B_['ear'][m, :, g], B_['two'][m, g] = B_['ear'][m, :, a], B_['two'][m, a]; B_['pace'][m, :, g] = B_['pace'][m, :, a] + size * .5 * rn(2)
                if how < .35:      # the feet of two parents together
                    for k, e in SENSE.items():
                        if B_['ear'][m, e, b] > 0 and B_['ear'][m, e, a] <= 0: B_['ear'][m, e, g] = B_['ear'][m, e, b]; B_[k][m, to] = B_[k][m, fb]
                elif how < .65:      # one foot more or less
                    e = int(torch.randint(5, (1,), generator=q_)); B_['ear'][m, e, g] = -B_['ear'][m, e, a]
                elif how < .75: B_['two'][m, g] = 4. if B_['two'][m, a] < 0 else -30.; B_['look2'][m, to] = new['bank.look2'][j * CB:j * CB + CB]
            PI[m, g] = base[m, g]; age[m, g] = 0
        PI[m] /= PI[m].sum(); age[m] += 1
    for k, v in B_.items(): p['bank.' + k] = v.to(DEV)
def exam(tag):
    for nm in os.environ.get('ASK', 'SC,SP,SL,SN,CP,CL,CN,PL,PN,S,SPN').split(','): r, _ = live([[nm]] * M, 731555, 200); print(f'   {tag:8s} {nm:3s}', '| looks 8-16', f(r[8:16].mean(0)), '| 16-32', f(r[16:32].mean(0)), '| last half', f(r[32:].mean(0)), flush=True)
    c = {k: torch.cat([Y.lives({k_: v[m:m + 1] for k_, v in p.items()}, [(k, 150)], OP, 515002, True, floors=(.2,))[k][0] for m in range(M)])[None] for k in 'yIL892ADGHKNPRJm'}; print(f'   {tag:8s} childhood', f(torch.stack([v[0] for v in c.values()]).mean(0)), '| worst rooms of the first copy', ' '.join(f'{k}{float(v[0][0]):.2f}' for k, v in sorted(c.items(), key=lambda z: float(z[1][0][0]))[:4]), flush=True)
print(time.strftime('%F %H:%M:%S'), 'START', ARG, 'sheets', G, 'sharp', SHARP, 'mix', MIX, 'eta', ETA, 'killed', BORN, 'size', SIZE, flush=True); EV = int(E_('EVERY', 4)); ex = E_('EXAM', 1); 
if ex: exam('before')
for d in range(1, DAYS + 1):
    r, b = live(WORLD, DICE * 1000 + d, N); was = PI.clone(); PI = ((1 - ETA) * PI + ETA * b).clamp(min=1e-3 / G); PI /= PI.sum(1, keepdim=True); no_ = torch.tensor([h == 'none' for h in HOW_], device=DEV); PI[no_] = was[no_]
    if d % EV == 0 or d < 4: print(time.strftime('%H:%M:%S'), TAG, 'day', d, '| looks 8-16', f(r[8:16].mean(0)), '| 16-32', f(r[16:32].mean(0)), '| last half', f(r[32:].mean(0)), '| sheets that carry the belief', f((-(PI * PI.log()).sum(1)).exp()), '| belief in the grown', f(PI[:, :16].sum(1)), '| age of the best newborn', f(age.gather(1, 16 + PI[:, 16:].argmax(1, keepdim=True).cpu())[:, 0]), flush=True)
    if d < DAYS and BORN > 0: births(d, PI)
    lean_()
    torch.save(dict(day=d, PI=PI.cpu(), base=base.cpu(), arg=ARG, age=age, bank={k: v.cpu() for k, v in p.items() if k.startswith('bank.')}), f'night/prior/{TAG}.pt')
if ex: exam('after')
print('END', TAG, time.strftime('%H:%M:%S'), flush=True)
