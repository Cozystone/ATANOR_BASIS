"""Handing yesterday's belief on, with the old self kept whole and the board of pairs beside it (12-30, seat na, asked for by the lead).  No wire is changed: only how much every voice (each grown sheet, each patch, the old self as one voice) is believed at the FIRST look of a visit is taken from the days before:  lean = log((1 - MIX) x as at birth + MIX x what the days taught)
   GIFTDIR=pair_gift PAIRS=1 SHEETS=16 python hand.py DAYS LIVES DICE SAVE WAY:ROOMS,.. BRAIN..       WAY: hand | shuf (the same beliefs dealt to other voices by lot) | none      ROOMS joined by +  (child = the sixteen of childhood)
   STRANDS=30: one uncut life: every copy lives so many lives that never stop, its belly, quick memory, beliefs and thoughts going on from visit to visit and from day to day; WAY~H: only its thoughts (the core) are emptied at every doorway
   exam on new lives: nine pairs early and late (by the hand | if it had to take one), childhood, rooms never lived"""
import sys, os, math, time; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check']; sys.argv = ['x', '-']
import gift, torch, plain_5 as J, anyroom as Y, infant2 as I, roomLot as RL, drawrooms, roomsX, roomO; torch.set_num_threads(int(os.environ.get('TH', 6))); E_ = lambda k, d: float(os.environ.get(k, d)); OP, DEV, GB, GV, G1 = gift.OP, I.DEV, J.GB, J.GV, J.G1; CHILD = 'yIL892ADGHKNPRJm'; NEVER = os.environ.get('NEVER', 'c7wrkpoighdt'); assert J.WHOLE
if torch.device(DEV).type == 'cuda': torch.cuda.set_per_process_memory_fraction(E_('GBMEM', 2.8) / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
DAYS, N, DICE, SAVE = int(ARG[0]), int(ARG[1]), int(ARG[2]), ARG[3]; ARMS = [(a.split(':')[0], list(CHILD) if a.split(':')[1] == 'child' else a.split(':')[1].split('+')) for a in ARG[4].split(',')]; FILES = ARG[5:]; ALLARM = [(w, r, f) for f in FILES for w, r in ARMS]; M = len(ALLARM); ETA, MIX = E_('ETA', .5), E_('MIX', .8); p = J.load([f for _, _, f in ALLARM]); SH = p['bank.trust'][:, 0].exp(); PT = 'pair.trust' in p; g_ = torch.Generator().manual_seed(DICE + 77)
def voices(): x = torch.cat([p['bank.trust'][:, 1:], p['pair.trust']], 1) if PT else p['bank.trust'][:, 1:]; return torch.cat([x, x.logsumexp(1, keepdim=True) + p['bank.old'][:, 1:]], 1)      # how much each voice is believed before anything is felt
base = voices().softmax(1); PI = base.clone(); RULES = {RL.NAME(r): r for r in RL.PAIRS + RL.ONES}; seen, take, keep_ = [], [], []; _beat = J.beat; STR = int(E_('STRANDS', 0)); HOLLOW = torch.tensor(['~H' in w for w, _, _ in ALLARM], device=DEV); ALLARM = [(w.split('~')[0], r, f) for w, r, f in ALLARM]; NAME_ = [w + ('~H' if h else '') for (w, _, _), h in zip(ALLARM, HOLLOW.tolist())]
def beat(*a, **k): o = _beat(*a, **k); seen.append(o[3][5][..., GB:GB + G1].float()); take.append(o[0][..., :3].argmax(-1)); return o
J.beat = beat
def lean(Q): L = ((1 - MIX) * base + MIX * Q).log(); p['bank.trust'] = torch.cat([p['bank.trust'][:, :1], L[:, :GB]], 1); p['bank.old'] = torch.cat([p['bank.old'][:, :1], L[:, GV:] - L[:, :GV].logsumexp(1, keepdim=True)], 1); p.update({'pair.trust': L[:, GB:GV]} if PT else {}); assert float((voices().softmax(1) - L.softmax(1)).abs().max()) < 1e-5
def one_room(name):
    W0 = type('q', (RL.Lot,), dict(only=RULES[name])) if name in RULES else RL.Lot3 if name == 'SPN' else I.WORLDS[name]
    class Q(W0):
        def start(s): s.hits, s.b_ = [], []; super().start(); keep_.append(s)
        def step(s, a): b = s.best.clone(); out = super().step(a); s.hits.append(out[1] == b); s.b_.append(b); return out
    return Q
@torch.no_grad()
def live(names, sheet, n, hid=False):      # names: the rooms of every copy -> right by the hand and if it had to take one, at every look (64 M), share of belief of every voice (M G1)
    R, T, B, C = torch.zeros(64, M, device=DEV), torch.zeros(64, M, device=DEV), torch.zeros(M, G1, device=DEV), torch.zeros(M, device=DEV); L = voices()
    for x in sorted({x for nm in names for x in nm}):
        keep_.clear(); seen.clear(); take.clear(); ix = torch.tensor([i for i, nm in enumerate(names) if x in nm], device=DEV); k = max(1, n // max(len(names[i]) for i in ix.tolist())); I.WORLDS['~'] = one_room(x); Y.lives({k_: v[ix] for k_, v in p.items()}, [('~', k)], OP, sheet, hid, floors=(.2,)); w = keep_[0]; R[:, ix] += torch.stack(w.hits).float().view(64, len(ix), k).mean(2); T[:, ix] += (torch.stack(take).view(64, len(ix), k) == torch.stack(w.b_).view(64, len(ix), k)).float().mean(2); B[ix] += (-SH[ix][None, :, None, None] * torch.stack(seen)[8:] + L[ix][None, :, None]).softmax(3).mean((0, 2)); C[ix] += 1
    return R / C, T / C, B / C[:, None]
LIFE = {}
@torch.no_grad()
def go_on(day, n):      # n visits a copy, STR lives side by side, nothing ever made blank but the thoughts of the ~H at a doorway
    if not LIFE: LIFE.update(st=J.fresh(M, STR, opts=OP), store=torch.full((M * STR,), .5, device=DEV), felt=torch.zeros(M * STR, 17, device=DEV), g=torch.Generator(device=DEV).manual_seed(DICE * 17 + 3), rg=torch.Generator().manual_seed(DICE + 11), zero=J.fresh(M, STR, opts=OP)[0])
    st, store, felt, g, rg = (LIFE[k] for k in ('st', 'store', 'felt', 'g', 'rg')); Q = M * STR; V = lambda x: x.view(M, STR, *x.shape[1:]); R, T, B = torch.zeros(64, M, device=DEV), torch.zeros(64, M, device=DEV), torch.zeros(M, G1, device=DEV); L, vis = voices(), n // STR
    for v in range(vis):
        c = torch.randint(10 ** 6, (STR,), generator=rg).tolist(); ks = [r[c[s] % len(r)] for _, r, _ in ALLARM for s in range(STR)]; ws = []; seen.clear(); take.clear(); bs = []; st = (torch.where(HOLLOW.view(-1, *[1] * (st[0].dim() - 1)), LIFE['zero'], st[0]),) + tuple(st[1:])
        for k in sorted(set(ks)): ix = torch.tensor([i for i, x in enumerate(ks) if x == k], device=DEV); I.WORLDS['~'] = None; w = one_room(k)(len(ix), g, False); w.floor = .2; w.harm = 1.; w.room = k; w.wide = 1; w.store = store[ix].clone(); ws.append((ix, w))
        for t in range(64):
            x = {q: torch.zeros(Q, *s, device=DEV) for q, s in (('look', (I.K, I.D)), ('sound', (8,)), ('lamp', ()), ('store', ()), ('alive', ()))}
            for ix, w in ws:
                w.sense()
                for q in x:
                    if torch.is_tensor(getattr(w, q)): x[q][ix] = getattr(w, q).float()
            lg, _, _, st = J.beat(p, V(x['look']), V(x['store']), V(x['lamp']), V(x['sound']), V(felt), st, OP); a = lg.reshape(Q, I.A).argmax(1); r_, s_, e_, b_, h_ = torch.zeros(Q, device=DEV), torch.zeros(Q, device=DEV), torch.zeros(Q, dtype=torch.long, device=DEV), torch.zeros(Q, dtype=torch.long, device=DEV), torch.zeros(Q, device=DEV)
            for ix, w in ws: b_[ix] = w.best.clone(); r, e, *_ = w.step(a[ix]); r_[ix] = r.float(); e_[ix] = e; s_[ix] = (w.savour if hasattr(w, 'savour') else r).float(); h_[ix] = (e == b_[ix]).float()
            felt = J.felt_of(x['look'], e_, a, s_ if OP & J.TASTE else r_, x['alive']); R[t] += V(h_).mean(1) / vis; bs.append(b_)
        for ix, w in ws: store[ix] = w.store.float()
        T += (torch.stack(take).view(64, M, STR) == torch.stack(bs).view(64, M, STR)).float().mean(2) / vis; B += (-SH[None, :, None, None] * torch.stack(seen)[8:] + L[None, :, None]).softmax(3).mean((0, 2)) / vis
    LIFE.update(st=st, store=store, felt=felt); return R, T, B
def f(x): return ' '.join('%.2f' % float(v) for v in x)
NM = [str(i) for i in range(GB)] + getattr(J, 'PAT', []) + ['old']
def exam(tag, n=int(E_('EXN', 60))):
    q = [live([[k]] * M, 731555, n, True) for k in ('SC', 'SP', 'SL', 'SN', 'CP', 'CL', 'CN', 'PL', 'PN')]; r, t = (torch.stack([x[j] for x in q]).mean(0) for j in (0, 1)); print(f'  {tag:7s} nine pairs, if it had to take one | looks 4-8 {f(t[4:8].mean(0))} | 8-16 {f(t[8:16].mean(0))} | 16-32 {f(t[16:32].mean(0))} | last half {f(t[32:].mean(0))} || by the hand 8-16 {f(r[8:16].mean(0))} | last half {f(r[32:].mean(0))}', flush=True); seen.clear(); take.clear(); out = {'pairs': t.cpu(), 'hand': r.cpu()}
    for nm, ks, sd in (('childhood', CHILD, 515002), ('never lived', NEVER, 515003)):
        for k in ks: out[k] = Y.lives(p, [(k, n)], OP, sd, True, floors=(.2,))[k][0].cpu(); seen.clear(); take.clear()
        print(f'  {tag:7s} {nm}', f(torch.stack([out[k] for k in ks]).mean(0)), flush=True)
    return out
print(time.strftime('%H:%M:%S'), 'START', ARG, 'sheets', GB, 'patches', getattr(J, 'PAT', []), 'eta', ETA, 'mix', MIX, '| strands', STR, '| order:', ' '.join(f'{w}:{"+".join(r) if len(r) < 16 else "child"}' for w, (_, r, _) in zip(NAME_, ALLARM)), flush=True); lean(PI); x0 = exam('before')
for d in range(1, DAYS + 1):
    r, t, b = go_on(d, N) if STR else live([r for _, r, _ in ALLARM], DICE * 1000 + d, N); PI = ((1 - ETA) * PI + ETA * b).clamp(min=1e-3 / G1); PI /= PI.sum(1, keepdim=True); USE = PI.clone()
    for m, (w, _, _) in enumerate(ALLARM):
        if w == 'none': USE[m] = base[m]
        if w == 'shuf': USE[m] = PI[m][torch.randperm(G1, generator=g_).to(DEV)]
    lean(USE); print(time.strftime('%H:%M:%S'), 'day', d, '| if it had to take one 8-16', f(t[8:16].mean(0)), '| 16-32', f(t[16:32].mean(0)), '| last half', f(t[32:].mean(0)), '| by the hand, whole visit', f(r.mean(0)), '| belief in the old self as one voice', f(PI[:, GV]), '| believed most', ' / '.join(' '.join(f'{NM[i]} {float(PI[m, i]):.2f}' for i in PI[m].argsort(descending=True)[:4].tolist()) for m in range(min(M, 4))), flush=True)
x1 = exam('after'); w = sorted((float(x1[k][m] - x0[k][m]), k, m) for k in x0 if k not in ('pairs', 'hand') for m in range(M)); print('  worst rooms of all copies (after - before)', ' '.join(f'{ascii(k)}/{m} {v:+.2f}' for v, k, m in w[:8])); torch.save(dict(before=x0, after=x1, PI=PI.cpu(), arg=ARG), f'../na_check/hand_{SAVE}.pt'); print('END', time.strftime('%H:%M:%S'))
