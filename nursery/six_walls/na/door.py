"""What does an uncut life stumble on at a doorway, with the board of pairs in the brain?  (12-30, seat na, asked for by the lead.)  Every copy lives VISITS visits of 64 looks one after another, belly and memory going on; at every doorway a part of its memory is made blank.  Fresh keys, voices and rule every visit.
   GIFTDIR=pair_gift PAIRS=1 SHEETS=16 python door.py STRANDS VISITS DICE WIPES ROOMS BRAIN..      WIPES e.g.  -,A,H,F,B,S,T,HF        (H the core's thought, F the reckoning of belief, B the board of pairs, S the grown sheets, T the two older sheets and the hand's table, E what was last seen and felt, A all of them; W the belly: half full again at the doorway; -@2/3: letting go by exp(-2) at the line 3)     ROOMS joined by + or child"""
import sys, os, math, time; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check']; sys.argv = ['x', '-']
import gift, torch, plain_5 as J, anyroom as Y, infant2 as I, roomLot as RL, drawrooms, roomsX, roomO; torch.set_num_threads(int(os.environ.get('TH', 8))); torch.set_grad_enabled(False); OP, DEV, GB, GV, G1 = gift.OP, I.DEV, J.GB, J.GV, J.G1
S, VIS, DICE = (int(x) for x in ARG[:3]); W = ARG[3].split(','); CHILD = 'yIL892ADGHKNPRJm'; NAMES = list(CHILD) if ARG[4] == 'child' else ARG[4].split('+'); FILES = ARG[5:]; ALL = [(w, f) for f in FILES for w in W]; M = len(ALL); p = J.load([f for _, f in ALL]); LET = [tuple(float(x) for x in w.split('@')[1].split('/')) if '@' in w else (0., 3.) for w, _ in ALL]; p.update({'pair.let': torch.tensor(LET, device=DEV)} if any(k for k, _ in LET) else {}); ALL = [(w.split('@')[0], f) for w, f in ALL]; TAGS = [w for _ in FILES for w in W]; RULES = {RL.NAME(r): r for r in RL.PAIRS + RL.ONES}
if torch.device(DEV).type == 'cuda': torch.cuda.set_per_process_memory_fraction(2.8 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
def one_room(name): return type('q', (RL.Lot,), dict(only=RULES[name])) if name in RULES else RL.Lot3 if name == 'SPN' else I.WORLDS[name]
has = lambda c: torch.tensor([c in w or 'A' in w and c != 'W' for w, _ in ALL], device=DEV); WIPE = {c: has(c) for c in 'HFBSTEW'}; blank = J.fresh(M, S, opts=OP); O1 = J.O1 if J.VP else None
def wipe(st, felt):
    st = list(st); sel = lambda c, i: WIPE[c].view(-1, *[1] * (st[i].dim() - 1))
    st[0] = torch.where(sel('H', 0), blank[0], st[0]); st[1] = torch.where(sel('T', 1), blank[1], st[1]); st[3] = torch.where(sel('T', 3), blank[3], st[3]); st[2] = torch.where(sel('E', 2), blank[2], st[2]); st[4] = torch.where(sel('S', 4), blank[4], st[4]); c = O1 + GV if J.VP else st[5].shape[-1]
    st[5] = torch.cat([torch.where(sel('F', 5), blank[5], st[5])[..., :c], torch.where(sel('E', 5), blank[5], st[5])[..., c:c + 8], torch.where(sel('B', 5), blank[5], st[5])[..., c + 8:]], 2)
    if len(st) > 6: st[6] = torch.where(sel('T', 6), blank[6], st[6])
    return tuple(st), torch.where(WIPE['E'][:, None].expand(M, S).reshape(-1, 1), torch.zeros_like(felt), felt)
Q = M * S; V = lambda x: x.view(M, S, *x.shape[1:]); st = J.fresh(M, S, opts=OP); store, felt = torch.full((Q,), .5, device=DEV), torch.zeros(Q, 17, device=DEV); g = torch.Generator(device=DEV).manual_seed(DICE); rg = torch.Generator().manual_seed(DICE); hand, must, old, tries, belly = (torch.zeros(VIS, 64, M, device=DEV) for _ in range(5)); t0 = time.time(); per = {k: torch.zeros(2, M, device=DEV) for k in NAMES}
print(time.strftime('%H:%M:%S'), 'START', ARG[:5], 'patches', getattr(J, 'PAT', []), 'pace', p['pair.pace'][0, :, 0].tolist() if J.VP else None, '| brains', [f.split('/')[-1][:4] + f.split('_')[-2][-4:] for f in FILES], flush=True)
for v in range(VIS):
    ks = [NAMES[x % len(NAMES)] for x in torch.randint(10 ** 6, (S,), generator=rg).tolist()] * M; ws = []      # the same rooms for every copy
    if v: st, felt = wipe(st, felt); store = torch.where(WIPE['W'][:, None].expand(M, S).reshape(-1), torch.full_like(store, .5), store)
    for k in sorted(set(ks)): ix = torch.tensor([i for i, x in enumerate(ks) if x == k], device=DEV); w = one_room(k)(len(ix), g, False); w.floor = .2; w.harm = 1.; w.room = k; w.wide = 1; w.store = store[ix].clone(); ws.append((ix, w))
    for t in range(64):
        x = {q: torch.zeros(Q, *s, device=DEV) for q, s in (('look', (I.K, I.D)), ('sound', (8,)), ('lamp', ()), ('store', ()), ('alive', ()))}
        for ix, w in ws:
            w.sense()
            for q in x:
                if torch.is_tensor(getattr(w, q)): x[q][ix] = getattr(w, q).float()
        lg, _, _, st = J.beat(p, V(x['look']), V(x['store']), V(x['lamp']), V(x['sound']), V(felt), st, OP); a = lg.reshape(Q, I.A).argmax(1); mu = lg.reshape(Q, I.A)[:, :3].argmax(1); r_, s_, e_, h_, m_ = (torch.zeros(Q, device=DEV) for _ in range(5)); e_ = e_.long()
        for ix, w in ws: b = w.best.clone(); r, e, *_ = w.step(a[ix]); r_[ix] = r.float(); e_[ix] = e; s_[ix] = (w.savour if hasattr(w, 'savour') else r).float(); h_[ix] = (e == b).float(); m_[ix] = (mu[ix] == b).float()
        tries[v, t], belly[v, t] = V((a < 3).float()).mean(1), V(x['store']).mean(1); felt = J.felt_of(x['look'], e_, a, s_ if OP & J.TASTE else r_, x['alive']); hand[v, t], must[v, t] = V(h_).mean(1), V(m_).mean(1); old[v, t] = st[5][..., O1 + GB:O1 + GV].sum(2).mean(1) if J.VP else 0
        if v and t >= 32:
            for ix, w in ws: per[w.room][0] += torch.zeros(M, device=DEV).index_add_(0, ix // S, m_[ix]); per[w.room][1] += torch.zeros(M, device=DEV).index_add_(0, ix // S, torch.ones_like(m_[ix]))
    for ix, w in ws: store[ix] = w.store.float()
q = lambda x, a, b: x[1:, a:b].mean((0, 1)); f = lambda x: '%.2f' % float(x)
for m, (w, F) in enumerate(zip(TAGS, [f for _, f in ALL])): print(f"{w:8s} {F.split('/')[-1][:4]} {F.split('_')[-2][-4:]} | first visit 4-8 {f(must[0, 4:8, m].mean())} 8-16 {f(must[0, 8:16, m].mean())} 16-32 {f(must[0, 16:32, m].mean())} last half {f(must[0, 32:, m].mean())} | later visits, had to take one: 0-4 {f(q(must, 0, 4)[m])} 4-8 {f(q(must, 4, 8)[m])} 8-16 {f(q(must, 8, 16)[m])} 16-32 {f(q(must, 16, 32)[m])} last half {f(q(must, 32, 64)[m])} | by the hand 8-16 {f(q(hand, 8, 16)[m])} last half {f(q(hand, 32, 64)[m])} | takes something 0-8 {f(q(tries, 0, 8)[m])} 8-32 {f(q(tries, 8, 32)[m])} (first visit {f(tries[0, :8, m].mean())} {f(tries[0, 8:32, m].mean())}) belly at the door {f(belly[1:, 0, m].mean())} | heard of the board 0-8 {f(q(old, 0, 8)[m])} last half {f(q(old, 32, 64)[m])}", flush=True)
print('last half room by room, later visits:', ' | '.join(k + ' ' + ' '.join(f(z) for z in per[k][0] / per[k][1].clamp(min=1)) for k in NAMES)); print(time.strftime('%H:%M:%S'), 'END %.0f s' % (time.time() - t0))
