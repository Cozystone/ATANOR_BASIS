"""Rearing the same brain in rooms that exist only in plain torch (12-25): lives are lived look by look with plain_5.beat, learning is engine.learn unchanged.  One look a second.
python fast9/anyroom.py TAG ROOMS GIFTS UPS LIVES DICE SEED [SEED ..]      brains to out/snap/TAG_ROOMS_SEED_uN.pt, scores to trial/TAG.log
FROM=pattern with SEED in it: go on from grown brains instead of newborn ones"""
import sys, os, time, json; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.']; sys.argv = sys.argv[:1] + ['-']
import torch, engine as E, plain_5 as J, infant2 as I, roomsS, roomM, roomsQ, roomW, roomX, room8n, roomR, roomN, roomL, roomT, roomF, roomO, roomE_field, roomE_craft, roomE_on
from torch.nn import functional as f_
DEV, L, A, K, D = I.DEV, J.L, I.A, I.K, I.D
def lives(p, plan, op, seed, hid=False, act=False, reset=False, floors=(0.,), harm=1., rec=False, T=L, watch=None, state=None):
    """plan: [(room, lives)] the same for every infant; each room's lives are cut evenly over the floors.  -> per room (right, asked, alive at the end), and the record of engine.learn"""
    M = len(p['where']); n = sum(c for _, c in plan); N = M * n; g = torch.Generator(device=DEV).manual_seed(seed); ws, rows, at = [], [], 0
    for k, c in plan:
        for j, fl in enumerate(floors):
            c_ = c * (j + 1) // len(floors) - c * j // len(floors); w = I.WORLDS[k](c_ * M, g, hid); w.floor = fl; w.harm = harm; w.room = k; w.wide = c_; ws.append(w); rows.append((torch.arange(M)[:, None] * n + at + torch.arange(c_)).flatten()); at += c_
    order = torch.cat(rows).to(DEV); back = order.argsort(); cut = [len(r) for r in rows]; i = torch.arange(N, device=DEV); V = lambda x: x.view(M, n, *x.shape[1:]).float(); st = J.fresh(M, n, opts=op); felt = torch.zeros(N, 17, device=DEV); Z = [[] for _ in range(7)]; FT = []; right, asked = torch.zeros(N, device=DEV), torch.zeros(N, device=DEV); EYE = torch.eye(A, device=DEV)
    for t in range(T):
        for w in ws: w.sense(); w.lived = w.alive
        c = lambda k: torch.cat([getattr(w, k).float() if torch.is_tensor(getattr(w, k)) else torch.zeros(w.n, device=DEV) for w in ws])[back]; look, store, lamp, sound, al = (c(k) for k in ('look', 'store', 'lamp', 'sound', 'alive')); st = J.fresh(M, n, opts=op) if reset else st
        lg, v, _, st = J.beat(p, V(look), V(store), V(lamp), V(sound), V(felt), st, op); lp = lg.reshape(N, A).log_softmax(1); a = torch.multinomial(lp.exp(), 1, generator=g)[:, 0] if act else lp.argmax(1)
        if rec and op & J.FOOD: FT.append(st[5][..., J.GB:2 * J.GB].float())
        if rec: X = torch.cat([look.flatten(1), sound, store[:, None], lamp[:, None], felt], 1)
        r, e, ok, pr, _ = [torch.cat(x)[back] for x in zip(*[w.step(x) for w, x in zip(ws, a[order].split(cut))])]; sense = c('savour') if op & J.TASTE else r
        if watch is not None: watch(t, ws, a[order].split(cut))
        if rec:
            for z, x in zip(Z, (X, a.to(torch.uint8), lp[i, a], v.reshape(N), r, (al > 0).to(torch.uint8), sense)): z.append(x)
        right += ok.float() * pr.float(); asked += pr.float(); felt = J.felt_of(look, e, a, sense, al)
    alive = torch.cat([w.alive for w in ws])[back].float(); out, s = {}, 0; q = lambda x: x.view(M, n)
    for k, c_ in plan: b = slice(s, s + c_); s += c_; out[k] = (q(right)[:, b].sum(1) / q(asked)[:, b].sum(1).clamp(min=1), q(alive)[:, b].mean(1))
    if not rec: return out
    X, a, LP, VAL, RW, mk, FE = (torch.stack([x.view(M, n, *x.shape[1:]) for x in z], 1).contiguous() for z in Z); return out, (X, a, LP, VAL, RW, mk, None, torch.full_like(a, 0 | 1 << 2 | 2 << 4 | 3 << 6), torch.ones_like(RW), FE, *((torch.stack(FT, 1).contiguous(),) if FT else ()))
if __name__ == '__main__':
    TAG, ROOMS, OP, UPS, B, DICE = ARG[0], ARG[1], int(ARG[2]), int(ARG[3]), int(ARG[4]), int(ARG[5]); SEEDS = [int(x) for x in ARG[6:]]; assert abs(OP) > 1e6 and UPS <= 3000 and SEEDS and min(SEEDS) > 4000, 'TAG ROOMS GIFTS UPS LIVES DICE SEEDS: something is missing (12-26: a run lived 34 minutes with 1200 for its gifts)'; M = len(SEEDS); LOG = open(f'trial/{TAG}.log', 'a'); frm = os.environ.get('FROM'); EVERY = int(os.environ.get('EVERY', 100)); CARE = float(os.environ.get('CARE', .15)); LR = float(os.environ.get('LR', .001)); COOL = float(os.environ.get('COOL', .75))
    def say(*x): s = ' '.join(map(str, x)); print(s, flush=True); LOG.write(s + '\n'); LOG.flush()
    th = E.load([frm.replace('SEED', str(s)) for s in SEEDS]) if frm else E.born(SEEDS); th = E.lean(th, 0. * torch.zeros(M, device=DEV)); opt = E.Adam(th); opts = torch.full((M,), OP, dtype=torch.int32, device=DEV); torch.manual_seed(DICE); g = torch.Generator(device=DEV).manual_seed(DICE); t0 = time.time(); share = {k: 1. for k in ROOMS}
    say(time.strftime('%Y-%m-%d %H:%M'), 'START', ARG, 'FIRM', J.FIRM, 'care', CARE, 'lr', LR)
    for u in range(1, UPS + 1):
        tot = sum(share.values()); cnt = {k: int(B * v / tot) for k, v in share.items()}; cnt[ROOMS[0]] += B - sum(cnt.values())
        DAY = int(os.environ.get('DAY', 0)); DR = os.environ.get('DAYROOM', 'd'); DT = int(os.environ.get('DAYT', roomL.Wd.DAY)); long_ = DAY and u % int(os.environ.get('DAYEVERY', 3)) == 0; CYC = os.environ.get('CYCLE', ''); DR = CYC[u % len(CYC)] if CYC else DR; long_ = DAY and DR != '-' if CYC else long_; GD = float(os.environ.get('GAMD', os.environ.get('GAM_', .95))) if long_ and DR != 'd' else float(os.environ.get('GAM_', .95))      # CYCLE like -2-2-d: which updates are lived as long lives, and in which room
             # DAY=lives: every third time a whole long day is lived in room d instead (12-26)
        MIX = os.environ.get('MIX')      # MIX=-:2048:64:.95,2:256:256:.99  room:lives:looks:how far ahead ('-' all the rooms): every kind is lived anew and all of them share every push (12-26)
        if MIX:
            ks = [x.split(':') for x in MIX.split(',')]; by = {}; [by.setdefault(int(x[2]), []).append((x[0], int(x[1]), float(x[3]))) for x in ks]; Zs, gs = [], []
            for j, (T_, kk) in enumerate(by.items()):      # kinds of equal length live side by side
                pl_ = []
                for r_, n_, g_ in kk: q_ = [(k, int(n_ * v / tot)) for k, v in share.items()] if r_ == '-' else [(r_, n_)]; pl_ += [(q_[0][0], q_[0][1] + n_ - sum(c for _, c in q_))] + q_[1:]
                with torch.no_grad(): Zs.append(lives(E.named(th), pl_, OP, DICE * 100000 + u * 10 + j, act=True, floors=(0., .2), harm=1., rec=True, T=T_)[1]); gs.append([(n_, g_) for _, n_, g_ in kk])
            E.learn_many(th, opt, Zs, g, opts=opts, gams=gs, lr=LR * (1 if u < COOL * UPS else .3), cuts=[max(1, sum(n_ for _, n_, _ in kk) * T_ // 32768) for T_, kk in by.items()]); del Zs
        else:
          with torch.no_grad(): _, Z = lives(E.named(th), [(DR, DAY)] if long_ else list(cnt.items()), OP, DICE * 100000 + u, act=True, floors=(0., .2), harm=min(1., u * B / 1e6 / CARE) if not frm else 1., rec=True, T=DT if long_ else L)
          E.learn(th, opt, Z, g, opts=opts, gam=GD, lr=LR * (1 if u < COOL * UPS else .3), cuts=int(os.environ.get('CUTS', 1))); del Z
        if u % EVERY == 0 or u == UPS:
            with torch.no_grad(): p = E.named(th); pl = [(k, 1024) for k in ROOMS]; a_, w_, f_r = lives(p, pl, OP, 880000 + u, True, floors=(.2,)), lives(p, pl, OP, 880000 + u, True, reset=True, floors=(.2,)), lives(p, pl, OP, 880000 + u, True)
            for m, s in enumerate(SEEDS): torch.save({k: v[m].clone().cpu() for k, v in p.items()}, f'out/snap/{TAG}_{ROOMS}_{s}_u{u}.pt'); say(time.strftime('%H:%M'), TAG, s, u, *(f"| {k} {a_[k][0][m]:.2f} wiped {w_[k][0][m]:.2f} alone {f_r[k][0][m]:.2f} alive {f_r[k][1][m]:.2f}" for k in ROOMS))
            lv = lives(p, pl, OP, 880000 + u, False, floors=(.2,)) if set('xy2') & set(ROOMS) else None; [say('   as lived in rearing', s, *(f'{k} {lv[k][0][m]:.2f}' for k in ROOMS)) for m, s in enumerate(SEEDS)] if lv else None
            if '9' in ROOMS: roomN.W9.say = 'silent'; q_ = lives(p, [('9', 1024)], OP, 880000 + u, True, floors=(.2,))['9'][0]; roomN.W9.say = None; say('   room 9 with the voice off', ' '.join('%.2f' % x for x in q_))
            if (DAY and (DR == 'd' or 'd' in CYC)) or ',d:' in (MIX or ''): c_, al_d = roomL.read(sys.modules['__main__'], p, OP, 256, 880000 + u); say('   the long day (room d): calls before', ' '.join('%.2f' % x for x in c_['before']), '| after 150 dull looks', ' '.join('%.2f' % x for x in c_['after']), '| alive', ' '.join('%.2f' % x for x in al_d))
            share = {k: 1 / (.1 + max(0., min(.4, float((a_[k][0] - w_[k][0]).mean())))) for k in ROOMS}; say(f'-- {u}/{UPS}, {u / (time.time() - t0) * 60:.1f} updates a minute, broken pushes thrown away', opt.bad.int().tolist())
            if '&:' in (MIX or ''):
                r_ = roomE_on.TALLY[:, 0] / roomE_on.TALLY[:, 1].clamp(min=1); W_ = roomE_on.weigh(); [say('   uncut life', s, 'right in the first stay > in later stays (how often dealt)', ' '.join(f'{k} {r_[0, m, j]:.2f}>{r_[1, m, j]:.2f} x{W_[m, j]:.1f}' for j, k in enumerate(roomE_on.CHILD))) for m, s in enumerate(SEEDS)]
    say(time.strftime('%H:%M'), 'END', TAG)
