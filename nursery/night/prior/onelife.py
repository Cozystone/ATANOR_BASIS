"""Births by night in ONE uncut life (12-30 03:30, wall 1, lead).  births2.py lets four hundred lives run side by side and calls that a day; here every copy lives a single life, one look after another, its belly, quick memory and beliefs going on from visit to visit, and a nap after every NAP visits (540 visits = 34,560 looks = nine hours and a half).
STRANDS: to be quicker a copy may live its nap in several strands, each an uncut life of its own with memory going on from visit to visit and from nap to nap (STRANDS=1 is the true one life).
   SHEETS=64 CPU=1 COPIES=4 NAP=540 python night/prior/onelife.py TAG BRAIN DICE ARM..
   ARM = HOW/PHASES       HOW: births | lot (who stays and who has children by lot) | lean (only what is believed first) | none       HOW may end in a wipe at the start of every visit, to see what it is that a life carries over and stumbles on: ~F the reckoning of belief | ~S what the sheets hold | ~H the core's own thought | ~T the two older sheets (first and second memory) | ~C both of these | ~A all       PHASES: rooms joined by + : naps, one after another by >      e.g.  births/SP+SN+CP:4>CL:2>SP:1"""
import sys, os, time, math; A_ = sys.argv[1:]; TAG_, FILE_, DICE_, ARM = A_[0], A_[1], int(A_[2]), A_[3:]; COP, NAP, SN_ = int(os.environ.get('COPIES', 4)), int(os.environ.get('NAP', 540)), int(os.environ.get('STRANDS', 1))
sys.argv = ['x', TAG_, FILE_, '0', '0', str(DICE_)] + [a.split('/')[0].split('~')[0] + ':S' for a in ARM for _ in range(COP)]; exec(open('night/prior/births2.py', encoding='utf-8').read().split("print(time.strftime('%F %H:%M:%S'), 'START'")[0]); HOWW = [a.split('/')[0] for a in ARM for _ in range(COP)]; HOW = [h.split('~')[0] for h in HOWW]; WIPE = {c: torch.tensor([('~' in h and (c in h.split('~')[1] or 'A' in h.split('~')[1] or c in 'HT' and 'C' in h.split('~')[1])) for h in HOWW], device=DEV) for c in 'FSHT'}; PH = [[(x.split(':')[0].split('+'), int(x.split(':')[1])) for x in a.split('/')[1].split('>')] for a in ARM for _ in range(COP)]; NAPS = max(sum(n for _, n in ph) for ph in PH); grp = torch.arange(M).view(len(ARM), COP); by = lambda x: ' '.join('%.2f' % float(v) for v in x.view(len(ARM), COP).mean(1))
def rooms_of(m, nap):
    for names, n in PH[m]:
        if nap < n: return names
        nap -= n
    return PH[m][-1][0]
g = torch.Generator(device=DEV).manual_seed(DICE_ * 17 + 3); rg = torch.Generator().manual_seed(DICE_ + 11); ROOM = {}; torch.manual_seed(DICE_)
def world(name): ROOM.setdefault(name, type('q', (RL.Lot,), dict(only=RULES[name])) if name in RULES else RL.Lot3 if name == 'SPN' else I.WORLDS[name]); return ROOM[name]
TR = {}
def seen_beat(p_, look, store, lamp, snd, felt, st, op):      # the same beat, traced once after every nap (the wires are written into the trace)
    if 'f' not in TR: TR['f'] = torch.jit.trace(lambda a, b, c, d, e, *s: (lambda r: (r[0], *r[3]))(_beat(p_, a, b, c, d, e, s, op)), (look, store, lamp, snd, felt, *st), check_trace=False)
    o = TR['f'](look, store, lamp, snd, felt, *st); return o[0], None, None, tuple(o[1:])
assert NAP % SN_ == 0; Q_ = M * SN_; st, store, felt = J.fresh(M, SN_, opts=OP), torch.full((Q_,), .5, device=DEV), torch.zeros(Q_, 17, device=DEV); V2 = lambda x: x.view(M, SN_, *x.shape[1:]); VIS = NAP // SN_; K_, D_, A4 = I.K, I.D, I.A
print(time.strftime('%F %H:%M:%S'), 'START one life', A_, 'copies', COP, 'visits to a nap', NAP, 'strands', SN_, 'sheets', G, 'sharp', SHARP, 'mix', MIX, 'eta', ETA, 'killed', BORN, 'size', SIZE, flush=True)
if E_('EXAM', 1): exam('before')
for nap in range(NAPS):
    R, B, n_ = torch.zeros(64, M, device=DEV), torch.zeros(M, G, device=DEV), 0; t0 = time.time(); half = torch.zeros(2, M, device=DEV)
    with torch.no_grad():
        for v in range(VIS):
            ks = [(lambda r: r[int(torch.randint(len(r), (1,), generator=rg))])(rooms_of(m, nap)) for m in range(M) for _ in range(SN_)]; ws = []
            for k in sorted(set(ks)): ix = torch.tensor([i for i, x in enumerate(ks) if x == k], device=DEV); w = world(k)(len(ix), g, False); w.floor = .2; w.harm = 1.; w.room = k; w.wide = 1; w.store = store[ix].clone(); ws.append((ix, w))
            if any(bool(x.any()) for x in WIPE.values()): st = list(st); st[5] = torch.where(WIPE['F'][:, None, None], torch.zeros_like(st[5]), st[5]); st[4] = torch.where(WIPE['S'].view(-1, 1, 1, 1, 1), torch.zeros_like(st[4]), st[4]); st[0] = torch.where(WIPE['H'].view(-1, 1, 1), torch.zeros_like(st[0]), st[0]); st[1] = torch.where(WIPE['T'].view(-1, 1, 1, 1), torch.zeros_like(st[1]), st[1]); st = tuple(st)
            for t in range(64):
                look, snd, lamp, sto, al = torch.zeros(Q_, K_, D_, device=DEV), torch.zeros(Q_, 8, device=DEV), torch.zeros(Q_, device=DEV), torch.zeros(Q_, device=DEV), torch.zeros(Q_, device=DEV)
                for ix, w in ws:
                    w.sense(); look[ix] = w.look.float(); sto[ix] = w.store.float(); al[ix] = w.alive.float()
                    if torch.is_tensor(w.sound): snd[ix] = w.sound.float()
                    if torch.is_tensor(w.lamp): lamp[ix] = w.lamp.float()
                lg, _, _, st = seen_beat(p, V2(look), V2(sto), V2(lamp), V2(snd), V2(felt), st, OP); a = lg.reshape(Q_, A4).argmax(1); r, s, e, ok = torch.zeros(Q_, device=DEV), torch.zeros(Q_, device=DEV), torch.zeros(Q_, dtype=torch.long, device=DEV), torch.zeros(Q_, device=DEV)
                for ix, w in ws: best = w.best.clone(); r_, e_, _, _, _ = w.step(a[ix]); r[ix] = r_.float(); e[ix] = e_; ok[ix] = (e_ == best).float(); s[ix] = (w.savour if hasattr(w, 'savour') else r_).float()
                felt = J.felt_of(look, e, a, s, al); ok = V2(ok).sum(1); R[t] += ok; half[int(v >= VIS // 2)] += ok
                if t >= 8: B += (-SHARP * st[5][..., G:2 * G].float() + p['bank.trust'][:, None, 1:]).softmax(2).mean(1); n_ += 1
            for ix, w in ws: store[ix] = w.store.float()
    b = B / n_; keep_pi = PI.clone(); PI = ((1 - ETA) * PI + ETA * b).clamp(min=1e-3 / G); PI /= PI.sum(1, keepdim=True); none = torch.tensor([h == 'none' for h in HOW], device=DEV); PI[none] = keep_pi[none]
    print(time.strftime('%H:%M:%S'), TAG_, 'nap', nap + 1, '| looks 8-16', by(R[8:16].mean(0) / NAP), '| 16-32', by(R[16:32].mean(0) / NAP), '| last half', by(R[32:].mean(0) / NAP), '| whole visit, first and second half of the day', by(half[0] / 64 / SN_ / (VIS // 2)), '/', by(half[1] / 64 / SN_ / (VIS - VIS // 2)), '| belief in the grown', by(PI[:, :16].sum(1)), f'| {time.time() - t0:.0f} s', flush=True)
    keep_b = {k: p['bank.' + k].clone() for k in CELLS + ('ear', 'pace', 'two')}; kp, ka = PI.clone(), age.clone()
    if BORN > 0:
        share = PI.clone(); lots = torch.tensor([h == 'lot' for h in HOW], device=DEV); share[lots] = torch.rand(int(lots.sum()), G, device=DEV); births(nap + 1, share); stay = torch.tensor([h in ('none', 'lean') for h in HOW], device=DEV)
        for k, x in keep_b.items(): p['bank.' + k][stay] = x[stay]
        PI[stay] = kp[stay]; age[stay.cpu()] = ka[stay.cpu()]; changed = torch.stack([(p['bank.' + k] != x).view(M, -1).any(1) for k, x in keep_b.items()]).any(0); assert not bool(changed[stay].any())
    TR.clear(); lean_(); torch.save(dict(nap=nap + 1, PI=PI.cpu(), base=base.cpu(), arg=A_, age=age, bank={k: v.cpu() for k, v in p.items() if k.startswith('bank.')}), f'night/prior/{TAG_}.pt')
if E_('EXAM', 1): exam('after')
print('END', TAG_, time.strftime('%H:%M:%S'), flush=True)
