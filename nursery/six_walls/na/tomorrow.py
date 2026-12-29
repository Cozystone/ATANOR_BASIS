"""When tomorrow is different, what does belief handed on cost?  (12-30, seat na, asked for by the lead: the last question before the youngest is given it.)   Days of one kind of pair only, then a day of kinds that rest on none of the patches that were right yesterday.  No wire is changed; every visit is a new life.
   GIFTDIR=pair_gift PAIRS=1 SHEETS=16 python tomorrow.py DAYS LIVES DICE EXAMLIVES BRAIN..      three days of a kind -> the exam on the same kind, on the other kinds (one by one), childhood, rooms never lived -> then what one day of the other kinds mends"""
import sys; A_ = sys.argv[1:]; KINDS = ['SP+CP', 'SN+CN', 'SL+CL', 'PN', 'PL', 'SC']; NINE = 'SC+SP+SL+SN+CP+CL+CN+PL+PN'; REST = lambda k: '+'.join(x for x in NINE.split('+') if x not in k.split('+')); sys.argv = ['hand.py', A_[0], A_[1], A_[2], 'x', ','.join([f'hand:{k}' for k in KINDS] + ['none:' + NINE, 'hand:' + NINE, 'hand:child'])] + A_[4:]; src = open('../na_check/hand.py', encoding='utf-8').read().split("print(time.strftime('%H:%M:%S'), 'START'")[0]; exec(src)
XN = int(A_[3]); LAB = [r if len(r) < 16 else ['child'] for _, r, _ in ALLARM]; nA = len(ARMS); nB = len(FILES); print(time.strftime('%H:%M:%S'), 'START', A_, 'eta', ETA, 'mix', MIX, flush=True)
def exam2(names): return {k: live([[k]] * M, 731555, XN, True)[1] for k in names}
def table(tag):
    x = exam2(NINE.split('+')); old = {k: Y.lives(p, [(k, XN)], OP, 515002, True, floors=(.2,))[k][0] for k in list(CHILD) + list(NEVER)}; seen.clear(); take.clear()
    for j, (w, r, _) in enumerate(ALLARM[:nA]):
        out = []
        for nm, pick in (("yesterday's kind", [k for k in x if k in r]), ('the other kinds', [k for k in x if k not in r])):
            if not pick: continue
            d = [torch.stack([x[k][a:b, i * nA + j].mean() - x[k][a:b, i * nA + len(KINDS)].mean() for k in pick for i in range(nB)]) for a, b in ((4, 8), (8, 16), (16, 32), (32, 64))]; lv = [torch.stack([x[k][a:b, i * nA + j].mean() for k in pick for i in range(nB)]).mean() for a, b in ((4, 8), (8, 16), (16, 32), (32, 64))]
            worst = min((float(x[k][8:32, i * nA + j].mean() - x[k][8:32, i * nA + len(KINDS)].mean()), k) for k in pick for i in range(nB)); out.append(f"{nm}: 4-8 {float(lv[0]):.2f} ({float(d[0].mean()):+.2f}) 8-16 {float(lv[1]):.2f} ({float(d[1].mean()):+.2f}) 16-32 {float(lv[2]):.2f} ({float(d[2].mean()):+.2f}) last half {float(lv[3]):.2f} ({float(d[3].mean()):+.2f}), worst at 8-32 {worst[1]} {worst[0]:+.2f}")
        ch = {k: torch.stack([old[k][i * nA + j] - old[k][i * nA + len(KINDS)] for i in range(nB)]).mean() for k in old}; c = lambda ks: float(torch.stack([ch[k] for k in ks]).mean()); wr = sorted((float(v), k) for k, v in ch.items())[:3]
        print(f"{tag} | {w}:{'+'.join(r) if len(r) < 9 else 'nine' if len(r) == 9 else 'child':6s} | " + ' | '.join(out) + f" | childhood {c(CHILD):+.3f} never lived {c(NEVER):+.3f} worst " + ' '.join(f'{ascii(k)} {v:+.2f}' for v, k in wr), flush=True)
def a_day(rooms, sheet):
    global PI
    r, t, b = live(rooms, sheet, N); PI = ((1 - ETA) * PI + ETA * b).clamp(min=1e-3 / G1); PI /= PI.sum(1, keepdim=True); USE = PI.clone()
    for m, (w, _, _) in enumerate(ALLARM):
        if w == 'none': USE[m] = base[m]
    lean(USE)
for d in range(1, DAYS + 1): a_day([r for _, r, _ in ALLARM], DICE * 1000 + d)
print('believed most after', DAYS, 'days (first brain):', ' / '.join(f"{'+'.join(LAB[m])[:12]}: " + ' '.join(f'{NM[i]} {float(PI[m, i]):.2f}' for i in PI[m].argsort(descending=True)[:4].tolist()) for m in range(nA)), flush=True)
table('tomorrow'); a_day([(REST('+'.join(r)).split('+') if len(r) < 9 else r) for _, r, _ in ALLARM], DICE * 1000 + 99); table('after one day of the other kinds'); print('END', time.strftime('%H:%M:%S'))
