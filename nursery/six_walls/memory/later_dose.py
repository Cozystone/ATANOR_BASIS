"""later_dose.py TAG UPDATES DICE FILES     (seat 기억, 12-30 10:25)   WHO IS THE TEACHER?   On the card, from nursery ; the lead's far.py and dose.py (hundreds of lives at once: a ruler, not a way to bring anybody up) with another lesson put into it.
Living in one stair for 512 visits teaches that stair (up to .96) and, hungry, nothing of the others ; best_mind.py: who knows what a stair is, is right at .86 of looks 9-16 in a stair never seen.  Which of the two is missing: what she is TOLD in the lesson, or what this brain can HOLD?
ARMS='KINDS/0/2e-5/turn*10+news[+later|+truth]' ; the KINDS are mixed, every push has as many visits of each ; the word says who tells her what to do:
   (none)   what came of it (the lesson as it is: one touch a look, good or not, some ten looks ahead)
   +later   her own LATER SELF: at the end of the visit she goes through it once more, with all in mind that the first time left her ; what she would do now is what she should have done then ; and where she touched, how it tasted (FE ; not what the belly made of it: a good thing gives a full belly nothing).  Nobody else's word.
   +truth   somebody who sees which thing is the good one (the ceiling ; never to be used on a child)
How often she rests is not taught by either (the share of rest stays what it was at that look): only WHICH thing.
Read: links kept at KEEP updates ; asked afterwards with both_counts.py (as she lives / while she feels hungry) in kinds lived in and in the one left out."""
import sys, os, time; KEPT_AT = {int(x) for x in os.environ['KEEP'].split(',')}; SRC = open('night/live/join_life2.py', encoding='utf-8').read(); assert SRC.count("set('CESzc7") == 1; SRC = SRC.replace("set('CESzc7", "set('CESc7"); cut = SRC.index('SAID = dict('); __doc__ = None
exec(compile(SRC[:cut], 'night/live/join_life2.py', 'exec'), globals())
UPS, LIVES, PARTS_ = PARTS, int(os.environ.get('LIVES', 320)), 4; TEACH = ['truth' if '+truth' in r else 'later' if '+later' in r else 'own' for r in RULE]; by = {}; [by.setdefault((KINDS[m], TEACH[m]), []).append(m) for m in range(M)]; s2 = lambda x: x.sum((1, 2), keepdim=True); SAY = {}
wire_ = lambda w: w.wire if torch.is_tensor(getattr(w, 'wire', None)) else torch.arange(A, device=DEV).expand(w.n, A)      # which thing an act leads to (the stairs have no hand of their own: act = place)
def through(p, X, st):      # brains p look once more through the same looks, from the mind st -> what they would do at every look, and the mind that is left
    m, T, n, _ = X.shape; out = []
    for t in range(T): x = X[:, t]; lg, _, _, st = J.beat(p, x[..., :24].reshape(m, n, 3, 8), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:51], st, OP); out.append(lg.reshape(m, n, A).softmax(2))
    return torch.stack(out, 1), st
@torch.no_grad()
def batch(ks, who, ix, seed):
    p = E.named(th[ix]); WO = []; names = CHILD if ks == '-' else ks; see = lambda t, ws, _: WO.append(torch.cat([torch.cat([w.v, torch.zeros(w.n, 1, device=DEV)], 1).gather(1, wire_(w)).view(len(ix), -1, A) for w in ws], 1))
    X, a, LP, V, R, mk, _, hd, DT, FE, *FT = Y.lives(p, [(k, LIVES // len(names)) for k in names], OP, seed, act=True, floors=(0., .2), T=64, rec=True, watch=see)[1]; o = opts[ix]; last = torch.zeros(*a.shape, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((o & E.AFTER) > 0).view(len(ix), 1, 1, 1); EL, EW = E.gone(DT, o); adv = E.gae(R, V, mk, .95, .95, DT); on = (mk & 1).float(); ret = (adv + V).contiguous()
    if who == 'own': mu = s2(adv * on) / s2(on); sd = (s2((adv - mu) ** 2 * on) / s2(on)).sqrt(); lesson = ((adv - mu) / (torch.maximum(sd, S0[ix]) + 1e-6)).contiguous()
    else:
        WO = torch.stack(WO, 1); right = ((WO > 0) & (WO == WO.amax(3, keepdim=True))).float(); right[..., 3] = 0; one = torch.nn.functional.one_hot(a.long(), A).float(); first, st = through(p, X, J.fresh(len(ix), X.shape[2], opts=OP)); rest = first[..., 3:]
        if who == 'truth': say = right
        else:
            say, _ = through(p, X, st); say = say.clone(); say[..., 3] = 0; touched = (a < 3)[..., None]; good, bad = touched & (FE[..., None] > 0), touched & (FE[..., None] <= 0); say = torch.where(good, one, torch.where(bad, say * (1 - one), say)); say[..., 3] = 0
        say = say / say.sum(3, keepdim=True).clamp(min=1e-6); q = torch.where(say.sum(3, keepdim=True) > .5, torch.cat([say[..., :3] * (1 - rest), rest], 3), first); q3 = (q[..., :3] * 1023).round().long(); lesson = (q3[..., 0] | q3[..., 1] << 10 | q3[..., 2] << 20).to(torch.int32).view(torch.float32).contiguous(); ok = on * (right.sum(3) > 0).float(); hers = first.clone(); hers[..., 3] = 0; hers = hers / hers.sum(3, keepdim=True).clamp(min=1e-6); real = (WO.gather(3, a.long()[..., None])[..., 0] > 0) == (FE > 0); SAY[ks, who] = (((say * right).sum(3) * ok).sum((1, 2)) / ok.sum((1, 2)), ((hers * right).sum(3) * ok).sum((1, 2)) / ok.sum((1, 2)), float(((LP - first.gather(3, a.long()[..., None])[..., 0].log()).abs() * on).max()), float((real.float() * on * (a < 3)).sum() / (on * (a < 3)).sum()))
    return (X, a, LP, lesson, ret, FE, mk, hd, last, EL, EW, *FT)
def keep(u): torch.save([{k: v[m].cpu().clone() for k, v in E.named(th).items()} for m in range(M)], f'{W}/d{u}.pt')
if TURN: TURN.keep = .9
t0 = time.time(); start = th.clone(); print(time.strftime('%H:%M'), 'START', ARG, ARMS, 'lives', LIVES, 'read at', sorted(KEPT_AT), flush=True)
for u in range(1, UPS + 1):
    t0 = time.time(); Zs = {k: batch(*k, ix, DICE * 100000 + u) for k, ix in by.items()}; t1 = time.time()
    for e_ in range(EP):
        for q_ in torch.randperm(len(next(iter(Zs.values()))[0][0, 0]), generator=g, device=DEV).chunk(PARTS_):
            d = torch.zeros_like(th)
            for k, ix in by.items(): z = [x.index_select(2, q_).contiguous() for x in Zs[k]]; d[ix] = push(th[ix], z, opts[ix], cnt=(z[6] & 1).sum((1, 2)).float(), **({} if k[1] == 'own' else dict(clip=-1.)))
            if TURN: TURN.step(th, d, turn_ * LR, count=e_ == 0, floor=V0)
            opt.step(th, d, LRA)
    if u in KEPT_AT: keep(u)
    if u in KEPT_AT or u in (1, 2) or u % 10 == 0: print(f'{time.strftime("%H:%M")} update {u:3d} | way {f((th - start).norm(dim=1).cpu())} | thrown away {int(opt.bad.sum())} | ' + ' ; '.join(f'{k[1]} in {k[0]}: of what the teacher says is true {f(v[0])}, of what she would do {f(v[1])}, (gap to what was lived {v[2]:.4f}, touches whose worth agrees {v[3]:.4f})' for k, v in SAY.items()) + f' | lived {t1 - t0:.1f} s, learnt {time.time() - t1:.1f} s', flush=True)
print('END', TAG, time.strftime('%H:%M'))
