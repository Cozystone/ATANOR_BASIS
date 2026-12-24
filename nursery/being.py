"""The infant in one file (12-24 23:10): core, two memories, reading, living, learning, many rooms behind one door, exam, rearing.   net 'duo'
  core     176 cells that feed back on themselves. Hears what is seen, heard, felt in the belly, and what came of the last act. (flock.py, broad.core)
  lesson   after every act the core puts what happened into twelve numbers of its own making (learnt). BOTH memories are told the same lesson.
  habit    the small sheet, 24 x 12, asked by the look of a thing alone, mending its own error (flock.corr): quick to change, soon overwritten, spreads along straight lines. Which moment counts, how fast it fades: learnt.
  organ    the large memory without a learnt weight: one-stroke cells on 24 sheets that each hear a random handful of the senses, a night every 256 beats (cells.py; ORGAN=cells2: certainty in place of the waking rule).
  reading  what each memory says about every thing in view goes into the wish to reach for it (read, read2: learnt, equally loud at birth).
As in living brains, where a quick habit system and the hippocampus are told the same things and keep them differently. Given by me: that there are two, their sizes, the rules inside the organ. Learnt: the lesson, what to do with what is recalled, whom of the two to heed when.
Never told: which sense matters, what is good, what to try, which room this is.
Twins: the seed gives the same birth weights as net corr (core, heads, small sheet) and net cells (core, heads, organ).
env  ORGAN cells|cells2   JUDGE feeling|belly|lesson (what a sheet of the organ must foretell to earn its voice: how it felt, how much the belly rose or fell, or the lesson itself)   MUTE organ|sheet|both (exams only: recalled, but not heard)
   QUEUE=.. EXAM=ADGHKNPRU python being.py SLOTS        python being.py check        python being.py time LIVES SEEDS        python being.py look ROOMS N FILE.."""
import os, sys, time, json, torch
_argv, sys.argv = sys.argv, sys.argv[:1] + ['-']
import flock as F; small_birth = F.make; corr = F.corr
import broad as Bd, ears as Er, infant2 as I, laws as Lw
O = __import__(os.environ.get('ORGAN', 'cells')); sys.argv = _argv
from infant2 import DEV, K, D, A, W, L
from torch.nn import functional as f_
Q, H, P, FE = Er.Q, Er.H, 24, O.FE; E3, EYE, lin = Er.E3, F.EYE, F.lin; SURE = not hasattr(O, 'WAKE'); GROUP, STEP, C1, C2 = O.GROUP, O.STEP, O.C1, O.C2; JUDGE, MUTE = os.environ.get('JUDGE', 'feeling'), os.environ.get('MUTE', ''); ORGAN = 'cells2' if SURE else 'cells'; FIXED = Er.FIXED


# ---------------------------------------------------------------- birth
def make(net, seed):
    if net != 'duo': return O.make(net, seed)
    s = small_birth('corr', seed % 1000).state_dict(); g = torch.Generator().manual_seed(5000 + seed % 1000)
    return Bd.Born({**{k: v for k, v in O.make(ORGAN, seed).state_dict().items()}, **{k: s[k] for k in ('look.weight', 'pre.weight', 'pre.bias', 'gate.weight', 'gate.bias')}, 'read2.weight': (torch.rand(128, Q, generator=g) * 2 - 1) / Q ** .5})


# ---------------------------------------------------------------- one beat, or a whole life at one stroke
def sheet(p, look, x, y, S):      # the habit: written under what was just met, read with every thing in view.   M T n ..  ;  S  Mn x Q x P
    M, T, n = look.shape[:3]; f = lambda v: v.transpose(1, 2).reshape(M * n, T, *v.shape[3:]); pre = torch.tanh(lin(p, 'pre', torch.cat([y, x], 3))) / P ** .5; g, keep = lin(p, 'gate', y).sigmoid().unbind(3)
    S, r = corr(S, f(keep), f(g), f(torch.tanh(lin(p, 'post', y))), f(pre), f(lin(p, 'look', look))); return S, r.view(M, n, T, K, Q).transpose(1, 2)
def heads(p, look, sound, y, q, r, M_):      # q: the organ, r: the habit, M_: where each act leads
    q, r = q * (MUTE not in ('organ', 'both', '1')), r * (MUTE not in ('sheet', 'both')); z = lin(p, 'see', look) + p['where'][:, None, None] + lin(p, 'ctx', torch.cat([y, sound], 3))[:, :, :, None] + lin(p, 'read', q) + lin(p, 'read2', r); z = torch.matmul(M_, f_.pad(lin(p, 'thing.1', torch.tanh(z)), (0, 0, 0, 1)))
    o = lin(p, 'act.2', torch.tanh(lin(p, 'act.0', y))).view(*y.shape[:3], A, 2) + z; return F.firm(o[..., 0]), lin(p, 'val', y)[..., 0], o[..., 1]
def whole_life(p, look, rest, felt, sound, A_, M_):
    b, T, n = look.shape[:3]; x = torch.cat([look.flatten(3), sound, rest, felt], 3); y = Bd.core(p, x, torch.zeros(b, n, H, device=DEV)); les = torch.tanh(lin(p, 'post', y)).transpose(1, 2).reshape(b * n, T, Q); q = torch.bmm(A_.reshape(b * n, T * K, T), les).view(b, n, T, K, Q).transpose(1, 2)
    return heads(p, look, sound, y, q, sheet(p, look, x, y, torch.zeros(b * n, Q, P, device=DEV))[1], M_)


# ---------------------------------------------------------------- many rooms behind one door
class Mix:
    """rows of many rooms side by side; plan: for every infant a dict room -> lives (every infant the same total)"""
    def __init__(s, plan, g, hid):
        M, n = len(plan), sum(plan[0].values()); at = [0] * M; s.ws, s.rows = [], []
        for k in sorted({k for q in plan for k in q}):
            r = []
            for m, q in enumerate(plan): c = q.get(k, 0); r.append(torch.arange(c) + m * n + at[m]); at[m] += c
            r = torch.cat(r).to(DEV)
            if len(r): w = I.WORLDS[k](len(r), g, hid); s.ws.append(w); s.rows.append(r); w.drain = w.drain * (F.HUNGER if k in F.HUNGRY and not hid else 1)
        s.cut = [len(r) for r in s.rows]; s.order = torch.cat(s.rows); s.back = s.order.argsort()
    def __setattr__(s, k, v):
        if k == 'harm': [setattr(w, 'harm', v[r]) for w, r in zip(s.ws, s.rows)]
        else: object.__setattr__(s, k, v)
    def __getattr__(s, k):
        if k in ('look', 'store', 'lamp', 'sound', 'alive'): return torch.cat([getattr(w, k) for w in s.ws])[s.back]
        raise AttributeError(k)
    def sense(s): [w.sense() for w in s.ws]
    def step(s, a): return [torch.cat(x)[s.back] for x in zip(*[w.step(x) for w, x in zip(s.ws, a[s.order].split(s.cut))])]


# ---------------------------------------------------------------- living
@torch.no_grad()
def live(net, p, plan, g, hid=False, harm=None, act=False, reset=False, beats=L, worlds=None, carry=None):
    """lives side by side, beat by beat. Returns the lives' record, M x T x n; when reared (act) also the matrix of all that was recalled."""
    if net != 'duo': return O.live(net, p, plan, g, hid, harm, act, reset, beats, worlds, carry) if net == ORGAN else Bd.live(net, p, plan, g, hid, harm, act, reset, beats, worlds)
    M = len(plan); cut = lambda a, b, pl: ({k: v[a:b] for k, v in p.items()}, pl[a:b], g, hid, None if harm is None else harm[a:b], act, reset, beats, worlds, carry)
    if M > GROUP: return [torch.cat(z) for z in zip(*[live(net, *cut(a, a + GROUP, plan)) for a in range(0, M, GROUP)])]
    if worlds is None and not act and len(plan[0]) > 1: return [torch.cat(z, 2) for z in zip(*[live(net, *cut(0, M, [{k: c}] * M)) for k, c in plan[0].items()])]      # an exam goes room after room, to spare the card
    n = sum(plan[0].values()); N = M * n; w = worlds(N, g, hid) if worlds else Mix(plan, g, hid) if act else I.WORLDS[next(iter(plan[0]))](N, g, hid); i = torch.arange(N, device=DEV); V = lambda x: x.view(M, 1, n, *x.shape[1:]); felt = torch.zeros(N, FE, device=DEV); Z = [[] for _ in range(12)]; both = p['BOTH'].repeat_interleave(n, 0)[:, None]; AE = EYE.expand(N, A, A); asks = bool(both.any()); carry = act if carry is None else carry
    ex = lambda q: p[q].repeat_interleave(n, 0); cell = (lambda pk, sp, *a: O.Cells(ex(pk), *a)) if SURE else (lambda pk, sp, *a: O.Cells(ex(pk), ex(sp), *a[:3])); born = lambda: (torch.zeros(M, n, H, device=DEV), torch.zeros(N, Q, P, device=DEV), cell('PK1', 'SPA1', O.ONE, STEP if carry else C1, STEP if carry else Q + 1), cell('PK2', 'SPA2', O.TWO, min(C2, beats), A, .5) if asks else None); h, S, one, two = born()
    les, raw, AA, I_ = torch.zeros(N, beats, Q, device=DEV), torch.zeros(N, beats, 1, device=DEV), [], torch.eye(beats, device=DEV) if carry else None; told = les if JUDGE == 'lesson' else raw; own = slice(0, Q) if JUDGE == 'lesson' else slice(Q, Q + 1)      # while reared the cells carry the matrix (which lessons, how much) instead of the lessons themselves
    aim = (lambda e: torch.bmm(e, told[:, :e.shape[2]])) if carry else (lambda e: e[..., own]); aim2 = (lambda e: e) if SURE else (lambda e: e.square().sum(-1) / 2); aim1 = aim if SURE else (lambda e: aim(e).square().sum(-1)); wrong = lambda e: e[..., own].square().sum(-1)
    sleep = O.SLEEP and not carry and beats > O.NIGHT and not reset; sc, gn = O.Stretches(N, sum(O.ONE), Q + 1) if sleep else None, torch.Generator(device=DEV).manual_seed(77); uj = said = None; ask = (lambda o, u, aim, t: o.ask(u, aim, t)) if SURE else (lambda o, u, aim, t: o.ask(u, t))
    was = w.store.clone()
    if harm is not None: w.harm = harm.repeat_interleave(n)
    for t in range(beats):
        w.sense(); rest = torch.stack([w.store, w.lamp], 1); al = w.alive.float(); hit, came, went = felt[:, D:D + K], felt[:, D:D + A], felt[:, D + A:D + 2 * A]; now = torch.cat([rest, w.sound, felt], 1)
        if reset: h, S, one, two = born()
        x = torch.cat([V(w.look).flatten(3), V(w.sound), V(rest), V(felt)], 3); y = Bd.core(p, x, h); h = y[:, 0]; S, r = sheet(p, V(w.look), x, y, S)
        le = torch.tanh(lin(p, 'post', y)).view(N, Q); came_of = ((w.store - was) / I.GAIN)[:, None] if JUDGE == 'belly' else felt[:, -1:]; was = w.store.clone(); les[:, t], raw[:, t] = le, came_of; carry and t and t % STEP == 0 and one.grow(t + STEP, t + STEP); what = I_[t, :one.out].expand(N, -1) if carry else torch.cat([le, came_of], 1)
        if sleep and t: j = hit.argmax(1); sc.keep(uj[i, j], what, (what - said[i, j])[:, own].square().sum(1), t, hit.sum(1), gn)
        one.write(hit, what, aim1, t)
        if asks: two.write(went, came, aim2, t)
        if sleep and t and t % O.NIGHT == 0: O.night(one, sc, gn, wrong if not SURE else (lambda e: e[..., own]))
        uj = torch.cat([w.look, E3.expand(N, K, K), now[:, None].expand(-1, K, -1)], 2) * O.SC1; rec = ask(one, uj, aim, t); q = torch.bmm(rec, les[:, :one.out]) if carry else rec[..., :Q]; said = rec; M_ = AE
        if carry: AA.append(f_.pad(rec, (0, beats - one.out)))
        if asks: T_ = ask(two, torch.cat([AE, now[:, None].expand(-1, A, -1)], 2) * O.SC2, aim2, t); M_ = both * (T_ + (1 - T_.sum(-1, keepdim=True)) * AE) + (1 - both) * AE
        lg, v, _ = heads(p, V(w.look), V(w.sound), y, V(q), r, V(M_)); lp = lg.reshape(N, A).log_softmax(1); a = torch.multinomial(lp.exp(), 1, generator=g)[:, 0] if act else lp.argmax(1); see, snd = w.look, w.sound
        rw, e, ok, pr, _ = w.step(a); [z.append(q_) for z, q_ in zip(Z, (see, rest, felt, snd, a, lp[i, a], v.reshape(N), rw, al, ok.float(), pr.float(), M_))]
        felt = torch.cat([f_.pad(see, (0, 0, 0, 1))[i, e], EYE[e], EYE[a], rw[:, None] * 10], 1) * al[:, None]
    Z = [torch.stack([y.view(M, n, *y.shape[1:]) for y in z], 1) for z in Z]; return Z + ([torch.stack(AA, 1).view(M, n, beats, K, beats)] if carry else [])


# ---------------------------------------------------------------- learning: whole lives, only their own wholeness (flock.learn, word for word)
def learn(net, p, opt, Z, g, epochs=4, parts=4, clip=.2, lam=.95):
    if net != 'duo': return O.learn(net, p, opt, Z, g)
    look, rest, felt, sound, a, lp0, V, R, M, _, _, HH, AA = Z; m_, T, n = a.shape; adv = torch.zeros_like(R); last = nextv = torch.zeros(m_, n, device=DEV); s2 = lambda x: x.sum((1, 2), keepdim=True)
    for t in reversed(range(T)):
        on = M[:, t + 1] if t + 1 < T else torch.zeros(m_, n, device=DEV); d = R[:, t] * 10 + F.GAM * nextv * on - V[:, t]; last = d + F.GAM * lam * last * on; adv[:, t] = last; nextv = V[:, t]
    ret = adv + V; mu = s2(adv * M) / s2(M); sd = (s2((adv - mu) ** 2 * M) / s2(M)).sqrt(); adv = (adv - mu) / (sd + 1e-6); ks = [k for k in p if k not in FIXED]
    for _ in range(epochs):
        for q in torch.randperm(n, generator=g, device=DEV).chunk(parts):
            m = M[:, :, q]; cnt = m.sum((1, 2)); f = lambda x: (x * m).sum((1, 2)) / cnt; pr = {k: p[k].detach().requires_grad_() for k in ks}
            lg, v, fo = whole_life(pr, look[:, :, q], rest[:, :, q], felt[:, :, q], sound[:, :, q], AA[:, q], HH[:, :, q]); lp = lg.log_softmax(3); aa = a[:, :, q, None]; k = (lp.gather(3, aa)[..., 0] - lp0[:, :, q]).exp(); ad = adv[:, :, q]
            act = -f(torch.min(k * ad, k.clamp(1 - clip, 1 + clip) * ad)); know = .5 * f((v - ret[:, :, q]) ** 2) + f((fo.gather(3, aa)[..., 0] - R[:, :, q] * 10) ** 2); opt.step(p, dict(zip(ks, torch.autograd.grad((act + know).sum(), [pr[x] for x in ks], allow_unused=True))))


# ---------------------------------------------------------------- exam
@torch.no_grad()
def exam(net, p, kinds, n=int(os.environ.get('NX', 1024)), seed=880000):
    """every infant in every room, exam form; wiped = the memories and the core emptied at every beat; silent, swapped = the words of room H taken away or exchanged; fed = the belly kept above .2"""
    M = len(next(iter(p.values()))); outs = [{} for _ in range(M)]
    for name, reset, say in (('hidden', False, 'true'), ('hidden_silent', False, 'silent'), ('hidden_swapped', False, 'swapped'), ('hidden_fed', False, 'true'), ('hidden_fed_wiped', True, 'true')):
        ks = [k for k in kinds if k == 'H'] if name in ('hidden_silent', 'hidden_swapped') else sorted(kinds)
        for o in outs: o[name], o[name + '_alive'], o[name + '_touch'] = {}, {}, {}
        if not ks: continue
        I.Base.floor = .2 if 'fed' in name else 0.; I.WH.say = say; g = torch.Generator(device=DEV).manual_seed(seed); Z = live(net, p, [{k: n for k in ks}] * M, g, True, reset=reset); I.Base.floor = 0.; I.WH.say = 'true'
        for j, k in enumerate(ks):
            c = slice(j * n, j * n + n); a, al, ok, pr = (Z[q][:, :, c] for q in (4, 8, 9, 10)); tot = pr.sum((1, 2)).clamp(min=1); r = (ok * pr).sum((1, 2)) / tot; v = al[:, -1].mean(1); to = ((a < K) * pr).sum((1, 2)) / tot
            for m in range(M): outs[m][name][k], outs[m][name + '_alive'][k], outs[m][name + '_touch'][k] = round(float(r[m]), 3), round(float(v[m]), 2), round(float(to[m]), 3)
    return outs
@torch.no_grad()
def misled(net, p, n=2048, seed=880000):
    """room G, exam form: right among the never-met far pairs in which the mean of the feelings so far says the opposite (above .50 = it infers, the condition of 23 December)"""
    M = len(next(iter(p.values()))); out = []
    for m in range(M):
        q = {k: v[m:m + 1] for k, v in p.items()}; g = torch.Generator(device=DEV).manual_seed(seed); box = []
        class G_(I.WORLDS['G']):
            def start(s): super().start(); s.sum = torch.zeros(s.n, s.m, device=DEV); s.cnt = torch.zeros(s.n, s.m, device=DEV); box.append(s); s.wrong = []
            def sense(s):
                super().sense(); d = (s.look[:, :, None] - s.base[:, None]).abs().sum(3); s.who = d.argmin(2); s.real = s.look.abs().sum(2) > 1e-6; mean = (s.sum / s.cnt.clamp(min=1)).gather(1, s.who); good, bad = s.v.argmax(1), s.v.argmin(1); s.wrong.append(s.probe & (mean[s.i, good] < mean[s.i, bad]))
            def step(s, a): e = s.eff(a); v = torch.where(e < K, s.v[s.i, e.clamp(max=K - 1)], 0.); w = s.who[s.i, e.clamp(max=K - 1)]; on = ((e < K) & s.real[s.i, e.clamp(max=K - 1)]).float(); r = super().step(a); s.sum[s.i, w] += v * on; s.cnt[s.i, w] += on; return r
        I.Base.floor = .2; Z = live(net, q, [{'G': n}], g, True, worlds=G_); I.Base.floor = 0.; w = torch.stack(box[0].wrong).float()[None]; out.append(round(float((Z[9] * w).sum() / w.sum()), 3))
    return out


F.make, F.live, F.learn, F.exam = make, live, learn, exam; F.HID.update(duo=H); F.FLOOR['A'] = .61      # A's pass line .76, as mended on 23 December (E31)
def stack(seeds): sd = [make('duo', s).state_dict() for s in seeds]; return {k: torch.stack([q[k] for q in sd]).to(DEV) for k in sd[0] if k != 'eye'}
def load(files): sd = [torch.load(f, weights_only=True) for f in files]; return {k: torch.stack([q[k].float() for q in sd]).to(DEV) for k in sd[0] if k != 'eye'}
if __name__ == '__main__' and sys.argv[1] == 'check':
    n = int(os.environ.get('N', 48)); G_ = lambda: torch.Generator(device=DEV).manual_seed(1); p = stack([1, 1002, 3]); p['read.weight'], p['read2.weight'] = p['read.weight'] * 5, p['read2.weight'] * 5; plan = [{'A': n // 4, 'D': n // 4, 'H': n // 4, 'U': n - 3 * (n // 4)}, {'G': n // 2, 'K': n - n // 2}, {'N': n // 3, 'P': n // 3, 'R': n - 2 * (n // 3)}]; harm = torch.tensor([.3, .5, 1.], device=DEV)
    Z = live('duo', p, plan, G_(), act=True, harm=harm); own_ = lambda o: o.log_softmax(3).gather(3, Z[4][..., None])[..., 0]; al = Z[8]; big = lambda x: [round(float(y), 6) for y in (x.abs() * al).amax((1, 2))]; lg, v, fo = whole_life(p, *Z[:4], Z[12], Z[11])
    print('three births, eight rooms and the open house, the second asks about its own acts too. Beat by beat against one stroke: wishes', big(own_(lg) - Z[5]), 'worth', big(v - Z[6])); Y = live('duo', p, plan, G_(), act=True, harm=harm, carry=False); print('cells that carry the matrix against cells that carry the lessons: same acts', bool((Y[4] == Z[4]).all()), 'wishes', big(Y[5] - Z[5]))
    MUTE = 'organ'; print('can the check fail? organ silent', big(own_(whole_life(p, *Z[:4], Z[12], Z[11])[0]) - Z[5]), end=''); MUTE = 'sheet'; print(', habit silent', big(own_(whole_life(p, *Z[:4], Z[12], Z[11])[0]) - Z[5])); MUTE = ''
    q = stack([3]); q['read2.weight'] *= 0; c = O.stack([3]); a = live('duo', q, [{'U': 32}], G_(), act=True, worlds=I.WORLDS['U']); b = O.live(ORGAN, c, [{'U': 32}], G_(), act=True); print('habit cut off = net', ORGAN + ': same acts', bool((a[4] == b[4]).all()), 'wishes', round(float((a[5] - b[5]).abs().max()), 6), end=''); q = stack([3]); q['read2.weight'], q['read.weight'] = q['read.weight'].clone(), q['read.weight'] * 0; s = small_birth('corr', 3).state_dict(); s = {k: v[None].to(DEV) for k, v in s.items() if k != 'eye'}
    a = live('duo', q, [{'U': 32}], G_(), act=True, worlds=I.WORLDS['U']); b = Bd.old_live('corr', s, [{'U': 32}], G_(), act=True); print(' | organ cut off = net corr: same acts', bool((a[4] == b[4]).all()), 'wishes', round(float((a[5] - b[5]).abs().max()), 6), '| learnt weights', sum(v[0].numel() for k, v in p.items() if k not in FIXED), flush=True)
elif __name__ == '__main__' and sys.argv[1] == 'time':
    n, seeds = int(sys.argv[2]), [int(x) for x in sys.argv[3].split(',')]; p = stack(seeds); opt = F.Adam(p); g = torch.Generator(device=DEV).manual_seed(1); T_ = torch.cuda.synchronize; ks = 'ADGHKNPRU'; plan = [{k: n // 9 + (n % 9 if k == 'A' else 0) for k in ks}] * len(seeds)
    for i in range(3): T_(); t0 = time.time(); Z = live('duo', p, plan, g, act=True); T_(); t1 = time.time(); m1 = torch.cuda.max_memory_allocated() / 1e9; learn('duo', p, opt, Z, g); T_(); print(len(seeds), 'births,', n, 'lives each: living', round(t1 - t0, 2), 's, learning', round(time.time() - t1, 2), f's | peak {m1:.1f} GB living, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB in all', flush=True)
elif __name__ == '__main__' and sys.argv[1] == 'look':
    rooms, n, fs = sys.argv[2], int(sys.argv[3]), sys.argv[4:]; net = os.environ.get('NET', 'duo'); p = load(fs); es = exam(net, p, rooms, n, int(os.environ.get('SHEET', 880000))); print('grown brains in rooms, exam form, everyone fed:  right / wiped, gap')
    for f, e in zip(fs, es): print(os.path.basename(f)[:-3], '|', ' | '.join(f"{k} {e['hidden_fed'][k]:.2f}/{e['hidden_fed_wiped'][k]:.2f} {F.gap(e, k):+.2f}" for k in sorted(rooms)), flush=True)
    if 'G' in rooms: print('room G, where the mean feeling misleads (above .50 = it infers):', misled(net, p, seed=int(os.environ.get('SHEET', 880000))))
    json.dump(dict(zip(fs, es)), open(f"tmp/look_{net}_{os.environ.get('NOTE', '')}.json", 'w'))
elif __name__ == '__main__':
    src = open('flock.py', encoding='utf-8').read(); body = src[src.index("if __name__ == '__main__':"):].replace("if __name__ == '__main__':", 'if True:', 1); exec(compile(body, 'flock.py main', 'exec'), vars(F))
