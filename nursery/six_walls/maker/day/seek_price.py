"""seat maker, 12-30 11:10: WHAT WOULD SEEKING BE WORTH?  Left to themselves before a closed thing the births do one thing on and on: they carry a way over a few looks, but hardly ever try another when theirs does not open (how_free.py: .08 to .10 a look, any fixed habit .13 to .17, one who tries in turn .40).
In animals and infants an act that has just brought nothing gives way to others for a while (extinction makes behaviour vary: Antonitis 1951 ; and it is what 'worn' already does for places the eye has just been at).  Here as a PRICE only, not a part: from every act that brought nothing W is taken off its voice, fading by F a look ; food clears it all.   python seek_price.py FILE[:copies] ..      (processor)
Measured: eats at the how-table, how many of the three keys she tries, how many open in twelve looks ; and eats at the plain table, where nothing is closed (it must not cost there)."""
import sys, os, math, time; HERE_ = 'WORK/'; ARG = sys.argv[1:]; sys.path[:0] = [HERE_ + 'nursery/fast9', HERE_ + 'nursery', HERE_ + 'nursery/gates', HERE_ + 'nursery/body', HERE_ + 'maker/day']; sys.path.append(HERE_ + 'na_check'); os.environ['FOOD'] = '1'; os.environ['TRUE'] = '1'      # a hand that met nothing says so
import torch, gift; torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 3))); t0 = time.time(); n = int(os.environ.get('LIVES', 96))
class Voice:      # what is taken off the four voices
    w, f = 0., .8
    def __init__(s, N): s.x = torch.zeros(N, 4)
    def __call__(s, lg): return lg - s.x
    def after(s, a, sv): s.x = s.x * s.f + s.w * torch.eye(4)[a] * (sv <= 0).float()[:, None]; s.x = torch.where((sv > 0)[:, None], torch.zeros_like(s.x), s.x)
def patched(f, first, after, more=()):
    src = open(HERE_ + 'maker/day/' + f, encoding='utf-8').read()
    for a, b in ((first, first + ' VO = Voice(N);'), ('a = lg.reshape(N, A).argmax(1)', 'a = VO(lg.reshape(N, A)).argmax(1)'), (after, after + '; VO.after(a, sv)'), *more): assert src.count(a) == 1, (src.count(a), a); src = src.replace(a, b)
    return src
first = 'st = J.fresh(M, n, opts=OP);'; after = 'felt = J.felt_of(look, e, a, sv, al.float())'
D_ = {'__name__': 'x', 'Voice': Voice}; exec(compile(patched('exam_day.py', first, after), 'exam_day', 'exec'), D_); D_['OP'] = gift.OP
H_ = {'__name__': 'x', 'Voice': Voice}; exec(compile(patched('exam_how.py', first, after), 'exam_how', 'exec'), H_); H_['OP'] = gift.OP; stack = D_['stack']; P, names = [], []
for x in ARG: f, *c = x.split(':'); q = stack([f]); c = [int(v) for v in c[0].split(',')] if c else range(len(q['where'])); P.append({k: v[list(c)] for k, v in q.items()}); names += [f.split('/')[-1][:-3] + f':{j}' for j in c]
P = {k: torch.cat([q[k] for q in P]) for k in P[0]}; P['bank.trust'][:, 0] = math.log(.3); print('brains', names, 'lives', n, flush=True); g3 = lambda x: ' '.join(f'{float(y):.3f}' for y in x)
# 11:12, the founder's question (an infant's hand hesitates): is there anything in her that could make a hand wait?  How far her loudest voice stands above the next one, when the hand goes to a thing she has never touched at this table, touched once, twice .. ; what the last touch of it brought ; and the same with her memory cut (every look the first)
@torch.no_grad()
def hesitates(cut, n=128, visits=3, seed=11):
    J, I, Td, K, A = D_['J'], D_['I'], D_['Td'], 3, 4; M = len(P['where']); N = M * n; g = torch.Generator().manual_seed(seed); Rm = type('X', (I.WORLDS['상'],), dict(BANK=Td.bank('unseen'))); W = lambda x: x.view(M, n, *x.shape[1:]).float(); st = J.fresh(M, n, opts=gift.OP); felt = torch.zeros(N, 17); ix = torch.arange(N); store = None; R = []
    for v in range(visits):
        w = Rm(N, g, True); w.floor, w.harm = .2, 1.; w.store = store.clone() if v else w.store; c, l = torch.zeros(N, 3), torch.zeros(N, 3)
        for t in range(64):
            w.sense(); look, near = w.look.clone(), w.near.clone()
            if cut: st, felt = J.fresh(M, n, opts=gift.OP), felt * 0
            lg, _, _, st = J.beat(P, W(look), W(w.store), W(w.lamp), W(w.sound), W(felt), st, gift.OP); lg = lg.reshape(N, A); a = lg.argmax(1); two = lg.topk(2, 1)[0]; k = near[ix, a.clamp(max=2)]; go = (a < K) & (k >= 0); k = k.clamp(min=0); pr = lg.softmax(1).amax(1); al = w.alive.float(); R.append(torch.stack([go.float(), two[:, 0] - two[:, 1], pr, c[ix, k], l[ix, k], (w.v[ix, a.clamp(max=2)] > 0).float(), torch.full((N,), float(t)), ix // n], 1))
            r, e, *_ = w.step(a); h, sv = w.met, w.savour.float(); m = h >= 0; c[ix[m], h[m]] += 1; l[ix[m], h[m]] = torch.sign(sv[m] - 1e-3 + 0.) ; vn = (a < K) & (e == K) & (look[ix, a.clamp(max=2)].abs().sum(1) > 0); felt = J.felt_of(look, e, a, sv, al); felt[vn, 8:12] = torch.eye(4)[a[vn]]
        store = w.store.clone()
    R = torch.cat(R); R = R[R[:, 0] > 0]; mg, pr, c, l, ok = R[:, 1], R[:, 2], R[:, 3], R[:, 4], R[:, 5]; f = lambda s_: f'{float(mg[s_].mean()):.2f} ({float(pr[s_].mean()):.2f}, right {float(ok[s_].mean()):.2f}, {int(s_.sum())})'
    print(('memory cut' if cut else 'as she lives') + ': how far the loudest voice stands above the next (its share, how often right, how many) | touched here before 0, 1, 2-3, 4-7, 8+ times: ' + ' ; '.join(f(s_) for s_ in (c == 0, c == 1, (c > 1) & (c < 4), (c > 3) & (c < 8), c > 7)) + ' | its last touch fed: ' + f((c > 0) & (l > 0)) + ' ; did not: ' + f((c > 0) & (l <= 0)) + ' | by birth, never touched / last touch fed: ' + ' ; '.join(f'{float(mg[(R[:, 7] == b) & (c == 0)].mean()):.2f} / {float(mg[(R[:, 7] == b) & (c > 0) & (l > 0)].mean()):.2f}' for b in range(M)) + f' | when right {float(mg[ok > 0].mean()):.2f}, when wrong {float(mg[ok == 0].mean()):.2f}   {time.time() - t0:.0f} s', flush=True)
[hesitates(c_) for c_ in (False, True)]
for w, f in [tuple(float(y) for y in x.split('/')) for x in os.environ.get('SET', '0/.8,1/.8,2/.8,4/.8,2/.92').split(',')]:
    Voice.w, Voice.f = w, f; print(f'--- W {w:g} F {f:g}')
    for letter in os.environ.get('LETTERS', '맑조,조').split(','): d = H_['how'](P, letter=letter, n=n); print(f"   how, {letter:3s} eats {g3(x['eats'] for x in d)} mean {sum(x['eats'] for x in d) / len(d):.3f} | tries of the 3 keys {g3(x['keys'] for x in d)} | open in twelve looks {g3(sum(x['open12']) / 3 for x in d)} | by way (again leave other) {g3(sum(x['by'][l] for x in d) / len(d) for l in range(3))}   {time.time() - t0:.0f} s", flush=True)
    r = D_['exam'](P, 'unseen', n=n)[0]; print(f"   plain table: eats {g3(r[:, 0])} mean {float(r[:, 0].mean()):.3f} | left {g3(r[:, 5])} | rests {g3(r[:, 6])}   {time.time() - t0:.0f} s", flush=True)
