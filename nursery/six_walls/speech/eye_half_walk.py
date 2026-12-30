"""eye_half_walk.py HOMES LIVES DICE NAME FILE.. (12-30 11:36, speech): eye_walk.py with the half-moved eye (eye_half.py), in the home that pays: a view stays VMIN to VMAX looks, a wrong touch takes HURT from the belly and tastes bad (KINDSET, HURT).  Nothing is wiped at a door and nobody tells her that a new home has begun.
twins: 빛 colour is the kind, names | 꼴 shape is the kind, names | 막 as 빛, names by lot | 눈 as 빛, her eye stands still | 굳 as 꼴, her eye stands still | 참 as 빛, a perfect eye | 옳 as 꼴, a perfect eye     SWAP=h: from home h on the other half is the kind, for all"""
import os, sys, json, time; HOMES, NL, DICE0, NAME0 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; FILES = sys.argv[5:]; TW = '빛꼴막눈굳참옳'; SWAP = int(os.environ.get('SWAP', 10 ** 6)); HURT = float(os.environ.get('HURT', .1)); sys.argv = ['x', '빛', str(NL * len(TW)), str(DICE0), 'none'] + FILES
S_ = 'WORK/'; sys.path.insert(0, S_ + 'mouth'); src = open(S_ + 'mouth/kinds_exam.py', encoding='utf-8').read(); src = src[:src.index("if __name__ == '__main__':")]
def one(a, b):
    global src; assert src.count(a) == 1, (src.count(a), a[:80]); src = src.replace(a, b)
# the exam sees through her eye: what stands there, and what she holds
one("def exam(w, st, felt, g):", "def exam(w, st, felt, g, see=lambda x: x):"); one("e1 = w.paint(k[:, :1], o[:, :1]); three = w.paint(k, torch.stack([o[:, 1], o[:, 0], o[:, 2]], 1))", "e1 = w.paint(k[:, :1], o[:, :1]); three = w.paint(k, torch.stack([o[:, 1], o[:, 0], o[:, 2]], 1)); e1, three, oth = see(e1), see(three), see(oth)")
exec(compile(src, 'kinds_exam.py', 'exec'), globals()); import eye_half, kinds_room as KR
nt = N; assert nt == NL * len(TW); g = torch.Generator().manual_seed(DICE); ge = torch.Generator().manual_seed(DICE * 7 + 1); ix = [torch.cat([torch.arange(NL) + m * nt + q * NL for m in range(M)]) for q in range(len(TW))]; move = torch.ones(n)
for q_ in (3, 4, 5, 6): move[ix[q_]] = 0.
HOMENOW = [0]
def half_now():
    h_ = torch.ones(n, dtype=torch.long)
    for q_ in (1, 4, 6): h_[ix[q_]] = 0
    return 1 - h_ if HOMENOW[0] >= SWAP else h_
class All(I.WORLDS['빛']):      # five sorts of homes side by side: which half is the kind, and what is said, a life
    def start(s): super().start(); s.half = half_now(); k, o = s.apart_by(s.half), s.apart_by(1 - s.half); s.kinds, s.others = k, o; s.deal(torch.ones(s.n, dtype=torch.bool))
    def apart_by(s, h): a, b = s.apart_one(0), s.apart_one(1); return torch.where(h.view(-1, 1, 1) == 0, a, b)
    def apart_one(s, v):
        c = KR.unit(s.rn(s.n, 240, 4)); ok = torch.einsum('nki,di->nkd', c, KR.HELD[v]).amax(2) < s.WIDE; out = []
        for _ in range(KR.KT): j = ok.float().argmax(1); q = c[s.i, j]; out.append(q); ok = ok & (torch.einsum('nki,ni->nk', c, q) < .5)
        return torch.stack(out, 1)
    def sense(s):
        super().sense(); lot = 1.4 * KR.unit(s.words[s.i, s.ri(KR.KT, s.n)] + .3 * s.rn(s.n, W) / 8 ** .5); on = (s.sound.abs().sum(1) > 0).float()[:, None]; a = torch.zeros(s.n, 1); a[ix[2]] = 1.; s.sound = s.sound * (1 - a) + lot * on * a; s.v = s.v - HURT * (s.tab != s.food[:, None]).float()
eye_ = eye_half.EyeHalf(n); st = J.fresh(M, nt, opts=OP); V = lambda x: x.view(M, nt, *x.shape[1:]).float(); felt = torch.zeros(n, 17); store = torch.full((n,), .6); DO = [int(x) for x in os.environ.get('DOORS', ','.join(str(h) for h in range(HOMES + 1))).split(',')]; R, liv = {}, []
print(f'{time.strftime("%H:%M:%S")} {"the joined brain " + E_("GIFTDIR", "") if FOOD else "the plain brain"} | births {who} | {NL} lives a birth and twin, {HOMES} homes of 64 looks, dice {DICE}, food moves at one meal in {1 / KR.Kinds.HAZ:g} | a wrong touch takes {HURT:g}, a view stays {KR.Kinds.VMIN} to {KR.Kinds.VMAX}, the other half from home {SWAP} | HALF-MOVED eye, step {eye_.ETA} back {eye_.BACK} sheet stays {eye_.STAY}', flush=True)
for h in range(HOMES + 1):
    HOMENOW[0] = h if h < HOMES else HOMES - 1; w = All(n, g, False); w.floor = .2; w.harm = 1.; w.store = store.clone(); P_ = torch.zeros(n, 8, 8); d_ = torch.arange(8)[None].expand(n, 8); on_ = ((d_ >= 4).long() == w.half[:, None]).float(); P_[:, torch.arange(8), torch.arange(8)] = 2 ** .5 * on_; mk = torch.zeros(n, dtype=torch.bool); mk[ix[5]] = True; mk[ix[6]] = True; eye_.fixed = (mk, P_)
    if h in DO: R[h] = exam(w, st, felt, ge, eye_.see).view(3, 4, M, len(TW), NL).tolist()
    if h == HOMES: break
    eat, wh = torch.zeros(n), torch.zeros(n)
    for t in range(64):
        w.sense(); look = eye_.enter(w.look.clone(), w.sound, w.lamp, felt, move); pr, st = beat(st, look, w.sound, w.lamp, w.store, felt); a = torch.multinomial(pr, 1, generator=g)[:, 0]; w.step(a); felt = J.felt_of(look, a, a, w.savour, w.alive.float()); eat += (w.savour > 0).float(); wh += I.whole(w.store)
    store = w.store.clone(); liv.append([(wh / 64).view(M, len(TW), NL).mean(2).tolist(), (eat / 64).view(M, len(TW), NL).mean(2).tolist()])
    json.dump(dict(who=who, twins=TW, doors=DO, res=R, liv=liv, halves=(eye_.link()[..., 4:].flatten(1).norm(dim=1) / eye_.link()[..., :4].flatten(1).norm(dim=1)).view(M, len(TW), NL).mean(2).tolist()), open(S_ + f'mouth/ehw_{NAME0}.json', 'w'))
torch.save(dict(A=eye_.link().view(M, len(TW), NL, 8, 8), who=who, twins=TW), S_ + f'mouth/ehw_{NAME0}_eye.pt'); mid = HOMES // 2
for x, e in ((0, 'fed once'), (1, 'called'), (2, 'not called')):
    for q, c in enumerate(TW):
        for m in range(M):
            f = lambda hs: float(two(sum(torch.tensor(R[h_])[x, :, m, q].mean(1) for h_ in hs))); late = [h_ for h_ in DO if h_ >= mid]; print(f'{e:10s} {c} {who[m]:6s} | at the doors ' + ' '.join('%.2f' % f([h_]) for h_ in DO) + ' | first two %.2f, late %.2f' % (f([h_ for h_ in DO if h_ < 2]), f(late)), flush=True)
L_ = torch.tensor(liv)
for q, c in enumerate(TW): print(f'living {c} | late homes: whole ' + ' '.join('%.3f' % float(v) for v in L_[mid:, 0, :, q].mean(0)) + ' | meals a look ' + ' '.join('%.3f' % float(v) for v in L_[mid:, 1, :, q].mean(0)))
E_h = (eye_.link()[..., 4:].flatten(1).norm(dim=1) / eye_.link()[..., :4].flatten(1).norm(dim=1)).view(M, len(TW), NL).mean(2)
for q, c in enumerate(TW): print(f'eye {c} | the last half counts over the first ' + ' '.join('%.2f' % float(v) for v in E_h[:, q]))
print(f'{time.time() - t0:.0f} s')
