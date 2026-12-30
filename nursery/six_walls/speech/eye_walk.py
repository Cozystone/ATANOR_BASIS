"""eye_walk.py HOMES LIVES DICE NAME FILE.. (12-30 10:44, speech): kinds_life.py with her newer brain (torch ; FOOD=1 GIFTDIR=pair_three .. for the joined one), her links still, no ear beside her, the organ of eye_guess.py before her eyes.  Nothing is wiped at a door: her quick memory, her eye, her belly go on from home to home, 64 looks each ; nobody tells her that a new home has begun.
twins (LIVES each, every birth): 빛 colour is the kind | 꼴 shape is the kind | 막 names by lot | 귀 no word | 눈 as 빛, but her eye stands still
at the door of a home, in a branch that is thrown away (kinds_exam.py's exams, seen through her eye as it is): FOOD, CALL, NONE ; SAME among SAME and LIKE, chance .50 ; both ways of counting are given by the home she lives in"""
import os, sys, json, time; HOMES, NL, DICE0, NAME0 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; FILES = sys.argv[5:]; TW = '빛꼴막귀눈'; sys.argv = ['x', '빛', str(NL * len(TW)), str(DICE0), 'none'] + FILES
S_ = 'WORK/'; sys.path.insert(0, S_ + 'mouth'); src = open(S_ + 'mouth/kinds_exam.py', encoding='utf-8').read(); src = src[:src.index("if __name__ == '__main__':")]
def one(a, b):
    global src; assert src.count(a) == 1, (src.count(a), a[:80]); src = src.replace(a, b)
# the exam sees through her eye: what stands there, and what she holds
one("def exam(w, st, felt, g):", "def exam(w, st, felt, g, see=lambda x: x):"); one("e1 = w.paint(k[:, :1], o[:, :1]); three = w.paint(k, torch.stack([o[:, 1], o[:, 0], o[:, 2]], 1))", "e1 = w.paint(k[:, :1], o[:, :1]); three = w.paint(k, torch.stack([o[:, 1], o[:, 0], o[:, 2]], 1)); e1, three, oth = see(e1), see(three), see(oth)")
exec(compile(src, 'kinds_exam.py', 'exec'), globals()); import eye_guess, kinds_room as KR
nt = N; assert nt == NL * len(TW); g = torch.Generator().manual_seed(DICE); ge = torch.Generator().manual_seed(DICE * 7 + 1); ix = [torch.cat([torch.arange(NL) + m * nt + q * NL for m in range(M)]) for q in range(len(TW))]; move = torch.ones(n); move[ix[4]] = 0.
class All(I.WORLDS['빛']):      # five sorts of homes side by side: which half is the kind, and what is said, a life
    def start(s): super().start(); s.half = torch.ones(s.n, dtype=torch.long); s.half[ix[1]] = 0; k, o = s.apart_by(s.half), s.apart_by(1 - s.half); s.kinds, s.others = k, o; s.deal(torch.ones(s.n, dtype=torch.bool))
    def apart_by(s, h): a, b = s.apart_one(0), s.apart_one(1); return torch.where(h.view(-1, 1, 1) == 0, a, b)
    def apart_one(s, v):
        c = KR.unit(s.rn(s.n, 240, 4)); ok = torch.einsum('nki,di->nkd', c, KR.HELD[v]).amax(2) < s.WIDE; out = []
        for _ in range(KR.KT): j = ok.float().argmax(1); q = c[s.i, j]; out.append(q); ok = ok & (torch.einsum('nki,ni->nk', c, q) < .5)
        return torch.stack(out, 1)
    def sense(s):
        super().sense(); lot = 1.4 * KR.unit(s.words[s.i, s.ri(KR.KT, s.n)] + .3 * s.rn(s.n, W) / 8 ** .5); on = (s.sound.abs().sum(1) > 0).float()[:, None]; a = torch.zeros(s.n, 1); a[ix[2]] = 1.; d = torch.zeros(s.n, 1); d[ix[3]] = 1.; s.sound = (s.sound * (1 - a) + lot * on * a) * (1 - d); s.lamp = s.lamp * (1 - d[:, 0])
eye_ = eye_guess.Eye(n); st = J.fresh(M, nt, opts=OP); V = lambda x: x.view(M, nt, *x.shape[1:]).float(); felt = torch.zeros(n, 17); store = torch.full((n,), .6); DO = [int(x) for x in os.environ.get('DOORS', ','.join(str(h) for h in range(HOMES + 1))).split(',')]; R, liv = {}, []
print(f'{time.strftime("%H:%M:%S")} {"the joined brain " + E_("GIFTDIR", "") if FOOD else "the plain brain"} | births {who} | {NL} lives a birth and twin, {HOMES} homes of 64 looks, dice {DICE}, food moves at one meal in {1 / KR.Kinds.HAZ:g} | eye step {eye_.ETA} back {eye_.BACK} sheet stays {eye_.STAY}', flush=True)
for h in range(HOMES + 1):
    w = All(n, g, False); w.floor = .2; w.harm = 1.; w.store = store.clone()
    if h in DO: R[h] = exam(w, st, felt, ge, eye_.see).view(3, 4, M, len(TW), NL).tolist()
    if h == HOMES: break
    eat, wh = torch.zeros(n), torch.zeros(n)
    for t in range(64):
        w.sense(); look = eye_.enter(w.look.clone(), w.sound, w.lamp, felt, move); pr, st = beat(st, look, w.sound, w.lamp, w.store, felt); a = torch.multinomial(pr, 1, generator=g)[:, 0]; w.step(a); felt = J.felt_of(look, a, a, w.savour, w.alive.float()); eat += (w.savour > 0).float(); wh += I.whole(w.store)
    store = w.store.clone(); liv.append([(wh / 64).view(M, len(TW), NL).mean(2).tolist(), (eat / 64).view(M, len(TW), NL).mean(2).tolist()])
    json.dump(dict(who=who, twins=TW, doors=DO, res=R, liv=liv, halves=(eye_.A[..., 4:].flatten(1).norm(dim=1) / eye_.A[..., :4].flatten(1).norm(dim=1)).view(M, len(TW), NL).mean(2).tolist()), open(S_ + f'mouth/ew_{NAME0}.json', 'w'))
torch.save(dict(A=eye_.A.view(M, len(TW), NL, 8, 8), who=who, twins=TW), S_ + f'mouth/ew_{NAME0}_eye.pt'); mid = HOMES // 2
for x, e in ((0, 'fed once'), (1, 'called'), (2, 'not called')):
    for q, c in enumerate(TW):
        for m in range(M):
            f = lambda hs: float(two(sum(torch.tensor(R[h_])[x, :, m, q].mean(1) for h_ in hs))); late = [h_ for h_ in DO if h_ >= mid]; print(f'{e:10s} {c} {who[m]:6s} | at the doors ' + ' '.join('%.2f' % f([h_]) for h_ in DO) + ' | first two %.2f, late %.2f' % (f([h_ for h_ in DO if h_ < 2]), f(late)), flush=True)
L_ = torch.tensor(liv)
for q, c in enumerate(TW): print(f'living {c} | late homes: whole ' + ' '.join('%.3f' % float(v) for v in L_[mid:, 0, :, q].mean(0)) + ' | meals a look ' + ' '.join('%.3f' % float(v) for v in L_[mid:, 1, :, q].mean(0)))
E_h = (eye_.A[..., 4:].flatten(1).norm(dim=1) / eye_.A[..., :4].flatten(1).norm(dim=1)).view(M, len(TW), NL).mean(2)
for q, c in enumerate(TW): print(f'eye {c} | the last half counts over the first ' + ' '.join('%.2f' % float(v) for v in E_h[:, q]))
print(f'{time.time() - t0:.0f} s')
