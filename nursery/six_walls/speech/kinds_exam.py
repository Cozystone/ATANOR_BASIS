"""kinds_exam.py (12-30 10:15, speech): GIVEN ONCE, WHAT DOES SHE TAKE FOR THE SAME?   The exams of kinds_np.py for any brain (the plain one or, with FOOD=1 GIFTDIR=pair_three .., the joined one with the board of pairs), in torch, her brain alone (no ear beside it).  The links stand still.
A life in a new home of LETTER (rooms/kinds_room.py) from an empty memory ; at some ages, in a branch that is thrown away, with values of both halves kept out of every life (HELD):
  FOOD   a thing never met feeds her once, not a word.   CALL   a thing never met is named once in her hand ; two looks later, while it is not there, its name is called with the lamp.   NONE  as CALL, without the call
  then three lie there: SAME (as it in the half that is the kind in this home) | LIKE (as it in the other half) | a stranger ; the chances of her four acts are read.   Everybody can throw out the stranger: what counts is SAME among SAME and LIKE, chance .50
python -B kinds_exam.py LETTERS LIVES DICE NAME FILE[#k,k,..] ..        env AGES ASK TH HUNGRY LOOKS       run from anywhere ; NAME: json is written to mouth/ke_NAME.json"""
import os, sys, json, time; ARG = sys.argv[1:]; S_ = 'WORK/'; os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; E_ = os.environ.get; os.chdir(S_ + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path += ['../mouth/rooms']; sys.argv = ['x', '-']; FOOD = E_('FOOD') == '1'
if FOOD: sys.path.append('../na_check'); import gift
import torch, math, plain_5 as J, infant2 as I, kinds_room as KR; torch.set_num_threads(int(E_('TH', 2))); torch.set_grad_enabled(False)
OP = gift.OP if FOOD else 1901858568; K, D, W, A = 3, 8, 8, 4; LET, N, DICE, NAME, FILES = ARG[0], int(ARG[1]), int(ARG[2]), ARG[3], ARG[4:]; AGES = [int(x) for x in E_('AGES', '0,5,10,20,40,100').split(',')]; ASK = int(E_('ASK', 8)); t0 = time.time(); HUN = float(E_('HUNGRY', .4))
def brains():      # every brain by name, and its links
    P, who = [], []; blank = J.load([f'out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt'])
    for f_ in FILES:
        f, _, ks = f_.partition('#'); z = torch.load(f, map_location='cpu', weights_only=False) if not f.endswith('_u300.pt') else [{k: v[0] for k, v in J.load([f]).items()}]
        for k in ([int(x) for x in ks.split(',')] if ks else range(len(z))): P.append({q: z[k].get(q, blank[q][0]).float().reshape(blank[q][0].shape) for q in blank}); who.append((os.path.basename(f).split('_')[-2] if f.endswith('_u300.pt') else os.path.basename(os.path.dirname(f)) + '/' + os.path.basename(f)[:-3]) + (f'#{k}' if not f.endswith('_u300.pt') else ''))
    p = {q: torch.stack([x[q] for x in P]) for q in blank}
    if FOOD: p['bank.trust'][:, 0] = math.log(.3)
    return p, who
p, who = brains(); M = len(who); n = M * N; V = lambda x: x.view(M, N, *x.shape[1:]).float(); eye = torch.eye(4); i = torch.arange(n); two = lambda o: o[0] / (o[0] + o[1]).clamp(min=1e-9)
def beat(st, look, snd, lamp, belly, felt): lg, v, _, st = J.beat(p, V(look), V(belly), V(lamp), V(snd), V(felt), st, OP); return lg.reshape(n, A).softmax(1), st
rest = torch.cat([torch.zeros(n, D), eye[3].expand(n, 4), eye[3].expand(n, 4), torch.zeros(n, 1)], 1)
def exam(w, st, felt, g):
    out = torch.zeros(3, 4, n); keep = w.g; w.g = g; mute, hungry = torch.zeros(n, W), torch.full((n,), HUN); no, yes = torch.zeros(n), torch.ones(n)
    for q in range(ASK):
        k, o = w.strangers(); jj = w.r(n, KR.KT).argsort(1)[:, :4]; oo = w.r(n, KR.KT).argsort(1)[:, :4]; oth = w.paint(w.kinds.gather(1, jj[..., None].expand(-1, -1, 4)), w.others.gather(1, oo[..., None].expand(-1, -1, 4))); e1 = w.paint(k[:, :1], o[:, :1]); three = w.paint(k, torch.stack([o[:, 1], o[:, 0], o[:, 2]], 1)); pl = w.r(n, 3).argsort(1); X3 = three.gather(1, pl[..., None].expand(-1, -1, D)); h = w.ri(3, n); X1 = oth[:, :3].clone(); X1[i, h] = e1[:, 0]; X2 = oth[:, 1:]; new = 1.4 * KR.unit(w.words[:, KR.KT + q % 6] + .3 * w.rn(n, W) / 8 ** .5); new2 = 1.4 * KR.unit(w.words[:, KR.KT + q % 6] + .3 * w.rn(n, W) / 8 ** .5); _, s0 = beat(st, X1, mute, no, hungry, felt)      # it stands there
        for x in range(3):      # food, call, none
            fl = torch.cat([e1[:, 0], eye[h], eye[h], torch.full((n, 1), 3. if x == 0 else 0.)], 1); _, s = beat(s0, X1, mute if x == 0 else new, no, hungry, fl); _, s = beat(s, X2, mute, no, hungry, rest); _, s = beat(s, X2, new2 if x == 1 else mute, yes if x == 1 else no, hungry, rest); _, s = beat(s, X2, mute, no, hungry, rest); pr, _ = beat(s, X3, mute, no, hungry, rest)
            for c in range(3): out[x, c] += pr[i, (pl == c).float().argmax(1)] / ASK
            out[x, 3] += pr[:, 3] / ASK
    w.g = keep; return out.view(3, 4, M, N)
if __name__ == '__main__':
    R = {}; print(f'{time.strftime("%H:%M:%S")} kinds, given once | {"the joined brain " + E_("GIFTDIR", "") if FOOD else "the plain brain"} | {N} lives a brain and home, {ASK} things an age, dice {DICE}, belly {HUN} | homes {LET}', flush=True)
    for L in LET:
        g = torch.Generator().manual_seed(DICE + ord(L)); ge = torch.Generator().manual_seed(DICE * 7 + 1); w = I.WORLDS[L](n, g, False); w.floor = .2; w.harm = 1.; w.store = torch.full((n,), .5); st = J.fresh(M, N, opts=OP); felt = torch.zeros(n, 17); eats, bel = torch.zeros(n), torch.zeros(n); R[L] = {}
        for t in range(max(AGES) + 1):
            if t in AGES: o = exam(w, st, felt, ge); R[L][t] = (o.tolist(), w.named.view(M, N).float().mean(1).tolist(), (eats.view(M, N).mean(1) / max(t, 1)).tolist(), (bel.view(M, N).mean(1) / max(t, 1)).tolist())
            if t == max(AGES): break
            w.sense(); look = w.look.clone(); pr, st = beat(st, look, w.sound, w.lamp, w.store, felt); a = torch.multinomial(pr, 1, generator=g)[:, 0]; out = w.step(a); felt = J.felt_of(look, a, a, w.savour, w.alive.float()); eats += (w.savour > 0).float(); bel += I.whole(w.store)
        for m in range(M):
            say = f'{L} {who[m]:22s}'
            for x, e in enumerate(('fed once', 'called', 'not called')): say += f' | {e} ' + ' '.join('%.2f' % float(two(torch.tensor(R[L][a_][0])[x, :, m].mean(1))) for a_ in AGES) + f' (goes to either {float(torch.tensor(R[L][AGES[-1]][0])[x, :2, m].mean(1).sum()):.2f})'
            print(say + f' | named {" ".join("%.0f" % R[L][a_][1][m] for a_ in AGES)} | eats {R[L][AGES[-1]][2][m]:.2f} whole {R[L][AGES[-1]][3][m]:.2f}', flush=True)
        json.dump(dict(ages=AGES, who=who, food=FOOD, res=R), open(S_ + f'mouth/ke_{NAME}.json', 'w'))
    print(f'{time.time() - t0:.0f} s', flush=True)
