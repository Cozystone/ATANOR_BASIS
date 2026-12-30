"""Do they use all three clues in a staircase room? (12-30 09:10, seat na ; the ruler for the lead's line A of dose.sh, written and frozen before any brain of dose1 / dose2 was looked at)
   A mind may bind by three or ADD UP several voices of two ; the score alone cannot tell (told the rule, the sum of the three tables of two is right at every look: pairs_only.txt).  So the question is only: are all three clues used, whichever way.
   Looks counted: those at which NONE of the three tables of two, each told the rule for ever, would take the good thing (nor have it among its equals, .03): whoever goes by two clues, even by the best two at every look, is wrong there every time.
   Had to take one (the hand's own law, rest left out), looks 33-64, empty mind.      CPU=1 .. python ../na_check/needs_all.py KINDS LIVES SHEET BIRTH[,BIRTH..] FILE[:copies] ..      (from nursery)
   every copy is set against the birth it came from (WHO=0,0,0,0,1,1,1,1 ; left out: the first birth for all)"""
import sys, os, math, time; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/strict', 'night/live', '../na_check']; sys.argv = ['x', '-']; os.environ['FOOD'] = '1'; import torch, own_cpu, two_counts as T2; own_cpu.mend(T2); torch.set_num_threads(int(os.environ.get('TH', 6))); [__import__(x) for x in os.environ.get('ROOMFILES', '').split(',') if x]; import roomLot as RL, three_clues as TC; from same_lives import same
I, J, DEV, A, OP = T2.I, T2.J, T2.DEV, T2.A, T2.OP; KINDS, N, SHEET, BORN, FILES = ARG[0], int(ARG[1]), int(ARG[2]), ARG[3].split(','), ARG[4:]; t0 = time.time(); PAIR = [(0, 1), (0, 2), (1, 2)]; assert not set(KINDS) & set(TC.SHUT3) | set(KINDS) & set(TC.CLOSED3), 'a closed room'
def plain(w): a, b, c = w.three; z = lambda x, y: (w.cue[..., x] - y[:, None]) % 3; return torch.stack([z(a, w.a0), z(b, w.b0) if b != RL.L_ else (w.cue[..., b] != w.b0[:, None]).long(), z(c, w.c0) if c != RL.L_ else (w.cue[..., c] != w.c0[:, None]).long()], 2)      # the look told from the rule's own side: the usual thing is 0, the exceptions are at 0
form = lambda w: (w.sb - 1) * 2 + (w.sc - 1)
def tables(k, n=6000, T=40):      # told the rule: how often a thing with these two clues is the good one, for each of the four forms of the rule
    w = I.WORLDS[k](n, torch.Generator(device=DEV).manual_seed(31 + ord(k)), True); f = form(w); up, on = torch.zeros(4 * 27, device=DEV), torch.zeros(4 * 27, device=DEV)
    for _ in range(T):
        w.sense(); c = plain(w); good = torch.nn.functional.one_hot(w.best, 3).float()
        for m, (i, j) in enumerate(PAIR): q = (f[:, None] * 27 + m * 9 + c[..., i] * 3 + c[..., j]).flatten(); up.index_add_(0, q, good.flatten()); on.index_add_(0, q, torch.ones_like(good).flatten())
    return (up / on.clamp(min=1)).view(4, 3, 3, 3)
def two_do(tabs, w):      # n x 3: would the table of these two take the good thing (or have it among its equals)
    c, f = plain(w), form(w); s = torch.stack([tabs[f[:, None], m, c[..., i], c[..., j]] for m, (i, j) in enumerate(PAIR)], 1); return s.gather(2, w.best[:, None, None].expand(-1, 3, 1))[..., 0] >= s.amax(2) - .03
def brain(x): x, *c = x.split(':'); z = torch.load(x, map_location='cpu', weights_only=False); z = T2.flat(z) if isinstance(z, list) else T2.E.load([x]); return z[[int(j) for j in c[0].split(',')]] if c else z
th = torch.cat([brain(x) for x in BORN + FILES]); th[:, T2.E.OFF['bank.trust'][0]] = math.log(.3); p = T2.E.named(th); M, b_ = len(th), len(BORN); WHO = [int(x) for x in os.environ['WHO'].split(',')] if 'WHO' in os.environ else [0] * (M - b_); assert len(WHO) == M - b_, (M, b_); f_ = lambda x, s='%.3f': ' '.join(s % float(v) for v in x); ALLK = []
for k in KINDS:
    tabs = tables(k); S = torch.zeros(4, M); lone = torch.zeros(4)
    for m0 in range(0, M, 6):
        q = {x: v[m0:m0 + 6] for x, v in p.items()}; m_ = len(q['where']); NN = m_ * N; V = lambda x: x.view(m_, N, *x.shape[1:]).float(); g = torch.Generator(device=DEV).manual_seed(SHEET + ord(k))
        with same(g, m_, N):
            w = I.WORLDS[k](NN, g, True); w.floor, w.harm, w.room, w.wide = .2, 1., k, N; st = J.fresh(m_, N, opts=OP); felt = torch.zeros(NN, 17, device=DEV)
            for t in range(64):
                w.sense(); can = two_do(tabs, w); hard = (~can.any(1)).float(); look, store, al, lamp, snd = w.look.float(), w.store.float(), w.alive.float(), w.lamp.float(), w.sound.float(); lg, _, _, st = J.beat(q, V(look), V(store), V(lamp), V(snd), V(felt), st, OP); lg = lg.reshape(NN, A); a = lg.argmax(1); best = w.best.clone(); W = w.wire if torch.is_tensor(getattr(w, 'wire', None)) else torch.arange(A, device=DEV).expand(NN, A); pk = W.gather(1, lg.masked_fill(W == 3, -1e9).argmax(1, keepdim=True))[:, 0]; r, e, _, pr, _ = w.step(a); u = pr.float() * (best < 3).float(); h = (pk == best).float()
                S[:, m0:m0 + 6] += torch.stack([h * u, u, h * u * hard, u * hard]).view(4, m_, N).sum(2).cpu(); felt = J.felt_of(look, e, a, w.savour.float(), al)
                if m0 == 0: lone += torch.stack([*(can.float() * u[:, None]).sum(0), u.sum()]).cpu()
    al_, nd, ot = S[0] / S[1], S[2] / S[3], (S[0] - S[2]) / (S[1] - S[3]); up = lambda x: torch.stack([x[b_ + j] - x[WHO[j]] for j in range(M - b_)]) if M > b_ else torch.zeros(0); ALLK.append((up(nd), up(al_))); se = (nd * (1 - nd) / S[3]).sqrt()
    print(f'{k} each table of two alone {f_(lone[:3] / lone[3], "%.2f")} | need all three: {float(S[3, 0] / S[1, 0]):.3f} of the looks, about {int(S[3, 0])} a brain, sure to {float(se.mean()):.3f}\n   need all three  births {f_(nd[:b_])} | copies {f_(nd[b_:])} | gain {f_(up(nd), "%+.3f")}\n   the other looks births {f_(ot[:b_])} | copies {f_(ot[b_:])} | gain {f_(up(ot), "%+.3f")}\n   all looks       births {f_(al_[:b_])} | copies {f_(al_[b_:])} | gain {f_(up(al_), "%+.3f")}   ({time.time() - t0:.0f} s)', flush=True)
if M > b_: print(f'mean over {KINDS}: need all three {f_(torch.stack([x for x, _ in ALLK]).mean(0), "%+.3f")} | all looks {f_(torch.stack([y for _, y in ALLK]).mean(0), "%+.3f")}\nEND')
