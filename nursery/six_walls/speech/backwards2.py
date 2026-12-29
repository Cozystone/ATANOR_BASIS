"""No sheet, no net of the mouth at all: na's board read backwards twice.   python backwards2.py [COPIES] [home|new]
1 "what look feeds?"   from the patch of looks, by the old wire that turns a thought into foretold food  -> eight numbers of a look (the thing may be out of sight)
2 "what sound goes with that look?"  from the patch look x sound (laid with the sound heard with the touch)  -> eight numbers of a sound"""
import os, sys, math; HERE = os.path.dirname(os.path.abspath(__file__)); N = sys.argv[1] if len(sys.argv) > 1 else '64'; WHERE = sys.argv[2] if len(sys.argv) > 2 else 'home'; sys.argv = ['x', N]; sys.path.insert(0, HERE); SRC = open(os.path.join(HERE, 'backwards.py'), encoding='utf-8').read().split("u = lambda x: M.u1(x)")[0]; exec(compile(SRC, 'backwards', 'exec'))
u = lambda x: M.u1(x); CH = [('tp_ = patches(felt[..., :D], e_, rested, lampw, tonew, ech_)', 'tp_ = patches(felt[..., :D], e_, rested, lampw, sound, ech_)')]; J = board(CH); p = J.load([M.BR]); p['bank.trust'][:, 0].fill_(math.log(.3)); d = (p['thing.1.weight'][0, 1] @ p['bank.read'][0]).float(); unit = lambda x: x / (x.square().sum(-1, keepdim=True) + .01).sqrt()
room = H.Home if WHERE == 'home' else M.Room; t2 = room.t2; ASK = (t2, t2 + 15, t2 + 40)
class Hand(room):
    def step(s, v, y):
        o = super().step(v, y)
        if s.t2 - 3 <= s.t - 1 < s.t2: k = (s.food + 1) % 3; one = F.one_hot((s.o == k[:, None]).long().argmax(1), 4).float(); s.felt = torch.cat([s.base[s.i, k], one, one, M.PAY[(k - s.food) % 3][:, None] * 10], 1)
        return o
def read(st, w):
    Sp = st[5][0][:, J.O1 + J.GV + J.W:].float().view(N, J.Q, J.CUT[-1]); g = lambda x: Sp[..., J.CUT[J.PAT.index(x)]:J.CUT[J.PAT.index(x) + 1]]; L, LS = g('L'), g('LS').reshape(N, J.Q, 9, 8); base = torch.cat([unit(w.base), torch.zeros(N, 3, 1)], 2); names = w.meant; i = torch.arange(N)
    want = torch.einsum('q,nql->nl', d, L)[:, :8]; near = F.cosine_similarity(want[:, None], w.base, dim=2); value = torch.einsum('q,nqc,nkc->nk', d, L, base); th = torch.einsum('nqc,nkc->nkq', L, base).mean(1)
    def say(x): x9 = torch.cat([unit(x), torch.zeros(N, 1)], 1); s = torch.einsum('nqls,nl,nq->ns', LS, x9, F.normalize(th, dim=1)); c = F.cosine_similarity(s[:, None], names, dim=2); best, k = c.max(1); return dict(food=round(float(((k == w.food) & (best > .6)).float().mean()), 3), other=round(float(((k != w.food) & (best > .6)).float().mean()), 3), not_understood=round(float((best <= .6).float().mean()), 3), nearest=round(float((k == w.food).float().mean()), 3))
    return dict(the_food_foretold_best=round(float((value.argmax(1) == w.food).float().mean()), 3), look_in_mind_nearest_to_the_food=round(float((near.argmax(1) == w.food).float().mean()), 3), likeness=round(float(near[i, w.food].mean()), 2), name_from_the_look_in_mind=say(want), name_of_the_best_thing_in_view=say(w.base[i, value.argmax(1)]))
for title, R in (('as it lived', room), ('another thing put in her hand last', Hand)):
    g = torch.Generator().manual_seed(7); w = R(N, g, plan='exam'); st = J.fresh(1, N, opts=ON)
    for t in range(t2 + 41):
        w.sense(); st = J.beat(p, u(w.look), u(w.store), u(torch.zeros(N)), u(w.snd), u(w.felt), st, ON)[3]
        if t in ASK: print(WHERE, '|', title, '| looks in arms', t - t2, read(st, w), flush=True)
        w.step(torch.zeros(N), torch.zeros(N, 8))
