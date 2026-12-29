"""Why does the look in mind go wrong when another thing was put into her hand last?   foretold food of the food, of the thing put in her hand and of the third: by the straight wire, and by her own hand's wish"""
import os, sys, math; HERE = os.path.dirname(os.path.abspath(__file__)); sys.argv = ['x', '48', 'home']; sys.path.insert(0, HERE); SRC = open(os.path.join(HERE, 'backwards2.py'), encoding='utf-8').read().split("for title, R in ((")[0]; exec(compile(SRC, 'backwards2', 'exec'))
i = torch.arange(N); rel = lambda w, v: [round(float(v[i, (w.food + q) % 3].mean()), 2) for q in range(3)]
for title, R in (('as it lived', room), ('another thing put in her hand last', Hand)):
    g = torch.Generator().manual_seed(7); w = R(N, g, plan='exam'); st = J.fresh(1, N, opts=ON)
    for t in range(t2 + 3):
        w.sense(); o = J.beat(p, u(w.look), u(w.store), u(torch.zeros(N)), u(w.snd), u(w.felt), st, ON); st = o[3]
        if t >= t2 - 5:
            Sp = st[5][0][:, J.O1 + J.GV + J.W:].float().view(N, J.Q, J.CUT[-1]); L = Sp[..., J.CUT[0]:J.CUT[1]]; base = torch.cat([unit(w.base), torch.zeros(N, 3, 1)], 2); c = torch.einsum('nqc,nkc->nkq', L, base); lg = o[0][0].float(); wish = lg[:, :3].gather(1, w.o.argsort(1)); fe = w.felt; tk = torch.where(fe[:, :8].abs().sum(1) > 0, (F.cosine_similarity(fe[:, None, :8], w.base, dim=2).argmax(1) - w.food) % 3, -1)
            print(title, '| look', t - t2, '| touched just now: the food', round(float((tk == 0).float().mean()), 2), 'the next', round(float((tk == 1).float().mean()), 2), 'nothing', round(float((tk < 0).float().mean()), 2), '| foretold by the straight wire (food, next, third)', rel(w, torch.einsum('q,nkq->nk', d, c)), 'size of the thoughts', rel(w, c.norm(dim=2)), "| her hand's wish", rel(w, wish), 'right', round(float((wish.argmax(1) == w.food).float().mean()), 2), flush=True)
        w.step(torch.zeros(N), torch.zeros(N, 8))
