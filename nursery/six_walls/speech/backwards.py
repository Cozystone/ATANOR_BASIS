"""Can the board that links the senses two by two (seat na, pair_gift) give a name when its patch 'look x sound' is read backwards?  If so the mouth needs no sheet of its own.   python backwards.py [COPIES]
The same recorded life (copies of the home child, 300 looks; newborn lives, 40 looks) is lived through by the brain with the board; nothing of na's files is changed.
   as it is:      a touch is laid together with the sound that was heard when the hand chose
   with the touch: one word changed: a touch is laid together with the sound heard WITH it (the name comes with the touch)
Reading backwards, for a look: which sound, put together with this look, gives the thought she has of this look (what the patch L answers)?  The answer is eight numbers, the sound itself: no list of names."""
import os, sys, math, types; os.environ.update(CUDA_VISIBLE_DEVICES='-1', PAIRS='1', SHEETS='16', CPU='1'); HERE = os.path.dirname(os.path.abspath(__file__)); N = int(sys.argv[1]) if len(sys.argv) > 1 else 64; sys.argv = ['x', 'c', str(N)]; sys.path.insert(0, HERE)
import home_mouth as H, torch; from torch.nn import functional as F; M = H.M; torch.set_grad_enabled(False); torch.set_num_threads(4); NA = 'WORK/na_check/pair_gift/'; ON = 1901858568 - (1 << 31)
def board(change):
    t = open(NA + 'plain_5.py', encoding='utf-8').read().replace("(HERE / 'bank.cu').read_text()", f"Path(r'{NA}bank.cu').read_text()").replace("(HERE / 'joint.cu').read_text()", f"Path(r'{NA}joint.cu').read_text()")
    for a, b in change: assert t.count(a) == 1, a; t = t.replace(a, b)
    m = types.ModuleType('plain_pair'); m.__file__ = os.path.abspath('fast9/plain_5.py'); exec(compile(t, 'plain_pair', 'exec'), m.__dict__); return m
def record(room, T, seed): g = torch.Generator().manual_seed(seed); w = room(N, g, plan='exam'); out = []; [(w.sense(), out.append([x.clone() for x in (w.look, w.store, w.snd, w.felt)]), w.step(torch.zeros(N), torch.zeros(N, 8))) for _ in range(T)]; return w, out
def judge(said, names): c = torch.einsum('nks,njs->nkj', F.normalize(said, dim=2), F.normalize(names, dim=2)); I3 = torch.arange(3); return round(float(((c.argmax(2) == I3) & (c.amax(2) > .6)).float().mean()), 3), round(float((c.argmax(2) == I3).float().mean()), 3), round(float(c[:, I3, I3].mean()), 2)
u = lambda x: M.u1(x)
for title, room, T in (('home, 300 looks', H.Home, 300), ('newborn, 40 looks', M.Room, 40)):
    w, life = record(room, T, 7); names = w.meant; look = w.base; S = torch.zeros(N, 8, 8)
    for lk, sto, snd, felt in life: k = M.nrm(felt[:, :8]) * (felt[:, :8].abs().sum(1) > 0).float()[:, None]; on = (snd.abs().sum(1) > 0).float(); S = S * .994 + ((snd - (S @ k[..., None])[..., 0]) * (.5 * on)[:, None])[..., None] * k[:, None]
    print(title, '| looks alike (cos between two things)', round(float(torch.einsum('nki,nji->nkj', M.nrm(look), M.nrm(look))[:, 0, 1].mean()), 2)); print('   my sheet with the bare look as key: understood, nearest, likeness', judge(torch.einsum('nsp,nkp->nks', S, M.nrm(look)), names), flush=True)
    for way, ch in (('as it is', []), ('with the touch', [('tp_ = patches(felt[..., :D], e_, rested, lampw, tonew, ech_)', 'tp_ = patches(felt[..., :D], e_, rested, lampw, sound, ech_)')])):
        J = board(ch); p = J.load([M.BR]); p['bank.trust'][:, 0].fill_(math.log(.3)); st = J.fresh(1, N, opts=ON)
        for lk, sto, snd, felt in life: st = J.beat(p, u(lk), u(sto), u(torch.zeros(N)), u(snd), u(felt), st, ON)[3]
        Sp = st[5][0][:, J.O1 + J.GV + J.W:].float().view(N, J.Q, J.CUT[-1]); v = J.PAT.index('LS'); LS = Sp[..., J.CUT[v]:J.CUT[v + 1]].reshape(N, J.Q, 9, 8); q = J.PAT.index('L'); L = Sp[..., J.CUT[q]:J.CUT[q + 1]]; unit = lambda x: x / (x.square().sum(-1, keepdim=True) + .01).sqrt(); L9 = torch.cat([unit(look), torch.zeros(N, 3, 1)], 2); th = torch.einsum('nqc,nkc->nkq', L, L9)      # what she thinks of each thing
        back = torch.einsum('nqls,nkl,nkq->nks', LS, L9, F.normalize(th, dim=2)); mean = torch.einsum('nqls,nkl,nq->nks', LS, L9, F.normalize(th.mean(1), dim=1)); print('   the board', f'{way:15s}', 'read by what she thinks of the thing', judge(back, names), '| by what she thinks of things at large', judge(mean, names), '| size of the answer', round(float(back.norm(dim=2).mean()), 3), 'how fast it fades: keep', [round(x, 3) for x in p['pair.pace'][0, 1, [q, v]].tolist()] if 'pair.pace' in p else '', flush=True)
        # what is needed besides: take off what other looks leave in the answer (the three things at once: as error correction would)
        G = torch.einsum('nki,nji->nkj', L9, L9) + .02 * torch.eye(3); fix = torch.linalg.solve(G, back); print('       the same with the likeness of the three looks taken out', judge(fix, names), flush=True)
