"""what the family of homes (rooms/home_move.py) pays to hands without a brain, before anybody lives there:   price_move.py [LIVES] [LOOKS]      (knobs through LOAD and MOVE)
where: 'true' knows where the food is ; 'find' not where it was, one of the other two by lot, then the other          how: 'true' knows how a glass opens in this house ; 'name' 'push' 'peace' one habit for every house ; 'try' one after the other, and keeps what opened the last glass"""
import sys, os; D_ = os.path.dirname(os.path.abspath(__file__)); os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; os.chdir('WORK/nursery'); av = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'body', D_ + '/rooms']; sys.argv = ['x', '-']
import torch, plain_5, infant2 as I, home_room as H, home_move as M; torch.set_num_threads(2); from infant2 import K
n, T = (int(x) for x in (av + ['360', '1200'][len(av):])[:2])
def live(where, how, houses, seed=4):
    M.Move.HOUSES, M.Move.BLOCK = houses, True; w = M.Move(n, torch.Generator().manual_seed(seed), True); w.floor, w.harm = .2, 1.; g = torch.Generator().manual_seed(seed + 1); i = torch.arange(n); lot = lambda k: torch.randint(0, k, (n,), generator=g)
    old = w.role.argmin(1); aim = old.clone(); nxt = (old + 1) % 3; best = torch.zeros(n).long(); h = torch.zeros(n).long(); spent = torch.zeros(n).long(); R = []; fixed = {'name': 0, 'push': 1, 'peace': 2}
    for t in range(T):
        w.sense(); food = w.role.argmin(1); need = w.store < .75
        if where == 'true': aim = food
        hh = w.way if how == 'true' else torch.full((n,), fixed[how]) if how in fixed else h
        cov = w.under[i, aim]; touch = need & ~cov | cov & (hh == 1); a = torch.where(touch, (w.o == aim[:, None]).float().argmax(1), 3); said = (cov & (hh == 0)).float(); snd = w.names()[i, aim]
        w.hear(said, snd * said[:, None]); w.step(a); met = w.met; ate = met == food; opened = cov & ~w.under[i, aim] & ~w.turned
        if how == 'try':
            spent = torch.where(cov, spent + 1, 0); best = torch.where(opened, hh, best); out = spent >= torch.tensor([3, 4, 10])[h]; h = torch.where(out, (h + 1) % 3, torch.where(cov, h, best)); spent = torch.where(out, 0, spent)
        if where == 'find': miss = (met >= 0) & ~ate; r = lot(2); a1, a2 = (food + 1 + r) % 3, (food + 2 - r) % 3; mv = w.turned & ate; aim, nxt = torch.where(mv, a1, torch.where(miss, nxt, aim)), torch.where(mv, a2, torch.where(miss, aim, nxt))
        R.append(I.whole(w.store).clone())
    return torch.stack(R), w
ALL = [(q, o) for q in (0, 1, 2) for o in (0, 1, 2)]; print('LOAD', os.environ.get('LOAD', ''), '| MOVE', os.environ.get('MOVE', ''), '| lives a house', n // 9, 'looks', T); print('%-12s | a name          | a push          | peace           | all nine | first hundred looks, last third' % 'where, how')
for where, how in (('true', 'true'), ('true', 'name'), ('true', 'push'), ('true', 'peace'), ('true', 'try')) + ((('find', 'true'), ('find', 'name'), ('find', 'push'), ('find', 'peace'), ('find', 'try')) if M.Move.ALL else ()):
    R, w = live(where, how, ALL); q = R[T // 3:].mean(0).view(3, -1); f = w.first.view(3, -1); print('%-12s | %s | %.3f    | %.2f %.2f | glasses a life %.0f, opened %.0f | first opened after %s looks | the 1st 2nd 3rd 8th glass stood %s' % (where + ' ' + how, ' | '.join('%.3f (+-%.3f)' % (float(x.mean()), float(x.std() / len(x) ** .5)) for x in q), float(q.mean()), float(R[:100].mean()), float(R[T * 2 // 3:].mean()), float(w.shuts.float().mean()), float(w.opens.float().mean()), ' '.join('%.0f' % float(torch.where(x < 0, T, x).float().median()) for x in f), ' '.join('%.0f' % float(w.stood[w.shuts > j, j].float().mean()) for j in (0, 1, 2, 7))), flush=True)
