"""what the family of homes (rooms/home_move.py) pays to hands without a brain, before anybody lives there:   price_move.py [LIVES] [LOOKS]      (knobs through LOAD and MOVE)
  knows   does what the law of the house asks, act by act (the ceiling)        name push peace   one habit for every house
  tries   the mindless rival: one act after the other (a name 3 looks, a push 4, peace 10), and begins the next glass with what opened the last one
  tries2  the same, but it remembers the last TWO things it did before the glass opened, and does them in that order at the next (for houses of two acts)
  where: they all know what is under the glass (one thing covered: the hand that slides off knows) ; with a1 (all three covered) 'find' has to try them"""
import sys, os; D_ = os.path.dirname(os.path.abspath(__file__)); os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; os.chdir('WORK/nursery'); av = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'body', D_ + '/rooms']; sys.argv = ['x', '-']
import torch, plain_5, infant2 as I, home_room as H, home_move as M; torch.set_num_threads(2); from infant2 import K
n, T = (int(x) for x in (av + ['360', '1200'][len(av):])[:2]); NAMES = M.Move.HOUSES.split(','); SPAN = torch.tensor([3, 4, 10])
def live(how, seed=4):
    M.Move.BLOCK = True; w = M.Move(n, torch.Generator().manual_seed(seed), True); w.floor, w.harm = .2, 1.; i = torch.arange(n); fixed = {'name': 0, 'push': 1, 'peace': 2}; h, best, spent, prev, plan, at = (torch.zeros(n).long() for _ in range(6)); prev = prev - 1; pair = torch.stack([torch.zeros(n).long(), torch.zeros(n).long() - 1], 1); R = []
    for t in range(T):
        w.sense(); food = w.role.argmin(1); need = w.store < .75; cov = w.under[i, food]; hh = w.now()[0] if how == 'knows' else torch.full((n,), fixed[how]) if how in fixed else h
        touch = need & ~cov | cov & (hh == 1); a = torch.where(touch, (w.o == food[:, None]).float().argmax(1), 3); said = (cov & (hh == 0)).float(); snd = w.names()[i, food]; own0 = w.opens.clone(); w.hear(said, snd * said[:, None]); w.step(a); opened = w.opens > own0; gone = cov & ~w.under[i, w.role.argmin(1)] | w.turned
        if how[:5] == 'tries':      # plan: the acts it means to do at this glass, one after the other ; then on round
            spent = torch.where(cov, spent + 1, 0); out = spent >= SPAN[h]; nh = (h + 1) % 3
            if how == 'tries2':      # the pair that worked first, then round
                pair = torch.where(opened[:, None], torch.stack([torch.where(prev >= 0, prev, h), torch.where(prev >= 0, h, -1)], 1), pair); nh = torch.where((at == 0) & (pair[:, 1] >= 0), pair[:, 1], nh); at = torch.where(out, at + 1, at)
            else: best = torch.where(opened, h, best)
            prev = torch.where(out, h, prev); h = torch.where(out, nh, h); spent = torch.where(out, 0, spent); h = torch.where(gone, pair[:, 0] if how == 'tries2' else best, h); prev = torch.where(gone, -1, prev); at = torch.where(gone, 0, at); spent = torch.where(gone, 0, spent)
        R.append(I.whole(w.store).clone())
    return torch.stack(R), w
m = n // len(NAMES); n = m * len(NAMES); print('LOAD', os.environ.get('LOAD', ''), '| lives a house', m, 'looks', T); print('%-8s | %s | all | first opened after (looks) | how long the 1st 2nd 3rd 5th 10th glass stood' % ('', ' | '.join('%-14s' % x for x in NAMES)))
for how in ('knows', 'name', 'push', 'peace', 'tries', 'tries2'):
    R, w = live(how); q = R[T // 3:].mean(0).view(len(NAMES), m); f = w.first.view(len(NAMES), m); print('%-8s | %s | %.3f | %s | %s' % (how, ' | '.join('%.3f (+-%.3f)' % (float(x.mean()), float(x.std() / m ** .5)) for x in q), float(q.mean()), ' '.join('%.0f' % float(torch.where(x < 0, T, x).float().median()) for x in f), ' '.join('%.0f' % float(w.stood[w.shuts > j + 1, j].float().mean()) if (w.shuts > j + 1).sum() > 5 else '-' for j in (0, 1, 2, 4, 9))), flush=True)
