# WHERE DOES THE TRUE TABLE LOSE?  Codes: she eats at .70-.75 of the looks between calls; played-back true looks .49.  b39: steady looks (one look a thing, told by the simulator) give no more than .50: it is not the eye's wavering.  Left: things not found at a look (.13), and the hand that lands beside (.09).  Each taken away alone, then both.  Dice of b37, always right, trust from nought.
JUST_LOAD = True
import torch; torch.set_num_threads(3)
exec(compile(open('WORK/maker/bench/draft/b26_play.py', encoding='utf-8').read(), 'b26', 'exec'), globals()); go = go_; K_ = dict(own=True, keep='unheard')
Lk, X_ = np.load(HD_ + 'looks29_by_eye.npz'), np.load(HD_ + 'diary_pieces_body_g5_29.npz'); T0 = tables(Lk['tables, same = same thread'].astype(np.float32), X_['near'], X_['nb']); ROOM = Play; kw = dict(true_=1., chat_=.2)
def stays(T_):      # a thing not found at this look looks as it did when it was last found (before its first finding: as at the first)
    Y = T_.clone(); seen = T_.abs().sum(3) > 0
    for t in range(1, 64): Y[t] = torch.where(seen[t][..., None], T_[t], Y[t - 1])
    for t in range(62, -1, -1): Y[t] = torch.where((Y[t].abs().sum(2) > 0)[..., None], Y[t], Y[t + 1])
    return Y
s0 = (T0.abs().sum(3) > 0).float(); g_ = [0, 0, 0]
for i in range(T0.shape[1]):
    for k in range(3):
        x = s0[:, i, k].numpy(); run = 0
        for t in range(64):
            if x[t] == 0: run += 1
            else: g_[0 if run == 0 else 1 if run <= 3 else 2] += run; run = 0
        g_[2] += run
print(f'found {float(s0.mean()):.3f} | of the looks at which a thing is not found: in gaps of one to three looks {g_[1] / max(1, g_[1] + g_[2]):.2f}, in longer ones {g_[2] / max(1, g_[1] + g_[2]):.2f}', flush=True)
for name, T_, h_ in (('things not found stay where they were', stays(T0), .91), ('the hand always lands', T0, 1.), ('both', stays(T0), 1.)): Play.TAB, Play.hand = T_, h_; say(f'{name}: PULL, trust from nought, always right', go(('learn', 16., 0., .1, .25, 0.), **K_, **kw))
