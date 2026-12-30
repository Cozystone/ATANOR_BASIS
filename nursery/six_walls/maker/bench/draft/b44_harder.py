# How hard may the ear pull, now that trust is born at nought and a liar earns none?  Strength 16 was chosen with trust born at 1.2 (b31).  Same leanings, same looks (join2_np.py, true table): 32-64 went for the named one .47-.55 at a turn instead of .42 and lost nothing with the liar.  Played-back true looks, dice of b37 (strength 16: always right .49 .51 .53 .50 | two in three .40 .40 .40 .38 | never .37 .37 .37 .36; no ear .40 .40 .41 .38 | .39 .38 .39 .37 | .36 .36 .37 .34).
JUST_LOAD = True
import torch; torch.set_num_threads(3)
exec(compile(open('WORK/maker/bench/draft/b26_play.py', encoding='utf-8').read(), 'b26', 'exec'), globals()); go = go_; K_ = dict(own=True, keep='unheard')
Lk, X_ = np.load(HD_ + 'looks29_by_eye.npz'), np.load(HD_ + 'diary_pieces_body_g5_29.npz'); Play.TAB = tables(Lk['tables, same = same thread'].astype(np.float32), X_['near'], X_['nb']); ROOM = Play
for G_ in (48., 100.):
    for cn, kw in (('always right', dict(true_=1.)), ('two in three', dict(true_=2 / 3)), ('any', dict(true_=1 / 3)), ('never right', dict(true_=0.))): say(f'strength {G_:g}, {cn}: PULL, trust from nought', go(('learn', G_, 0., .1, .25, 0.), **K_, **dict(kw, chat_=.2)))
