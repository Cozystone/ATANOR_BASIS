# Trust born at NOUGHT, base too (the lead, 08:40: one number, born at nought, learnt from what it brought; speech has his the same way).  Played-back table with the taught eye, same dice as b31/b33, where trust was born at 1.2 and base at .3: always right .53 .52 .52 .50 (no ear .40 .40 .41 .38), any .31 .33 .35 .32 (no ear .38 .37 .38 .36), never right .30 .34 .37 .34 (no ear .36 .36 .37 .34).
JUST_LOAD = True
import torch; torch.set_num_threads(3)
exec(compile(open('WORK/maker/bench/draft/b26_play.py', encoding='utf-8').read(), 'b26', 'exec'), globals()); go = go_; K_ = dict(own=True, keep='unheard')
Lk, X_ = np.load(HD_ + 'looks29_by_eye.npz'), np.load(HD_ + 'diary_pieces_body_g5_29.npz'); Play.TAB = tables(Lk['tables, same = same thread'].astype(np.float32), X_['near'], X_['nb']); ROOM = Play
for cn, kw in (('always right', dict(true_=1.)), ('right two times in three', dict(true_=2 / 3)), ('never right', dict(true_=0.))): kw = dict(kw, chat_=.2); print('--- TRUE LOOKS, the caller:', cn); say('PULL 16 x trust, born at nought', go(('learn', 16., 0., .1, .25, 0.), **K_, **kw))
kw = dict(true_=2 / 3, chat_=.2); say('no ear, right two times in three', go(('fixed', 0.), **K_, **kw)); say('NO BRAIN, two in three, trust born at nought', go(('learn', 16., 0., .1, .25, 0.), brain=False, keep='unheard', **kw))
