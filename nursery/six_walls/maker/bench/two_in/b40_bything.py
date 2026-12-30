# Seat speech, 08:50: the worth of a word laid over the LOOK of the told thing (81 cells, one of them common to all things) instead of one number a life: whoever is hurt following a word hesitates at that word only.  Does it do as well at my table, where what feeds moves about?  Played-back true looks, taught eye, dice of b37 (one number, born at nought: always right .49 .51 .53 .50 | two in three .40 .40 .40 .38 | never right .37 .37 .37 .36; no ear .40 .40 .41 .38 | .39 .38 .39 .37 | .36 .36 .37 .34).
JUST_LOAD = True
import torch; torch.set_num_threads(3)
exec(compile(open('WORK/maker/bench/draft/b26_play.py', encoding='utf-8').read().replace('lib_trust', 'lib_thing'), 'b26', 'exec'), globals()); go = go_; K_ = dict(own=True, keep='unheard')
Lk, X_ = np.load(HD_ + 'looks29_by_eye.npz'), np.load(HD_ + 'diary_pieces_body_g5_29.npz'); Play.TAB = tables(Lk['tables, same = same thread'].astype(np.float32), X_['near'], X_['nb']); ROOM = Play
for cn, kw in (('always right', dict(true_=1.)), ('never right', dict(true_=0.)), ('right two times in three', dict(true_=2 / 3))):
    kw = dict(kw, chat_=.2); print('--- TRUE LOOKS, the caller:', cn)
    for st_ in ((.8,) if kw['true_'] == 2 / 3 else (.8, .25)): say(f'PULL 16 x worth of the told thing, step {st_:g}, trust from nought', go(('thing', 16., 0., .1, st_, 0.), **K_, **kw))
