# Trust learnt by the very law of the ear's sheet: a step as big as it does not know yet (big at the first calls, small later, a little less sure again at every call), instead of two steps given by us.  At the played-back table, the taught eye; callers: any, never right, always right, never for two visits then always.
JUST_LOAD = True
import torch; torch.set_num_threads(3)
exec(compile(open('WORK/maker/bench/draft/b26_play.py', encoding='utf-8').read().replace('lib_trust', 'lib_kalman'), 'b26', 'exec'), globals()); go = go_; Lk, X_ = np.load(HD_ + 'looks29_by_eye.npz'), np.load(HD_ + 'diary_pieces_body_g5_29.npz'); Play.TAB = tables(Lk['tables, same = same thread'].astype(np.float32), X_['near'], X_['nb']); ROOM = Play; K_ = dict(own=True, keep='unheard')
for cn, kw in (('any', dict(true_=1 / 3)), ('never right', dict(true_=0.)), ('always right', dict(true_=1.)), ('never right for two visits, then always', dict(true_=0., late=dict(true_=1., chat_=.2)))):
    kw = dict(kw, chat_=.2); print('--- the caller:', cn); say('no ear, her own mind', go(('fixed', 0.), **K_, **kw)); say('trust, two steps given (.1 .25)', go(('learn', 16., 1.2, .1, .25), **K_, **kw))
    for P0, q_ in ((1., .01), (1., .002), (.4, .004)): say(f'trust, as big a step as it does not know: unsure {P0} at birth, {q_} again a call', go(('kalman', 16., 1.2, P0, q_), **K_, **kw))
