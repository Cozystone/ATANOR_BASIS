# Why does the hand of a child whose caller names ANY of the three do worse than with no ear (.34 against .39)?  Trust wobbles: one touch is a noisy word (fed or not), and a step of .25 a call lets trust swing by about .4 for ever.  Smaller steps, or the sheet's own law (a big step while it does not know, a small one when it does), at the played-back table with the eye taught at tables; strength 16 and 32.
JUST_LOAD = True
import torch; torch.set_num_threads(3)
exec(compile(open('WORK/maker/bench/draft/b26_play.py', encoding='utf-8').read(), 'b26', 'exec'), globals()); go = go_; Lk, X_ = np.load(HD_ + 'looks29_by_eye.npz'), np.load(HD_ + 'diary_pieces_body_g5_29.npz'); Play.TAB = tables(Lk['tables, same = same thread'].astype(np.float32), X_['near'], X_['nb']); ROOM = Play
for cn, kw in (('any', dict(true_=1 / 3)), ('always right', dict(true_=1.)), ('never right', dict(true_=0.)), ('never right for two visits, then always', dict(true_=0., late=dict(true_=1., chat_=.2)))):
    kw = dict(kw, chat_=.2); print('--- the caller:', cn); say('no ear, her own mind', go(('fixed', 0.), own=True, keep='unheard', **kw))
    for G_ in (16., 32.):
        for a_, b_ in ((.1, .25), (.05, .1), (.03, .05)): say(f'trust, strength {G_:g}, steps {a_} {b_}', go(('learn', G_, 1.2, a_, b_), own=True, keep='unheard', **kw))
