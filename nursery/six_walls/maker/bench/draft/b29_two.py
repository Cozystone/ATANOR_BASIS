# Ear and own mind weighed by one belly (07:55).  With a caller who names any of the three, the learnt trust stays a little above nought and she does WORSE than with no ear (played-back table .34 against .39): when the word happens to agree with her own mind she is fed, and the ear gets the praise.  So both must share one foretelling (Rescorla and Wagner's blocking): what a touch gives = base + trust * the ear's pointing + self * her own leaning.  Then the strength of the pull is no longer given by us either.
import torch; torch.set_num_threads(3)
JUST_LOAD = True
exec(compile(open('WORK/maker/bench/draft/b26_play.py', encoding='utf-8').read(), 'b26', 'exec'), globals()); D_ = [np.load(HD_ + f) for f in ('diary_body_g5_23.npz', 'diary_pieces_body_g5_29.npz')]; Play.TAB = torch.cat([tables(d['look'].astype(np.float32), d['near'], d['nb']) for d in D_], 1)
for place, R_ in (('PLAYED-BACK TABLE', Play), ('CODES', Caller)):
    ROOM = R_; print('=====', place, flush=True)
    for cn, kw in (('any', dict(true_=1 / 3)), ('always right', dict(true_=1.)), ('never right', dict(true_=0.)), ('right four in five', dict(true_=.8)), ('a talker', dict(talker=True))):
        kw = dict(kw, chat_=.2); print('--- the caller:', cn)
        say('one trust, strength 16', go(('learn', 16., 1.2, .1, .25), own=True, **kw))
        for et in (.1, .25): say(f'both weighed by one belly, step {et}', go(('two', 1., 1.2, .1, et), own=True, **kw))
        if cn in ('right four in five', 'a talker'): say('her own mind, no ear', go(('fixed', 0.), own=True, **kw)); say('the brain hears the call, sheet wholly', go(('fixed', 1000.), **kw))
