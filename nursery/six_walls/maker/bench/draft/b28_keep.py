# Which of the two thoughts at a call stays in memory (seat speech, 07:39: in his home a word she did not follow still stays in memory, and at the next look the brain goes there by itself; taken out of memory too, she eats .08 to .10 more)?  heard: the one with the call | unheard | followed: a word she followed stays, one she did not follow leaves no trace.
import torch; torch.set_num_threads(3)
exec(compile(open('WORK/maker/bench/draft/lib_trust.py', encoding='utf-8').read(), 'lib_trust', 'exec'), globals()); R1 = ('learn', 16., 1.2, .1, .25)
for cn, kw in (('a talker: true when things have just turned, else any of the three', dict(talker=True, chat_=.2)), ('always what feeds', dict(true_=1., chat_=.2)), ('never what feeds', dict(true_=0., chat_=.2))):
    print('--- the caller names', cn)
    for kp in ('heard', 'unheard', 'followed'): say(f'trust learnt, her own mind, memory keeps: {kp}', go(R1, own=True, keep=kp, **kw))
    say('the brain hears, sheet wholly', go(('fixed', 1000.), **kw)); say('her own mind, no ear, memory keeps nothing said', go(('fixed', 0.), own=True, keep='unheard', **kw))
