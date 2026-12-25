"""room N, third round: the hour-glass being against every line, and what gives it away: the belly's fall is changed in the middle of a life (from 24 s on the body burns twice, or half, as fast; ripening keeps its seconds)."""
from cheat_N2 import *
class Glass(Timer):
    """the belly as an hour-glass. Knows only: rest sinks the belly .02 a second, an unripe touch four times that. No clock, no count of looks."""
    unit, slack = 'belly', .05
TODO = {'counts looks, touches at every look until it knows': Timer, 'counts looks, mean of the waits (share .5)': mk(Timer, blend=.5),
    'hour-glass, five times of the exam': mk(Glass, times=(5., 8., 11., 14., 17., 99.)), 'hour-glass, five times, takes the middle': mk(Glass, times=(5., 8., 11., 14., 17., 99.), fine=.1),
    'hour-glass, x1.15 from 4 s': mk(Glass, ratio=1.15, start=4.), 'hour-glass, x1.15 from 4 s, middle': mk(Glass, ratio=1.15, start=4., fine=.1)}
if __name__ == '__main__':
    print('lines: N .84 | Nmark .825 | N1 .84 and 7 asks | clock .12 at 1 / 2 / 4 / uneven looks, wiped above .12')
    for k, c in TODO.items(): say(k, room_N(c, N, SEED)); say('', clock(c, 1500, SEED))
