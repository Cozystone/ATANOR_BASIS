# An early look at the day (nothing is decided by it; the lines are read when the day is over): after the first and second of the eight parts, half the lives, unseen tables only.
PARTS_, N_, BANKS_ = (1, 2), 128, (('unseen', '상'),)
exec(compile(open('WORK/maker/bench/draft/m2_day.py', encoding='utf-8').read(), 'm2_day', 'exec'), globals()); [globals().pop(k, None) for k in ('PARTS_', 'N_', 'BANKS_')]
