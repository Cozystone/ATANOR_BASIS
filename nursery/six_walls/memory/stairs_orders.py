"""The open stairs with their three clues in other places (seat 기억, 12-30 10:30).  na's stairs (na_check/three_clues.py) say a law with three clues: which one is asked first, which one makes the exception, which one the exception of the exception.  Open are six companies of three clues, each in ONE order ; thirteen other companies are closed and stay so (not one of them is touched here: the same six companies only, their clues in another order).
The first clue must tell the three things of a look apart, so it is shape, colour or place.  22 kinds in all, 16 of them new, under Greek letters.   OF[letter] = its company ; ALL = every kind, the open six included."""
import three_clues as TC, infant2 as I
LETTERS = 'αβγδεζηθικλμνξοπ'; ORDERS, OF = {}, {k: frozenset(w) for k, w in TC.SOFT3.items()}
for k_, w_ in TC.SOFT3.items():
    for a_ in w_:
        if a_ not in 'SCP': continue
        r_ = [x for x in w_ if x != a_]
        for b_, c_ in (r_, r_[::-1]):
            if a_ + b_ + c_ != w_: ORDERS[LETTERS[len(ORDERS)]] = a_ + b_ + c_
assert len(ORDERS) == 16 and not set(ORDERS) & set(I.WORLDS), 'letters taken'
for k_, w_ in ORDERS.items(): assert frozenset(w_) in set(map(frozenset, TC.OPEN_)); I.WORLDS[k_] = type('StairsOrder' + w_, (TC.Stairs,), dict(three=tuple(TC.CL[c] for c in w_))); I.FLOOR[k_] = 1 / 3; OF[k_] = frozenset(w_)
ALL = ''.join(TC.SOFT3) + ''.join(ORDERS)
def without(k): return ''.join(x for x in ALL if OF[x] != OF[k])      # every kind but those made of the same three clues as k
