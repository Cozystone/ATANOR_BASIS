"""The first day's home and never a glass (12-30 10:03, seat life; the lead's word of 10:00): what did the day teach about the glass, and what does a brain have only because it has lived a day longer?
  ⓧ  the home ㅏ (food goes round red yellow blue) with nothing ever covered       ⓨ  the home ㅑ (red blue yellow), the same
Everything else is home_load.py: whoever hears a name comes, stays and tells where food has gone ; the names, the lamp, the belly, how often food moves."""
import home_load as HL, infant2 as I
class Bare1(HL.Load): ORD, SHARE, ONCE, WORDS, GLASS = 1, 0., False, [None], [None]
class Bare2(HL.Load): ORD, SHARE, ONCE, WORDS, GLASS = 2, 0., False, [None], [None]
for k_, c_ in (('ⓧ', Bare1), ('ⓨ', Bare2)): assert k_ not in I.WORLDS; I.WORLDS[k_] = c_; I.FLOOR[k_] = .5
