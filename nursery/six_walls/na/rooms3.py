"""Rooms in which only three clues together say what a thing gives (roomLot.Lot3), every kind under a letter of its own (12-30 07:35, seat na).  ROOMFILES=roomLot,roomTie,rooms3   (before drawn_rooms)
   PRACTICE3  six that I (na) have opened: rooms of practice for ever, none may be drawn for a test:   ㄱ shape place sound   ㄴ shape colour place   ㄷ colour lamp sound   ㄹ shape colour sound   ㅁ place lamp sound   ㅂ shape place the-sound-before
   CLOSED3    the other thirteen of the family (a company needs one clue at least by which the three things of a look differ, so lamp + sound + sound before is none).  Nobody has opened them; the two of the dress rehearsal and the two of the strict test are drawn from here.  Do not open one, do not print a number of one."""
import infant2 as I, roomLot as RL
CL = dict(S=RL.S, C=RL.C, P=RL.P, A=RL.L_, L=RL.L_, N=RL.N_, B=RL.B_)
PRACTICE3 = dict(zip('ㄱㄴㄷㄹㅁㅂ', ('SPN', 'SCP', 'CAN', 'SCN', 'PAN', 'SPB'))); CLOSED3 = dict(zip('ㅅㅇㅈㅊㅋㅌㅍㅎㅏㅓㅗㅜㅣ', ('SCA', 'SCB', 'SPA', 'CPA', 'CPN', 'CPB', 'SAN', 'SAB', 'SNB', 'CAB', 'CNB', 'PAB', 'PNB')))
assert len(CLOSED3) == 13 and not set(map(frozenset, PRACTICE3.values())) & set(map(frozenset, CLOSED3.values())) and len(set(map(frozenset, CLOSED3.values()))) == 13
for k_, w_ in {**PRACTICE3, **CLOSED3}.items(): I.WORLDS[k_] = type('Three' + w_, (RL.Lot3,), dict(three=tuple(CL[c] for c in w_))); I.FLOOR[k_] = 1 / 3
