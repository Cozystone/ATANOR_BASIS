"""New mixtures of old pieces (12-30 08:50, seat na): the open staircase rooms (three clues together, straight hands) with the hands crossed, as in k p r w.  Who has lived three clues and has lived crossed hands, but never both in one room, meets here two pieces she knows in a mixture she does not.   ROOMFILES=roomLot,roomTie,three_clues,mixed
   ❶ ❷ ❸ ❹ ❺ ❻  =  ㊀ ㊁ ㊂ ㊃ ㊄ ㊅ with crossed hands.   Only rooms of practice; nothing closed is touched."""
import infant2 as I, three_clues
from infant2 import PERMS
def crossed(old, new):
    W = I.WORLDS[old]; assert new not in I.WORLDS
    def start(s): W.start(s); s.wire = PERMS[s.ri(24, s.n)]
    I.WORLDS[new] = type(W.__name__ + 'X', (W,), dict(start=start, eff=lambda s, a: s.wire[s.i, a])); I.FLOOR[new] = 1 / 3
for a, b in zip('㊀㊁㊂㊃㊄㊅', '❶❷❸❹❺❻'): crossed(a, b)
