"""(ga, wall 3, 12-30 03:41; put here by seat life)  '"'  two of the three feed alike and nothing ever moves: the home gives no reason to prefer one of them"""
import torch, home_room as H, infant2 as I
class Pair(H.Home):
    HAZ = 0.
    def see(s): H.Home.see(s); s.v = torch.where(s.role.gather(1, s.o) < 2, .3, -.1)
assert '"' not in I.WORLDS; I.WORLDS['"'] = Pair; I.FLOOR['"'] = .5
