"""Two rooms between G (teaches at once: .83 of the lived far pairs after .12M lives) and W (teaches nothing by .4M), to find which change stopped the learning. Exams: room G's own.
a: W, but the stakes stay the same all life (far pairs pay and cost like neighbours, hunger never sharpens).
b: W, but a wrong touch among neighbours costs as much as a right one gives (as in G); the end is still sharp."""
import torch, infant2 as I, roomsW
class Wa(roomsW.WW): big, hunger = .15, .04
class Wb(roomsW.WW):
    def sense(s):
        super().sense()
        if not s.hid and s.t < s.turn: s.v = torch.where(s.v < 0, s.v * 2, s.v)
I.WORLDS['a'], I.WORLDS['b'] = Wa, Wb; I.FLOOR['a'] = I.FLOOR['b'] = .5
