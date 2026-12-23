"""U: room D rebuilt so that the third place counts. In D, reaching two places of three and resting otherwise was worth .981 of .995: nothing pushed an infant to find out the last way its hands go.
Changed: hunger only (calm for the first 24 beats, then sharp). Wirings, looks, what pays: room D's. The exam (hid) is room D's own, unchanged."""
import infant2 as I
class WU(I.WD):
    calm, sharp = .03, .10
    def sense(s):
        super().sense()
        if not s.hid: s.drain = s.calm if s.t < 24 else s.sharp
I.WORLDS['U'] = WU; I.FLOOR['U'] = I.FLOOR.get('D', 0)
