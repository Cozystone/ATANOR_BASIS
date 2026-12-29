"""My own attempts to break the mouth that pictures (absent_a), on copies of the home child.   python breakown.py TAG [COPIES]
1 the last thing that fed her is not the last thing named or touched: after the food was found, another thing is put in her hand last (it does not feed).   2 long hold: does the picture last 10, 30, 60, 120 looks under other things seen?   3 the belly full."""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); TAG, N = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 96; sys.argv = ['x', 'c', str(N)]; sys.path.insert(0, HERE)
import home_mouth as H, torch; sys.argv = ['x', 'none']; import absent as A; from torch.nn import functional as F; torch.set_grad_enabled(False); torch.set_num_threads(4); M = A.M
class HomeA(H.Home, A.Room3): hide = 'food'
net = A.Mouth3(); net.load_state_dict(torch.load(os.path.join(HERE, f'absent_{TAG}.pt'), map_location='cpu'))
def first(Z, w, frm):
    h, v, food = Z['heard'][frm:], Z['v'][frm:] > 0, Z['food'][frm:]; n = v.shape[1]; i = torch.arange(n); at = torch.arange(len(v))[:, None].expand_as(v); f = torch.where(v, at, 999).amin(0); did = f < 999; f = f.clamp(max=len(v) - 1); hh = h[f, i]; fd = food[f, i]; return dict(called=round(float(did.float().mean()), 2), food=round(float((did & (hh == fd)).float().mean()), 3), other=round(float((did & (hh >= 0) & (hh != fd)).float().mean()), 3), not_understood=round(float((did & (hh < 0)).float().mean()), 3))
class Wait(HomeA):      # in arms, but her mouth is stopped for the first WAIT looks: does what she pictured last?
    wait = 0
    def step(s, v, y): return super().step(v * (s.t >= s.t2 + s.wait), y)
for wait in (0, 15, 40, 80):
    Wait.wait = wait; g = torch.Generator().manual_seed(9); Z, w = A.live(net, N, g, T=HomeA.t2 + wait + 24, plan='exam', way='true', room=Wait); print('mouth stopped for', wait, 'looks in arms, then the first call:', first(Z, w, w.t2 + wait), flush=True)
class Hand(HomeA):      # just before the arms three looks with another thing put into her hand: it does not feed
    def step(s, v, y):
        o = super().step(v, y)
        if s.t2 - 3 <= s.t - 1 < s.t2 and s.t - 1 >= s.t1: k = (s.food + 1) % 3; look = s.base[s.i, k]; s.felt = torch.cat([look, s.felt[:, 8:16] * 0 + F.one_hot((s.o == k[:, None]).long().argmax(1), 4).float().repeat(1, 2), torch.full((s.n, 1), -.5)], 1)
        return o
g = torch.Generator().manual_seed(9); Z, w = A.live(net, N, g, T=HomeA.t2 + 24, plan='exam', way='true', room=Hand); print('another thing put in her hand three times just before the arms:', first(Z, w, w.t2), flush=True)
