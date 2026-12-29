"""A home with a load (12-30 06:00, seat life; the lead's word of 05:45, after step 2 of walls/checks/design_mesh.json and the ring in audit/mesh/voice_loop4.py), beside home_room.py.
In the home as it was, mouth, name and ear could be cut one by one and nothing was missed: the gears turned without a load.  Here is one thing she cannot do alone: open a glass.
  When food has moved, one time in SHARE it stands under a glass from then on.  She sees it as ever; her hand slides off (she feels that she touched nothing).
  Whoever hears a name he understands (cos over .6 to one of the three names as her own ear has them) comes, lifts the glass from what was NAMED, and stays STAY looks.  While he is there he tells every move of food at the next look, with the lamp and by name, and what he tells is true.  He never comes for anything else, brings nothing, and gives nothing for being pleased.
  Nobody comes: the glass slides off by itself after LONG looks, so that a mute child goes hungry and does not starve.
  'ㄷ'  the whole       'ㄹ'  her mouth is stopped       'ㅊ'  she may speak, nobody ever comes       'ㅋ'  he comes and lifts, and tells nothing       'ㅌ'  he comes for the words of her twin in 'ㄷ' (the first for the first and so on), not for hers: as many visits, liftings and true words, and none of her doing
Red, blue, yellow lie where they lie, as at home, and every touch is named.  Belly BELLY a look, food moves at one touch in 1/HAZ: the belly as at home, food moving as at the slow end of childhood (nursery/room8n.py: one touch in 4-16).
Whoever walks it calls  w.hear(said, sound)  after the mind has thought and before the hand acts; w.held (never), w.mute, w.und as in home_arms.py, w.named: what he understood.   For prices the numbers can be set from outside: LOAD='BELLY=.05 HAZ=.1 SHARE=.5 LONG=40 STAY=64'."""
import os, torch, home_room as H, infant2 as I
from infant2 import DEV, K
from torch.nn import functional as F
class Load(H.Home):
    HAZ, BELLY, SHARE, LONG, STAY = 1 / 16, .05, .5, 100, 64      # 06:03, priced with the frozen child, 12 lives each (load_price_1.txt): the belly as at home, .05, and a glass that stays: whole .97, mute .65.  The design's belly .10 with 40 looks of glass: .91 and .65.  So it is the glass that weighs, not hunger
    SPEAKS, COMES, TELLS, TWIN, WORDS, SAYS = True, True, True, False, [None], True; STILL, COME = True, 0      # STILL=0: the three things lie elsewhere at every look, as in the design; COME: he needs so many looks to come.   SAYS: on lifting the glass he says at the next look, once, with the lamp, what stands there (it is always what feeds): so she notices that it was opened (ga, 05:50)
    KEEP = H.Home.KEEP + ('under', 'left', 'near', 'told', 'came_', 'lifted')
    mute = property(lambda s: not s.SPEAKS)
    held = property(lambda s: torch.zeros(s.n, dtype=torch.bool, device=DEV))
    def start(s): super().start(); z = lambda *k, t=torch.long: torch.zeros(s.n, *k, dtype=t, device=DEV); s.under, s.told, s.left, s.near, s.came_, s.lifted, s.named, s.und, s.lift, s.telling = z(3, t=torch.bool), z(t=torch.bool), z(), z(), z(), z(), z(), z(t=torch.bool), z(t=torch.bool), z(t=torch.bool); s.drain = torch.full((s.n,), float(s.BELLY), device=DEV); s.stay[:] = bool(s.STILL)
    def sense(s): s.do('call', s.role.argmin(1), s.told); s.telling = s.told; s.told = torch.zeros_like(s.told); super().sense()
    def names(s): kn = (s.heard > 0).float(); c = s.heard.sum(1).clamp(max=60).float()[:, None]; off = (20 * H.Home.M0 + c * (s.mean * kn[..., None]).sum(1) / kn.sum(1, keepdim=True).clamp(min=1)) / (20 + c); return F.normalize(H.Home.V.mean(1)[None] - off[:, None], dim=2)
    def hear(s, said, sound):      # said: n (0 1), sound: n x 8.  What she says works at once: the hand that goes out at this very look finds the thing open
        c = torch.einsum('nd,nkd->nk', F.normalize(sound, dim=1), s.names()); s.named = c.argmax(1); s.und = (said > 0) & (c.amax(1) > .6); s.lift = torch.zeros_like(s.und)
        best, act = s.named, s.und
        if type(s) is Load: Load.WORDS[0] = (best, act)
        if s.TWIN: b_, a_ = Load.WORDS[0] or (best, act & False); r = torch.arange(s.n, device=DEV) % len(b_); best, act = b_[r], a_[r]
        act = act & s.COMES; s.near = torch.where(act, s.STAY, s.near); s.came_ = s.came_ + act; s.lift = act & s.under[s.i, best]; s.lifted = s.lifted + s.lift; s.under = s.under & ~(s.lift[:, None] & (torch.arange(3, device=DEV)[None] == best[:, None]))
    def eff(s, a): return torch.where((a < K) & s.under[s.i, s.o[s.i, a.clamp(max=K - 1)]], K, super().eff(a))
    def step(s, a):
        out = super().step(a); new = s.role.argmin(1); t = s.turned; put = t & (s.r(s.n) < s.SHARE); s.under = torch.where(t[:, None], put[:, None] & (torch.arange(3, device=DEV)[None] == new[:, None]), s.under); s.left = torch.where(put, s.LONG, s.left - 1); s.under = s.under & (s.left > 0)[:, None]
        s.near = (s.near - 1).clamp(min=0); s.told = t & (s.near > 0) & s.TELLS | s.lift & bool(s.SAYS); s.lift = torch.zeros_like(s.lift); return out
class Mute(Load): SPEAKS = False
class Alone(Load): COMES = False
class Untold(Load): TELLS = False
class Twin(Load): TWIN = True
for x_ in os.environ.get('LOAD', '').split(): setattr(Load, x_.split('=')[0], type(getattr(Load, x_.split('=')[0]))(float(x_.split('=')[1])))
for k_, c_ in (('ㄷ', Load), ('ㄹ', Mute), ('ㅊ', Alone), ('ㅋ', Untold), ('ㅌ', Twin)): assert k_ not in I.WORLDS, k_; I.WORLDS[k_] = c_; I.FLOOR[k_] = .5
