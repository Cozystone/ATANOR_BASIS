"""Room 9 (gate 13's playroom, 12-25): names said by a person.  Room 8 (three coloured things, one feeds, which one turns now and then), and somebody who talks.
When the hand has met a thing, its NAME is said at the next look (lamp 0).  Three names a life, sounds never used before.  When the feeding thing has turned, the person calls ONCE at some look: lamp 1 and the name of the thing that feeds now.  Nobody says what a name or a call means, and nothing is paid for listening: only food is.
Right = the first thing the hand goes for at the call.  Counted only if that thing had been named before.  In rearing one call in ten is missing, one life in seven has no voice, in one life in ten the caller names any thing; in seven lives of ten the feeding thing turns at every other touch, and now and then the person calls though nothing has turned: so that being called does not by itself say 'leave this one', and only the name helps (12-25 23:35, after the first rearing had learnt just that).  In the exam every turn is called once, truly."""
import torch, infant2 as I, room8n as R8
from torch.nn import functional as F
from infant2 import DEV, D, K, W
class W9(R8.W8):
    say = None      # None as lived; 'silent' 'shuffled' for the twins
    def start(s):
        super().start(); s.names = 1.4 * F.normalize(torch.randn(s.n, 3, W, generator=s.g, device=DEV), dim=-1); s.told = torch.zeros(s.n, 3, dtype=torch.bool, device=DEV); s.met = torch.full((s.n,), -1, device=DEV); s.call = torch.zeros(s.n, dtype=torch.bool, device=DEV); s.mute = s.r(s.n) < (0. if s.hid else .15); s.liar = s.r(s.n) < (0. if s.hid else .1); s.miss = 0. if s.hid else .1; s.haz = s.haz if s.hid else torch.where(s.r(s.n) < .7, .5, s.haz); s.chat = 0. if s.hid else .15; s.wait = torch.zeros(s.n, dtype=torch.long, device=DEV); s.rough = .25 * s.r(s.n) if not s.hid else torch.full((s.n,), .15, device=DEV)      # no two sayings of a name sound alike (12-26 00:45)
        if s.say == 'silent': s.mute = torch.ones_like(s.mute)
    def sense(s):
        super().sense(); food = (s.role == 0).float().argmax(1); s.call = s.call | (s.r(s.n) < s.chat); now = s.call & (s.wait <= 0); s.wait = s.wait - 1; who = torch.where(s.liar | (s.say == 'shuffled'), s.ri(3, s.n), food); said = torch.where(now, who, s.met); on = (said >= 0) & ~s.mute
        s.sound = 1.4 * F.normalize(s.names[s.i, said.clamp(min=0)] + s.rough[:, None] * torch.randn(s.n, W, generator=s.g, device=DEV), dim=1) * on[:, None]; s.lamp = now.float(); s.told[s.i[on & ~now], said[on & ~now]] = True; s.call = s.call & ~now; s.probe = now & s.told[s.i, food] if s.say != 'silent' else now & s.seen[s.i, food]; s.probe = s.probe & (s.t >= 8); s.met = torch.full_like(s.met, -1)
    def step(s, a):
        old = s.role.clone(); o = s.o; out = super().step(a); e = out[1]; t = e < K; k = o[s.i, e.clamp(max=K - 1)]; s.met = torch.where(t & (s.know[s.i, k] > 0), k, s.met); s.seen[s.i[t], k[t]] = True
        turned = (old != s.role).any(1); s.call = torch.where(turned, s.r(s.n) >= s.miss, s.call); s.wait = torch.where(turned, s.ri(2, s.n), s.wait); return out
    @property
    def seen(s):
        if not hasattr(s, '_seen'): s._seen = torch.zeros(s.n, 3, dtype=torch.bool, device=DEV)
        return s._seen
I.WORLDS['9'] = W9; I.FLOOR['9'] = .5
if __name__ == '__main__':      # price: one who keeps names and what last fed, hand in hand with the room's own slips
    n = 3000
    for say in (None, 'silent', 'shuffled'):
        W9.say = say; w = W9(n, torch.Generator(device=DEV).manual_seed(3), True); w.floor = .2; nm = torch.zeros(n, 3, W, device=DEV); val = torch.zeros(n, 3, device=DEV); last = torch.full((n,), -1, device=DEV); ok = ask = 0.; i = w.i
        for t in range(64):
            w.sense(); q = (w.lamp == 0) & (last >= 0) & (w.sound.abs().sum(1) > 0); nm[i[q], last[q]] = w.sound[q]; c = w.lamp > 0; m = (nm * w.sound[:, None]).sum(2); val = torch.where((c & (m.amax(1) > 1))[:, None], (m > 1).float() * 2 - 1, val)
            sc = (val + .01 * torch.rand(n, 3, device=DEV)).masked_fill(w.know == 0, -9); k = sc.argmax(1); a = (w.o == k[:, None]).float().argmax(1); ok += ((a == w.best) & w.probe).sum().item(); ask += w.probe.sum().item(); role = w.role.clone(); o = w.o.clone(); e = w.step(a)[1]; tk = o[i, e.clamp(max=2)]; last = torch.where(e < K, tk, -1); g = role[i, tk] == 0; val[i, tk] = torch.where(e < K, g * 2. - 1, val[i, tk]); val[(val < 0).all(1)] = 0
        print(f'{say or "true":9s} right at a call {ok / ask:.2f} of {ask / n:.1f} calls a life | alive {w.alive.float().mean().item():.2f}')
