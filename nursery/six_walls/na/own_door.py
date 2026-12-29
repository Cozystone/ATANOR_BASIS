"""She notices a door by herself (12-30 08:20, seat na ; the lead, 07:56: 'a place she does not know: she puts down what she held for the room before and goes in with an empty mind').   Nobody tells her, nothing is learnt, no list of rooms.
   Three things together make a door:
     new     what stands before her is made of shapes and colours she has not seen just now (every thing is looked at by halves, shape and colour, as the worlds make them ; a new mixture of the same shapes and colours is no new place).   A fading trace, not a list.
     rare    here it is not always so: where everything is changed again and again, one more change is no door.   How often is felt by one number that fades (BUSY looks).   If doors come about once in BUSY looks and in-room changes `busy` times in as many, the chance that this one is a door is 1 / (1 + busy).
     unknown the place organ does not know the place (known = 0 ; where it does, it calls back instead)
   amount = new x hill(rare) x (1 - known): so much of the thought, the last look, the sheets, the board and the map of the hands goes back to how a newborn's stands, and so much of what the hand felt a moment ago is not learnt here (it belongs to the room before).   Whom to trust (the reckoning) and the names (the ear's sheet) stay: seat memory's and my measure, 08:15: only the thought, the sheets and the hands mislead in the next room."""
import torch
hill = lambda x, h, p: x.clamp(0, 1) ** p / (x.clamp(0, 1) ** p + h ** p)
class Door:
    def __init__(s, M, n, dev, halves=((0, 4), (4, 8)), cells=192, tune=.05, fade=.9, busy=32., seed=11):
        g = torch.Generator().manual_seed(seed); s.halves, s.fade, s.keep_ = halves, fade, 1 - 1 / busy; s.R, s.th = [], []
        for a, b in halves: R = torch.randn(cells, b - a, generator=g); R = R / R.norm(dim=1, keepdim=True); x = torch.randn(4000, b - a, generator=g); r = (x / x.norm(dim=1, keepdim=True)) @ R.T; s.R.append(R.to(dev)); s.th.append(r.kthvalue(int(4000 * (1 - tune)), 0).values.to(dev))
        s.just = [torch.zeros(M, n, cells, device=dev) for _ in halves]; s.busy = torch.ones(M, n, device=dev); s.first = torch.ones(M, n, dtype=torch.bool, device=dev); s.amount = torch.zeros(M, n, device=dev)
    def notice(s, look, known=None):      # look M n K 8 -> how much of a door this is, M n
        got, had = 0., 0.
        for j, (a, b) in enumerate(s.halves): x = look[..., a:b].float(); x = x / (x.square().sum(-1, keepdim=True) + .01).sqrt(); c = (x @ s.R[j].T - s.th[j]).clamp(min=0); m = c.sum(-1); got = got + (torch.minimum(c, 2 * s.just[j][:, :, None]).sum(-1) / m.clamp(min=1e-6)).sum(-1); had = had + (m > 1e-6).float().sum(-1); s.just[j] = torch.maximum(s.fade * s.just[j], c.amax(-2))
        new = hill(1 - got / had.clamp(min=1), .5, 6) * (had > 0); new = torch.where(s.first, 0., new); before = s.busy * s.keep_; s.busy = before + new; s.first = s.first & (had == 0); s.new = new; s.amount = new * hill(1 / (1 + before), .5, 4) * (1 if known is None else 1 - known); return s.amount
    def put_down(s, st, fresh, parts, felt=None):      # parts: (which part of the fast memory, from, to) or (which, None, None) ; -> st, felt
        st = list(st); a = s.amount
        for j, u, v in parts:
            w = a.view(*a.shape, *[1] * (st[j].dim() - 2)).to(st[j].dtype)
            if u is None: st[j] = st[j] + w * (fresh[j] - st[j])
            else: x = st[j].clone(); x[:, :, u:v] = x[:, :, u:v] * (1 - w) + w * fresh[j][:, :, u:v]; st[j] = x
        return tuple(st), None if felt is None else felt * (1 - a[..., None])
