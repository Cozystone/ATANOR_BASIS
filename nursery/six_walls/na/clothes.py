"""New clothes for a day that is gone over again in the evening (12-30 09:15, seat na ; the lead asked for it for again.py, wall 1).
Four times the same day is four times the same rooms.  Here a visit comes back in other clothes: the same happenings, the same acts, the same rule, but every shape, colour and sound looks otherwise and the three places have changed seats, the same clothes from the visit's first look to its last.
Given by us: that the day comes back in other clothes.  Not given: which room it is, what counts there, what is good.  The lamp, the belly, what was won or lost and how alive she was stay as they were.
Is the rule really kept?  In the rooms that are drawn every shape, colour and sound is a frame thrown anew for every life, and the hidden measure of w r z is any one of the eight numbers with either sign.  Turning the numbers round inside the shape half, the colour half and the sound, and their signs, gives exactly what another life might have been dealt.
   Crossed hands: act and end change seats together, so a crossing stays a crossing (P W P'), and resting stays resting.      The halves are never mixed (that would teach kinds that are kept closed).
NOT for  H and the home (names that are the same in every life: other clothes would make them lies)  |  D, C, A of childhood (they keep forms apart for the exam that a change of seats could give away).      Use it for the visits of the new kinds only.
     import clothes ; Z2 = clothes.dress(Z, g)      Z as batch() makes it: X a LP adv ret FE mk hand last EL EW [FT ..], numbers laid copies x looks x visits ; g: a generator on the card.  Then with_todays_eyes(Z2, R, LP, ix) as always: LP stays what she thought by day, for that is by what the acts were chosen.
     the clothes are drawn for every visit and are the same for all copies (so that arms can be set side by side) ; every call draws new ones
     clothes.ears(J, p, X, st, OP) -> FT: how much each voice would be heard in these clothes now (else the day's own are taken along)
Family: dreams keep a mind from fitting its few days too closely (Hoel 2021) ; in machines RAD and DrQ (2020), and turning round what a task is told in (many small tasks out of one, meta-learning by augmentation, Rajendran 2020)."""
import torch
NO = set('HDCA'); LAST = {}      # rooms that must not be dressed ; what was drawn last (for the check)
def coat(n, d, g): r = lambda: torch.rand(n, d, generator=g, device=g.device); return r().argsort(1), torch.where(r() < .5, -1., 1.)
@torch.no_grad()
def dress(Z, g, places=True, looks=True, sound=True, kind=''):
    assert not set(kind) & NO, f'{kind}: this room may not be dressed'; X, a, LP, adv, ret, FE, mk, hand, last, EL, EW, *FT = Z; M, T, n = a.shape; assert X.shape == (M, T, n, 51) and (last is None or last.shape[3] == 24); D_ = X.device
    (p1, s1), (p2, s2), (p3, s3) = coat(n, 4, g), coat(n, 4, g), coat(n, 8, g); ix, sg = torch.cat([p1, p2 + 4], 1).to(D_), torch.cat([s1, s2], 1).to(D_); p3, s3 = p3.to(D_), s3.to(D_); q = torch.rand(n, 3, generator=g, device=g.device).argsort(1).to(D_); same = lambda k: torch.arange(k, device=D_).expand(n, k)
    if not looks: ix, sg = same(8), torch.ones_like(sg)
    if not sound: p3, s3 = same(8), torch.ones_like(s3)
    if not places: q = same(3)
    seat = torch.cat([q, torch.full((n, 1), 3, device=D_)], 1); to = seat.argsort(1); LAST.update(to=to, ix=ix, sg=sg)      # seat[j]: the old place that now stands at j (3 = resting, stays) ; to[i]: where the old place i went
    ex = lambda t, *z: t[(None, None) + (slice(None),) * t.dim()].expand(M, T, *t.shape); look = X[..., :24].reshape(M, T, n, 3, 8); Y = X.clone()
    look = look.gather(3, ex(q)[..., None].expand(M, T, n, 3, 8)).gather(4, ex(ix)[:, :, :, None].expand(M, T, n, 3, 8)) * sg[None, None, :, None]; Y[..., :24] = look.flatten(3); Y[..., 24:32] = X[..., 24:32].gather(3, ex(p3)) * s3; Y[..., 34:42] = X[..., 34:42].gather(3, ex(ix)) * sg; Y[..., 42:46] = X[..., 42:46].gather(3, ex(seat)); Y[..., 46:50] = X[..., 46:50].gather(3, ex(seat)); a2 = ex(to).gather(3, a.long()[..., None])[..., 0].to(a.dtype)
    if hand is not None: h = hand.long(); end = torch.stack([(h >> 2 * j) & 3 for j in range(4)], 3); end = ex(to).gather(3, end).gather(3, ex(seat)); hand = sum(end[..., j] << 2 * j for j in range(4)).to(hand.dtype).contiguous()      # who does what j says now is he who did what seat[j] said
    if bool((mk >> 4).any()): tr = torch.stack([(mk.long() >> 4 + j) & 1 for j in range(4)], 3).gather(3, ex(seat)); mk = ((mk & 15).long() + sum(tr[..., j] << 4 + j for j in range(4))).to(mk.dtype).contiguous()
    if last is not None: on = (last != 0).flatten(1).any(1).view(M, 1, 1, 1); last = torch.zeros_like(last); last[:, 1:] = Y[:, :-1, :, :24]; last = (last * on).contiguous()
    return (Y.contiguous(), a2.contiguous(), LP, adv, ret, FE, mk, hand, last, EL, EW, *FT)
@torch.no_grad()
def ears(J, p, X, st, OP):      # the same looks heard with her own ears of today: how much every voice has to say, M T n voices
    out = []; M, T, n = X.shape[:3]
    for t in range(T): x = X[:, t]; st = J.beat(p, x[..., :24].reshape(M, n, 3, 8), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:51], st, OP)[3]; out.append(J.trusted(st).float())
    return torch.stack(out, 1).contiguous()
