"""Two laws of putting down, worn by the present body without a word of the body being changed (12-30 08:25, seat na).   import organs ; organs.wear(J, 'go2+door')     then every ruler that calls J.fresh and J.beat measures the body with them.
   Nothing is learnt by pushing, nobody tells her anything, no numbers of any brain are changed.
   go     when her hand goes elsewhere than she had LEARNT, she doubts all she has learnt of her hands, as much as she had been sure of the wrong thing
   once   as much as she was wrong about this act she takes what she saw for the truth at once (Pearce & Hall 1980: the more surprised, the faster one learns)          go2   both
   door   she notices a door by herself (own_door.py) and puts down the thought, the last look, the sheets, the board and the hands ; whom to trust stays, the names stay"""
import torch, own_door
def doubt(p, st, felt, opts, go=True, once=True, D=8, A=4):      # st[-1]: what she has learnt of her hands, M n act end ; felt: .. where the hand ended (D .. D+A), what it did (D+A .. D+2A)
    M = st[-1].shape[0]; PC0, PC1 = (p['hand.pace'][:, j].sigmoid().view(M, 1, 1, 1) for j in (0, 1)); L0 = p['hand.prior'].view(M, 1, A, A); L0 = L0.softmax(3) if opts & 8 else L0
    a_, e_ = felt[..., D + A:D + 2 * A], felt[..., D:D + A]; did = a_.sum(-1); learnt = (st[-1] * a_[..., None]).sum(2); s = (learnt.amax(-1) - (learnt * e_).sum(-1).clamp(min=0)).clamp(0, 1) * did if go else 0. * did      # how sure she had learnt to be of another end
    row = ((L0 + st[-1]) * a_[..., None]).sum(2); off = (row.amax(-1) - (row * e_).sum(-1)).clamp(0, 1) * did; dv = st[-1] * (1 - s)[..., None, None]      # how wrong she was altogether
    if once: r = PC0 + (1 - PC0) * off[..., None, None]; want = r * (e_[..., None, :] - L0) + (1 - r) * PC1 * dv; dv = torch.where(a_[..., None] > 0, (want - PC0 * (e_[..., None, :] - L0)) / ((1 - PC0) * PC1), dv)      # so that the brain's own step then ends at 'want'
    return (*st[:-1], dv.to(st[-1].dtype))
def wear(J, which, W=8, busy=32., mark=None):
    x = set(which.split('+')) - {'-', ''}; assert x <= {'go', 'once', 'go2', 'door'}, which
    if not hasattr(J, 'bare'): J.bare = (J.fresh, J.beat)
    fresh0, beat0 = J.bare; J.fresh, J.beat = fresh0, beat0; J.worn = S = dict(which=which, sum=0., n=0)
    if not x: return
    go, once, door = bool(x & {'go', 'go2'}), bool(x & {'once', 'go2'}), 'door' in x; lo = J.O1 + J.GV + W; hi = lo + J.Q * J.CUT[-1]
    def fresh(M, n, *a, **k): st = fresh0(M, n, *a, **k); S['new'] = tuple(y.clone() for y in st); S['D'] = own_door.Door(M, n, st[0].device, busy=busy) if door else None; S['parts'] = [(0, None, None), (2, None, None), (1, None, None), (4, None, None), (len(st) - 1, None, None), (5, lo, hi)]; return st
    def beat(p, look, store, lamp, snd, felt, st, opts, *a, **k):
        st = doubt(p, st, felt, opts, go, once) if go or once else st
        if door: am = S['D'].notice(look); st, felt = S['D'].put_down(st, S['new'], S['parts'], felt); S['sum'] += float(am.mean()); S['n'] += 1
        return beat0(p, look, store, lamp, snd, felt, st, opts, *a, **k)
    J.fresh, J.beat = fresh, beat
