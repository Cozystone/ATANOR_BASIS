"""room P: does it hold BOTH measures of this life?  When the life is over a copy is shown three things alike in every measure but one (values -.5, 0, .5).  Asked for each of the two measures that matter, one at a time.
both: share of lives in which it takes the right thing for the one AND for the other (dice .11; one measure known for sure, the other not: .33; both known: 1)."""
from cheat_P3 import *
import copy
def both(b, n, seed, shows=4):
    got = {}
    def after(being, w, felt, el):
        g = torch.Generator().manual_seed(seed + 5); d = w.dir; k = d.abs().topk(2, 1).indices; i = torch.arange(n); hit = torch.zeros(2, n); real = isinstance(being, Infant)
        for m in range(2):
            for _ in range(shows):
                base = (torch.rand(n, 1, 8, generator=g) * 2 - 1) * .6; look = base.expand(n, 3, 8).clone(); v = torch.tensor([-.5, 0., .5])[torch.rand(n, 3, generator=g).argsort(1)]; look[i[:, None], torch.arange(3)[None], k[:, m][:, None]] = v; x = torch.cat([look.flatten(1), torch.zeros(n, 8), w.store[:, None].float(), torch.zeros(n, 1), felt], 1).float(); c = copy.deepcopy(being)
                a = (c.act(x, el), c.w[:, :3].argmax(1))[1] if real else c.act(x); hit[m] += ((v * d[i, k[:, m]][:, None]).argmax(1) == a).float() / shows
        got['one'], got['two'] = hit.amin(0), hit.amax(0); got['both'] = (hit[0] * hit[1]); got['mean'] = hit.mean(0)
    E.AFTER[0] = after; live([b], rooms([{'P': n}]), seed, HID | GREEDY, floor=.2); E.AFTER[0] = None; se = lambda v: float(v.std()) / math.sqrt(n)
    return dict(both=(float(got['both'].mean()), se(got['both'])), better_known=(float(got['two'].mean()), se(got['two'])), worse_known=(float(got['one'].mean()), se(got['one'])))
if __name__ == '__main__':
    V1 = (1., 0., -1.)
    for k, c in {'one strongest measure, mends the error .2': mk(OneOf, eta=.2, vals=V1), 'one trace against the scene, feelings': mk(Tr, cent=True), 'one trace, mends the error .2': mk(Tr, eta=.2, vals=V1, cent=True), 'two strongest, mends the error .2': mk(OneOf, top=2, eta=.2, vals=V1), 'dice': Place}.items(): say(k, both(c, N, SEED))
    for b in range(4271, 4287, 2): say(f'practice infant {b}', both(infant(b), 2000, SEED))
