# WHAT the table does to her (09:40): two things of ONE table look alike to the eye (cos .76 in the middle, .89 for a quarter of the pairs), two things of two tables not at all (.01): of the eight numbers most say which TABLE it is.  Her sheets answer a look by ((1 + cos) / 2)^2: at .76 whatever is written on one thing stands to .77 on the next as well.  So 'this one is empty' is said of all three (ga, 09:17: again to the emptied one .31, to the only one left .41).  In the rooms of codes things are far apart.
# Here: the eye gets used to what is common to all it sees at this table (as an eye gets used to the light of a room): from every look the running mean of all looks at this table so far is taken away by the part a, then length one.  Played-back true looks, dice of b37.  Beside it: the mean told beforehand (no past needed) ; clean codes with the same gaps (ceiling of the looks).
# Written before: raw eats .48-.49 (any), .49 (always right).  I expect the running mean at a = .9 to give .55 or more ; if not above .52, alikeness is not where the table loses either.
JUST_LOAD = True
import torch; torch.set_num_threads(3)
exec(compile(open('WORK/maker/bench/draft/b26_play.py', encoding='utf-8').read(), 'b26', 'exec'), globals()); go = go_; R0, K_ = ('learn', 16., 0., .1, .25, 0.), dict(own=True, keep='unheard')
Lk, X_ = np.load(HD_ + 'looks29_by_eye.npz'), np.load(HD_ + 'diary_pieces_body_g5_29.npz'); RAW = tables(Lk['tables, same = same thread'].astype(np.float32), X_['near'], X_['nb']); ROOM = Play; on = (RAW.abs().sum(3) > 0).float()
def used(a, cap=48, told=False):      # RAW 64 x tables x 3 x 8
    if told: mu = ((RAW * on[..., None]).sum((0, 2)) / on.sum((0, 2)).clamp(min=1)[:, None])[None].expand(64, -1, -1)
    else:
        m, c, mu = torch.zeros(RAW.shape[1], 8), torch.zeros(RAW.shape[1]), []
        for t in range(64): k = on[t].sum(1); c = c + k; r = (k / c.clamp(min=1)).clamp(min=0) if cap is None else k / torch.minimum(c, torch.full_like(c, float(cap))).clamp(min=1); m = m + r[:, None] * ((RAW[t] * on[t][..., None]).sum(1) / k.clamp(min=1)[:, None] - m); mu.append(m.clone())
        mu = torch.stack(mu)
    return F.normalize(RAW - a * mu[:, :, None], dim=3) * on[..., None]
def alike(Z): return float(torch.cat([(Z[:, :, a] * Z[:, :, b]).sum(2)[(on[:, :, a] * on[:, :, b]) > 0] for a, b in ((0, 1), (0, 2), (1, 2))]).median())
gg = torch.Generator().manual_seed(3); CLEAN = F.normalize(torch.randn(1, RAW.shape[1], 3, 8, generator=gg), dim=3).expand(64, -1, -1, -1) * on[..., None]
for nm, Z in (('running mean, a .9', used(.9)), ('running mean, a .6', used(.6)), ('the mean told beforehand, a .9', used(.9, told=True)), ('clean codes, the same gaps', CLEAN), ('as it is', RAW)):
    Play.TAB = Z; print(f'--- {nm} | two things of one table {alike(Z):.2f}', flush=True)
    for cn, kw in (('any', dict(true_=1 / 3)), ('always right', dict(true_=1.))): say(f'{cn}: PULL, trust from nought', go(R0, **K_, **dict(kw, chat_=.2)))
