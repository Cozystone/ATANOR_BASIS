# What the changing looks cost her at the true table (played back, b26): eating between calls, and coming when called, if every thing were seen as it is | steadied by the thread it hangs on (nobody told) | always with its own mean look (told) | that, and never unseen.
JUST_LOAD = True
exec(compile(open('WORK/maker/bench/draft/b26_play.py', encoding='utf-8').read(), 'b26', 'exec'), globals())
ns_ = dict(np=np, U=lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)); s_ = open(S0 + 'maker/ear/steady_np.py', encoding='utf-8').read(); exec(s_[s_.index('class Threads:'):s_.index("po = d['pushed']")], ns_); U1 = ns_['U']
def steadied(d, cap=40):
    near, nb, XY, po, e_ = d['near'], d['nb'], d['XY'].astype(np.float32), d['pushed'], d['e']; T_, N_ = nb.shape; ok_ = np.arange(3)[None, None] < nb[:, :, None]; a, b = [], []
    for j in range(3): t_, i_ = np.where((near[:, :, j] >= 0) & ok_[:, :, j]); a.append(po[t_, i_, near[t_, i_, j], :2]); b.append(XY[t_, i_, j])
    Q_ = lambda q: np.stack([np.ones(len(q)), q[:, 0], q[:, 1], q[:, 0] * q[:, 1], q[:, 0] ** 2, q[:, 1] ** 2], 1); W_ = np.linalg.lstsq(Q_(np.concatenate(a)), np.concatenate(b), rcond=None)[0]; SP = (Q_(po[..., :2].reshape(-1, 2)) @ W_).reshape(T_, N_, 3, 2).astype(np.float32); z = U1(d['look'].astype(np.float32)); out = np.zeros_like(z)
    for i in range(N_):
        for v in range(T_ // 64):
            th = ns_['Threads'](cap=cap)
            for t in range(v * 64, v * 64 + 64):
                m = nb[t, i]; went = None
                if t > v * 64 and e_[t - 1, i] < 3: j = e_[t - 1, i]; k = near[t - 1, i, j]; went = (XY[t - 1, i, j], SP[t, i, k]) if k >= 0 else None
                out[t, i, :m] = th.see(t, XY[t, i, :m], z[t, i, :m], went)[1]
    return out
D1 = np.load(HD_ + 'diary_body_g5_23.npz'); D2 = np.load(HD_ + 'diary_pieces_body_g5_29.npz'); asis = torch.cat([tables(d['look'].astype(np.float32), d['near'], d['nb']) for d in (D1, D2)], 1); st_ = tables(steadied(D2), D2['near'], D2['nb']); on2 = asis[:, 160:]; told = F.normalize(on2.sum(0, keepdim=True), dim=3).expand(64, -1, -1, -1); seen = (on2.abs().sum(3, keepdim=True) > 0).float()
ROOM = Play
for name, Z_ in (('as it is seen (dice 29)', on2), ('steadied by its thread', st_), ('always its own mean look (told)', told * seen), ('that, and never unseen', told)):
    Play.TAB = Z_; say(f'{name} | the brain alone, caller ALWAYS right', go(('fixed', 0.), true_=1.)); say(f'{name} | the brain hears the call, sheet wholly', go(('fixed', 1000.), true_=1.)); say(f'{name} | trust learnt, her own mind, 32', go(('learn', 32., 1.2, .1, .25), own=True, true_=1.))
