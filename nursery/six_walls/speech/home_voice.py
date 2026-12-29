"""Her own throat, on COPIES of the child who lives at home (12-30, speech).  python home_voice.py TAG [COPIES] [LIFE]      processor only.
The same as home_mouth.py, but nothing is said in numbers any more: beside each word's eight numbers the sound sheet keeps the shape her ear made of it (128 numbers), written by the same hand (same keys, same firmness, nothing learnt anew).
When she calls, that shape is sung by voice.py into a real sound wave (one try, no second hearing), and whoever listens has only the wave: it goes through an ear and is a name only if it comes near one (cos > .6)."""
import os, sys, json, time; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; HERE = os.path.dirname(os.path.abspath(__file__)); TAG = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 96; sys.argv = [sys.argv[0], TAG, str(N)] + sys.argv[3:4]; sys.path.insert(0, HERE)
import home_mouth as H, voice as Vo, torch, numpy as np, glob, re; from torch.nn import functional as F; M, Ea = H.M, H.Ea; torch.set_grad_enabled(False)
FS = [(int(re.search(r'_w(\d+)_', f)[1]), f) for f in sorted(glob.glob('body/ear/v2_w*_p*.wav'))]; RAW = [Vo.raw(Ea.load(f)) for _, f in FS]; USUAL = np.mean([r[1] for r in RAW], 0); SIZE = float(np.mean([np.linalg.norm(r[0]) for r in RAW])); FULL = torch.tensor(np.stack([np.stack([Ea.shape(Ea.load(f)) for w, f in FS if w == k]) for k in range(12)]), dtype=torch.float32); MIX8 = torch.tensor(Ea.MIX[:, :8], dtype=torch.float32)
class Voice(H.Home):
    def __init__(s, *a, **k): super().__init__(*a, **k); s.full = torch.zeros(s.n, 128); s.off = (20 * H.M0 + 60 * H.Z['mean'].mean(0)) / 80; s.th = Vo.Throat(USUAL, SIZE)
    def say(s, k, heard=True):
        if not heard: s.full = torch.zeros(s.n, 128); return torch.zeros(s.n, 8)
        on = k >= 0; j = k.clamp(min=0); q = s.ri(9, s.n); s.full = FULL[H.WID[j], q] * on[:, None]; x = H.V[H.WID[j], q]; s.count[s.i[on], j[on]] += 1; s.mean[s.i[on], j[on]] += (x[on] - s.mean[s.i[on], j[on]]) / s.count[s.i[on], j[on]].clamp(max=20)[:, None]; return 1.4 * F.normalize(x - (20 * H.M0 + 60 * s.mean.mean(1)) / 80, dim=1) * on[:, None]
def live(net, n, seed, way, keepwave=0):
    g = torch.Generator().manual_seed(seed); w = Voice(n, g, plan='exam', way=way); T = w.t2 + 24; z, S = net.born(n); L = torch.zeros(n, 128, M.PM); Z = {q: [] for q in ('v', 'heard', 'food', 'store', 'held')}; waves = []; near = []
    for t in range(T):
        on = w.sense(); full = w.full * on[:, None]; fl = w.felt[:, :8]; tch = (fl.abs().sum(1) > 0).float(); _, z = net.cell(w.x[None], z); k = M.nrm(torch.tanh(net.key(fl))) * tch[:, None]; gt = (net.gate(torch.cat([z[0], on[:, None], tch[:, None]], 1)).sigmoid()[:, 0] * on)
        L = L * net.keep.sigmoid() + (gt[:, None] * (full - (L @ k[..., None])[..., 0]))[..., None] * k[:, None]; S, _, r, e, n_ = net.sheet(S, z[0], w.snd, on, fl, tch, w.look, w.lg); j = torch.multinomial(e.softmax(1), 1, generator=g)[:, 0]; _, wh, _ = net.out(z[0], r, w.priv, n_, j); v = (torch.rand(n, generator=g) < wh.sigmoid()).float(); y = torch.zeros(n, 8); kj = M.nrm(torch.tanh(net.key(w.look[w.i, j]))); m = (L @ kj[..., None])[..., 0]
        for i in torch.where(v > 0)[0].tolist():
            c = m[i].numpy().astype(float); size = np.linalg.norm(c); x = w.th.sing(c / size if size > 1e-6 else c); h = Ea.shape(x) if size > 1e-6 else None      # nothing kept, nothing to sing
            if h is None: continue
            y[i] = 1.4 * F.normalize(torch.tensor(h, dtype=torch.float32) @ MIX8 - w.off, dim=0)
            if i < keepwave: waves.append((i, t, x))
        food, store, held = w.food.clone(), w.store.clone(), w.held.clone(); w.step(v, y); [Z[q].append(a) for q, a in zip(Z, (v, w.heard_as, food, store, held))]
    return {q: torch.stack(a) for q, a in Z.items()}, w, waves
if __name__ == '__main__':
    net = M.Mouth(); net.load_state_dict(torch.load(os.path.join(HERE, f'mouth_{TAG}.pt'), map_location='cpu')); R = {}
    for way in ('true', 'mixed', 'nobody'):
        t0 = time.time(); Z, w, waves = live(net, N, 5, way, keepwave=N if way == 'true' else 0); b = w.t2; v, h = Z['v'][b:], Z['heard'][b:]; first = torch.where(v > 0, torch.arange(24)[:, None].expand(24, N), 99).amin(0); did = first < 99; fh = h[first.clamp(max=23), w.i]; new = Z['food'][b]; sel = w.at_new; q = lambda m: round(float(m[sel].float().mean()), 3); R[way] = dict(found=round(float(sel.float().mean()), 3), called=q(did), first_call=dict(new_food=q(did & (fh == new)), old_food=q(did & (fh == w.old)), other=q(did & (fh >= 0) & (fh != new) & (fh != w.old)), not_understood=q(did & (fh < 0))), all_calls_understood=round(float((h[v > 0] >= 0).float().mean()), 3), belly_end=round(float(Z['store'][-1][sel].mean()), 3)); print(way, R[way], f'{time.time() - t0:.0f}s', flush=True)
        if waves:      # the first call of every copy, heard by another kind of listener (judge.py)
            import judge2 as Q; name = {0: 0, 1: 1, 2: 3}; firsts = {}; [firsts.setdefault(i, (t, x)) for i, t, x in waves if t >= b]; ok = {k: [] for k in ('the voice she grew up with', 'another voice only')}
            for i, (t, x) in firsts.items(): c = Q.Q.cep(x); [ok[k].append(Q.near(c, bk, [0, 1, 3]) == name[int(new[i])]) for k, bk in (('the voice she grew up with', Q.B2), ('another voice only', Q.Q.BOOK))]
            R['other listeners'] = {k: round(float(np.mean(a)), 3) for k, a in ok.items()}; print('the first call heard as the name of the new food by a listener who is not her ear:', R['other listeners'], 'of', len(firsts), 'chance .33', flush=True); [Vo.save(os.path.join(HERE, f'call_{i}_{t}.wav'), x) for i, (t, x) in list(firsts.items())[:6]]; print('names called for:', [['moloo', 'keeto', 'bola'][int(new[i])] for i in list(firsts)[:6]])
    json.dump(R, open(os.path.join(HERE, f'home_voice_{TAG}.json'), 'w'), indent=1)
