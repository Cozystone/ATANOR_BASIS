"""seat maker, 12-30, wall 4: a small ear.  The very same little net and the very same rule as the eye's: what I am following is the same thing a moment later.  For the ear that is: when the same thing is touched again its name is said again, by whoever is there; so two sayings that go with one thing are one word.
A saying -> a picture of its sound (24 heights of pitch x 24 parts of its length, loudness of each part taken off by half) -> eight numbers of length one.
python hear.py learn STEPS DICE -> ear_DICE.pt      python hear.py exam WAYS..
Exam: 24 words never used in learning, said by 14 people never heard in learning.  Three words heard once each, by three people; one is said again by a fourth: which was it?  (guess .33)"""
import sys, os, time, numpy as np, torch, torch.nn as nn; from torch.nn import functional as F
HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/'; sys.path.append(HERE + '../../nursery/body'); import ear as E; DEV = 'cuda' if torch.cuda.is_available() and os.environ.get('CPU') != '1' else 'cpu'
CUT = os.environ.get('CUT', '')      # CUT=2: sayings cut by align.py, which never looks whether two of them are alike; the 24 exam words drawn by lot (12-30 05:20)
SIDE = 24; WARM, DROP = float(os.environ.get('WARM', .15)), float(os.environ.get('DROP', .2))
def bank(): mel = lambda f: 2595 * np.log10(1 + f / 700); inv = lambda m: 700 * (10 ** (m / 2595) - 1); e = inv(np.linspace(mel(120), mel(7000), SIDE + 2)); f = np.fft.rfftfreq(512, 1 / 16000); return np.stack([np.clip(np.minimum((f - a) / (b - a), (c - f) / (c - b)), 0, None) for a, b, c in zip(e, e[1:], e[2:])])
BANK = bank()
def picture(x):      # a saying (16000 a second) -> frames x 24 bands
    x = np.append(x[0], x[1:] - .95 * x[:-1]).astype(np.float32); n = 1 + max(0, len(x) - 512) // 160; i = np.arange(512)[None] + 160 * np.arange(n)[:, None]; return np.log((np.abs(np.fft.rfft(x[i] * np.hanning(512).astype(np.float32), axis=1)) ** 2) @ BANK.T + 1e-6).astype(np.float32)
def sounds():
    f = HERE + f'pictures{CUT}.npz'
    if not os.path.exists(f):
        Z = np.load(HERE + f'words{CUT}.npz'); wav, n = Z['wav'], Z['n']; P = np.zeros((len(n), 88, SIDE), np.float32); L = np.zeros(len(n), int)
        for j in range(len(n)): b = picture(wav[j, :max(n[j], 1600)] / 32768.); L[j] = len(b); P[j, :len(b)] = b[:88]
        np.savez(f, P=P, L=np.minimum(L, 88), word=Z['word'], who=Z['who'], good=Z['good'], names=Z['names'])
    Z = np.load(f); P, L, W, WHO, good, names = (Z[k] for k in ('P', 'L', 'word', 'who', 'good', 'names')); often = np.bincount(W, minlength=len(names)); ex = np.load(HERE + f'false{CUT}.npz')['exam'] if CUT else np.array([w for w in np.argsort(-good) if often[w] >= 20][:24]); people = np.unique(WHO); quiet = np.random.default_rng(4).permutation(people)[:14]; return torch.from_numpy(P), torch.from_numpy(L), torch.from_numpy(W), torch.from_numpy(WHO), torch.from_numpy(np.isin(W, ex)), torch.from_numpy(np.isin(WHO, quiet)), names, ex
def lay(P, L, g=None):      # -> n x 1 x 24 x 24; in learning the ends slip, the speed bends, the throat is longer or shorter
    n = len(P); r = (lambda *z: torch.rand(*z, generator=g)) if g else None; a = 3 + (r(n) * 8 - 4 if g else torch.zeros(n)); b = L - 5 + (r(n) * 8 - 4 if g else 0); t = torch.linspace(0, 1, SIDE)[None].expand(n, -1); t = t ** (.8 + .45 * r(n, 1)) if g else t; at = a[:, None] + (b - a)[:, None] * t; h = torch.arange(SIDE)[None].float().expand(n, -1); h = (h * (.9 + .2 * r(n, 1)) + 1.5 * (r(n, 1) - .5)) if g else h
    grid = torch.stack([(h[:, None].expand(n, SIDE, SIDE) + .5) / SIDE * 2 - 1, (at[:, :, None].expand(n, SIDE, SIDE) + .5) / P.shape[1] * 2 - 1], 3); x = F.grid_sample(P[:, None], grid, padding_mode='border', align_corners=False)[:, 0]; x = x - x.mean(2, keepdim=True); x = x - .5 * x.mean(1, keepdim=True)
    if g: x = x + .5 * r(n, 1, 1) * torch.randn(x.shape, generator=g)
    return (x / x.flatten(1).std(1)[:, None, None])[:, None]
class Ear(nn.Module):
    def __init__(s, out=8): super().__init__(); s.see = nn.Sequential(nn.Conv2d(1, 16, 5, 2, 2), nn.GELU(), nn.Conv2d(16, 32, 3, 2, 1), nn.GELU(), nn.Conv2d(32, 48, 3, 2, 1), nn.GELU(), nn.Flatten(), nn.Dropout(DROP), nn.Linear(432, 64), nn.GELU(), nn.Linear(64, out)); s.even = nn.BatchNorm1d(out, affine=False, momentum=.02)
    def forward(s, x): return F.normalize(s.even(s.see(x)), dim=1)
TRY = os.environ.get('TRY') == '1'      # choosing between ways of learning: thirty of the learning words are kept back and only they judge; the exam's words are not looked at
def KEPT(W, ex): n = np.bincount(W[~ex]); c = np.where(n >= 14)[0]; return np.random.default_rng(5).permutation(c)[:30]
def learn(steps, dice):
    P, L, W, WHO, ex, quiet, names, _ = sounds(); ok = ~ex & ~quiet; keep = torch.from_numpy(np.isin(W.numpy(), KEPT(W.numpy(), ex.numpy()))) if TRY else torch.zeros_like(ex); ok = ok & ~keep; hold = keep & quiet; HP, HL, HW = P[hold], L[hold], W[hold]; P, L, W, WHO = P[ok], L[ok], W[ok], WHO[ok]; by = [torch.where(W == w)[0] for w in W.unique()]; by = [b for b in by if len(b) >= 2]; torch.manual_seed(dice); g = torch.Generator().manual_seed(dice); ear = Ear().to(DEV); torch.save({k: v.clone().cpu() for k, v in ear.state_dict().items()}, HERE + f'born_{dice}.pt'); opt = torch.optim.AdamW(ear.parameters(), 3e-3, weight_decay=.02); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps); t0 = time.time(); print('learning from', len(W), 'sayings of', len(by), 'words by', len(WHO.unique()), 'people'); m_ = 0; n = min(128, len(by))
    for u in range(1, steps + 1):
        k = torch.randperm(len(by), generator=g)[:n]; q = torch.stack([by[i][torch.randperm(len(by[i]), generator=g)[:2]] for i in k]); z = ear(lay(P[q.T.reshape(-1)], L[q.T.reshape(-1)].float(), g).to(DEV)); s = z @ z.T / WARM; s.fill_diagonal_(-1e9); y = torch.cat([torch.arange(n) + n, torch.arange(n)]).to(DEV); loss = F.cross_entropy(s, y); opt.zero_grad(); loss.backward(); opt.step(); sch.step(); m_ = m_ * .98 + .02 * float((s.argmax(1) == y).float().mean()) if u > 1 else 0
        if u % (steps // 5) == 0: print(time.strftime('%T'), 'step', u, f'loss {float(loss.detach()):.2f} finds the other saying among {2 * n - 1}: {m_:.3f}', round(time.time() - t0), 's', flush=True)
    ear.eval()
    if TRY:
        with torch.no_grad(): z = ear(lay(HP, HL.float()).to(DEV)).cpu(); G = z @ z.T; r = np.random.default_rng(3); w_ = HW.numpy(); u_ = [x for x in np.unique(w_) if (w_ == x).sum() >= 2]; h = []
        for _ in range(4000): a = r.permutation(len(u_))[:3]; i = r.permutation(np.where(w_ == u_[a[0]])[0])[:2]; o = [r.choice(np.where(w_ == u_[x])[0]) for x in a[1:]]; h.append(G[i[0], i[1]] > max(G[i[1], o[0]], G[i[1], o[1]]))
        print('TRY dice', dice, 'steps', steps, 'warm', WARM, 'drop', DROP, '| words kept back, people never heard: right of three %.3f' % np.mean(h), len(u_), 'words', len(w_), 'sayings', flush=True); return
    torch.save({k: v.cpu() for k, v in ear.state_dict().items()}, HERE + f'ear_{dice}.pt')
@torch.no_grad()
def codes(how):
    P, L, W, WHO, ex, quiet, names, _ = sounds(); X = lay(P, L.float()); ok = ~ex & ~quiet
    if how == 'december':
        Z = np.load(HERE + f'words{CUT}.npz'); wav, n_ = Z['wav'], Z['n']; some = np.where(ok.numpy())[0][::9]; Y = np.zeros((len(W), 128))
        for j in [*some, *np.where(ex.numpy())[0]]: y = E.shape(wav[j, :max(n_[j], 2000)] / 32768.); Y[j] = 0 if y is None else y
        return F.normalize(torch.from_numpy((Y - Y[some].mean(0)) @ E.MIX[:, :8]).float(), dim=1)
    if how == 'whole picture': x = X.flatten(1); return F.normalize(x - x[ok].mean(0), dim=1)
    if how == 'eight straight lines': x = X.flatten(1); mu = x[ok].mean(0); U, S, V = torch.pca_lowrank(x[ok] - mu, 8, center=False); return F.normalize((x - mu) @ V / S, dim=1)
    if how == 'pitch only': x = lay(P, L.float())[:, 0]; m = P.sum(1) / L[:, None]; m = m - m.mean(1, keepdim=True); mu = m[ok].mean(0); return F.normalize((m - mu) @ torch.linalg.qr(torch.randn(SIDE, 8, generator=torch.Generator().manual_seed(1)))[0], dim=1)
    e = Ear(); e.load_state_dict(torch.load(HERE + how, weights_only=True))
    if 'born' in how: e.train(); e.even.momentum = None; e(X[ok][:3000])
    e.eval(); return torch.cat([e(x) for x in X.split(1000)])
def exam(ways):
    P, L, W, WHO, ex, quiet, names, exw = sounds(); print(time.strftime('%F %T'), 'exam words', ' '.join(names[exw]), '| sayings of them by people never heard', int((ex & quiet).sum()))
    for how in ways:
        z = codes(how); r = []
        for who in (quiet, ~quiet):
            i = torch.where(ex & who)[0]; g = np.random.default_rng(7); wi, pi = W[i].numpy(), WHO[i].numpy(); by = {x: np.where(wi == x)[0] for x in exw}; pool = [x for x in exw if len(set(pi[by[x]])) >= 2]; G = (z[i] @ z[i].T).numpy(); hit, own, oth = [], [], []
            for _ in range(6000):
                w = [pool[k] for k in g.permutation(len(pool))[:3]]; a = [by[x][g.integers(len(by[x]))] for x in w]; b = by[w[0]][pi[by[w[0]]] != pi[a[0]]]
                if not len(b): continue
                v = G[a, b[g.integers(len(b))]]; hit.append(int(v.argmax()) == 0); own.append(v[0]); oth.append(v[1])
            r.append(f'{np.mean(hit):.3f} (to itself {np.mean(own):.2f}, to others {np.mean(oth):.2f})')
        print(f'{how:22s} never-heard people {r[0]} | people heard in learning (other words) {r[1]}', flush=True)
if __name__ == '__main__': learn(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == 'learn' else exam(sys.argv[2:])
