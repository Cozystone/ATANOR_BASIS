"""seat maker, 12-30 05:50: the ear is the narrow place of the whole line (codes, four births: straight-line ear .47, a perfect ear .72, deaf .27).  A second road that needs no scissors, no text, no word: the rule of the eye told to the ear.
   What I hear is the same thing when ANOTHER MOUTH says it.
Another mouth is made by us out of the same sound: a longer or shorter throat (the whole picture of heights stretched by up to a fifth), quicker or slower speech, another room (a tilt over the heights), a little noise, an edge cut a little earlier or later.  Pieces are cut at random out of five hours of people reading (LibriSpeech dev-clean, the 26 people of one_ear.py); the other pieces, most of them of the same person, are not the same.
Beside it a variant that also hears, as the child does at the table, the name of the same thing from different people: the 18 words and 100 people to live with of Speech Commands (never the 17 words and 60 people of the exam).
Line written before (05:50): on the exam words and people (right of three, guess .33) .05 above the eight straight lines (.683), that is .733; and then the whole line in codes above .45 in all four births.  Else the straight lines stay."""
import os, sys, glob, time, numpy as np, torch, torch.nn as nn; from torch.nn import functional as F
HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/'; BANDS, PARTS = 40, 24
def bank(): mel = lambda f: 2595 * np.log10(1 + f / 700); inv = lambda m: 700 * (10 ** (m / 2595) - 1); e = inv(np.linspace(mel(100), mel(7600), BANDS + 2)); f = np.fft.rfftfreq(512, 1 / 16000); return np.stack([np.clip(np.minimum((f - a) / (b - a), (c - f) / (c - b)), 0, None) for a, b, c in zip(e, e[1:], e[2:])]).astype(np.float32)
BANK = bank(); WIN = np.hanning(400).astype(np.float32)
def heights(x):      # sound -> frames (100 a second) x 40 heights, log
    x = np.append(x[0], x[1:] - .95 * x[:-1]).astype(np.float32); n = 1 + max(0, len(x) - 400) // 160; x = np.pad(x, (0, max(0, 400 - len(x)))); i = np.arange(400)[None] + 160 * np.arange(n)[:, None]; return np.log(np.abs(np.fft.rfft(x[i] * WIN, 512, axis=1)).astype(np.float32) ** 2 @ BANK.T + 1e-6)
def alone(b): l = b.max(1); on = np.where(l > max(l.max() - 7, np.percentile(l, 10) + 1.5))[0]; return (0, len(b)) if len(on) < 8 else (max(0, on[0] - 2), min(len(b), on[-1] + 3))      # where the sound is, by loudness only
class Ear(nn.Module):
    def __init__(s, out=8): super().__init__(); s.see = nn.Sequential(nn.Conv2d(1, 32, 5, 2, 2), nn.GELU(), nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(), nn.Conv2d(64, 96, 3, 2, 1), nn.GELU(), nn.Flatten(), nn.Linear(96 * 3 * 5, 160), nn.GELU(), nn.Linear(160, out)); s.even = nn.BatchNorm1d(out, affine=False, momentum=.02)
    def forward(s, x): return F.normalize(s.even(s.see(x[:, None])), dim=1)
def sample(S, a, n, warp=None, bend=None, tilt=None, noise=0.):      # frames S (one long run), pieces from a (float) lasting n (float) frames -> pictures 24 x 40, evened
    B = len(a); t = torch.linspace(0, 1, PARTS)[None].expand(B, -1)
    if bend is not None: t = t + bend[:, None] * torch.sin(np.pi * t) * .5
    q = (a[:, None] + t * (n[:, None] - 1)).clamp(0, len(S) - 1.001); i = q.long(); f = (q - i)[..., None]; x = S[i] * (1 - f) + S[i + 1] * f; h = torch.arange(BANDS).float()[None].expand(B, -1)
    if warp is not None: h = ((h + 4) * warp[:, None] - 4).clamp(0, BANDS - 1.001)
    j = h.long(); g = (h - j)[:, None]; x = x.gather(2, j[:, None].expand(-1, PARTS, -1)) * (1 - g) + x.gather(2, (j + 1)[:, None].expand(-1, PARTS, -1)) * g
    if tilt is not None: x = x + tilt[:, None] @ torch.stack([torch.linspace(-1, 1, BANDS), torch.cos(torch.linspace(0, 2 * np.pi, BANDS)), torch.sin(torch.linspace(0, 2 * np.pi, BANDS))])
    if noise: x = torch.logaddexp(x, x.amax((1, 2), keepdim=True) - 4 - 6 * torch.rand(B, 1, 1) + .5 * torch.randn_like(x)) + .15 * torch.randn_like(x)
    return even(x)
def even(x): x = x - x.mean(2, keepdim=True); x = x - .7 * x.mean(1, keepdim=True); return x / (x.flatten(1).std(1)[:, None, None] + 1e-6)
def other(S, a, n, g): B = len(a); u = lambda w: (torch.rand(B, generator=g) * 2 - 1) * w; return sample(S, a + u(.08) * n, n * (1 + u(.12)), torch.exp(u(.18)), u(.15), torch.randn(B, 3, generator=g) * torch.tensor([.8, .4, .4]), noise=1.)      # the same piece out of another mouth
def reading(least=1500):      # people reading: one long run of frames, where each saying begins, whose it is
    f = HERE + 'heard40.npz'
    if not os.path.exists(f):
        import soundfile as sf; quiet = set(int(x) for x in np.random.default_rng(4).permutation(np.unique(np.load(HERE + 'words.npz')['who']))[:14]); r = np.random.default_rng(3); L = [p for p in sorted(glob.glob('D:/atanor_data/LibriSpeech/dev-clean/*/*/*.flac')) if int(os.path.basename(p).split('-')[0]) not in quiet]; L = [L[i] for i in r.permutation(len(L))[:least]]; X = [heights(sf.read(p)[0]) for p in L]; np.savez(f, frames=np.concatenate(X).astype(np.float16), n=np.array([len(x) for x in X]), who=np.array([int(os.path.basename(p).split('-')[0]) for p in L]))
    q = np.load(f); return torch.from_numpy(q['frames'].astype(np.float32)), q['n'], q['who']
def words():      # the single words nobody cut
    f = HERE + 'single40.npz'
    if not os.path.exists(f): Z = np.load('D:/ATANOR-experiments/fetched/speech_commands_v2/single_words.npz'); X = [heights(x / 32768.) for x in Z['sound']]; at = np.array([alone(x) for x in X]); np.savez(f, frames=np.concatenate(X).astype(np.float16), n=np.array([len(x) for x in X]), at=at, word=Z['what'], who=Z['who'], names=Z['words'])
    q = np.load(f); V = np.load(HERE + 'voices_one.npz'); live = ~np.isin(q['word'], V['exam_words']) & ~np.isin(q['who'], V['exam_people']); ex = np.isin(q['word'], V['exam_words']) & np.isin(q['who'], V['exam_people']); s = np.concatenate([[0], np.cumsum(q['n'])[:-1]]); return torch.from_numpy(q['frames'].astype(np.float32)), torch.from_numpy((s + q['at'][:, 0]).astype(np.float32)), torch.from_numpy((q['at'][:, 1] - q['at'][:, 0]).astype(np.float32)), q['word'], q['who'], live & V['ok'], ex & V['ok'], q['names']
def three(z, word, who, ok, seed=2, n=20000):      # three words heard once each from three people, one of them again from a fourth: which?
    r = np.random.default_rng(seed); at = {(a, b): i for i, (a, b) in enumerate(zip(word.tolist(), who.tolist())) if ok[i]}; W, P = np.unique(word[ok]), np.unique(who[ok]); T = []
    while len(T) < n: a = r.permutation(W)[:3]; p = r.permutation(P)[:4]; k = [(a[0], p[0]), (a[1], p[1]), (a[2], p[2]), (a[0], p[3])]; all(x in at for x in k) and T.append([at[x] for x in k])
    T = np.array(T); z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9); v = np.stack([(z[T[:, 3]] * z[T[:, k]]).sum(1) for k in range(3)], 1); return float((v[:, 0] > v[:, 1:].max(1)).mean())
def codes(net, Wd): net.eval(); X = sample(Wd[0], Wd[1], Wd[2]); return torch.cat([net(x) for x in X.split(1000)]).numpy()
def learn(steps, dice, share=0., B=256, mouths=6, say=print, out=8, heat=.12):      # share: how much of a lesson is names of the same thing from two people (words to live with); the rest is pieces of reading, one from two mouths
    S, n, who = reading(); at = np.concatenate([[0], np.cumsum(n)[:-1]]); Wd = words(); live = np.where(Wd[5])[0]; by = {w: live[Wd[3][live] == w] for w in np.unique(Wd[3][live])}; torch.manual_seed(dice); g = torch.Generator().manual_seed(dice); r = np.random.default_rng(dice); net = Ear(out); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps); P = np.unique(who); mine = {p: np.where((who == p) & (n > 120))[0] for p in P}; t0 = time.time(); k = int(B * share)
    say(f'unlearnt, dice {dice}: exam {three(codes(net, Wd), Wd[3], Wd[4], Wd[6]):.3f}')
    with torch.enable_grad():
        for u in range(steps):
            net.train(); m = B - k; p = np.repeat(r.permutation(P)[:mouths], m // mouths + 1)[:m]; f = np.array([mine[x][r.integers(len(mine[x]))] for x in p]); d = r.uniform(25, 85, m); a = at[f] + r.random(m) * (n[f] - d - 2); a, d = torch.from_numpy(a.astype(np.float32)), torch.from_numpy(d.astype(np.float32)); x, y = other(S, a, d, g), other(S, a, d, g)
            if k: w = r.integers(len(by), size=k); ks = list(by); i = np.array([r.choice(by[ks[q]], 2, replace=False) for q in w]); x = torch.cat([x, other(Wd[0], Wd[1][i[:, 0]], Wd[2][i[:, 0]], g)]); y = torch.cat([y, other(Wd[0], Wd[1][i[:, 1]], Wd[2][i[:, 1]], g)])
            z = net(torch.cat([x, y])); s_ = z[:B] @ z[B:].T / heat
            if k: q = torch.from_numpy(np.concatenate([-1 - np.arange(m), w])); s_ = s_.masked_fill((q[:, None] == q[None]) & ~torch.eye(B, dtype=torch.bool), -1e9)
            t = torch.arange(B); loss = (F.cross_entropy(s_, t) + F.cross_entropy(s_.T, t)) / 2; opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            if (u + 1) % (steps // 5) == 0: net.eval(); z = codes(net, Wd); say(f'  {u + 1:5d} lessons | loss {loss.item():.2f} | words to live with {three(z, Wd[3], Wd[4], Wd[5]):.3f}, exam words and people {three(z, Wd[3], Wd[4], Wd[6]):.3f} | {time.time() - t0:.0f} s')
    net.eval(); return net, codes(net, Wd), Wd
