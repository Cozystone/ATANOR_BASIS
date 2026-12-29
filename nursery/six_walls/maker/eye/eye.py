"""seat maker, 12-30, wall 4: a small eye that learns by itself from real pictures to give the child what its three places expect: eight numbers a thing.
All it is told: what I am following is the same thing a moment later, and is not the other two things I follow in the same scene (nor those of other scenes).  No names, no labels, nobody else's eye.  Given by me: the build (three small layers), eight numbers of length one (what the child's rooms give), a little change of light and a slip of the eye in learning.
python eye.py learn learn_ STEPS DICE  -> eye_DICE.pt          python eye.py exam exam_ eye_DICE.pt
Exam, on films never seen: three things in one scene.  I saw them once; some seconds later I see one of them again: which of the three is it?  (blind guess .33)  Beside it: the same net unlearnt, the mean colour through the home's own colour cells (body/eye8.py), the best eight straight-line numbers of the picture (PCA of the learning films), and the whole picture itself (1728 numbers)."""
import sys, os, time, numpy as np, torch, torch.nn as nn
from torch.nn import functional as F
HERE = os.path.dirname(os.path.abspath(__file__)) + '/'; sys.path.append(HERE + '../../nursery/body'); import eye8
DEV = 'cuda' if torch.cuda.is_available() and os.environ.get('CPU') != '1' else 'cpu'
if DEV == 'cuda': torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
LEARNT = os.environ.get('LEARNT', 'l2_')
class Eye(nn.Module):
    def __init__(s, out=8):
        super().__init__(); s.see = nn.Sequential(nn.Conv2d(3, 16, 5, 2, 2), nn.GELU(), nn.Conv2d(16, 32, 3, 2, 1), nn.GELU(), nn.Conv2d(32, 48, 3, 2, 1), nn.GELU(), nn.Flatten(), nn.Linear(432, 64), nn.GELU(), nn.Linear(64, out)); s.even = nn.BatchNorm1d(out, affine=False, momentum=.02)      # every number about nought and equally wide
    def forward(s, x): return F.normalize(s.even(s.see(x)), dim=1)
def pic(x): return (x.to(DEV).float() / 255 - .45).permute(0, 3, 1, 2) * 3      # n x 24 x 24 x 3 bytes
def wander(x, g):      # light a little stronger or weaker, warmer or colder; the eye lands up to three dots beside
    n = len(x); r = lambda *z: torch.rand(*z, generator=g, device=DEV); x = (x / 3 + .45) * (.7 + .6 * r(n, 1, 1, 1)) * (.92 + .16 * r(n, 3, 1, 1)); x = (x.clamp(0, 1) - .45) * 3; th = torch.zeros(n, 2, 3, device=DEV); z = .9 + .2 * r(n); th[:, 0, 0] = z; th[:, 1, 1] = z; th[:, :, 2] = (r(n, 2) * 2 - 1) * .19; return F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode='border', align_corners=False)
_kept = {}
def films(tag):
    if tag not in _kept:
        L = np.load(HERE + tag + 'len.npy'); P = torch.from_numpy(np.load(HERE + tag + 'pic.npy', mmap_mode='r')[:len(L)].copy())
        if P.shape[3] != 24: s_ = P.shape; P = torch.cat([F.interpolate(x.permute(0, 3, 1, 2).float(), (24, 24), mode='area' if s_[3] % 24 == 0 else 'bilinear', antialias=s_[3] % 24 != 0, align_corners=None if s_[3] % 24 == 0 else False).round().clamp(0, 255).byte().permute(0, 2, 3, 1) for x in P.reshape(-1, *s_[3:]).split(20000)]).view(*s_[:3], 24, 24, 3)
        _kept[tag] = P, torch.from_numpy(L.astype(np.int64))
    return _kept[tag]
def learn(tag, steps, dice):
    P, L = films(tag); torch.manual_seed(dice); g = torch.Generator(device=DEV).manual_seed(dice); c = torch.Generator().manual_seed(dice); eye = Eye().to(DEV); torch.save({k: v.clone().cpu() for k, v in eye.state_dict().items()}, HERE + f'born_{dice}.pt'); opt = torch.optim.AdamW(eye.parameters(), 2e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps); B, t0 = 192, time.time(); mean = [0., 0., 0.]
    for u in range(1, steps + 1):
        f = torch.randperm(len(P), generator=c)[:B]; q = f[:, None].expand(B, 3).reshape(-1); j = torch.arange(3).repeat(B); last = L[q, j]; ta = (torch.rand(len(q), generator=c) * (last + 1)).long(); tb = (torch.rand(len(q), generator=c) * (last + 1)).long()      # two moments of the same following
        a, b = eye(wander(pic(P[q, j, ta]), g)), eye(wander(pic(P[q, j, tb]), g)); z = torch.cat([a, b]); s = z @ z.T / .15; n = len(a); s.fill_diagonal_(-1e9); y = torch.cat([torch.arange(n) + n, torch.arange(n)]).to(DEV); all_ = F.cross_entropy(s, y); w = torch.einsum('fid,fjd->fij', a.view(B, 3, 8), b.view(B, 3, 8)) / .15; three = torch.arange(3, device=DEV).repeat(B); near = (F.cross_entropy(w.reshape(-1, 3), three) + F.cross_entropy(w.transpose(1, 2).reshape(-1, 3), three)) / 2
        loss = all_ + near; opt.zero_grad(); loss.backward(); opt.step(); sch.step(); ok = (w.argmax(2).view(-1) == three).float().mean(); mean = [m * .98 + .02 * float(x) if u > 1 else float(x) for m, x in zip(mean, (all_, near, ok))]
        if u % max(1, steps // 10) == 0: print(time.strftime('%T'), 'step', u, 'which of all %.2f' % mean[0], 'which of the three %.2f' % mean[1], 'right of three (learning films) %.3f' % mean[2], round(time.time() - t0), 's', flush=True)
    eye.eval(); torch.save(eye.state_dict(), HERE + f'eye_{dice}.pt')
@torch.no_grad()
def codes(tag, how):      # every look of every following -> numbers: films x 3 x 40 x d
    P, L = films(tag); X = P.reshape(-1, 24, 24, 3); out = []
    if how == 'mean colour': return eye8.look(((X.float().mean((1, 2)) + 1) / 255).to(DEV)).view(*P.shape[:3], 8), L
    if how == 'whole picture': x = X.reshape(len(X), -1).float(); x = x - x.mean(1, keepdim=True); return F.normalize(x, dim=1).view(*P.shape[:3], -1), L
    if how == 'eight straight lines':
        Q, Lq = films(LEARNT); m = torch.arange(films(LEARNT)[0].shape[2])[None, None] <= Lq[..., None]; Y = Q[m]; Y = Y[torch.randperm(len(Y), generator=torch.Generator().manual_seed(1))[:20000]].reshape(-1, 1728).float().to(DEV) / 255; mu = Y.mean(0); U, S, V = torch.pca_lowrank(Y - mu, 8, center=False); out = [((x.reshape(len(x), -1).float().to(DEV) / 255 - mu) @ V / S * len(Y) ** .5) for x in X.split(8192)]; return F.normalize(torch.cat(out), dim=1).view(*P.shape[:3], 8), L
    eye = Eye().to(DEV); eye.load_state_dict(torch.load(HERE + how, weights_only=True))
    if 'born' in how:      # the unlearnt eye: only told how wide its numbers are, on the learning films
        Q, Lq = films(LEARNT); m = torch.arange(films(LEARNT)[0].shape[2])[None, None] <= Lq[..., None]; Y = Q[m]; Y = Y[torch.randperm(len(Y), generator=torch.Generator().manual_seed(1))[:20000]]; eye.train(); eye.even.momentum = None; [eye(pic(y)) for y in Y.split(2000)]
    eye.eval(); return torch.cat([eye(pic(x)) for x in X.split(8192)]).view(*P.shape[:3], 8), L
@torch.no_grad()
def exam(tag, ways):
    print(time.strftime('%F %T'), 'films never seen:', len(films(tag)[0]), '| three things: seen once, one of them again later; which one is it? (guess .33)'); g = torch.Generator().manual_seed(9); F_, d = len(films(tag)[0]), (1, 4, 16, 32)
    for how in ways:
        Z, L = codes(tag, how); Z = Z.to(DEV); r = []
        for others in ('same scene', 'other scenes'):
            row = []
            for k in d:
                hit = []
                for rep in range(20):
                    t = (torch.rand(F_, generator=g) * (L.amin(1) + 1 - k).clamp(min=0)).long(); ok = L.amin(1) >= k + 0; f = torch.arange(F_)[ok]; t = t[ok]; A, B = Z[f, :, t], Z[f, :, t + k]      # the three at one moment, and k looks later
                    if others != 'same scene': A = torch.stack([A[:, 0], A[:, 1].roll(1, 0), A[:, 2].roll(2, 0)], 1); B = torch.stack([B[:, 0], B[:, 1].roll(1, 0), B[:, 2].roll(2, 0)], 1)
                    hit.append((torch.einsum('fid,fjd->fij', B, A).argmax(2) == torch.arange(3, device=DEV)).float().mean())
                row.append(float(torch.stack(hit).mean()))
            r.append(' '.join('%.3f' % x for x in row))
        own = torch.einsum('fid,fid->fi', Z[:, :, 0], Z[:, :, 4])[L.amin(1).to(DEV) >= 4].mean(); W = torch.einsum('fid,fjd->fij', Z[:, :, 0], Z[:, :, 0]); oth = (W.sum((1, 2)) - 3).mean() / 6; print(f'{how:22s} after 1/4, 1, 4, 8 seconds | same scene {r[0]} | three other scenes {r[1]} | likeness to itself a second later {own:.2f}, to the others of the scene {oth:.2f}', flush=True)
if __name__ == '__main__':
    if sys.argv[1] == 'learn': learn(sys.argv[2], int(sys.argv[3]), int(sys.argv[4])); print('GPU GB', round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if DEV == 'cuda' else 0)
    else: exam(sys.argv[2], sys.argv[3:])
