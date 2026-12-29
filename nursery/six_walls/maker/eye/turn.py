"""seat maker, 12-30 07:36.  Can the eye learn at the table that a thing which was pushed, turned and stands elsewhere is still the same (07:32)?  On true tables likeness of a thing with itself falls to .82 after 10 to 30 degrees, .67 after 90; the ear's sheet points right .57 there, .73 when told which thing is which.
Teaching: pieces of picture from LIVING tables (diary_living_: other films, other words than the exam).  Same = the same thread through time (steady_np.py: what stands where something stood a moment ago; what I pushed went there), NOT the simulator's word; beside it, as a ceiling, the simulator's word.  Exam: the two exam diaries (dice 23 has no pieces: only 29), and the old films nobody saw.
python turn.py STEPS   (on the card, 1.5 GB, a few minutes)"""
import sys, time, os, numpy as np, torch, torch.nn as nn; from torch.nn import functional as F; H = 'WORK/maker/'; sys.path.insert(0, H + 'eye'); import eye as Ey; DEV = Ey.DEV; torch.set_num_threads(2); t0 = time.time(); STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 3000; r = np.random.default_rng(3); U1 = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
src = open(H + 'ear/steady_np.py', encoding='utf-8').read(); cls = src[src.index("class Threads:"):src.index("po = d['pushed']")]; ns = dict(np=np, U=U1); exec(cls, ns); Threads = ns['Threads']
def load(f):
    d = dict(np.load(H + 'hand/' + f)); d['T1'] = d['nb'].shape[0] // int(d['visits']); return d
def spots(d):      # a pushed thing's new place in the picture, as the eye's before-and-after gives it: the thing's true place through a map fitted to this very diary
    near, nb, XY, po = d['near'], d['nb'], d['XY'].astype(np.float32), d['pushed']; ok_ = np.arange(3)[None, None] < nb[:, :, None]; a, b = [], []
    for j in range(3): t_, i_ = np.where((near[:, :, j] >= 0) & ok_[:, :, j]); a.append(po[t_, i_, near[t_, i_, j], :2]); b.append(XY[t_, i_, j])
    Q = lambda q: np.stack([np.ones(len(q)), q[:, 0], q[:, 1], q[:, 0] * q[:, 1], q[:, 0] ** 2, q[:, 1] ** 2], 1); W = np.linalg.lstsq(Q(np.concatenate(a)), np.concatenate(b), rcond=None)[0]; T, N = nb.shape; return (Q(po[..., :2].reshape(-1, 2)) @ W).reshape(T, N, 3, 2).astype(np.float32)
def threads(d, look):      # which thread every place belongs to (T x N x 3; -1 none)
    T, N = d['nb'].shape; T1 = d['T1']; SP = spots(d); XY = d['XY'].astype(np.float32); who = np.full((T, N, 3), -1); z = U1(look)
    for i in range(N):
        for v in range(T // T1):
            th = Threads(cap=40)
            for t in range(v * T1, v * T1 + T1):
                m = d['nb'][t, i]; went = None
                if t > v * T1 and d['e'][t - 1, i] < 3:
                    j = d['e'][t - 1, i]; k = d['near'][t - 1, i, j]; went = (XY[t - 1, i, j], SP[t, i, k]) if k >= 0 else None
                who[t, i, :m] = th.see(t, XY[t, i, :m], z[t, i, :m], went)[0]
    return who
L, X29 = load('diary_living_body_g5_37.npz'), load('diary_pieces_body_g5_29.npz'); sd = torch.load(Ey.HERE + 'eye_2.pt', weights_only=True, map_location='cpu')
def fresh_eye(): e = Ey.Eye(); e.load_state_dict(sd); return e.to(DEV)
@torch.no_grad()
def codes(e, P): e.eval(); s_ = P.shape; x = torch.from_numpy(P.reshape(-1, 24, 24, 3)); return torch.cat([e(((y.to(DEV).float() / 255 - .45) * 3).permute(0, 3, 1, 2)) for y in x.split(4096)]).view(*s_[:3], 8).cpu().numpy()
wL = threads(L, L['look'].astype(np.float32)); same_ = [(np.bincount(b[m]).max(), m.sum()) for i in range(wL.shape[1]) for v in range(int(L['visits'])) for h in range(3) if (m := ((a := wL[v * 64:v * 64 + 64, i].ravel()) == h) & ((b := L['near'][v * 64:v * 64 + 64, i].ravel()) >= 0)).any()]; print(f"living tables: {L['nb'].shape}, a thread is one thing {sum(x for x, _ in same_) / sum(y for _, y in same_):.3f} | {time.time() - t0:.0f} s", flush=True)
def lessons(lab):      # lists: for every table and label the looks (t, j) where it was seen
    out = []
    for v in range(int(L['visits'])):
        for i in range(lab.shape[1]):
            c = [np.argwhere(lab[v * 64:v * 64 + 64, i] == h) + [v * 64, 0] for h in range(3)]
            if min(map(len, c)) >= 4: out.append((i, c))
    return out
def wander(x, roll):      # light, slip of the eye (eye.py); roll: the head tilts too, any way up to so many degrees
    n = len(x); u = lambda *z: torch.rand(*z, device=DEV); x = (x / 3 + .45) * (.7 + .6 * u(n, 1, 1, 1)) * (.92 + .16 * u(n, 3, 1, 1)); x = (x.clamp(0, 1) - .45) * 3; a = (u(n) * 2 - 1) * np.radians(roll); z = .9 + .2 * u(n); th = torch.stack([torch.stack([z * a.cos(), -z * a.sin(), (u(n) * 2 - 1) * .19], 1), torch.stack([z * a.sin(), z * a.cos(), (u(n) * 2 - 1) * .19], 1)], 1); return F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode='border', align_corners=False)
FP, FLn = np.load(Ey.HERE + 'l2_pic.npy', mmap_mode='r'), np.load(Ey.HERE + 'l2_len.npy').astype(int); keepf = r.permutation(np.where(FLn.min(1) >= 4)[0])[:1500]; FQ = np.stack([np.stack([FP[f, j][[0, FLn[f, j] // 2, FLn[f, j] - 1]] for j in range(3)]) for f in keepf]); print('old films beside it', FQ.shape, f'{time.time() - t0:.0f} s', flush=True)
pic = lambda a: ((torch.from_numpy(a).to(DEV).float() / 255 - .45) * 3).permute(0, 3, 1, 2)
def teach(les, roll=0., films=.5, steps=STEPS, lr=1.5e-3, table=True):
    torch.manual_seed(1); e = fresh_eye(); e.train(); opt = torch.optim.AdamW(e.parameters(), lr, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps); B = 64
    for u in range(steps):
        a, b = [], []
        nT = int(B * (1 - films)) if table else 0
        for q in r.integers(len(les), size=nT):
            i, c = les[q]
            for h in range(3): p1, p2 = c[h][r.integers(len(c[h]), size=2)]; a.append(L['piece'][p1[0], i, p1[1]]); b.append(L['piece'][p2[0], i, p2[1]])
        f = r.integers(len(FQ), size=B - nT); t1, t2 = r.integers(3, size=(2, len(f), 3)); j = np.arange(3)[None]; a = np.concatenate(([np.stack(a)] if a else []) + [FQ[f[:, None], j, t1].reshape(-1, 24, 24, 3)]); b = np.concatenate(([np.stack(b)] if b else []) + [FQ[f[:, None], j, t2].reshape(-1, 24, 24, 3)])
        z = e(torch.cat([wander(pic(a), roll), wander(pic(b), roll)])); n = len(a); s = z @ z.T / .15; s.fill_diagonal_(-1e9); y = torch.cat([torch.arange(n) + n, torch.arange(n)]).to(DEV); w = torch.einsum('fid,fjd->fij', z[:n].view(B, 3, 8), z[n:].view(B, 3, 8)) / .15; three = torch.arange(3, device=DEV).repeat(B); loss = F.cross_entropy(s, y) + (F.cross_entropy(w.reshape(-1, 3), three) + F.cross_entropy(w.transpose(1, 2).reshape(-1, 3), three)) / 2; opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    e.eval(); return e
# ---- exam: the exam diary; how alike, and how well the ear's second sheet points with these eyes
q = np.load(H + 'ear/voices_one.npz'); ln = np.load(H + 'ear/one_ear.npz'); ok = q['ok'] & np.isin(q['word'], q['exam_words']) & np.isin(q['who'], q['exam_people']); rows = [np.where((q['word'] == w) & ok)[0] for w in np.unique(q['word'][ok])]; Xs = 1.4 * U1(q['shape'] - ln['mean']); n1 = lambda x: x / np.sqrt((x * x).sum(-1, keepdims=True) + .01); two = lambda x: (n1(x)[..., :, None] * n1(x)[..., None, :]).reshape(*x.shape[:-1], -1)
def exam(name, e, films_too=True):
    d = X29; T, N = d['nb'].shape; T1 = 64; Z = codes(e, d['piece']); okp = np.arange(3)[None, None] < d['nb'][:, :, None]; Z = Z * okp[..., None]; W = np.full((T, N, 3, 8), np.nan, np.float32)
    for j in range(3): t_, i_ = np.where((d['near'][:, :, j] >= 0) & okp[:, :, j]); W[t_, i_, d['near'][t_, i_, j]] = Z[t_, i_, j]
    f = lambda k: (c := np.concatenate([(W[v * T1:v * T1 + T1 - k] * W[v * T1 + k:v * T1 + T1]).sum(-1).ravel() for v in range(T // T1)]))[np.isfinite(c)]; al = ' '.join(f'{k}: {np.median(f(k)):.2f} ({np.quantile(f(k), .1):.2f})' for k in (1, 16, 40)); pr = (W[:, :, [0, 0, 1]] * W[:, :, [1, 2, 2]]).sum(-1).ravel(); pr = pr[np.isfinite(pr)]
    # which of the three was it: seen 16 looks ago
    a, b = (np.concatenate([W[v * T1 + s_:v * T1 + T1 - 16 + s_] for v in range(T // T1)]).reshape(-1, 3, 8) for s_ in (0, 16)); m = np.isfinite(a).all((1, 2)) & np.isfinite(b).all((1, 2)); s3 = np.einsum('nid,njd->nij', b[m], a[m]); right3 = (s3.argmax(2) == np.arange(3)).mean()
    A = two(Z) * okp[..., None]; hit = ask = 0; rg = np.random.default_rng(5); ix = np.arange(N)
    for D_ in range(2):
        Q_, P_ = np.zeros((N, 128, 64), np.float32), np.tile(np.eye(64, dtype=np.float32), (N, 1, 1))
        for t in range(1, T):
            sd_ = d['said'][t]; on = sd_ >= 0; s_ = np.maximum(sd_, 0); rec = np.array([rows[d['word'][t][i, s_[i]]][rg.integers(len(rows[d['word'][t][i, s_[i]]]))] for i in ix]); s1 = Xs[rec] * on[:, None]; j = d['e'][t - 1]; w = (on & (d['lamp'][t] <= 0) & (t % T1 != 0) & (j < 3)).astype(np.float32); u = A[t - 1][ix, np.minimum(j, 2)] * w[:, None]; err = s1 - (Q_ @ u[..., None])[..., 0]; Pu = (P_ @ u[..., None])[..., 0]; k = Pu / (1 + (u * Pu).sum(1, keepdims=True)); P_ -= k[:, :, None] * Pu[:, None]; P_ += .1 * u[:, :, None] * u[:, None]; Q_ += err[:, :, None] * (k * w[:, None])[:, None]
            call = on & (d['lamp'][t] > 0) & (d['probe'][t] > 0); p = ((n1(np.einsum('ndc,nkc->nkd', Q_, A[t])) * n1(s1)[:, None]).sum(2) + np.where(okp[t], 0, -9.)).argmax(1); hit += (call & (np.where(okp[t], d['near'][t], -2)[ix, p] == sd_)).sum(); ask += call.sum()
    print(f'{name:46s} | a thing with itself so many looks later, median (tenth) {al} | two of one table {np.median(pr):.2f} ({np.quantile(pr, .9):.2f}) | which of the three was it, 16 looks ago {right3:.3f} | the sheet points at the called one {hit / ask:.3f} of {ask} | {time.time() - t0:.0f} s', flush=True)
exam('the eye as it is (films)', fresh_eye()); EY = {}
for name, lab, kw in (('films only, once more (as long)', wL, dict(table=False, films=1.)), ('films only, the head tilts (180)', wL, dict(table=False, films=1., roll=180.)), ('tables, same = same thread', wL, {}), ('tables, same = same thread, head tilts (30)', wL, dict(roll=30.)), ('tables, same = told by the simulator', L['near'], {})):
    les = lessons(np.where(np.arange(3)[None, None] < L['nb'][:, :, None], lab, -1)); EY[name] = e = teach(les, **kw); exam(name, e)
torch.save({k: {a: b.cpu() for a, b in e.state_dict().items()} for k, e in EY.items()}, H + 'eye/eyes_turn.pt')
