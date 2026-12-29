"""seat maker, 12-30 05:20: other scissors.  cut.py slid a window to where a saying is most like the other sayings of that word; the reader showed what that does: in sentences that do NOT hold the word the same scissors find 'sayings' of which .71 are told apart (guess .33).  So the likeness was half made by the tool.
These scissors never look at how alike two sayings are.  A small net hears only the 26 people who are not in the exam and learns which letter is spoken when, from whole sentences with their text (no times given; Graves 2006).  Then the text of every sentence is laid along its sound in one go; a word lies between the middle of the way from the letter before it and the middle of the way to the letter after it.
A tool that prepares sounds: no part of the child, nobody else's brain.
python align.py learn STEPS DICE      -> letters_DICE.pt, and how many letters it gets wrong with people never heard
python align.py cut DICE              -> words2.npz (all sayings, as words.npz) and false2.npz (the same question put to these scissors: sentences without the word, told that it stands in another word's place)"""
import os, sys, glob, time, collections, numpy as np, soundfile as sf, torch, torch.nn as nn; from torch.nn import functional as F
HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/'; ROOT = 'D:/atanor_data/LibriSpeech/dev-clean/'; DEV = 'cuda' if torch.cuda.is_available() and os.environ.get('CPU') != '1' else 'cpu'; BANDS = 48; ABC = " 'ABCDEFGHIJKLMNOPQRSTUVWXYZ"; ID = {c: i + 1 for i, c in enumerate(ABC)}; t0 = time.time()
def bank(n=BANDS): mel = lambda f: 2595 * np.log10(1 + f / 700); inv = lambda m: 700 * (10 ** (m / 2595) - 1); e = inv(np.linspace(mel(80), mel(7600), n + 2)); f = np.fft.rfftfreq(512, 1 / 16000); return np.stack([np.clip(np.minimum((f - a) / (b - a), (c - f) / (c - b)), 0, None) for a, b, c in zip(e, e[1:], e[2:])]).astype(np.float32)
def heard(x, M=bank(), W=np.hanning(400).astype(np.float32)): x = np.append(x[0], x[1:] - .97 * x[:-1]).astype(np.float32); x = np.pad(x, (200, 200)); n = 1 + (len(x) - 400) // 160; y = np.log((np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, 400)[::160][:n] * W, 512, axis=1)) ** 2) @ M.T + 1e-6); y = y - y.mean(0); return (y / y.std()).astype(np.float16)      # frame t stands around sample 160 t
def readings():
    T = {}
    for f in sorted(glob.glob(ROOT + '*/*/*.trans.txt')):
        for l in open(f): k, w = l.split(' ', 1); T[k] = w.split()
    f = HERE + 'heard48.npz'
    if not os.path.exists(f):
        P, n = [], []
        for k in T: a, b, _ = k.split('-'); y = heard(sf.read(f'{ROOT}{a}/{b}/{k}.flac')[0].astype(np.float32)); P.append(y); n.append(len(y))
        np.savez(f, P=np.concatenate(P), n=np.array(n)); print('heard', len(T), 'sentences', round(time.time() - t0), 's', flush=True)
    Z = np.load(f); people = np.unique(np.load(HERE + 'words.npz')['who']); quiet = set(int(x) for x in np.random.default_rng(4).permutation(people)[:14]); return T, Z['P'], np.concatenate([[0], np.cumsum(Z['n'])]), quiet      # the same fourteen people as in the ear's exam
class Block(nn.Module):
    def __init__(s, c, k, p): super().__init__(); s.a = nn.Sequential(nn.BatchNorm1d(c), nn.Conv1d(c, 2 * c, 1), nn.GLU(1), nn.Conv1d(c, c, k, 1, k // 2, groups=c), nn.BatchNorm1d(c), nn.SiLU(), nn.Conv1d(c, c, 1), nn.Dropout(p))
    def forward(s, x): return x + s.a(x)
class Letters(nn.Module):      # 48 bands x time (10 ms) -> 29 x time (20 ms)
    def __init__(s, c=256, n=10, k=11, p=.15): super().__init__(); s.net = nn.Sequential(nn.Conv1d(BANDS, c, 5, 2, 2), *[Block(c, k, p) for _ in range(n)], nn.BatchNorm1d(c), nn.SiLU(), nn.Conv1d(c, len(ABC) + 1, 1))
    def forward(s, x): return s.net(x)
def put_together(P, at, i, g=None):      # sentences side by side, zeros behind; in learning the speed bends, bands and moments are hidden
    x = [P[at[j]:at[j + 1]].float().T for j in i]
    if g is not None:
        r = np.random.default_rng(int(torch.randint(0, 2 ** 31, (1,), generator=g))); out = []
        for y in x:
            y = F.interpolate(y[None], max(30, int(y.shape[1] * r.uniform(.85, 1.2))), mode='linear', align_corners=False)[0]; z = r.uniform(.92, 1.09); h = (torch.arange(BANDS, device=y.device) * z + r.uniform(-1, 1)).clamp(0, BANDS - 1); a = h.long().clamp(max=BANDS - 2); y = y[a] * (1 - (h - a))[:, None] + y[a + 1] * (h - a)[:, None]
            for _ in range(2): a, b = r.integers(BANDS), r.integers(1, 9); y[a:a + b] = 0
            for _ in range(max(1, y.shape[1] // 150)): a, b = r.integers(y.shape[1]), r.integers(3, 25); y[:, a:a + b] = 0
            out.append(y + .15 * torch.randn_like(y))
        x = out
    n = torch.tensor([y.shape[1] for y in x]); X = torch.zeros(len(x), BANDS, int(n.max()), device=x[0].device); [X[j, :, :y.shape[1]].copy_(y) for j, y in enumerate(x)]; return X, (n + 1) // 2
def text(ws): return [ID[c] for c in ' '.join(ws) if c in ID]
def edits(a, b):      # how many letters to change to turn one into the other
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i]
        for j, y in enumerate(b, 1): q.append(min(p[j] + 1, q[-1] + 1, p[j - 1] + (x != y)))
        p = q
    return p[-1]
@torch.no_grad()
def wrong(net, P, at, T, K, who, most=80):      # letters wrong of one, read off greedily
    net.eval(); i = [int(j) for j in who][:most]; e = n = 0
    for q in range(0, len(i), 8):
        X, L = put_together(P, at, i[q:q + 8]); y = net(X).argmax(1).cpu().numpy()
        for r, j, l in zip(y, i[q:q + 8], L.tolist()): r = r[:l]; r = [int(c) for c, b in zip(r, [-1, *r[:-1]]) if c != b and c]; t = text(T[K[j]]); e += edits(r, t); n += len(t)
    net.train(); return e / n
def learn(steps, dice):
    steps = min(steps, 3600)      # the machine is full: a quarter of an hour at most
    T, P, at, quiet = readings(); K = list(T); who = np.array([int(k.split('-')[0]) for k in K]); n = np.diff(at); P = torch.from_numpy(P).to(DEV); torch.manual_seed(dice); g = torch.Generator().manual_seed(dice); ok = np.array([j for j in range(len(K)) if who[j] not in quiet and n[j] < 2400]); out = np.random.default_rng(1).permutation([j for j in range(len(K)) if who[j] in quiet and n[j] < 1600]); same = ok[::25]; ok = np.setdiff1d(ok, same); print(time.strftime('%T'), 'learning from', len(ok), 'sentences,', round(n[ok].sum() / 360000, 2), 'hours,', len(set(who[ok])), 'people', flush=True)
    net = Letters().to(DEV); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.02); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2.5e-3, total_steps=steps, pct_start=.15); r = np.random.default_rng(dice); m = 0.; u = 0; scale = torch.amp.GradScaler(DEV, enabled=DEV == 'cuda')
    while u < steps:
        o = ok[np.argsort(n[ok] * r.uniform(.9, 1.1, len(ok)))]; c = np.cumsum(n[o]) // 16000; packs = [o[c == q] for q in range(int(c[-1]) + 1)]; packs = [q for q in packs if len(q)]
        for q in r.permutation(len(packs)):
            X, L = put_together(P, at, packs[q], g); t = [text(T[K[j]]) for j in packs[q]]
            with torch.autocast(DEV, torch.float16, enabled=DEV == 'cuda'): y = net(X)
            loss = F.ctc_loss(y.float().log_softmax(1).permute(2, 0, 1), torch.tensor([x for z in t for x in z], device=DEV), L.to(DEV), torch.tensor([len(z) for z in t], device=DEV), blank=0, zero_infinity=True); opt.zero_grad(); scale.scale(loss).backward(); scale.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 1.); scale.step(opt); scale.update(); sch.step(); u += 1; m = float(loss.detach()) if u == 1 else m * .98 + .02 * float(loss.detach())
            if u % max(1, steps // 8) == 0: print(time.strftime('%T'), 'step', u, f'loss {m:.3f} | letters wrong: people heard, sentences not {wrong(net, P, at, T, K, same):.3f}, people never heard {wrong(net, P, at, T, K, out):.3f} | {time.time() - t0:.0f} s', flush=True); torch.save({k: v.cpu() for k, v in net.state_dict().items()}, HERE + f'letters_{dice}.pt')
            if u >= steps: break
def lay_along(lp, t):      # the best way of these letters through this sound -> for every letter the frame where it is surest
    S = np.zeros(2 * len(t) + 1, int); S[1::2] = t; skip = np.zeros(len(S), bool); skip[2:] = (S[2:] != 0) & (S[2:] != S[:-2]); E = lp[:, S]; n, m = E.shape; d = np.full(m, -1e9); d[0], d[1] = E[0, 0], E[0, 1]; B = np.zeros((n, m), np.int8)
    for f in range(1, n): a = np.concatenate([[-1e9], d[:-1]]); b = np.where(skip, np.concatenate([[-1e9, -1e9], d[:-2]]), -1e9); q = np.stack([d, a, b]); k = q.argmax(0); B[f] = k; d = q[k, np.arange(m)] + E[f]
    s = m - 1 if d[m - 1] > d[m - 2] else m - 2; way = np.zeros(n, int); score = d[s] / n
    for f in range(n - 1, -1, -1): way[f] = s; s -= B[f, s]
    at = np.zeros(len(t)); w = np.exp(E)
    for j in range(len(t)): f = np.where(way == 2 * j + 1)[0]; at[j] = (f * w[f, 2 * j + 1]).sum() / max(w[f, 2 * j + 1].sum(), 1e-9) if len(f) else np.nan
    return at, score
def times(at, ws):      # -> for every word (start, end) in frames of 10 ms
    out, j, F1, F2 = [], 0, [], []
    for w in ws: c = sum(x in ID for x in w); F1.append(at[j]); F2.append(at[j + c - 1]); j += c + 1
    for i in range(len(ws)): a = F1[i] - 6 if i == 0 else max((F2[i - 1] + F1[i]) / 2, F1[i] - 6); b = F2[i] + 9 if i == len(ws) - 1 else min((F2[i] + F1[i + 1]) / 2, F2[i] + 9); out.append((2 * a, 2 * b))
    return out
@torch.no_grad()
def cut(dice, KEEP=14000):
    T, P, at, quiet = readings(); K = list(T); net = Letters().to(DEV); net.load_state_dict(torch.load(HERE + f'letters_{dice}.pt', weights_only=True)); net.eval(); old = np.load(HERE + 'words.npz'); names = list(old['names']); IDW = {w: i for i, w in enumerate(names)}; P = torch.from_numpy(P).to(DEV); LP, S = {}, []
    for q in range(0, len(K), 8):
        i = list(range(q, min(q + 8, len(K)))); X, L = put_together(P, at, i); y = net(X).float().log_softmax(1).permute(0, 2, 1).cpu().numpy(); [LP.__setitem__(K[j], y[r, :l]) for r, (j, l) in enumerate(zip(i, L.tolist()))]
    print('sentences read', round(time.time() - t0), 's', flush=True); occ = []
    for k in K:
        if not any(w in IDW for w in T[k]): continue
        w_at, sc = lay_along(LP[k], text(T[k])); S.append(sc); occ += [(IDW[w], int(k.split('-')[0]), k, a, b) for w, (a, b) in zip(T[k], times(w_at, T[k])) if w in IDW]
    print('laid along', len(S), 'sentences,', len(occ), 'sayings', round(time.time() - t0), 's', flush=True); BUF = {}
    def sound(k, a, b):
        if k not in BUF: BUF.clear(); BUF[k] = sf.read(f"{ROOT}{k.split('-')[0]}/{k.split('-')[1]}/{k}.flac", dtype='int16')[0]
        return BUF[k][max(0, int(a * 160) - 320):int(b * 160) + 480][:KEEP]
    def write(name, rows, **more):
        wav, n_ = np.zeros((len(rows), KEEP), np.int16), np.zeros(len(rows), int)
        for j, o in enumerate(rows): x = sound(o[2], o[3], o[4]); wav[j, :len(x)] = x; n_[j] = len(x)
        np.savez_compressed(HERE + name, wav=wav, n=n_, word=np.array([o[0] for o in rows]), who=np.array([o[1] for o in rows]), names=np.array(names), **more); return n_
    n_ = write('words2.npz', occ, good=old['good'], at=np.array([(o[3], o[4]) for o in occ]), file=np.array([o[2] for o in occ])); print('written', len(n_), 'length of a saying, ms: median', int(np.median(n_) / 16), 'from', int(np.percentile(n_, 5) / 16), 'to', int(np.percentile(n_, 95) / 16), flush=True)
    W = np.array([o[0] for o in occ]); often = np.bincount(W, minlength=len(names)); ex = np.sort(np.random.default_rng(11).permutation(np.where(often >= 20)[0])[:24]); r = np.random.default_rng(5); by = collections.defaultdict(list); [by[int(k.split('-')[0])].append(k) for k in K]; rows = []; EX = {names[w] for w in ex}
    for o in occ:      # the same people, another sentence, a word that is not there
        if o[0] not in ex or o[1] not in quiet: continue
        for _ in range(200):
            k = by[o[1]][r.integers(len(by[o[1]]))]; ws = T[k]; c = [i for i, x in enumerate(ws) if len(x) >= 5 and x not in EX]
            if c and not any(x.startswith(names[o[0]][:4]) for x in ws): break
        i = c[r.integers(len(c))]; false = [*ws[:i], names[o[0]], *ws[i + 1:]]; w_at, _ = lay_along(LP[k], text(false)); rows.append((o[0], o[1], k, *times(w_at, false)[i]))
    n_ = write('false2.npz', rows, exam=ex); print('false sayings', len(rows), 'median', int(np.median(n_) / 16), 'ms | exam words by lot:', ' '.join(names[w] for w in ex), '|', round(time.time() - t0), 's', flush=True)
if __name__ == '__main__' and 'INSIDE' not in os.environ:      # once through the shared door it stays: when something breaks it waits for the file to be mended and goes on
    import runpy, traceback, gc; os.environ['INSIDE'] = '1'
    for _ in range(20):
        was = os.path.getmtime(__file__); n = 0
        try: runpy.run_path(__file__, run_name='__main__'); break
        except Exception: traceback.print_exc(); print('waiting for a mended file', flush=True); gc.collect(); DEV == 'cuda' and torch.cuda.empty_cache()
        while os.path.getmtime(__file__) == was and n < 600: time.sleep(1); n += 1
        if n >= 600: break
elif __name__ == '__main__':
    if DEV == 'cuda': torch.cuda.set_per_process_memory_fraction(min(1., 2.8 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)))
    torch.set_num_threads(3); learn(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == 'learn' else cut(int(sys.argv[2]))
