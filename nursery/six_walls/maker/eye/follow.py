"""seat maker, 12-30, wall 4: things out of real pictures, with nobody telling what a thing is.
In a real clip (VGGSound, on this disk since August) the eye picks three places apart from each other, where there is something to see (contrast, and what changes there), and follows each by plain matching with what it saw a moment before, as an eye follows a thing.  When the match breaks (a cut, the thing is gone) the following ends.
What is followed is kept as a small picture (32 x 32) four times a second.  No names, no boxes drawn by people, no net.
python follow.py OUT CLIPS SKIP THREADS     -> OUT_pic.npy (clips, 3, 40, 32, 32, 3), OUT_len.npy (clips, 3, first and last look), OUT_at.npy (where), OUT_names.txt"""
import sys, os, time, hashlib, numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor
SRC = 'D:/atanor_data/vggsound/'; OUT, N, SKIP, TH = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); cv2.setNumThreads(1); C, S, T, Q = 48, 14, 40, 32      # side of what is followed (of a picture 180 high), how far it may slide between two pictures, looks kept, side of the kept picture
names = sorted((x for x in os.listdir(SRC) if x.endswith('.mp4') and os.path.getsize(SRC + x) > 50000), key=lambda x: (hashlib.md5(x.rsplit('_', 1)[0].encode()).hexdigest(), x))      # an order that has nothing to do with what is in them; pieces of one film stand together, so the exam and the learning never share a film
def film(name):
    c = cv2.VideoCapture(SRC + name); f = c.get(cv2.CAP_PROP_FPS) or 0; w, h = c.get(3), c.get(4)
    if not (5 < f < 121) or h < 120: c.release(); return None
    k = max(1, round(f / 12)); W = int(round(w * 180 / h)); out, at, i = [], [], 0      # about twelve pictures a second are looked at
    while i < 10 * f and c.grab():
        if i % k == 0:
            ok, x = c.retrieve()
            if not ok: break
            out.append(cv2.resize(x, (W, 180), interpolation=cv2.INTER_AREA)[..., ::-1]); at.append(i / f)
        i += 1
    c.release(); return (np.stack(out), np.array(at)) if len(out) > 30 else None
def places(a, b):      # three places apart from each other: contrast there, and what has changed there
    g, d = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32), np.abs(a.astype(np.float32) - b).mean(2); box = lambda x: cv2.boxFilter(x, -1, (C, C)); sd = np.sqrt(np.maximum(box(g * g) - box(g) ** 2, 0)); m = box(d); s = sd * (.3 + m / (m.mean() + 1)); H, W = s.shape; e = C // 2 + 2; s[:e] = s[-e:] = 0; s[:, :e] = s[:, -e:] = 0; out = []
    for _ in range(3):
        y, x = np.unravel_index(s.argmax(), s.shape)
        if s[y, x] <= 1 or sd[y, x] < 12: return None
        out.append((x, y)); s[max(0, y - C):y + C, max(0, x - C):x + C] = 0      # the next one stands clear of it
    return out
def one(name):
    try: r = film(name)
    except Exception: return None
    if r is None: return None
    v, at = r; H, W = v.shape[1:3]
    if W < 3 * C: return None
    p = places(v[0], v[min(3, len(v) - 1)])
    if p is None: return None
    pic = np.zeros((3, T, Q, Q, 3), np.uint8); pos = np.zeros((3, T, 2), np.int16); last = np.full(3, -1); R = C // 2
    for j, (x, y) in enumerate(p):
        t0 = v[0, y - R:y + R, x - R:x + R].astype(np.float32); near = t0
        for i in range(len(v)):
            if i:
                xa, xb, ya, yb = max(0, x - R - S), min(W, x + R + S), max(0, y - R - S), min(H, y + R + S); m = cv2.matchTemplate(v[i, ya:yb, xa:xb].astype(np.float32), near, cv2.TM_CCOEFF_NORMED); _, best, _, (u, w) = cv2.minMaxLoc(m)
                if best < .6: break
                x, y = xa + u + R, ya + w + R
            now = v[i, y - R:y + R, x - R:x + R]; near = near * .5 + now.astype(np.float32) * .5 if i else near; k = int(round(at[i] * 4))
            if k < T and k > last[j]: pic[j, k] = cv2.resize(now, (Q, Q), interpolation=cv2.INTER_AREA); pos[j, k] = x, y; last[j] = k if k == last[j] + 1 or i == 0 else k
    return pic, last, pos
if __name__ == '__main__':
    t0 = time.time(); todo = names[SKIP:]; P = np.lib.format.open_memmap(OUT + '_pic.npy', 'w+', np.uint8, (N, 3, T, Q, Q, 3)); L, X, K, seen, i = np.zeros((N, 3), np.int16), np.zeros((N, 3, T, 2), np.int16), [], 0, 0
    with ThreadPoolExecutor(TH) as ex:
        while i < N and seen < len(todo):
            part = todo[seen:seen + 4 * TH]; seen += len(part)
            for n, r in zip(part, ex.map(one, part)):
                if r is None or r[1].min() < 7 or i >= N: continue      # all three followed for two seconds at least
                P[i], L[i], X[i] = r[0], r[1], r[2]; K.append(n); i += 1
            if (seen // (4 * TH)) % 10 == 0: print(time.strftime('%T'), 'clips looked at', seen, 'kept', i, round(time.time() - t0), 's', flush=True)
    P.flush(); np.save(OUT + '_len.npy', L[:i]); np.save(OUT + '_at.npy', X[:i]); open(OUT + '_names.txt', 'w').write('\n'.join(K)); q = (L[:i].reshape(-1) + 1) / 4; print('END kept', i, 'of', seen, 'looked at; next SKIP', SKIP + seen, '| seconds followed: middle', np.median(q), 'mean', q.mean().round(1), 'whole clip', (q >= 9.5).mean().round(2), '|', round(time.time() - t0), 's')
