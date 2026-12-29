"""seat maker, 12-30: the follower of follow.py on the shrunk collection of 12-27 (world-first/parts: 96 x 96, eight looks a second), which has forty times more films.  Three places a film, followed by plain matching; what is followed is kept as 24 x 24 dots.
python follow2.py OUT PART FILMS LOOKS WHICH THREADS     LOOKS a film are kept, evenly over ten seconds; WHICH exam | learn (films whose name's hash falls in one part of twenty are only ever for the exam; so are all films of exam_names.txt)"""
import sys, os, time, hashlib, numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor
D_ = 'D:/ATANOR-experiments/world-first/parts/'; OUT, PART, N, T, WHICH, TH = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], int(sys.argv[6]); cv2.setNumThreads(1); C, S, R = 24, 10, 12
film_of = lambda x: x.rsplit('_', 1)[0]; h = lambda x: int(hashlib.md5(('eye' + film_of(x)).encode()).hexdigest(), 16) % 20; names = open(D_ + PART + '.txt').read().split('\n'); ix = np.load(D_ + PART + '.ix.npy'); sharp = {film_of(x) for x in open('exam_names.txt').read().split('\n')}
todo = [i for i, x in enumerate(names) if ((h(x) == 0) == (WHICH == 'exam')) and film_of(x) not in sharp]; np.random.default_rng(3).shuffle(todo); fd = open(D_ + PART + '.eye', 'rb')
def places(a, b):
    g, d = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32), np.abs(a.astype(np.float32) - b).mean(2); box = lambda x: cv2.boxFilter(x, -1, (C, C)); sd = np.sqrt(np.maximum(box(g * g) - box(g) ** 2, 0)); m = box(d); s = sd * (.3 + m / (m.mean() + 1)); e = R + 1; s[:e] = s[-e:] = 0; s[:, :e] = s[:, -e:] = 0; out = []
    for _ in range(3):
        y, x = np.unravel_index(s.argmax(), s.shape)
        if s[y, x] <= 1 or sd[y, x] < 12: return None
        out.append((x, y)); s[max(0, y - C):y + C, max(0, x - C):x + C] = 0
    return out
def one(j):
    i, b = j; v = cv2.imdecode(np.frombuffer(b, np.uint8), 1)[..., ::-1].reshape(8, 96, 10, 96, 3).transpose(0, 2, 1, 3, 4).reshape(80, 96, 96, 3); p = places(v[0].copy(), v[3])
    if p is None: return None
    pic, pos, last = np.zeros((3, 80, C, C, 3), np.uint8), np.zeros((3, 80, 2), np.int16), np.zeros(3, np.int16); f32 = v.astype(np.float32)
    for k, (x, y) in enumerate(p):
        near = f32[0, y - R:y + R, x - R:x + R].copy()
        for t in range(80):
            if t:
                xa, xb, ya, yb = max(0, x - R - S), min(96, x + R + S), max(0, y - R - S), min(96, y + R + S); _, best, _, (u, w) = cv2.minMaxLoc(cv2.matchTemplate(f32[t, ya:yb, xa:xb].copy(), near, cv2.TM_CCOEFF_NORMED))
                if best < .6: break
                x, y = xa + u + R, ya + w + R; near = near * .5 + f32[t, y - R:y + R, x - R:x + R] * .5
            pic[k, t] = v[t, y - R:y + R, x - R:x + R]; pos[k, t] = x, y; last[k] = t
    return names[i], pic, last, pos
t0 = time.time(); P = np.lib.format.open_memmap(OUT + 'pic.npy', 'w+', np.uint8, (N, 3, T, C, C, 3)); L, K, n, seen, q = np.zeros((N, 3), np.int16), [], 0, 0, 80 // T; keep = np.arange(0, 80, q)[:T]
with ThreadPoolExecutor(TH) as ex:
    while n < N and seen < len(todo):
        part = todo[seen:seen + 256]; seen += len(part); blobs = []
        for i in part: fd.seek(int(ix[i])); blobs.append((i, fd.read(int(ix[i + 1] - ix[i]))))
        for r in ex.map(one, blobs):
            if r is None or r[2].min() < 16 or n >= N: continue      # all three followed for two seconds at least
            P[n] = r[1][:, keep]; L[n] = r[2] // q; K.append(r[0]); n += 1
P.flush(); np.save(OUT + 'len.npy', L[:n]); open(OUT + 'names.txt', 'w').write('\n'.join(K)); print('END', WHICH, 'kept', n, 'of', seen, 'looked at, there are', len(todo), '| seconds followed: middle', np.median(L[:n]) * q / 8, '| all ten seconds', (L[:n] >= T - 1).mean().round(2), '|', round(time.time() - t0), 's')
