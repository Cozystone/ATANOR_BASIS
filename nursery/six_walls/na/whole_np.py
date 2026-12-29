"""One more voice on the board: the whole scene as an address (12-30 06:20, seat na, at the word of the lead).  No brain, no torch: only the tables and the trust, food foretold for the thing that is touched.   Rooms as roomLot.py: three things, five clues that keep changing (shape S, colour C, place P, lamp A, sound N; and the sound before E); two of them count together, or three.
   python whole_np.py LIVES"""
import numpy as np, sys, itertools, time
n = int(sys.argv[1]); g = np.random.default_rng(3); T_ = 64; u = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)
def frame(k, d): return np.linalg.qr(g.normal(size=(n, d, k)))[0].transpose(0, 2, 1)
def codes(names, wide, few, seed=1):      # -> list of functions scene -> (n, 3, cells).  scene: dict of (n,3,d)
    r = np.random.default_rng(seed); out = []
    NUM = dict(L=8, P=3, A=2, S=8, E=8)
    for nm in names:
        if nm[0] == 'W':      # sparse cells over the senses named after it: W:LPS , all: W:LPASE
            se = nm.split(':')[1]; R = r.normal(size=(wide, sum(NUM[c] for c in se)))
            def f(x, se=se, R=R):
                v = np.concatenate([x[c] for c in se], -1) / len(se) ** .5; h = v @ R.T; k = max(int(wide * few), 1); th = np.partition(h, -k - 1, -1)[..., -k - 1:-k]; return u(np.maximum(h - th, 0))
        elif nm[0] == 'M':      # every cell hears three senses by lot, multiplied
            se = nm.split(':')[1]; pick = [r.permutation(len(se))[:3] for _ in range(wide)]; Rs = {c: r.normal(size=(wide, NUM[c])) for c in se}; on = {c: np.array([j in p for p in pick]) for j, c in enumerate(se)}
            def f(x, se=se, Rs=Rs, on=on):
                h = 1.
                for c in se: h = h * np.where(on[c], np.maximum(x[c] @ Rs[c].T, 0), 1.)
                k = max(int(wide * few), 1); th = np.partition(h, -k - 1, -1)[..., -k - 1:-k]; return u(np.maximum(h - th, 0))
        elif nm[0] == 'H':      # the product of its senses, folded by lot onto WIDE cells with signs drawn by lot (a sketch: keeps how alike two scenes are)
            se = nm.split(':')[1]; tot = int(np.prod([NUM[c] for c in se])); at, sg = r.integers(0, wide, tot), r.choice([-1., 1.], tot); F_ = np.zeros((tot, wide)); F_[np.arange(tot), at] = sg
            def f(x, se=se, F_=F_):
                q = x[se[0]]
                for c in se[1:]: q = (q[..., :, None] * x[c][..., None, :]).reshape(*q.shape[:-1], -1)
                return q @ F_
        else:
            def f(x, nm=nm):
                q = x[nm[0]]
                for c in nm[1:]: q = (q[..., :, None] * x[c][..., None, :]).reshape(*q.shape[:-1], -1)
                return q
        out.append(f)
    return out
PAIRS10 = 'L P LL LP LA LS PA PS LE PE'.split()
def live(rule, names, wide=512, few=.02, rate=.7, sharp=.3, keep=.98, looks=T_, visits=1):      # rule: the clues that count.  -> right by look (had to take one)
    fs = codes(names, wide, few); sh, co, so = frame(3, 4) * .7071, frame(3, 4) * .7071, frame(3, 8); i = np.arange(n); perms = np.array(list(itertools.permutations(range(3)))); tab = perms[g.integers(0, 6, n)]; eye3 = np.eye(3); W = None; E = np.zeros((n, len(names))); prev = g.integers(0, 3, n); hit = np.zeros(looks * visits); ln = 0.
    for t in range(looks * visits):
        lamp, snd = g.integers(0, 2, n), g.integers(0, 3, n); s_, c_ = (g.random((n, 14, 3)).argsort(-1) for _ in range(2)); pl = np.broadcast_to(np.arange(3), (n, 14, 3)); val = dict(S=s_, C=c_, P=pl, A=np.broadcast_to(lamp[:, None, None], (n, 14, 3)), N=np.broadcast_to(snd[:, None, None], (n, 14, 3)), E=np.broadcast_to(prev[:, None, None], (n, 14, 3))); b = sum(val[c] for c in rule[1:]) % 3; ok = val[rule[0]] == tab[i[:, None, None], b]; j = (ok.sum(2) == 1).argmax(1); ok = ok[i, j]; s_, c_ = s_[i, j], c_[i, j]
        x = dict(L=np.concatenate([sh[i[:, None], s_], co[i[:, None], c_]], -1), P=np.broadcast_to(eye3, (n, 3, 3)), A=np.repeat(np.stack([lamp, 1 - lamp], -1)[:, None], 3, 1).astype(float), S=np.repeat(so[i, snd][:, None], 3, 1), E=np.repeat(so[i, prev][:, None], 3, 1)); cs = [f(x) for f in fs]; W = [np.zeros((n, c.shape[-1])) for c in cs] if W is None else W
        say = np.stack([np.einsum('nc,nkc->nk', w, c) for w, c in zip(W, cs)], 1); bel = np.exp(ln - sharp * E); bel /= bel.sum(1, keepdims=True); a = ((bel[..., None] * say).sum(1) + 1e-3 * g.random((n, 3))).argmax(1); good = ok.argmax(1); hit[t] = (a == good).mean(); food = np.where(a == good, 2.1, -1.)
        miss = food[:, None] - say[i, :, a]; E = keep * E + miss ** 2
        for q, c in enumerate(cs): ca = c[i, a]; W[q] += rate * (miss[:, q] / np.maximum((ca ** 2).sum(1), 1e-6))[:, None] * ca
        prev = snd
    return hit, bel.mean(0)
if __name__ == '__main__':
    f = lambda h: ' '.join('%.2f' % h[a:b].mean() for a, b in ((0, 8), (8, 16), (16, 32), (32, 64)))
    kinds = {'three SPN': 'SPN', 'three SCP': 'SCP', 'three CAN': 'CAN', 'pair SP': 'SP', 'pair CA': 'CA'}
    ways = {'pairs only': (PAIRS10, {}), 'told: that table alone (LPS)': (['LPS'], {})}
    for w, fw in ((512, .02), (512, .05), (2048, .01)): ways[f'pairs + W all, {w} cells {fw}'] = (PAIRS10 + ['W:LPASE'], dict(wide=w, few=fw)); ways[f'pairs + M all, {w} cells {fw}'] = (PAIRS10 + ['M:LPASE'], dict(wide=w, few=fw))
    ways['pairs + W of every three, 128 cells'] = (PAIRS10 + ['W:' + ''.join(c) for c in itertools.combinations('LPASE', 3)] + ['W:LP', 'W:LA', 'W:LS'], dict(wide=128, few=.05))
    ways['pairs + W of every three, 256 cells'] = (PAIRS10 + ['W:' + ''.join(c) for c in itertools.combinations('LPASE', 3)] + ['W:LP', 'W:LA', 'W:LS'], dict(wide=256, few=.03))
    ways['pairs + tables of every three'] = (PAIRS10 + [''.join(c) for c in itertools.combinations('LPASE', 3)] + ['LLP', 'LLA', 'LLS'], {})
    print('right (had to take one) in looks 1-8, 9-16, 17-32, 33-64')
    for nm, (names, kw) in ways.items(): t = time.time(); print(f'{nm:40s} ' + ' | '.join(f'{k} {f(live(r, names, **kw)[0])}' for k, r in kinds.items()), f'| {time.time() - t:.0f} s', flush=True)
