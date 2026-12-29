"""seat maker, 12-30 06:00: a name is heard more than once before somebody calls.  Three names, each heard k times from k different people, then one of them from yet another person: which?  By the nearest mean of what was heard (no brain).  Exam words and people of Speech Commands."""
import numpy as np, os, sys; HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/'; sys.path.insert(0, HERE); from voice_lines import files, sample, even
R, H, V = files(); word, who = H['word'], H['who']; ex = np.isin(word, V['exam_words']) & np.isin(who, V['exam_people']) & V['ok']; W_, P_ = np.unique(word[ex]), np.unique(who[ex]); at = np.full((word.max() + 1, who.max() + 1), -1); at[word[ex], who[ex]] = np.where(ex)[0]; unit = lambda z: z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-9); s0 = np.concatenate([[0], np.cumsum(H['n'])[:-1]]); pic = even(sample(H['frames'], (s0 + H['at'][:, 0]).astype(np.float32), (H['at'][:, 1] - H['at'][:, 0]).astype(np.float32))).reshape(len(word), -1); D = V['shape'] - V['shape'][V['ok']].mean(0); pic = pic - pic.mean(0)
def ask(z, k, n=6000, seed=1):
    r = np.random.default_rng(seed); z = unit(z); ok = 0; N = 0
    for _ in range(n):
        w = r.permutation(W_)[:3]; p = r.permutation(P_)[:3 * k + 1]; i = at[w][:, p[:-1]][np.arange(3)[:, None], np.arange(3 * k).reshape(3, k)]; c = at[w[0], p[-1]]
        if c < 0 or (i < 0).any(): continue
        m = unit(z[i].mean(1)); ok += (m @ z[c]).argmax() == 0; N += 1
    return ok / N
for name, z in (('eight main lines (the one ear)', V['z']), ('all its 128 numbers', D), ('the whole new picture, 960', pic)): print(f'{name:32s} ' + '  '.join(f'heard {k}x {ask(z, k):.3f}' for k in (1, 2, 4, 8, 16)), flush=True)
