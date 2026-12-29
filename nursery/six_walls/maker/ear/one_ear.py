"""seat maker, 12-30 05:35: ONE ear for home, table and mouth.  The ear the home already has (nursery/body/ear.py: the shape of a sound in 128 numbers, nothing learnt; the mouth needs all of them), and of these the brain gets eight: until now eight directions by lot, from here the eight main lines along which people's talking varies, taken from pieces of reading cut at random: no text, no word, no label.
python one_ear.py   -> one_ear.npz (mean 128, lines 128 x 8) and voices_one.npz (Google Speech Commands v2, words nobody cut: z, word, who, names; half of the words and of the people for living, the others for exams)
use:  z = one_ear.hear(shape128)  -> eight numbers of length one;  the brain is given 1.4 z"""
import os, sys, glob, time, numpy as np; HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/'; sys.path.insert(0, HERE + '../../nursery/body'); import ear as E
def hear(y, f=HERE + 'one_ear.npz', keep={}):
    if f not in keep: q = np.load(f); keep[f] = q['mean'], q['lines']
    m, B = keep[f]; z = (np.asarray(y) - m) @ B; return z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-9)
class Living:      # the ear of ONE home (12-30 06:25, found by the seat of speech, mouth/newear.py: with one voice at home all names share what is usual in that voice; less that, ten hearings bring the old names back, .57-.60 against .46-.49).  The usual sound is a slow mean of what this ear has heard; nothing else is learnt.  Among sixty people it neither helps nor harms (.727/.785 against .729/.781).
    def __init__(s, usual=None, many=0): s.usual, s.many = np.zeros(8) if usual is None else np.array(usual, float), int(many)      # both belong in the file of the day
    def hear(s, y, learn=True):      # 128 numbers -> eight of length one
        hear(y); m, B = hear.__defaults__[1][HERE + 'one_ear.npz']; z = (np.asarray(y) - m) @ B
        if learn: s.many += 1; s.usual += (z - s.usual) / min(s.many + 20, 500)
        z = z - s.usual; return z / max(np.linalg.norm(z), 1e-9)
if __name__ == '__main__':
    import soundfile as sf; t0 = time.time(); r = np.random.default_rng(3); people = sorted(glob.glob('D:/atanor_data/LibriSpeech/dev-clean/*')); quiet = np.random.default_rng(4).permutation(np.unique(np.load(HERE + 'words.npz')['who']))[:14]; people = [p for p in people if int(os.path.basename(p)) not in set(int(x) for x in quiet)]; Y = []
    for p in people:
        f = sorted(glob.glob(p + '/*/*.flac'))
        for k in r.permutation(len(f))[:30]:
            x = sf.read(f[k])[0]
            for _ in range(5): n = int(16000 * r.uniform(.3, .8)); a = r.integers(0, len(x) - n); y = E.shape(x[a:a + n]); y is not None and Y.append(y)
    Y = np.stack(Y); print(len(people), 'people reading,', len(Y), 'pieces cut at random', round(time.time() - t0), 's', flush=True); mu = Y.mean(0); val, vec = np.linalg.eigh(np.cov((Y - mu).T)); lines = {k: vec[:, -k:] / np.sqrt(val[-k:]) for k in (6, 8, 10, 12, 16)}; print('the eight lines hold', round(float(val[-8:].sum() / val.sum()), 3), 'of all variation')
    Z = np.load('D:/ATANOR-experiments/fetched/speech_commands_v2/single_words.npz'); S, who, what, words = Z['sound'], Z['who'], Z['what'], Z['words']; D = np.stack([y if (y := E.shape(x / 32768.)) is not None else np.zeros(128) for x in S]); ok = np.abs(D).sum(1) > 0; at = {(a, b): i for i, (a, b) in enumerate(zip(what, who)) if ok[i]}; q = np.random.default_rng(2); T = []
    while len(T) < 20000: a = q.permutation(35)[:3]; p = q.permutation(160)[:4]; k = [(a[0], p[0]), (a[1], p[1]), (a[2], p[2]), (a[0], p[3])]; all(x in at for x in k) and T.append([at[x] for x in k])
    T = np.array(T)
    def tell(name, z): z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9); v = np.stack([(z[T[:, 3]] * z[T[:, k]]).sum(1) for k in range(3)], 1); print(f'{name:52s} right of three {(v[:, 0] > v[:, 1:].max(1)).mean():.3f}', flush=True)
    [tell(f'{k} main lines of random pieces', (D - mu) @ B) for k, B in lines.items()]; tell('8 main lines, not evened', (D - mu) @ vec[:, -8:]); tell('8 lines by lot (the home now), own mean of these words', (D - D.mean(0)) @ E.MIX[:, :8]); tell('all 128', D - D.mean(0)); tell('8 main lines, own mean of these words', (D - D.mean(0)) @ lines[8]); np.savez(HERE + 'one_ear.npz', mean=mu, lines=lines[8])
    rw, rp = np.random.default_rng(21).permutation(35), np.random.default_rng(22).permutation(160); np.savez(HERE + 'voices_one.npz', z=hear(D).astype(np.float32), word=what, who=who, ok=ok, names=words, exam_words=np.sort(rw[:17]), exam_people=np.sort(rp[:60]), shape=D.astype(np.float32)); print('exam words', ' '.join(words[np.sort(rw[:17])]), '| written', round(time.time() - t0), 's')
