"""One minute of one copy of the child of the home, written down look by look, with every sound (12-30, speech).  Nothing is staged: the first copy of the given seed, whatever it does.   python scene.py SEED [OUT.html]"""
import os, sys, json, base64, io, wave; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; HERE = os.path.dirname(os.path.abspath(__file__)); SEED = int(sys.argv[1]); OUT = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.join(HERE, 'scene.html'); sys.argv = ['x', 'c', '1']; sys.path.insert(0, HERE)
import home_mouth as H, mouthpiece as O, torch, numpy as np; M, Ea, Vo = H.M, H.Ea, O.Vo; torch.set_grad_enabled(False); torch.set_num_threads(2); from torch.nn import functional as F
FULL = [[Ea.shape(Ea.load(f)) for w, f in O.FS if w == k] for k in range(12)]; FILE = [[f for w, f in O.FS if w == k] for k in range(12)]
def b64(x): b = io.BytesIO(); w = wave.open(b, 'wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()); w.close(); return base64.b64encode(b.getvalue()).decode()
class One(H.Home):
    t1, t2 = 300, 312
    def say(s, k, heard=True):
        s.rec = None; s.full = np.zeros(128)
        if not heard or int(k) < 0: return torch.zeros(1, 8)
        q = int(s.ri(9, 1)); w = int(H.WID[int(k)]); s.rec = (w, q); s.full = FULL[w][q]; x = H.V[w, q][None]; s.count[0, k] += 1; s.mean[0, k] += (x - s.mean[0, k]) / s.count[0, k].clamp(max=20); return 1.4 * F.normalize(x - (20 * H.M0 + 60 * s.mean.mean(1)) / 80, dim=1)
g = torch.Generator().manual_seed(SEED); w = One(1, g, plan='exam', way='true'); m = O.Organ('mouth_c.pt', SEED); OFF = (20 * H.M0 + 60 * H.Z['mean'].mean(0)) / 80; L = []
for t in range(One.t2 + 26):
    w.sense(); x = m.look(w.look[0], w.felt[0], float(w.store), w.snd[0], w.full, w.lg[0], OFF); y = m.y0.clone(); v = torch.tensor([float(x is not None)]); held = bool(w.held[0]); rec = w.rec if float(w.snd.abs().sum()) > 0 else None; order = w.o[0].tolist(); belly = float(w.store); wish = w.lg[0].softmax(0).tolist(); w.step(v, y); got = int(w.got); heard = int(w.heard_as)
    if t >= 288: L.append(dict(t=t, order=order, belly=round(belly, 2), after=round(float(w.store), 2), held=held, mobile=None if rec is None else rec[0], mobile_wav=None if rec is None else b64(Ea.load(FILE[rec[0]][rec[1]])), hers=None if x is None else b64(x), understood=heard if x is not None else None, got=got, food=int(w.food), wish=[round(q, 2) for q in wish], silent=t >= 300))
    print(t, 'held' if held else '', 'belly', round(belly, 2), 'hears', None if rec is None else rec[0], 'CALLS, understood as ' + str(heard) if x is not None else '', 'got', got, 'food', int(w.food)) if t >= 288 else None
json.dump(L, open(os.path.join(HERE, 'scene.json'), 'w')); page = open(os.path.join(HERE, 'scene_page.html'), encoding='utf-8').read(); assert page.count('/*DATA*/null') == 1; open(OUT, 'w', encoding='utf-8').write(page.replace('/*DATA*/null', json.dumps(L))); print('page', OUT, round(os.path.getsize(OUT) / 1e6, 2), 'MB')
