"""Sung from what she remembers (the mean of nine hearings), by a stranger's ear and by one who knows the voice she grew up with: length, and hearing herself a few times."""
import os, sys; os.environ['OMP_NUM_THREADS'] = '2'; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.argv = ['x', 'none']
import judge2 as Q, numpy as np, voice as Vo, ear as Ea; V2 = Q.Q.G('v2'); R = [Vo.raw(Ea.load(f)) for _, f in V2]; U, Z = np.mean([r[1] for r in R], 0), float(np.mean([np.linalg.norm(r[0]) for r in R])); mean = [np.mean([Ea.shape(Ea.load(f)) for w, f in V2 if w == k], 0) for k in range(12)]; mean = [m / np.linalg.norm(m) for m in mean]; three = [0, 1, 3]; W = ['moloo', 'keeto', 'bola']
for frames in (36, 45, 62):
    for tries in (1, 3):
        a3, a12, b12 = [], [], []
        for seed in range(3):
            th = Vo.Throat(U, Z, frames=frames, seed=seed, pitch=(180., 200., 230.)[seed])
            for k in range(12):
                x = th.sing(mean[k]) if tries == 1 else th.learn(mean[k], tries=tries)[0]; c = Q.Q.cep(x); a12.append((k, Q.near(c, Q.Q.BOOK, range(12)))); b12.append(Q.near(c, Q.B2, range(12)) == k); a3.append((k, Q.near(c, Q.Q.BOOK, three))) if k in three else None
        print(f'{frames} frames, hears herself {tries - 1} times: a stranger, of twelve {np.mean([a == b for a, b in a12]):.2f}, of her three', {W[three.index(k)]: round(float(np.mean([a == b for a, b in a3 if a == k])), 2) for k in three}, '| who knows the voice, of twelve', round(float(np.mean(b12)), 2), flush=True)
