# the whole line in codes only (the reader's chain, audit/senses/real_brain.py: four births, exam form of room 9, film codes nobody saw before, the hand landing at .965), but now with words nobody cut (Speech Commands: 17 words and 60 people kept for exams)
import sys, os, time, numpy as np, torch
S0 = 'WORK/'; sys.path[:0] = [S0 + 'audit/senses', S0 + 'nursery/body']
import real_brain as Rb, infant2 as I, ear as Dec
q = np.load(S0 + 'maker/ear/voices_one.npz'); D = q['shape']; word, who = torch.from_numpy(q['word'].astype(int)), torch.from_numpy(q['who'].astype(int)); ok = torch.from_numpy(q['ok'] & np.isin(q['who'], q['exam_people'])); ex = q['exam_words']; unit = lambda z: z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)
V = lambda z: Rb.table(torch.from_numpy(unit(z).astype(np.float32)), word, who, ok, ex); own = D[ok.numpy()].mean(0); one = V(q['z']); print('exam words', len(one[1]), 'sayings a word', one[1].tolist(), flush=True)
def three(z, seed=2, n=20000):      # the same exam words and people: right of three, one saying each
    r = np.random.default_rng(seed); z = unit(z); at = {(a, b): i for i, (a, b) in enumerate(zip(word.tolist(), who.tolist())) if ok[i]}; W, P = list(ex), list(q['exam_people']); T = []
    while len(T) < n: a = r.permutation(W)[:3]; p = r.permutation(P)[:4]; k = [(a[0], p[0]), (a[1], p[1]), (a[2], p[2]), (a[0], p[3])]; all(x in at for x in k) and T.append([at[x] for x in k])
    T = np.array(T); v = np.stack([(z[T[:, 3]] * z[T[:, k]]).sum(1) for k in range(3)], 1); return round(float((v[:, 0] > v[:, 1:].max(1)).mean()), 3)
print('right of three on these exam words and people: one ear', three(q['z']), '| home now (8 by lot)', three((D - own) @ Dec.MIX[:, :8]), '| all 128', three(D - own), flush=True); t = time.time()
Rb.tell('OLD voices (words my scissors cut), ear_1: as the reader had it', Rb.go()); print(f'{time.time() - t:.0f} s for one line', flush=True)
Rb.tell('uncut words, the one ear', Rb.go(V=one)); Rb.tell('   things stay where they are', Rb.go(V=one, staying=True)); Rb.tell('uncut words, the home ear of now (8 numbers by lot)', Rb.go(V=V((D - own) @ Dec.MIX[:, :8])))
Rb.tell('   one ear: a WRONG name at the call', Rb.go(V=one, says='wrong')); Rb.tell('   one ear: the lamp without a name', Rb.go(V=one, says='silent')); Rb.tell('   deaf (lamp stays)', Rb.go(V=one, says='deaf')); Rb.tell('   the name without the lamp', Rb.go(V=one, lampon=False)); Rb.tell('uncut words, one ear, seconds 1.24', Rb.go(V=one, el=1.24))
g = torch.Generator().manual_seed(1); clean = torch.nn.functional.normalize(torch.randn(len(ex), 8, generator=g), dim=1); C = one[0]; Cc = clean[:, None].expand(-1, C.shape[1], -1).contiguous(); Rb.tell('a perfect ear (every saying of a word the same 8 numbers)', Rb.go(V=(Cc, *one[1:])))
for name, c in (('memory and belly go on', 'all'), ('memory emptied at every doorway', 'none'), ('only the joined bank emptied', 'bank')):
    for stay in (False, True): o, _ = Rb.go(visits=6, carry=c, V=one, staying=stay); print(f'{name:34s} things {"stay" if stay else "move"} | visits 1..6: ' + ' '.join(f'{float(v[0].mean()):.3f}' for v in o) + ' | first half of each visit ' + ' '.join(f'{float(v[3].mean()):.3f}' for v in o) + ' | later visits by birth ' + ' '.join(f'{float(x):.3f}' for x in torch.stack([v[0] for v in o[1:]]).mean(0)), flush=True)
