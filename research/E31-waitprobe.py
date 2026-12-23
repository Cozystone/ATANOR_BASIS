"""N, the waiting room: does the infant wait as long as THIS room asks, or one same time everywhere? For each ripening time (held back 5 8 11 14 17): how long after its last ripe meal it first reaches for food again.  CPU.   python waitprobe.py BRAIN"""
import os, sys; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import torch, flock as F, infant2 as I
torch.set_num_threads(3); f = sys.argv[1]; p = {k: v.float()[None] for k, v in torch.load(f'out/keep/{f}.pt', weights_only=True, map_location='cpu').items() if k != 'eye'}; n = 1500; C = I.WORLDS['N']; old = C.sense; S, T, G = [], [], []
def sense(s): old(s); S.append(s.since.clone()); T.append(s.tau.clone()); G.append(s.food.clone())
C.sense = sense; I.Base.floor = .2; Z = F.live('corr', p, [{'N': n}], torch.Generator().manual_seed(4), True); I.Base.floor = 0.; C.sense = old
a = Z[4][0]; S, T, G = map(torch.stack, (S, T, G)); reach = a == G; row = []
for tau in (5, 8, 11, 14, 17):
    w = []
    for x in (T[0] == tau).nonzero()[:, 0].tolist():      # each stretch from a meal to the next reach, after the first 20 beats
        s, r = S[:, x], reach[:, x]; meals = [t for t in range(1, 64) if s[t] < s[t - 1]]
        for t in meals:
            if t < 12: continue
            nx = [u for u in range(t, 64) if r[u]]
            if nx: w.append(float(s[nx[0]]))
    w = torch.tensor(w); row.append(f'{tau}: {w.mean():.1f} (n {len(w)})' if len(w) else f'{tau}: -')
print(f'{f:32s} first reach after a meal, by ripening time | ' + ' | '.join(row), flush=True)
