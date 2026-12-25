"""What an infant carries through the doors beyond its hands (LANDS.md): wrong acts of 8 in rooms 9 to 16 when everything but the notebook of the hands is forgotten at every door, less the same with nothing forgotten.  All 18 kinds of land, equally many lives.  In every condition the belly is set back to .5 at every door, or a fuller belly in later rooms would pass for something learnt (found by the critic, 12-25 13:05).
   python fast5/gain.py N SEED FILE:GIFTS ..        one who reasons perfectly: 1.98 - .91 = 1.07;  nobody who keeps only the hands comes under 1.98, nobody who keeps nothing under 2.44"""
import sys, os; ARG = sys.argv[1:]; sys.argv = sys.argv[:1]
import torch, engine as E
from engine import *
from lands import lands, HELD
G6 = (('thing', (0, 1)), ('thing+sign', (2, 3, 4, 5)), ('place', (6, 7)), ('place+sign', (8, 9, 10, 11)), ('taste', (12, 13)), ('taste+sign', (14, 15, 16, 17))); IDEAL = dict(zip([k for k, _ in G6], (.09, .66, 1.16, 1.53, .75, 1.62)))
@torch.no_grad()
def gain(th, opts, n, seed):
    """-> tensors infants x 18 kinds: W(1), W(9-16) plain, but the hands forgotten, all forgotten;  and rooms 9-16 of the lawless land (the hands stay, the rest of the land is drawn anew at every door)"""
    w = pack(th); out = []
    for q in range(18): a = lands(th, opts, n, seed + q, HALFBELLY, 32 + q, packed=w)[0]; out.append(torch.stack([a[:, 0], a[:, 8:].mean(1)] + [lands(th, opts, n, seed + q, f | HALFBELLY, 32 + q, packed=w)[0][:, 8:].mean(1) for f in (DOORS | KEEPMAP, DOORS)], 1))
    a = lands(th, opts, 6 * n, seed + 40, LAWLESS | KEEPMAP | HALFBELLY, 2, packed=w)[0][:, 8:].mean(1); return torch.stack(out, 1).cpu(), a.cpu()
if __name__ == '__main__':
    n, seed = int(ARG[0]), int(ARG[1]); F_ = [a.rsplit(':', 1) for a in ARG[2:]]; th = load([x for x, _ in F_]); opts = torch.tensor([int(o) for _, o in F_], dtype=torch.int32, device=DEV); Z, LH = gain(th, opts, n, seed)
    print('wrong of 8: room 1 | rooms 9-16 | all but the hands forgotten at the doors | all forgotten | hands stay, law new at every door || gained beyond the hands, all 18 | ' + ' '.join(f'{k} (best {IDEAL[k]:.2f})' for k, _ in G6) + ' | six never lived / twelve lived')
    for m, (x, o) in enumerate(F_): z = Z[m]; g = z[:, 2] - z[:, 1]; h = torch.zeros(18, dtype=torch.bool); h[list(HELD)] = True; print(f'{os.path.basename(x)[:-3]:20s}', ' | '.join('%.2f' % float(v) for v in z.mean(0)), '| %.2f' % float(LH[m]), '|| %+.2f |' % float(g.mean()), ' '.join('%+.2f' % float(g[list(q)].mean()) for _, q in G6), '| %+.2f / %+.2f' % (float(g[h].mean()), float(g[~h].mean())), flush=True)
