"""My sheet in another person's room (na's room of two words, roomLot.Words, not touched): the sound before says the colour, the sound now the shape; nobody names anything, only food tells.  Nothing is learnt anew: the key of heard2_2.pt.
After a look that fed, the two sounds just heard are written under the look of what fed; the choice reads the sheet backwards.  From look 40 on three word pairs come that were never heard before."""
import os, sys; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; sys.argv = ['x', '-']; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import torch, pairs as Q, mouth as M, roomLot as RL; from torch.nn import functional as F; torch.set_grad_enabled(False); torch.set_num_threads(4); net = Q.Mouth2(); net.load_state_dict(torch.load(os.path.join(HERE, 'heard2_2.pt'), map_location='cpu')); N = 4000; key = lambda x: M.nrm(torch.tanh(net.key(x))); keep = net.keep.sigmoid(); two = lambda x: F.normalize(x.view(*x.shape[:-1], 2, 8), dim=-1)
def run(g_, how='sheet', seed=5, whole=False):
    w = RL.Words(N, torch.Generator().manual_seed(seed), True); w.floor = .2; S = torch.zeros(N, 16, Q.PM); i = torch.arange(N); T9 = torch.zeros(N, 9, 9); prev = w.codes[i, w.prev]; T1, T2 = torch.zeros(N, 3, 3), torch.zeros(N, 3, 3)
    for t in range(64):
        w.sense(); words = torch.cat([prev, w.sound], 1); a_, b_ = w.cue[:, 0, 5], w.cue[:, 0, 4]; kind = w.cue[:, :, 1] * 3 + w.cue[:, :, 0]
        if how == 'sheet': said = torch.einsum('nsp,nkp->nks', S, key(w.look)); c = (two(said) * two(words)[:, None]).sum(-1); v = c.sum(2)
        elif how == 'first word': said = torch.einsum('nsp,nkp->nks', S, key(w.look)); v = (two(said) * two(words)[:, None]).sum(-1)[:, :, 1]
        elif how == 'table of whole pairs': v = T9[i, a_ * 3 + b_].gather(1, kind)
        elif how == 'two tables': v = T1[i, a_].gather(1, w.cue[:, :, 1]) + T2[i, b_].gather(1, w.cue[:, :, 0])
        else: v = torch.zeros(N, 3)
        a = (v + 1e-3 * w.r(N, 3)).argmax(1); good = a == w.best; k = key(w.look[i, a]); guess = (S @ k[..., None])[..., 0]; S = S * keep + ((words * 1.4 / 1.2 - guess) * (g_ * good.float())[:, None])[..., None] * k[:, None]
        T9[i, a_ * 3 + b_, kind[i, a]] += good.float() * 2 - 1; T1[i, a_, w.cue[i, a, 1]] += good.float(); T2[i, b_, w.cue[i, a, 0]] += good.float(); prev = w.sound; w.step(a)
    r, f = torch.stack(w.right).float(), torch.stack(w.fresh); late = r[40:]; fl = f[40:]; return dict(all_from_40=round(float(late.mean()), 3), heard_pairs=round(float(late[~fl].mean()), 3), never_heard_pairs=round(float(late[fl].mean()), 3), first_time_of_a_never_heard_pair=round(float(torch.where(fl & (fl.float().cumsum(0) == 1), late, torch.nan).nanmean()), 3))
for how, g_ in (('any', 0.), ('table of whole pairs', 0.), ('first word', .5), ('sheet', .3), ('sheet', .5), ('sheet', .8), ('two tables', 0.)): print(f'{how:22s} firmness {g_}', run(g_, how), flush=True)
