# how often does the belly stand at the held floor in room N (where it could not serve as a clock), and how strong is a bite's feeling by the length of its look
import os; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import torch; torch.set_num_threads(6)
for tag in ('exam_4', 'exam_u'):
    Z = torch.load(f't2_{tag}.pt'); X, mk, k, DT = Z['X'], Z['mk'], Z['kinds'].long(), Z['DT']; al = (mk & 1) > 0; s = X[..., 32]; f = lambda r: (k == r)[:, None].expand_as(al) & al
    print(tag, 'share of the looks with the belly at the floor .2:', ' '.join(f'{c} {float((s[f(i)] <= .2001).float().mean()):.3f}' for i, c in enumerate('ADGHKNPR')))
Z = torch.load('t14.pt')
for nm, z in Z.items(): print(f'bite felt {nm}: strength in the input (x50) by the length of its look:', ' | '.join(f'{a}-{b} s {float(z["x"][:, 50][(z["dt"] >= a) & (z["dt"] < b)].mean()):.1f} (sd {float(z["x"][:, 50][(z["dt"] >= a) & (z["dt"] < b)].std()):.1f})' for a, b in ((.25, .35), (.35, .7), (.7, 1.2), (1.2, 2.01))))
