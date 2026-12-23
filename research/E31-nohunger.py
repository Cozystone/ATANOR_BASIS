"""The arm infant (first world) with hunger taken away: does it still move? Look only, no learning. python nohunger.py"""
import torch, armed as R, flock as N
def go(p, worth, act):
    R.WORTH = worth; Z = R.live('corr', p, 128, torch.Generator(device=R.DEV).manual_seed(3), 4242, act=act); a = Z[4][0]; al = Z[8][0] > 0; t = Z[10][0]; s = Z[1][0][..., 0]; f = lambda x, m: float((x * m).sum() / m.sum().clamp(min=1)); h = [al & (torch.arange(64, device=R.DEV)[:, None] < 32), al & (torch.arange(64, device=R.DEV)[:, None] >= 32)]
    return ' | '.join(f'{n}: pushes {f((a != 4).float(), m):.2f} touches a beat {f(t, m):.2f} store {f(s, m):.2f}' for n, m in zip(('beats 1-32', 'beats 33-64'), h)) + f' | share of touches that are food {float(R.live.count[0, :, 0].sum() / R.live.count.sum().clamp(min=1)):.2f}'
old = {k: v.to(R.DEV)[None] for k, v in torch.load('out/keep/armfirst_111_u60.pt', weights_only=True, map_location='cpu').items() if k != 'eye'}
new = {k: v.to(R.DEV)[None] for k, v in R.born('corr', 777).state_dict().items() if k != 'eye'}
for name, p in (('grown', old), ('newborn', new)):
    for w, worth in (('as reared', [.03, .15, .1]), ('no hunger', [0., .15, .1]), ('no hunger, nothing gives or hurts', [0., 0., 0.])): print(f'{name:8s} {w:34s}', go(p, worth, True), flush=True)
