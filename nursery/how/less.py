"""(lead, 12-30 11:29)  LESS, NOT MORE.  The four births with a quick memory taken away: S12 = the two old sheets silent (read.weight, read2.weight), BANK = the sixteen joined sheets silent (bank.read).  na, 11:27: near at hand lies an easy answer, so the hand never learns to ask the far one ; life, 11:28: after teaching, emptying the bank changes next to nothing.  Both are asked in how3.  out/less/*.pt"""
import torch, os; os.makedirs('out/less', exist_ok=True)
for b in (4286, 4283, 4284, 4285):
    z = torch.load(f'out/snap/one5_yIL892ADGHKNPRJm_{b}_u300.pt', map_location='cpu', weights_only=False)
    for n, ks in (('S12', ('read.weight', 'read2.weight')), ('BANK', ('bank.read',))): d = {k: (v.clone() * 0 if k in ks else v.clone()) if torch.is_tensor(v) else v for k, v in z.items()}; torch.save(d, f'out/less/{n}_{dict(S12=12, BANK=16)[n]}{b}_u300.pt'); print(n, b, [float(d[k].abs().sum()) for k in ks])
