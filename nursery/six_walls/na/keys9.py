# why does no sheet bind thing and place?  the nine keys of every sheet, straight from the brain's numbers
import sys, os; sys.path[:0] = ['fast9', '.', 'gates', 'body']; F_ = sys.argv[1]; sys.argv = ['x', '-']
import torch; torch.set_num_threads(4); s = {k: v.float() for k, v in torch.load(F_, map_location='cpu', weights_only=True).items()}; g = torch.Generator().manual_seed(3); fr = lambda n, k, d: torch.linalg.qr(torch.randn(n, d, k, generator=g))[0].transpose(1, 2)
n = 400; sh, co = fr(n, 3, 4) * .7, fr(n, 3, 4) * .7; snd = 1.2 * fr(n, 3, 8); ear = s['bank.ear'].sigmoid()[..., None].expand(5, 16, 12).reshape(5, 192)
def key(look, near, place, lamp, sound, past):      # all (.., d)
    f = [torch.tanh(look @ s['bank.look'].T + near @ s['bank.near'].T), torch.tanh(place @ s['bank.place'].T), torch.tanh(torch.stack([lamp, 1 - lamp], -1) @ s['bank.lamp'].T), torch.tanh(sound @ s['bank.sound'].T), torch.tanh(past @ s['bank.past'].T)]; u = 1.
    for j in range(5): u = u * (1 + ear[j] * (f[j] - 1))
    u = u.view(*u.shape[:-1], 16, 12); return u / ((u ** 2).sum(-1, keepdim=True) + 1e-4).sqrt()
eye = torch.eye(3)
def nine(kind):      # keys of the nine cells (shape x second clue), others drawn by lot 40 times
    out = []
    for r in range(40):
        c = torch.randint(3, (n, 3), generator=g).argsort(1) if False else torch.rand(n, 3, generator=g).argsort(1); lam, sd = torch.randint(2, (n,), generator=g), torch.randint(3, (n,), generator=g); pl = torch.randint(3, (n,), generator=g); past = torch.zeros(n, 17); a = torch.arange(n); q1, q2 = torch.randint(3, (n,), generator=g), torch.randint(3, (n,), generator=g); past[:, :4], past[:, 4:8] = sh[a, q1], co[a, q2]; past[a, 8 + torch.randint(3, (n,), generator=g)] = 1; past[:, 12:15] = past[:, 8:11]; past[:, 16] = torch.where(torch.rand(n, generator=g) < .4, 2., -1.); K9 = []
        for x in range(3):
            for y in range(3 if kind != 'SL' else 2):
                own = torch.cat([sh[a, x], co[a, c[:, 0]]], 1); oth = torch.cat([sh.sum(1) - sh[a, x], co.sum(1) - co[a, c[:, 0]]], 1); K9.append(key(own, oth, eye[y].expand(n, 3) if kind == 'SP' else eye[pl], torch.full((n,), float(y)) if kind == 'SL' else lam.float(), snd[:, y] if kind == 'SN' else snd[a, sd], past))
        out.append(torch.stack(K9, 1))
    return torch.stack(out, 1)      # n, 40, cells, 16, 12
for kind in ('SP', 'SL', 'SN'):
    k9 = nine(kind); m = k9.shape[2]; xs = torch.tensor([[x, y] for x in range(3) for y in range(m // 3)]); rows = []
    for gsh in range(16):
        u = k9[:, :, :, gsh]; tgt = torch.stack([(xs[:, 0] == (xs[:, 1] + d) % 3).float() for d in range(3)], 0)      # three square rules
        X = u.reshape(n, -1, 12); y = tgt[torch.arange(n) % 3][:, None].expand(n, 40, m).reshape(n, -1, 1) - 1 / 3; A = X.transpose(1, 2) @ X + 1e-2 * X.shape[1] * torch.eye(12) / 12; w = torch.linalg.solve(A, X.transpose(1, 2) @ y); e = ((X @ w - y) ** 2).mean((1, 2)) / (y ** 2).mean((1, 2)); rows.append(1 - e.mean().item())
    print(kind, 'share of the rule each sheet could hold at best with its twelve cells:', ' '.join('%.2f' % r for r in rows))
