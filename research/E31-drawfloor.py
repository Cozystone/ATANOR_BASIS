"""The honest floor of the drawn rooms (after seeing that .57 was too low): a simple one who knows only two habits, 'the look that paid pays again' and 'the act that paid pays again', keeps a belief over which of the seven it is, and lets old findings fade.      python drawfloor.py"""
import torch, infant2 as I, drawrooms as Z
from infant2 import DEV, K, PERMS
def simple(c, n=2048, hop=.05, seed=5):
    g = torch.Generator(device=DEV).manual_seed(seed); Z.WZ.only = [c]; I.Base.floor = .2; w = Z.WZ(n, g); P = torch.full((n, 7), 1 / 7, device=DEV); acts = torch.eye(4, device=DEV); out = []
    for t in range(I.L):
        w.sense(); at = torch.zeros(n, 4, 4, device=DEV); same = w.o if True else None; look = (same[:, None, :] == torch.arange(3, device=DEV)[None, :, None]).float(); look = torch.where((w.what == 3)[:, None, None], torch.zeros_like(look), look); pays = torch.cat([torch.cat([look, torch.zeros(n, 3, 1, device=DEV)], 2), acts.expand(n, -1, -1)], 1); q = (P[:, :, None] * pays).sum(1); a = (q + 1e-4 * torch.rand(n, 4, generator=g, device=DEV)).argmax(1)
        _, e, ok, pr, _ = w.step(a); won = ok; hit = pays[w.i, :, a]; lik = torch.where(won[:, None], hit.clamp(min=.05), (1 - hit).clamp(min=.05)); P = P * lik; P = P / P.sum(1, keepdim=True); P = (1 - hop) * P + hop / 7; out.append(ok)
    Z.WZ.only = None; I.Base.floor = 0.; return torch.stack(out)[24:].float().mean().item()
if __name__ == '__main__':
    s = {c: max(simple(c, hop=h) for h in (.02, .05, .15)) for c in range(24)}
    for c in Z.HELD: print(f'{Z.name(c):24s} simple {s[c]:.2f}')
    print(f'mean held {sum(s[c] for c in Z.HELD) / 8:.3f} | mean lived {sum(s[c] for c in Z.LIVED) / 16:.3f} | the four {sum(s[c] for c in Z.FOUR) / 4:.3f}')
