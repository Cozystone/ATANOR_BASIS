"""why is the child poorer with me than in its playroom?  one difference at a time.  python parent/why.py BRAIN"""
import sys; sys.path[:0] = ['parent']; F = sys.argv[1]; sys.argv = ['x', F, '1000']; base = open('parent/days.py', encoding='utf-8').read().split("if __name__")[0]
base = base.replace('ok.sum().item() / al_.sum().item()', 'ok.sum().item() / max(1., al_.sum().item())').replace('(ok / al_)', '(ok / al_.clamp(min=1))')
def go(name, *rs):
    s = base
    for a, b in rs: assert s.count(a) >= 1, a; s = s.replace(a, b)
    sys.argv = ['x', F, '1000']; ns = {}; exec(s, ns); r = [ns['run'](w)[1] for w in ('true', 'off')]; print(f'{name:44s} true {r[0]:.2f} off {r[1]:.2f}', flush=True)
vec = ("mean = torch.zeros(N, 8", "NM = torch.randn(N, 3, 8, generator=g, device=DEV); mean = torch.zeros(N, 8"), ("snd = 1.4 * f_.normalize(x - mean * (cnt >= 2), dim=1)", "snd = 1.4 * f_.normalize(NM[i, say.clamp(min=0)], dim=1)")
rare = ("(t - 10) % 4 == 0", "(t - 10) % 9 == 0"),
cols = ("torch.tensor([[1., .1, .1], [.1, .2, 1.], [1., .9, .1]], device=DEV).expand(N, 3, 3).clone()", "(lambda c: c / c.amax(2, keepdim=True).clamp(min=1e-3))(torch.rand(N, 3, 3, generator=g, device=DEV))"),
told = ("if call: q = (met == food) & alive;", "named[i[on & (not call)], say.clamp(min=0)[on & (not call)]] = 1.\n        if call: kn = named[i, food] > 0; q = (met == food) & alive & kn;"), ("al_ += f_.one_hot(food, 3).sum(0)", "al_ += f_.one_hot(food, 3)[kn].sum(0)")
late = ("call = t >= 10 and", "call = t >= 10 and"),

sys.path[:0] = ["body"]; import torch, numpy as np, glob, ear as Ea
M0 = torch.tensor(np.stack([Ea.shape(Ea.load(f)) for f in sorted(glob.glob('body/ear/v0_*.wav'))]) @ Ea.MIX[:, :8], dtype=torch.float32, device='cuda').mean(0); torch.save(M0.cpu(), 'body/ear/mean0.pt')
born = lambda k: (("mean = torch.zeros(N, 8, device=DEV); cnt = torch.zeros(N, 1, device=DEV)", f"mean = torch.load('body/ear/mean0.pt').to(DEV).expand(N, 8).clone(); cnt = torch.full((N, 1), {k}., device=DEV)"),)
if __name__ == '__main__':
    go('as with me'); [go(f'ear born with a mean worth {k} sounds', *born(k)) for k in (2, 6, 20, 1000)]
    go('.. 20, names heard before only', *born(20), *told); go('pure sounds, names heard before only', *vec, *told); go('.. 20, calls half as often, heard before', *born(20), *rare, *told)
