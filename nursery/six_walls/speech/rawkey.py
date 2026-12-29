"""Is the learnt key of the sound sheet needed at home?  (after na broke my claim)  The same sheet with the bare look as key, with an untaught net, and with the learnt one: would what she says of each thing be understood (cos > .6 with its own name, nearest of three), and read backwards: which thing is named."""
import os, sys; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; HERE = os.path.dirname(os.path.abspath(__file__)); sys.argv = ['x', 'c', '192']; sys.path.insert(0, HERE)
import home_mouth as H, torch; from torch.nn import functional as F; M = H.M; torch.set_grad_enabled(False); torch.set_num_threads(3); N = 192
nets = {}; a = M.Mouth(); a.load_state_dict(torch.load(os.path.join(HERE, 'mouth_c.pt'), map_location='cpu')); nets['learnt'] = lambda x: M.nrm(torch.tanh(a.key(x))); torch.manual_seed(5); b = M.Mouth(); nets['untaught'] = lambda x: M.nrm(torch.tanh(b.key(x))); nets['bare look'] = M.nrm; mean_ = None
def run(room, T, seed, g_=.5, keep=.994):
    g = torch.Generator().manual_seed(seed); w = room(N, g, plan='exam'); S = {k: torch.zeros(N, 8, f(torch.zeros(1, 8)).shape[1]) for k, f in nets.items()}
    for t in range(T):
        on = w.sense(); fl = w.felt[:, :8]
        for q, f in nets.items(): k = f(fl) * (fl.abs().sum(1) > 0).float()[:, None]; S[q] = S[q] * keep + ((w.snd - (S[q] @ k[..., None])[..., 0]) * (g_ * on)[:, None])[..., None] * k[:, None]
        w.step(torch.zeros(N), torch.zeros(N, 8))
    base = w.base; names = w.meant if w.meant.dim() == 3 else w.name; out = {}
    for q, f in nets.items():
        said = torch.einsum('nsp,nkp->nks', S[q], f(base)); c = torch.einsum('nks,njs->nkj', F.normalize(said, dim=2), F.normalize(names, dim=2)); I3 = torch.arange(3); ok = (c.argmax(2) == I3) & (c.amax(2) > .6); back = torch.stack([torch.stack([F.cosine_similarity(said, w.say(torch.full((N,), k))[:, None], dim=2)]).mean(0).argmax(1) == k for k in range(3)]).float().mean(); out[q] = (round(float(ok.float().mean()), 3), round(float(back), 3), round(float(c[:, I3, I3].mean()), 2))
    return out
print('says each thing rightly | knows which is named | likeness'); print('home, 300 looks ', run(H.Home, 300, 7)); print('newborn, 40 looks', run(M.Room, 40, 7))
