"""One sheet read both ways (idea of my colleague ga, 12-30): the sheet from which she says a thing's name, asked the other way round: a name is heard, which thing in view would she have called so?  Nothing is learnt anew.  Processor only, copies only."""
import os, sys; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; HERE = os.path.dirname(os.path.abspath(__file__)); TAG = sys.argv[1]; N = int(sys.argv[2]); sys.argv = ['x', TAG, str(N)]; sys.path.insert(0, HERE)
import home_mouth as H, torch; from torch.nn import functional as F; M = H.M; torch.set_grad_enabled(False); torch.set_num_threads(3)
net = M.Mouth(); net.load_state_dict(torch.load(os.path.join(HERE, f'mouth_{TAG}.pt'), map_location='cpu'))
def look_back(S, looks, snd): kj = M.nrm(torch.tanh(net.key(looks))); said = torch.einsum('nsp,nkp->nks', S, kj); return F.cosine_similarity(said, snd[:, None], dim=2)
def run(room, plan, T, seed):
    g = torch.Generator().manual_seed(seed); w = room(N, g, plan=plan); z, S = net.born(N); hit = []; old = []
    for t in range(T):
        on = w.sense(); fl = w.felt[:, :8]; tch = (fl.abs().sum(1) > 0).float(); _, z = net.cell(w.x[None], z); S, _, r, e, n_ = net.sheet(S, z[0], w.snd, on, fl, tch, w.look, w.lg); w.step(torch.zeros(N), torch.zeros(N, 8))
        if t >= T - 8:      # somebody says one of the three names; every name was heard before
            k = w.ri(3, N); snd = w.say(k); snd = snd if room is H.Home else snd; pick = w.o.gather(1, look_back(S, w.look, snd).argmax(1)[:, None])[:, 0]; hit.append((pick == k).float().mean()); lg, _ = M.think(M.u1(w.look), M.u1(w.store), M.u1(torch.ones(N)), M.u1(snd), M.u1(w.felt), w.st); old.append((w.o.gather(1, lg[0, :, :3].argmax(1)[:, None])[:, 0] == k).float().mean())
    return round(float(torch.stack(hit).mean()), 3), round(float(torch.stack(old).mean()), 3)
print('copies of the home child, 300 looks at home: of three things, the one named. The speaking sheet read backwards, her old hearing:', run(H.Home, 'exam', 300, 7)); print('newborn lives of 40 looks, new names:', run(M.Room, 'exam', 40, 7))
