"""Two words heard: a pair never heard together, of a thing never named in this life.  Three things are in view, two of them share one word with the one that is meant (one word alone: .50, chance .33).
The sheet from which she speaks is read backwards: which of the three would she have called so?   python hearpairs.py FILE.pt [N]"""
import os, sys; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; f = os.path.abspath(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 1024; sys.argv = ['x', '-']; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import torch, pairs as Q, mouth as M; from torch.nn import functional as F; torch.set_grad_enabled(False); torch.set_num_threads(4); net = Q.Mouth2(); net.load_state_dict(torch.load(f, map_location='cpu'))
def run(way, words, seed=3, keepname=True):
    g = torch.Generator().manual_seed(seed); w = Q.Room2(N, g, plan='exam', way=way, words=words); z, S = net.born(N); two = lambda x: F.normalize(x.view(*x.shape[:-1], 2, 8), dim=-1); R = {}
    for t in range(48):
        on = w.sense(); fl = w.felt[:, :8]; tch = (fl.abs().sum(1) > 0).float(); _, z = net.cell(w.x[None], z); S, _, n_, e = net.sheet(S, z[0], w.snd, on, fl, tch, w.look, w.lg); w.step(torch.zeros(N, 2), torch.zeros(N, 16))
        if t == 35: w.breaknow = None
    # the table of the last round is laid out anew; somebody says the two words of the thing meant (number 0: colour a, shape b)
    o = w.r(N, 3).argsort(1); look = torch.cat([w.sh[w.i[:, None], w.kinds[:, :, 1]], w.co[w.i[:, None], w.kinds[:, :, 0]]], 2)[w.i[:, None], o]; ix = torch.stack([w.kinds[:, 0, 0], 3 + w.kinds[:, 0, 1]], 1); ix = torch.where(w.flip[:, None], ix.flip(1), ix); s = w.name[w.i[:, None], ix] if words is None else words[w.w[w.i[:, None], ix], w.ri(9, N, 2)]; s = 1.4 * F.normalize(s + (.1 * torch.randn(N, 2, 8, generator=g) if words is None else 0.), dim=2)
    kj = M.nrm(torch.tanh(net.key(look))); said = torch.einsum('nsp,nkp->nks', S, kj); c = (two(said) * F.normalize(s, dim=2)[:, None]).sum(-1); sel = (w.heardw >= 1).all(1); at = (o == 0).long().argmax(1); r = lambda p: round(float((p.argmax(1) == at)[sel].float().mean()), 3); full = ~w.named[w.i, w.kinds[:, 0, 0] * 3 + w.kinds[:, 0, 1]]
    return dict(both=r(c.sum(2)), first_word_only=r(c[:, :, 0] + 1e-4 * w.r(N, 3)), second_word_only=r(c[:, :, 1] + 1e-4 * w.r(N, 3)), never_named=round(float(full[sel].float().mean()), 3), lives=int(sel.sum()))
W_ = M.words(); print('a pair never heard, of a thing never named', run('new', None)); print('a pair heard before', run('old', None)); print('recorded voices, a pair never heard', run('new', W_))
