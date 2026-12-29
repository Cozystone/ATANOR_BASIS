"""Does she stop calling when nobody comes?   python giveup.py FILE.pt     the same lives twice: somebody listens / nobody; and nobody for a long time."""
import os, sys; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; f = os.path.abspath(sys.argv[1]); sys.argv = ['x', 'none']; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import torch, absent as A; torch.set_num_threads(4); torch.set_grad_enabled(False); net = A.Mouth3(); net.load_state_dict(torch.load(f, map_location='cpu')); N = 1024
for way in ('true', 'nobody'):
    g = torch.Generator().manual_seed(21); w0 = A.Room3.hide; A.Room3.hide = 'food'; Z, w = A.live(net, N, g, T=56 + 60, plan='exam', way=way); A.Room3.hide = w0; v = Z['v'][w.t2:].float(); print(way, 'calls a look, by six looks in arms:', [round(float(x), 2) for x in v.view(-1, 6, N).mean((1, 2))], 'belly', [round(float(x), 2) for x in Z['store'][w.t2:].view(-1, 6, N).mean((1, 2))])
class Pinned(A.Room3):      # the belly is kept at .3 whatever happens: is it hunger or the missing answer that silences her?
    def sense(s):
        if s.t >= s.t2: s.store = torch.full_like(s.store, .3)
        return super().sense()
for way in ('true', 'nobody'):
    g = torch.Generator().manual_seed(21); Pinned.hide = 'food'; Z, w = A.live(net, N, g, T=56 + 60, plan='exam', way=way, room=Pinned); v = Z['v'][w.t2:].float(); print('belly kept at .3,', way, 'calls a look, by six looks in arms:', [round(float(x), 2) for x in v.view(-1, 6, N).mean((1, 2))])
