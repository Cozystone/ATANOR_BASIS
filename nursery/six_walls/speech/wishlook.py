import os, sys; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; sys.argv = ['x', '-']; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, mouth as M; torch.set_num_threads(6); torch.set_grad_enabled(False)
net = M.Mouth(); g = torch.Generator().manual_seed(3); keep = []
class R(M.Room):
    def sense(s): on = super().sense(); th = s.o.gather(1, s.lg[:, :3].argmax(1)[:, None])[:, 0]; keep.append((th == s.food, s.lg.argmax(1) < 3, s.lg.softmax(1)[s.i, (s.o == s.food[:, None]).long().argmax(1)], s.held.clone())); return on
Z, w = M.live(net, 1024, g, T=80, mute=True, plan='exam', room=R); q = [torch.stack(x).float() for x in zip(*keep)]
f = lambda x, a, b: ' '.join('%.2f' % float(v) for v in x[a:b].mean(1)); print('strongest wish is the food | looks 30-40', f(q[0], 30, 40), '| silent search 40-56', f(q[0], 40, 56)); print('held, by look', f(q[0], 56, 80)); print('wants to touch at all, held', f(q[1], 56, 80)); print('share of leaning on the food, held', f(q[2], 56, 80)); s = w.at_new; print('found the food in silence', round(float(s.float().mean()), 2), '| of those, strongest wish is the food, held', ' '.join('%.2f' % float(v) for v in q[0][56:, s].mean(1)))
