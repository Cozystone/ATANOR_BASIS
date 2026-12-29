"""The same on copies of the child of the home: food under a cloth; somebody listens, or nobody.   python giveup_home.py TAG [COPIES]"""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); TAG, N = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 96; sys.argv = ['x', 'c', str(N)]; sys.path.insert(0, HERE)
import home_mouth as H, torch; sys.argv = ['x', 'none']; import absent as A; torch.set_grad_enabled(False); torch.set_num_threads(4)
class HomeA(H.Home, A.Room3): hide = 'food'
net = A.Mouth3(); net.load_state_dict(torch.load(os.path.join(HERE, f'absent_{TAG}.pt'), map_location='cpu'))
for way in ('true', 'nobody'):
    g = torch.Generator().manual_seed(5); Z, w = A.live(net, N, g, T=HomeA.t2 + 60, plan='exam', way=way, room=HomeA); v = Z['v'][w.t2:].float(); print('copies of the home child', N, way, 'calls a look, by six looks in arms:', [round(float(x), 2) for x in v.view(-1, 6, N).mean((1, 2))], 'belly', [round(float(x), 2) for x in Z['store'][w.t2:].view(-1, 6, N).mean((1, 2))], flush=True)
