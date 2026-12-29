"""Calling for what is not there, on COPIES of the child of the home (12-30, speech).  python home_absent.py TAG [COPIES]     processor only.  300 looks at home with names, the food moves unseen in silence, 16 looks to find it, then in arms: the food (or another thing) is out of sight."""
import os, sys, json; HERE = os.path.dirname(os.path.abspath(__file__)); TAG, N = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 192; sys.argv = ['x', 'c', str(N)]; sys.path.insert(0, HERE)
import home_mouth as H, torch; sys.argv = ['x', 'none']; import absent as A; torch.set_grad_enabled(False)
class HomeA(H.Home, A.Room3): pass
net = A.Mouth3(); net.load_state_dict(torch.load(os.path.join(HERE, f'absent_{TAG}.pt'), map_location='cpu')); R = {}
for hide in ('food', 'other', None):
    for way in ('true', 'mixed') if hide == 'food' else ('true',): R[f'{hide} {way}'] = A.exam(net, N, 5, way, room=HomeA, hide=hide); print('out of sight:', hide, '|', way, R[f'{hide} {way}'], flush=True)
json.dump(R, open(os.path.join(HERE, f'home_absent_{TAG}.json'), 'w'), indent=1)
